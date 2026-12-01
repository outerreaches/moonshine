#!/usr/bin/env python3
"""Exact memory, KV-cache, and expert-residency ledger for Amazon-FMR/Ergo."""

import argparse
import json

GIB = 1024 ** 3
MIB = 1024 ** 2

LAYERS = 64
DENSE_LAYERS = 1
MOE_LAYERS = 63
LOCAL_SWA_LAYERS = 48
GLOBAL_NOPE_LAYERS = 16
SWA_WINDOW = 512

HIDDEN = 8192
VOCAB = 262144
DENSE_FF = 32768
MOE_FF = 4096
SHARED_FF = 8192
EXPERTS = 256
TOP_K = 8
Q_HEADS = 64
KV_HEADS = 8
HEAD_DIM = 128

EXPERT_UP_PACKED = MOE_FF * (HIDDEN // 2)      # 16 MiB
EXPERT_UP_SCALE = MOE_FF * (HIDDEN // 32)      #  1 MiB
EXPERT_DOWN_PACKED = HIDDEN * (MOE_FF // 2)    # 16 MiB
EXPERT_DOWN_SCALE = HIDDEN * (MOE_FF // 32)    #  1 MiB
EXPERT_BYTES = (
    EXPERT_UP_PACKED + EXPERT_UP_SCALE + EXPERT_DOWN_PACKED + EXPERT_DOWN_SCALE
)  # 35,651,584 B (34 MiB)


def q8_128_bytes(rows: int, cols: int) -> int:
    # 1 byte quantized weight + 4 bytes F32 scale per 128 elements (or 2 bytes BF16)
    return rows * cols + rows * (cols // 128) * 4


def static_breakdown(q8_static: bool = False) -> dict:
    emb_f32 = VOCAB * HIDDEN * 4
    norm_f32 = HIDDEN * 4
    if q8_static:
        lm_head = q8_128_bytes(VOCAB, HIDDEN)
        l0_mat = (
            q8_128_bytes((Q_HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN)
            + q8_128_bytes(HIDDEN, HIDDEN)
            + q8_128_bytes(DENSE_FF, HIDDEN)
            + q8_128_bytes(HIDDEN, DENSE_FF)
        )
        moe_mat_per_layer = (
            q8_128_bytes((Q_HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN)
            + q8_128_bytes(HIDDEN, HIDDEN)
            + q8_128_bytes(SHARED_FF, HIDDEN)
            + q8_128_bytes(HIDDEN, SHARED_FF)
        )
    else:
        lm_head = VOCAB * HIDDEN * 2
        l0_mat = (
            ((Q_HEADS + 2 * KV_HEADS) * HEAD_DIM * HIDDEN
             + HIDDEN * HIDDEN
             + 2 * DENSE_FF * HIDDEN) * 2
        )
        moe_mat_per_layer = (
            ((Q_HEADS + 2 * KV_HEADS) * HEAD_DIM * HIDDEN
             + HIDDEN * HIDDEN
             + 2 * SHARED_FF * HIDDEN) * 2
        )

    norms_per_layer = (2 * HEAD_DIM + 6 * HIDDEN) * 4
    moe_aux_per_layer = (
        HIDDEN * EXPERTS * 2        # gate_kernel BF16
        + EXPERTS * 4               # router_bias F32
        + EXPERTS * HIDDEN * 4      # expert_output_norm.scale F32
        + HIDDEN * 4                # shared_expert_output_norm.scale F32
    )

    l0 = l0_mat + norms_per_layer
    moe_all = MOE_LAYERS * (moe_mat_per_layer + norms_per_layer + moe_aux_per_layer)
    return {
        "tok_embeddings_f32": emb_f32,
        "output_head": lm_head,
        "final_norm_f32": norm_f32,
        "layer0_dense": l0,
        "layers1_63_static": moe_all,
        "total_static": emb_f32 + lm_head + norm_f32 + l0 + moe_all,
    }


def kv_bytes(context_tokens: int) -> dict:
    per_tok_per_layer = KV_HEADS * HEAD_DIM * 2 * 2  # K+V, BF16 = 4096 B
    swa_total = LOCAL_SWA_LAYERS * min(context_tokens, SWA_WINDOW) * per_tok_per_layer
    global_total = GLOBAL_NOPE_LAYERS * context_tokens * per_tok_per_layer
    return {
        "swa_bf16": swa_total,
        "global_bf16": global_total,
        "total_kv": swa_total + global_total,
    }


def plan_profile(host_gib: float, reserve_gib: float, context: int,
                 q8_static: bool, workspace_gib: float = 4.3,
                 nvme_gibs: float = 6.6) -> dict:
    sb = static_breakdown(q8_static=q8_static)
    kb = kv_bytes(context)
    budget = int((host_gib - reserve_gib) * GIB)
    ws = int(workspace_gib * GIB)
    avail_for_cache = max(0, budget - sb["total_static"] - kb["total_kv"] - ws)
    bytes_per_slot_all_layers = MOE_LAYERS * EXPERT_BYTES
    slots = avail_for_cache // bytes_per_slot_all_layers
    slots = min(slots, EXPERTS)
    cache_bytes = slots * bytes_per_slot_all_layers
    residency = slots / EXPERTS

    all_miss_per_tok = MOE_LAYERS * TOP_K * EXPERT_BYTES
    return {
        "host_gib": host_gib,
        "reserve_gib": reserve_gib,
        "context": context,
        "static_mode": "q8_128" if q8_static else "native_bf16_f32",
        "static_gib": round(sb["total_static"] / GIB, 3),
        "kv_gib": round(kb["total_kv"] / GIB, 3),
        "workspace_gib": workspace_gib,
        "expert_cache_gib": round(cache_bytes / GIB, 3),
        "total_engine_gib": round(
            (sb["total_static"] + kb["total_kv"] + ws + cache_bytes) / GIB, 3
        ),
        "headroom_gib": round(
            (host_gib * GIB - (sb["total_static"] + kb["total_kv"] + ws + cache_bytes)) / GIB, 3
        ),
        "slots_per_layer": slots,
        "residency_pct": round(residency * 100.0, 2),
        "all_miss_gib_per_tok": round(all_miss_per_tok / GIB, 3),
        "decode_tps_ceiling_55pct_hit_raw": round(
            nvme_gibs / ((all_miss_per_tok / GIB) * 0.45), 3
        ),
        "decode_tps_ceiling_65pct_hit_mzg2_15pct": round(
            nvme_gibs / ((all_miss_per_tok / GIB) * 0.35 * 0.85), 3
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    profiles = [
        ("gorgon_native_64k", plan_profile(187.88, 16.0, 65536, False)),
        ("gorgon_native_128k", plan_profile(187.88, 16.0, 131072, False)),
        ("gorgon_native_256k", plan_profile(187.88, 16.0, 262144, False)),
        ("gorgon_q8_64k", plan_profile(187.88, 16.0, 65536, True)),
        ("beelink_native_64k", plan_profile(124.9, 12.0, 65536, False)),
        ("beelink_q8_64k", plan_profile(124.9, 12.0, 65536, True)),
    ]
    if args.json:
        print(json.dumps(dict(profiles), indent=2))
        return
    print(f"Amazon-FMR/Ergo routed total: {MOE_LAYERS * EXPERTS * EXPERT_BYTES / GIB:.3f} GiB "
          f"({MOE_LAYERS}x{EXPERTS} experts x {EXPERT_BYTES / MIB:.1f} MiB)")
    print(f"{'Profile':<20} {'Static':>7} {'KV':>6} {'Cache':>7} {'Total':>7} "
          f"{'Slots':>6} {'Res%':>6} {'55%raw':>7} {'65%mz2':>7}")
    for name, p in profiles:
        print(f"{name:<20} {p['static_gib']:>6.2f}G {p['kv_gib']:>5.2f}G "
              f"{p['expert_cache_gib']:>6.2f}G {p['total_engine_gib']:>6.2f}G "
              f"{p['slots_per_layer']:>4d}/256 {p['residency_pct']:>5.1f}% "
              f"{p['decode_tps_ceiling_55pct_hit_raw']:>6.2f}  "
              f"{p['decode_tps_ceiling_65pct_hit_mzg2_15pct']:>6.2f}")


if __name__ == "__main__":
    main()

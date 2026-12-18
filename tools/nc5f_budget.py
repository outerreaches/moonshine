#!/usr/bin/env python3
"""Exact single-node zero-swap RAM and expert-cache planner for Mistral 5 Flash on Moonshine."""
import argparse

STATIC_BF16_BYTES   = 32_940_478_796   # 30.679 GiB (all 1,276 non-routed tensors)
TOKEN_EMBD_BYTES    = 2_952_790_016    # 2.750 GiB (kept BF16)
ROUTERS_F32_BYTES   = 36 * (5632 * 512 * 4 + 512 * 4)  # 415,309,824 B (kept F32)
TINY_F32_BYTES      = 2_160_108        # norms + HC + misc F32
BF16_MATMUL_BYTES   = STATIC_BF16_BYTES - TOKEN_EMBD_BYTES - ROUTERS_F32_BYTES - TINY_F32_BYTES
# Q8_128: 1 byte int8 + 4B fp32 scale per 128 weights = 132/128 = 1.03125 B/elem (vs 2 B/elem BF16)
STATIC_Q8_BYTES     = int(TOKEN_EMBD_BYTES + ROUTERS_F32_BYTES + TINY_F32_BYTES +
                          (BF16_MATMUL_BYTES // 2) * (132.0 / 128.0))
EXPERT_BYTES        = 11_698_176       # 11.156 MiB
MOE_LAYERS          = 36
EXPERTS_PER_LAYER   = 512
KV_BYTES_PER_TOK    = 12 * (256 + 256 + 128) * 2  # 15,360 B/tok (12 DSA layers, BF16)
GDP_STATE_BYTES     = 40 * (3 * 28160 * 4 + 40 * 128 * 128 * 4)  # ~113.5 MiB (square padded)
MTP_Q4K_BYTES       = int(7.40 * 1024**3)
MTP_BF16_BYTES      = int(12.00 * 1024**3)

def plan(ram_gib, ctx_len, static_q8, mtp, headroom_gib):
    static_b = STATIC_Q8_BYTES if static_q8 else STATIC_BF16_BYTES
    kv_b = ctx_len * KV_BYTES_PER_TOK + GDP_STATE_BYTES
    mtp_b = MTP_Q4K_BYTES if mtp == "q4k" else (MTP_BF16_BYTES if mtp == "bf16" else 0)
    avail = int(ram_gib * 1024**3) - static_b - kv_b - mtp_b - int(headroom_gib * 1024**3)
    total_slots = max(0, avail // EXPERT_BYTES)
    per_layer = total_slots / MOE_LAYERS
    pct = 100.0 * per_layer / EXPERTS_PER_LAYER
    return static_b, kv_b, mtp_b, avail, total_slots, per_layer, pct

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=65536)
    args = ap.parse_args()
    print(f"Mistral 5 Flash (422B-A24B) Moonshine Zero-Swap Budget (ctx={args.ctx:,} tok)")
    print(f"{'Profile':32s} | {'Static':>7s} | {'KV+GDP':>7s} | {'MTP':>6s} | {'Cache':>7s} | {'Slots/L':>8s} | {'%512':>6s}")
    print("-" * 88)
    for name, ram, q8, mtp, hr in [
        ("Strix 128G BF16",       128, False, "none", 12.0),
        ("Strix 128G BF16+MTP",   128, False, "q4k",  12.0),
        ("Strix 128G Q8",         128, True,  "none", 12.0),
        ("Strix 128G Q8+MTP",     128, True,  "q4k",  12.0),
        ("Gorgon Halo 192G BF16",      192, False, "none", 14.0),
        ("Gorgon Halo 192G BF16+MTP",  192, False, "q4k",  14.0),
        ("Gorgon Halo 192G Q8",        192, True,  "none", 14.0),
        ("Gorgon Halo 192G Q8+MTP",    192, True,  "q4k",  14.0),
    ]:
        sb, kb, mb, av, ts, pl, pct = plan(ram, args.ctx, q8, mtp, hr)
        print(f"{name:32s} | {sb/1024**3:6.2f}G | {kb/1024**3:6.2f}G | {mb/1024**3:5.2f}G | "
              f"{av/1024**3:6.2f}G | {pl:8.1f} | {pct:5.1f}%")

if __name__ == "__main__":
    main()

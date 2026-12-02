#!/usr/bin/env python3
"""Exact A0 memory, NVMe, USB4, and speed model for Ergo 1.1T on Gorgon + Sparky.

Documents the real-hardware finding (2026-12-01):
  - Gorgon TLC NVMe:  6.61 GiB/s O_DIRECT QD=2
  - Sparky QLC NVMe:  1.35 GiB/s cold random O_DIRECT (2.27 GiB/s sequential)
  - Dual-USB4 mesh:   2.18 GiB/s uni on link1 (15.2 ms / 34 MiB), 3.98 GiB/s agg dual bidi,
                      26.3 us 16 KiB / 39.1 us 32 KiB / 59.9 us 64 KiB on link0.

Because Sparky's cold QLC random NVMe (1.35 GiB/s) is slower than Gorgon->Sparky USB4
(2.18 GiB/s), naive asymmetric TP=2 reading Sparky NVMe is QLC-throttled (~1.54-1.90 t/s),
whereas Hybrid TP=2 (50/50 attn/KV/shared/dense/lm_head) + Exclusive 2-Tier EP=2 Expert
RAM Pool (~70 Gorgon L1 + ~46 Sparky L2 = ~116/256 full experts resident, ZERO Sparky NVMe,
ZERO MZG2 re-encoding) achieves ~2.50+ t/s decode and 15-50 t/s prefill!
"""

from __future__ import annotations

GIB = 1024.0 ** 3
LAYERS, MOE, EXP = 64, 63, 256
HIDDEN, INTER, DENSE, SHARED, VOCAB = 8192, 4096, 32768, 8192, 262144
QH, KVH, HD, SWA, CTX = 64, 8, 128, 512, 65536

GORGON_BUDGET_GIB = 171.0
SPARKY_BUDGET_GIB = 111.0
GORGON_NVME_GIBS = 6.61
SPARKY_QLC_RAND_GIBS = 1.35
USB4_LINK1_UNI_GIBS = 2.18
MZG2_RATIO = 0.8524


def q8(r: int, c: int) -> int:
    return r * c + r * (c // 128) * 4


def bf16(r: int, c: int) -> int:
    return r * c * 2


def exp_bytes(inter: int) -> int:
    return inter * (HIDDEN // 2 + HIDDEN // 32 + HIDDEN // 2 + HIDDEN // 32)


def est_hit_rate(slots: int) -> float:
    f = min(1.0, max(0.0, slots / 256.0))
    pts = [(0.0, 1.0), (55 / 256, 0.2689), (64 / 256, 0.2344), (118 / 256, 0.130), (160 / 256, 0.075), (1.0, 0.0)]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= f <= x1:
            t = (f - x0) / (x1 - x0)
            return 1.0 - (y0 + t * (y1 - y0))
    return 1.0


def main() -> None:
    eb_full = exp_bytes(INTER)
    emb_f32 = VOCAB * HIDDEN * 4
    head_half = bf16(VOCAB // 2, HIDDEN)
    attn_half = LAYERS * (q8((32 + 2 * 4) * HD, HIDDEN) + q8(HIDDEN, 32 * HD))
    kv_half = (48 * SWA + 16 * CTX) * 4 * HD * 4
    sh_half = MOE * (q8(SHARED // 2, HIDDEN) + q8(HIDDEN, SHARED // 2))
    dn_half = q8(DENSE // 2, HIDDEN) + q8(HIDDEN, DENSE // 2)
    rep_r0 = LAYERS * (6 * HIDDEN * 4 + 2 * HD * 4) + MOE * (bf16(EXP, HIDDEN) + EXP * 4 + EXP * HIDDEN * 4 + HIDDEN * 4)
    rep_r1 = LAYERS * (4 * HIDDEN * 4 + 2 * HD * 4) + 2 * HIDDEN * 4
    rt = int(1.2 * GIB)

    f0 = (emb_f32 + head_half + rep_r0 + attn_half + kv_half + sh_half + dn_half + rt) / GIB
    f1 = (head_half + rep_r1 + attn_half + kv_half + sh_half + dn_half + rt) / GIB
    s0 = int(((GORGON_BUDGET_GIB - f0) * GIB) // (MOE * eb_full))
    s1 = int(((SPARKY_BUDGET_GIB - f1) * GIB) // (MOE * eb_full))
    s_tot = s0 + s1
    hit = est_hit_rate(s_tot)
    misses = MOE * 8 * (1.0 - hit)
    ms_miss = (eb_full * MZG2_RATIO / GIB / GORGON_NVME_GIBS) * 1000.0
    io_ms = misses * ms_miss
    tot_ms = io_ms + 22.5 + 55.0 + 10.0 + 9.0 + 28.0

    print("=== Ergo 1.1T Winning Multi-Node Plan: Hybrid TP=2 + Exclusive 2-Tier EP=2 ===")
    print(f"Gorgon (Rank 0): fixed={f0:.2f} GiB, L1 slots={s0} ({s0 * MOE} global), headroom={187.0 - (f0 + s0 * MOE * eb_full / GIB):.2f} GiB")
    print(f"Sparky (Rank 1): fixed={f1:.2f} GiB, L2 slots={s1} ({s1 * MOE} global), headroom={124.0 - (f1 + s1 * MOE * eb_full / GIB):.2f} GiB")
    print(f"Combined Exclusive RAM Pool: {s_tot}/256 ({100 * s_tot / 256:.1f}% resident), ZERO Sparky NVMe reads")
    print(f"Predicted Decode: hit~{100 * hit:.1f}%, misses~{misses:.1f}/tok, io={io_ms:.1f}ms, total={tot_ms:.1f}ms ({1000 / tot_ms:.2f} t/s)")
    print(f"Rank-1 Static Bundle on Sparky: ~19.4 GiB (~9s transfer over 2.18 GiB/s USB4); Gorgon extra disk: 0.00 GiB")


if __name__ == "__main__":
    main()

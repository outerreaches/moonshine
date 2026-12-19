#!/usr/bin/env python3
"""Fit exact centered Logit-Res r=32 Delta=1.0 tables (ER32 v1) from ergo_rlens_bench --dump-calib."""
import struct
import sys
import time
import numpy as np

H = 8192
E = 256

def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)

def f32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    u32 = u32 + 0x7FFF + lsb
    return (u32 >> 16).astype(np.uint16)

def main() -> int:
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <dump_calib.bin> <out_r32.bin> [rank=32] [lam_rel=0.01]", file=sys.stderr)
        return 2
    in_path, out_path = sys.argv[1], sys.argv[2]
    rank = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    lam_rel = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-2

    rec_dt = np.dtype([
        ("layer", "<u4"),
        ("h_bf16", "<u2", (H,)),
        ("z_raw", "<f4", (E,)),
        ("z_true", "<f4", (E,)),
    ])
    t0 = time.time()
    raw = np.fromfile(in_path, dtype=rec_dt)
    print(f"Loaded {len(raw)} records from {in_path} ({raw.nbytes / 1e6:.1f} MB) in {time.time() - t0:.2f}s")

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", 0x32335245, 1, rank, H))
        cs, r2_raws, r2_r0s, r2_r32s = [], [], [], []
        for layer in range(2, 64):
            idx = np.where(raw["layer"] == layer)[0]
            X = bf16_to_f32(raw["h_bf16"][idx]).astype(np.float64)
            Z0 = raw["z_raw"][idx].astype(np.float64)
            Zt = raw["z_true"][idx].astype(np.float64)
            N = X.shape[0]
            mu_x, mu_z0, mu_zt = X.mean(axis=0), Z0.mean(axis=0), Zt.mean(axis=0)
            Xc, Z0c, Ztc = X - mu_x, Z0 - mu_z0, Zt - mu_zt

            denom = float(np.sum(Z0c * Z0c))
            c = float(np.sum(Z0c * Ztc) / denom) if denom > 1e-12 else 1.0
            D = Ztc - c * Z0c

            K = Xc @ Xc.T
            lam = lam_rel * (float(np.trace(K)) / max(1, N))
            K.flat[::N + 1] += lam
            alpha = np.linalg.solve(K, D)
            W_res = alpha.T @ Xc

            U, S, Vt = np.linalg.svd(W_res, full_matrices=False)
            A = (U[:, :rank] * S[:rank]).astype(np.float32)
            V_bf16 = f32_to_bf16_rne(Vt[:rank, :].astype(np.float32))
            V_q = bf16_to_f32(V_bf16).astype(np.float64)
            b_eff = (mu_zt - c * mu_z0 - A.astype(np.float64) @ (V_q @ mu_x)).astype(np.float32)

            pred_r32 = c * Z0 + (X @ V_q.T) @ A.T + b_eff[None, :]
            ss_tot = float(np.sum(Ztc * Ztc)) + 1e-12
            r2_raws.append(1.0 - float(np.sum((Zt - Z0) ** 2)) / ss_tot)
            r2_r0s.append(1.0 - float(np.sum((Zt - (c * Z0 + (mu_zt - c * mu_z0))) ** 2)) / ss_tot)
            r2_r32s.append(1.0 - float(np.sum((Zt - pred_r32) ** 2)) / ss_tot)
            cs.append(c)

            f.write(struct.pack("<f", float(c)))
            f.write(np.ascontiguousarray(b_eff, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(A, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(V_bf16, dtype="<u2").tobytes())

    print(f"Wrote {out_path} in {time.time() - t0:.1f}s | mean c={np.mean(cs):.3f} | "
          f"train R2: raw={np.mean(r2_raws):.3f} r0={np.mean(r2_r0s):.3f} r32={np.mean(r2_r32s):.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

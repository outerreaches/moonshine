#!/usr/bin/env python3
"""Slice compact Rank-1 static SafeTensors for Sparky from Gorgon's Ergo-MZG2 bundle.

Produces `model-static-r1.safetensors` (~19.4 GiB for 64 layers, ~2.8 GiB for 4 layers)
containing ONLY Rank 1's 50% TP=2 static projections (pre-oriented [out, in] so Sparky
never needs CPU transpose at load time) + per-layer attention/L0 norms + output.weight[131072:].
Zero MZG2 expert files are duplicated or re-encoded!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HIDDEN = 8192
HEAD_DIM = 128
Q_HEADS = 64
KV_HEADS = 8
DENSE_INTER = 32768
SHARED_INTER = 8192
VOCAB = 262144


def load_safetensors_header(path: Path) -> Tuple[dict, int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def read_u16_2d(mm: mmap.mmap, data_off: int, meta: dict, rows: int, cols: int) -> np.ndarray:
    s, e = meta["data_offsets"]
    assert (e - s) == rows * cols * 2, f"size mismatch: {e-s} vs {rows*cols*2}"
    return np.frombuffer(mm, dtype=np.uint16, count=rows * cols, offset=data_off + s).reshape(rows, cols)


def read_raw(mm: mmap.mmap, data_off: int, meta: dict) -> bytes:
    s, e = meta["data_offsets"]
    return mm[data_off + s : data_off + e]


def build_r1_static(src_bundle: Path, dst_dir: Path, max_layers: int) -> None:
    t0 = time.perf_counter()
    src_st = src_bundle / "model-static.safetensors"
    src_cfg = src_bundle / "config.json"
    if not src_st.exists():
        raise FileNotFoundError(f"missing {src_st}")
    if not src_cfg.exists():
        raise FileNotFoundError(f"missing {src_cfg}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg_bytes = src_cfg.read_bytes()
    (dst_dir / "config.json").write_bytes(cfg_bytes)
    model_sha256 = hashlib.sha256(cfg_bytes).hexdigest()

    hdr, data_off = load_safetensors_header(src_st)

    # Plan output tensors (name, dtype, shape, byte_len)
    plan: List[Tuple[str, str, List[int], int]] = []
    if "norm.weight" in hdr:
        plan.append(("norm.weight", "F32", [HIDDEN], HIDDEN * 4))
    if "output.weight" in hdr:
        plan.append(("output.weight", "BF16", [VOCAB // 2, HIDDEN], (VOCAB // 2) * HIDDEN * 2))

    for l in range(max_layers):
        plan.append((f"layers.{l}.attention_norm.weight", "F32", [HIDDEN], HIDDEN * 4))
        plan.append((f"layers.{l}.attention.wqkv.weight", "BF16", [5120, HIDDEN], 5120 * HIDDEN * 2))
        plan.append((f"layers.{l}.attention.q_norm.weight", "F32", [HEAD_DIM], HEAD_DIM * 4))
        plan.append((f"layers.{l}.attention.k_norm.weight", "F32", [HEAD_DIM], HEAD_DIM * 4))
        plan.append((f"layers.{l}.attention.wo.weight", "BF16", [HIDDEN, HIDDEN // 2], HIDDEN * (HIDDEN // 2) * 2))
        plan.append((f"layers.{l}.post_attention_norm.weight", "F32", [HIDDEN], HIDDEN * 4))
        plan.append((f"layers.{l}.post_attention_residual.scale", "F32", [HIDDEN], HIDDEN * 4))
        plan.append((f"layers.{l}.ffn_norm.weight", "F32", [HIDDEN], HIDDEN * 4))
        if l == 0:
            plan.append((f"layers.{l}.post_ffn_norm.weight", "F32", [HIDDEN], HIDDEN * 4))
            plan.append((f"layers.{l}.post_ffn_residual.scale", "F32", [HIDDEN], HIDDEN * 4))
            plan.append((f"layers.{l}.feed_forward.up.weight", "BF16", [DENSE_INTER // 2, HIDDEN], (DENSE_INTER // 2) * HIDDEN * 2))
            plan.append((f"layers.{l}.feed_forward.down.weight", "BF16", [HIDDEN, DENSE_INTER // 2], HIDDEN * (DENSE_INTER // 2) * 2))
        else:
            # Stored ALREADY transposed [out, in] for zero-transpose Sparky load!
            plan.append((f"layers.{l}.feed_forward.shared_up_proj", "BF16", [SHARED_INTER // 2, HIDDEN], (SHARED_INTER // 2) * HIDDEN * 2))
            plan.append((f"layers.{l}.feed_forward.shared_down_proj", "BF16", [HIDDEN, SHARED_INTER // 2], HIDDEN * (SHARED_INTER // 2) * 2))

    out_hdr: Dict[str, object] = {
        "__metadata__": {
            "format": "moonshine-ergo-tp2-r1-static-v1",
            "active_layers": str(max_layers),
            "model_config_sha256": model_sha256,
            "shared_pretransposed": "1",
        }
    }
    cur = 0
    for name, dtype, shape, nbytes in plan:
        out_hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cur, cur + nbytes],
        }
        cur += nbytes

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    out_path = dst_dir / "model-static-r1.safetensors"
    tmp_path = dst_dir / "model-static-r1.safetensors.tmp"
    hasher = hashlib.sha256()

    print(f"Building {out_path} ({max_layers} layers, {cur / (1024**3):.2f} GiB payload)...")
    with open(src_st, "rb") as sf, open(tmp_path, "wb") as df:
        mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
            df.write(prefix)
            hasher.update(prefix)

            def write_chunk(buf: bytes | memoryview) -> None:
                df.write(buf)
                hasher.update(buf)

            if "norm.weight" in hdr:
                write_chunk(read_raw(mm, data_off, hdr["norm.weight"]))
            if "output.weight" in hdr:
                w = read_u16_2d(mm, data_off, hdr["output.weight"], VOCAB, HIDDEN)
                # Stream in 8192-row blocks to keep host RAM tiny
                for r0 in range(VOCAB // 2, VOCAB, 8192):
                    blk = np.ascontiguousarray(w[r0 : r0 + 8192, :]).tobytes()
                    write_chunk(blk)
                del w

            for l in range(max_layers):
                write_chunk(read_raw(mm, data_off, hdr[f"layers.{l}.attention_norm.weight"]))

                # wqkv [10240, 8192] -> Rank 1 takes Q[4096:8192], K[8704:9216], V[9728:10240]
                wqkv = read_u16_2d(mm, data_off, hdr[f"layers.{l}.attention.wqkv.weight"], 10240, HIDDEN)
                write_chunk(np.ascontiguousarray(wqkv[4096:8192, :]).tobytes())
                write_chunk(np.ascontiguousarray(wqkv[8704:9216, :]).tobytes())
                write_chunk(np.ascontiguousarray(wqkv[9728:10240, :]).tobytes())

                write_chunk(read_raw(mm, data_off, hdr[f"layers.{l}.attention.q_norm.weight"]))
                write_chunk(read_raw(mm, data_off, hdr[f"layers.{l}.attention.k_norm.weight"]))

                # wo [8192, 8192] -> Rank 1 takes cols [4096:8192]
                wo = read_u16_2d(mm, data_off, hdr[f"layers.{l}.attention.wo.weight"], HIDDEN, HIDDEN)
                write_chunk(np.ascontiguousarray(wo[:, 4096:8192]).tobytes())

                write_chunk(read_raw(mm, data_off, hdr[f"layers.{l}.post_attention_norm.weight"]))
                write_chunk(read_raw(mm, data_off, hdr[f"layers.{l}.post_attention_residual.scale"]))
                write_chunk(read_raw(mm, data_off, hdr[f"layers.{l}.ffn_norm.weight"]))

                if l == 0:
                    write_chunk(read_raw(mm, data_off, hdr["layers.0.post_ffn_norm.weight"]))
                    write_chunk(read_raw(mm, data_off, hdr["layers.0.post_ffn_residual.scale"]))
                    up = read_u16_2d(mm, data_off, hdr["layers.0.feed_forward.up.weight"], DENSE_INTER, HIDDEN)
                    write_chunk(np.ascontiguousarray(up[DENSE_INTER // 2 :, :]).tobytes())
                    dn = read_u16_2d(mm, data_off, hdr["layers.0.feed_forward.down.weight"], HIDDEN, DENSE_INTER)
                    write_chunk(np.ascontiguousarray(dn[:, DENSE_INTER // 2 :]).tobytes())
                    del up, dn
                else:
                    # Checkpoint shared_up_proj is [in=8192, out=8192] -> transpose to [out, in], take out[4096:8192]
                    su = read_u16_2d(mm, data_off, hdr[f"layers.{l}.feed_forward.shared_up_proj"], HIDDEN, SHARED_INTER)
                    write_chunk(np.ascontiguousarray(su[:, SHARED_INTER // 2 :].T).tobytes())
                    # Checkpoint shared_down_proj is [in=8192, out=8192] -> transpose to [out, in], take in[4096:8192]
                    sd = read_u16_2d(mm, data_off, hdr[f"layers.{l}.feed_forward.shared_down_proj"], SHARED_INTER, HIDDEN)
                    write_chunk(np.ascontiguousarray(sd[SHARED_INTER // 2 :, :].T).tobytes())
                    del su, sd
                del wqkv, wo

                if (l + 1) % 4 == 0 or (l + 1) == max_layers:
                    df.flush()
                    print(f"  sliced layer {l + 1}/{max_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)
                    try:
                        os.posix_fadvise(sf.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        os.posix_fadvise(df.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            df.flush()
            os.fsync(df.fileno())
        finally:
            import gc
            gc.collect()
            mm.close()

    os.replace(tmp_path, out_path)
    st_sha256 = hasher.hexdigest()
    meta_out = {
        "format": "moonshine-ergo-tp2-r1-static-v1",
        "active_layers": max_layers,
        "model_config_sha256": model_sha256,
        "static_file": "model-static-r1.safetensors",
        "static_bytes": out_path.stat().st_size,
        "static_sha256": st_sha256,
    }
    (dst_dir / "r1-manifest.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    dt = time.perf_counter() - t0
    print(f"Done: {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB, sha256={st_sha256[:16]}...) in {dt:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="Source Ergo-MZG2 bundle directory on Rank 0")
    ap.add_argument("--dst", required=True, type=Path, help="Destination dir for Rank-1 static bundle")
    ap.add_argument("--max-layers", type=int, default=64, help="Layers to slice (4 for parity, 64 for full)")
    args = ap.parse_args()
    build_r1_static(args.src, args.dst, args.max_layers)


if __name__ == "__main__":
    main()

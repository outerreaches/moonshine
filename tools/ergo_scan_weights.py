#!/usr/bin/env python3
"""Scan Ergo MXFP4 routed expert stacks for MZG2 sizing and dead-column sparsity.

Reads completed shards in a model root (works on both partial shard sets during
download and full 65-shard checkpoints). Never mutates the model directory.
"""

import argparse
import glob
import json
import math
import os
import struct
import sys

import numpy as np


def read_safetensors_header(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_off = 8 + hdr_len
    return hdr, data_off


def byte_entropy_bits(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / float(total)
    return float(-(p * np.log2(p)).sum())


def scan_layer_shard(shard_path, layer, sample_experts):
    hdr, data_off = read_safetensors_header(shard_path)
    prefix = f"layers.{layer}.feed_forward."
    names = {
        "up_pk": prefix + "up_proj",
        "up_sc": prefix + "up_proj_scale",
        "dn_pk": prefix + "down_proj",
        "dn_sc": prefix + "down_proj_scale",
    }
    for n in names.values():
        if n not in hdr:
            return None
    need_end = data_off + max(hdr[n]["data_offsets"][1] for n in names.values())
    if os.path.getsize(shard_path) < need_end:
        return None

    expert_ids = list(range(0, 256, max(1, 256 // sample_experts)))[:sample_experts]
    up_pk_ent, up_sc_ent, dn_pk_ent, dn_sc_ent = [], [], [], []
    up_sc_max_sym, dn_sc_max_sym = 0, 0
    neg_zero_nibbles = 0
    dead_cols_pct = []

    with open(shard_path, "rb") as f:
        for e in expert_ids:
            # up_proj: [256, 4096, 4096] -> 16 MiB/expert
            up_pk_off = data_off + hdr[names["up_pk"]]["data_offsets"][0] + e * 16777216
            f.seek(up_pk_off)
            up_pk = np.frombuffer(f.read(16777216), dtype=np.uint8)
            lo = up_pk & 0x0F
            hi = up_pk >> 4
            c_up = np.bincount(lo, minlength=16) + np.bincount(hi, minlength=16)
            neg_zero_nibbles += int(c_up[8])
            up_pk_ent.append(byte_entropy_bits(c_up))

            # up_proj_scale: [256, 4096, 256] -> 1 MiB/expert
            up_sc_off = data_off + hdr[names["up_sc"]]["data_offsets"][0] + e * 1048576
            f.seek(up_sc_off)
            up_sc = np.frombuffer(f.read(1048576), dtype=np.uint8)
            c_usc = np.bincount(up_sc, minlength=256)
            up_sc_max_sym = max(up_sc_max_sym, int((c_usc > 0).sum()))
            up_sc_ent.append(byte_entropy_bits(c_usc))

            # down_proj: [256, 8192, 2048] -> 16 MiB/expert (2048 packed bytes = 4096 cols)
            dn_pk_off = data_off + hdr[names["dn_pk"]]["data_offsets"][0] + e * 16777216
            f.seek(dn_pk_off)
            dn_pk = np.frombuffer(f.read(16777216), dtype=np.uint8)
            lo = dn_pk & 0x0F
            hi = dn_pk >> 4
            c_dn = np.bincount(lo, minlength=16) + np.bincount(hi, minlength=16)
            neg_zero_nibbles += int(c_dn[8])
            dn_pk_ent.append(byte_entropy_bits(c_dn))

            # Exact all-zero columns across all 8192 rows of down_proj (packed byte pairs).
            mat = dn_pk.reshape(8192, 2048)
            lo_zero = ((mat & 0x0F) == 0).all(axis=0)
            hi_zero = ((mat >> 4) == 0).all(axis=0)
            dead_cols = int(lo_zero.sum() + hi_zero.sum())
            dead_cols_pct.append(100.0 * dead_cols / 4096.0)

            # down_proj_scale: [256, 8192, 128] -> 1 MiB/expert
            dn_sc_off = data_off + hdr[names["dn_sc"]]["data_offsets"][0] + e * 1048576
            f.seek(dn_sc_off)
            dn_sc = np.frombuffer(f.read(1048576), dtype=np.uint8)
            c_dsc = np.bincount(dn_sc, minlength=256)
            dn_sc_max_sym = max(dn_sc_max_sym, int((c_dsc > 0).sum()))
            dn_sc_ent.append(byte_entropy_bits(c_dsc))

    # Weighted theoretical size ratio (16 MiB up_pk, 1 MiB up_sc, 16 MiB dn_pk, 1 MiB dn_sc).
    r_up_pk = float(np.mean(up_pk_ent)) / 4.0
    r_up_sc = float(np.mean(up_sc_ent)) / 8.0
    r_dn_pk = float(np.mean(dn_pk_ent)) / 4.0
    r_dn_sc = float(np.mean(dn_sc_ent)) / 8.0
    est_ratio = (16.0 * r_up_pk + 1.0 * r_up_sc + 16.0 * r_dn_pk + 1.0 * r_dn_sc) / 34.0

    return {
        "layer": layer,
        "sampled": len(expert_ids),
        "up_pk_pct": r_up_pk * 100.0,
        "up_sc_pct": r_up_sc * 100.0,
        "dn_pk_pct": r_dn_pk * 100.0,
        "dn_sc_pct": r_dn_sc * 100.0,
        "est_total_pct": est_ratio * 100.0,
        "up_sc_max_sym": up_sc_max_sym,
        "dn_sc_max_sym": dn_sc_max_sym,
        "neg_zero_nibbles": neg_zero_nibbles,
        "dead_cols_mean_pct": float(np.mean(dead_cols_pct)),
        "dead_cols_max_pct": float(np.max(dead_cols_pct)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sample-experts", type=int, default=16)
    args = ap.parse_args()

    print(
        f"{'Layer':>5} {'UpPk%':>6} {'UpSc%':>6} {'DnPk%':>6} {'DnSc%':>6} "
        f"{'Est%':>6} {'Save%':>6} {'UpSym':>5} {'DnSym':>5} {'DeadCol%':>9} {'Neg0':>5}"
    )
    rows = []
    for layer in range(1, 64):
        shard_num = layer + 2
        shard_path = os.path.join(args.root, f"model-{shard_num:05d}-of-00065.safetensors")
        if not os.path.isfile(shard_path):
            continue
        # Skip incomplete files still being downloaded (MoE shards are ~9.2 GB).
        if os.path.getsize(shard_path) < 8_500_000_000:
            continue
        r = scan_layer_shard(shard_path, layer, args.sample_experts)
        if not r:
            continue
        rows.append(r)
        print(
            f"{r['layer']:5d} {r['up_pk_pct']:6.1f} {r['up_sc_pct']:6.1f} "
            f"{r['dn_pk_pct']:6.1f} {r['dn_sc_pct']:6.1f} "
            f"{r['est_total_pct']:6.1f} {100.0 - r['est_total_pct']:6.1f} "
            f"{r['up_sc_max_sym']:5d} {r['dn_sc_max_sym']:5d} "
            f"{r['dead_cols_mean_pct']:8.2f}% {r['neg_zero_nibbles']:5d}",
            flush=True,
        )

    if rows:
        mean_est = sum(r["est_total_pct"] for r in rows) / len(rows)
        mean_dead = sum(r["dead_cols_mean_pct"] for r in rows) / len(rows)
        max_up_sym = max(r["up_sc_max_sym"] for r in rows)
        max_dn_sym = max(r["dn_sc_max_sym"] for r in rows)
        tot_neg0 = sum(r["neg_zero_nibbles"] for r in rows)
        print("-" * 82)
        print(
            f"Scanned {len(rows)} layers ({args.sample_experts} experts/layer): "
            f"mean Est={mean_est:.2f}% (save {100.0 - mean_est:.2f}%), "
            f"maxSym up_sc={max_up_sym} dn_sc={max_dn_sym}, "
            f"mean dead_cols={mean_dead:.2f}%, total -0.0 nibbles={tot_neg0}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Controlled Phase-2 FP8-vs-MXFP4 (or Hybrid FP8/MXFP4) KLD Gate for inclusionAI/Ling-3.3-flash.

Runs tools/ling33_bench --dump-logits on an identical multi-domain prompt suite
(reasoning/math, Python/C++ code, factual/general, CJK/multilingual, long-context needle)
against:
  1) Reference bundle: Phase 1 Lossless Native FP8 (F8_E4M3 + F32 weight_scale_inv)
  2) Candidate bundle: Phase 2 MXFP4 routed experts (or Hybrid FP8/MXFP4)

Computes exact double-precision KL divergence D_KL(P_ref || P_cand), reverse KLD,
top-1 exact agreement, top-5 overlap, cosine similarity, and max abs logit delta.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


DEFAULT_PROMPTS: List[Tuple[str, str]] = [
    ("math_basic", "Compute the exact value of (17 * 23) + (41 * 19) - 108 step by step."),
    ("math_number_theory", "Prove that there are infinitely many primes congruent to 3 modulo 4."),
    ("code_python", "Write a Python function to find the longest strictly increasing subsequence in O(n log n) time."),
    ("code_cpp", "Explain the memory ordering guarantees of std::memory_order_acquire and std::memory_order_release in C++17."),
    ("systems_gpu", "Why is coalesced memory access critical for GEMV kernels on AMD RDNA3.5 GPUs?"),
    ("factual_history", "Summarize the key scientific discoveries of the 1919 Eddington solar eclipse expedition."),
    ("logic_puzzle", "Three boxes are labeled Apples, Oranges, and Both. Every label is wrong. How can you relabel all three by drawing one fruit?"),
    ("cjk_zh", "请用简洁的中文解释什么是多头潜在注意力（MLA）及其在长上下文推理中的显存优势。"),
    ("json_extract", "Return a JSON object with keys city, country, population_millions for Tokyo, Paris, and Cairo."),
    ("debugging", "A ring buffer of size 2048 wraps indices using (pos & 2047). What bug occurs if you resize it to 3000 without changing the mask?"),
    ("creative", "Write a concise four-line poem about a lighthouse beam cutting through winter fog."),
    ("sql_query", "Write a SQL query returning the top 3 departments by average salary where employee count >= 5."),
]


def softmax_f64(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    ex = np.exp(x)
    s = np.sum(ex)
    log_p = x - math.log(s)
    p = ex / s
    return p, log_p


def compute_metrics(ref_logits: np.ndarray, cand_logits: np.ndarray) -> Dict[str, float]:
    if not np.isfinite(ref_logits).all() or not np.isfinite(cand_logits).all():
        raise ValueError("non-finite logits passed to compute_metrics")
    p_ref, log_p_ref = softmax_f64(ref_logits)
    p_cand, log_p_cand = softmax_f64(cand_logits)

    # Exact D_KL(P_ref || P_cand) and reverse D_KL(P_cand || P_ref)
    kl_fwd = float(np.sum(p_ref * (log_p_ref - log_p_cand)))
    kl_rev = float(np.sum(p_cand * (log_p_cand - log_p_ref)))

    top5_ref = np.argsort(-ref_logits)[:5]
    top5_cand = np.argsort(-cand_logits)[:5]
    top1_eq = 1.0 if int(top5_ref[0]) == int(top5_cand[0]) else 0.0
    top5_ov = len(set(top5_ref.tolist()) & set(top5_cand.tolist())) / 5.0

    cos = float(
        np.dot(ref_logits.astype(np.float64), cand_logits.astype(np.float64))
        / (np.linalg.norm(ref_logits.astype(np.float64)) * np.linalg.norm(cand_logits.astype(np.float64)) + 1e-18)
    )
    max_diff = float(np.max(np.abs(ref_logits - cand_logits)))
    return {
        "kl_fwd": kl_fwd,
        "kl_rev": kl_rev,
        "top1_match": top1_eq,
        "top5_overlap": top5_ov,
        "logit_cos": cos,
        "max_abs_diff": max_diff,
        "ref_top1": int(top5_ref[0]),
        "cand_top1": int(top5_cand[0]),
    }


def run_batch_logits(
    bench_bin: Path,
    bundle_dir: Path,
    prompts_file: Path,
    slots: int,
    ctx: int,
    out_dir: Path,
    n_prompts: int,
) -> List[np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(bench_bin),
        "--bundle", str(bundle_dir),
        "--slots", str(slots),
        "--ctx", str(ctx),
        "--kld-prompts", str(prompts_file),
        "--kld-out-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"bench batch KLD failed ({res.returncode})")
    actual_files = sorted(out_dir.glob("prompt_*.bin"))
    if len(actual_files) != n_prompts:
        raise RuntimeError(
            f"expected {n_prompts} prompt logit files in {out_dir}, found {len(actual_files)}"
        )
    expected_bytes = 157184 * np.dtype(np.float32).itemsize
    out = []
    for i in range(n_prompts):
        p = out_dir / f"prompt_{i:03d}.bin"
        if p.stat().st_size != expected_bytes:
            raise RuntimeError(f"unexpected logit file length {p.stat().st_size} in {p} (expected {expected_bytes})")
        arr = np.fromfile(p, dtype=np.float32)
        if arr.size != 157184:
            raise RuntimeError(f"unexpected logits size {arr.size} in {p}")
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite logits in {p}")
        out.append(arr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Ling-3.3-flash FP8 vs MXFP4/Hybrid KLD evaluation")
    ap.add_argument("--bench", type=Path, default=Path("tools/ling33_bench"))
    ap.add_argument("--ref-bundle", type=Path, required=True, help="Phase 1 Lossless FP8 bundle")
    ap.add_argument("--cand-bundle", type=Path, required=True, help="Phase 2 MXFP4 or Hybrid bundle")
    ap.add_argument("--ref-slots", type=int, default=80)
    ap.add_argument("--cand-slots", type=int, default=144)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--limit", type=int, default=len(DEFAULT_PROMPTS))
    ap.add_argument("--out-json", type=Path, help="Optional JSON report path")
    args = ap.parse_args()

    prompts = DEFAULT_PROMPTS[: args.limit]
    results = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pfile = td_p / "prompts.txt"
        pfile.write_text("\n".join(text.replace("\n", " ") for _, text in prompts) + "\n")
        print(f"=== Running Phase 1 reference ({args.ref_bundle}) on {len(prompts)} prompts (1 load) ===", flush=True)
        ref_list = run_batch_logits(args.bench, args.ref_bundle, pfile, args.ref_slots, args.ctx, td_p / "ref", len(prompts))
        print(f"=== Running Phase 2 candidate ({args.cand_bundle}) on {len(prompts)} prompts (1 load) ===", flush=True)
        cand_list = run_batch_logits(args.bench, args.cand_bundle, pfile, args.cand_slots, args.ctx, td_p / "cand", len(prompts))

        for idx, ((name, _), l_ref, l_cand) in enumerate(zip(prompts, ref_list, cand_list)):
            m = compute_metrics(l_ref, l_cand)
            m["name"] = name
            results.append(m)
            print(
                f"[{idx+1:02d}/{len(prompts):02d}] {name:20s} | KLD={m['kl_fwd']:.6f} "
                f"| top1={'MATCH' if m['top1_match'] else 'DIFF '} ({m['ref_top1']} vs {m['cand_top1']}) "
                f"| top5={m['top5_overlap']*100:.0f}% | cos={m['logit_cos']:.6f}",
                flush=True,
            )

    klds = np.array([r["kl_fwd"] for r in results], dtype=np.float64)
    top1 = float(np.mean([r["top1_match"] for r in results]))
    top5 = float(np.mean([r["top5_overlap"] for r in results]))
    summary = {
        "n_prompts": len(results),
        "ref_bundle": str(args.ref_bundle),
        "cand_bundle": str(args.cand_bundle),
        "mean_kld": float(np.mean(klds)),
        "median_kld": float(np.median(klds)),
        "p95_kld": float(np.percentile(klds, 95)),
        "max_kld": float(np.max(klds)),
        "top1_agreement": top1,
        "top5_overlap": top5,
        "per_prompt": results,
    }
    print("\n=== KLD GATE SUMMARY ===")
    print(
        f"mean_KLD={summary['mean_kld']:.6f} | median_KLD={summary['median_kld']:.6f} | "
        f"max_KLD={summary['max_kld']:.6f} | top1={top1*100:.1f}% | top5={top5*100:.1f}%"
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(f"wrote report -> {args.out_json}")


if __name__ == "__main__":
    main()

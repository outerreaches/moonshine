#!/usr/bin/env python3
"""Offline Phase 3 analyzer for Ergo decode route traces (--route-trace CSV).

Evaluates:
  1. Cache policies across slot capacities C:
       - LRU (production baseline)
       - Decayed-LFU (ML4-style half-life decay, online)
       - Belady OPT (full-trace oracle upper bound, non-promotable)
  2. Amazon-FMR/Ergo-dspark I/O break-even screen:
       Measures exact U(K+1)/m (unique uncached experts across a (K+1)-token
       verify window divided by single-token uncached misses m) for K=2,3,4,6,8.
       DSpark only wins when expected accepted tokens clearly exceed U(K+1)/m
       plus draft latency overhead (~15-20 ms).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import csv
import math
from pathlib import Path


def load_trace(path: Path) -> dict[int, list[tuple[int, ...]]]:
    """Return layer -> list of top-8 expert ID tuples in step order."""
    by_layer: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["phase"] != "decode":
                continue
            layer = int(row["layer"])
            ids = tuple(int(row[f"e{k}"]) for k in range(8))
            by_layer[layer].append(ids)
    return dict(by_layer)


def replay_lru(batches: list[tuple[int, ...]], cap: int) -> tuple[int, int, list[set[int]]]:
    cache: OrderedDict[int, None] = OrderedDict()
    hits = misses = 0
    snapshots: list[set[int]] = []
    for batch in batches:
        snapshots.append(set(cache.keys()))
        bset = set(batch)
        batch_misses = []
        for e in batch:
            if e in cache:
                hits += 1
                cache.move_to_end(e)
            else:
                misses += 1
                batch_misses.append(e)
        for e in batch_misses:
            if cap == 0:
                continue
            if len(cache) >= cap:
                # Never evict a member of the current batch.
                for k in list(cache.keys()):
                    if k not in bset:
                        del cache[k]
                        break
            if len(cache) < cap:
                cache[e] = None
    return hits, misses, snapshots


def replay_decayed_lfu(
    batches: list[tuple[int, ...]], cap: int, half_life: float = 32.0
) -> tuple[int, int]:
    decay = 0.5 ** (1.0 / half_life)
    scores: dict[int, float] = defaultdict(float)
    resident: set[int] = set()
    hits = misses = 0
    for batch in batches:
        for k in list(scores.keys()):
            scores[k] *= decay
        bset = set(batch)
        batch_misses = []
        for e in batch:
            scores[e] += 1.0
            if e in resident:
                hits += 1
            else:
                misses += 1
                batch_misses.append(e)
        for e in batch_misses:
            if cap == 0:
                continue
            if len(resident) >= cap:
                victims = [k for k in resident if k not in bset]
                if victims:
                    victim = min(victims, key=lambda k: (scores[k], k))
                    resident.remove(victim)
            if len(resident) < cap:
                resident.add(e)
    return hits, misses


def replay_belady(batches: list[tuple[int, ...]], cap: int) -> tuple[int, int]:
    # Precompute next occurrence step for each (step, expert).
    n = len(batches)
    next_use: list[dict[int, int]] = [{} for _ in range(n)]
    future: dict[int, int] = {}
    for t in range(n - 1, -1, -1):
        next_use[t] = dict(future)
        for e in batches[t]:
            future[e] = t

    resident: set[int] = set()
    hits = misses = 0
    for t, batch in enumerate(batches):
        bset = set(batch)
        batch_misses = []
        for e in batch:
            if e in resident:
                hits += 1
            else:
                misses += 1
                batch_misses.append(e)
        for e in batch_misses:
            if cap == 0:
                continue
            if len(resident) >= cap:
                victims = [k for k in resident if k not in bset]
                if victims:
                    victim = max(victims, key=lambda k: (next_use[t].get(k, 10**9), k))
                    resident.remove(victim)
            if len(resident) < cap:
                resident.add(e)
    return hits, misses


def dspark_breakeven(
    by_layer: dict[int, list[tuple[int, ...]]], cap: int, ks: tuple[int, ...] = (2, 3, 4, 6, 8)
) -> dict[int, tuple[float, float, float]]:
    """Return K -> (mean single-tok misses m, mean block unique misses U(K+1), ratio U(K+1)/m)."""
    # Use steady-state LRU snapshots from the second half of the trace (or full if short).
    per_k_u = {k: 0 for k in ks}
    per_k_m = {k: 0 for k in ks}
    per_k_cnt = {k: 0 for k in ks}

    for _layer, batches in sorted(by_layer.items()):
        _h, _m, snaps = replay_lru(batches, cap)
        n = len(batches)
        start = n // 4 if n >= 32 else 0
        for k in ks:
            win = k + 1
            for t in range(start, n - win + 1):
                res = snaps[t]
                m1 = sum(1 for e in batches[t] if e not in res)
                union_miss = set()
                for j in range(win):
                    for e in batches[t + j]:
                        if e not in res:
                            union_miss.add(e)
                per_k_m[k] += m1
                per_k_u[k] += len(union_miss)
                per_k_cnt[k] += 1

    out = {}
    for k in ks:
        c = max(1, per_k_cnt[k])
        m = per_k_m[k] / c
        u = per_k_u[k] / c
        ratio = (u / m) if m > 0 else float("inf")
        out[k] = (m, u, ratio)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Ergo route trace for cache policies & DSpark")
    ap.add_argument("trace_csv", type=Path)
    ap.add_argument("--caps", default="36,48,53,55,64")
    ap.add_argument("--half-life", type=float, default=32.0)
    args = ap.parse_args()

    by_layer = load_trace(args.trace_csv)
    if not by_layer:
        print("No decode rows found in trace.")
        return 1
    steps = min(len(v) for v in by_layer.values())
    print(f"Loaded {args.trace_csv}: {len(by_layer)} MoE layers, {steps} decode steps")

    caps = [int(x) for x in args.caps.split(",") if x.strip()]
    print("\n=== 1. Cache Policy Replay (Hit Rate %) ===")
    print(f"{'Slots':>6} {'Res%':>6} {'LRU%':>8} {'DLFU%':>8} {'Belady%':>9} {'DLFU-LRU':>9}")
    for cap in caps:
        lru_h = lru_m = dlfu_h = dlfu_m = opt_h = opt_m = 0
        for batches in by_layer.values():
            h, m, _ = replay_lru(batches, cap)
            lru_h += h; lru_m += m
            h, m = replay_decayed_lfu(batches, cap, args.half_life)
            dlfu_h += h; dlfu_m += m
            h, m = replay_belady(batches, cap)
            opt_h += h; opt_m += m
        tot = max(1, lru_h + lru_m)
        p_lru = 100.0 * lru_h / tot
        p_dlfu = 100.0 * dlfu_h / tot
        p_opt = 100.0 * opt_h / tot
        print(
            f"{cap:6d} {100.0 * cap / 256.0:5.1f}% {p_lru:7.2f}% "
            f"{p_dlfu:7.2f}% {p_opt:8.2f}% {p_dlfu - p_lru:+8.2f}%"
        )

    print("\n=== 2. Amazon-FMR/Ergo-dspark I/O Break-Even Screen (U(K+1)/m) ===")
    for cap in (53, 55, 64):
        if cap not in caps:
            continue
        res = dspark_breakeven(by_layer, cap)
        print(f"Capacity = {cap}/256 slots:")
        print(f"  {'K':>3} {'m(1tok)':>9} {'U(K+1)':>9} {'BreakEven(U/m)':>16} {'MaxGain@(K+1)':>14}")
        for k, (m, u, ratio) in res.items():
            max_gain = (k + 1) / ratio if ratio > 0 else 0.0
            print(f"  {k:3d} {m:9.2f} {u:9.2f} {ratio:16.2f} {max_gain:13.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

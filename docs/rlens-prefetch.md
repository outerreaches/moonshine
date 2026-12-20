# Residual R-Lens Speculative Expert Prefetching (Kimi K3.1 Pro)

Moonshine includes an **opt-in, strictly bit-exact** speculative NVMe expert prefetcher for the **Kimi K3.1 Pro** lane (`k3_rlens_math.{h,c}`, `k3_engine_rlens.inc`, `tests/test_k3_rlens.c`, `tools/k3_rlens_bench.c`).

> **Hard invariant (`0.000000` output drift):** Speculative reads land in a dedicated, non-evicting `io_uring` prefetch ring (`pf_ring`) and never mutate `k3_expert_cache` LRU residency on false prefetches. True downstream routing, MZG2 per-rank GPU integrity checks (`mzg2_errors_device`), and deterministic MXFP4 GEMV reductions run untouched.

---

## 1. Motivation & Design

Kimi K3.1 Pro routes each MoE layer *after* attention (`69` KDA + `23` DSA/MLA routed layers, `896` experts top-`16`, `~15.2 MiB` MZG2 block / `~2.08 ms` on 1× Gen4 NVMe). Because `pre_moe` (`~2.7 ms/L`) and `expert_stream` sync (`~0.71 ms/L`) run with no active NVMe reads, the SSD sits idle for `~3.4 ms/layer` (`~315 ms/tok`).

Residual R-Lens synthesizes pre-attention NVMe overlap purely in software without altering model weights:

1. **Collapsed rank-0 frozen-router transport (`330 KB`/horizon, zero extra matrices):**
   Using the model's already-resident frozen router matrix `W_gate[m]` on layer `m-1`'s post-attention normalized state (`Δ = 1.0`), the predictor applies a closed-form logit-space affine transport:
   ```text
   z_raw  = W_gate[m] @ h_post_norm[m-1]          (launched on shared_stream during layer m-1 I/O)
   z_hat  = c[m] * z_raw + b_eff[m]               (330 KB calibrated per horizon)
   score  = sigmoid(z_hat) + e_score_correction_bias[m]
   ```
   Uncached experts whose score exceeds the predicted top-16 cutoff by at least `tau` are selected up to `QD` candidates.
2. **Double-buffered 2-bank `pf_ring` (`70.2 MiB` pinned HIP-mapped RAM at `QD=2`):**
   Bank `target_layer & 1` holds odd/even layers on completely disjoint physical pages so layer `L` can submit layer `L+1`'s speculative NVMe DMA without racing GPU MZG2 decompression of layer `L`.
3. **Pre-computed host request preparation + zero-bubble NVMe tail backfill (`fire_at_inflight = 1`):**
   While layer `L` streams its demand misses, the host polls `hipEventQuery(ev_d1)`, snapshots layer `L+1`'s resident LRU set, scores candidates, and resolves NVMe offsets off the critical path. Submitting layer `L+1`'s prefetch batch when `<= 1` demand read remains in flight (`fire_at_inflight = 1`, default) keeps the NVMe drive fed across layer boundaries for `+0.55–0.94 pp` free gain at zero extra bytes read.
4. **Deterministic `AttnRes-12` boundary abstention (`l % 12 == 0`):**
   Every 12th layer resets the AttnRes block accumulator (`mean c_d1 ≈ 0.20` vs `~1.02` intra-block); the prefetcher abstains deterministically on those 7 boundary layers by default.
5. **Fail-closed `K3RL` v1 calibration format (`645 KiB`):**
   Stores both `Δ=0.5` and `Δ=1.0` tables, written atomically via temp+rename and protected by ECMA-182 CRC64. Mismatched geometry or corrupted bytes fail closed on load.

---

## 2. Build, Unit Test & Calibration

```sh
# 1. Pure-CPU math, closed-form solver, and CRC64 unit gate
make tests/test_k3_rlens && ./tests/test_k3_rlens

# 2. Build the K3.1 calibration and bit-exact benchmark harness
make tools/k3_rlens_bench

# 3. One-time 192-token closed-form calibration (~645 KiB K3RL v1 file)
./tools/k3_rlens_bench   --model /path/to/Kimi-K3.1-Pro-Moonshine-MZG2-v1   --calibrate ./k3_rlens_r0.bin --slots 54 --tokens 64

# 4. Verify 0/N token diffs, 5/5 causal state hashes, and live speedup vs OFF
./tools/k3_rlens_bench   --model /path/to/Kimi-K3.1-Pro-Moonshine-MZG2-v1   --calib ./k3_rlens_r0.bin --slots 54 --tokens 64   --arms "OFF,R0_D1:qd=2:tau=0.02:fire=1,R0_D1:qd=2:tau=0.00:fire=1"
```

---

## 3. Runtime Environment Variables (`moonshine-server` / `moonshine-chat`)

Prefetching is **disabled by default** (`MOONSHINE_RLENS_PREFETCH=off`). Set the environment variables below to enable it on K3.1 MZG2 runs:

| Variable | Default | Description |
|---|---|---|
| `MOONSHINE_RLENS_PREFETCH` | `off` | `off`, `r0_d1` (recommended), `r0_d05`, or `b1a` (`0 KB` zero-calibration `Δ=0.5` fallback) |
| `MOONSHINE_RLENS_CALIB` | *(unset)* | Path to `K3RL` v1 calibration file (required for `r0_d1` and `r0_d05`; fail-closed CRC64 check) |
| `MOONSHINE_RLENS_QD` | `2` | Max speculative prefetches per layer (`1..3`; `2` is optimal on `1×` Gen4 NVMe) |
| `MOONSHINE_RLENS_TAU` | `0.02` | Logit-score margin threshold (`0.02` = conservative default at `~1.016×` physical reads; `0.00` = higher-throughput option at `~1.05–1.06×` reads) |
| `MOONSHINE_RLENS_TAU_DSA` | `=TAU` | Optional separate threshold for the 23 DSA/MLA layers (e.g. `-0.02`) |
| `MOONSHINE_RLENS_FIRE_INFLIGHT` | `1` | Submit next-layer prefetches when `<= N` demand reads remain in flight (`1` = zero-bubble tail backfill; `0` = wait for last CQE) |
| `MOONSHINE_RLENS_L1_D05` | `0` | Set `1` to enable `Δ=0.5` fallback on layer `L=1` |
| `MOONSHINE_RLENS_BTAU` | `100.0` | Optional high-confidence `Δ=0.5` threshold for `AttnRes-12` boundaries (e.g. `0.05`) |
| `MOONSHINE_K3_CACHE_DLFU_HL` | `0` (LRU) | Optional Per-Layer Decayed-LFU half-life in tokens (`6` recommended at `54/L` or `30/L`); strictly bit-exact, reduces demand misses by `~2.3–2.7 pp` (`-5.2%` SSD reads) and stacks multiplicatively with R-Lens |

Example conservative launch (`0.963×` **net** SSD reads vs plain LRU `OFF` — less total wear while running `+14.9%` faster):

```sh
MOONSHINE_K3_CACHE_DLFU_HL=6 \
MOONSHINE_RLENS_PREFETCH=r0_d1 MOONSHINE_RLENS_CALIB=./k3_rlens_r0.bin \
  ./moonshine-server /path/to/Kimi-K3.1-Pro-Moonshine-MZG2-v1 \
  --host 127.0.0.1 --port 8080 --api-key "$MOONSHINE_API_KEY"
```

Higher-throughput option (`1.006×` net SSD reads vs LRU `OFF`, `+18.5%` pooled gain): add `MOONSHINE_RLENS_TAU=0.00`.

### Amazon Ergo 1.1T Server Environment Variables (`tools/ergo_server`)

| Variable | Default | Description |
|---|---|---|
| `MOONSHINE_ERGO_RLENS_MODE` | `off` | `off`, `r32` (recommended), or `b1b` (`0 KB` zero-calibration fallback) |
| `MOONSHINE_ERGO_RLENS_R32` | *(unset)* | Path to `ERGO_RLENS_R32` calibration file (`tools/ergo_fit_r32.py`; required for `r32`) |
| `MOONSHINE_ERGO_RLENS_TAU` | `0.035` | Margin threshold (`0.035` = `~1.021×` reads, `+12.4%`; `0.00` = `~1.069×` reads, `+16.5%`) |
| `MOONSHINE_ERGO_RLENS_PREF_FRAC` | `0.60` | 4 KiB-aligned compressed prefix fraction (`0.60` optimal with `fire=1`) |
| `MOONSHINE_ERGO_RLENS_FIRE` | `1` | Zero-bubble NVMe tail backfill threshold (`1` = submit `L+1` when `<= 1` read remains in flight) |

---

## 4. Live Silicon Verification (`192 GiB gfx1151`, `slots=54/L`, `1× Samsung 990 PRO`, `VmSwap = 0 kB`)

### Promoted `tools/k3_rlens_bench` Audit Sweep (`64` tok, unseen Raft+WAL prompt, `hit = 52.32%`, `44,916` demand misses)

Every arm below matched `OFF` with **`0/64` token diffs**, **all 5 `k3_engine_state_digest` hashes identical**, **exact `44,916/44,916` demand misses**, and **`VmSwap = 0 kB`**:

| Arm | Speed | Gain vs `OFF` | Precision (`KDA / DSA`) | `done / join` | Phys Amp | `T_lead` | `ioW` (dem + pf) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OFF` (Control) | `0.5414 t/s` (`1847.0 ms`) | — | — | — | `1.000×` | — | `1459.6 + 0.0` |
| `R0_D1:qd=2:tau=0.02:fire=0` | `0.5941 t/s` (`1683.2 ms`) | `+9.77%` | `89.1%` (`88.8/90.0%`) | `4,181 / 1,891` | `1.016×` | `3.43 ms` | `1259.2 + 18.8` |
| **`R0_D1:qd=2:tau=0.02:fire=1`** *(default)* | **`0.5973 t/s`** (`1674.3 ms`) | **`+10.32%`** | **`89.1%`** (`88.8/90.0%`) | `4,162 / 1,910` | **`1.016×`** | `5.50 ms` | `1258.0 + 18.2` |
| `R0_D1:qd=2:tau=0.00:fire=0` | `0.6090 t/s` (`1642.1 ms`) | `+12.48%` | `77.3%` (`75.9/80.9%`) | `4,854 / 3,372` | `1.054×` | `3.44 ms` | `1213.0 + 37.2` |
| **`R0_D1:qd=2:tau=0.00:fire=1`** *(throughput opt)* | **`0.6141 t/s`** (`1628.4 ms`) | **`+13.42%`** | `77.3%` (`75.9/80.9%`) | `5,276 / 2,950` | `1.054×` | `5.48 ms` | `1195.3 + 28.5` |
| `R0_D1:qd=2:tau=0.00:fire=2` | `0.6141 t/s` (`1628.3 ms`) | `+13.43%` | `77.3%` (`75.9/80.9%`) | `5,199 / 3,027` | `1.054×` | `7.40 ms` | `1189.1 + 29.2` |
| `R0_D1:qd=3:tau=0.00:fire=1` | `0.5923 t/s` (`1688.4 ms`) | `+9.39%` | `73.0%` (`71.6/76.6%`) | `5,225 / 6,280` | `1.095×` | `5.47 ms` | `1140.9 + 141.7` |
| `R0_D1:qd=3:tau=0.01:taud=-0.01:fire=1` | `0.5980 t/s` (`1672.3 ms`) | `+10.44%` | `80.1%` (`82.6/75.8%`) | `4,956 / 5,157` | `1.056×` | `5.46 ms` | `1156.3 + 113.3` |
| **`R0_D1:qd=2:tau=0.00:taud=-0.02:fire=1:l1=1:btau=0.05`** | **`0.6155 t/s`** (`1624.6 ms`) | **`+13.69%`** | `77.3%` (`76.2/79.9%`) | **`5,406 / 2,972`** | `1.055×` | `5.37 ms` | **`1190.0 + 28.7`** |

### Longer-Horizon Prototype Evidence (`fire=0`, same model/store, `0` token diffs, 5/5 state hashes identical, `VmSwap = 0 kB`)

| Workload (`slots=54/L`, `1× 990 PRO`) | `OFF` | `τ = +0.02` (`1.016×` reads) | `τ = 0.00` (`1.049–1.062×` reads) | Notes |
|---|---:|---:|---:|---|
| **512-tok continuous decode** (`pos 190→702`, `hit=55.35%`) | `0.5663 t/s` | **`0.6228 t/s` (`+9.98%`)** | **`0.6397 t/s` (`+12.95%`)** | Peak window `0.704 t/s`; `0/512` diffs |
| **4,863-tok prompt + 256-tok decode** (`pos 4,863→5,119`, `hit=50.29%`) | `0.5255 t/s` | **`0.5771 t/s` (`+9.82%`)** | **`0.5869 t/s` (`+11.69%`)** | Cold-cache decode (`+5.78% / +6.84%` illustrative E2E w/ `309.84 s` prefill); `0/256` diffs |


### Controlled 4-Session Counterbalanced Confirmation (`192` paired tok, `slots=54/L`, `1× 990 PRO`, `VmSwap = 0 kB`)

Thresholds were frozen on a disjoint development prompt (`dev_rust_btree`, where `B1b` at `tau=0.07` matched `R0_D1 tau=0.02`'s `~1.013×` byte budget), then confirmed across 4 unseen counterbalanced sessions (cold Go code, cold Apollo prose reversed, matched warm-24 Tools/JSON rotated, and `2,448`-tok prompt crossing `>2048` DSA rotated). All **21/21 confirmation arms** passed full **9-way bit-exact parity** (`0/48` token diffs, `5/5` state digests, ordered routes, ordered router weights, slot-by-slot committed LRU cache state, and all `163,840` BF16 logits on every token, `dr = 0.0 ms/tok`):

| Arm (`fire=1` for `Δ=1.0`, `skip=1`) | Pooled Speed | Pooled Gain | Paired Saved [95% CI, df=3] | Mean `dp95` | Phys Amp (4-sess) |
|---|---:|---:|---:|---:|---:|
| **A:** `OFF` (Control) | `0.5221 t/s` | — | — | — | `1.0000×` |
| **B:** Raw `B1b` `Δ=1.0` `QD=2` (`tau=0.07`, `0 KB`) | `0.5547 t/s` | `+6.25%` | `+112.7 ms/tok` [`+100.3, +125.0`] | `-158.7 ms` | `1.0120–1.0134×` (`1.0125×`) |
| **C:** **`r=0` `Δ=1.0` `QD=2` (`tau=0.02`, default)** | **`0.5773 t/s`** | **`+10.57%`** | **`+183.1 ms/tok`** [`+169.6, +196.6`] | **`-230.1 ms`** | **`1.0132–1.0153×`** (`1.0143×`) |
| **D:** `r=0` `Δ=0.5` `QD=2` (`tau=0.02`, common 84L) | `0.5555 t/s` | `+6.40%` | `+115.2 ms/tok` [`+108.8, +121.7`] | `-146.0 ms` | `1.0129–1.0150×` (`1.0138×`) |
| **E:** `r=0` `Δ=1.0` `QD=1` (`tau=0.02`) | `0.5587 t/s` | `+7.00%` | `+125.4 ms/tok` [`+115.7, +135.0`] | `-148.1 ms` | `1.0065–1.0074×` (`1.0072×`) |
| **C0:** **`r=0` `Δ=1.0` `QD=2` (`tau=0.00`, opt)** | **`0.5914 t/s`** | **`+13.28%`** | **`+224.5 ms/tok`** [`+217.0, +232.1`] | **`-256.5 ms`** | `1.0407–1.0513×` (`1.0458×`) |

Pairwise component isolation (4/4 sessions unanimous): `330 KB` calibration (`C vs B`) buys **`+70.4 ms/tok`** [`+65.3, +75.6`] (`+4.07%` rel. throughput) at matched `~1.013×` bytes; earlier `Δ=1.0` firing (`C vs D`) buys **`+67.9 ms/tok`** [`+60.5, +75.2`]; the 2nd speculative slot (`C vs E`) buys **`+57.7 ms/tok`** [`+52.9, +62.5`].

### Live Amazon Ergo 1.1T `Δ=1.0` Aligned Compressed Prefix Validation (`tools/ergo_rlens_bench`, `slots=58/L`, `1× 990 PRO`)

Using `ergo_worker_rlens.inc` + `tools/ergo_rlens_bench.cu` + `tools/ergo_fit_r32.py` (2-bank × 1-slot `k3_io_uring`, 4 KiB-aligned compressed prefix read + exactly-once `k3_io_uring_submit_at` suffix assembly into contiguous staging feeding unmodified `ergo_mzg2_store_launch`):
- **Live `SHADOW_D1` readiness (`-0.02%` overhead, zero speculative I/O):** `prev_miss >= 1` (`n=3,460`) = `2.759 ms` (`p10=2.514, p50=2.724, p90=3.045`); `prev_0miss` (`n=508`) = `2.243 ms` (`p10=2.227, p50=2.244, p90=2.260`).
- **3-Session Counterbalanced Confirmation (`192` paired tok across unseen Code, Prose reversed, Tools/JSON rotated; 12/12 arms `EXACT PASS`: `0/64` diffs, `maxL = 0.000000` across all `262,144` logits, `kv=OK`, `step3=OK`, `VmSwap=0`, `dr=0.0 ms/tok`):**

| Ergo Arm (`slots=58/L`, `1× 990 PRO`) | Pooled Speed | Pooled Gain | Paired Saved [95% CI, df=2] | Mean `dp95` | Phys Amp (3-sess) |
|---|---:|---:|---:|---:|---:|
| `OFF` (Control) | `1.2882 t/s` | — | — | — | `1.0000×` |
| `B1B_D1` (`0 KB`, `Pref-60%`, `tau=0.085`) | `1.3800 t/s` | `+7.13%` | `+51.6 ms/tok` [`+50.1, +53.2`] | `-72.3 ms` | `1.0221–1.0249×` (`1.0233×`) |
| **`R32_D1` (`34 MB`, `Pref-50%`, `tau=0.035`)** | **`1.4186 t/s`** | **`+10.13%`** | **`+71.4 ms/tok`** [`+68.3, +74.5`] | **`-88.1 ms`** | **`1.0156–1.0196×`** (`1.0176×`, `≤1.02×`!) |
| **`R32_D1` (`34 MB`, `Pref-60%`, `tau=0.035`)** | **`1.4314 t/s`** | **`+11.12%`** | **`+77.7 ms/tok`** [`+75.8, +79.5`] | **`-99.9 ms`** | `1.0187–1.0236×` (`1.0211×`) |
| **`R32_D1` (`34 MB`, `Pref-60%`, `tau=0.00`)** | **`1.4760 t/s`** | **`+14.58%`** | **`+98.8 ms/tok`** [`+96.0, +101.6`] | **`-109.7 ms`** | `1.0677–1.0699×` (`1.0692×`) |

`Logit-Res r=32` beats raw `B1b` by **`+26.0 ms/tok`** [`+25.5, +26.5`] (`+3.73%` rel. throughput) at `Pref-60%` and **`+19.7 ms/tok`** [`+17.9, +21.6`] even at stricter `Pref-50%` (`1.0176×` vs `1.0233×`).

### Pipeline Scheduling Pass (`fire=1` + Pre-Shared Hint + Zero-Syscall `k3_io_uring_peek`) & K3.1 DLFU Stacking

1. **Ergo 1.1T (`slots=58/L`, `1× 990 PRO`, same 3 unseen sessions `192` tok, `9/9` 6-way `EXACT PASS`: `0/64` tok, `maxL = 0.000000`, `kv=OK`, `step3=OK`, `VmSwap=0`):**
   Moving the hint GEMV ahead of the shared expert (`~0.4 ms → ~0.03 ms` readiness), reaping `pf_ring` non-blockingly via zero-syscall `k3_io_uring_peek()` inside the demand loop, and adding `fire_at_inflight=1` NVMe tail backfill (`lead` `2.55 → 5.08 ms`) pushed the exact same `Pref-60%` byte budget further with zero extra SSD reads:

| Ergo Arm (`fire=1`, `Pref-60%`, `58/L`, `1× 990 PRO`) | Pooled Speed | Pooled Gain | Paired Saved [95% CI, df=2] | S1 / S2 / S3 Gain | Mean `dp95` | Phys Amp |
|---|---:|---:|---:|---|---:|---:|
| `OFF` (Control) | `1.2861 t/s` | — | — | — | — | `1.0000×` |
| **`R32_D1` (`tau=0.035`, `Pref-60%`, `fire=1`)** | **`1.4460 t/s`** | **`+12.43%`** | **`+86.0 ms/tok`** [`+84.0, +88.0`] | `+12.59 / +12.32 / +12.39%` | **`-128.0 ms`** | **`1.0211×`** |
| **`R32_D1` (`tau=0.00`, `Pref-60%`, `fire=1`)** | **`1.4977 t/s`** | **`+16.45%`** | **`+109.8 ms/tok`** [`+108.3, +111.3`] | `+16.96 / +16.02 / +16.41%` | **`-138.2 ms`** | `1.0692×` |

2. **Kimi K3.1 Pro — Per-Layer Decayed-LFU (`MOONSHINE_K3_CACHE_DLFU_HL=6`) Stacked with Residual R-Lens (`slots=54/L`, `warmup=16`, `2` unseen sessions S1 Go WAL + S2 Apollo Prose, `48` tok each, `EXACT PASS`: `0/48` tok, `state5=OK`, `w=OK`, `l=OK` across all `163,840` BF16 logits, `VmSwap=0`):**

| K3.1 Arm (`54/L`, `warmup=16`, `1× 990 PRO`) | Pooled Speed | Pooled Gain (S1 / S2) | Saved | Mean `dp95` | Hit Rate | Net SSD Reads vs LRU `OFF` |
|---|---:|---:|---:|---:|---:|---:|
| `OFF` (LRU Control) | `0.5418 t/s` | — | — | — | `52.43%` | `1.000×` |
| **`OFF` + `dlfu=6`** | **`0.5655 t/s`** | **`+4.36%`** (`+4.99 / +3.79%`) | `+77.1 ms/tok` | `-140.9 ms` | **`54.92%`** (`+2.49 pp`) | **`0.948×`** (`-5.2%` wear) |
| **`R0_D1 (tau=0.02, fire=1)` + `dlfu=6`** | **`0.6225 t/s`** | **`+14.88%`** (`+15.89 / +13.94%`) | **`+239.0 ms/tok`** | **`-371.1 ms`** | `54.92%` | **`0.963×`** (`-3.7%` net wear!) |
| **`R0_D1 (tau=0.00, fire=1)` + `dlfu=6`** | **`0.6420 t/s`** | **`+18.48%`** (`+19.72 / +17.34%`) | **`+287.9 ms/tok`** | **`-401.6 ms`** | `54.92%` | **`1.006×`** (near-zero net wear!) |

3. **Kimi K3.1 Pro — `128 GiB` Tight Residency (`slots=30/L`, `1×` Gen4/5 NVMe) & Two-Node `EP=2` (`72/L` L1 + `6,611` L2 = `216.3 GiB`, `2×` NVMe) on the exact same 2 unseen sessions (`warmup=16`, `48` tok/session, `EXACT PASS`: `0/48` tok, `state5=OK`, `w=OK`, `l=OK`, `VmSwap=0`):**

| K3.1 Topology & Arm (`warmup=16`, 2 unseen sessions) | Pooled Speed | Pooled Gain (S1 / S2) | Mean `dp95` | Net SSD Reads vs `OFF` |
|---|---:|---:|---:|---:|
| **`128 GiB` (`30/L`, `1× NVMe`) — `OFF` (LRU)** | `0.4522 t/s` (`40.58%` hit) | — | — | `1.000×` |
| `128 GiB` (`30/L`) — `OFF` + `dlfu=6` | **`0.4812 t/s`** (`44.82%` hit, `+4.24 pp`) | **`+6.39%`** (`+7.58 / +5.29%`) | `-231.8 ms` | **`0.929×`** (`-7.1%` wear!) |
| **`128 GiB` (`30/L`) — `R0_D1 (tau=0.02, fire=1)` + `dlfu=6`** | **`0.5286 t/s`** | **`+16.88%`** (`+18.52 / +15.34%`) | **`-453.9 ms`** | **`0.941×`** (`-5.9%` net wear!) |
| **`128 GiB` (`30/L`) — `R0_D1 (tau=0.00, fire=1)` + `dlfu=6`** | **`0.5413 t/s`** (peak `0.5603`) | **`+19.69%`** (`+21.54 / +17.96%`) | **`-484.7 ms`** | **`0.965×`** (`-3.5%` net wear!) |
| **Two-Node `EP=2` (`72/L` + `6,611` L2, `2× NVMe`) — `OFF`** | `1.1345 t/s` (`71.26%` hit; `3.03 t/s` pp) | — | — | `1.000×` |
| `EP=2` — `R0_D1 (qd=1, tau=0.02, fire=1)` (`100%` done) | **`1.1919 t/s`** | **`+5.06%`** (`+5.01 / +5.09%`) | `-51.5 ms` | **`1.011×`** |
| **`EP=2` — `R0_D1 (qd=2, tau=0.02, fire=1)`** | **`1.2090 t/s`** | **`+6.57%`** (`+6.45 / +6.68%`) | **`-76.1 ms`** | **`1.023×`** |
| **`EP=2` — `R0_D1 (qd=2, tau=0.00, fire=1)`** | **`1.2387 t/s`** (peak `1.2717`) | **`+9.18%`** (`+9.01 / +9.35%`) | **`-98.3 ms`** | `1.135×` |

On prefill-warmed `moonshine-chat` (`EP=2`, `--experts 72 --context 8192 -n 64`, `91`-tok Go WAL prompt), all 3 runs matched SHA-256 identically and decode improved from `1.038 t/s` (`OFF`, `82.1%` hit) → **`1.111 t/s` (`+7.03%`, `τ=0.02`)** → **`1.136 t/s` (`+9.44%`, `τ=0.00`)**.

*(Note: The `k3_mzg2.cu` 16 KiB LDS fast-LUT decoder + O(1) host model check passes `test_k31_mzg2_identity`, eliminates the 8,192-iteration host validation loop per miss, and reduces LDS symbol lookups 5→1, but measures neutral on `1× 990 PRO` cold `OFF` decode (`1889.7 ms` vs `1888.4 ms`) because `~100 µs` GPU decode is already hidden behind `~2.08 ms` single-NVMe DMA latency.)*

### Scope & Open Controls
- Validated on single-stream decode (`B=1`), `1×` Gen4 NVMe, through `5,119` tokens; multi-drive striped K3.1 and natural warm-prefill multi-session qualification remain open.
- Multi-drive striped `2×` NVMe K3.1 and Ergo live validation, plus `B > 1` continuous batching, remain future qualification.

---

## 5. Attributions

Moonshine's **Residual R-Lens** prefetcher is a zero-backprop, forward-only skip-prior adaptation onto frozen MoE routers (`W_gate`) inspired by the linear-lens interpretability lineage:

- **R-Lens (RelP-modified J-Lens):** Camila Blank (`camilablank`), Agam Bhatia (`agam_bhatia`), and Neel Nanda, [*R-lens: making J-lens more faithful on early layers*](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers) (LessWrong / Alignment Forum, Aug 2026).
- **J-Lens (Jacobian Lens & Global Workspace):** Wes Gurnee et al. (Anthropic), [*Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html) ([arXiv:2607.15495](https://arxiv.org/abs/2607.15495), [`anthropics/jacobian-lens`](https://github.com/anthropics/jacobian-lens), Jul 2026).
- **RelP (Relevance Patching / LRP rules):** Farnoush Rezaei Jafari, Oliver Eberle, Ashkan Khakzar, and Neel Nanda, [*RelP: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching*](https://arxiv.org/abs/2508.21258) ([`FarnoushRJ/RelP`](https://github.com/FarnoushRJ/RelP), Aug 2025).
- **Neuron Lens & Open R/S-Lens Catalog:** Standard Logits, [`stdlogits/neuron-lens`](https://github.com/stdlogits/neuron-lens) ([neuron-lens.com](https://neuron-lens.com), Hugging Face [`stdlogits/rs-lenses`](https://huggingface.co/stdlogits/rs-lenses), 2026) — open-weights catalog pairing R-Lens with the backward-reading S-Lens (input/embedding lens).
- **Foundational Probing Lineage:** nostalgebraist, [*interpreting GPT: the logit lens*](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (LessWrong, 2020); Nora Belrose et al., [*Eliciting Latent Predictions from Transformers with the Tuned Lens*](https://arxiv.org/abs/2303.08112) (arXiv:2303.08112, 2023).

No external lens code or pretrained lens weights are vendored or imported. See [provenance.md](provenance.md) for full details.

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

Example conservative launch (`~1.016×` physical SSD reads):

```sh
MOONSHINE_RLENS_PREFETCH=r0_d1 MOONSHINE_RLENS_CALIB=./k3_rlens_r0.bin ./moonshine-server /path/to/Kimi-K3.1-Pro-Moonshine-MZG2-v1   --host 127.0.0.1 --port 8080 --api-key "$MOONSHINE_API_KEY"
```

Higher-throughput option (`~1.05–1.06×` physical SSD reads): add `MOONSHINE_RLENS_TAU=0.00`.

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

### Scope & Open Controls
- Validated on single-stream decode (`B=1`), `1×` Gen4 NVMe, through `5,119` tokens; multi-drive striped K3.1 and natural warm-prefill multi-session qualification remain open.
- A controlled live comparison against zero-calibration `B1b Δ=1.0 QD=2` at equal physical bytes (to isolate calibration's live share beyond the offline `9.4% → 35.1%` `R@P80` lift) remains a planned follow-up experiment.

---

## 5. Attributions

The Residual R-Lens prefetcher adapts the Residual-Lens (**R-Lens**) / **S-Lens** cross-layer linear transport concept introduced by [**`stdlogits/neuron-lens`**](https://github.com/stdlogits/neuron-lens) ([neuron-lens.com](https://neuron-lens.com), Hugging Face [`stdlogits/rs-lenses`](https://huggingface.co/stdlogits/rs-lenses)), building on the interpretability probing lineage of the **Logit Lens** (nostalgebraist, 2020) and **Tuned Lens** (Belrose et al., 2023). No external lens code or pretrained lens weights are vendored or imported. See [provenance.md](provenance.md) for full details.

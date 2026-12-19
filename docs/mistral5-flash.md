# Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) — Single-Node Guide

Moonshine includes a native C/HIP ROCm lane for **Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`)** (422B total / 24B active parameters, 6-shard native BF16 + OCP MXFP4 GGUF + companion `blk.52` native MTP GGUF), targeting **single-node** 128 GB Strix Halo and 192 GB Gorgon Halo unified-memory APUs (`gfx1151`).

> **Support boundary:** Built and qualified on x86-64 Linux with ROCm 7.2 and AMD `gfx1151` unified-memory APUs (128 GiB Strix Halo and 192 GiB Gorgon Halo with `1×` Gen4 NVMe and `VmSwap = 0 KiB`). Other GPUs, ROCm versions, and operating systems are unqualified. Model weights are not included and remain governed by the upstream Mistral license.

---

## 1. Model Contract (Pinned)

`nc5f_architecture` validates every tensor name, shape, dtype, and byte length fail-closed:

| Field | Value |
|---|---|
| Upstream architecture | Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`, GGUF v3) |
| Source trunk checkpoint | 6 GGUF shards, `1,348` tensors (`231.491 GiB` payload), manifest `sha256 = ec48e133c94280cf4c94cfed5bef540b4ac86528698a498f08a9b116fb700dcc` |
| Static-only compaction (optional) | 1 GGUF file, `1,276` static tensors (`30.68 GiB`) + `moonshine.source_manifest_sha256` (`200.81 GiB` routed tensors omitted; requires complete 18,432-expert MZG2 store) |
| Full MZG2-Flash store | `36` layer sidecars, `18,432` GPU-verified experts (`172.99 GiB`, `13.85%` saved, `0` raw tiles, 4-plane 256-symbol E8M0) |
| Companion native MTP (`blk.52`) | `mtp-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf` (`11.6 GiB` on disk, `6.04 GiB` resident VRAM when sharing trunk `token_embd` + `output_head`; supports both greedy and lossless `T > 0` speculative rejection sampling) |
| Companion Pixtral vision (`mmproj`) | Optional `mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf` (`3.20 GiB` BF16/F32, 30-layer ViT + 2D RoPE + 2×2 patch merger + GELU MLP projector; `data:image/...;base64,...` decoded via vendored Google Wuffs) |
| Layers (`52` total) | `40` **Gated Delta Product (GDP)** layers (`4` dense + `12` GDP-only + `24` GDP+MoE, rank-3 Householder, `H=40, d_v=64, state=128`) + `12` **DeepSeek Sparse Attention (DSA)** NoPE layers (`32` Q / `1` KV, `head_dim=256`, Lightning Indexer `top_k=2048`) |
| MoE (`36` layers) | `512` OCP MXFP4 latent routed experts (`top_k=10`, `1536 → 7168 → 1536`, soft-clamped `ReLU²(16)`, **`11.156 MiB`/expert** = `714` exact `16 KiB` tiles) + BF16/Q8 shared expert; **Shortcut-MoE** pre-attention routing (`hc_moe_read`) |
| Tokenizer & chat protocol | Direct-GGUF `tekken-num3` Tiktoken (`262,144` vocab, `0..999` control IDs, injection-safe NemoChonk chat/thinking/tool framing; no external `tokenizer.json` needed) |

---

## 2. Build & Verification

### Dependencies
- x86-64 Linux with `io_uring` + `O_DIRECT` NVMe storage and ROCm 7.2 (`hipcc`, `hipBLAS`, `gfx1151`)
- `build-essential`, `libicu-dev`, `python3`

### Build all `nc5f` binaries
```sh
make HIPCC=/opt/rocm/bin/hipcc -j4 nc5f
```
This builds:
- `tools/nc5f_server` — standalone OpenAI-compatible HTTP + SSE server
- `tools/nc5f_bench` — offline parity & throughput harness
- `tools/nc5f_node_probe` — unified-memory BW, zero-swap GTT, and NVMe+MZG2 probe
- `tools/transcode_nc5f_mzg2_layer` — per-layer 4-plane 256-symbol MZG2 encoder & GPU verifier
- `tools/nc5f_mzg2_contention_gate` — concurrent NVMe + MZG2 GPU decode + MXFP4 GEMV gate
- `tests/test_nc5f_architecture`, `tests/test_nc5f_tokenizer`, `tests/test_nc5f_spec_sample`, `tests/test_nc5f_vision` — unit, rejection-sampling, and vision tests

### Memory budgeting & unit gates
```sh
python3 tools/nc5f_budget.py
./tests/test_nc5f_architecture /path/to/mistral5-flash
./tests/test_nc5f_tokenizer /path/to/mistral5-flash
./tests/test_nc5f_spec_sample
./tests/test_nc5f_vision /path/to/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf /path/to/sample.jpg
```

---

## 3. Building the MZG2-Flash Expert Store

Each of the 36 MoE layers (`blk.3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49`) is transcoded and 100% GPU bit-exact verified:

```sh
mkdir -p /path/to/nc5f-mzg2
for L in 3 4 5 7 8 9 11 12 13 15 16 17 19 20 21 23 24 25 27 28 29 30 32 33 34 36 37 38 40 41 42 44 45 46 48 49; do
  ./tools/transcode_nc5f_mzg2_layer \
    /path/to/mistral5-flash \
    /path/to/nc5f-mzg2 \
    "$L" --verify
done
```

### Optional static-only GGUF compaction (`-200.81 GiB` storage)
Once all 36 MZG2 layers (`18,432` experts) are verified, you can optionally extract a single `30.68 GiB` static-only GGUF containing all `1,276` static tensors + all tokenizer/chat KV metadata + `moonshine.source_manifest_sha256`:

```sh
python3 tools/nc5f_extract_static.py \
  --src /path/to/mistral5-flash \
  --dst /path/to/mistral5-flash-static/NemoChonk-Flash-StaticOnly.gguf
```
`nc5f_server` detects `moonshine.source_manifest_sha256`, verifies the `1,276`-tensor static contract, binds MZG2 verification to the original 6-shard manifest SHA-256, and fails closed if any of the `18,432` MZG2 experts are missing.

---

## 4. Serving (`tools/nc5f_server`)

### Recommended 192 GiB single-node profile (`--static-q8`, `VmSwap = 0 KiB`)
```sh
./tools/nc5f_server \
  --model-dir /path/to/mistral5-flash \
  --mzg2-dir /path/to/nc5f-mzg2 \
  --mtp /path/to/mistral5-flash/mtp-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf \
  --mtp-k 2 \
  --mmproj /path/to/mistral5-flash/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf \
  --slots 352 \
  --ctx 16384 \
  --static-q8 \
  --prefill-chunk 64 \
  --reasoning-effort high \
  --model-id Mistral-5-Flash \
  --host 127.0.0.1 \
  --port 8080
```

- **Text-only 192 GiB profile (no `--mmproj`):** omit `--mmproj` and raise `--slots 360`.
- **128 GiB Strix Halo profile:** set `--slots 204` (`--static-q8`, with MTP) or `--slots 228` (without MTP).
- **Native BF16 profile (192 GiB):** omit `--static-q8` and set `--slots 328` (or `320` with `--mmproj`).
- **Dual-NVMe mirror (optional):** add `--mzg2-dir2 /path/to/mirror --mirror --drive0-pct 50`.
- **Lossless speculative rejection sampling (`temperature > 0`):** enabled automatically whenever `--mtp` and `--mtp-k > 0` are active; preserves the exact `(temperature, top_k, top_p)` target distribution via Leviathan/Chen rejection sampling with GPU threshold logit compaction (`< 0.3 ms`/step).
- **Multi-turn GDP + DSA KV prefix reuse:** enabled by default (disable with `--no-prefix-reuse`), using `62.89 MiB` VRAM for a rolling prompt-boundary checkpoint across all 40 GDP layers + MTP state. Reuses the full conversation prefix with `0` copy when live state matches, or restores the prompt-boundary checkpoint in `~0.3 ms` even when the client strips prior `reasoning_content`, reporting `usage.prompt_tokens_details.cached_tokens`.
- **Native Pixtral vision (`--mmproj <path>`):** accepts OpenAI `image_url` content parts with `data:image/...;base64,...` payloads (fail-closed: remote HTTP/file URLs are rejected with HTTP 400).
- **Endpoints:** `GET /health` (ready, phase, `vision`, `prefix_reuse`, `total_cached_tokens`, cache hit%, `vm_rss_gib`, `vm_swap_kib`), `GET /v1/models`, `OPTIONS *` (CORS), `POST /v1/chat/completions` (streaming SSE with `: keepalive` & client-disconnect cancellation, non-streaming JSON, `reasoning_content`, native `tool_calls`, multimodal `image_url`, `reasoning_effort` = `low`/`high`/`max`, optional `response_format` `json_schema`, stop sequences, Bearer auth via `--api-key`).
- See [moonshine-nc5f.service.example](moonshine-nc5f.service.example) for a guarded `systemd` unit template (`MemorySwapMax=0`, `LimitMEMLOCK=infinity`, `KillSignal=SIGINT`).

---

## 5. Qualification Summary (`gfx1151`, `1× Gen4 NVMe`, `VmSwap = 0 KiB`)

| Host / Profile | Workload | Prefill | Decode (`MTP K=2`) | Cache Hit | Parity vs `llama.cpp` |
|---|---|---:|---:|---:|---:|
| **192 GiB** (`Q8`, `slots=360/L`, `B=64`) | `2,560`-tok (`>2048` DSA) | **`65.40 t/s`** (`85.5` compute) | **`15.38` / `16.40 t/s`** steady | `98.70%` | live `>2K` DSA |
| **192 GiB** (`Q8`, `slots=360/L`, `B=128`) | **`12,507`-tok `ctx_8k` (cold)** | **`74.85 t/s`** (`85.6` compute) | **`12.94 t/s`** (`76.0%` acc) | `95.80%` | **`40/40` exact** |
| **192 GiB** (`Q8`, `slots=364/L`) | Unseen `prose` (`128t`) | `18.34 t/s` (`B=4`) | **`12.86 t/s`** (`95.3%` of RAM ceiling) | `97.65%` | **`40/40` exact** |
| **192 GiB** (`BF16`, `slots=328/L`, `B=64`) | `prose` / `2,560`-tok | `5.89` / **`60.90 t/s`** | `10.59` / **`12.68 t/s`** steady | `98.32%` | **`280/280` exact** |
| **192 GiB** (`nc5f_server`, `Q8`, `slots=352/L`, `--mmproj`) | Multimodal Pixtral vision (`test-1.jpeg`, `463` tok) | `736 ms` ViT + `28.2 t/s` | **`16.82 t/s`** (`89.4%` acc) | `97.8%` | **`463/463` prompt + exact transcription** |
| **192 GiB** (`nc5f_server`, `Q8`, `slots=352/L`) | Multi-turn `4,589`-tok prefix reuse (stripped reasoning) | **`68.58s → 0.94s / 0.83s`** (`72.7–82.6×` TTFT) | **`15.14–15.24 t/s`** | `98.8–99.2%` | **`0.000000` max logit diff (`40/40`)** |
| **192 GiB** (`nc5f_server`, `Q8`, `slots=352/L`) | Lossless sampling SSE (`temp=0.6`, `top_p=0.95`, `top_k=40`) | `44.1 t/s` | **`13.29–13.45 t/s`** (`12.40` vs `9.57` bench, `+29.6–39%`) | `98.8%` | `200K`-trial `TV=0.00104`, `VmSwap=0` |
| **192 GiB** (`nc5f_server`, `Q8`, `slots=360/L`) | Live 7/7 HTTP+SSE+Tools E2E | **`69.7 t/s`** (`2,664` tok) | **`15.72–16.57 t/s`** | `97.9–99.1%` | 7/7 PASS, `VmSwap=0` |
| **128 GiB** (`Q8`, `slots=204/L`, 12 MZG2) | Unseen `prose` (`128t`) | `8.83 t/s` (`B=4`) | **`9.78 t/s`** (`+11.9%` Shortcut-MoE) | `96.25%` | **`40/40` exact** |
| **128 GiB** (`BF16`, `slots=184/L`, raw GGUF) | `prose` warm / unseen (`128t`) | `7.12 t/s` (`B=4`) | `8.33` / `6.90 t/s` (`K=2`) | `95.4` / `91.3%` | **`40/40` exact** |
| **128 GiB** (`Q8`, `slots=218/L`, raw GGUF) | `prose` warm / unseen (`128t`) | `10.12 t/s` (`B=4`) | **`10.86`** / **`9.24 t/s`** (`+30–34%` vs BF16) | `96.3` / `93.9%` | **`40/40` exact** |
| **128 GiB** (`Q8`, `slots=218/L`, raw GGUF) | Unseen `prose` (`512t`, `K=2`) | `10.12 t/s` (`B=4`) | **`10.08 t/s`** *(recommend `212/L` for `0` swap)* | `95.79%` | `40/40` exact (`VmSwap=1.7M`) |
| **128 GiB** (`Q8`, `slots=218/L`, raw GGUF) | `4,107`-tok prompt + `128t` (`K=2`) | **`37.22 t/s`** (`B=64`) | **`6.60` / `6.84 t/s`** steady | `85.19%` | `VmSwap = 0 KiB` |

### Kernel & MTP Fast-Path Pass (`nc5f_batch_ops` / `nc5f_fast_gemv` / `nc5f_rocm_ops`)

Shape-dispatched 128-bit `uint4` Q8_128 & BF16 GEMM/GEMV (`cols > 2048` → `242–266 GB/s`; `cols <= 2048` → `504–733 GB/s`), hoisted LDS-LUT MXFP4 grouped UP/DOWN (`float2 s_lut2[256]` + `s_lut[16]`), parallel 256-thread register-resident top-10 router, single-pass `float4` wave32-shuffle RMSNorm (`hc_read` & `sum10`), and fused register-resident `gdp_conv1d_silu_batch_snap` / `gdp_delta_batch_snap` (eliminating 240 rollback `hipMemcpyAsync` launches/step) yield the following verified bit-exact gains (`--test-batch-exact`: `B=4 vs B=1 max_abs_logit_diff = 0.000000`, `Rollback max_abs_leak = 0.000000`, `40/40` exact vs `llama.cpp`, `VmSwap = 0 KiB`):

| Host / Profile (`--static-q8`, `--mtp-sweep --batch-prefill`) | `K=0` (`B=1` warm) | `K=1` warm | `K=2` warm (ALL / STEADY) | `K=3` STEADY | `K=2` unseen STEADY | Warm Prefill (`46t`) |
|---|---:|---:|---:|---:|---:|---:|
| **192 GiB** (`352/L`, full MZG2) | `9.99 →` **`10.97 t/s`** (`+9.8%`, `97.8%` BW roofline) | `13.69 →` **`15.37 t/s`** (`+12.3%`) | `15.11/15.65 →` **`17.18 / 17.78 t/s`** (`+13.7%`) | `14.93 →` **`16.80 t/s`** (`+12.5%`) | `10.31 →` **`10.89 t/s`** (`+5.6%`) | `72.4 →` **`77.2 t/s`** (`+6.7%`) |
| **128 GiB** (`204/L`, partial MZG2) | `9.69 →` **`10.62 t/s`** (`+9.6%`) | — | `14.74/15.25 →` **`16.65 / 17.23 t/s`** (`+13.0%`) | `14.17 →` **`15.58 t/s`** (`+10.0%`) | `8.04 →` **`8.32 t/s`** (`+3.5%`) | — |

Key exactness gates:
- **GDP 3-snapshot rollback zero-leakage:** `max_abs_leak = 0.000000` across all `262,144` logits.
- **Multi-turn GDP + DSA KV prefix reuse:** `max_abs_logit_diff = 0.000000` across all `262,144` logits and `40/40` exact tokens for live 0-copy reuse, B=1 GDP checkpoint restore, and chunk-64 GDP checkpoint restore.
- **Lossless speculative rejection sampling (`tests/test_nc5f_spec_sample`):** `200,000`-trial statistical exactness (`TV = 0.00104`, `chi2 = 1.0` at `T=0.6 top_p=0.95 top_k=8`; `100.0%` accept when `p == q`; negative control `TV = 1.0000`).
- **Pixtral vision parity (`test-1.jpeg`):** exact `463` prompt tokens, `647 ms` warm GPU ViT encode (`bit_exact_repeat = YES`, `0` NaNs), and character-for-character matching reasoning + headline/date transcription against the `llama.cpp` reference.
- **Deterministic rank-ordered MoE reduction:** `0.000000` cold-vs-warm logit delta across all `262,144` logits.
- **MZG2-Flash GPU verify:** `18,432 / 18,432` experts bit-exact, `0` raw tiles, negative SHA-256 & 1-byte corruption tests rejected fail-closed.
- **`tekken-num3` tokenizer parity:** `38/38` `code_short`, `45/45` `prose`, `12,507/12,507` `ctx_8k` (`1.10 ms`) token-identical to `llama.cpp`.

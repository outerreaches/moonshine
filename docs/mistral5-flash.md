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
| Companion native MTP (`blk.52`) | `mtp-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf` (`11.6 GiB` on disk, `6.04 GiB` resident VRAM when sharing trunk `token_embd` + `output_head`) |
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
- `tests/test_nc5f_architecture`, `tests/test_nc5f_tokenizer` — unit & contract tests

### Memory budgeting & unit gates
```sh
python3 tools/nc5f_budget.py
./tests/test_nc5f_architecture /path/to/mistral5-flash
./tests/test_nc5f_tokenizer /path/to/mistral5-flash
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
  --slots 360 \
  --ctx 16384 \
  --static-q8 \
  --prefill-chunk 64 \
  --reasoning-effort high \
  --model-id Mistral-5-Flash \
  --host 127.0.0.1 \
  --port 8080
```

- **128 GiB Strix Halo profile:** set `--slots 204` (`--static-q8`, with MTP) or `--slots 228` (without MTP).
- **Native BF16 profile (192 GiB):** omit `--static-q8` and set `--slots 328`.
- **Dual-NVMe mirror (optional):** add `--mzg2-dir2 /path/to/mirror --mirror --drive0-pct 50`.
- **Endpoints:** `GET /health` (ready, phase, cache hit%, `vm_rss_gib`, `vm_swap_kib`), `GET /v1/models`, `OPTIONS *` (CORS), `POST /v1/chat/completions` (streaming SSE with `: keepalive` & client-disconnect cancellation, non-streaming JSON, `reasoning_content`, native `tool_calls`, `reasoning_effort` = `low`/`high`/`max`, optional `response_format` `json_schema`, stop sequences, Bearer auth via `--api-key`).
- See [moonshine-nc5f.service.example](moonshine-nc5f.service.example) for a guarded `systemd` unit template (`MemorySwapMax=0`, `LimitMEMLOCK=infinity`, `KillSignal=SIGINT`).

---

## 5. Qualification Summary (`gfx1151`, `1× Gen4 NVMe`, `VmSwap = 0 KiB`)

| Host / Profile | Workload | Prefill | Decode (`MTP K=2`) | Cache Hit | Parity vs `llama.cpp` |
|---|---|---:|---:|---:|---:|
| **192 GiB** (`Q8`, `slots=360/L`, `B=64`) | `2,560`-tok (`>2048` DSA) | **`65.40 t/s`** (`85.5` compute) | **`15.38` / `16.40 t/s`** steady | `98.70%` | live `>2K` DSA |
| **192 GiB** (`Q8`, `slots=360/L`, `B=128`) | **`12,507`-tok `ctx_8k` (cold)** | **`74.85 t/s`** (`85.6` compute) | **`12.94 t/s`** (`76.0%` acc) | `95.80%` | **`40/40` exact** |
| **192 GiB** (`Q8`, `slots=364/L`) | Unseen `prose` (`128t`) | `18.34 t/s` (`B=4`) | **`12.86 t/s`** (`95.3%` of RAM ceiling) | `97.65%` | **`40/40` exact** |
| **192 GiB** (`BF16`, `slots=328/L`, `B=64`) | `prose` / `2,560`-tok | `5.89` / **`60.90 t/s`** | `10.59` / **`12.68 t/s`** steady | `98.32%` | **`280/280` exact** |
| **192 GiB** (`nc5f_server`, `Q8`) | Live 7/7 HTTP+SSE+Tools E2E | **`69.7 t/s`** (`2,664` tok) | **`15.72–16.57 t/s`** (`9.71 t/s` `temp=0.6`) | `97.9–99.1%` | 7/7 PASS, `VmSwap=0` |
| **128 GiB** (`Q8`, `slots=204/L`, 12 MZG2) | Unseen `prose` (`128t`) | `8.83 t/s` (`B=4`) | **`9.78 t/s`** (`+11.9%` Shortcut-MoE) | `96.25%` | **`40/40` exact** |

Key exactness gates:
- **GDP 3-snapshot rollback zero-leakage:** `max_abs_leak = 0.000000` across all `262,144` logits.
- **Deterministic rank-ordered MoE reduction:** `0.000000` cold-vs-warm logit delta across all `262,144` logits.
- **MZG2-Flash GPU verify:** `18,432 / 18,432` experts bit-exact, `0` raw tiles, negative SHA-256 & 1-byte corruption tests rejected fail-closed.
- **`tekken-num3` tokenizer parity:** `38/38` `code_short`, `45/45` `prose`, `12,507/12,507` `ctx_8k` (`1.10 ms`) token-identical to `llama.cpp`.

# Amazon Ergo (`Amazon-FMR/Ergo`) — Single-Node & Hybrid `TP=2 + EP=2` Guide

Moonshine includes a native C/HIP ROCm lane for **`Amazon-FMR/Ergo`** (1.1T total / 55B active parameters, official OCP MXFP4 checkpoint), supporting both **single-node** unified-memory streaming and **two-node Hybrid `TP=2 + EP=2`** distributed inference over dual USB4 / Ethernet links.

> **Support boundary:** Built and qualified on x86-64 Linux with ROCm 7.2 and AMD Strix Halo (`gfx1151`) APUs with unified memory (tested on a 192 GB Rank-0 host + 128 GB Rank-1 host connected by dual USB4 links). Other GPUs, ROCm versions, and operating systems are unqualified. Model weights are not included and remain governed by the upstream Amazon Ergo Open-Weights License.

---

## 1. Model Contract (Pinned)

The Ergo loader validates every tensor name, shape, dtype, and config parameter fail-closed:

| Field | Value |
|---|---|
| Upstream model ID | `Amazon-FMR/Ergo` |
| Pinned revision | `5700ec7df58ec686f71aff5705e640c03aa530f9` |
| Architecture / model type | `ErgoForCausalLM` / `ergo` (`55b`) |
| Official checkpoint | 65 SafeTensors shards, 1,275 tensors (`583.00 GiB` payload / `626.1 GB` total) |
| Standalone MZG2-Ergo bundle | `508.99 GiB` (`47.50 GiB` static pack + `461.49 GiB` bit-exact 4-model rANS experts) |
| Layers | 64 total: Layer 0 dense (`32768` ReLU²) + Layers 1–63 MoE (`256` MXFP4 routed top-8 + BF16 shared) |
| Attention | GQA 64 Q / 8 KV heads (`head_dim=128`, QK-RMSNorm): 48 local **SWA-512** (GPT-J float64-angle RoPE) + 16 global **NoPE** (every 4th layer: `3, 7, ..., 63`) |
| Residual stream | FP32 end-to-end with sandwich RMSNorm (`eps=1e-12`) and orthogonal `ErgoResidual` gate |
| Tokenizer & chat protocol | 262,144-vocab SentencePiece BPE with `<ctrl0>..<ctrl100>` turn/reasoning/tool framing and `sanitize_control_tokens` |

---

## 2. Requirements & Memory Budgeting

### Hardware & OS
- x86-64 Linux with `io_uring` and `O_DIRECT` support on the model storage filesystem (fast TLC NVMe strongly recommended for Rank 0 — e.g. `~6.6 GiB/s`).
- AMD `gfx1151` unified-memory GPU(s) with ROCm (HIP, hipBLAS, hipBLASLt) and `amdgpu.gttsize` sized for the host RAM.
- Build dependencies:
  ```sh
  sudo apt install build-essential binutils libicu-dev libzstd-dev python3
  ```

### Memory & Cache-Slot Budgeting
Use the built-in budget calculator (no weights required) to size `--cache-slots` and `--context` for your host RAM:

```sh
python3 tools/ergo_budget.py
```

Key footprint numbers:
- **Static weights:** `47.50 GiB` in native BF16/F32, or `~29.3 GiB` with `--static-q8` (`Q8_128` static projections; `router_gate` and `lm_head` stay BF16).
- **Hybrid KV cache (BF16):** `96 MiB` constant for all 48 SWA-512 layers + `64 KiB / token` for the 16 global NoPE layers (`4.09 GiB` at 64K context).
- **Expert cache:** 1 slot/layer across all 63 MoE layers = `2.092 GiB`.

Recommended zero-swap (`VmSwap = 0.00 MiB`) operating points at `64K` context:

| Topology | Host RAM | Static Mode | Expert Slots Resident | Context | Chunk |
|---|---:|---|---:|---:|---:|
| Single-node (128 GB) | 128 GB | `--static-q8` | `36/256` (`14.1%`) | `65536` | `512` |
| Single-node (192 GB) | 192 GB | `--static-q8` | `63/256` (`24.6%`) | `65536` | `512` |
| **Hybrid `TP=2 + EP=2`** | **192 GB + 128 GB** | **`--static-q8`** | **`68` R0 + `45` R1 = `113/256` (`44.1%`)** | **`65536`** | **`2048`** |

---

## 3. Build & Portable Verification

The Ergo binaries are built separately from the default K3.1 `make` target:

```sh
# 1. Run all portable CPU unit tests (no ROCm or weights required)
make -j4 test-cpu
make test-ergo-schema

# 2. Build all Ergo ROCm binaries (Rank 0 server/CLI, Rank 1 follower, MZG2 transcoder, link probe)
make -j8 ergo
```

`make ergo` builds:
- `tools/ergo_server` — native C/HIP OpenAI-compatible HTTP/SSE server (single-node or `TP=2` Rank 0)
- `tools/ergo_chat_cli` — native CLI runner & benchmark harness
- `tools/ergo_tp_follower` — persistent `TP=2 + EP=2` Rank-1 daemon
- `tools/ergo_tp_probe` — dual-link TCP latency/bandwidth microbenchmark
- `tools/transcode_ergo_mzg2_layer` — 4-model wave32 rANS GPU-verified expert transcoder

To override ROCm paths or GPU target:

```sh
make -j8 ergo ROCM_HOME=/opt/rocm HIPCC=/opt/rocm/bin/hipcc ROCM_ARCH=gfx1151
```

---

## 4. Download Weights & Build the Standalone MZG2-Ergo Bundle

### 4.1 Download the pinned official checkpoint

```sh
python3 -m venv .venv-hf
.venv-hf/bin/python -m pip install huggingface_hub
. .venv-hf/bin/activate

export ERGO_RAW=/path/to/Amazon-FMR__Ergo-MXFP4
hf download Amazon-FMR/Ergo \
  --revision 5700ec7df58ec686f71aff5705e640c03aa530f9 \
  --local-dir "$ERGO_RAW"
```

Verify the 65-shard SafeTensors headers against Moonshine's compiled 1,275-tensor contract (reads headers only):

```sh
make test-ergo-checkpoint ERGO_ROOT="$ERGO_RAW"
```

### 4.2 Build & GPU-verify the standalone MZG2-Ergo bundle (recommended)

Raw SafeTensors stores each `34 MiB` expert across 4 non-contiguous slabs (4 scattered `O_DIRECT` reads per miss). **MZG2-Ergo** packs all 4 planes into one 4 KiB-aligned, bit-exact 4-model wave32 rANS block (`508.99 GiB` total, saving `74.01 GiB` and cutting SSD traffic by `~15%` with zero NVMe contention):

```sh
export ERGO_BUNDLE=/path/to/Amazon-FMR__Ergo-MZG2

python3 tools/ergo_build_bundle.py \
  --src "$ERGO_RAW" \
  --out "$ERGO_BUNDLE" \
  --verify-gpu
```

To re-verify an existing bundle at any time:

```sh
python3 tools/ergo_build_bundle.py --out "$ERGO_BUNDLE" --verify-only --verify-gpu
```

*(You can also serve directly from `$ERGO_RAW` without transcoding, at ~15% higher SSD traffic.)*

---

## 5. Single-Node Serving

### Interactive CLI sanity check

```sh
./tools/ergo_chat_cli \
  --root "$ERGO_BUNDLE" \
  --context 65536 \
  --cache-slots 63 \
  --chunk 512 \
  --static-q8 \
  --prompt "Explain the difference between sliding-window attention and full attention in 3 bullet points." \
  --max-tokens 128
```

### Supervised OpenAI-compatible HTTP/SSE server

Run `tools/ergo_server` under `tools/ergo_supervise.py` so startup health, `/health` profile checks, automatic crash recovery, and strict zero-swap enforcement (`--max-swap-mib 1`) are always active:

```sh
python3 tools/ergo_supervise.py \
  --port 8080 \
  --startup-seconds 240 \
  --max-swap-mib 1 \
  -- \
  ./tools/ergo_server \
  --host 127.0.0.1 \
  --port 8080 \
  --root "$ERGO_BUNDLE" \
  --context 65536 \
  --cache-slots 63 \
  --cache-half-life 16 \
  --chunk 512 \
  --static-q8 \
  --prompt-lookup 5 \
  --prefix-dir /path/to/ergo-prefix-cache \
  --prefix-entries 16 \
  --api-key "$MOONSHINE_API_KEY"
```

---

## 6. Two-Node Hybrid `TP=2 + EP=2` Distributed Serving

### How it works

```text
  Rank 0 (Master, e.g. 192 GB + fast TLC NVMe)      Rank 1 (Follower, e.g. 128 GB)
  +------------------------------------------+      +------------------------------------+
  | 50% Static Weights (Q8_128, ~19.4 GiB)   |<====>| 50% Static Weights (~19.4 GiB)     |
  | 32 Q / 4 KV heads + 50% Shared + 50% LM  | link0| 32 Q / 4 KV heads + 50% Shared/LM  |
  | 68/256 L1 Expert Pool (RAM)              | (act)| 45/256 L2 Expert Pool (RAM)        |
  | 100% of NVMe MZG2 Streaming (O_DIRECT)   |=====>| Async L1->L2 Fill + GPU MZG2 Decode|
  | Canonical ERGOKV1 Disk Prefix Cache      | link1| Zero NVMe reads / zero disk wear!  |
  +------------------------------------------+      +------------------------------------+
        Combined RAM Pool: 113 / 256 routed experts (44.1% of 1.1T model in RAM)
```

- **Hybrid `TP=2`:** Splits attention heads (`32 Q / 4 KV` per rank), Layer 0 dense FFN (`16384` per rank), MoE shared expert (`4096` per rank), and LM head (`131,072` vocab rows per rank) 50/50 across both GPUs.
- **Exclusive 2-Tier `EP=2` RAM Pool:** Rank 0's global Decayed-LFU controller (`--cache-half-life 16`) manages both Rank 0's L1 slots and Rank 1's L2 slots as a single exclusive pool. Cold victims evicted from Rank 0 L1 are asynchronously streamed to Rank 1 L2 over `link1` (`ERGO_TP_FILL_RAW` / `ERGO_TP_FILL_MZG2`), while 100% of NVMe reads stay on Rank 0's fast SSD — Rank 1 performs **zero NVMe reads** and needs **only a 19.38 GiB static slice** (no 509 GiB MZG2 copy on Rank 1!).
- **Dual-link TCP transport (`ergo_tp`):** Uses `link0` for low-latency BF16 activation all-reduce + MoE dispatch and `link1` for asynchronous L1→L2 fills (works over dual USB4 point-to-point links, 25/40/100GbE, or a single link by omitting `--bind1` / `--tp-peer1`).
- **Paired Canonical Disk KV Prefix Checkpoints:** Rank 0 merges its 4 KV heads with Rank 1's streamed 4 KV heads into a single atomic `ERGOKV1` file (`--prefix-dir`) with pre-mutation double-CRC64 verification and `POSIX_FADV_DONTNEED`. Files are 100% byte-compatible with single-node `ERGOKV1` checkpoints and cause zero disk wear on Rank 1.
- **Zero-Cost Prompt-Lookup N-Gram Speculation (`--prompt-lookup 5`):** Exact backward n-gram suffix lookup (`min=3, max=6`, `< 2 µs` CPU, zero extra weights) with batched multi-row LM-head verification and exact SWA-512 partial-commit rollback on both ranks.

### Step 6.1 — Build & copy the 19.38 GiB Rank-1 static slice

Run this once on Rank 0 against your standalone MZG2 bundle:

```sh
python3 tools/ergo_build_r1_static.py \
  --src "$ERGO_BUNDLE" \
  --dst /path/to/ergo-tp2-r1 \
  --max-layers 64
```

This creates `/path/to/ergo-tp2-r1/model-static-r1.safetensors` (`19.38 GiB`) and `r1-manifest.json` (bound to the source bundle SHA-256). Copy that directory to Rank 1 (e.g. via `rsync` or `scp` over your fast link):

```sh
rsync -avP /path/to/ergo-tp2-r1/ rank1-host:/path/to/ergo-tp2-r1/
```

### Step 6.2 — (Optional) Benchmark your interconnect with `tools/ergo_tp_probe`

On **Rank 1**:
```sh
./tools/ergo_tp_probe server --bind0 <R1_IP0>:51810 --bind1 <R1_IP1>:51811
```

On **Rank 0**:
```sh
./tools/ergo_tp_probe client --peer0 <R1_IP0>:51810 --peer1 <R1_IP1>:51811
```

*(Reference dual-USB4 baseline: `16 KiB` bidi `~26 µs` p50, `8 MiB` striped `~4.0 GiB/s` aggregate, `29 MiB` MZG2 fill + ACK `~2.2 GiB/s`.)*

### Step 6.3 — Start Rank 1 (`ergo_tp_follower`) first

Build `make -j8 tools/ergo_tp_follower` on Rank 1 (or copy the binary if both hosts are identical `gfx1151` / ROCm systems), then launch:

```sh
./tools/ergo_tp_follower \
  --r1-dir /path/to/ergo-tp2-r1 \
  --bind0 <R1_IP0>:51810 \
  --bind1 <R1_IP1>:51811 \
  --max-layers 64 \
  --context 65536 \
  --chunk 2048 \
  --r1-slots-per-layer 45 \
  --static-q8
```

Wait until Rank 1 logs:
```text
[ergo-r1] ready: MemAvailable=... VmRSS=... VmSwap=0.00 MiB
[ergo-r1] listening on <R1_IP0>:51810 + <R1_IP1>:51811 (r1_slots=2835)
```

*(Rank 1 is persistent: if Rank 0 restarts or crashes, Rank 1 cleanly closes the session, retains its loaded weights and L2 pool with zero memory leak, and immediately accepts Rank 0's reconnection.)*

### Step 6.4 — Start Rank 0 (`ergo_server` under `ergo_supervise.py`)

```sh
python3 tools/ergo_supervise.py \
  --port 8080 \
  --startup-seconds 240 \
  --max-swap-mib 1 \
  -- \
  ./tools/ergo_server \
  --host 0.0.0.0 \
  --port 8080 \
  --root "$ERGO_BUNDLE" \
  --context 65536 \
  --cache-slots 68 \
  --cache-half-life 16 \
  --chunk 2048 \
  --static-q8 \
  --prompt-lookup 5 \
  --prefix-dir /path/to/ergo-prefix-cache \
  --prefix-entries 16 \
  --tp-peer0 <R1_IP0>:51810 \
  --tp-peer1 <R1_IP1>:51811 \
  --api-key "$MOONSHINE_API_KEY"
```

### Step 6.5 — Verify health and send a request

```sh
curl -fsS http://127.0.0.1:8080/health

curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $MOONSHINE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Amazon-FMR/Ergo",
    "messages": [{"role": "user", "content": "Write a concise C99 binary search function."}],
    "max_tokens": 256,
    "temperature": 0
  }'
```

### Optional `systemd --user` templates

Rank 1 (`~/.config/systemd/user/ergo-tp2-rank1.service`):
```ini
[Unit]
Description=Moonshine Amazon-FMR/Ergo 1.1T Rank-1 Follower (Hybrid TP=2 + EP=2)
After=network-online.target

[Service]
Type=simple
ExecStart=/path/to/ergo-tp2-rank1.sh
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

Rank 0 (`~/.config/systemd/user/ergo-tp2-rank0.service`):
```ini
[Unit]
Description=Moonshine Amazon-FMR/Ergo 1.1T Rank-0 Server (Hybrid TP=2 + EP=2)
After=network-online.target

[Service]
Type=simple
ExecStart=/path/to/ergo-tp2-rank0.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

---

## 7. Verification & Qualification Gates

1. **Portable CPU suite (no GPU or weights):**
   ```sh
   make -j4 test-cpu
   make test-ergo-schema
   ```
   Covers architecture contract, config fail-closed checks, SafeTensors manifest, MZG2 bundle manifest, OpenAI codec, SentencePiece BPE tokenizer + control-token sanitization, numerical ops, hybrid SWA-512/global KV + paired `TP=2` canonical `ERGOKV1` export/import + corruption rejection, attention bit-exactness, global Decayed-LFU tiered cache, dual-link `ergo_tp` transport + fail-closed handshake, and prompt-lookup speculation.

2. **4-Layer live `TP=2` parity gate (`tests/ergo_tp2_parity_gate`):**
   Build `make tests/ergo_tp2_parity_gate` and compare single-node vs `TP=2 + EP=2` across Layer 0 (dense), Layer 1–2 (SWA-512 MoE), and Layer 3 (Global NoPE MoE), verifying cosine similarity (`0.99999+`), greedy token identity, SWA truncation, warm prefill, and `VmSwap = 0.00 MiB`.

3. **Progressive long-context needle gate (`tools/ergo_needle_gate.py`):**
   ```sh
   python3 tools/ergo_needle_gate.py \
     --url http://127.0.0.1:8080 \
     --api-key "$MOONSHINE_API_KEY" \
     --targets 2048,4096,16384
   ```

---

## 8. Measured Performance (`gfx1151`, 64-Layer 1.1T, `VmSwap = 0.00 MiB`)

Measured on an AMD Ryzen AI Max+ PRO 495 (192 GB, `gfx1151`, Samsung 990 Pro TLC NVMe) alone vs paired with a 128 GB `gfx1151` follower over dual USB4 links (`64K` context, `--static-q8`, standalone MZG2-Ergo bundle):

| Configuration | Plain Decode | Prompt-Lookup (`k=5`) Decode | Sustained Warm Prefill | Longest Qualified Needle Gate |
|---|---:|---:|---:|---|
| Single-node 192 GB (`63/256` slots, `chunk=512`) | `1.32 tok/s` (`74.5%` hit) | — | `7.4 tok/s` | `12,443` tokens (**PASS**, `swap=0.00 MiB`) |
| Hybrid `TP=2 + EP=2`, 1× NVMe (`68+45=113/256`, `chunk=2048`) | `2.07 tok/s` (`87.1%` hit) | `2.29–2.30 tok/s` | `19.4 tok/s` (`24.8K` prompt) | **`24,780` tokens** (**PASS**, `swap=0.00 MiB`) |
| Hybrid `TP=2 + EP=2`, 2× NVMe (`990 PRO` + `9100 PRO`) | `2.48–2.74 tok/s` (`91–93%` hit) | `2.42+ tok/s` (bit-exact) | `38.6 tok/s` (`2K` chunk) | bit-exact (`swap=0.00 MiB`) |
| **Hybrid `TP=2 + EP=2`, 4-Lane NVMe** (`--mzg2-dir2` on both ranks) | **`2.86–3.08 tok/s`** (`91–93%` hit) | **`2.90+ tok/s`** (bit-exact) | **`42.2 tok/s`** (`2K` chunk) | bit-exact (`swap=0.00 MiB`) |

### Optional Multi-Drive NVMe Acceleration (`--mzg2-dir` / `--mzg2-dir2`)
- **Dual-NVMe (`TP=2 + EP=2`):** Mirror `expert-store-mzg2/` onto a fast NVMe on Rank 1 and pass `--mzg2-dir /path/to/expert-store-mzg2` to `tools/ergo_tp_follower` (with `moonshine-bundle.json` alongside it or `--mzg2-manifest-sha256`). Rank 0 splits prefill misses 50/50 across both nodes (warming Rank 1's L2 directly with zero USB4 fills), interleaves cached hits with NVMe misses, and offloads half of `>= 2`-miss decode layers to Rank 1 with direct L2 admission.
- **Per-Expert 2-Drive Striping (single-node `TP=1` or 4-lane `TP=2`):** Mirror `expert-store-mzg2/` onto a second local NVMe on either or both hosts and pass `--mzg2-dir2 /path/to/mirror --mzg2-split-pct <drive0_pct>` (default `62` on Rank 0 / `64` on Rank 1, measured `10.74 + 10.55 = 21.29 GiB/s` random `O_DIRECT` across 4 drives). Each `29 MiB` expert read is split at a 4 KiB-aligned boundary and submitted as a 2-SQE batch on one unified `io_uring` ring (`2×S` registered fixed buffers) for zero head-of-line blocking and zero MZG2 re-encoding.

Additional qualified gates on the `TP=2 + EP=2` production service:
- **Paired `TP=2` disk KV prefix cache:** `1,201`-token prompt (`111.39s` cold) → `171 MiB` canonical `.ergokv` → unrelated clobber → multi-turn continuation hit `prefix_disk_hits` (`1,201/1,233` cached tokens, `28.79s` incl. 48 decode tokens) with exact early-needle recall (`>1,200` tokens back) and `VmSwap = 0.00 MiB` on both hosts. At `24,780` tokens, exported a `1.7 GiB` canonical `.ergokv` with `VmSwap = 0.00 MiB`.
- **Supervisor `SIGKILL` recovery:** Killing `ergo_server` mid-session caused Rank 1 to cleanly close the session (`err=0`, `VmSwap = 0.00 MiB`) and remain listening, while `ergo_supervise.py` automatically respawned Rank 0, reconnected, reloaded all 64 layers in `82s`, and resumed serving with `VmSwap = 0.00 MiB`.

## 9. API Notes

- Public model ID: `Amazon-FMR/Ergo` (exposed at `GET /v1/models` and `POST /v1/chat/completions`).
- Supports JSON and SSE streaming (`stream: true`), `reasoning_content` (`<ctrl1>..<ctrl2>`), function tool calls (`<ctrl3>..<ctrl4>`), `temperature` / `top_p` / `top_k` / `seed` sampling (default greedy `temperature: 0`), and `GET /health` off-inference control thread (`503 slot_busy` while a request is active).
- For exact multi-turn prefix reuse (RAM or disk), clients should replay the assistant turn verbatim (including `reasoning_content` when present).

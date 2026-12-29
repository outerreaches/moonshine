# Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) & Nano (`95B-A7B`) — Single-Node Guide

Moonshine includes a native C/HIP ROCm lane for **Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`)** (422B total / 24B active parameters, 6-shard native BF16 + OCP MXFP4 GGUF + companion `blk.52` native MTP GGUF) targeting 128 GB Strix Halo / 192 GB Gorgon Halo unified-memory APUs (`gfx1151`), and a compile-time **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** variant (`make nc5n`, `-DNC5F_VARIANT_NANO=1`) qualified down to **32 GB / 24 GiB GTT `gfx1103` handhelds** (Lenovo Legion Go S).

> **Support boundary:** Built and qualified on x86-64 Linux with ROCm 7.2 (`gfx1151` 128/192 GiB APUs for Flash; native `gfx1103` TheRock 7.13 32 GiB / 24 GiB GTT handheld for Nano, `1×` Gen4 NVMe, `VmSwap = 0 KiB`). Other GPUs, ROCm versions, and operating systems are unqualified. Model weights are not included and remain governed by the upstream Mistral license.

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
- Tests for the architecture, tokenizer, speculative sampling, KV pool, scheduler, server and vision encoder

### Memory budgeting & unit gates
```sh
python3 tools/nc5f_budget.py
./tests/test_nc5f_architecture /path/to/mistral5-flash
./tests/test_nc5f_tokenizer /path/to/mistral5-flash
./tests/test_nc5f_spec_sample
./tests/test_nc5f_kv_pool
./tests/test_nc5f_scheduler
./tests/test_nc5f_server
./tests/test_nc5f_vision /path/to/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf /path/to/sample.jpg
```

---

## 3. Building the MZG2-Flash Expert Store

The following loop transcodes and verifies all 36 MoE layers on the GPU.
With the original six GGUF shards you can also build a partial store by
shortening the layer list. Moonshine reads the remaining experts from GGUF.
Keep all six shards for a partial store. Static-only compaction requires all
36 sidecars.

```sh
mkdir -p /path/to/nc5f-mzg2
for L in 3 4 5 7 8 9 11 12 13 15 16 17 19 20 21 23 24 25 27 28 29 30 32 33 34 36 37 38 40 41 42 44 45 46 48 49; do
  ./tools/transcode_nc5f_mzg2_layer \
    --model-dir /path/to/mistral5-flash \
    --out-dir /path/to/nc5f-mzg2 \
    --layer "$L" \
    --threads "$(nproc)" \
    --verify-gpu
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
  --prefill-chunk 512 \
  --reasoning-effort high \
  --model-id Mistral-5-Flash \
  --host 127.0.0.1 \
  --port 8080
```

- For **text-only Q8**, omit `--mmproj` and set `--slots 360`.
- For **native BF16**, omit `--static-q8` and set `--slots 328` (or `320` with `--mmproj`).

### 128 GiB Flash (full and partial MZG2)

Start with **204 slots per MoE layer**, resident embeddings and MTP K=2 on a
128 GiB Strix Halo APU. For long, single-client prompts, reading BF16 embedding
rows on demand (`--disk-embed`) together with the 5-phase scratch sharing
makes room for **220 slots per layer** (`7,920` resident experts, `42.97%` of
all `18,432` routed experts) while keeping `~11.2–11.8 GiB` host headroom and
`VmSwap = 0 KiB`. Four sessions share the 65,536-token KV pool and up to two
can decode together.

The recommended layout places the **complete 36-layer MZG2 store** (`173 GiB`,
all `18,432` GPU-verified experts) on the fastest local NVMe drive and compacts
the 6 raw GGUF shards (`231.5 GiB`) into the single `30.7 GiB` static-only
GGUF alongside `mtp` (`12 GiB`) and `mmproj` (`3.2 GiB`) — `46 GiB` total
(`~201 GiB` reclaimed). If you keep the original six shards, you can also run
a partial store (for example the earlier 12-layer subset
`3 4 7 9 11 12 13 15 16 17 24 45`); Moonshine reads the remaining layers from
GGUF.

```sh
model=/path/to/mistral5-flash      # static-only GGUF + mtp + mmproj (46 GiB)
store=/path/to/nc5f-mzg2           # all 36 layer-*.mzg2 sidecars (173 GiB)
./tools/nc5f_server \
  --model-dir "$model" --mzg2-dir "$store" \
  --mtp "$model/mtp-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf" --mtp-k 2 \
  --mmproj "$model/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf" --mmproj-stream \
  --static-q8 --disk-embed --slots 220 --prefill-chunk 6144 \
  --ctx 65536 --kv-slots 4 --max-batch 2 \
  --reasoning-effort high --model-id Mistral-5-Flash \
  --host 127.0.0.1 --port 8080
```

For the 204-slot baseline, remove `--disk-embed` and change `--slots 220`
to `--slots 204`. Without MTP, the earlier Q8 profile used 228 slots.
For shared interactive service, start with `--prefill-chunk 512` or `1024`
to limit how long a newly arrived request waits for the current chunk.

With all 36 sidecars, the startup log should show `disk_embed=ON`,
`slots=220/L` and `mzg2_experts=18432` (or `mzg2_experts=6144` for a 12-layer
partial store). Check memory under a representative load from a second terminal
on the same host.

```sh
curl -fsS http://127.0.0.1:8080/health
grep '^MemAvailable:' /proc/meminfo
```

Reduce `--slots` if `vm_swap_kib` rises above zero or the host lacks room
for vision and parked sessions. To compare decode misses, take the difference
between `cache_misses` in two idle health snapshots bracketing the same
workload. The request log reports prefill misses separately.

#### Measured results on 128 GiB

The tests used a Ryzen AI Max+ 395 (`gfx1151`), ROCm 7.2.0, Q8 static
matrices, MXFP4 experts and the shared KV pool above. Requests used greedy
sampling and low reasoning effort. Each comparison started with a fresh
worker. Read volumes are deltas of the worker's Linux `read_bytes` across
both prefill and generation.

**Long prompt.** With 204 slots and resident embeddings (12-layer partial
MZG2), a 4,406-token code prompt took five expert passes at 1,024 tokens per
chunk and one at 6,144. Prefill fell from **121.60 to 51.50 seconds** and
full-request reads from 510.78 to 280.86 GiB. Migrating all 36 MoE layers to
MZG2 on the faster NVMe drive (`Samsung 9100 PRO`) with static-only GGUF and
WMMA window coalescing further dropped that same 4,406-token prefill to
**29.37 seconds (`150.0 t/s`)** and a 6,255-token two-chunk boundary prompt to
**22.24 seconds (`281.2 t/s`)**.

**Larger expert cache & full 36-layer MZG2.** With `--prefill-chunk 6144`, the
worker processed a code prompt (`4,406` tok) and its follow-up (`+270` tok),
then a prose prompt (`58` tok) and its follow-up (`+151` tok). All four
configurations made `393,043` decode lookups and returned `1,272` completion
tokens in total.

| Four-request replay | 204 slots, resident, 12-MZG2 | 218 slots, disk-embed, 12-MZG2 | 218 slots, disk-embed, **36-MZG2 + opt** | **220 slots, disk-embed, 36-MZG2 + opt** |
|---|---:|---:|---:|---:|
| Decode misses | 28,573 | 23,804 | 23,804 | **23,213** |
| Decode hit rate | 92.73% | 93.94% | 93.94% | **94.09%** |
| Full-request reads | 516.82 GiB | 460.25 GiB | 428.68 GiB | **421.92 GiB** |
| `code` (`4,406t`) prefill / decode | `108.4` / `8.97 t/s` | `91.2` / `7.64 t/s` | `150.0` / `14.10 t/s` | **`150.0` / `14.17 t/s`** |
| `prose-full` (`668t` gen) decode | `10.01 t/s` | `9.14 t/s` | `15.67 t/s` | **`15.84 t/s`** |
| Device GTT (after text / after boundary) | `108.75` GiB | `110.42` / `110.48` GiB | `109.41` / `109.47` GiB | **`110.20` / `110.25` GiB** |
| Host `MemAvailable` (text / boundary) | `13.11` GiB | `11.41` / `10.99` GiB | `12.32` / `11.99` GiB | **`11.59` / `11.18` GiB** |
| Worker swap (`VmSwap` / `pswpout`) | 0 KiB / 0 | 0 KiB / 0 | 0 KiB / 0 | **0 KiB / 0** |
| Total 4-request wall time | 190.29 s / 220.73 s | 214.86 s | **123.43 s** (`1.74×`) | **122.55 s** (`1.75×`) |

Moving the remaining 24 layers from raw GGUF on the secondary NVMe to MZG2 on
the primary NVMe cut total 4-request wall time by **`42.6–43.0%` (`1.74–1.75×`
faster)**, lifted `prose-full` decode from `9.14 → 15.84 t/s` (`+73%`), and
trimmed read bytes by `6.9%` at `218` slots (`8.3%` at `220` slots). The
5-phase scratch optimization reclaimed `1,032 MiB` (`110.42 → 109.41 GiB` GTT
at `218` slots), allowing `220` slots (`+72` experts) to run at **lower GTT
(`110.20 GiB`) and higher `MemAvailable` (`11.59 GiB`)** than the earlier
`218`-slot build. All six replay streams (`code`, `code-reuse`, `prose-full`,
`followup-full`, `vision` in `5.46 s`, and `6,255`-tok `boundary` at
`281.2 t/s`) matched their reference `stream_sha256` digests and MTP
acceptance counts bit-for-bit, `B=2` concurrent decode passed with zero swap,
and per-layer SSE `: keepalive` frames arrived every ~5 s throughout both the
`4,406`-token (`5` keepalives) and `6,255`-token (`4` keepalives) prefills.

### Prefill and scheduling

- **Prefill chunk size.** `--prefill-chunk` defaults to 64 tokens. Flash accepts `1..6,144` and Nano `1..1,024`; out-of-range values (including `0`) fail closed with exit status `2`. Start with 512 or 1,024 on a 128–192 GiB APU, or 64 on a 24 GiB handheld. Activation scratch scales with `max(prefill_chunk, 64)` even for short prompts.
- **Scratch memory.** The worker reuses one `phase_scratch` allocation across five mutually exclusive phases on `w->stream`: `1,024`-token tiled GDP attention (`175.3 MiB`), DSA attention (`306.0 MiB`), dense/shared feed-forward (`264.0 / 84.0 MiB`), routed MoE (`360.0 MiB` accumulators + `exp_inter_bf16` capped at `4,096` rows = `56.0 MiB`), and post-trunk MTP staging (`h_final_f32` + `mtp.eh_bf16` = `264.0 MiB`), while sizing `mtp.x_f32` to `kMaxBatch` rows (`88 KiB`). At `6,144` Flash rows the high-water mark is **`416 MiB`** (saving **`2,130 MiB`** vs unshared buffers, including `1,032 MiB` over the earlier `660 MiB` layout). Raising `--slots` by one adds 36 experts across the model (`401.625 MiB` on Flash). Check available memory and swap under load before increasing the cache.
- **Large single-client Flash prompts.** When experts spill to NVMe, a larger chunk lets more tokens share each expert read. Try `--prefill-chunk 6144` if several GiB of headroom are available. A 4,406-token prompt then takes one pass instead of five with 1,024. Check `prefill_chunks` and `prefill_misses` in the request log. Set `NC5F_PREFILL_PROFILE=1` for a summary or `=2` for a GPU breakdown.
- **Expert grouping.** A larger chunk shares each expert fetch across the chunk. Within that chunk, Moonshine classifies each `1,024`-token window independently into small-batch (`count <= 4`) or WMMA (`count >= 5`). Small-batch windows stay isolated per `1,024`-token slice to preserve exact `chunk=1024` arithmetic, while contiguous WMMA windows coalesce up to `4,096` tokens per expert launch to cut kernel-launch overhead without changing the WMMA tile arithmetic. Different chunk sizes can still cause numerical differences, especially for short tails. Verify greedy replay on your own prompts if reproducibility matters.
- **Scheduling trade-off & prefill keepalives.** Each chunk runs to completion. With another live request the server caps the next chunk at 1,024 tokens or the configured size, whichever is smaller. During multi-second prefill chunks, the worker invokes a per-layer tick callback (`nc5f_worker_set_layer_tick_cb`) to send SSE `: keepalive` comments every 5 seconds and detect client disconnects without waiting for the chunk to finish. A new request arriving mid-chunk still waits for the active chunk, so prefer smaller chunks for interactive shared use.

### Storage and server options

- **Dual-NVMe mirror (optional):** add `--mzg2-dir2 /path/to/mirror --mirror --drive0-pct 50`.
- **Memory & cache tuning flags:** `--disk-embed` keeps `token_embd.weight` file-backed via `pread()` (`-1.50 GiB` GTT on Nano / `-2.50 GiB` on Flash); `--half-life <N>` tunes Global DLFU decay half-life (default `32`, `16` recommended on tight caches); `--per-layer-dlfu` switches to per-layer DLFU; `--mtp-draft-q4` enables a draft-only symmetric `Q4_32` shadow of `output_head` (`~432 MiB` on Nano, `s_pair[256]` 1-lookup LDS LUT + 3-way prefetch cuts `K=2` draft `18.9 → 11.4 ms`, strictly quality-neutral since trunk verification still uses `Q8_128`).
- **Lossless speculative rejection sampling (`temperature > 0`):** enabled automatically whenever `--mtp` and `--mtp-k > 0` are active; preserves the exact `(temperature, top_k, top_p)` target distribution via Leviathan/Chen rejection sampling with GPU threshold logit compaction (`< 0.3 ms`/step).
- **Multi-slot paged DSA KV, session isolation & continuous batched decode (`--kv-slots`, `--max-batch`, `--gdp-host-park`, `--decode-per-prefill-chunk`):** shares one `256`-token paged DSA KV pool across up to `64` session slots (default `--kv-slots 8` Flash / `4` Nano), parking inactive GDP states + prompt checkpoints in host RAM (`--gdp-host-park`, default ON = `0 B` extra GTT) with size-aware LRU shielding large sessions (`--protect-min-tokens 2048`) from short probes and chunk-boundary preemption (`--no-preempt` to disable). Continuous batched decode (`--max-batch <1..4>`, default `4` Flash / `1` Nano) keeps `max_batch` GPU GDP execution lanes resident (`+188.7 MiB` GTT at `B=4` Flash) to decode up to `4` independent sessions in one trunk pass with dynamic MTP throttling (`B=1 → K=2`, `B>=2 → K=0` with batched MTP KV catch-up for instant `K=2` re-engagement on drop to `B=1`) and decode-prefill interleaving (`--decode-per-prefill-chunk 4`).
- **Native Pixtral vision (`--mmproj <path>` + optional `--mmproj-stream`):** accepts OpenAI `image_url` content parts with `data:image/...;base64,...` payloads (fail-closed: remote HTTP/file URLs are rejected with HTTP 400). Adding `--mmproj-stream` validates all 277 tensors at startup with `0 B` permanent GPU memory, streams the 30 BF16 ViT blocks on demand through a single `104 MiB` GPU slab overlapped with background `pread()` (`memcmp == 0` bit-exact vs resident `--mmproj`), and frees all temporary weight/scratch allocations before returning — preserving 100% of expert cache slots on memory-constrained nodes.
- **Endpoints:** `GET /health` (ready, phase, `active_batch`, `decoding_batch`, `max_batch`, `queue_depth`, `kv_slots_*`, `kv_pages_*`, `prefill_preemptions`, `slot_evictions`, `vision`, `vision_stream`, `prefix_reuse`, `total_cached_tokens`, cache hit%, `vm_rss_gib`, `vm_swap_kib`), `GET /v1/models`, `OPTIONS *` (CORS), `POST /v1/chat/completions` (streaming SSE with 5 s `: keepalive` & client-disconnect cancellation, non-streaming JSON, `reasoning_content`, native `tool_calls` with `tool_choice="none"` gating, multimodal `image_url`, `reasoning_effort` = `low`/`high`/`max`, optional `response_format` `json_schema`, stop sequences, Bearer auth via `--api-key`).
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

### Prefill Optimization Pass (`nc5f_worker` / `ergo_rocm_ops` / `nc5f_prefill_ops` / `nc5f_rocm_ops`)

Three-pass quality-neutral prefill campaign targeting both I/O pipelining and RDNA3/3.5 WMMA compute efficiency:
- **Pass 1 (Async Ring + Multi-Scratch + Warm Planner + Overlap):** Replaced rigid 16-slot wave `hipStreamSynchronize` barriers with a per-slot `hipEvent` ring (early-recorded immediately after MZG2/raw decode for admitted misses) + LBA-sorted miss queue + interleaved resident hit launching; allocated `16` dedicated scratch slots so DLFU-rejected misses use 2D batched MZG2 decode + fused `mxfp4_multi_hit` instead of serializing 1-by-1; switched prefill to recency-weighted `ergo_expert_cache_advance_prefill_epoch` + `ergo_expert_cache_plan_prefill_warm` (early-exit + full layer hit protection); hoisted router-independent `latent_down + attention + shared_ffn` ahead of `router_ev` sync; and replaced `atomicAdd` write compaction in `dsa_topk_select_radix_batch_kernel` with deterministic wave32-ballot prefix scans (100% bit-reproducible above `2,048` tokens with monotonically ascending KV reads).
- **Pass 2 (Dynamic Chunks up to `1024` + 2D-Batched Fused MXFP4 WMMA MoE):** Raised `NC5F_MAX_PREFILL_CHUNK` `128 → 1024` with dynamic `chunk_cap` allocation (zero GTT penalty at `chunk=64`), widened `MultiHitUpArgs`/`MultiHitDownArgs` indices to `uint16_t`, and collapsed 5 unfused `m >= 5` expert kernels (`gather + UP + ReLU² + DOWN + scatter`) into 2D-batched (`grid.z = n_exp <= 32`) fused bit-exact MXFP4 WMMA MoE across 4 buckets (`16×64 w2`, `32×64 w4`, `64×128 w8`, `128×128 w8`) with smooth `(limit * tanhf(x / limit))^2` BF16-rounded epilogue and direct weighted scatter.
- **Pass 3 (Pure-VALU FP4→BF16 + Zero-Spill `Q8_128` `128×128` WMMA + Attention/GDP/Norm):** Replaced constant-memory FP4 LUT fetches (`72–138 global_load_b32`/K-iter) in MXFP4 WMMA with a pure-VALU zero-memory, zero-`ds_bpermute` bit-exact FP4→BF16 decoder (`4,000/4,000` `(nib, scale)` pairs bit-exact, `0` spills); added M-fastest L2-reusing `q8_128_wmma_128x128_k64_w8_kernel` (`#pragma nounroll` on `ks`/`kk` → `184` VGPRs, `0` spills); vectorized `dsa_mqa_prefill_kernel` with 128-bit `uint4` loads + tile-8 online softmax rescaling (`-16.3%` `dsa_core`); cut `gdp_delta_chunk_kernel` from 4→2 barriers/tok; and replaced FP64 reductions in chunk LayerNorm/RMSNorm/MTP-concat with FP32 wave32-shuffle.

Verified on **192 GiB Gorgon Halo** (`gfx1151`, `--static-q8 --slots 352 --ctx 16384 --mtp-k 2`, `1× Gen4 NVMe`, `VmSwap = 0 KiB`; `test_nc5f_rocm_ops` PASS `cos=0.99999866`; `--test-batch-exact` & `--test-prefix-reuse` `0.000000` max diff, `40/40` exact tokens):

| Workload (`Mistral 5 Flash 422B-A24B`) | Baseline (`chunk=64`) | Baseline (`chunk=128`) | **Pass 1–3 (`chunk=512`)** | **Pass 1–3 (`chunk=1024`)** | Speedup vs `chunk=64` |
|---|---:|---:|---:|---:|---:|
| **`4K` (`4,096` tok) Cold Cache** (`~11.2K` SSD misses) | `77.23 t/s` (`53.04 s`) | `91.33 t/s` (`44.85 s`) | **`151.80 t/s`** (`26.98 s`) | **`165.85 t/s`** (`24.70 s`) | **`2.15×`** (`1.82×` vs `128`) |
| **`4K` (`4,096` tok) Warm Cache** (`0` SSD misses) | `~110.5 t/s` (`37.05 s` non-I/O) | `~140.1 t/s` (`29.24 s` non-I/O) | **`275.87 t/s`** (`14.85 s`) | **`328.64 t/s`** (`12.46 s`) | **`2.97×`** (`2.35×` vs `128`) |
| **`12K` (`12,288` tok) Cold Cache** (`12.4K` SSD misses) | — | `74.85 t/s` *(12.5K prior)* | — | **`237.64 t/s`** (`51.71 s`) | **`3.17×`** vs prior `128` |
| **`12K` (`12,288` tok) Warm Cache** (`0` SSD misses) | — | `85.6 t/s` *(prior compute)* | — | **`313.44 t/s`** (`39.20 s`) | **`3.66×`** vs prior `128` |
| **Post-Prefill Decode (`MTP K=2` STEADY)** | `22.67 t/s` | `22.18 t/s` | — | **`22.20–22.53 t/s`** (`100%` acc/hit) | preserved |

### Kernel & MTP Fast-Path Pass (`nc5f_batch_ops` / `nc5f_fast_gemv` / `nc5f_rocm_ops`)

Shape-dispatched 128-bit `uint4` Q8_128 & BF16 GEMM/GEMV (`cols > 2048` → `242–266 GB/s`; `cols <= 2048` → `504–733 GB/s`), hoisted LDS-LUT MXFP4 grouped UP/DOWN (`float2 s_lut2[256]` + `s_lut[16]`), parallel 256-thread register-resident top-10 router, single-pass `float4` wave32-shuffle RMSNorm (`hc_read` & `sum10`), and fused register-resident `gdp_conv1d_silu_batch_snap` / `gdp_delta_batch_snap` (eliminating 240 rollback `hipMemcpyAsync` launches/step) yield the following verified bit-exact gains (`--test-batch-exact`: `B=4 vs B=1 max_abs_logit_diff = 0.000000`, `Rollback max_abs_leak = 0.000000`, `40/40` exact vs `llama.cpp`, `VmSwap = 0 KiB`):

| Host / Profile (`--static-q8`, `--mtp-sweep --batch-prefill`) | `K=0` (`B=1` warm) | `K=1` warm | `K=2` warm (ALL / STEADY) | `K=3` STEADY | `K=2` unseen STEADY | Warm Prefill (`46t`) |
|---|---:|---:|---:|---:|---:|---:|
| **192 GiB** (`352/L`, full MZG2) | `9.99 →` **`10.97 t/s`** (`+9.8%`, `97.8%` BW roofline) | `13.69 →` **`15.37 t/s`** (`+12.3%`) | `15.11/15.65 →` **`17.18 / 17.78 t/s`** (`+13.7%`) | `14.93 →` **`16.80 t/s`** (`+12.5%`) | `10.31 →` **`10.89 t/s`** (`+5.6%`) | `72.4 →` **`77.2 t/s`** (`+6.7%`) |
| **128 GiB** (`204/L`, partial MZG2) | `9.69 →` **`10.62 t/s`** (`+9.6%`) | — | `14.74/15.25 →` **`16.65 / 17.23 t/s`** (`+13.0%`) | `14.17 →` **`15.58 t/s`** (`+10.0%`) | `8.04 →` **`8.32 t/s`** (`+3.5%`) | — |

Key exactness gates:
- **GDP 3-snapshot rollback zero-leakage:** `max_abs_leak = 0.000000` across all `262,144` logits.
- **Multi-turn GDP + DSA KV prefix reuse:** `max_abs_logit_diff = 0.000000` across all `262,144` logits and `40/40` exact tokens for live 0-copy reuse, B=1 GDP checkpoint restore, and chunk-64 GDP checkpoint restore.
- **Multi-slot paged KV & continuous batched decode (`--paged-kv-check`, `--batch-decode-check`, live `nc5f_server --max-batch 4`):** `0.000000` max logit diff and `EXACT` tokens across shuffled fragmented `256`-token pages mixing short (`<=128`), medium (`>128`), and sparse (`>2048`, `@4140/@4476`) sessions simultaneously at `B=2` and `B=4`; instant `B=4→1` MTP `K=2` re-engagement (`100%` accept, `EXACT`); `B=1 (K=0)` `11.30 t/s` → `B=2 (K=0)` **`19.14 agg t/s`** (`1.69×`) → `B=4 (K=0)` **`29.41 agg t/s`** (`2.60×`, exceeding `B=1 K=2` `24.99 t/s`); live HTTP `B=4` **`25.41 wall agg t/s`** (`1.67×` faster than warm serial `MTP K=2` `15.23 wall agg t/s`, 4/4 character-identical) + `4,105`-tok prefill interleaved with active SSE decode (`0.82 s` max gap) + `4,105/4,116` follow-up prefix reuse (`1.88 s`, `VmSwap = 0 KiB`).
- **Lossless speculative rejection sampling (`tests/test_nc5f_spec_sample`):** `200,000`-trial statistical exactness (`TV = 0.00104`, `chi2 = 1.0` at `T=0.6 top_p=0.95 top_k=8`; `100.0%` accept when `p == q`; negative control `TV = 1.0000`).
- **Pixtral vision parity (`test-1.jpeg`):** exact `463` prompt tokens, `647 ms` warm GPU ViT encode (`bit_exact_repeat = YES`, `0` NaNs), and character-for-character matching reasoning + headline/date transcription against the `llama.cpp` reference.
- **Deterministic rank-ordered MoE reduction:** `0.000000` cold-vs-warm logit delta across all `262,144` logits.
- **MZG2-Flash GPU verify:** `18,432 / 18,432` experts bit-exact, `0` raw tiles, negative SHA-256 & 1-byte corruption tests rejected fail-closed.
- **`tekken-num3` tokenizer parity:** `38/38` `code_short`, `45/45` `prose`, `12,507/12,507` `ctx_8k` (`1.10 ms`) token-identical to `llama.cpp`.

---

## 6. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) — Summary & Handheld Guide

`make nc5n` compiles the same engine with `-DNC5F_VARIANT_NANO=1`, producing `tools/nc5n_server`, `tools/nc5n_bench`, `tools/transcode_nc5n_mzg2_layer`, `tests/test_nc5n_architecture`, and `tests/test_nc5n_vision` for **Mistral 5 Nano (95B total / 7B active)**.

> For the complete **Lenovo Legion Go S and compatible 32 GB / 24 GiB GTT `gfx1103` handheld setup** — including Linux/SteamOS `24 GiB` GTT + `amdgpu.cwsr_enable=0` GRUB tuning, memory ledger, `systemd --user` template, and operational gotchas — see the dedicated **[docs/handheld-gfx1103.md](handheld-gfx1103.md)** guide.

### 6.1 Pinned Nano Model Contract
- **Source checkpoint:** `1,048` tensors (`54.022 GiB` payload: `992` static tensors `9.397 GiB` + `56` routed MXFP4 tensors `44.625 GiB`).
- **Topology (`40` layers):** `32` GDP layers (`4` dense at `0, 1, 38, 39`, `8` no-FFN at `2, 6, 11, 16, 21, 26, 31, 35`, `20` GDP+MoE; `24` heads, `state=128`, `d_v=64`, `r=3`, no `decay_min` clamp) + `8` DSA+MoE layers (`3, 7, 12, 17, 22, 27, 32, 36`; `16` Q / `1` KV, `head_dim=256`, `4`-head Lightning Indexer `top_k=2048`), `d_model=3072`, `3` HC streams.
- **MoE (`28` layers × `512` routed experts = `14,336` total):** `top_k=10`, `768 → 4096 → 768` (`ReLU²` clamp `16`, `router_bias_space="score"`), **`3.1875 MiB`/expert** (`204` exact `16 KiB` tiles, `26` MZG2 grid blocks). Verified MZG2 store occupies `40.626 GiB` (`-8.96%`, `0` raw tiles); combined with static-only GGUF (`9.415 GiB`), companion `blk.40` MTP (`4.762 GiB`, with `ffn_pre_exp_norm`), and optional Pixtral BF16 `mmproj` (`3.144 GiB`, `2048 → 3072 → 3072` projector), the complete deployed store fits in **`57.947 GiB`** (`54.803 GiB` text-only).
- **SteamOS / tight `RLIMIT_MEMLOCK` compatibility:** `k3_io_uring.c` automatically falls back from `IORING_OP_READ_FIXED` to `IORING_OP_READ` when `IORING_REGISTER_BUFFERS` returns `ENOMEM`/`EPERM` (e.g., SteamOS `8 MiB` memlock limit).

### 6.2 Build & Serve on `gfx1103` (32 GB / 24 GiB GTT Handheld)

```sh
# Build for default gfx1151, or cross-compile for native gfx1103 (e.g., Legion Go S):
make HIPCC=/opt/rocm/bin/hipcc ROCM_ARCH=gfx1103 NC5N_CPUFLAGS="-march=znver4" -j$(nproc) nc5n

# Recommended 24 GiB GTT handheld 128K serving profile (2.25 GiB GTT headroom with Steam Gaming Mode):
HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1 HSA_XNACK=0 ./tools/nc5n_server \
  --model-dir /path/to/mistral5-nano-static \
  --mzg2-dir /path/to/nc5n-mzg2 \
  --mtp /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --mtp-k 2 \
  --mtp-draft-q4 \
  --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --mmproj-stream \
  --static-q8 \
  --disk-embed \
  --slots 151 \
  --ctx 131072 \
  --prefill-chunk 512 \
  --half-life 16 \
  --reasoning-effort high \
  --model-id Mistral-5-Nano \
  --host 127.0.0.1 \
  --port 8113
```

- **Important `gfx1103` notes:** Do **not** set `HSA_OVERRIDE_GFX_VERSION`; export `HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1 HSA_XNACK=0`; use `--slots 151 --ctx 131072 --mtp-draft-q4 --prefill-chunk 512` (`~21.88 GiB` idle GTT, `2.12 GiB` headroom) when `amdgpu.cwsr_enable=0` is set (or cap `--prefill-chunk` at `64` if `cwsr_enable=1`, or `--slots 176 --ctx 16384` for `16K`-only high-cache mode). Adding kernel parameter `amdgpu.cwsr_enable=0` on Phoenix `gfx1103` prevents `MES REMOVE_QUEUE` preemption timeouts under an active compositor and unlocks `chunk=512/1024`.

### 6.3 Lenovo Legion Go S Qualification (`gfx1103`, 12 CUs, `24 GiB` GTT, `40 W` PPT, `VmSwap = 0 KiB`)

Includes RDNA3 `v_dot2_f32_bf16` MXFP4 1-lookup `pair[256]` LDS LUT kernels (`w8` 3-way prefetched UP + `w32` `TwoRow` DOWN), `s_pair[256]` `Q4_32` draft head (`K=2` draft `18.9 → 11.4 ms`), `w64` pure-FP32 `Q8_128` GEMV (`cols == 3072 || 4096`), tiled `128K` batched DSA Lightning Indexer + deterministic 4-pass LDS radix top-K + vectorized tile-8 16-head-grouped MQA, 2D batched MZG2 decode, 3-pass prefill pipeline (per-slot `hipEvent` ring, 16 scratch slots, bounded prefill DLFU decay, dynamic `B<=1024` 2D-batched fused pure-VALU MXFP4 WMMA & zero-spill `128×128` Q8 WMMA), 16-tok tiled FP32 router, and fused `hc_write_add2` (`40/40` exact vs `llama.cpp`; `B=4 vs B=1`, rollback, and prefix-reuse max logit diff = `0.000000`):

| Profile / Workload | Prefill | Decode | Cache Hit / Accept | Telemetry |
|---|---:|---:|---|---|
| `nc5n_bench` (`ctx=131072`, `slots=151`, `--mtp-draft-q4`, `K=0/1/2/3` warm) | `34.3–36.6 t/s` (`27t`) | **`14.54` / `16.68` / `16.47` (`16.81` steady) / `15.00` (`15.61` steady) t/s`** | `B=4` gate `116.1 →` **`84.2 ms`** (`-27.5%`), `K=2` dft `11.4 ms` | `21.74 GiB` GTT, `40/40` exact, `0.000000` diff |
| `nc5n_bench` (`ctx=131072`, `slots=151`, `--mtp-draft-q4`, `K=2` unseen prose) | `23.52 t/s` (`27t`) | **`13.51` / `13.86 t/s`** steady | `78.9%` hit, `47.5%` / `50.0%` acc | `40/40` exact, `VmSwap = 0 KiB` |
| `nc5n_bench` (`ctx=131072`, `slots=151`, `--mtp-draft-q4`, **`4K` real, `chunk=512`**) | **`181.25` / `199.34 t/s`** (`22.6` / `20.6 s`, **`2.78–3.06×`**) | **`28.11–31.95 t/s`** (**`29.09–32.09`** steady) | `94.8–99.2%` hit, `100.0%` acc (`dft=11.9 ms`) | `21.88 GiB` GTT, `BOOT_KLOG = CLEAN` |
| `nc5n_bench` (`ctx=131072`, `slots=151`, `--mtp-draft-q4`, **`4K` real, `chunk=1024`**) | **`217.91` / `240.91 t/s`** (`18.8` / `17.0 s`, **`3.34–3.69×`**) | **`27.84–32.64 t/s`** (**`28.45–32.38`** steady) | `94.0–100.0%` hit, `100.0%` acc (`dft=11.9 ms`) | `22.03 GiB` GTT, `BOOT_KLOG = CLEAN` |
| `nc5n_bench` (`ctx=131072`, `slots=151`, `--mtp-draft-q4`, **`16K` real, `chunk=512`**) | **`198.00 t/s`** (`82.75 s`, **`2.90×`** vs `68.31 t/s` @ `64`) | **`26.18 t/s`** (**`25.45`** steady) | `92.8%` hit, `95.5%` acc (`dft=12.1 ms`) | `21.88 GiB` GTT, `40 W`, `BOOT_KLOG = CLEAN` |
| `nc5n_bench` (`ctx=131072`, `slots=151`, `--mtp-draft-q4`, **`64K` / `128K` probes**) | **`59.10` / `55.83 t/s`** (`512t`) | **`18.70` / `17.86 t/s`** (`ver-io = 65.2 / 69.0 ms`) | `87.1%` / `88.1%` hit, `73.1%` / `68.5%` acc | `21.72 GiB` GTT, `VmSwap = 0`, `KERNEL_LOG = CLEAN` |
| **`nc5n_server` (`ctx=131072`, `slots=151`, `--mtp-draft-q4`, live 6/6 SSE E2E)** | **`59.6 t/s`** (`3,101t` `>2K` DSA); **`24.5×` TTFT** (`18.35→0.75s` prefix reuse) | **`21.07 t/s`** math, **`17.51 t/s`** `T=0.6`, **`19.74 t/s`** tools, **`20.72 t/s`** reuse | `81.7–91.3%` hit, `55.3–82.6%` acc; exact `'ORION-7741'` `>2K` needle | `5.69 s` load, **`21.75 GiB` GTT**, `64.0 °C`, `VmSwap = 0`, `KERNEL_LOG = CLEAN` |
| **`nc5n_server` + `--mmproj-stream` (live BF16 Pixtral vision, `0 B` idle VRAM)** | `1.59 s` ViT + `48.8 t/s` (`640×320`); `11.43 s` ViT + **`70.2 t/s`** (`1280×800`) | **`20.46 t/s`** (`640×320`), **`16.87 t/s`** (`1280×800`), **`19.59 t/s`** post-vision reuse | `bit_exact=YES` (`memcmp == 0` vs resident), `60.4–84.1%` acc | `0.000 s` vis init, **`22.25–22.52 GiB` peak → `22.02 GiB` idle**, `VmSwap = 0`, `BOOT_KLOG = CLEAN` |
| `nc5n_bench` (`ctx=16384`, `slots=184` headless ceiling, ref) | `62.71 t/s` (`46t`) | `15.30` / `17.93` / `17.54` (`17.81` steady) t/s (`K=0/1/2`) | `95.9%` of `102.9 GB/s` roofline | `22.93 GiB` GTT, `40/40` exact |

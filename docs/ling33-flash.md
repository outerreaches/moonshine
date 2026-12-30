# inclusionAI Ling-3.3-Flash (`LING33PACK` + DSpark B=5)

Moonshine's **`ling33`** lane (`make ling33`) runs **`inclusionAI/Ling-3.3-flash`** (`560B` total / `25B` active, `72` layers, `1M` native context, MIT license) paired with its companion speculative drafter **`inclusionAI/Ling-3.3-flash-dspark`** (`6.43B` total / `0.58B` active, `B = 5`, MIT license) natively on single-node **AMD `gfx1151` unified-memory APUs** (`128–192 GiB`, `VmSwap = 0`).

> **Current scope & maturity:** This lane provides the full 72-layer native ROCm worker (`ling33_worker.{h,cu}`), DSpark `B = 5` speculative drafter with greedy and lossless `T > 0` Leviathan rejection sampling (`ling33_dspark.{h,cu}`), native Bailing V3 tokenizer, OpenAI chat/tool template & incremental XML stream parser (`ling33_tokenizer.{h,c}`), standalone OpenAI HTTP/SSE server with constant-time Bearer auth and host-RAM LRU session prefix caching (`tools/ling33_server`, `docs/moonshine-ling33.service.example`), pack/transcode tools (`tools/ling33_pack.py`, `tools/ling33_dspark_pack`, `tools/ling33_fp8_to_mxfp4`), CLI benchmark & evaluation harness (`tools/ling33_bench`, `tools/ling33_kld_eval.py`), and portable CPU + ROCm test suites (`tests/test_ling33_*`). Layer-streamed Qwen3-VL vision (`vision.ling33` is already packed) is the next planned milestone; multimodal requests currently fail closed with HTTP `400` (`vision_not_enabled`).

Two routed-expert precisions share the same static spine and worker binary:

| Precision Lane | Routed Experts (`68L × 512`) | Per-Expert Size | On-Disk Store | `128 GiB` Cache Residency (`VmSwap = 0`) | Quality vs Native FP8 |
|---|---|---:|---:|---:|---|
| **Lossless Native FP8** *(Primary / Oracle)* | OCP `E4M3FN` block `128×128` | `15.004 MiB` | `510.1 GiB` + `16.77 GiB` static | `80 / 512` slots/layer (`15.6%`) | **Lossless baseline** (`cos = 0.999989` vs CPU FP8 oracle) |
| **MXFP4 Routed** *(Optional speed tier)* | OCP `MXFP4` (`E2M1` + `E8M0` / 32) | `7.969 MiB` | `270.9 GiB` + `16.77 GiB` static | `136 / 512` slots/layer (`26.6%`) | `100`-tok TF `median_KLD = 0.00228`, `mean_KLD = 0.06615`, `top1 = 92.0%` |

In both lanes, `static.ling33` (`16.77 GiB`, or `15.57 GiB` resident with default `--disk-embed`) stays exact native FP8/BF16, and `posix_fadvise(..., POSIX_FADV_DONTNEED)` drops the static-pack page cache immediately after GPU upload to maintain `VmSwap = 0 KiB`.

---

## Architecture & model contracts

Pinned upstream Hugging Face checkpoints:

- **Base model:** `inclusionAI/Ling-3.3-flash` (`dc830a57e4d00d675978946b7a48f33115a6af6c`, 53 SafeTensors shards, `527.8 GiB` native OCP FP8 E4M3FN block `128×128` + BF16).
- **Companion drafter:** `inclusionAI/Ling-3.3-flash-dspark` (`75169994ab632375fed7c84011b090390ab04abc`, `12.86 GB` BF16).

Key architectural components implemented in `ling33_architecture.{h,c}`, `ling33_rocm_ops.{h,cu}`, `ling33_dspark.{h,cu}`, `ling33_worker.{h,cu}`, and `ling33_tokenizer.{h,c}`:

- **72-layer 7:1 hybrid attention (`H = 4,096`, `V = 157,184`, `max_position_embeddings = 1,048,576`):**
  - **`63` KDA layers (`BailingMoeV3KimiDeltaAttention`):** `H = 64, d = 128`, `conv = 4`, `no_kda_lora = true`, `kda_safe_gate = true`, `kda_lower_bound = -5.0`, head-wise `o_norm` with sigmoid gate. Constant recurrent state = **`252 MiB`** F32 (`63 × 64 × 128 × 128`) + `~18 MiB` conv1d state at any context length.
  - **`9` absorbed MLA + CSA Lightning Indexer layers (`L7, 15, 23, 31, 39, 47, 55, 63, 71`):** `q_lora_rank = 1,536`, `kv_lora_rank = 512`, `qk_rope = 64` (interleaved RoPE, `theta = 2e7`), absorbed `w_kc` / `w_vc`, head-wise `g_proj` sigmoid gate, `index_compress_ratio = 4`, `index_topk = 2,048` (`512` compressed blocks), `wk_gate + wk_gate_ape` weighted block pooling + `LayerNorm`.
  - **Lossless BF16 KV cache (`10,944 B/tok` across 9 layers):** `128K = 1.34 GiB`, `512K = 5.34 GiB`, `1M = 10.69 GiB`.
- **MoE (`4` dense `L0..3` + `68` routed `L4..71`):** `512` routed experts (`top-8`, `n_group = 8`, `topk_group = 4`, sigmoid + expert bias + `routed_scaling_factor = 2.5`) + `1` shared expert (`d_moe = 1,280`), with SwiGLU clamp (`limit = 10.0`) on the final 8 layers (`L64..71`, routed and shared).
- **Deterministic cache-invariant reduction:** All routed MoE outputs are reduced in strict ascending expert-ID FMA order (`ling33_rocm_scatter_store_rows_wt_f32` + `ling33_rocm_moe_reduce8_fma_f32`) for all chunk sizes (`T = 1..1024`), preventing BF16 RMSNorm rounding amplification across cache hit/miss arrival orders.
- **Native `DSpark` (`LingV3ForCausalLMDSparkMLA`, `B = 5`):** 3 MoE MLA layers (`SWA-2048`, `128` experts `top-4` + `1` shared, `target_layer_ids = [55, 63, 71]`, `sample_from_anchor = true`, rank-256 `VanillaMarkov` head + pre-norm `ConfidenceHead`). Supports both lossless BF16 (`11.97 GiB`, `22.2 ms/rnd`) and quality-neutral **MXFP4** (`3.71 GiB`, `15.4 ms/rnd`, identical acceptance under exact target verification), for both bit-exact greedy and mathematically lossless `T > 0` Leviathan speculative sampling. Fused in-register KDA verify snapshots eliminate `1.26 GiB`/round of D2D state copies while keeping zero-recompute rollback bit-exact.
- **Native Bailing V3 tokenizer & OpenAI response parser (`ling33_tokenizer.{h,c}`, `ergo_openai.c`):** Zero-Python C ByteLevel BPE (`156,891` base vocab + `288` added tokens, Unicode NFC + ICU regex) with injection-safe Bailing V3 chat template rendering (system `<tools>` block, fail-closed `400` validation of historical assistant `tool_calls[].arguments`, batched `OBSERVATION` with 1:1 `tool_call_id` reordering that preserves input order on duplicate IDs, and `enable_thinking` / `preserve_thinking` with inline `<think>...</think>` separation and user-wrapped `<tool_response>` skipping) and an incremental token-aware stream parser (`reasoning_content`, `content`, schema-aware XML `<tool_call>` → OpenAI `tool_calls` preserving declared `"string"` and nullable `"string"` `type`/`anyOf`/`oneOf` property types, completion-scoped `call_<completion_id>_<index>` IDs across JSON & SSE, custom `stop` holdback, multi-byte UTF-8 boundary safety, and dual EOS `156895`/`156892`).

---

## Building

```sh
# Portable CPU build & tests (architecture, tokenizer, packers, KLD validation)
make -j$(nproc) ling33-prep
make -j$(nproc) test-cpu

# Full ROCm gfx1151 build (adds ROCm ops, DSpark & worker state tests + ling33_bench + ling33_server)
make -j$(nproc) ling33
```

Outputs:
- `tools/ling33_server` — standalone OpenAI HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`) with constant-time Bearer auth, XML tool calling, thinking channels, paired-1024 prefill with SSE keepalives, greedy + lossless `T > 0` DSpark, and hot GPU + host-RAM LRU session snapshots (`~277 MiB + 10.7 KiB/tok` per parked session, `0` extra GPU VRAM, `0` NVMe writes)
- `tools/ling33_bench` — CLI inference benchmark, `--test-rollback` verifier, `--kld-prompts` batch logit dumper, and `--eval-seq-logits` teacher-forced evaluator
- `tools/ling33_dspark_pack` — C++ multi-threaded DSpark BF16 / MXFP4 packer
- `tools/ling33_fp8_to_mxfp4` — C++ multi-threaded FP8 → MXFP4 routed-expert transcoder (SHA-256 verified)
- `tests/test_ling33_architecture`, `tests/test_ling33_tokenizer`, `tests/test_ling33_server`, `tests/test_nc5f_spec_sample` — portable CPU regression suites including shared speculative sampler parity (run under `make test-cpu`)
- `tests/test_ling33_rocm_ops`, `tests/test_ling33_dspark`, `tests/test_ling33_worker_state` — GPU kernel, drafter wraparound, host-RAM session export/import, lossless `T > 0` sampled DSpark, and full 72-layer state/rollback regression suites

---

## Packing & transcoding bundles (`LING33PACK`)

`LING33PACK` (`LNG33PK1`) packs SafeTensors shards into 4096-byte-aligned files: `static.ling33` (`16.77 GiB`), `vision.ling33` (`0.84 GiB`), 68 per-layer routed expert slabs `experts/layer-004..071.ling33`, plus `manifest.json`, `config.json`, and `tokenizer.json`.

```sh
# 1. Pack lossless native FP8 bundle (zero-PyTorch; supports resuming shard-by-shard)
python3 tools/ling33_pack.py \
  --model-dir /path/to/Ling-3.3-flash \
  --out-dir /path/to/ling33-flash-fp8-moonshine

# 2. Pack companion DSpark drafter (MXFP4 3.71 GiB recommended; omit --mxfp4 for 11.97 GiB BF16)
./tools/ling33_dspark_pack \
  --in /path/to/Ling-3.3-flash-dspark/model.safetensors \
  --out /path/to/Ling-3.3-flash-dspark/dspark-mxfp4.ling33 \
  --mxfp4 --threads $(nproc)

# 3. Optional: transcode FP8 routed experts -> MXFP4 (3.98 GiB/layer = 270.9 GiB total)
./tools/ling33_fp8_to_mxfp4 \
  --in-dir /path/to/ling33-flash-fp8-moonshine/experts \
  --out-dir /path/to/ling33-flash-mxfp4-experts \
  --threads $(nproc)
```

---

## Correctness, parity & KLD verification (`128 GiB` Sparky, `VmSwap = 0`)

- **72-layer FP8 vs independent CPU FP8 oracle (`tools/ling33_ref_oracle.py --max-layers 72`):**
  - `T = 6` (F32 GEMV-MT): hidden `cos = 0.999922`, logits `cos = 0.999989`, exact `top1 = 268`.
  - `T = 12` (RDNA3.5 WMMA): logits `cos = 0.983675`, exact `top1 = 198`.
- **Cache-size & repeatability invariance:** 4/4 identical SHA-256 prefill logit hashes across 3 repeated prompts and reduced cache capacity (`slots = 64` vs `16` on FP8; `slots = 128` vs `32` on MXFP4).
- **Exact rollback & DSpark verification:**
  - `--test-rollback`: `cold->warm = 0.0000000`, `warm->warm = 0.0000000` (`memcmp == 0`, finite).
  - Small-chunk DSpark (`--chunk 1, 2, 5, 6`), forced acceptance `0..5`, and exact `max_context` boundaries match serial `K = 0` **100% bit-exact** (`157,184/157,184` logits).
  - `tests/test_ling33_worker_state` & `tests/test_ling33_dspark`: verify upfront multi-chunk overflow/OOV rejection (zero partial consumption), full target + DSpark 2,048-row ring wraparound `snapshot_state` / `restore_state`, healthy draft-rejection rollback (`drafted=5, accepted=0` → post-rollback logits `memcmp == 0` vs serial `T = 1`), fail-closed `needs_recovery` latch on simulated HIP rollback copy errors, bit-exact host-RAM session snapshot export/import (`276.9 MiB` @ `pos = 42`, `memcmp == 0`), and reproducible lossless `T = 0.8` sampled DSpark (`seed = 42`, `VmSwap = 0 KiB`).
- **Live OpenAI HTTP/SSE server verification (`tools/ling33_server`, MXFP4 `slots = 136`, `dspark-mxfp4`, `VmSwap = 0 KiB`):**
  - Verified Bearer auth (`401`/`200`), fail-closed multimodal rejection (`400 vision_not_enabled`), non-streaming greedy thinking (`17 * 23 = 391`), Turn-2 hot GPU prefix reuse (`76/76` cached tokens) under streaming SSE with lossless `T = 0.7` sampled DSpark (`5.33 tok/step`), OpenAI XML `get_weather` & schema-typed `lookup_zip` (`{"zip":"10001","count":3}`) tool calling (`finish_reason = "tool_calls"`, `6.00 tok/step`, parking Session A to `277.7 MiB` host RAM), Turn-3 Session A host-RAM snapshot reload (`119/119` cached tokens, `5.33 tok/step`, `85.88%` aggregate DSpark acceptance), `--no-prefix-reuse` deterministic seeded `T = 1.0` replay (`cached=(0,0)`), broad `T = 1.5` speculative decode, `ASan + LSan` zero-leak verification on `tests/test_ling33_server`, and clean `SIGINT` exit (`rc = 0`).
- **FP8 vs MXFP4 KLD gate (`tools/ling33_kld_eval.py` & teacher-forced continuation):**
  - 12-prompt clean suite: `mean_KLD = 0.12276`, `median_KLD = 0.04859`, `max_KLD = 0.55862`, `top1 = 91.7% (11/12)`.
  - 100-token multi-domain teacher-forced eval: `median_KLD = 0.00228`, `mean_KLD = 0.06615`, `p95_KLD = 0.37465`, `top1 = 92.0%`, `cos = 0.94853`.
  - Hybrid `L64..71` FP8 barely moved mean KLD (`0.077 -> 0.071`). Keep **Lossless Native FP8** as the primary accuracy baseline and use MXFP4 routed experts as an opt-in speed tier where `~0.066` mean KLD is acceptable.

---

## Performance on Sparky (`128 GiB` `gfx1151`, `VmSwap = 0 KiB`)

### Paired 1,024-row expert reads vs 512-token chunks (byte-exact)

Passing `--chunk 1024` reads each distinct routed expert once per complete 1,024-row prefill group while splitting each expert's sorted token list at row `512` (and routing any `513..1,023` remainder through normal `512` splits), matching `--chunk 512` **100% byte-for-byte** on final hidden states, all `157,184` prefill logits, and subsequent DSpark tokens while cutting NVMe expert reads by `22–38%`. Default `--chunk` remains `512`.

Measured on Sparky (`1,246`-token technical prose prompt, `ctx = 32,768`, `DSpark MXFP4 B = 5`, `--no-think`, `64` generated tokens, `VmSwap = 0 KiB`, reversed run orders):

| Variant (`slots/L`) | Chunk | Prefill Time | Prefill t/s | Prefill Expert Reads | Decode Hit (`64` tok) | Decode t/s (`AL`) | Parity vs `512` |
|---|---|---:|---:|---:|---:|---:|---|
| **Lossless FP8** (`80`) | `512` | `197.63 s` | `6.30 t/s` | `663.28 GiB` | `67.77%` (`14,900` miss) | `0.93 t/s` (`2.52`) | Reference |
| **Lossless FP8** (`80`) | **Paired `1024`** | **`146.50 s`** | **`8.51 t/s`** (`+35.1%`) | **`489.93 GiB`** (`-173.35 GiB`) | `67.68%` (`14,942` miss) | `0.87 t/s` (`2.52`) | **Byte-exact** |
| **MXFP4 Routed** (`136`) | `512` | `63.76 s` | `19.54 t/s` | `310.53 GiB` | `77.63%` (`8,592` miss) | `3.41 t/s` (`3.00`) | Reference |
| **MXFP4 Routed** (`136`) | **Paired `1024`** | **`49.80 s`** | **`25.02 t/s`** (`+28.0%`) | **`240.41 GiB`** (`-70.12 GiB`) | `77.63%` (`8,593` miss) | `3.38 t/s` (`3.00`) | **Byte-exact** |

On an exact `1,024`-token code prompt (`slots = 64`, `ctx = 32,768`, no drafter), paired `1024` cut full 72-layer FP8 prefill from `132.12 s` (`7.75 t/s`, `545.39 GiB`) to **`84.47 s` (`12.12 t/s`, `339.70 GiB`, `-36.1%`)** with byte-exact logits; on MXFP4 `1,024`-token prefill reached **`28.85 t/s`**.

### Decode profiles (`128 GiB` Sparky, `DSpark MXFP4 B = 5`, `VmSwap = 0 KiB`)

| Variant (`slots/L`) | Workload | Decode Throughput | DSpark Acceptance | Notes |
|---|---|---:|---:|---|
| **Lossless FP8** (`80`) | Prose (`48–64` tok) | `0.87–1.79 t/s` | `AL = 2.52` (`30–48%`) | `--half-life 1 --prefill-pow 3` cut misses `-12.3%` (`1.63 -> 1.79 t/s`) on single-session prose |
| **Lossless FP8** (`80`) | Code (`96` tok, `ctx=131K`) | **`1.86 t/s`** | `AL = 5.94` (`100%`) | Bit-exact greedy |
| **MXFP4 Routed** (`136`) | Prose (`64–128` tok) | `3.12–3.41 t/s` | `AL = 3.00` (`41%`) | `77.6%` decode cache hit |
| **MXFP4 Routed** (`136`) | Code (`96` tok, `ctx=131K`) | **`5.86 t/s`** | `AL = 5.94` (`100%`) | Same acceptance as FP8 |
| **MXFP4 Routed** (`136`) | Math (`256` tok, `ctx=131K`) | **`8.22 t/s`** | `AL = 5.67` (`94.6%`) | `87.2%` decode cache hit |

### Long-context ROCm kernel optimizations (`test_ling33_rocm_ops`, `0` diffs)

- **Coalesced transposed `rocPRIM` CSA block selector (`T <= 1024`):** Reuses `16 KiB` of existing sort scratch (`0` extra VRAM) to transpose queries `[32, 128] -> [128, 32]` at `>= 4,096` blocks:
  - `524K, T = 1` decode: `42.77 -> 0.659 ms` (**64.9×**)
  - `131K, T = 6` verify: `16.98 -> 1.029 ms` (**16.5×**)
  - `131K, T = 512` prefill: `295.17 -> 93.146 ms` (**3.2×**)
  - `131K, T = 1024` prefill: `579.02 -> 189.045 ms` (**3.1×**)
  - `524K, T = 512` prefill: `1,181.08 -> 372.522 ms` (**3.2×**)
- **4-key grouped MLA attention:** Packs each 4-token CSA block into 3 block syncs instead of 12 with an exact trailing-key loop (`0` regression at `n_keys = 1`): `131K` `T = 512` `336 -> 276 ms` (**1.22×**), `T = 1` decode `1.31 -> 1.07 ms` (**1.22×**), byte-exact across `39.26M` FP32 outputs.

---

## Serving (`tools/ling33_server`) & benchmarking (`tools/ling33_bench`)

`tools/ling33_server` binds to `127.0.0.1:8134` by default (pass `--api-key` or set `MOONSHINE_API_KEY` when binding `--host 0.0.0.0`; pass `--no-prefix-reuse` for controlled seeded evaluations that prefill every request from token zero). See [`docs/moonshine-ling33.service.example`](moonshine-ling33.service.example) for ready-to-use `systemd` user-unit profiles covering `128 GiB` MXFP4/FP8 and `192 GiB` `512K` deployments with `MemorySwapMax=0` and `KillSignal=SIGINT`.

```sh
# 1. Serve OpenAI HTTP/SSE API on 128 GiB gfx1151 (MXFP4 speed tier; use FP8 bundle + --slots 80 for lossless)
./tools/ling33_server \
  --bundle /path/to/ling33-flash-mxfp4-moonshine \
  --dspark /path/to/Ling-3.3-flash-dspark/dspark-mxfp4.ling33 \
  --slots 136 --ctx 131072 --chunk 1024 \
  --session-slots 4 --session-ram-mib 2048 \
  --host 127.0.0.1 --port 8134

# 2. CLI benchmark: lossless FP8 + DSpark MXFP4 (131K context, paired 1024 prefill)
./tools/ling33_bench \
  --bundle /path/to/ling33-flash-fp8-moonshine \
  --dspark /path/to/Ling-3.3-flash-dspark/dspark-mxfp4.ling33 \
  --slots 80 --ctx 131072 --chunk 1024 \
  --prompt "Write a clean C implementation of quicksort." \
  --gen 128

# Optional single-session FP8 cache tuning (+10% decode on held-out prose; default remains 32 / 1)
# Add: --half-life 1 --prefill-pow 3

# 3. Run GPU unit, drafter wraparound, and full 72-layer worker state suites
./tests/test_ling33_rocm_ops
./tests/test_ling33_dspark /path/to/dspark-mxfp4.ling33 /path/to/dspark-bf16.ling33
./tests/test_ling33_worker_state \
  --bundle /path/to/ling33-flash-fp8-moonshine \
  --dspark /path/to/dspark-mxfp4.ling33 --slots 16
```

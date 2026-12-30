# Tencent Hy4.1-Flash (`HY41PACK` + DFly2.1 + SSD Engram + SigLIP2)

Moonshine's **`hy41`** lane (`make hy41`) runs **`tencent/Hy4.1-flash`** (`220B` total including `63.36B` SSD-streamed Engram parameters / `11.3B` active text + `0.43B` SigLIP2 ViT + `0.85B` built-in DFly2.1 drafter, `1M` native context) natively on single-node **AMD `gfx1151` unified-memory APUs** (`128–192 GiB`, `VmSwap = 0`).

Three precision lanes share a single worker and OpenAI server binary (`tools/hy41_server`):

| Precision Lane | Variant ID | Routed Experts (`41L × 512`) | Static + DFly2.1 | Resident Footprint | Target Hardware |
|---|---|---:|---:|---:|---|
| **Official INT4** | `hy41-flash-int4` | `71.35 GiB` (INT4 g128) | `9.17 + 1.19 GiB` (FP8 attn/DFly) | **`~88.5 GiB`** (`100%` resident) | `128 GiB` & `192 GiB` `gfx1151` |
| **Symmetric INT8** *(recommended on 192 GiB)* | `hy41-flash-int8` | `140.54 GiB` (INT8 g128 + BF16 scale) | `13.05 + 1.59 GiB` (BF16) | **`156.2 GiB`** (`100%` resident) | `192 GiB` `gfx1151` |
| **Lossless BF16** | `hy41-flash-bf16` | `276.75 GiB` (BF16, Global DLFU streamed) | `13.05 + 1.59 GiB` (BF16) | Auto (`MemAvail − 22 GiB`) or `--expert-cache-gib N` | `128–192 GiB` `gfx1151` + fast NVMe |

In all three lanes, the `63.36B`-parameter Engram tables (`118.02 GiB` BF16 or `62.70 GiB` Q8_0 across 4 layers) stay on local NVMe and stream on demand via `O_DIRECT` + `io_uring` (`0 B` GPU VRAM).

---

## Architecture & model contracts

Pinned upstream Hugging Face checkpoints:

- **BF16 source:** `tencent/Hy4.1-flash` (`e08355106a4203e212bc512c809912a28d2509ff`, 132 shards, `440.5 GB`).
- **Official mixed-precision INT4:** `tencent/Hy4.1-flash-INT4` (`511b3709fccd1889fbc2f5abb8b957fbdbaf1872`, `215.4 GB`).

Key architectural components implemented in `hy41_architecture.{h,c}`, `hy41_rocm_ops.{h,cu}`, `hy41_worker.{h,cu}`, `hy41_vision.{h,cu}`, and `hy41_tokenizer.{h,c}`:

- **42-layer hybrid MLA (`H = 3,072`, `V = 120,832`, 4-stream iHC residual, sandwich RMSNorm, `swiglu_limit = 10.0`):**
  - `12` sparse MLA + Compressed Indexer (**DSA / IndexPool**, compression ratio `4`, `group_topk = 512` → `2,048` selected tokens, `kv_lora_rank = 512`, `qk_rope = 64`, `32` Q heads, learnable sink + elementwise MLA gate).
  - `30` sliding-window MLA (**SWA-512**, `64` Q heads) backed by a constant-size per-slot ring buffer sized dynamically for simultaneous chunk writes without overwrite (`hy41_swa_ring_capacity(max_chunk_tokens)`).
  - **FP16 KV cache:** `14,592 B/tok` across the 12 DSA layers (`1.78 GiB` at `128K`, `7.12 GiB` at `512K`, `14.25 GiB` at `1M` per slot) plus per-slot IndexPool carry/rewind rings (`120 KiB/slot`) and DFly snapshots (`52 KiB/slot`).
- **LatentMoE (`L0` dense + `L1..41` routed):** `512` routed experts operating in `1,536` latent dim (`1536 → 1536 → 1536`), `top-16` sigmoid router with bias and `scale = 3.998`, plus `1` shared expert.
- **4-layer SSD Engram (`L2, L12, L22, L32`):** Bigram + trigram × 8 heads × `96` dim (`660,006,416` rows total) stored in `engram.hy41` and prefetched asynchronously via `O_DIRECT` + `io_uring` overlapped behind GPU compute (`~0.20–0.23 ms/tok` decode I/O).
- **DFly2.1 built-in speculative drafter (`dfly.hy41`):** 5-layer drafter reusing the target's sparse MLA KV (**KV-Share**) and top-2K indexer selection (**Index-Share**) with `fuse012`, 7-slot rank-128 `logit_correction`, confidence early-trim (`--dfly-conf 0.50`, `--dfly-k 7`), and exact atomic rewind. Supports both greedy and mathematically lossless Leviathan rejection sampling (`T > 0`), with **byte-exact `T = 2..8` vs `T = 1` verification parity** across INT4, INT8, and BF16.
- **Native SigLIP2 Vision (`vision.hy41`, `0.87 GiB`):** Zero-hipBLAS 27-layer SigLIP2 ViT with vendored Wuffs base64 image decoding (PNG/JPEG/BMP/GIF/TGA), exact `smart_resize`, bilinear position interpolation, `2×2` `rmsnorm_mlp_adapter`, `image_newline`, and 3D MRoPE `[12, 10, 10]`. Supports resident mode (`~53 ms` encode) or `--vision-on-demand` (`~285 ms`, `0 B` idle VRAM).

---

## Building

```sh
# Build the Hy4.1 suite (server, bench, quantizer, GPU ops test)
make -j$(nproc) hy41

# Run portable CPU tests across architecture, tokenizer, packer, and server state machine
make -j$(nproc) test-cpu
```

Outputs:
- `tools/hy41_server` — multi-slot OpenAI HTTP + SSE server
- `tools/hy41_bench` — CLI benchmark, synthetic self-test, and `--verify-dfly` parity harness
- `tools/hy41_quantize_int8` — multi-threaded BF16 → symmetric group-128 INT8 bundle quantizer
- `tests/test_hy41_rocm_ops` — 14-group `gfx1151` GPU kernel & parity test suite

---

## Packing & quantizing bundles (`HY41PACK`)

Moonshine packs SafeTensors checkpoints into 4096-byte-aligned `HY41PACK` files (`static.hy41`, `experts.hy41`, `engram.hy41`, `dfly.hy41`, `vision.hy41`, plus `manifest.json` and tokenizer/config assets).

### 1. Dry-run & pack from Hugging Face SafeTensors

`tools/hy41_pack.py` has zero PyTorch dependency (Python 3 + NumPy) and works on both `tencent/Hy4.1-flash-INT4` and `tencent/Hy4.1-flash` (BF16):

```sh
# Optional: validate config.json + model.safetensors.index.json without reading shards
python3 tools/hy41_pack.py --dry-run --model-dir /path/to/Hy4.1-flash

# Pack BF16 or INT4 checkpoint (use --engram-dtype q8_0 for 62.7 GiB Engram instead of 118.0 GiB BF16)
python3 tools/hy41_pack.py \
  --model-dir /path/to/Hy4.1-flash \
  --out-dir /srv/modelstore/hy41-flash-bf16-moonshine
```

### 2. Quantize BF16 → 100%-resident symmetric INT8 group-128

For `192 GiB` hosts, `tools/hy41_quantize_int8` converts a packed BF16 bundle into a `100%`-resident symmetric group-128 INT8 bundle (`43.75 dB` SQNR across all 41 layers, `140.54 GiB` `experts.hy41`, hard-linking lossless BF16 `static.hy41`, `dfly.hy41`, `vision.hy41`, and `engram.hy41` on the same filesystem):

```sh
# Always target a fresh output directory on the same filesystem as the BF16 bundle
./tools/hy41_quantize_int8 \
  --in  /srv/modelstore/hy41-flash-bf16-moonshine \
  --out /srv/modelstore/hy41-flash-int8-moonshine \
  --threads $(nproc)
```

Safety guarantees in `tools/hy41_quantize_int8`:
- Rejects identical source/destination `experts.hy41` inodes (`st_dev`/`st_ino`) before writing.
- Validates manifest fields and declared pack sizes before reading layer 0, rejects non-finite (`NaN`/`Inf`) weights with exact tensor + group index, and preserves nonzero scales for subnormal groups without FP32 reciprocal overflow.
- Stages all outputs in a temporary directory on the output filesystem, self-validates `experts.hy41` after `fsync`/`close`, and publishes via `rename` with `manifest.json` last and reverse-order rollback on rename errors. Use a fresh output directory when updating a live deployment.

---

## Quality & performance on Gorgon (`192 GiB` `gfx1151`, `VmSwap = 0`)

### Quantization fidelity vs lossless BF16-F32

Measured on Gorgon against the full lossless BF16 (`--exact-attn`) reference:

| Eval Split | Metric | Official `Hy4.1-flash-INT4` | Symmetric `INT8-g128` (`43.75 dB` SQNR) | Improvement |
|---|---|---:|---:|---:|
| **`CHAT24-WIKI`** (`N = 6,630`) | KLD | `0.0622` | **`0.00506`** | **`12.3×` lower** |
| | ΔPPL | `+1.99%` | **`−0.047%`** (`9.7126 → 9.7080`) | Near-lossless |
| | Top-1 / Top-5 | `90.68%` / — | **`97.24%` / `100.00%`** | |
| **`T1-DECODE64`** (`N = 64`) | KLD | `0.0618` | **`0.00896`** | **`6.9×` lower** |
| | Top-1 / Top-5 | `96.88%` / — | `—` / **`100.00%`** | |
| **`RAW-MIX4`** (`N = 4,092`) | KLD | `0.1766` | **`0.0763`** | **`2.3×` lower** |
| | Top-1 / Top-5 | `89.69%` | **`93.45%` / `99.41%`** | |

### Throughput profiles (Gorgon `gfx1151`, `VmSwap = 0`)

| Lane | Prefill (`--fast-attn` default) | Base Decode (`K = 0`) | DFly2.1 Decode (`k = 7, conf = 0.50`) | Verified Scope |
|---|---:|---:|---:|---|
| **Official INT4** (`~88.5 GiB` resident) | `388.5 t/s` (`512`) · **`428.8 t/s`** (`1,024`) · `396.1 t/s` (`2,533`) | `13.6–13.7 t/s` | `29.2–42.0 t/s` (code / tool calling) | `128/128` greedy parity; `5.19M` byte-exact verify scores incl. SWA wrap |
| **Symmetric INT8** (`156.2 GiB` resident) | `333–339 t/s` (`1,479`, c1024) · **`369.8 t/s`** (`1,024`, c1024) | `10.05–10.06 t/s` | `11.3–27.3 t/s` (prose → code-only; up to `39.4 t/s` on short high-accept bursts) | `64/64` parity + `64/64` IDs vs BF16 on quicksort; `5.19M` byte-exact verify scores |
| **Lossless BF16** (`411 GiB`, streamed DLFU) | `21.4 t/s` (`1,445`, auto cache) | `3.5–4.5 t/s` | `5.8–5.9 t/s` (`88.2%` decode hit, `0.4 ms` wait) | `32/32` cache-size invariance (`32 GiB` vs `147 GiB`); `64/64` greedy parity |

> **Prefill attention mode:** FP16-WMMA FlashMLA (`--fast-attn`) is the default; pass `--exact-attn` for bit-exact FP32 prefill attention (`~318 t/s` vs `429 t/s` at 1,024 tokens on INT4).
> **Chunk size vs memory** — IndexPool scores now share the attention output buffer. At 4 × 131K slots, chunk 1024 costs 609.34 MiB more than 512. The modeled INT8 budget for chunk 1024 is 176,166,463,496 B (164.07 GiB) with DFly and 174,452,907,304 B without, including the 512 MiB HIP/KFD reserve. The earlier 13.5%–22.2% prefill gain predates query tiling. Remeasure throughput for long contexts.

---

## Benchmarking & parity verification

```sh
# 1. Run all 14 gfx1151 ROCm operator & bit-exact parity tests (no weights needed)
./tests/test_hy41_rocm_ops

# 2. Synthetic full-worker end-to-end self-test (no weights needed)
./tools/hy41_bench --synthetic --max-ctx 64 --chunk 16 --gen 8

# 3. Real-weight DFly2.1 greedy parity check (INT8 or INT4)
./tools/hy41_bench \
  --bundle /srv/modelstore/hy41-flash-int8-moonshine \
  --prompt "Write a clean C implementation of quicksort." \
  --chunk 1024 --verify-dfly --gen 64 --max-ctx 4096
```

> **Benchmarking streamed BF16:** `--verify-dfly` reuses BASE's warmed expert cache during the DFly pass and prints separate `[hy41 BF16 cache BASE]` and `[hy41 BF16 cache DFLY (warm)]` deltas. For unbiased cold BF16 speed comparisons, run `--no-dfly` and DFly in separate `hy41_bench` invocations.

---

## Serving (`tools/hy41_server`)

```sh
# Recommended 192 GiB profile: 100%-resident INT8, 2x 512K hot GPU + 4 tiered RAM/NVMe parked slots (= 6x 512K)
./tools/hy41_server \
  --bundle /srv/modelstore/hy41-flash-int8-moonshine \
  --max-ctx 524288 --kv-slots 2 --kv-park-slots 4 \
  --kv-park-dir /srv/modelstore/hy41-slots --kv-park-ram-mib 4096 \
  --kv-park-min-tokens 2048 --kv-park-max-disk-gib 48 --kv-park-max-write-gib 256 \
  --chunk 1024 --dfly-k 7 --dfly-conf 0.50 \
  --vision-on-demand \
  --host 127.0.0.1 --port 8141
```

On a dedicated 128 GiB host with resident INT4 experts, this profile reserves one 1,048,576-token context and three 262,144-token contexts. It uses about 25.14 GiB for the four resident KV caches. Keep vision on demand and disable parking for a four-session limit.

```sh
./tools/hy41_server \
  --bundle /srv/modelstore/hy41-flash-int4-moonshine \
  --max-ctx 1048576 --kv-slots 4 --kv-secondary-ctx 262144 --kv-park-slots 0 \
  --chunk 1024 --dfly-k 7 --dfly-conf 0.50 --vision-on-demand \
  --host 127.0.0.1 --port 8141
```

The server handles one generation at a time. Each slot caches an independent conversation. The prompt plus the requested reply budget determines which slots fit. If a matching text history outgrows a secondary slot, Moonshine copies the live rows to slot zero on the GPU. This displaces the previous primary history, which can be parked if parking is enabled. Short misses leave a primary history longer than the secondary limit in place. Only one history above that limit can stay resident.

Key flags:
- `--bundle <dir>` — path to packed `HY41PACK` bundle (auto-selects variant and default `--model-id`: `hy4.1-flash-int4`, `hy4.1-flash-int8`, or `hy4.1-flash-bf16`).
- `--max-ctx <N>` (default `131072`, up to `1048576`), `--kv-slots <1..8>` (resident hot GPU KV slots, default `4`), `--chunk <N>` (default `512`; use `1024` on `192 GiB` when headroom permits).
- `--kv-secondary-ctx <N>` sets the capacity of slots 1 and above. Omit it for equal-sized slots. With the flag set, use at least two slots and a positive limit no greater than `--max-ctx`.
- **Wear-cautious tiered KV slot parking:**
  - `--kv-park-slots <0..32>` — additional logical parked sessions beyond resident GPU slots (default `0`, or `4` when `--kv-park-dir` is given).
  - `--kv-park-ram-mib <N>` (default `4096`) — bounded host-RAM park tier using exact `seq_pos` snapshots so normal session switching incurs **zero NVMe writes**.
  - `--kv-park-dir <dir>` — optional NVMe spillover directory (omit for RAM-only parking). Uses strictly append-only delta frames (`<base>.kv`) + atomic tail metadata (`<base>.meta`), clean-skip when unchanged, `<= 16 MiB` streaming transfers, `POSIX_FADV_DONTNEED`, CRC64 verification, and automatic startup/shutdown cleanup.
  - `--kv-park-min-tokens <N>` (default `2048`) — sessions shorter than this stay in RAM park or recompute and **never touch NVMe**.
  - `--kv-park-max-disk-gib <N>` (default `48`) — hard cap on total parked NVMe bytes across all active/parked backing files (use `64` for `1 × 1M + 3` parked).
  - `--kv-park-max-write-gib <N>` (default `0` = off) — optional lifetime NVMe write circuit breaker; once reached, new spills fail over gracefully to RAM-only / recompute.
- `--expert-cache-gib <N>` — GPU expert cache budget for streamed BF16 (`0` = auto).
- `--exact-attn` / `--fast-attn` — switch between FP32 exact and default FP16-WMMA FlashMLA prefill attention.
- `--no-dfly`, `--dfly-k <1..7>` (default `7`), `--dfly-conf <f>` (default `0.50`). Unseeded sampling stops proposing when confidence falls below the cutoff. Supplying a seed keeps the full sequence of random draws for replay.
- `--no-engram`, `--engram <path>`, `--engram-buffered`, `--engram-bf16-eps`.
- `--no-vision`, `--vision-on-demand` (`0 B` idle GPU RAM for `vision.hy41`).

Endpoints:
- `GET /health` — readiness, `model`, `max_context`, `kv_slots`, `kv_secondary_ctx`, `slots_used`, parked RAM/NVMe slot & byte telemetry (`kv_park_*`, `kv_disk_bytes_written`, `kv_disk_bytes_saved`, `kv_disk_skips_short`, `kv_disk_write_capped`), `fast_prefill_attn`, `dfly`, `vision`, and `engram` status.
- `GET /v1/models` — advertised OpenAI model ID and context length.
- `POST /v1/chat/completions` — streaming SSE & non-streaming JSON, multi-turn LRU KV prefix reuse, `reasoning_content`, tool calling, stop strings, and base64 `image_url` vision.

For `systemd` deployment with zero-swap and clean `SIGINT` shutdown guardrails, see [moonshine-hy41.service.example](moonshine-hy41.service.example).

> **Security note:** `tools/hy41_server` does not currently implement Bearer token (`--api-key`) authentication. Bind `--host 127.0.0.1` by default, or place it behind an authenticating reverse proxy / trusted LAN firewall when binding beyond loopback.

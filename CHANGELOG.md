# Changelog

All notable Moonshine changes will be recorded here. The project follows
Semantic Versioning once its first research-preview tag is published.

## [Unreleased]

Unless an item explicitly says K3.1, Kimi qualification results below describe
historical Kimi K3 development. Do not use them as current K3.1 deployment,
context, SDK, MZG2, or performance evidence.

### Added

- **Tencent Hy4.1-Flash asymmetric multi-slot KV & DFly2.1 sampled early exit (`hy41_worker.{h,cu}`, `tools/hy41_server.cu`, `tools/hy41_bench.cu`, `tests/test_hy41_server.cpp`, `docs/hy41-flash.md`, `docs/moonshine-hy41.service.example`):**
  - Added `--kv-secondary-ctx <N>` for heterogeneous resident GPU KV pools (e.g., `1 × 1,048,576` primary + `3 × 262,144` secondary slots on `128 GiB` INT4 in `25.14 GiB` KV / `~108.4 GiB` total with `--kv-park-slots 0`), backed by GPU D2D slot promotion (`hy41_worker_promote_slot`, `35.86 ms` at full `262,144` tokens, bit-exact synthetic unaligned parity), primary-slot protection against short misses, and `kv_secondary_ctx` reporting on `/health`.
  - Added unseeded DFly2.1 confidence early exit (`skip_trimmed_sampling`, enabled when `!greedy && !req.has_seed`; seeded requests retain full draw sequences for exact replay): on Sparky `128 GiB` INT4, combined with the `2f48204` shared sampler optimizations, unseeded `T = 1.1` decode rose from `8.22 -> 16.34 t/s` (`~2×`), unseeded `T = 1.35` from `12.87 -> 15.48 t/s`, and seeded `T = 1.1` from `14.56 -> 17.34 t/s` with greedy unchanged.

- **A new model lane: inclusionAI Ling-3.3-Flash (`inclusionAI/Ling-3.3-flash` +
  `inclusionAI/Ling-3.3-flash-dspark`)**, built via `make ling33` and documented in
  `docs/ling33-flash.md` and `docs/moonshine-ling33.service.example` (Qwen3-VL
  vision planned next; multimodal inputs currently fail closed with `400`):
  - Full 72-layer native ROCm `gfx1151` worker & OpenAI HTTP/SSE server
    (`ling33_architecture.{h,c}`, `ling33_rocm_ops.{h,cu}`, `ling33_dspark.{h,cu}`,
    `ling33_worker.{h,cu}`, `ling33_tokenizer.{h,c}`, `tools/ling33_server.cu`):
    63× KDA (`no_kda_lora`, `kda_safe_gate`, `conv=4`) + 9× absorbed MLA with CSA
    ratio-4 top-512 Lightning Indexer (`1M` native context, `10,944 B/tok` lossless
    BF16 KV), 4 dense + 68 routed MoE layers (`512` experts `top-8`, SwiGLU clamp
    `10.0` on `L64..71`), native Bailing V3 tokenizer, OpenAI chat/tools template
    & incremental XML `<tool_call>` stream parser, `O_DIRECT` + `io_uring`
    wave-pipelined expert streaming, and zero-swap `POSIX_FADV_DONTNEED` static
    upload (`VmSwap = 0 KiB`).
  - **Production OpenAI server (`tools/ling33_server`) & host-RAM session caching:**
    `/v1/chat/completions` (JSON + SSE with prefill `: keepalive` comments),
    `/v1/models`, `/health` (telemetry + `VmRSS`/`VmSwap`), constant-time Bearer
    auth (`--api-key` / `MOONSHINE_API_KEY`), strict CLI/HTTP/framing validation
    (`400`/`401`/`413`/`431`/`501`), schema-aware XML `<tool_call>` string typing
    (incl. nullable `type`/`anyOf`/`oneOf` unions), fail-closed validation of
    historical assistant tool arguments (`400`, zero leaks), completion-scoped
    tool call IDs (`call_<completion_id>_<index>` across shared JSON/SSE
    serializers in `ergo_openai.c`), inline `<think>...</think>` history handling
    for `preserve_thinking`, optional `--no-prefix-reuse` for controlled seeded evaluations, hot GPU exact prefix
    reuse + bounded host-RAM LRU session snapshots (`ling33_worker_export_session`/
    `import_session`, `~277 MiB + 10.7 KiB/tok`, bit-exact restore, zero extra GPU
    VRAM or NVMe writes), automatic recovery on any fault, and portable CPU mock
    server suite (`tests/test_ling33_server`, run under `make test-cpu`).
  - **Shared speculative sampler optimizations & CI coverage (`nc5f_spec_sample.c`, `Makefile`):**
    Added a bounded direct-ID probability lookup (`O(N + M)`, gated by work vs.
    table-init crossover so small supports retain the fast linear path) for
    broad-distribution speculative rejections, plus a 3-pass 11-bit stable radix
    sort (`cand_count >= 2,048`, finite scores & ascending IDs, `±0.0` tie-break
    canonicalized) matching `qsort` byte-for-byte across `ling33`, `hy41`, `ds41`,
    and `nc5f`/`nc5n`, and wired `tests/test_nc5f_spec_sample` into `make test-cpu`.
  - **Lossless native OCP FP8 & optional MXFP4 routed tiers (`LING33PACK`):**
    Zero-PyTorch `tools/ling33_pack.py` (`static.ling33` `16.77 GiB`, `vision.ling33`
    `0.84 GiB`, 68 FP8 expert slabs `510.1 GiB`), multi-threaded `tools/ling33_dspark_pack`
    (`3.71 GiB` MXFP4 / `11.97 GiB` BF16 drafter), and `tools/ling33_fp8_to_mxfp4`
    (`270.9 GiB` MXFP4 routed store, SHA-256 verified). 72-layer FP8 matches the
    independent CPU FP8 oracle (`cos = 0.999989`, exact top-1); 100-token teacher-forced
    FP8 vs MXFP4 KLD measured `median = 0.00228`, `mean = 0.06615`, `top1 = 92.0%`.
  - **Native `DSpark` `B = 5` speculative decoding (greedy & lossless `T > 0`) & deterministic state recovery:**
    Resident 3-layer MoE SWA-2048 drafter (`15.4 ms/rnd` MXFP4) supporting both
    bit-exact greedy and mathematically lossless Leviathan et al. `T > 0` rejection
    sampling (`ling33_dspark_draft_sampled`, `ling33_worker_spec_step_ex`), fused
    in-register KDA verify snapshots (eliminating `1.26 GiB`/round D2D copies),
    stop-token early-break preserving exact Turn-2 prefix reuse, ascending-ID
    deterministic MoE reduction (4/4 byte-exact SHA-256 across cache sizes), full
    target + drafter wraparound `snapshot_state` / `restore_state`, checked HIP
    rollback copies with `needs_recovery` latch, and strict CLI/config/logit
    validation (`tools/ling33_bench`, `tools/ling33_kld_eval.py`,
    `tests/test_ling33_worker_state`).
  - **Bit-exact long-context & prefill optimizations on `128 GiB` `gfx1151` (`VmSwap = 0`):**
    - Paired 1,024-row expert reads (`--chunk 1024`, splitting per-expert token lists
      at row 512 and routing `513..1,023` remainders through `512` splits): **+28–36%**
      faster prefill (`FP8` `6.30 -> 8.51 t/s` prose / `7.75 -> 12.12 t/s` code;
      `MXFP4` `19.54 -> 25.02 t/s` prose, up to `28.85 t/s` on 1K) saving `70–206 GiB`
      NVMe reads with **100% byte-exact** logits and DSpark emissions vs `--chunk 512`.
    - Coalesced query-transposed `rocPRIM` CSA block selector (`T <= 1024`, zero extra
      VRAM): `65–70×` at `524K T=1`, `16.5×` at `131K T=6`, `3.1–3.2×` at `T=512..1024`.
    - 4-key grouped MLA attention (`1.22×` at `131K` for `T=1` & `T=512`, `0` diffs
      across `39.26M` FP32 outputs) and Wave-0/shared-expert overlap.
    - Sparky `128 GiB` DSpark decode (`VmSwap = 0`): FP8 `0.87–1.86 t/s` (`slots=80`);
      MXFP4 `3.12–8.22 t/s` (`slots=136`, up to `8.22 t/s` math `AL=5.67`, `5.86 t/s` code);
      live `tools/ling33_server` E2E verified (`85.88%` DSpark acceptance across
      greedy, `T=0.7` SSE, XML tool calls, hot GPU prefix hit, and host-RAM reload).

- **Mistral 5 Flash & Nano CLI validation (`tools/nc5f_server.cu`, `tests/test_nc5f_server.cpp`):**
  - Replaced permissive `strtoul` parsing of `--prefill-chunk` with strict decimal
    range validation (`1..6144` Flash, `1..1024` Nano), rejecting wrapped, negative,
    fractional, and trailing-junk arguments with exit code `2` before model load.

- **A new model lane: Tencent Hy4.1-Flash (`tencent/Hy4.1-flash`, `tencent/Hy4.1-flash-INT4`)**,
  built via `make hy41` and documented in `docs/hy41-flash.md` and
  `docs/moonshine-hy41.service.example`:
  - Full 42-layer native ROCm `gfx1151` runtime (`hy41_architecture.{h,c}`,
    `hy41_rocm_ops.{h,cu}`, `hy41_worker.{h,cu}`, `hy41_tokenizer.{h,c}`,
    `hy41_vision.{h,cu}`): 4-stream iHC residual, 12 sparse DSA/IndexPool + 30
    SWA-512 hybrid MLA layers, LatentMoE (`512` routed experts `top-16` + `1`
    shared), 4-layer `O_DIRECT` + `io_uring` overlapped SSD Engram (`0 B` GPU
    VRAM, `~0.20–0.23 ms/tok`), native 27-layer SigLIP2 ViT (`0.87 GiB` resident
    or `--vision-on-demand` `0 B` idle), and 4-slot LRU OpenAI HTTP/SSE server
    (`tools/hy41_server`).
  - **Three verified precision lanes (`HY41PACK` via zero-PyTorch `tools/hy41_pack.py`
    and hardened AVX2 multi-threaded `tools/hy41_quantize_int8.cpp`)**:
    - **Official INT4** (`~88.5 GiB` resident on `128/192 GiB`): up to `428.8 tok/s`
      prefill (1,024 tok, default FP16-WMMA FlashMLA; `--exact-attn` opt-out at
      `318 tok/s`), `13.7 tok/s` base decode, `29.2–42.0 tok/s` with DFly2.1.
    - **100%-resident Symmetric INT8 group-128** (`156.2 GiB` on `192 GiB`, `43.75 dB`
      SQNR across 41 per-layer slabs): **`KLD = 0.00506`** (`12.3×` lower than INT4's
      `0.0622` on `CHAT24-WIKI`), `ΔPPL = −0.047%`, `Top5 = 100%`; `333–370 tok/s`
      prefill (`--chunk 1024`), `10.1 tok/s` base decode, `11.3–27.3 tok/s` DFly2.1
      (up to `39.4 tok/s` on short high-accept bursts).
    - **Lossless BF16** (`411 GiB` bundle, Global DLFU + wave-pipelined `O_DIRECT` +
      `io_uring` streaming): `32/32` cache-size invariance (`32 GiB` vs `147 GiB`),
      per-phase prefill/decode cache counters, `5.9 tok/s` DFly2.1 (`88.2%` decode hit).
  - **Built-in DFly2.1 speculative decoding (`dfly.hy41`)**: KV-Share + Index-Share
    5-layer drafter with `fuse012`, 7-slot rank-128 `logit_correction`, confidence
    early-trim, atomic IndexPool/Engram/DFly rewind, and **byte-exact `T=2..8` vs
    `T=1` verification** verified across `10.39M` FP32 scores (INT8 & INT4, including
    SWA ring wrap) plus streamed BF16.
  - **Wear-cautious tiered RAM + delta-append NVMe KV slot parking**
    (`hy41_worker.{h,cu}`, `tools/hy41_server.cu`): enables `2 × 512K` hot GPU +
    `4` parked slots (`6 × 512K`) or `1 × 1M` hot GPU + `3` parked slots (`4 × 1M`)
    on `192 GiB` INT8 via a RAM-first exact-length tier (`--kv-park-ram-mib`),
    short-session SSD skip (`--kv-park-min-tokens`), strictly append-only delta
    frames (`<base>.kv`) + atomic tail (`<base>.meta`) with `<= 16 MiB` streaming,
    `POSIX_FADV_DONTNEED`, CRC64 fail-closed restore, disk/write caps
    (`--kv-park-max-disk-gib`, `--kv-park-max-write-gib`), and `/health` wear
    telemetry.
  - **Hardened quantizer & exact memory budgeting**: `hy41_estimate_scratch_bytes()`
    and `hy41_estimate_memory_budget()` verified exact across `18,432` configurations;
    `tools/hy41_quantize_int8` protects source inodes, validates manifests/companions
    up front, stages and rolls back on publish error, rejects non-finite weights, and
    handles subnormal scales without FP32 reciprocal overflow.

- **Kimi K3.1 Pro (`EP=2` & single-node) kernel, prefill-warming, and pipeline optimization pass**:
  - **Hardware-peak `gfx1151` ROCm GEMV & WMMA prefill kernels (`k3_rocm_ops.cu`)**:
    - Replaced 8-barrier LDS tree reductions with 1-barrier wave32-shuffle 1-row/block
      kernels tuned to Strix Halo LPDDR5X-8000 peak bandwidth: `k3_q8_128_gemv_128_u4_kernel`
      (**`243.7 GB/s`**, 95.2% of 256 GB/s peak), `k3_bf16_gemv_256_u4_kernel`
      (**`251.4 GB/s`**, 98.2% of peak), `k3_mxfp4_gemv_64_opt_kernel` (**`204.1 GB/s`**),
      and `k3_mxfp4_gemm_64_small_kernel` for 2–7 token expert batches (preserving exact
      byte-identical 2-token-vs-sequential parity in `test_k3_prefill_ops` and
      40/40 parity in `test_k3_mxfp4_gemv_rows`).
    - Added runtime-gated `gfx1151` WMMA prefill GEMMs (`k3_q8_128_wmma_64x64_k64_kernel`
      for `M >= 8`, delivering **`2.90×`** at `M = 35` and **`7.05×`** at `M = 256`;
      `k3_mxfp4_wmma_32x64_k64_w4_kernel` / `k3_mxfp4_wmma_64x128_k64_w8_kernel` with
      8-byte-safe `k3_mxfp4_load_group` for raw SafeTensors compatibility).
  - **Prefill-to-decode L1/L2 warming & `EP=2` scheduling (`k3_engine_prefill.inc`,
    `k3_engine_ep.inc`, `k3_engine.cu`, `ergo_expert_cache.c`, `tools/k3_tp_follower.cu`)**:
    - Added Rank-0 L1 prefill hits (interleaved with `QD=4` NVMe refills) and
      recency-weighted prefill-to-decode L1+L2 cache warming with dedicated
      `K3_PREFILL_CACHE_RETAIN` workspace protection, raised `ergo_expert_cache`
      prefill-warm candidate capacity from `256` → `1024` (covering all 896 K3.1 Pro
      experts) with 50/50 L1/L2 tier balancing, and completed synchronous `ADMIT_L2`
      slot transitions on commit.
    - Eliminated 92 per-layer `routed_down` stream syncs per decode token, switched
      Rank-1 `k3_tp_follower` to `kR1IoSlots=8`/`kR1IoQd=4` FIFO ring with upfront
      decode L2 hit execution (cutting `r1_wire` tail from `150.0` → **`45.0 ms/tok`**),
      and sorted decode misses by disk offset with floor `r1_target = misses / 2`.
    - Added `--experts N` / `--cache-slots N` (`MOONSHINE_EXPERTS_PER_LAYER`) to
      `moonshine-chat` (`k3_chat_cli.c`) and opt-in `MOONSHINE_K3_PROFILE=1` phase timers.
  - **Live Gorgon + Sparky K3.1 Pro (`MZG2-v1`, `ctx=8192`, `VmSwap=0.00 MiB`, 100% exact parity)**:
    - `Q8/64` (`L1=5,888` + `L2=6,602` = `204.1 GiB`): Turn 1 decode `1.041` →
      **`1.215 tok/s` (`+16.7%`)**, Turn 1 hit rate `79.0%` → **`83.9%`**, Turn 2 warm
      prefill `1.637` → **`1.908 tok/s` (`+16.6%`)**, Turn 2 decode `1.091` →
      **`1.114 tok/s`**, MoE layer time `892.6` → **`828.3 ms/tok`**.
    - `Q8/72` (`L1=6,624` + `L2=6,602` = `216.1 GiB`): Turn 1 prefill **`1.590 tok/s`**,
      Turn 1 decode **`1.235 tok/s` (`+18.6%` vs `Q8/64` baseline, `2.49×` vs single-node
      `Q8/32`)**, Turn 2 warm prefill **`1.946 tok/s` (`+18.9%`)**, Turn 2 decode
      **`1.136 tok/s`**, Turn 3 207-token prompt prefill **`3.366 tok/s`** (`61.5s`).

- **Model-agnostic single-ring multi-NVMe striping (`k3_striped_io.[ch]`) &
  shared dual-link USB4/TCP transport (`k3_tp.[ch]`) + K3/K3.1 Pro opt-in `EP=2`**:
  - Extracted the unified single-ring dual-drive `io_uring` striping engine
    (`k3_striped_io.[ch]`, `tests/test_k3_striped_io.c`) and wired it across
    all three servable lanes: **Kimi K3 / K3.1 Pro** (`k3_mzg2_store_attach_mirror`
    via `MOONSHINE_MZG2_MIRROR` / `MOONSHINE_MZG2_SPLIT_PCT`, plus raw SafeTensors
    via `MOONSHINE_ST_MIRROR`), **MiMo V2.6 Flash** (`k3_st_model_attach_mirror`
    via `MOONSHINE_ST_MIRROR` / `MIMO26_MIRROR_ROOT`), and **Amazon Ergo**
    (`ergo_worker.cu`, `tools/ergo_tp_follower.cu`).
  - Extracted the model-agnostic dual-link USB4 TCP transport primitives into
    `k3_tp.[ch]` (`tests/test_k3_tp.c`), layered `ergo_tp.[ch]` directly on top,
    and added opt-in **K3 / K3.1 Pro distributed `EP=2`** (`tools/k3_tp_follower.cu`,
    `k3_engine_ep.inc`, activated via `MOONSHINE_EP_PEER0` / `MOONSHINE_EP_PEER1`):
    exclusive 2-tier L1+L2 global Decayed-LFU expert RAM pool + 2- and 4-lane
    local NVMe MZG2 streaming on Rank 1 with 100% bit-exact decode and prefill
    and zero static-weight or KV-cache duplication on Rank 1. Qualified live on
    Gorgon (Rank 0, `Q8/32`, `2,944` L1 slots) + Sparky (Rank 1, `6,576` L2 slots
    = `107.47 GiB`, local MZG2 NVMe, `VmSwap = 0.00 MiB`): **`1.84×`** faster
    prefill (`0.828` → **`1.522 tok/s`**), **`1.96×`** faster decode (`0.496` →
    **`0.970 tok/s`**), cache hit rate `47.1%` → **`75.6%`**, 100% exact output.

- **A new model lane: Amazon Ergo (`Amazon-FMR/Ergo`, 1.1T total / 55B active MoE)**,
  built via `make ergo` (separate from the default K3.1 build) and documented in
  `docs/ergo.md`. Supports both single-node unified-memory streaming and two-node
  **Hybrid `TP=2 + EP=2`** distributed inference:
  - Strict fail-closed loader for pinned revision `5700ec7df58ec686f71aff5705e640c03aa530f9`
    (64 layers: Layer 0 dense ReLU² + 63 MoE layers with 256 MXFP4 top-8 experts,
    48 local SWA-512 GPT-J float64-angle RoPE layers + 16 global NoPE layers,
    end-to-end FP32 residual stream with orthogonal `ErgoResidual` gate, native C
    262,144-vocab SentencePiece BPE tokenizer with `<ctrl0>..<ctrl100>` framing and
    control-token sanitization).
  - **4-model MZG2-Ergo** bit-exact wave32 rANS expert codec (`ergo_mzg2.[h/cu]`,
    `tools/ergo_build_bundle.py`) compressing the 65-shard checkpoint from `583.00 GiB`
    to a `508.99 GiB` standalone bundle (`16,128/16,128` experts GPU-verified bit-exact)
    with zero NVMe contention.
  - **Hybrid `TP=2 + EP=2` distributed engine** (`ergo_tp.[ch]`, `tools/ergo_tp_follower.cu`,
    `tools/ergo_build_r1_static.py`, `tools/ergo_tp_probe.c`): 50/50 TP split of
    attention, dense Layer 0, shared experts, and LM head + exclusive 2-tier L1/L2
    global Decayed-LFU expert RAM pool (`--cache-half-life 16`), keeping 100% of NVMe
    reads on Rank 0 and requiring only a `19.38 GiB` static slice on Rank 1.
  - **`gfx1151` WMMA prefill + wave32 decode optimizations**: `Q8_128 64×64 K64` and
    bit-exact `MXFP4 64×128` / `32×64` WMMA prefill kernels (`2×` faster than `32×32`,
    `8.25–9.63 TFLOPs`), interleaved miss-first prefill scheduling + Rank-1 2-stream
    prefill overlap, wave32-shuffle MXFP4 decode GEMV with fused ReLU², fused
    `add_post_norm_residual_blend`, dedicated Rank-0 `demote_stream`, and `__umul24`
    MZG2 rANS decode.
  - **Optional Dual-NVMe & 4-Lane per-expert NVMe striping (`--mzg2-dir`, `--mzg2-dir2`,
    `--mzg2-split-pct`)**: Rank-1 local `io_uring` MZG2 streaming (`ERGO_TP_VERSION=3`,
    direct Rank-1 L2 admission on both prefill and offloaded decode misses with zero
    USB4 fills) plus unified single-ring `k3_io_uring_submit_batch_at` (`2×S` fixed
    buffers, zero head-of-line blocking) splitting each 29 MiB expert across two local
    NVMe drives per host without re-encoding.
  - **Zero-cost prompt-lookup n-gram speculation (`ergo_speculate.[ch]`, `--prompt-lookup 5`)**
    with batched multi-row LM-head verification and exact SWA-512 partial-commit rollback
    on both ranks (`+18.4%` decode on matching refactors, 100% bit-exact).
  - **Paired `TP=2` canonical disk KV prefix checkpoints** (`ERGO_TP_CMD_EXPORT_KV` /
    `IMPORT_KV`, `ergo_kv_export_file_tp2` / `ergo_kv_import_file_tp2`): single atomic
    `ERGOKV1` file on Rank 0 with pre-mutation double-CRC64 validation and
    `POSIX_FADV_DONTNEED`, 100% byte-compatible with single-rank checkpoints and zero
    Rank-1 disk wear.
  - Qualified on 192 GB + 128 GB `gfx1151` dual-USB4 hosts (`VmSwap = 0.00 MiB` on both
    hosts, 100% bit-exact across 1-, 2-, and 4-lane NVMe): `2.07 tok/s` (1× NVMe) /
    `2.48–2.74 tok/s` (2× NVMe) / **`2.86–3.08 tok/s`** (4-lane NVMe) plain decode,
    `2.90 tok/s` prompt-lookup, `19.4` / `38.6` / **`42.2 tok/s`** warm prefill,
    24,780-token long-context needle gate pass, live paired disk KV reuse pass, and
    live `SIGKILL` supervisor recovery pass (`tools/ergo_supervise.py`).

- **A second model lane: MiMo V2.6 Flash**, served by `tools/mimo26_server`
  under `tools/mimo26_supervise.py`. It is built separately (`make
  tools/mimo26_server`), is not in the default build, and shares no entry point
  with the K3 engine. 310B total / 15B active MoE across 48 layers — nine global
  full-attention layers at 4 KV heads and 39 sliding-window layers at 8 KV heads,
  window 128 — with 256 experts, top-8 routing, asymmetric 192/128 QK/V head
  dimensions and a 131,072-token context. OpenAI chat-completions on loopback;
  decoding is greedy only, and `temperature`/`top_p` are *refused* rather than
  ignored, so a silently-applied sampler cannot invalidate the kernels'
  bit-exactness claims.
- Three MXFP4 expert kernels: scalar `gemv_bf16`, two-dimensional
  `gemv_rows_bf16`, and a tiled weight-reuse `gemm_bf16` selected by
  `--expert-weight-reuse` (default on). The tiled kernel is deliberately *not*
  gated on equality — a one-ULP arithmetic difference crosses top-k routing
  boundaries and becomes a discrete behavioural change — so it was promoted on a
  pre-registered quality screen instead.
- Expert-major grouped prefill (`--expert-major`), expert lookahead, and expert
  retention across requests.
- Bounded attention scratch with sub-batched prefill, so a large advertised
  context does not require scratch sized for it. The kernel strides by the
  history it is passed, which makes sub-batching an identity rather than an
  approximation; the gate is `memcmp` with no tolerance.
- KV prefix reuse in two tiers — extension of a prefix already resident, and
  durable `k3_prefix_bundle` checkpoints that survive restarts. A genuine
  follow-up turn at 867 tokens reused 867 of 886 and ran 12.5× faster.
- Resumable prefill. A checkpoint is published on a deadline stop, not only on
  completion, so a prompt too long for one deadline converges across retries
  rather than dying at the same token. Publication is guarded by worker idleness
  and a position-equals-token-count check, and happens only at a chunk boundary —
  the sole point at which a prefill is transactional across all 48 layers.
- Immutable release packaging in `tools/mimo26_package.py`: sealed directories, a
  manifest over the binary and every pinned source, detached `ssh-keygen -Y sign`
  signatures, atomic activation with a rollback target, and activation that
  refuses a report unless every check passed, a versioned mandatory set is
  covered, and the intended profile is stated and matches.
- `tests/prove_mimo26_signature_gate.py`, which drives the supervisor's own
  release resolution against scratch copies to show the signature gate refuses a
  deleted signature, a one-bit binary edit, and a signature from a key absent
  from `allowed_signers` — with a control confirming those refusals belong to the
  flag rather than to the copying.
- Timestamped production lifecycle logging for request admission, exact prefix
  reuse or mismatch, throttled prefill progress, reasoning-to-response/tool
  decode transitions, 64-token decode heartbeats, completion, failures, and
  client state. Interactive color is TTY-only and model/request content and
  credentials are excluded.
- A transport-facing coarse chat lifecycle callback used by the server without
  changing inference kernels, arithmetic, routing, I/O, cache policy, or
  scheduling.
- A busy-safe one-slot HTTP control plane. A dedicated acceptor serves health
  and authenticated model discovery during inference, reports slot
  availability, rejects competing completions with HTTP 503/`Retry-After`, and
  bounds request and response socket I/O to 30 seconds.
- Transport-aware cancellation checkpoints after complete prefill
  tokens/layers, generated tokens, and forced-trailer tokens. Peer loss and
  termination signals stop before the next model unit, drain current work,
  reset causal state without clearing immutable expert-cache mappings, and
  emit a typed `request.cancelled` lifecycle record.
- Ten-second decode SSE comments for quiet reasoning, tool, and structured
  output regions, independent of the existing prefill progress comments.
- A production-scale MXFP4/BF16 expert GEMM shape screen spanning selected-row
  counts through 1,170, with numerical envelopes and tile/backend timing.
- Opt-in decode cache snapshots, per-layer I/O/timing ledgers, content-derived
  expert-route traces, and non-cryptographic causal-state comparison
  fingerprints for paired qualification. Private CSV creation, abort rollback,
  and explicit baseline comparison keep the diagnostics outside normal
  production logging.
- Opt-in routed-prefill instrumentation through `--prefill-diagnostics` and
  `MOONSHINE_PREFILL_DIAGNOSTICS`. Private transactional CSVs record one row
  per routed layer with host phases, HIP-event stream/decoder spans,
  time-weighted QD2 occupancy, exact I/O ledgers, and deterministic launch,
  copy, clear, synchronization, and event-wait counts. The disabled path
  creates no events and reads no clocks beyond existing production timers.
- A deterministic prefill-screen analyzer that first enforces one discarded
  warm-up and a four-arm noise floor, stopping before ABBA when the declared
  gate is smaller than three times the spread. A resolvable screen then
  requires ordered interleaved ABBA, route/I/O identity, the mechanism's own
  subphase gate, aggregate phase no-regression, and private atomic JSON output.
  The first 512-position capture was exact but returned `UNRESOLVABLE`: 4.766%
  expert-pipeline spread implies a 14.298% floor for the former 5% P0b gate;
  QD2 depth-zero time was only 0.216% of routed-stream wall.
- An additional explicit router-logits tap for decode qualification. It writes
  private raw float32 logits only inside an active diagnostics transaction,
  participates in rollback, and is labeled more content-sensitive than routes.
- A model-free batch-LRU replay gate that validates complete single-capture
  route structure, strict ledger semantics and totals, source-capacity hit
  masks, provenance-safe expansion, and cache/ledger/route identity before
  reporting fixed-capacity counterfactuals.
- A deterministic standard-library offline cache analyzer with uniform and
  per-layer marginal curves, exact fixed-memory allocation, experimental
  frequency retention, second-touch/2Q/windowed-TinyLFU admission screens,
  explicitly nonpromotable full-trace oracles, and a prefix-trained cold-suffix
  bound. Strict ledgers accept both aligned raw and compressed physical-byte
  accounting. Private reports include stable input hashes and never embed
  absolute host paths or raw routes.
- Planner-driven chunked replacement prefill when a monolithic position-zero
  range cannot fit one cache-backed workspace loan. Each bounded range releases
  transient workspace before the next, reports whole-prompt progress, aggregates
  range telemetry, and publishes retained tokens only after complete success.
- An opt-in MZG1 routed-expert store that preserves the official SafeTensors,
  canonicalizes only E2M1 negative zero, reads 4 KiB-aligned per-expert blocks
  through QD2 io_uring, and decodes twelve two-stripe Zstd frames with six
  persistent workers into mapped staging before ordinary device-cache
  admission. The resumable transcoder verifies blocks immediately and again
  from storage before publication; the native reader fails closed on
  incomplete stores, source-manifest mismatches, or frame corruption. Full
  deterministic qualification passes, but end-to-end decode is slower. Its
  on-host research store was removed after explicit approval; the reader and
  transcoder remain for reproducibility.
- A qualified full MZG2 store format and gfx1151 wave32 decoder. Static rANS
  uses independently bounded 16 KiB tiles, per-tile checksums, mapped
  compressed input, and direct cache-slot output without CPU decode or an
  admission copy. The resumable 92-sidecar workflow immediately and
  independently verifies all 82,432 experts, records sidecar SHA-256 values,
  and atomically publishes 1,171.084 GiB at 13.0674105% reduction. Engine
  hello improves about 10.6%, selected prefill 11.6%, and live 128K/30
  11.7--12.8%, with exact outputs. The qualified K3 deployment now selects it
  through `MOONSHINE_MZG2_STORE`; raw SafeTensors remain the rollback path.
- A locally built standalone MZG2 bundle. A deterministic resumable builder
  extracts exactly 2,460 source-precision non-routed language tensors into one
  4 KiB-aligned SafeTensors file, reuses/builds and independently verifies the
  complete MZG2 store, copies tokenizer/config/license provenance, and
  atomically publishes a manifest-bound bundle. Bundle mode opens the one-file
  static model, uses fixed decoded-expert offsets with MZG2 spans, rejects
  external raw/MZG1/MZG2 selectors, and preserves the pinned dense-source
  model-layout CRC for state/checkpoint compatibility. At `f38a1ce`, a detached
  clean build and model-free suite pass, and core dense/bundle engine-hello,
  tokenizer, chat, state-checkpoint, and durable-prefix gates pass with exact
  paired outputs and ledgers. Clean-machine, 128K/live, additional negative,
  archive/cutover, and publication gates remain open; the bundle is non-default
  and the official shards remain the source/rollback path.
- An opt-in durable exact-prefix checkpoint path for displaced or restarted
  sessions. Model-backed response bytes, cached-token accounting, all four
  causal-state digests, manifest reload, and server publication/restart
  recovery passed. Prefix restoration improved **65.77×** (63.008 s inferred
  evaluation versus 0.958 s import), clearing the 5× gate; total prompt wall
  improved **2.87×** (95.174 → 33.124 s, 65.20% lower). Deployment remains
  explicit through a private checkpoint root.
- The first production checkpoint canary passed byte-exact live, displaced,
  and restart recovery but failed client availability. A valid completion POST
  sent 32 ms after response delivery received HTTP 503 while synchronous
  checkpoint export retained the one request slot; that export finished in
  2.097 seconds. Production was rolled back to the checkpoint-disabled binary.
  Activation now requires a bounded one-request handoff during terminal
  checkpoint export plus immediate-next and two-contender queue gates.
- A latency-preserving checkpoint-handoff candidate. A mutex-protected
  `idle`/`inference`/`checkpoint_export`/`stopping` state machine admits one
  authenticated completion into the existing pending slot after terminal
  response begins and before synchronous export. The worker executes it only
  after export; a second contender remains HTTP 503. Health, lifecycle logs,
  response headers, disconnect, publication-failure, and shutdown paths expose
  bounded queue state without logging request content.
- A model-free exact-anchor recovery analyzer. The recorded 60% universal edit
  gate is a **NO-GO even under ideal anchor placement**: historical deep Hermes
  compaction preserved only 8/29,630 tokens (0.027%), and the observability
  edit preserved at most 86/158 (54.43%). Reasoning omission can recover
  3,849/3,905 (98.57%) and exact structured displacement 237/354 (66.95%).
  Activation is therefore narrowed to durable exact-prefix
  displacement/restart recovery, not semantic recovery across deep rewrites.
- A Prime-Agent 0.8.0 source and live-session structure review. Its
  `buildSessionContext()` emits a mutable `compactionSummary` as the first
  conversation message, followed by retained recent messages. Prime
  compaction therefore has no guaranteed exact conversation anchor until a
  production-renderer pre/post-compaction gate proves the stable head or a
  client extension preserves one.
- A model-free one-pass selected-prefill route index. It validates token-major
  top-k routes and per-token uniqueness, produces stable expert-local
  token/output slices in `O(routes + experts)`, reuses allocations, preserves
  the prior index after failed rebuilds, and performs allocation-free slice
  lookup. Its engine integration preserved exact outputs and I/O, but removed
  only 2.0245 seconds of a 1,365.3795-second 8,192-token baseline
  (**0.148% direct ceiling**), far below the 2% promotion gate. The apparent
  2.096% wall regression sat inside 2.90--3.88% run spreads; the integration
  was reverted without attributing that drift to the index.
- A GPU-free static-Q8 compression-screen foundation. The production Q8
  candidate classifier now lives in portable code shared by the engine and
  offline tool; the CPU Q8/128 reference locks BF16 conversion,
  round-to-nearest-even, scale, clamp, and entropy behavior. The streamed
  `screen_static_q8` command validates the pinned 1,135-matrix byte ledger and
  measures independent 16/32/64 KiB value/scale Zstd payloads without retaining
  the 51.370 GiB Q8 tier. The full model scan is intentionally not run beside a
  live service and still requires a later GPU-quantizer identity gate.

### Changed

- Mistral 5 Flash now accepts up to 6,144 tokens per prefill chunk. The
  default stays at 64 and Nano retains its 1,024-token maximum; out-of-range
  `--prefill-chunk` values (including `0`) now fail closed with exit status `2`.
  When another request is active, the server caps the next chunk at 1,024
  tokens. Request logs report `prefill_chunks` and `prefill_misses`.
- Flash and Nano share one `phase_scratch` buffer across five mutually
  exclusive GPU stages (`1,024`-token tiled GDP prefill, DSA attention,
  dense/shared FFN, routed MoE with `exp_inter_bf16` capped at `4,096` rows,
  and post-trunk `h_final_f32` + `mtp.eh_bf16`) and size `mtp.x_f32` to
  `kMaxBatch` rows. At 6,144 Flash tokens this reduces phase scratch to
  **416 MiB** (`2,130 MiB` total saved, including `1,032 MiB` beyond the
  initial `660 MiB` layout). Contiguous WMMA (`count >= 5`) prefill windows
  coalesce across `1,024`-token slices up to `4,096` tokens while keeping
  small-batch (`count <= 4`) windows isolated for bit-exact `chunk=1024`
  parity. On 128 GiB Sparky with all 36 MZG2 layers + static-only GGUF at
  `220` slots (`110.20 GiB` GTT, `VmSwap = 0`), the 4-request replay dropped
  from `214.86 → 122.55 s` (`1.75×` faster; `150.0 t/s` `4.4K` cold prefill,
  `281.2 t/s` `6.25K` prefill, `14.2–15.8 t/s` decode, `6/6` exact
  `stream_sha256` parity; see the
  [128 GiB Flash guide](docs/mistral5-flash.md#128-gib-flash-full-and-partial-mzg2)).
- `make test-cpu` now also compiles and runs `tests/test_nc5n_server`
  (`-DNC5F_VARIANT_NANO=1`), and `.github/workflows/portable-ci.yml` passes
  matching `CXX` compilers (`g++` / `clang++`) across the matrix.
- The MiMo attention kernel is **2.35× faster at a 131,072-token history and
  3.59× at 32,768, bit-exact**. Two changes, both preserving the summation order
  by construction: a softmax normalisation was hoisted out of the loop over the
  128 output dimensions, where it had been recomputing each slot's probability
  once per dimension; and the value loop was unrolled 16-deep so several loads
  are outstanding while the additions still happen one at a time in ascending
  history order. Because they provably do not move output, they shipped on a
  byte-identity check against a reference captured before either change — 45
  items of real generation, zero divergent — rather than on a quality screen.
  A full-depth prefill goes from roughly 26 h to 18 h.
- `finish_reason` now maps to the OpenAI wire schema. A deadline stop that
  produced no tokens returns HTTP 504 with a typed error instead of a `length`
  completion with an empty body, which clients had been surfacing as "output
  token limit reached" on a request that had in fact timed out during prefill.
- Health accounting reports evaluated tokens, and computes both rates from them,
  so reuse is no longer counted as work performed.
- `.gitignore` covers linked tools and gate binaries by **pattern** rather than
  by an enumerated list. The list had silently omitted entries, which is how
  build artifacts reached the index.
- The `tests/run_mimo26_*.py` gates take `MOONSHINE_EVIDENCE_ROOT` instead of an
  absolute path to the maintainer's notes tree, and refuse with an instruction
  when it is unset.

### Removed

- Committed build artifacts, and the GLM Phase-4 goldens derived from official
  `zai-org/GLM-5.3-Flash` weights. The goldens' provenance, digests, synthetic
  input formulas and tolerances remain; the bytes are regenerated from the
  caller's own checkpoint by `make` rules, which was verified to reproduce both
  of them bit-identically against the recorded digests before they were deleted.
  The one golden with no generator now skips loudly, naming the hash any
  reconstruction must match. See `docs/glm53-phase4-goldens.md`.

### Fixed

- Mistral 5 now sends SSE `: keepalive` comments every 5 s and checks for
  client disconnects between layers during multi-second prefill chunks
  (`nc5f_worker_set_layer_tick_cb`), preventing reverse-proxy read timeouts
  on long single-chunk prompts.
- Mistral 5 now uses the same MTP normalization kernels for file-backed
  and resident text embeddings. This avoids changing the draft reduction
  order when enabling `--disk-embed`.
- Pin and verify the standalone bundle's complete static-file SHA-256 and MZG2
  inventory-manifest SHA-256 before GPU allocation. This closes silent
  same-size static-payload or MZG2 inventory-manifest corruption while retaining
  per-tile MZG2 checks as the runtime cache-commit boundary.
- Prefix-bundle checkpoint identity no longer mixes the expert-kernel mode into
  `model_layout_crc64`. That field is the exported KV's own integrity check and
  cannot carry a composite, so mixing one in refused every publish with
  `checkpoint state identity is invalid` and disabled prefix publishing entirely
  for a day, visible only as a counter stuck at zero. Incompatible arithmetic is
  separated by directory instead, and declined publishes now say why.
- `expert_weight_reuse` is assigned in the worker's config defaults. It had been
  read from an uninitialised struct that happened to be zero, so a test passed
  for the wrong reason.
- Model standalone-bundle routed-prefill reads from embedded MZG2 spans and
  preserve a decoded-layout ordering key, allowing reset and durable-prefix
  prefill without requiring the omitted source expert tensor directory.
- Restrict router-logits capture to an active decode-diagnostics transaction so
  prompt/prefill data remains outside the capture and rollback boundary.
- Fail closed when an explicitly selected MZG1 store is absent, and validate
  every MZG2 probability/LUT table before GPU decode.
- Require explicit arguments for the layer-local MZG2 transcoder so a no-argument
  invocation cannot create a large derived artifact in the source tree.
- Reject the staged selected-prefill route-index engine integration after exact
  512-token and 8,192-token screens. The candidate removed nearly all measured
  route-index host time but that component was only 0.148% of long-prefill wall,
  so it cannot meet the 2% promotion gate; the production nested scan was
  restored. Evidence:
  `moonshine-experiments/prefill-route-index-qualification-20260824/`.
- Prevent timed-out monitoring/retry connections from saturating the listener
  backlog during a long inference request. Health/model discovery now remains
  responsive, abandoned streaming and JSON work releases the inference slot,
  and `SIGINT`/`SIGTERM` drains active inference before engine destruction.

## [0.3.0-k3.1-research-preview] - 2026-11-06

This entry cuts over the model profile and execution subsystems to Kimi K3.1
Pro. Synthetic gates, full MZG2 conversion/verification, the real 8K Beelink
canary, live agentic/API and state-v2 gates, the OpenAI SDK 2.52.0 fixture, and
natural-text retrieval through 63,971 tokens pass. It remains a research preview:
no context above 64K, continuous long-output profile, third-party agent client,
or production soak is qualified.

### Added

- A fail-closed K3.1 configuration/profile loader pinned to
  `moonshotai/Kimi-K3.1-Pro` at
  `6d0a0202956796543364d666ab19c6ad1a494ee1`, with exact architecture, layer
  placement, and DSA geometry checks. Older K3 configurations are rejected.
- BF16 Gated DSA decode and prefill paths with indexer key LayerNorm, F32
  scoring, stable causal top-k selection, and sparse MLA attention. Decode and
  prefill share one persistent 128-element-per-token index-key cache.
- DSA execution uses a BF16 index cache, skips indexer scoring/top-k when all
  visible rows are required, uses the existing dense MLA path from the measured
  768-row threshold, and gathers selected rows once above the 2,048-row sparse
  window. On gfx1151 the 8K attention comparison improves 4.930 → 0.126 ms per
  layer; the short real 128-token canary remains MoE-bound at 0.501 tok/s. Named
  DSA steps preserve exact failure diagnostics, and `make bench-k31-dsa`
  reproduces the kernel screen. BLAS-backed indexer scoring is implemented for
  large windows: 1.094 → 0.075 ms at 8K, with a passing real 8K retrieval gate.
- The opt-in KDA BLAS candidate passed real 8K retrieval and reduced prefill
  1,068.850 → 809.570 seconds. It remains experimental pending numerical/state
  qualification. Neutral route-index integration was reverted after measurement.
  Event-overlap/QD4 scheduling was also reverted: its result was within noise and
  hid GPU time in the host-side phase ledger.
- State format v2 with occupied MLA and DSA index-key rows. V1 state files are
  rejected; derived top-k indices and expert-cache/LRU state remain excluded.
- An offline pinned-checkpoint inspector and deterministic capacity-safe
  whole-layer sidecar placement planner, with synthetic fixtures.
- Manifest-driven K3.1 static/MZG2 bundle and resumable conversion tooling.
  Source/layout identities come from checkpoint inspection; DSA/indexer tensors
  remain BF16, stale K3 artifacts are rejected, and native sidecars require an
  explicit matching source manifest.

### Changed

- Public server, model discovery, request, and response identity now use
  `moonshotai/Kimi-K3.1-Pro`; the version is
  `0.3.0-k3.1-research-preview`.
- Public reasoning effort is `low`, `high`, or `max`, default `max`. Public
  `medium` is rejected even though the internal official-XTML renderer retains
  it for format compatibility.
- Chat Completions explicitly rejects image, audio, and other non-text content;
  the public endpoint is text-only.

### Verified

- `make -j4 test-cpu`: PASS.
- `make -j4 test`: PASS on AMD Radeon 8060S `gfx1151`.
- DSA GPU tests cover LayerNorm/scoring, top-k boundaries, ties,
  negative-infinity padding, sparse attention, and decode/prefill equivalence.
- Generated K3.1 bundles round-trip through the native loader. Python and C
  compute the same layout-plus-profile CRC64 fixture (`0e85db34387f4e0e`).
- The CPU DSA oracle also passed ASan/UBSan.
- Real 8K Beelink bundle load and generation: 102.243-second startup; 20 tokens
  at 0.489 tok/s; normal `hello` response; 114 cached tokens on the follow-up.
- A longer 128-token sustained decode completed at 0.501 tok/s with coherent
  output and the expected `length` stop at the configured output cap.
- Live tool calling and tool-result continuation passed, including 277 reused
  tokens on the continuation. Structured JSON passed after raising the output
  ceiling. Public medium/image/old-model rejection returned HTTP 400.
- Real state-v2 checkpoints survived a process restart: two entries reloaded,
  and the continuation reused 161 tokens with a normal response.
- Checkpoint displacement/restart and state corruption fixtures passed. Header,
  stale-model, payload and truncation rejection preserved exact continuation.
- The isolated official OpenAI SDK fixture passed with `openai 2.52.0`.
- The 15,993-token natural-text retrieval gate returned `saffron|7319|Nivens`
  exactly. Prefill ran at 6.545 tok/s and 17-token decode at 0.478 tok/s.
- The 31,999-token retrieval gate also returned `saffron|7319|Nivens` exactly;
  prefill ran at 5.438 tok/s and 17-token decode at 0.462 tok/s.
- The 63,971-token retrieval gate returned `saffron|7319|Nivens` exactly;
  prefill ran at 4.397 tok/s and 17-token decode at 0.454 tok/s. Startup took
  93.976 seconds, prefill 14,547.439 seconds, and 17-token decode 37.485
  seconds. Reported prefill phases were KDA 2,585.803 seconds, DSA 8,101.056
  seconds, expert stream 3,463.059 seconds, and MoE tail 248.327 seconds.

Synthetic gates do not establish full-model quality, and the real canary is not
production qualification. The official Python SDK fixture passed with
`openai 2.52.0`. Official FP8/MXFP4 index-cache formats
are not implemented or qualified; the current cache is BF16. Full K3.1 MZG2
conversion and verification passed for all 92 layers and 82,432 experts, and the
bundle completed the real 8K startup/generation/prefix-reuse canary. Natural-text
retrieval is qualified only through the stated 63,971-token run; contexts above
64K, continuous long-output performance, third-party agent clients, and a
production soak remain open.

## [0.2.0-research-preview] - 2026-08-01

Adds an agentic serving surface — function tools, preserved thinking, and
validated structured responses — on top of selected-expert prefill, and
qualifies filled context and natural-text retrieval through 32K. Scope is
unchanged from 0.1.0: a research preview for the pinned Kimi K3 checkpoint on
a qualified 128 GB `gfx1151` host, not a general runtime, not portable across
AMD architectures, and not source-precision equivalent.

### Added

- Configurable-context full-residency and locked hello fixtures through the
  `MOONSHINE_CONTEXT` make variable.
- A payload-free 128K prefill-plan regression and real 128K configured-
  capacity qualification on the accepted Q8/32 host.
- Native K3 XTML function-tool declarations, calls, call-ID-resolved results,
  typed arguments, and raw JSON argument blocks.
- OpenAI Chat Completions function tools in JSON and SSE, including parallel
  call output, `auto`/`required`/`none`, forced named-function selection, and
  complete tool-result history validation.
- A real two-turn `get_weather` agent-loop qualification at 8K context.
- Exact agentic causal-prefix recovery by restoring historical hidden
  tool-choice directives at their original message boundaries.
- A real SSE function-loop qualification that reused all 196 retained tokens
  and evaluated only the 42-token tool-result suffix.
- K3 preserved thinking with `low`/`medium`/`high`/`max` effort, native reasoning
  parsing, JSON `reasoning_content`, and live SSE reasoning deltas.
- A two-turn live reasoning qualification whose continuation reused all 127
  prior prompt/generated tokens and evaluated only a 25-token suffix.
- Native `response_format=json_object` XTML, post-generation object
  validation, and deferred-until-valid structured SSE content.
- A live structured-output qualification that returned
  `{"greeting":"hello"}` without exposing unvalidated response bytes.
- Bounded native `response_format=json_schema` rendering and recursive
  post-generation validation for typed objects, arrays, and scalar values.
- An 8K live schema qualification that returned the validated object
  `{"greeting":"hello","count":1}` while withholding response content until
  the complete value passed.
- Enforced `parallel_tool_calls=false` through a hidden single-call directive,
  post-parse call-count validation, and exact historical-directive recovery.
- A three-turn serial tool qualification that called weather and time one at
  a time, reused 496 then 690 causal tokens, and produced a final combined
  answer.
- A pinned official OpenAI Python SDK 2.52.0 SSE replay fixture plus a live
  8K two-request tool loop against Moonshine, including causal reuse, the
  tool-result answer, terminal usage, and indexed streaming calls.
- Exact structured-session prefix recovery by restoring historical JSON-object
  or owned canonical JSON Schema directives at their causal boundaries.
- A two-turn live schema qualification that reused all 237 retained tokens,
  evaluated only the 117-token suffix, and returned validated
  `{"greeting":"goodbye"}`.
- Physical-order selected-expert range prefill with exact dynamic request/byte
  ledgers and per-layer route-union telemetry.
- Exact selected-prefill gates reducing the two-token range from 203.638 to
  7.961 seconds and the locked 512-token range from 239.325 to 123.519 seconds.
- A warm-cache crossover fixture comparing sequential and selected range
  execution on one resident engine with exact output and causal-state gates.
- A model-shape, 262,144-output MXFP4 numerical envelope comparing the exact
  historical scalar reduction with the production group-vectorized schedule
  across inputs that cross BF16 rounding boundaries.
- A single self-hosted reduction-change qualification target covering
  component envelopes, real experts/MoE, complete routed-layer hashes,
  tokenizer/XTML, and the locked chat fixture.
- Explicit configured-context support in the exact scale fixture for graduated
  filled 16K and 32K qualification.
- An exact filled-16K selected-prefill gate at 2,066.332 seconds / 7.929
  token/s, including full phase, selected-I/O, memory, swap, and SSD evidence.
- A deterministic 15,993-token natural-text retrieval gate with three fixed
  needles spanning the prompt and an exact decoded-response oracle.
- A paired live structured continuation whose 117-token prefill fell from
  211.473 to 104.469 seconds while retaining all 237 prior causal tokens.
- A filled-8K exact-output gate at 1,008.104 seconds / 8.126 tok/s, with 30.2%
  fewer reads than the full-store ceiling and no dense-routing regression.
- An exact filled-32K selected-prefill gate at 4,391.059 seconds / 7.462
  token/s, plus a 31,999-token natural-text gate that retrieved fixed early,
  middle, and late values at 7.488 token/s.
- An opt-in range-only KDA dequantize-plus-hipBLAS backend exposed through the
  retrieval and OpenAI qualification paths. It passed repeated bounded
  natural-text and official-SDK tool-loop gates but remains diagnostic.
- A portable model-free `test_k3_prefix_reuse` gate covering session
  prefix-reuse admission, including edited-same-length history and count-
  arithmetic boundaries. It runs in CPU-only CI without ROCm or model weights.
- A non-mutating position-zero workspace preflight before a divergent range
  request resets live causal state. Requests that cannot secure a cache-backed
  cold or warm lease now fail while preserving the prior conversation.
- A configurable server output ceiling through `--max-output-tokens`, with an
  8K default, a bounded 64K maximum, context-aware clamping, and advertised
  context/output limits in health and model discovery.
- A persistent-server 128K qualification with 30 expert slots per layer,
  covering two independent requests while retaining the CMA-aware memory
  guard; the 32-slot 128K configured-capacity result remains a single-request
  fixture.
- Standard cached-prefix accounting through
  `usage.prompt_tokens_details.cached_tokens` in JSON and terminal SSE usage.
- Prefix-miss diagnostics reporting the retained, common, and candidate token
  counts without changing the exact reuse-admission predicate.
- A guarded warm-prefill fallback that lends a slot-aligned decode-cache tail,
  invalidates only overlapping expert mappings, and reports the loan in range
  telemetry.

### Changed

- Extend the documented qualified configured-context capacity from 32K to
  128K. Filled-128K latency and long-context quality remain unqualified.
- Re-lock the synthetic routed-layer hashes and first-token BF16 score for the
  accepted group-vectorized MXFP4 reduction introduced by native commit
  `f68aa08`. Its scalar-parent hashes survived because the optimization
  qualification covered component and real-chat gates but not the synthetic
  full-layer fixture.
- Preserve the exact mismatch/full-prefill gate while allowing session-local
  tool-result and structured-response turns to continue the actual hidden-
  directive causal history.
- Treat payload-free routed I/O totals as validated full-store ceilings;
  runtime now reads and exactly accounts only each layer's routed union.
- Lower the default sequential-prefill limit from 92 to 7 after repeated
  matched runs showed a stable 1.12x range-path lead at 8 tokens and 2.11x at
  42 tokens; retain the marginal 3--6-token region on the sequential path.
- Reject required-tool generations that exhaust their token budget without
  producing a call instead of returning an unsatisfied length-stopped turn.
- Make the OpenAI request parser enforce the active server output ceiling
  instead of a transport-global 8K constant.
- Select the server's one retained causal prefix automatically by exact token
  content. Standard OpenAI clients no longer need `X-Moonshine-Session`, and
  hidden tool/structured-output directives are retained for headerless turns.

### Fixed

- Non-thinking natural-stop completions now retain their ordinary response
  text when the generated XTML suffix is parsed after streaming.
- Treat explicit `null` `max_completion_tokens`/`max_tokens` values as
  unspecified, including fallback from the preferred field to the legacy one.
- Prevent a large warm prefix miss from failing only because its separate
  prefill workspace would violate the CMA-plus-host reserve; the cache loan
  retains the guard and the non-overlapping warm expert mappings.

## [0.1.0-research-preview] - 2026-07-30

First public research preview. Reproduces the native Kimi K3 SafeTensors/ROCm
engine and its correctness and performance fixtures on a qualified 128 GB
`gfx1151` host. It is not a general inference runtime, a finished chat product,
portable across AMD architectures, or source-precision equivalent.

### Added

- Q8/BF16 static residency for the official 96-shard Kimi K3 checkpoint.
- NVMe-streamed checkpoint-native MXFP4 routed experts with an online
  per-layer cache.
- Native KDA, gated MLA, AttnRes, MoE, tokenizer, and text-only XTML paths.
- Token-major decode and layer-major prefill.
- Versioned, checksummed causal-state persistence.
- Interactive `moonshine-chat`.
- One-slot OpenAI-compatible `moonshine-server` with JSON and SSE Chat
  Completions.
- Dynamic context allocation qualified at 8K, 16K, and 32K.
- Opt-in exact append-prefix causal-state reuse through `X-Moonshine-Session`.
- SSE token/layer prefill-progress keepalives and long-timeout guidance.
- Portable CPU-only CI and publication/community documentation.

### Changed

- Preserve immutable routed-expert cache mappings across stateless requests.
- Move the default sequential limit from 128 to 92, selecting layer-major
  prefill from the measured 93-token crossover onward.
- Replace the impossible cross-schedule bit-exact promotion gate with paired
  same-schedule numerical envelopes plus sequence/task quality gates.

### Removed

- `docs/release-plan.md`, whose pre-publication checklist is complete. The
  correctness model lives in `docs/architecture.md`, release qualification in
  `RELEASING.md`, and repository provenance in `docs/provenance.md`.

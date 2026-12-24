# Moonshine

Moonshine is an independent, experimental native inference engine for AMD
ROCm. This checkout is the **0.3.0 Kimi K3.1 Pro research-preview cutover**.
It is not affiliated with or endorsed by Moonshot AI.

## Acknowledgments

Built and maintained by [Alex Mazurovsky](https://alexmaz.com/) — [Outer Reaches](https://outerreaches.space/).

> **Support boundary:** synthetic CPU/ROCm gates pass. Full conversion and
> verification of the pinned K3.1 MZG2 bundle passed for all 92 routed layers
> and 82,432 experts, and the bundle passed real Beelink load, generation,
> prefix-reuse, API, and state-v2 canaries. Natural-text retrieval passes at
> 15,993, 31,999, and 63,971 tokens. No context above 64K and no production
> service has been qualified. Historical Kimi K3 results are not K3.1 evidence.

## Current model contract

The default K3.1 lane pins exactly one upstream model:

- model/API ID: `moonshotai/Kimi-K3.1-Pro`;
- revision: `6d0a0202956796543364d666ab19c6ad1a494ee1`;
- architecture: `KimiK31ForConditionalGeneration`;
- model type: `kimi_k31`;
- server version: `0.3.0-k3.1-research-preview`.

The configuration loader rejects other model identities, layer layouts, and
DSA geometries instead of attempting a best-effort load. The public Chat
Completions API is text-only: image and audio content are rejected explicitly.
It exposes reasoning efforts `low`, `high`, and `max`, defaulting to `max`.
`medium` remains accepted by the internal official-XTML renderer for format
compatibility, but is not a public K3.1 API value.

## Which model are you running?

This tree contains **seven model lanes at different maturities**, and they do not
share an entry point. Read this before following any command below, because `make`
alone builds only the K3.1 binaries and the K3.1 instructions will not run the
others.

| Lane | Entry point | Built by | State |
|---|---|---|---|
| **Kimi K3.1 Pro** | `moonshine-chat`, `moonshine-server` | `make` (default) | The current research-preview engine documented throughout this README; natural-context evidence ends at 63,971 tokens |
| **Amazon Ergo (1.1T / 55B active)** | `tools/ergo_server`, `tools/ergo_tp_follower`, `tools/ergo_supervise.py` | `make ergo` — **not** in the default build | Single-node & two-node **Hybrid `TP=2 + EP=2`**, qualified to 24,780 tokens with paired disk KV checkpoints and `SIGKILL` recovery. See [Running Amazon Ergo](#running-amazon-ergo) and [docs/ergo.md](docs/ergo.md) |
| **Mistral 5 Flash (422B / 24B active)** | `tools/nc5f_server`, `tools/nc5f_bench`, `tools/transcode_nc5f_mzg2_layer` | `make nc5f` — **not** in the default build | Single-node 128/192 GiB streaming (36-layer 256-sym MZG2-Flash, Shortcut-MoE prefetch, async `hipEvent` ring + 16 scratch slots, dynamic `B<=1024` 2D-batched fused pure-VALU MXFP4 & zero-spill `128×128` Q8 WMMA prefill reaching **`165.9 / 328.6 t/s`** 4K cold/warm and **`237.6 / 313.4 t/s`** 12K cold/warm, resident `blk.52` greedy & lossless `T>0` rejection MTP, **multi-slot `256`-token paged DSA KV + host-RAM GDP parking + size-aware LRU + chunk-boundary preemption + continuous batched decode (`B_req = 1..4`, `--max-batch 4`) with dynamic MTP `K` throttling & decode-prefill interleaving** reaching **`29.41 agg t/s`** (`2.60×` vs `B=1 K=0`, `25.41 wall agg t/s` live HTTP `1.67×` over warm serial `MTP K=2`) with `0.000000` bit-exactness across dense & sparse `>2048` fragmented contexts, native Pixtral `--mmproj` / `--mmproj-stream` vision, direct-GGUF `tekken-num3`, optional static-only GGUF compaction); E2E qualified to 12,507 tokens. See [docs/mistral5-flash.md](docs/mistral5-flash.md) |
| **Mistral 5 Nano (95B / 7B active)** | `tools/nc5n_server`, `tools/nc5n_bench`, `tools/transcode_nc5n_mzg2_layer` | `make nc5n` — **not** in the default build | Compile-time Nano variant (`-DNC5F_VARIANT_NANO=1`) targeting both `gfx1151` APUs and **32 GB / 24 GiB GTT `gfx1103` handhelds** (Lenovo Legion Go S & compatible 780M devices): 28-layer MZG2 store (`14,336` experts), `--disk-embed`, `128K` context (`131,072` tok), batched DSA indexer + 16-head MQA + 2D MZG2, `pair[256]` MXFP4 & `--mtp-draft-q4` (`blk.40` greedy & lossless `T>0` rejection MTP), async `hipEvent` ring + 16 scratch slots + bounded prefill DLFU + `B<=1024` 2D-batched fused pure-VALU MXFP4 & zero-spill `128×128` Q8 WMMA prefill (**`181.3 / 199.3 t/s`** 4K cold/warm @ `chunk=512`, **`217.9 / 240.9 t/s`** @ `chunk=1024`, **`198.0 t/s`** 16K real prefill in `82.8 s`), **multi-slot `256`-token paged DSA KV + `--gdp-host-park` session isolation + chunk-boundary preemption (`0 B` extra GTT; optional `--max-batch 2..4` continuous batching)**, and bit-exact layer-streamed BF16 Pixtral vision (`--mmproj-stream`, `0 B` idle VRAM); `55.8 t/s` pf / `17.9 t/s` dec at `128K`, live SSE `16.9–21.1 t/s` (text + vision) in `~21.9–22.6 GiB` GTT (`40/40` exact vs `llama.cpp`, `VmSwap = 0 KiB`). See [docs/handheld-gfx1103.md](docs/handheld-gfx1103.md) and [docs/mistral5-flash.md](docs/mistral5-flash.md) |
| **DeepSeek V4.1-Flash-1214 (475 GiB native)** | `tools/ds41_server`, `tools/ds41_bench`, `tools/transcode_ds41_mzg2_layer`, `tools/ds41_extract_static.py` | `make ds41` — **not** in the default build | Single-node Gorgon `192 GiB` native production engine (40-layer `244 GiB` GPU-verified MZG2-DS41 store, `9.56 GiB` resident `Q8_0`/`BF16`/`F32` static spine, 4-stream lagged Sinkhorn HC, CSA2 + SWA + two-level Lightning Indexer + bit-exact YOCO tail-skip, SSD-backed `POSIX_FADV_RANDOM` parallel Engram `L1`/`L14`, compact reference-grid `NVFP4` latent + `MXFP4` indexer KV at `890 B/tok` with `512K` alloc headroom in `15.1 GiB` `MemAvail` / `VmSwap = 0 KiB`, `216–224` slots/L Global-DLFU, native ROCm `5.0 GiB` **DSpark `1214`** greedy & lossless `T>0` rejection drafter, strictly bit-exact **R-Lens `cross` (`Delta=1.0+sh` + `Delta=0.5`, `K=4, L10..39`)** Shortcut-MoE prefetch, direct-GGUF `joyai-llm` tokenizer & unified token-aware JSON/SSE DSML/thinking parser with declared-tool & `tool_choice` (`auto`/`none`) enforcement, safe multi-turn prefix reuse with monotone raw-ring rewind tracking, strict short-read `io_uring` verification, and exact-F32 layer-streamed `deepseek41v` `--mmproj-stream` vision at `0 B` idle VRAM): `40/40` exact FP16 KV parity (`39/40` compact) vs native-1214 `llama.cpp`, `mix96` 16-chunk KLD `0.0097` FP16 / `0.0147` compact (`96.2%` / `95.9%` top-1, `+0.0051` compact KV delta), **`100/100` (`full_logit_max_abs = 0` across `12.8M` floats)** DSpark+R-Lens bit-exact greedy parity, filled **`34,024`-token needle retrieval** at `196.4–230.2 t/s` prefill, rotated 4-arm **`13.24 t/s`** 4K (`+27.1%`) / **`15.49 t/s`** 16K (`+31.2%`) decode (up to **`22.88 t/s`** on warm tool calls), E2E OpenAI JSON/SSE/tool/rewind/prefix/vision server qualified on Gorgon |
| **MiMo V2.6 Flash** | `tools/mimo26_server`, `tools/mimo26_supervise.py` | `make tools/mimo26_server` — **not** in the default build | Served, immutable releases, qualified. See [Running MiMo V2.6 Flash](#running-mimo-v26-flash) |
| **GLM 5.3 Flash** | none in this tree | component objects only | **Not servable from here.** See [GLM 5.3 Flash status](#glm-53-flash-status) |

If a command says `moonshine-server` it is the K3.1 engine. If it says
`ergo_server` / `ergo_tp_follower` it is Amazon Ergo. If it says `nc5f_server`
or `nc5n_server` it is Mistral 5 Flash or Mistral 5 Nano. If it says
`mimo26_server` it is MiMo. There is no GLM server. Historical Kimi K3 commands
and results are retained only in the explicitly marked historical sections.

Everything else is indexed in [docs/](docs/README.md), which also explains two
conventions these documents rely on: dated note titles and `Evidence/…` paths
refer to engineering records kept outside this repository.

## What is Moonshine?

Moonshine is a purpose-built inference engine for running large official
SafeTensors checkpoints on one 128 GB AMD Strix Halo system. It keeps the
non-routed model tier resident in ROCm memory and streams only selected MXFP4
routed experts from local NVMe. Kimi K3.1 Pro is the lane this README documents
throughout; MiMo V2.6 Flash is served by a second, separately built binary
([Running MiMo V2.6 Flash](#running-mimo-v26-flash)).

## Implemented subsystems

The current source includes:

- a fail-closed K3.1 configuration/profile loader for the pinned 96-shard
  checkpoint layout;
- token-major decode and layer-major prefill with 69 KDA layers and 24 Gated
  DSA layers;
- BF16 DSA indexer keys and sparse MLA state, F32 indexer scores, stable top-k
  selection, and a persistent index-key cache shared by decode and prefill;
- identity-window indexer/top-k skipping, dense MLA from the measured 768-row
  threshold, and one selected-row gather above the 2,048-key sparse window;
- state format v2, including occupied MLA and DSA index-key rows, with v1
  rejection;
- DSA startup/request counters and causal-state digests;
- native tokenization and text-only XTML chat/tool rendering;
- a one-slot OpenAI-compatible Chat Completions server with JSON and SSE;
- exact append-only causal-prefix reuse and opt-in durable checkpoints;
- an offline checkpoint inspector and deterministic multi-drive sidecar
  placement planner.

DSA decode/prefill integration and synthetic component correctness are
implemented. Official FP8 and MXFP4 index-key cache formats are **not**
implemented or qualified; the index-key cache is BF16. Full K3.1 MZG2 bundle
conversion and verification passed for every routed layer and expert, and the
verified bundle is a real-weight deployment source for the documented canaries.
BLAS-backed indexer scoring is implemented for large windows: BF16 GEMM plus
weighted-ReLU F32 reduction. At 8K the measured indexer path is 1.094 → 0.075 ms
(14.6×), with 2.235e-08 maximum score error. A real 8K retrieval gate passes.

## Runtime scope

- x86-64 Linux and ROCm only;
- tested primarily on 128 GB / 192 GB `gfx1151` boxes with ROCm 7.2 (with a
  secondary 32 GB / 24 GiB GTT native `gfx1103` handheld lane for `make nc5n`;
  see [docs/handheld-gfx1103.md](docs/handheld-gfx1103.md));
- the pinned official 96-shard Kimi K3.1 Pro checkpoint on the default lane, or
  the pinned `XiaomiMiMo/MiMo-V2.6-Flash-RL` checkpoint on the MiMo lane;
- Q8 static residency with dynamically allocated context; current K3.1
  natural-context evidence ends at 63,971 tokens and does not extend above 64K;
- greedy next-token inference;
- one large model process and one active request at a time.

## How K3.1 execution is structured

The pinned text model has 93 layers: one dense layer followed by 92 routed-MoE
layers. Every routed layer selects 16 of 896 experts. Attention comprises 69
KDA layers and 24 Gated DSA layers; DSA occurs at every fourth layer and at
layer 93.

```text
pinned moonshotai/Kimi-K3.1-Pro SafeTensors checkpoint
             |
             +-- static/model-control tier -> Q8/BF16 ROCm residency
             |     KDA, DSA/indexer, routers, shared experts, norms, head
             |
             `-- routed MXFP4 experts -> local NVMe
                    +-- raw SafeTensors path
                    +-- O_DIRECT + io_uring
                    `-- persistent per-layer decoded-expert cache
```

Each DSA layer applies key LayerNorm, computes indexer scores, selects at most
2,048 causal keys with deterministic tie handling, and performs sparse MLA over
the selected latent rows. The engine stores 128 BF16 index-key elements per
token per DSA layer alongside the 576-element BF16 MLA row. Derived top-k
indices are execution data, not checkpoint state.

See [Architecture](docs/architecture.md) for the graph and state contracts.

## Installation

### Requirements

The development host used for the synthetic ROCm gate has:

- x86-64 Linux with `io_uring` and `O_DIRECT` support;
- an AMD Radeon 8060S (`gfx1151`) with shared/device-addressable memory;
- ROCm with HIP, hipBLAS, and hipBLASLt development files;
- a C compiler, GNU Make, binutils, ICU, and Zstandard development files;
- Python 3 for the offline inspector and planner.

Other GPUs, ROCm versions, filesystems, and deployment sizes are unqualified.
Historical K3 memory ledgers must not be reused as K3.1 capacity evidence: the
BF16 DSA index-key cache adds state and workspace.

On Ubuntu, install the ordinary build dependencies after installing ROCm from
AMD's supported packages:

```sh
sudo apt install build-essential binutils libicu-dev libzstd-dev python3
```

### Clone and build

```sh
git clone https://github.com/outerreaches/moonshine.git
cd moonshine

/opt/rocm/bin/hipcc --version
rocminfo | grep gfx1151
make
```

`make` builds `libmoonshine.a`, `moonshine-chat`, and `moonshine-server`.
Building the binaries is not a full-model qualification.

## Download and inspect the pinned model

Weights are not included. They remain governed by the license published with
the [official K3.1 Pro release](https://huggingface.co/moonshotai/Kimi-K3.1-Pro).
Download the exact revision. If `hf` is not installed, use an isolated
environment first:

```sh
python3 -m venv .venv-hf
.venv-hf/bin/python -m pip install huggingface_hub
. .venv-hf/bin/activate
```

```sh
hf download moonshotai/Kimi-K3.1-Pro \
  --revision 6d0a0202956796543364d666ab19c6ad1a494ee1 \
  --local-dir /path/to/moonshotai__Kimi-K3.1-Pro
```

The inspector expects all 96 official SafeTensors shards, their index, and the
pinned configuration. Metadata inspection reads JSON and shard headers without
loading tensor payloads:

```sh
python3 tools/k31_checkpoint.py \
  /path/to/moonshotai__Kimi-K3.1-Pro \
  > /path/to/private/k31-source-manifest.json
```

To hash every input file as well, add `--verify-sha256`. That option streams the
whole checkpoint and is an offline integrity operation, not an inference test.
The full pinned-source MZG2 conversion and verification have run successfully.
To reproduce the standalone bundle build and its independent verification:

```sh
export MOONSHINE_MODEL=/path/to/moonshotai__Kimi-K3.1-Pro
export MOONSHINE_BUNDLE=/path/to/private/Kimi-K3.1-Pro-Moonshine-MZG2

python3 tools/build_mzg2_bundle.py build \
  --model "$MOONSHINE_MODEL" --out "$MOONSHINE_BUNDLE"
python3 tools/build_mzg2_bundle.py verify \
  --bundle "$MOONSHINE_BUNDLE" --model "$MOONSHINE_MODEL"
```

The accepted conversion verified all 92 routed layers and 82,432 experts. Keep
the source revision and generated manifests bound together; historical K3
bundles and manifests are not substitutes.

## Verified synthetic gates

The exact gates run for this cutover are:

```sh
make -j4 test-cpu
make -j4 test
```

Results:

- `make -j4 test-cpu`: **PASS**, including synthetic K3.1 profile/checkpoint,
  placement, DSA memory, and CPU DSA oracle coverage;
- `make -j4 test`: **PASS** on Radeon 8060S `gfx1151`, including DSA GPU tests;
- the CPU DSA oracle also passed ASan/UBSan.

The DSA GPU coverage includes LayerNorm/scoring, top-k boundaries, ties,
negative-infinity padding, sparse attention, and decode/prefill equivalence.
The merged tree also contains the GLM component lane. Its phase-5d KDA test
needs `tests/fixtures/glm53_phase4_kda_v1.bin`, which is derived from official
GLM weights and intentionally not committed. Set `GLM53_OFFICIAL_ROOT` and run
`make test-glm53-phase4-official` to regenerate it before running the combined
`make test`; without that fixture, the GLM gate stops at fixture open and is not
a K3.1 result.

These are model-free synthetic gates. They do not establish that a complete
checkpoint loads or generates correct text.

## Running Amazon Ergo

Moonshine supports **`Amazon-FMR/Ergo`** (1.1T total / 55B active MoE, 64 layers:
1 dense + 63 routed MoE with 256 MXFP4 experts top-8, 48 local SWA-512 GPT-J RoPE
layers + 16 global NoPE layers, FP32 residual stream with `ErgoResidual` gate) on
one AMD `gfx1151` host or across **two `gfx1151` hosts in Hybrid `TP=2 + EP=2` mode**
over dual USB4 / Ethernet links.

**It is not in the default build.** Build the Ergo binaries and run its portable
CPU test suite with:

```sh
make test-ergo-schema
make -j8 ergo
```

### Quick start (two-node Hybrid `TP=2 + EP=2`)

In `TP=2 + EP=2` mode, attention, shared experts, dense Layer 0, and LM head are
split 50/50 across both GPUs while Rank 1 holds a `19.38 GiB` static slice plus an
exclusive L2 RAM expert pool (`68 + 45 = 113/256` experts = `44.1%` of the 1.1T
model resident in RAM). By default all routed NVMe streaming stays on Rank 0's fast
SSD (zero Rank-1 NVMe reads); optionally, mirroring `expert-store-mzg2/` onto a
local NVMe on Rank 1 (`--mzg2-dir`) and/or a second local NVMe on either or both
hosts (`--mzg2-dir2 --mzg2-split-pct`) enables **2-drive** or **4-lane single-ring
striped NVMe streaming** with zero MZG2 re-encoding.

```sh
# 1. Build standalone bit-exact MZG2-Ergo bundle (508.99 GiB, saves 74 GiB)
python3 tools/ergo_build_bundle.py \
  --src /path/to/Amazon-FMR__Ergo-MXFP4 \
  --out /path/to/Amazon-FMR__Ergo-MZG2 --verify-gpu

# 2. Extract Rank 1's 19.38 GiB static slice and copy it to Rank 1
python3 tools/ergo_build_r1_static.py \
  --src /path/to/Amazon-FMR__Ergo-MZG2 \
  --dst /path/to/ergo-tp2-r1 --max-layers 64

# 3. On Rank 1: start the persistent follower
#    (Add --mzg2-dir for 2-drive, and --mzg2-dir2 --mzg2-split-pct 64 for 4-lane)
./tools/ergo_tp_follower \
  --r1-dir /path/to/ergo-tp2-r1 \
  --bind0 <R1_IP0>:51810 --bind1 <R1_IP1>:51811 \
  --max-layers 64 --context 65536 --chunk 2048 \
  --r1-slots-per-layer 45 --static-q8

# 4. On Rank 0: start the supervised OpenAI-compatible HTTP/SSE server
#    (Add --mzg2-dir2 /path/to/mirror --mzg2-split-pct 62 for 2-drive local striping)
python3 tools/ergo_supervise.py --port 8080 --startup-seconds 240 --max-swap-mib 1 -- \
  ./tools/ergo_server --host 0.0.0.0 --port 8080 \
  --root /path/to/Amazon-FMR__Ergo-MZG2 \
  --context 65536 --cache-slots 68 --cache-half-life 16 --chunk 2048 \
  --static-q8 --prompt-lookup 5 \
  --prefix-dir /path/to/ergo-prefix-cache --prefix-entries 16 \
  --tp-peer0 <R1_IP0>:51810 --tp-peer1 <R1_IP1>:51811 \
  --api-key "$MOONSHINE_API_KEY"
```

Measured on 192 GB + 128 GB `gfx1151` hosts over dual USB4 (`VmSwap = 0.00 MiB` on
both hosts, 100% bit-exact identical output across all drive topologies):
- **1× NVMe:** `2.07 tok/s` plain decode (`87.1%` hit), `2.29–2.30 tok/s` with
  `--prompt-lookup 5`, `19.4 tok/s` sustained warm prefill, **24,780-token**
  needle-gate pass, paired canonical `ERGOKV1` disk KV prefix reuse, and verified
  `SIGKILL` supervisor recovery.
- **2× NVMe (`--mzg2-dir` on Rank 1):** `2.48–2.74 tok/s` plain decode (`91–93%`
  hit), `38.6 tok/s` warm prefill (`25.9 tok/s` cold).
- **4-Lane NVMe (`--mzg2-dir2` on both ranks):** **`2.86–3.08 tok/s`** plain decode
  (`91–93%` hit), **`2.90 tok/s`** with `--prompt-lookup 5`, **`42.2 tok/s`** warm
  prefill (`29.7 tok/s` cold).

See [docs/ergo.md](docs/ergo.md) for the complete single-node and `TP=2 + EP=2`
reproduction guide, memory budgeting, `systemd --user` templates, and qualification
commands.

## Running MiMo V2.6 Flash

A second engine in this tree: MiMo-V2.6-Flash-RL, 310B total / 15B active, 48
layers, 256 experts top-8. Shares K3's expert cache, MXFP4 kernels, SafeTensors
reader and prefix-bundle machinery; everything model-shaped is its own.

**It is not in the default build.**

```sh
make tools/mimo26_server
```

### Serve it

Production runs from an immutable release under a supervisor, not from the build
tree. The supervisor re-resolves `current/` on every start, verifies the release,
and checks the effective profile against `/health` after load:

```sh
python3 tools/mimo26_supervise.py \
    /srv/modelstore/models/XiaomiMiMo__MiMo-V2.6-Flash-RL \
    --release-root /srv/modelstore/private/moonshine-releases/mimo26 \
    --allowed-signers ~/.ssh/allowed_signers --require-signature \
    --port 8080 \
    --request-deadline-seconds 1800 \
    --kv-prefix-reuse on \
    --prefix-cache-dir /srv/modelstore/private/moonshine-prefix-checkpoints/mimo26-v2.6-flash \
    --prefix-cache-gib 24 --prefix-cache-entries 8 \
    --status-file /run/user/1000/mimo26-status.json
```

`--require-signature` makes an unsigned or tampered release a refusal to launch
(`release_unusable`) rather than a service started on something unattested. It needs
`--allowed-signers`, and both `current` and `previous` must be signed or a rollback
cannot start. See [RELEASING.md](RELEASING.md) for signing and for the proof that
this gate can actually refuse.

To run a build directly — for qualification or a bisect, not for production:

```sh
./tools/mimo26_server /srv/modelstore/models/XiaomiMiMo__MiMo-V2.6-Flash-RL \
    --host 127.0.0.1 --port 8080 \
    --slots 160 --context 131072 --prefill-chunk 128 \
    --expert-lookahead on --expert-major on --retain-experts on \
    --kv-prefix-reuse on --request-deadline-seconds 1800
```

The API is OpenAI chat-completions on `/v1/chat/completions`, plus `/health`.
Decoding is **greedy only**: `temperature` and `top_p` are *refused*, not ignored,
because a silently-ignored sampler would invalidate the kernel's bit-exactness
guarantees.

### Operational facts worth knowing before you run it

- **Defaults are a qualified pairing.** 160 expert slots at a 131,072 context needs
  ~108 GiB and clears an 8 GiB floor on an otherwise idle host. Stop other large
  model processes first; the startup guard refuses rather than half-loading.
- **Prefill slows with depth** — roughly 20 t/s shallow, ~9 t/s at 26K — so the
  request deadline, not memory, is what bounds a long prompt. At 1800 s the
  single-request ceiling is around 17.5K tokens.
- **A prompt too long for one deadline converges across retries.** The evaluated
  prefix is checkpointed, so retrying the same request resumes rather than
  restarting. The response says which of those applies.
- **A deadline reached before any token is generated returns HTTP 504**
  (`deadline_exceeded`), not a truncated 200 — the message names elapsed time,
  tokens evaluated and reused, and whether a retry can resume.
- **Context is qualified end to end to 26,026 tokens.** The 131,072 ceiling is
  covered only by synthetic attention bit-exactness and footprint arithmetic; a
  full-depth prefill is tens of hours.

## GLM 5.3 Flash status

**GLM 5.3 Flash cannot be served from this tree.** What is here is component-level:
24 sources (architecture, FP8 codec and oracle, expert plan and stream, manifest,
dense/KDA/MHC ops) with object-file build rules and phase-gated tests
(`make test-glm53-phase2` … `test-glm53-phase5d-kda`). There is no runner, server or
chat binary, and nothing GLM is in the default build.

The FP8 work that *is* qualified — strict manifest, exhaustive OCP E4M3FN oracle,
two-extent expert plan, fused GEMV, bounded BF16-dequant prefill floor — is
synthetic-qualified on gfx1151 and reusable; the checkpoint lives at
`/srv/modelstore/models/glm53-flash` (306 GB).

Active development is in a **separate worktree**,
`moonshine-glm53-20260831`, branch `glm53/native-fp8-foundation-20260831`, tag
`glm53-wip-20260921` (unmerged, never pushed). That lane carries 261 GLM files
against the 90 here, so the sources in this tree are an early subset and not a
current picture of it.

What that lane can already do, so this section is not read as less than it is: all
45 text layers execute natively in official FP8 on gfx1151, behind a single-slot
localhost HTTP adapter (`glm53_server.py` plus a `moonshine-glm53-worker` binary),
qualified at 128 prompt / 128 output tokens on the `context256` profile. It decodes
at roughly **0.44 evaluations/s** — about 2.3 s per token — and a 2,331-token
prefill measured 5,588 s, so context beyond a few hundred tokens is not currently
practical.

What has **not** started, as of 2026-09-22, is the final qualification campaign:
lifecycle (G1), deployment and canary (G4), the 24 h soak (G5) and the release
decision (G6) are written up and ready to execute but awaiting a GPU window, and
two of their harnesses are not yet written. Streaming, concurrency, contexts past
256, and independent quality are all open. GLM 5.3 Flash is therefore **out of
scope for this release** and is the subject of the next one.

## Optional features

### Function tools and reasoning

Chat Completions supports standard function declarations and `tool_choice`
values `auto`, `required`, `none`, or a specifically named function. Multiple
calls and matching tool results are supported. K3.1 thinking is preserved through
`reasoning_content`; public `reasoning_effort` accepts `low`, `high`, or `max`.
The internal renderer also accepts `medium` for format compatibility, but the
public K3.1 API rejects it.

Clients must replay the complete returned assistant message—including
`reasoning_content`, `content`, and `tool_calls`—to remain eligible for exact
causal-prefix reuse. See [Agentic API and tool use](docs/agentic-api.md).

### Structured output

`response_format` supports `json_object` and a bounded `json_schema` subset.
The schema path supports objects, arrays, strings, numbers, integers, booleans,
nulls, `properties`, `required`, `additionalProperties`, and `items`.
Unsupported vocabulary is rejected before inference. SSE reasoning remains live
while structured response content is buffered until validation succeeds.

### Causal-state checkpoints

Moonshine can export and import exact KDA, convolution, MLA, AttnRes, and token
position state. Files bind to the state format, configured context, model
layout, and static precision mode; imports validate size and CRC64 before
mutating device state.

```sh
make test-state-checkpoint \
  MOONSHINE_MODEL="$MOONSHINE_MODEL" \
  MOONSHINE_STATE_DIR=/tmp
```

The experimental opt-in server path can preserve bounded exact session
checkpoints:

```sh
./moonshine-server "$MOONSHINE_BUNDLE" \
  --prefix-checkpoint-root /private/moonshine-checkpoints \
  --prefix-checkpoint-entries 4 \
  --prefix-checkpoint-bytes 21474836480
```

The root is `0700`; state, metadata, and manifest files are `0600`. Admission
remains full-token and identity exact. Current K3.1 model-backed
displacement/restart response bytes, cached-token accounting, and causal-state
digests passed; the real state-v2 results are detailed below.

Historical K3 measurements recorded restored-prefix cost falling from an
inferred 63.008 s of evaluation to 0.958 s import (**65.77×**); total prompt wall
fell 95.174 → 33.124 s (**2.87×**, 65.20% lower). The mechanism passed its ≥5×
prefix-restoration gate. Those numbers are not K3.1 performance evidence.

Production activation of that historical K3 path remained blocked: a live canary
proved exact displacement and restart recovery, but an immediate completion POST
32 ms after response delivery received HTTP 503 while synchronous checkpoint
export held the one request slot for 2.097 seconds. Do not enable the experimental
checkpoint path for a no-retry agent client until the server can accept one
bounded next-turn request during terminal checkpoint export. Neither the
historical K3 result nor the current K3.1 state-v2 canary is production
qualification.

### Diagnostics and offline cache analysis

`--decode-diagnostics PREFIX` writes private cache snapshots, route traces, and
per-layer timing/I/O ledgers. `--router-logits-tap` adds raw router logits;
`--decode-state-digest` adds non-cryptographic state fingerprints for paired
runs. These are opt-in qualification tools and can contain workload-derived
information.

Captured routes can be replayed with `tools/analyze_decode_cache.py`, including
uniform LRU, capacity curves, fixed-total allocation, and scan-resistant policy
screens. `tools/analyze_anchor_recovery.py` bounds exact checkpoint recovery
from recorded common-prefix/anchor positions; it cannot infer semantic reuse.
See [Operational logging](docs/observability.md) and
[Offline decode-cache analysis](docs/offline-decode-cache-analysis.md).

### Residual R-Lens speculative expert prefetching (K3.1 & Ergo)

Moonshine includes opt-in, strictly bit-exact (`0.000000` output drift)
Residual R-Lens speculative NVMe prefetchers for Kimi K3.1 Pro
(`k3_rlens_math.{h,c}`, `k3_engine_rlens.inc`, `tests/test_k3_rlens.c`,
`tools/k3_rlens_bench.c`) and Amazon Ergo 1.1T (`ergo_worker_rlens.inc`,
`tools/ergo_rlens_bench.cu`, `tools/ergo_fit_r32.py`), inspired by the
linear-lens interpretability lineage —
[R-Lens](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers)
(Blank, Bhatia & Nanda, 2026), Anthropic's
[J-Lens](https://transformer-circuits.pub/2026/workspace/index.html)
(Gurnee et al., 2026), [RelP](https://arxiv.org/abs/2508.21258) (Rezaei Jafari
et al., 2025), Standard Logits'
[`stdlogits/neuron-lens`](https://github.com/stdlogits/neuron-lens), Logit
Lens, and Tuned Lens. On K3.1, it uses a `330 KB` closed-form logit-space
calibration over the model's frozen routers, a double-buffered non-evicting
`io_uring` staging ring (`70.2 MiB` at `QD=2`), and zero-bubble NVMe tail
backfill (`fire_at_inflight=1`) to overlap next-layer expert reads with
attention and GPU tails while leaving LRU residency, MZG2 integrity checks,
and outputs bit-identical.

```sh
make tests/test_k3_rlens && ./tests/test_k3_rlens
make tools/k3_rlens_bench
./tools/k3_rlens_bench --model "$MOONSHINE_BUNDLE" --calibrate ./k3_rlens_r0.bin --slots 54 --tokens 64

MOONSHINE_RLENS_PREFETCH=r0_d1 MOONSHINE_RLENS_CALIB=./k3_rlens_r0.bin \
  ./moonshine-server "$MOONSHINE_BUNDLE" --host 127.0.0.1 --port 8080 --api-key "$MOONSHINE_API_KEY"
```

On 192 GiB `gfx1151` (`1×` Gen4 NVMe, `VmSwap=0`), controlled live validations
delivered:
- **Kimi K3.1 Pro (`slots=54/L` / `30/L` / Two-Node `EP=2`):** On `192 GiB`
  (`54/L`, pure LRU), **`+10.57%`** (`1.014×`, default `τ=0.02`) and
  **`+13.28%`** (`1.046×`, opt `τ=0.00`) across 4 unseen sessions (`21/21`
  9-way exact; alongside `+9.98% / +12.95%` over `512t` and `+9.82% / +11.69%`
  at `4.9K`). Stacking opt-in Per-Layer Decayed-LFU
  (`MOONSHINE_K3_CACHE_DLFU_HL=6`) reaches **`+14.88%`** (`0.963×` **net** SSD
  reads vs LRU `OFF`) / **`+18.48%`** (`1.006×`, up to `0.668 t/s`) on
  `192 GiB` (`54/L`), and **`+16.88%`** (`0.529 t/s`, `0.941×` net reads) /
  **`+19.69%`** (`0.541 t/s`, up to `0.560 t/s`, `0.965×` net reads) on
  `128 GiB` (`30/L`). On **Two-Node `EP=2`** (`72/L` L1 + `6,611` L2 =
  `216.3 GiB`, `2×` NVMe), Residual R-Lens filters the combined L1+L2 pool and
  delivers **`+5.06%`** (`qd=1`, `1.011×`), **`+6.57%`** (`1.209 t/s`, `1.023×`,
  `τ=0.02`), and **`+9.18%`** (`1.239 t/s`, peak `1.272 t/s`, `τ=0.00`; `+7.0% /
  +9.4%` on prefill-warmed `moonshine-chat`, SHA-256 identical).
- **Amazon Ergo 1.1T (`slots=58/L`, opt-in `MOONSHINE_ERGO_RLENS_MODE=r32` in
  `tools/ergo_server`):** **`+12.43%`** (`1.446 t/s`, `1.021×` reads, `τ=0.035`)
  and **`+16.45%`** (`1.498 t/s`, `1.069×` reads, `τ=0.00`, up to `1.535 t/s`)
  across 3 unseen sessions with zero-bubble `fire=1` tail backfill, pre-shared
  hint scheduling, and zero-syscall `k3_io_uring_peek()` (`maxL = 0.000000`,
  `kv/step3=OK`; strict `Pref-50%` delivers `+10.13%` at `1.018×` reads).

See [Residual R-Lens prefetching](docs/rlens-prefetch.md) and
[Provenance](docs/provenance.md).

### Diagnostic KDA prefill backend

`--range-backend kda-blas` selects the bounded KDA dequantize-plus-hipBLAS range
path. It improves the measured KDA component but changes BF16 reduction order,
selected values, and causal-state hashes. It remains diagnostic rather than the
production default.

### Official OpenAI SDK fixture

The SDK fixture is isolated from Moonshine's native runtime dependencies. The
official Python SDK fixture **passed** with `openai 2.52.0`. To reproduce it in
an isolated environment:

```sh
python3 -m venv .venv-sdk
.venv-sdk/bin/python -m pip install -r tests/requirements-sdk.txt
make test-openai-sdk PYTHON=.venv-sdk/bin/python
```

This fixture establishes SDK protocol compatibility; live quality and production
qualification remain separate.

## Server and API shape

The verified MZG2 bundle can be launched directly. The real 8K canary used a
loopback, one-slot server; that scope does not make this a production profile.

```sh
./moonshine-server "$MOONSHINE_BUNDLE" \
  --host 127.0.0.1 \
  --port 8080 \
  --api-key "$MOONSHINE_API_KEY"
```

Bundle startup reports `model_source=bundle` and selects its embedded MZG2
store. Do not set an external expert-store selector. The official SafeTensors
root remains the build/archive/rollback source, but is not read by the default
running service. Passing the official model root with an explicit external MZG2
selector remains available as a rollback and comparison profile.

The server exposes `GET /health`, `GET /v1/models`, and
`POST /v1/chat/completions`. It has one inference slot. Set `MOONSHINE_API_KEY`
or pass `--api-key` to require bearer authentication. Moonshine refuses a
non-loopback bind without a key; for example, use `--host 0.0.0.0` together with
`--api-key "$MOONSHINE_API_KEY"` only when remote access is intended.

```sh
curl --max-time 0 http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $MOONSHINE_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "model": "moonshotai/Kimi-K3.1-Pro",
    "messages": [{"role": "user", "content": "Say hello."}],
    "reasoning_effort": "high",
    "max_completion_tokens": 32,
    "stream": false
  }'
```

Only `moonshotai/Kimi-K3.1-Pro` is accepted as the request model. Function
tools, preserved `reasoning_content`, bounded structured output, and exact
prefix reuse are described in [Agentic API and tool use](docs/agentic-api.md).
These API parser/codec paths have synthetic coverage. Real K3.1 tool calling,
tool-result continuation, structured JSON, and medium/image/old-model HTTP 400
rejection also passed in the Beelink canary. They are canary results, not
production-quality or multi-client qualification.

## State and cache behavior

State format v2 serializes KDA recurrence/convolution state, occupied MLA rows,
occupied DSA index-key rows, AttnRes state, and token position. Imports validate
format, model/static identity, lengths, and checksums before mutation; v1 files
are rejected. Derived packed keys, top-k indices, and routed-expert cache/LRU
contents are excluded.

The DSA index-key cache is persistent for the engine lifetime and is shared by
decode and prefill. It uses BF16 elements, not the official FP8/MXFP4 cache
formats. State and server diagnostics expose separate DSA index-cache digests
and indexer/top-k/selected-row counters.

## Offline placement planning

`tools/moonshine_placement.py` assigns whole sidecar layer files to explicit
drive profiles using deterministic, capacity-safe weighted placement. It reads
only the supplied JSON profile and writes only the requested manifest:

```sh
python3 tools/moonshine_placement.py /path/to/profile.json \
  --output /path/to/private/placement.json
```

Synthetic planner fixtures pass. This does not qualify a K3.1 MZG2 store or a
multi-drive deployment.

## Real 8K Beelink canary

The full K3.1 MZG2 bundle passed all 92-layer/82,432-expert verification and
loaded on Beelink in 102.243 seconds at 8K context. Health/model discovery and
real generation passed: 20 tokens decoded at 0.489 tok/s, response `hello`, and
normal stop. A preserved-thinking follow-up reused 114 cached tokens and also
completed normally. A longer 128-token sustained decode completed at
0.501 tok/s with coherent output and the expected `length` stop at the cap.

Live tool calling, tool-result continuation, and structured JSON also passed.
Public medium/image/old-model rejection returned HTTP 400. Real state-v2
checkpoints survived a process restart and reused 161 tokens on the continuation.
Checkpoint displacement/restart and header/stale-model/payload/truncation rejection
passed. These are real-weight canary results, not synthetic fixtures, but they
are not production performance, quality, or soak evidence.

## Natural-context evidence through 64K

The natural-text retrieval gates are distinct from both synthetic component
tests and the short real canary. Every listed prompt returned the exact answer
`saffron|7319|Nivens`:

| prompt tokens | prefill | 17-token decode |
|---:|---:|---:|
| 15,993 | 6.545 tok/s | 0.478 tok/s |
| 31,999 | 5.438 tok/s | 0.462 tok/s |
| 63,971 | 4.397 tok/s | 0.454 tok/s |

Reproduce the three gates independently with the pinned model or matching
verified bundle:

```sh
make test-long-context-retrieval \
  MOONSHINE_MODEL="$MOONSHINE_MODEL" MOONSHINE_RETRIEVAL_TARGET=16000
make test-long-context-retrieval \
  MOONSHINE_MODEL="$MOONSHINE_MODEL" MOONSHINE_RETRIEVAL_TARGET=32000
make test-long-context-retrieval \
  MOONSHINE_MODEL="$MOONSHINE_MODEL" MOONSHINE_RETRIEVAL_TARGET=64000
```

The 63,971-token run loaded in 93.976 seconds, prefilled in 14,547.439 seconds,
and decoded 17 tokens in 37.485 seconds. Its reported prefill phases were:

| phase | seconds |
|---|---:|
| KDA | 2,585.803 |
| DSA | 8,101.056 |
| expert stream | 3,463.059 |
| MoE tail | 248.327 |

These timings describe the measured 64K natural-context run only. They do not
qualify contexts above 64K, continuous 64K-token output, or production service.

## DSA performance and reproduction

The implemented DSA path uses a BF16 index cache, skips indexer/top-k work in
the identity window, switches to dense MLA at the measured 768-row threshold,
and gathers selected rows once above 2,048 keys. At real 8K shapes, the measured
sparse-to-dense attention comparison improved from 4.930 to 0.126 ms per layer.
The short real 128-token canary ran at 0.501 tok/s. Named DSA steps retain
specific failure diagnostics.

```sh
make bench-k31-dsa
```

This benchmark measures DSA kernels, not end-to-end throughput. BLAS-backed
indexer scoring improves 1.094 → 0.075 ms at 8K; the real 8K retrieval gate
passed, but no matched end-to-end speedup is claimed.

The experimental KDA BLAS backend passed the same 8K retrieval and reduced total
prefill 1,068.850 → 809.570 seconds. It remains opt-in pending numerical/state
qualification; use `MOONSHINE_RETRIEVAL_BACKEND=kda-blas` to reproduce it.

### Bit-exact K3.1 prefill scaling and two-node `EP=2` (decode + prefill)

Layer-major prefill streams the unique expert union once per layer, so throughput
scales strongly with prompt length as the bounded `<= 896`-expert/layer I/O cost
amortizes across more tokens. With persistent-register 3-barrier KDA sequence
scanning, strict-order Wave32 multi-wave MLA/DSA reductions, zero-allocation
batched DSA attention across all regimes (`<768` causal sparse, `768..2,048`
hybrid causal batch, `>2,048` strided-batched indexer + Wave32 0-barrier reduce
+ `DeviceSegmentedRadixSort` + constant-K gathered attention), async 8-slot
`io_uring` + mapped CSR route indexing, and `K3_TP_VERSION=2` wave-batched `EP=2`
prefill (`<= 8,192` tokens, `16,384`-row waves, `byte_row` wave balancing,
concurrent USB4 receive overlap, `> 32`-row WMMA slice parity, and fail-closed
cache-abort invalidation + link-desync recovery), live `gfx1151` sweeps
(`Q8`, `VmSwap = 0 kB`, 100% `EXACT_5/5` across all 5 causal state digests and
exact winning greedy BF16 logit bits) measure:

| Prompt tokens | Unique/L | Sparky `1× 9100 PRO` (`30/L`, ctx 8K) | Gorgon `1× 990 PRO` (`72/L`, perf, ctx 8K) | Two-Node `EP=2` (`68/L` or `64/L` + `6,482–6,582` L2) |
|---:|---:|---:|---:|---:|
| `128` | `425.0` | `85.73s` (`1.49 t/s`) | `85.81s` (`1.49 t/s`) | `45.61s` (`2.81 t/s`, `1.88×` vs 1-node) |
| `512` | `694.6` | `146.06s` (`3.51 t/s`) | `146.69s` (`3.49 t/s`) | `81.98s` (`6.25 t/s` natural prose) / `68.28s` (`7.50 t/s` synthetic) |
| `2,048` | `828.6` | `195.20s` (`10.49 t/s`, `+12.5%`) | `198.01s` (`10.34 t/s`, `+13.3%`) | `123.91s` (`16.53 t/s` natural prose, `1.60×` vs 1-node) / `114.08s` (`17.95 t/s` synthetic) |
| `4,096` | `866.2` | `234.60s` (`17.46 t/s`, `+18.9%`) | `240.27s` (`17.05 t/s`, `+19.7%`) | **`165.06s` (`24.82 t/s` natural 2×2 mean, `+2.40%` vs `169.02s` CTRL)** / `157.49s` (`26.01 t/s` synthetic) |
| `8,192` | `884.7` (nat) | — | — | **`239.41s` (`34.22 t/s` natural 2×2 mean, `+7.81%`, `-18.70s` vs `258.11s` CTRL: `mla 63.46→51.66s` `-18.6%`, `stream 128.93→122.04s` `-5.3%`, `waves 413→324`, `interaction -0.09s`, `64/L`, ctx 10K)** / `238.29s` (`34.38 t/s` synthetic) |

*Notes:* Natural-prose and synthetic token fixtures are kept separate above.
Pre-wave-batching `EP=2` fell back to single-node `1× NVMe` above `512` tokens
(so the `+80.1%` at 2K and `+71.1%` at 4K vs prior `EP=2` reflect restoring
distributed `EP=2` execution above 512 tokens; vs optimized single-node Gorgon
the two-node speedup is `1.60×` at 2K and `1.46×` at 4K). Prefill parity
compares all 5 causal state digests and the winning greedy token/logit bits;
decode parity in `k3_rlens_bench` additionally hashes the full `163,840`-element
BF16 logit vector at every step (`l_cnt == n_tokens`). Build and run the 6-case
live `EP=2` fault & recovery regression suite (including `pthread_create`
`EAGAIN` synchronous fallback desync and success paths) via
`make tests/test_k3_ep2_recovery`.

#### Two-node `EP=2` real-prefill decode & parallel Rank-0 + Rank-1 Residual R-Lens

With `K3_TP_CAP_R1_PREFETCH` and `K3_TP_CAP_STATS` enabled (`24`-byte zero-reply
`K3_TP_CMD_MOE_PREFETCH` into a disjoint 2-bank `pf_ring` on Rank 1, exact
per-arm follower delta snapshots via `K3_TP_CMD_STATS` with `0`-byte physical
read reconciliation against `io_uring` CQE completions, `MOONSHINE_RLENS_R1_QD=1|2`,
and Global DLFU half-life `MOONSHINE_EP_DLFU_HL=16`), live real-prefill `EP=2`
decode on Gorgon (`68/L` = `6,256` L1) + Sparky (`6,582` L2, `128` decode
tokens/request, `VmSwap = 0 kB`, 100% `EXACT PASS` across greedy tokens, all 5
causal state digests, ordered route IDs, weights, and full `163,840` BF16 logit
digests at all `128/128` steps) measures:

- **10-request fresh balanced cold confirmation (`5` cyclic + `5` reverse orders across code, tools/JSON, prose, math, multilingual, and 1.6K-tok RFC; `1,280` dec tok/arm, `50/50` arms `EXACT PASS`):**
  - `OFF`: `1.1392 t/s` (`mean 877.8 ms`, `p95 1050.8 ms`, `ttft 63.75s`, `req 176.11s`, `hit 71.83%`, `skew 1.25×`)
  - `1+0 τ=0.02`: `1.1950 t/s` (`+4.90%`, `+5.244s` saved, `95% CI [+5.107, +5.380]`, `amp_self = 1.0132×`, `amp_vs_off = 1.0165×`, `max 1.0188×`, `10/10 <= 1.02×`, `skew 1.56×`)
  - **`1+1 τ=0.03` (default strict `<= 1.02×` `EP=2` policy):** **`1.2070 t/s`** (**`+5.95%`**, `+6.308s` saved vs `OFF` `[+5.990, +6.627]`; **`+1.065s` over `1+0 τ=0.02`, `95% CI [+0.844, +1.285]`, 10/10 positive**; `amp_self = 1.0115×`, **`amp_vs_off = 1.0127×`**, **`max 1.0139×`**, **`10/10 <= 1.02×`**, `skew 1.37×`; ready at first check `r0: 43,031/43,032` [`1` wait], `r1: 18,612/18,618` [`6` waits, `0.01s` total])
  - `2+0 τ=0.02`: `1.2126 t/s` (`+6.44%`, `+6.796s` saved, `amp_self = 1.0224×`, `amp_vs_off = 1.0281×`, `max 1.0331×`, `skew 1.75×`, `r0` waits `19,737`, extra admissions `+2,986`)
  - **`1+1 τ=0.02` (equal-`QD=2` placement winner):** **`1.2254 t/s`** (**`+7.57%`**, `+7.903s` saved vs `OFF` `[+7.615, +8.191]`; **`+1.108s` over `2+0 τ=0.02`, `95% CI [+0.992, +1.223]`, 10/10 positive**; `amp_self = 1.0223×`, `amp_vs_off = 1.0236×`, `max 1.0263×`, `skew 1.38×`; ready at first check `r0: 52,125/52,126` [`1` wait], `r1: 25,820/25,828` [`8` waits, `0.01s` total]; extra admissions `+665`, `-78%` vs `2+0`)
- **5-request retained-cache 5×5 Latin-square confirmation (`primer 0`, `25/25` arms `EXACT PASS`):** replicates cold results (`OFF`: `1.1359 t/s`; **`1+1 τ=0.03`**: **`1.2040 t/s`**, `+6.00%`, `amp_vs_off = 1.0129×`, `max 1.0141×`, `5/5 <= 1.02×`, **`+1.252s` `[+1.071, +1.433]` over `1+0 τ=0.02`**; **`1+1 τ=0.02`**: **`1.2225 t/s`**, `+7.63%`, `amp_vs_off = 1.0242×`, **`+1.224s` `[+0.974, +1.474]` over `2+0 τ=0.02`**).
- **Long-context sparse-decode qualification (`2,048`-boundary crossing, linked Turn-2 stress continuations, unrelated `512`-tok natural primer, `4,096` linked, and `8,192` cold; `slots=64/L`, `ctx=10240`, `512` timed thinking-channel steps/turn, rotated arm orders, `18/18` arm-turns `EXACT PASS` across all 8 64-bit state/route/weight/logit digests, `0`-byte follower telemetry drift, `VmSwap = 0 kB`):**
  - Pooled across all 6 turns (`3,072` timed tokens/arm across 4 sessions; averaging per session first gives `26.11s/turn` saved vs `OFF` and `5.38s/turn` vs `1+0 τ=0.02`, `-4.50%` prefill+decode wall time, `-3.09%` at `8K`): `OFF` `1.1008 t/s` (`2,790.69s`, `skew 1.23×`) vs **`1+1 τ=0.03` `1.1672 t/s` (`+6.03%`**, `+158.76s` decode saved, `dp95 = -88.7 ms` [`-98.8` to `-74.3 ms`], **`amp_vs_off = 1.0152×`**, **`max 1.0164×`**, **`6/6 <= 1.02×`**, `skew 1.34×`, `r0` `90.5%` / `100.0%` rdy1, `r1` `88.2%` / `99.92%` rdy1, `0.070s` total `r1` wait).
  - By contrast, the former Rank-0-only strict reference (`1+0 τ=0.02`) reached `+4.73%` (`1.1528 t/s`) and **breached `1.02×` on `6/6` long-context turns (passed `0/6`)** (`1.0201×–1.0248×`, pooled `1.0217×`).
- **Paired real chat-session qualification (`tools/k3_chat_qual` via `k3_chat_session`, 3 independent 2-turn scenarios = 6 turns, alternating arm order, `slots=64/L`, `ctx=10240`, `VmSwap = 0 kB`, `0`-byte follower drift):** covers thinking-disabled visible answers (`end_of_message`), thinking-enabled natural completion through `</think><response>` (`end_of_message`), and deliberate length-limited thinking (`finish=length`, `13`-token forced XTML closing trailer, empty visible response recorded explicitly) with canonical Turn-2 `reuse_prefix` verification (`canon=1`, exact `100%` retained-token reuse on all 3 Turn-2 follow-ups).
  - Instrumented parity (`--mode parity`, `12/12` arm-turns): **6/6 `EXACT PASS`** (identical retained tokens, text, finish reason, trailers, 5 state digests, ordered route/weight/logit hashes), **`6/6 <= 1.02×`** (`1.0127×–1.0143×`).
  - Separate uninstrumented serving timing (`--mode timing`, no per-step logit copy/hash or state digest; `759` generated + forced trailer tokens/arm): **`1.1756 t/s` vs `1.1023 t/s` (`+6.65%` decode, `+42.91s` saved; `-4.71%` total wall time, `+42.00s` saved)**, cutting time to first visible answer by **`-2.18s` to `-5.83s`** across all 3 thinking turns.
  - **Live 4-phase capability-loss reconnect (`--mode cap_loss`, follower `--r1-prefetch-pattern 1010`, `MOONSHINE_RLENS_PREFETCH` unset after startup):** verified `capable (1+1 τ=0.03) → incapable (OFF) → restored capable (1+1 τ=0.03, identical 7,192/7,855 R0 & 3,327/3,725 R1 counts) → incapable (OFF)`, preserving saved requested mode `"r0_d1"` across all 4 phases with exact parity (`state5=1`, `0 B` drift, `1.0132×`, `swap=0kB`).
- **Completed long-context (`4K` & `8K`) 3-arm chat comparison (`--mode long_chat`, 6 completely disjoint natural technical documents — 3 at `4,096` tok, 3 at `8,192` tok — rotating through all 6 permutations of `{OFF, 1+1_r0first, 1+1_r1first}`, `36/36` arm-turns `EXACT PASS` across all 8 64-bit digests, `36/36 <= 1.02×`, `100%` Turn-2 `reuse_prefix` on `18/18` follow-ups, `0 B` drift, `VmSwap = 0 kB`; `11/12` natural `end_of_message`, `1/12` `s3` T1 `length` `trail=3` with `1,569 B` visible):**
  - Pooled across all 6 disjoint sessions (`3,345` generated + forced trailer tokens/arm):
    - `OFF`: `1.0739 t/s` (`4,474.00s` total elapsed, `skew 1.22×`).
    - **`1+1 τ=0.03` (R0-first, default):** **`1.1420 t/s` (`+6.34%` decode, `+185.61s`; `-4.10%` total elapsed, `+183.39s` saved; `amp=1.0151×`, `max 1.0165×`, `12/12 <= 1.02×`, `r0=1.0558×`, `r1=0.9654×`, `skew 1.33×`)** — faster on pure decode on **6/6** sessions (`+0.928s/session`, `95% CI [+0.174, +1.682]`).
    - **`1+1 τ=0.03` (`MOONSHINE_RLENS_R1_FIRST=1`, read-balance option):** **`1.1398 t/s` (`+6.13%` decode, `+180.04s`; `-4.06%` total elapsed, `+181.76s` saved; `amp=1.0110×`, `max 1.0138×`, `12/12 <= 1.02×`, `r0=0.9672×`, `r1=1.0643×`, `skew 1.11×`, `-2,870` fewer cache admissions than `OFF`)** — **faster on Turn-2 retained-cache prefill on 6/6 sessions (`-0.657s/session`, `95% CI [-0.717, -0.598]`)** and slightly faster start-to-first-visible (`+53.25s` vs `+50.91s`), leaving total elapsed time statistically tied (`+0.271s/session`, `95% CI [-0.524, +1.066]`, `3/6` each). A 50/50 session mix averages `1.0130×` combined (`1.0115×` R0, `1.0149×` R1).
- **Clean `τ=0.03` placement isolation (`1,920@45k`, `512` tok, fixed `slots=64/L`, `dlfu=16`, 128-step cumulative deltas, `6/6 EXACT PASS`):** holding `τ=0.03` and `QD=2` constant (`amp_self = 1.0125×` across all three), `2+0` breaches `1.02×` (`1.0225×`, `+2,444` admissions, `6,401` R0 waits, `+5.12%`), **`1+1` (R0-first, default)** delivers `+6.16%` (`1.0150×`, `+610` admissions, `1.32×` skew), and **`1+1` (`r1first=1`)** cuts Rank-0 reads below `OFF` (`0.9693×`), drops skew to `1.10×`, and reduces admissions below `OFF` (`-323` admits, `1.0111×`, `+6.00%`). Across all **40** short, long-context, real-chat, placement-isolation, and 4K/8K completed-chat cases, **`1+1 τ=0.03` (R0-first) passes `40/40 <= 1.02×`** (worst `1.0165×`; `R1-first` passes `13/13`, worst `1.0138×`).
- **Opt-in higher-traffic 3-prompt screen (`prompts 1,2,3`, `hl=16.0`):** `2+2 τ=0.02` reaches `1.2554 t/s` (`+9.14%`, `amp_vs_off = 1.0329×`), and opt-in peak `2+2 τ=0.00` reaches `1.3447 t/s` pooled (`+16.90%`, peak `1.4053 t/s` on Go WAL, `amp_vs_off = 1.3049×`).

Runtime tuning knobs (all default-safe and bit-exact): `MOONSHINE_DSA_BATCH=1|0`
(default `1`), `MOONSHINE_EP_SPLIT_MODE=byte_row|legacy` (default `byte_row`),
`MOONSHINE_EP_DLFU_HL=<float>` (default `16.0`), and `MOONSHINE_RLENS_PREFETCH=r0_d1`
(auto-selects `qd=1, r1_qd=1, tau=0.03, fire=1` when `EP=2` negotiates
`K3_TP_CAP_R1_PREFETCH`; for automatic fail-safe `OFF` on unsupported peers or
capability-loss reconnect, leave `MOONSHINE_RLENS_QD` and `MOONSHINE_RLENS_R1_QD`
unset and supply `MOONSHINE_RLENS_CALIB=<path>`, checking `[k3-rlens] effective:`
startup/reconnect logs; override with `MOONSHINE_RLENS_QD`,
`MOONSHINE_RLENS_R1_QD`, `MOONSHINE_RLENS_TAU`, `MOONSHINE_RLENS_TAU_KDA`,
`MOONSHINE_RLENS_TAU_DSA`, and `MOONSHINE_RLENS_R1_FIRST=1`).

## Remaining qualification gates

1. Qualify and measure any context above 64K independently, including memory,
   correctness, and natural-context behavior; 63,971 tokens is the current
   natural-text boundary.
2. Run a production soak with the exact candidate, workload, context/output
   profile, and checkpoint configuration before any production claim.
3. Qualify sustained long-output generation and broader performance separately;
   neither the 128-token canary nor the 17-token long-context decodes establish
   those limits.
4. Require fresh exact-output/state and comparative timing evidence before
   promoting future performance work, including BLAS-backed indexer scoring.

## Additional qualification fixtures

### Two environment variables the deeper gates need

- **`MOONSHINE_EVIDENCE_ROOT`** — the gates in `tests/run_mimo26_*.py` compare
  against artifacts from earlier qualification runs (prior reports, pinned worker
  builds, recorded routes), which are kept outside this repository. Point this at
  that tree; unset, each one refuses with an instruction rather than a stray
  `FileNotFoundError`.
- **`GLM53_OFFICIAL_ROOT`** — required by every `test-glm53-*-official` target.
  It also regenerates the Phase-4 goldens, which are derived from official
  weights and so are not committed; see
  [docs/glm53-phase4-goldens.md](docs/glm53-phase4-goldens.md).

## Historical K3 records

The `qualification-*.md` documents and 0.1.0/0.2.0 changelog entries record the
earlier pinned Kimi K3 implementation. They are preserved as history, including
their former context, SDK, MZG2, and performance claims. They are not evidence
for K3.1 Pro. Everything in the subsections below is likewise historical K3
reproduction material, not a current K3.1 profile or acceptance target.

### Historical K3 bundle construction

```sh
./tools/build_mzg2_bundle.py build \
  --model /path/to/moonshotai__Kimi-K3 \
  --reuse-mzg2 /path/to/expert-store-mzg2 \
  --out /path/to/Kimi-K3-Moonshine-MZG2
```

The reuse path creates hard links and therefore requires one filesystem. The
builder validates the pinned source manifest, writes through resumable partial
state, verifies static tensors and MZG2 sidecars, copies tokenizer/config/license
files, and atomically publishes only a complete bundle. The final public bundle
will be Moonshine-only; it will not be directly loadable by Transformers,
vLLM, or SGLang.

### Historical K3 measured checkpoint

Results below are engineering fixtures on an AMD Ryzen AI Max+ 395 / Radeon
8060S (`gfx1151`), Ubuntu 24.04, Linux 7.0, ROCm 7.2, and a Samsung 990 PRO.
They are not cross-project benchmark claims or K3.1 evidence.

| workload | result |
|---|---:|
| K3 MZG2 startup, 128K/30 | ~43 s |
| Raw engine-hello prompt mean | 65.5965 s |
| MZG2 engine-hello prompt mean | 57.7645 s (**11.94% lower**) |
| Raw engine-hello decode mean | 40.6795 s |
| MZG2 engine-hello decode mean | 34.4120 s (**15.41% lower**) |
| Selected prefill, 512 positions | 4.145 tok/s |
| Selected prefill, 8,192 positions | 8.126 tok/s |
| Selected prefill, 32,768 positions | 7.462 tok/s |
| OpenAI JSON chat at 128K, prompt/decode | 0.438 / 0.498 tok/s |
| 128K runtime state | 4.150 GiB |
| 128K decoded expert cache, 30 slots/layer | 45.104 GiB |
| Long MZG2 agentic session cache hit rate | 35.31% |
| Causal-state export/import after two positions | 1.043 / 0.841 s |

Prefill rows are workload-dependent because Moonshine reads each layer's actual
expert union. Short suffixes can avoid most of the store; long natural-text
prompts often route densely. Full evidence and provenance are in the historical
qualification documents linked by the changelog.

### Historical K3 verification commands

The model-free checks used by that lane were:

```sh
make test-cpu
make test
```

For the locked full-engine fixture, stop other large inference processes,
confirm memory and swap state, then run:

```sh
free -h
pgrep -a -f 'llama|ds4|k3'

make test-engine-hello \
  MOONSHINE_MODEL=/path/to/moonshotai__Kimi-K3 \
  MOONSHINE_CONTEXT=131072
```

A passing historical run ends with `K3 hello: PASS` and reports startup, token
IDs, prompt/decode timing, selected values, and cache counters. Its 131,072-token
configuration is not a K3.1 context claim.

The historical prefill and long-context gates were:

```sh
make test-reduction-qualification \
  MOONSHINE_MODEL=/path/to/moonshotai__Kimi-K3

make test-prefill-2 \
  MOONSHINE_MODEL=/path/to/moonshotai__Kimi-K3

make test-prefill-scale \
  MOONSHINE_MODEL=/path/to/moonshotai__Kimi-K3 \
  MOONSHINE_PREFILL_TOKENS=512
```

Use the current K3.1 gates and explicit 64K evidence boundary above for the
0.3.0 candidate; do not substitute these historical commands or results.

## Documentation

- [Getting started](docs/getting-started.md) — download, bundle conversion,
  synthetic gates, real-context reproduction, and remaining qualification gates.
- [Architecture](docs/architecture.md) — K3.1 graph, DSA, residency, and state
  v2 contracts.
- [Agentic API](docs/agentic-api.md) — current text-only API, reasoning values,
  tools, and structured output.
- [Deployment profiles](docs/deployment-profiles.md) — unqualified configuration
  examples and client reasoning maps.
- [Operational logging](docs/observability.md) — lifecycle, DSA counters, and
  diagnostics.
- [Provenance](docs/provenance.md) — source lineage and validation references.
- [Changelog](CHANGELOG.md) and [release qualification](RELEASING.md).

## License and security

Moonshine source is MIT licensed. Model weights are separate, are not
redistributed here, and remain subject to their upstream license. See
[LICENSE](LICENSE), [NOTICE](NOTICE), and [SECURITY.md](SECURITY.md).

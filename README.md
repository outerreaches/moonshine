# Moonshine

**Moonshine** is an independent, native C/HIP inference engine for running **95B–1.1T parameter sparse Mixture-of-Experts (MoE) models** on **AMD ROCm unified-memory APUs** — from **128–192 GB Strix Halo / Gorgon Halo** workstations (`gfx1151`) down to **32 GB handhelds** (`gfx1103`).

Instead of forcing every weight into VRAM, Moonshine keeps the dense static spine and KV cache resident in GPU-addressable memory while streaming active routed experts (MZG2 MXFP4, `HY41PACK` BF16, or `LING33PACK` FP8/MXFP4) and SSD Engram tables on demand from local NVMe (`O_DIRECT` + `io_uring`) — with zero swap (`VmSwap = 0`).

Built and maintained by [Alex Mazurovsky](https://alexmaz.com/) — [Outer Reaches](https://outerreaches.space/). Independent project; not affiliated with or endorsed by any upstream model creator.

> **Support boundary:** x86-64 Linux and AMD ROCm only (`gfx1151` 128–192 GB APUs primary; native `gfx1103` 32 GB / 24 GiB GTT handhelds secondary for Mistral 5 Nano). Other GPUs, operating systems, and ROCm versions are unqualified. Model weights are not included and remain governed by their upstream licenses.

---

## How it works

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Unified GPU Memory  (128–192 GB gfx1151  │  24 GiB GTT gfx1103)         │
│  • Resident static spine (Q8 / BF16): attention, routers, shared, head  │
│  • KV cache (FP16 / BF16 / compact NVFP4+MXFP4) + paged/parked slots    │
│  • Global-DLFU expert pool (decoded MXFP4 or resident/streamed HY41)    │
│  • Optional resident speculative drafter (DSpark / DFly2.1 / native MTP)│
└───────────────────────────────────▲─────────────────────────────────────┘
                                    │ async O_DIRECT + io_uring (miss-only)
┌───────────────────────────────────┴─────────────────────────────────────┐
│ Local NVMe Storage  (1–4× Gen4/Gen5 SSD)                                │
│  • MZG2 bit-exact rANS-compressed routed MXFP4 experts (GPU-decoded)    │
│  • On-demand layer-streamed vision encoder (--mmproj-stream, 0 B idle)  │
│  • Optional SSD Engram tables & NVMe-tiered parked KV session slots     │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Bit-exact MZG2 expert streaming:** Packs routed MXFP4 tensors into 4 KiB-aligned, GPU-decoded wave32 rANS blocks (~9–15% smaller than raw weights, single contiguous `O_DIRECT` read per miss, 100% GPU bit-exact verified).
- **Global-DLFU caching & bit-exact prefetch:** Decayed-LFU residency paired with Shortcut-MoE / Residual **R-Lens** cross-layer prefetch to overlap NVMe reads with compute at `0.000000` output drift.
- **Native speculative decoding:** Resident **DSpark 1214** (DeepSeek V4.1-Flash), **DSpark B=5** (Ling-3.3-Flash), **DFly2.1** (Tencent Hy4.1-Flash, KV-Share + Index-Share), and native **MTP** (`blk.52` / `blk.40` on Mistral 5) supporting greedy and mathematically lossless `T > 0` rejection sampling.
- **Multi-slot serving & preemption:** Cooperative chunk- and decode-boundary preemption, RAM/NVMe-tiered session parking (`hy41_server`, `ds41_server`), host-RAM LRU session caching (`ling33_server`), and continuous batched decode up to `B = 4` (`nc5f_server` / `nc5n_server`).
- **Zero-dependency native server:** Standalone C/C++/HIP OpenAI-compatible HTTP + SSE server (`/v1/chat/completions`, `/v1/models`, `/health`) with native tokenizers, thinking channels, tool calling, structured JSON, and streamed multimodal vision.

---

## Which model are you running?

Moonshine contains **nine model lanes at different maturities**. Each lane has its own build target and entry point — running plain `make` builds only the default Kimi K3.1 Pro binaries.

| Model | Size (Total / Active) | Build Target | Entry Point | Target Hardware | Key Capabilities | Guide |
|---|---|---|---|---|---|---|
| **Tencent Hy4.1-Flash** | `220B / 11.3B` *(incl. 63.4B SSD Engram)* | `make hy41` | `tools/hy41_server` | `128–192 GB` `gfx1151` | Official INT4, 100%-resident INT8 g128 (`156 GiB`), streamed lossless BF16, DFly2.1, SigLIP2 vision, 4-layer SSD Engram | [docs/hy41-flash.md](docs/hy41-flash.md) |
| **DeepSeek V4.1-Flash-1214** | `~475 GiB` native | `make ds41` | `tools/ds41_server` | `192 GB` `gfx1151` | `512K–1M` FP16/compact KV, 4 NVMe-tiered slots, DSpark + R-Lens, streamed vision | [Quick Start ↓](#deepseek-v41-flash-1214) |
| **inclusionAI Ling-3.3-Flash** | `560B / 25B` | `make ling33` | `tools/ling33_server` | `128–192 GB` `gfx1151` | Lossless native OCP FP8 & optional MXFP4 routed experts, 63× KDA + 9× MLA/CSA `1M` ctx, DSpark `B=5` (greedy + `T>0`), paired-1024 prefill, RAM LRU sessions, XML tool calling | [docs/ling33-flash.md](docs/ling33-flash.md) |
| **Mistral 5 Flash** | `422B / 24B` | `make nc5f` | `tools/nc5f_server` | `128–192 GB` `gfx1151` | `B=1..4` continuous batching, paged DSA KV, `blk.52` MTP, Pixtral vision | [docs/mistral5-flash.md](docs/mistral5-flash.md) |
| **Mistral 5 Nano** | `95B / 7B` | `make nc5n` | `tools/nc5n_server` | `32 GB` `gfx1103` handheld / `gfx1151` | `128K` context in `~22 GiB` GTT, `blk.40` MTP, streamed Pixtral vision | [docs/handheld-gfx1103.md](docs/handheld-gfx1103.md) |
| **Amazon Ergo** | `1.1T / 55B` | `make ergo` | `tools/ergo_server` | `192 GB` or `2× gfx1151` | Single-node & dual-USB4 `TP=2 + EP=2`, 1–4× striped NVMe, disk KV checkpoints | [docs/ergo.md](docs/ergo.md) |
| **Kimi K3.1 Pro** | `~1T` (93 layers) | `make` *(default)* | `moonshine-server` | `128–192 GB` `gfx1151` (`1–2× EP=2`) | Research preview (`0.3.0`), `64K` retrieval qualified, state v2, `EP=2` R-Lens | [docs/getting-started.md](docs/getting-started.md) |
| **MiMo V2.6 Flash** | `310B / 15B` | `make tools/mimo26_server` | `tools/mimo26_server` | `128 GB` `gfx1151` | Signed immutable releases, greedy bit-exact, `26K` E2E qualified | [Running MiMo ↓](#running-mimo-v26-flash) |
| **GLM 5.3 Flash** | Native FP8 components | component targets only | *(not servable here)* | `gfx1151` | Synthetic FP8/KDA components only; runtime in separate worktree | [Status ↓](#glm-53-flash-status) |

---

## Measured performance

All measurements below are real-weight runs on AMD ROCm Linux (`VmSwap = 0 KiB`), with exact host and configuration noted. They are engineering profiles of the stated workloads, not cross-engine synthetic peak claims.

| Model | Hardware & Profile | Prefill | Decode | Verified Parity & Scope |
|---|---|---:|---:|---|
| **Tencent Hy4.1-Flash** (`INT8` / `INT4` / `BF16`) | `192 GB` `gfx1151`, `DFly2.1 k=7`, 4-layer SSD Engram | **`370 t/s`** (`INT8`, 1K) · **`429 t/s`** (`INT4`, 1K) · `21.4 t/s` (`BF16`) | `10.1→27.3 t/s` (`INT8`) · `13.7→42.0 t/s` (`INT4`) · `5.9 t/s` (`BF16`) | `INT8` KLD `0.00506` (`12.3×` vs `INT4`); `5.19M` byte-exact DFly verify scores incl. SWA wrap |
| **DeepSeek V4.1-Flash-1214** | `192 GB` `gfx1151`, `512K FP16 KV`, `216` slots, DSpark + R-Lens | `206–296 t/s` (`10.7K–27.4K` cold) | `16–28 t/s` warm · `14.3 t/s` @ `512K` · `11.2 t/s` @ `1M` | `40/40` exact vs `llama.cpp`; `0` logit drift w/ DSpark+R-Lens; `1M` depth sweep |
| **inclusionAI Ling-3.3-Flash** (`FP8` / `MXFP4`) | `128 GB` `gfx1151`, `80` (`FP8`) / `136` (`MXFP4`) slots, DSpark `B=5` | `8.5–12.1 t/s` (`FP8`, paired `1024`) · **`25.0–28.9 t/s`** (`MXFP4`) | `0.87–1.86 t/s` (`FP8`) · **`3.4–8.2 t/s`** (`MXFP4`) | 72L FP8 `cos=0.999989` vs CPU oracle; `0.000000` rollback & byte-exact paired `1024`; live OpenAI SSE + RAM sessions + XML tools verified |
| **Mistral 5 Flash** (`422B-A24B`) | `192 GB` `gfx1151`, `Q8`, `352–360` slots, `MTP K=2` | `166–238 t/s` cold · `313–329 t/s` warm (`4K–12K`) | `15.4–16.4 t/s` (`B=1`) · **`29.4 t/s`** agg (`B=4`) | `0.000000` bit-exact continuous batch & sparse `>2K` DSA; E2E `12.5K` |
| **Mistral 5 Nano** (`95B-A7B`) | `32 GB` Legion Go S (`24 GiB` GTT `gfx1103`), `128K`, `151` slots, `MTP K=2` | `181–241 t/s` (`4K`) · `198 t/s` (`16K`) · `55.8 t/s` (`128K`) | `16.9–21.1 t/s` live SSE · `17.9 t/s` @ `128K` | `40/40` exact vs `llama.cpp`; text + streamed vision in `~22 GiB` GTT |
| **Amazon Ergo** (`1.1T-A55B`) | `192 + 128 GB` `gfx1151`, `TP=2 + EP=2`, dual USB4, `64K` | `19.4 t/s` (`1×` NVMe) → `42.2 t/s` (`4-lane` warm) | `2.07–2.30 t/s` (`1×`) → **`2.86–3.08 t/s`** (`4-lane`) | `24,780`-tok needle retrieval; bit-exact across 1–4× NVMe; `SIGKILL` recovery |
| **Kimi K3.1 Pro** | `128–192 GB` `gfx1151`, `1×` & `2× EP=2`, R-Lens + DLFU | `17.5 t/s` (`4K`, 1-node) · **`34.2 t/s`** (`8K`, `EP=2`) | `0.50–0.67 t/s` (1-node) · **`1.21–1.24 t/s`** (`EP=2`) | `63,971`-tok natural retrieval; `40/40` `EP=2` exact (`<= 1.02×` read amp) |

---

## Getting started

### Requirements

- **OS & storage:** x86-64 Linux with `io_uring` and `O_DIRECT` NVMe support (fast TLC Gen4/Gen5 NVMe strongly recommended).
- **GPU & ROCm:** AMD unified-memory APU (`gfx1151` tested on ROCm 7.2; native `gfx1103` ROCm / TheRock for 32 GB handhelds) with HIP, hipBLAS, and hipBLASLt development packages.
- **Host build dependencies:**

```sh
sudo apt install build-essential binutils libicu-dev libzstd-dev python3
```

### Clone, verify, and build

```sh
git clone https://github.com/outerreaches/moonshine.git
cd moonshine

# Run the portable CPU unit test suite (no GPU or weights required)
make -j$(nproc) test-cpu

# Build the model lane(s) you need:
make -j$(nproc) hy41   # Tencent Hy4.1-Flash      -> tools/hy41_server, tools/hy41_bench, tools/hy41_quantize_int8
make -j$(nproc) ds41   # DeepSeek V4.1-Flash-1214 -> tools/ds41_server, tools/ds41_bench
make -j$(nproc) ling33 # inclusionAI Ling-3.3-Flash -> tools/ling33_server, tools/ling33_bench, tools/ling33_dspark_pack, tools/ling33_fp8_to_mxfp4
make -j$(nproc) nc5f   # Mistral 5 Flash (422B)   -> tools/nc5f_server, tools/nc5f_bench
make -j$(nproc) nc5n   # Mistral 5 Nano  (95B)    -> tools/nc5n_server, tools/nc5n_bench
make -j$(nproc) ergo   # Amazon Ergo     (1.1T)   -> tools/ergo_server, tools/ergo_tp_follower
make -j$(nproc)        # Kimi K3.1 Pro  (default) -> moonshine-server, moonshine-chat
```

---

## Quick starts by model

### Tencent Hy4.1-Flash

Single-node `128–192 GB` `gfx1151` lane (`make hy41`): 42-layer hybrid MLA (12 sparse DSA/IndexPool + 30 SWA-512), 4-stream iHC residual, 41 routed LatentMoE layers (`512` experts, `top-16`), 4-layer `O_DIRECT` + `io_uring` SSD Engram (`0 B` GPU VRAM), built-in 5-layer **DFly2.1** KV/Index-Share speculative drafter (byte-exact `T=2..8` verify across all variants), and native 27-layer SigLIP2 vision (`--vision-on-demand` for `0 B` idle VRAM). Supports official `Hy4.1-flash-INT4` (`~88.5 GiB` resident, fits `128 GB` boxes), near-lossless `100%`-resident symmetric **INT8 group-128** (`156.2 GiB` on `192 GB`, `KLD = 0.00506`), and streamed lossless **BF16**. Full guide & benchmarks: [docs/hy41-flash.md](docs/hy41-flash.md).

```sh
# 1. Pack SafeTensors checkpoint (BF16 or official INT4) into a HY41PACK bundle
python3 tools/hy41_pack.py \
  --model-dir /path/to/Hy4.1-flash \
  --out-dir /srv/modelstore/hy41-flash-bf16-moonshine

# 2. Optional (192 GB recommended): quantize BF16 -> 100%-resident INT8-g128 (43.75 dB SQNR)
./tools/hy41_quantize_int8 \
  --in  /srv/modelstore/hy41-flash-bf16-moonshine \
  --out /srv/modelstore/hy41-flash-int8-moonshine \
  --threads $(nproc)

# 3. Serve 4x 131K multi-slot KV with DFly2.1 & on-demand SigLIP2 vision
./tools/hy41_server \
  --bundle /srv/modelstore/hy41-flash-int8-moonshine \
  --max-ctx 131072 --kv-slots 4 --chunk 1024 \
  --dfly-k 7 --dfly-conf 0.50 --vision-on-demand \
  --host 127.0.0.1 --port 8141
```

> `tools/hy41_server` does not currently enforce `--api-key`; keep `--host 127.0.0.1` or place behind an authenticating reverse proxy. Pass `--exact-attn` to switch from default FP16-WMMA FlashMLA prefill to exact FP32 attention.

### DeepSeek V4.1-Flash-1214

Native single-node `192 GB` `gfx1151` lane (`make ds41`): 40-layer `244 GiB` GPU-verified MZG2-DS41 expert store, `9.56 GiB` resident `Q8_0`/`BF16`/`F32` static spine, SSD-backed parallel Engram, `512K–1M` context (`--fp16-kv` or compact `NVFP4+MXFP4` KV at `890 B/tok`), resident `5.0 GiB` **DSpark 1214** speculative drafter, bit-exact **R-Lens** cross-layer prefetch, layer-streamed `deepseek41v` vision (`0 B` idle VRAM), `4` RAM/NVMe-tiered session slots, `2K+` decode boundary checkpoints, and cooperative chunk- & decode-boundary preemption with atomic quarantine drain.

```sh
# 1. Transcode & GPU-verify all 40 routed MoE layers to MZG2 (~244 GiB)
./tools/transcode_ds41_mzg2_layer \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0-00001-of-00002.gguf \
  --out-dir /path/to/ds41-moonshine/mzg2 --all --verify-gpu

# 2. Extract the 9.56 GiB static-only GGUF spine (cryptographically bound to Shard 1)
python3 tools/ds41_extract_static.py \
  --src /path/to/DeepSeek-V4.1-Flash-1214-MXFP4-Q8_0-00001-of-00002.gguf \
  --dst /path/to/ds41-moonshine/static/DeepSeek-V4.1-Flash-1214-Static-Q8_0.gguf

# 3. Serve at 512K FP16 KV with 4 NVMe-tiered slots, DSpark, R-Lens & streamed vision
./tools/ds41_server \
  --static-gguf /path/to/ds41-moonshine/static/DeepSeek-V4.1-Flash-1214-Static-Q8_0.gguf \
  --engram-gguf /path/to/ds41-moonshine/engram-shard2.gguf \
  --mzg2-dir /path/to/ds41-moonshine/mzg2 \
  --dspark-gguf /path/to/ds41-moonshine/dspark-1214.gguf \
  --mmproj /path/to/ds41-moonshine/mmproj-1214.gguf \
  --fp16-kv --slots 216 --ctx 524288 --prefill-chunk 1024 --yoco-tail-chunk 1408 \
  --kv-slots 4 --kv-park-dir /path/to/ds41-slots --kv-park-ram-mib 1024 \
  --max-queue 16 --host 127.0.0.1 --port 8080
```

> Omit `--fp16-kv` to use compact `NVFP4+MXFP4` KV (`890 B/tok`), or raise `--ctx 1048576` for `1M` context. Pass `--api-key "$MOONSHINE_API_KEY"` when binding beyond loopback.

### inclusionAI Ling-3.3-Flash

Native single-node `128–192 GB` `gfx1151` lane (`make ling33`): 72-layer 7:1 hybrid (`63×` KDA + `9×` absorbed MLA + CSA ratio-4 top-512), `4` dense + `68` routed MoE (`512` experts `top-8`, SwiGLU clamp on `L64..71`), native OCP `E4M3FN` block-`128×128` FP8 (`510.1 GiB`) with an optional MXFP4 routed tier (`270.9 GiB`), resident `3.71 GiB` MXFP4 **DSpark** `B = 5` drafter (greedy & lossless `T > 0` rejection sampling) with fused in-register KDA verify snapshots, coalesced transposed `rocPRIM` CSA selection (`T <= 1024`), 4-key grouped MLA attention, byte-exact paired-1024 expert reads, and standalone OpenAI HTTP/SSE server (`tools/ling33_server`) with constant-time Bearer auth, XML `<tool_call>` support, thinking channels, and host-RAM LRU session snapshots (`~277 MiB + 10.7 KiB/tok`, zero NVMe writes). Full guide & benchmarks: [docs/ling33-flash.md](docs/ling33-flash.md).

```sh
# 1. Pack native FP8 bundle + MXFP4 DSpark drafter
python3 tools/ling33_pack.py --model-dir /path/to/Ling-3.3-flash --out-dir /path/to/ling33-flash-fp8-moonshine
./tools/ling33_dspark_pack --in /path/to/Ling-3.3-flash-dspark/model.safetensors --out /path/to/dspark-mxfp4.ling33 --mxfp4 --threads $(nproc)

# 2. Serve OpenAI HTTP/SSE API on 128 GB gfx1151 (use MXFP4 bundle + --slots 136 for speed tier)
./tools/ling33_server \
  --bundle /path/to/ling33-flash-fp8-moonshine \
  --dspark /path/to/dspark-mxfp4.ling33 \
  --slots 80 --ctx 131072 --chunk 1024 \
  --session-slots 4 --session-ram-mib 2048 \
  --host 127.0.0.1 --port 8134
```

### Mistral 5 Flash & Nano

On a **128 GiB Strix Halo** system, see the [128 GiB Flash guide](docs/mistral5-flash.md#128-gib-flash-full-and-partial-mzg2):
with all 36 MZG2 layers (`173 GiB`), static-only GGUF compaction (`30.7 GiB`),
`--disk-embed`, 5-phase scratch sharing (`416 MiB` at `chunk=6144`), and
`220` slots/layer (`110.20 GiB` GTT, `VmSwap = 0`), a 4-request replay ran
**1.75× faster** (`214.86 → 122.55 s`) at **`150–281 t/s`** prefill and
**`14.2–15.8 t/s`** decode with bit-exact `stream_sha256` parity across text,
vision, boundary, and `B=2` concurrency.

- **Mistral 5 Flash (`422B / 24B`, `make nc5f`):** 36-layer MZG2-Flash store (`173 GiB`), resident `blk.52` native MTP (`K=2` greedy & lossless `T>0`), `256`-token paged DSA KV with host-RAM GDP parking, continuous batched decode (`--max-batch 4`), and native Pixtral vision. Full guide: [docs/mistral5-flash.md](docs/mistral5-flash.md).
- **Mistral 5 Nano (`95B / 7B`, `make nc5n`):** Compile-time Nano lane targeting both `gfx1151` APUs and **32 GB / 24 GiB GTT `gfx1103` handhelds** (Lenovo Legion Go S & compatible 780M devices) at `128K` context with `--disk-embed`, `--mtp-draft-q4`, and `0 B`-idle `--mmproj-stream` vision. Full setup & SteamOS/GRUB tuning (`amdgpu.gttsize=24576`, `amdgpu.cwsr_enable=0`): [docs/handheld-gfx1103.md](docs/handheld-gfx1103.md).

```sh
# Mistral 5 Flash on 192 GB gfx1151 (Q8 static, MTP K=2, continuous batching, vision)
./tools/nc5f_server \
  --model-dir /path/to/mistral5-flash --mzg2-dir /path/to/nc5f-mzg2 \
  --mtp /path/to/mtp-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf --mtp-k 2 \
  --mmproj /path/to/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf \
  --slots 352 --ctx 16384 --static-q8 --prefill-chunk 512 --host 127.0.0.1 --port 8080

# Mistral 5 Nano on 32 GB / 24 GiB GTT gfx1103 handheld (128K ctx, streamed vision)
./tools/nc5n_server \
  --model-dir /path/to/mistral5-nano/static --mzg2-dir /path/to/mistral5-nano/mzg2 \
  --mtp /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --mtp-k 2 --mtp-draft-q4 \
  --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --mmproj-stream \
  --static-q8 --disk-embed --slots 151 --ctx 131072 --prefill-chunk 512 --half-life 16 \
  --host 127.0.0.1 --port 8113
```

### Amazon Ergo (1.1T / 55B active)

Supports **`Amazon-FMR/Ergo`** (`508.99 GiB` standalone bit-exact MZG2-Ergo bundle, `64K` context) on a single `gfx1151` host or across **two `gfx1151` hosts in Hybrid `TP=2 + EP=2` mode** over dual USB4 / Ethernet links with optional 2-drive or 4-lane striped NVMe (`--mzg2-dir` / `--mzg2-dir2`) and paired disk KV checkpoints. Full bundle build, memory budgets, and `systemd` templates: [docs/ergo.md](docs/ergo.md).

```sh
# Rank 1 (128 GB follower)
./tools/ergo_tp_follower \
  --r1-dir /path/to/ergo-tp2-r1 \
  --bind0 <R1_IP0>:51810 --bind1 <R1_IP1>:51811 \
  --max-layers 64 --context 65536 --chunk 2048 --r1-slots-per-layer 45 --static-q8

# Rank 0 (192 GB supervised server)
python3 tools/ergo_supervise.py --port 8080 --startup-seconds 240 --max-swap-mib 1 -- \
  ./tools/ergo_server --host 0.0.0.0 --port 8080 \
  --root /path/to/Amazon-FMR__Ergo-MZG2 \
  --context 65536 --cache-slots 68 --cache-half-life 16 --chunk 2048 \
  --static-q8 --prompt-lookup 5 --prefix-dir /path/to/ergo-prefix-cache --prefix-entries 16 \
  --tp-peer0 <R1_IP0>:51810 --tp-peer1 <R1_IP1>:51811 --api-key "$MOONSHINE_API_KEY"
```

### Kimi K3.1 Pro (default `make`)

Default research-preview lane (`0.3.0-k3.1-research-preview`), fail-closed pinned to `moonshotai/Kimi-K3.1-Pro` revision `6d0a0202956796543364d666ab19c6ad1a494ee1` (93 layers: 69 KDA + 24 Gated DSA with BF16 index-key cache, 92 routed MXFP4 layers / 82,432 verified experts, text-only public API, `reasoning_effort`: `low` / `high` / `max`, state v2 checkpoints, and opt-in two-node `EP=2` + Residual R-Lens prefetch). Natural-text retrieval is verified through **63,971 tokens**; contexts above 64K and production serving are not yet qualified.

```sh
# 1. Build & independently verify the standalone MZG2 bundle
python3 tools/build_mzg2_bundle.py build --model "$MOONSHINE_MODEL" --out "$MOONSHINE_BUNDLE"
python3 tools/build_mzg2_bundle.py verify --bundle "$MOONSHINE_BUNDLE" --model "$MOONSHINE_MODEL"

# 2. Launch the one-slot server (add MOONSHINE_RLENS_PREFETCH=r0_d1 + calib for R-Lens)
./moonshine-server "$MOONSHINE_BUNDLE" \
  --host 127.0.0.1 --port 8080 --api-key "$MOONSHINE_API_KEY"
```

Full setup, architecture, state-v2 checkpoints, offline cache analysis, and `EP=2` / R-Lens tuning: [docs/getting-started.md](docs/getting-started.md), [docs/architecture.md](docs/architecture.md), and [docs/rlens-prefetch.md](docs/rlens-prefetch.md).

### Running MiMo V2.6 Flash

Separately built lane (`make tools/mimo26_server`) for `XiaomiMiMo/MiMo-V2.6-Flash-RL` (`310B / 15B`, 48 layers, 256 experts top-8). Production runs from signed immutable releases under `tools/mimo26_supervise.py`:

```sh
python3 tools/mimo26_supervise.py \
  /srv/modelstore/models/XiaomiMiMo__MiMo-V2.6-Flash-RL \
  --release-root /srv/modelstore/private/moonshine-releases/mimo26 \
  --allowed-signers ~/.ssh/allowed_signers --require-signature \
  --port 8080 --request-deadline-seconds 1800 --kv-prefix-reuse on \
  --prefix-cache-dir /srv/modelstore/private/moonshine-prefix-checkpoints/mimo26-v2.6-flash \
  --prefix-cache-gib 24 --prefix-cache-entries 8
```

- **Greedy-only:** `temperature` and `top_p` are rejected explicitly to preserve bit-exactness.
- **Qualified boundary:** `160` slots / `131K` footprint (`~108 GiB` on 128 GB host), E2E qualified to `26,026` tokens; long prompts exceeding `--request-deadline-seconds` return HTTP `504` and converge across retries via prefix checkpoints.
- Release signing, rollback, and precision contracts: [RELEASING.md](RELEASING.md) and [docs/mimo26-production-candidate.md](docs/mimo26-production-candidate.md).

### GLM 5.3 Flash status

**GLM 5.3 Flash cannot be served from this tree.** This repository holds the synthetic-qualified native OCP E4M3FN FP8 / KDA component lane (`make test-glm53-phase2` … `test-glm53-phase5d-kda`; see [docs/glm53-phase4-goldens.md](docs/glm53-phase4-goldens.md)), with no server binary. Active runtime work lives in a separate unmerged worktree (`glm53/native-fp8-foundation-20260831`) and is out of scope for this release.

---

## OpenAI-compatible API

All servable lanes expose a minimal, zero-dependency HTTP/1.1 + SSE API:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness, memory/swap telemetry (`VmSwap`), cache hit rate, slot/queue depth, and fault/quarantine state |
| `GET /v1/models` | Advertised model ID |
| `POST /v1/chat/completions` | Non-streaming JSON or streaming SSE (5 s keepalives, disconnect cancellation, `reasoning_content`, `tool_calls`, `response_format`, and base64 `image_url` on vision-capable lanes) |

```sh
curl --max-time 0 http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $MOONSHINE_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 64,
    "stream": false
  }'
```

Set `MOONSHINE_API_KEY` or `--api-key` for Bearer auth; see [docs/agentic-api.md](docs/agentic-api.md) for tool replay rules (clients must replay `reasoning_content`, `content`, and `tool_calls` for exact prefix reuse) and structured JSON schema limits.

---

## Testing & verification

```sh
make -j$(nproc) test-cpu            # Portable CPU unit & server-scheduler suite across all lanes
make -j$(nproc) test                # Synthetic ROCm gfx1151 GPU kernel & attention gates
make test-ergo-schema               # Amazon Ergo contract & schema suite
make test-openai-sdk PYTHON=...     # Official Python OpenAI SDK compatibility fixture
```

Deeper external-artifact qualification gates use two optional environment variables: `MOONSHINE_EVIDENCE_ROOT` (for `tests/run_mimo26_*.py` reference fixtures kept outside git) and `GLM53_OFFICIAL_ROOT` (to regenerate uncommitted official GLM Phase-4 goldens).

---

## Documentation

Full index and conventions: **[docs/README.md](docs/README.md)**

| Area | Documents |
|---|---|
| **Tencent Hy4.1-Flash** | [docs/hy41-flash.md](docs/hy41-flash.md) · [moonshine-hy41.service.example](docs/moonshine-hy41.service.example) |
| **DeepSeek V4.1-Flash-1214** | [moonshine-ds41.service.example](docs/moonshine-ds41.service.example) |
| **inclusionAI Ling-3.3-Flash** | [docs/ling33-flash.md](docs/ling33-flash.md) · [moonshine-ling33.service.example](docs/moonshine-ling33.service.example) |
| **Mistral 5 Flash & Handheld Nano** | [docs/mistral5-flash.md](docs/mistral5-flash.md) · [docs/handheld-gfx1103.md](docs/handheld-gfx1103.md) · [moonshine-nc5f.service.example](docs/moonshine-nc5f.service.example) |
| **Amazon Ergo (1.1T)** | [docs/ergo.md](docs/ergo.md) |
| **Kimi K3.1 Pro & Core Engine** | [docs/getting-started.md](docs/getting-started.md) · [docs/architecture.md](docs/architecture.md) · [docs/agentic-api.md](docs/agentic-api.md) · [docs/deployment-profiles.md](docs/deployment-profiles.md) · [docs/observability.md](docs/observability.md) |
| **Prefetch & Cache Analysis** | [docs/rlens-prefetch.md](docs/rlens-prefetch.md) · [docs/offline-decode-cache-analysis.md](docs/offline-decode-cache-analysis.md) |
| **MiMo V2.6 & GLM 5.3** | [docs/mimo26-bringup.md](docs/mimo26-bringup.md) · [docs/mimo26-precision-contract.md](docs/mimo26-precision-contract.md) · [docs/mimo26-production-candidate.md](docs/mimo26-production-candidate.md) · [docs/glm53-phase4-goldens.md](docs/glm53-phase4-goldens.md) |
| **Provenance & Releases** | [docs/provenance.md](docs/provenance.md) · [CHANGELOG.md](CHANGELOG.md) · [RELEASING.md](RELEASING.md) |

*Historical Kimi K3 (`0.1.0`/`0.2.0`) qualification records are retained in `docs/qualification-*.md` and [CHANGELOG.md](CHANGELOG.md); they are not K3.1 Pro evidence.*

---

## License and security

Moonshine source is MIT licensed. Model weights are separate, are not redistributed here, and remain subject to their upstream licenses. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [SECURITY.md](SECURITY.md).

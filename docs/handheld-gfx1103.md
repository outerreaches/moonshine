# Running Moonshine on 32 GB `gfx1103` Handhelds (Lenovo Legion Go S & Compatible APUs)

> **Primary vs. handheld scope:** Moonshine's primary target remains **128 GB / 192 GB AMD unified-memory workstations (`gfx1151`, Strix Halo / Gorgon Halo)** for large 300B–1.1T models (`Kimi K3.1 Pro`, `Amazon Ergo`, `Mistral 5 Flash`, `MiMo V2.6 Flash`). This guide covers Moonshine's secondary **32 GB / 24 GiB GTT `gfx1103` handheld & compact APU lane** — running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 95B total / 7B active)** completely locally at **`128K` context (`131,072` tokens)** via `make nc5n`.

**Qualified reference hardware:** **Lenovo Legion Go S** (AMD Ryzen Z1 Extreme, Radeon 780M `gfx1103`, 12 CU RDNA3, 32 GB LPDDR5X-7500 @ 120 GB/s peak / ~102.9 GB/s practical roofline, **24.00 GiB GTT**, 1× Gen4 NVMe `WD PC SN7100S`, SteamOS `7.2.7` / `3.9.8`, **40 W** sustained PPT).

**Compatible devices (same `gfx1103` architecture & memory class):** Any x86-64 Linux handheld, mini-PC, or laptop with an AMD **Phoenix / Hawk Point `gfx1103` Radeon 780M APU** (Ryzen Z1 Extreme, 7840U/HS, 8840U/HS), **`>= 32 GB` system RAM** (configured with a `>= 24 GiB` GTT aperture), a **Gen4 NVMe SSD** (`>= 58 GiB` free with vision, or `>= 55 GiB` text-only), and native `gfx1103` ROCm libraries. Devices with only `16 GB` RAM do not have enough GTT headroom for the 95B model.

---

## 1. Prerequisites & Linux / SteamOS Kernel Tuning

### 1.1 Software Requirements
- **x86-64 Linux** with `io_uring` and `O_DIRECT` NVMe support.
- **Native `gfx1103` ROCm / HIP runtime** (e.g., TheRock 7.13 `gfx110X` wheels on SteamOS, or ROCm 7.2+ with native `gfx1103` support) plus `libicu` (`libicui18n`, `libicuuc`, `libicudata`).
  - **Do NOT set `HSA_OVERRIDE_GFX_VERSION`** when using native `gfx1103` builds and libraries.
- **Tight `RLIMIT_MEMLOCK` compatibility:** SteamOS defaults unprivileged user sessions to an `8 MiB` `RLIMIT_MEMLOCK` cap. `k3_io_uring.c` automatically falls back from `IORING_OP_READ_FIXED` to `IORING_OP_READ` when `IORING_REGISTER_BUFFERS` returns `ENOMEM`/`EPERM`, preserving full `O_DIRECT` + `io_uring` NVMe streaming with no root changes required.

### 1.2 Required Kernel Boot Parameters (`24 GiB` GTT + `amdgpu.cwsr_enable=0`)

Stock Linux / SteamOS caps the `amdgpu` GTT aperture at `~15.3 GiB` (half of 32 GB RAM), which is too small for Mistral 5 Nano (`~21.75 GiB` GTT at `128K` context). In addition, Phoenix (`gfx1103`) APUs with default `amdgpu.cwsr_enable=1` can hit `MES failed to respond to msg=REMOVE_QUEUE → Failed to evict queue 1 → MODE2 reset` during sustained multi-minute ROCm prefills alongside an active display compositor (`gamescope` / Wayland).

Add the following parameters to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`:

```text
amdgpu.gttsize=24576 ttm.pages_limit=6291456 amdgpu.cwsr_enable=0
```

- `amdgpu.gttsize=24576 ttm.pages_limit=6291456` raises the GTT pool to **`24.00 GiB`** (`6,291,456 × 4 KiB`), leaving `~6–7 GiB` for the OS and compositor.
- `amdgpu.cwsr_enable=0` disables mid-wave Compute Wavefront Save/Restore preemption on KFD compute queues so MES drains short (`< 5 ms`) inference kernels cleanly instead of deadlocking on `REMOVE_QUEUE`. Gaming / Vulkan rings are unaffected.

On SteamOS (`/etc` lives on a persistent writable overlay, so `steamos-readonly` can stay `enabled`):

```sh
sudo cp -a /etc/default/grub /etc/default/grub.bak-pre-moonshine
sudo cp -a /efi/EFI/steamos/grub.cfg /efi/EFI/steamos/grub.cfg.bak-pre-moonshine
sudo sed -i 's/^\(GRUB_CMDLINE_LINUX_DEFAULT="[^"]*\)"/\1 amdgpu.gttsize=24576 ttm.pages_limit=6291456 amdgpu.cwsr_enable=0"/' /etc/default/grub
sudo update-grub
sudo systemctl reboot
```

After reboot, verify both parameters took effect:

```sh
cat /sys/class/drm/card0/device/mem_info_gtt_total   # expected: 25769803776 (24.00 GiB)
cat /sys/module/amdgpu/parameters/cwsr_enable        # expected: 0
```

> **SteamOS A/B OS update note:** Major SteamOS updates boot into the alternate A/B slot with a fresh `/etc` overlay, reverting `/etc/default/grub` to stock (`15.3 GiB` GTT, `cwsr_enable=1`). Re-apply the snippet above after OS slot updates.

---

## 2. Building `make nc5n` & Preparing the `57.95 GiB` Store

### 2.1 Build (Native or Cross-Compiled from a Host Box)

`make nc5n` compiles the Mistral 5 Nano lane (`-DNC5F_VARIANT_NANO=1`) without affecting Flash (`make nc5f`) or K3.1 (`make`):

```sh
# Cross-compile on an Ubuntu/Linux ROCm 7.2 workstation for Zen 4 + gfx1103:
make HIPCC=/opt/rocm/bin/hipcc \
  ROCM_ARCH=gfx1103 \
  NC5N_CPUFLAGS="-march=znver4" \
  NC5N_DIR=build_nc5n_gfx1103 \
  -j$(nproc) nc5n

# Unit contract check:
./tests/test_nc5n_architecture
```

This produces `tools/nc5n_server`, `tools/nc5n_bench`, `tools/transcode_nc5n_mzg2_layer`, `tests/test_nc5n_architecture`, and `tests/test_nc5n_vision`. If deploying from an Ubuntu build host onto SteamOS (which may ship a different ICU soname), bundle the build host's `libicui18n.so.*`, `libicuuc.so.*`, and `libicudata.so.*` into a local `lib/` directory alongside the binaries and add it to `LD_LIBRARY_PATH`.

### 2.2 Building the Verified MZG2 Store & Static-Only Compaction

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) has `1,048` tensors (`54.022 GiB` source GGUF: `992` static tensors `9.397 GiB` + `56` routed MXFP4 tensors `44.625 GiB`) across `28` MoE layers (`512` experts/layer = `14,336` experts, `3.1875 MiB`/expert = `204` exact `16 KiB` tiles).

1. **Transcode and GPU-verify all 28 MoE layers** (can be done on a faster workstation and copied over):
   ```sh
   mkdir -p /path/to/mistral5-nano-moonshine/mzg2
   for L in 3 4 5 7 8 9 10 12 13 14 15 17 18 19 20 22 23 24 25 27 28 29 30 32 33 34 36 37; do
     ./tools/transcode_nc5n_mzg2_layer \
       /path/to/mistral5-nano-gguf \
       /path/to/mistral5-nano-moonshine/mzg2 \
       "$L" --verify
   done
   ```
   Result: **`40.626 GiB`** (`-8.96%` vs raw routed weights, `0` raw fallback tiles, `14,336/14,336` GPU bit-exact verified).

2. **Compact the source GGUF to static-only (`-44.6 GiB` disk saved):**
   ```sh
   python3 tools/nc5f_extract_static.py \
     --src /path/to/mistral5-nano-gguf \
     --dst /path/to/mistral5-nano-moonshine/static/NemoChonk-Nano-95B-A7B-Static-BF16.gguf
   ```
   Copies all `992` static tensors + tokenizer/chat metadata + `moonshine.source_manifest_sha256` (`9.415 GiB`).

3. **Include the companion `blk.40` native MTP checkpoint** (`mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`, `4.762 GiB`).

4. **Include the optional companion Pixtral BF16 vision encoder** (`mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`, `3.144 GiB`, 30-layer ViT + `2048 → 3072 → 3072` projector) for bit-exact layer-streamed multimodal `image_url` support (`--mmproj ... --mmproj-stream`).

Total deployed store on the handheld's NVMe: **`57.947 GiB`** with vision (**`54.803 GiB`** text-only).

---

## 3. Memory Budgeting (`24.00 GiB` GTT) & Serving Profiles

On a 32 GB handheld running a live Wayland/Steam compositor (`gamescope-wl` + `steamwebhelper` holding `~0.25–0.45 GiB` GTT), keep Moonshine's peak GTT **`<= 22.0 GiB`** so `>= 2.0 GiB` of headroom remains for `--prefix-reuse` checkpoints (`~63 MiB`) and compositor spikes.

### Memory Ledger (`--ctx 131072`, `--static-q8 --disk-embed --mtp --mtp-draft-q4 --slots 151`)

| Allocation | Footprint | Notes |
|---|---:|---|
| Static trunk weights (`Q8_128`, `--disk-embed` ON) | `~4.9 GiB` | `token_embd.weight` (`1.50 GiB`) stays file-backed via `pread()` (`< 20 µs`/tok, buys `+17` cache slots/L) |
| Companion `blk.40` MTP + `Q4_32` draft head (`--mtp-draft-q4`) | `~2.7 GiB` | Shares trunk `Q8_128` `output_head` for verification; `432 MiB` draft-only `Q4_32` shadow cuts `K=2` draft `18.9 → 11.4 ms` (strictly quality-neutral) |
| `128K` BF16 DSA KV + Indexer cache (`8` trunk + `1` MTP) | `1.41 GiB` | Strictly lossless BF16 KV & indexer keys (`131,072` tokens) |
| Resident MXFP4 expert cache (`151 slots/L × 28 L`) | `13.16 GiB` | `4,228 / 14,336` experts (`29.5%`) resident in GTT; remaining streamed via `O_DIRECT` + `io_uring` MZG2 |
| Companion Pixtral vision (`--mmproj --mmproj-stream`) | **`0 B` idle** (`+0.28–0.50 GiB` peak) | Streams all 30 ViT layers (`104 MiB` GPU slab + overlapped background `pread()`) on demand in 100% bit-exact BF16, then frees slab & scratch (`~47 MiB` one-time lazy `hipblasHandle_t`); **zero expert cache slots lost** |
| Workspace, staging, `--prefix-reuse` checkpoints & compositor | `~0.5–0.65 GiB` | `VmRSS ~0.28–0.37 GiB`, **`VmSwap = 0 KiB`** (`chunk=512` adds only `+141 MiB` vs `chunk=64`) |
| **Total GTT (`nc5n_server` live)** | **`21.88–22.02 GiB` idle** (`22.38–22.66 GiB` image peak) | **`1.34–2.12 GiB` safety margin** below `24.00 GiB` (`--prefill-chunk 512`) |

### Recommended `128K` Serving Command (`nc5n_server`)

```sh
unset HSA_OVERRIDE_GFX_VERSION
export HSA_ENABLE_SDMA=0
export GPU_MAX_HW_QUEUES=1
export HSA_XNACK=0

./tools/nc5n_server \
  --model-dir /path/to/mistral5-nano-moonshine/static \
  --mzg2-dir /path/to/mistral5-nano-moonshine/mzg2 \
  --mtp /path/to/mistral5-nano-moonshine/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --mtp-k 2 \
  --mtp-draft-q4 \
  --mmproj /path/to/mistral5-nano-moonshine/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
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

### Profile Variants

| Profile | Flags Delta | Peak GTT | When to use |
|---|---|---:|---|
| **`128K` default (recommended)** | `--ctx 131072 --slots 151 --mtp-draft-q4 --prefill-chunk 512` | **`21.88 GiB`** | Best all-around `128K` speed (`181–199 t/s` 4K, **`198 t/s` 16K**, `26–32 t/s` decode) with **`2.12 GiB` headroom** (requires `amdgpu.cwsr_enable=0`; use `64` if `cwsr_enable=1`) |
| **`128K` max-prefill (`chunk=1024`)** | `--ctx 131072 --slots 151 --mtp-draft-q4 --prefill-chunk 1024` | `22.03 GiB` | Highest 4K prefill (`217.9 / 240.9 t/s` cold/warm, `1.98 GiB` headroom); tighter margin with concurrent `1280×800` vision spikes |
| **`128K` without Q4 draft head** | `--ctx 131072 --slots 156` (omit `--mtp-draft-q4`) | `21.75 GiB` | Slightly larger cache (`+5` slots/L), slower decode (`26.7` vs `28.2+ t/s`) |
| **`16K` high-cache mode** | `--ctx 16384 --slots 176` (or `184` headless) | `22.28 GiB` | Short/mid sessions only (`+25` cache slots/layer) |

### Guarded `systemd --user` Unit Example

Keep the service **disabled at boot** so it never collides with games or another local LLM server:

```ini
[Unit]
Description=Mistral 5 Nano (95B-A7B) Moonshine SSD-Streaming Server (ROCm gfx1103)
After=network-online.target
Wants=network-online.target
# Optional: declare mutual Conflicts= with any other local LLM unit (e.g., llama-server)

[Service]
Type=simple
ExecStart=/path/to/start-mistral5-nano.sh
Restart=on-failure
RestartSec=5
TimeoutStopSec=20
KillSignal=SIGINT
KillMode=mixed
MemorySwapMax=0

[Install]
WantedBy=default.target
```

---

## 4. Lenovo Legion Go S Qualification (`40 W` PPT, `VmSwap = 0 KiB`, `KERNEL_LOG = CLEAN`)

All numbers below are strictly quality-neutral: **`40/40` exact token parity vs `llama.cpp`** and **`0.000000` max logit diff** across `--test-batch-exact` (`B=4 vs B=1` in **`84.2 ms`**), GDP 3-snapshot rollback, and multi-turn prefix reuse `[1]..[3]`.

### 4.1 `4K → 16K → 64K → 128K` Scaling & Prefill Chunk Sweep (`--ctx 131072`, `MTP K=2`)

With the 3-pass quality-neutral prefill pipeline (per-slot `hipEvent` ring, 16 dedicated scratch slots, bounded prefill DLFU decay preserving hot experts on tight 151-slot caches, 2D-batched fused pure-VALU MXFP4 WMMA, zero-spill `128×128` Q8 WMMA, and vectorized tile-8 DSA MQA) plus `amdgpu.cwsr_enable=0`, `--prefill-chunk` scales cleanly to `512` (`21.88 GiB` GTT) and `1024` (`22.03 GiB` GTT) with **`BOOT_KLOG_ERRS = 0`**:

#### `4K` Prefill Chunk Scaling (`4,096` tok cold + warm, `--slots 151 --ctx 131072 --mtp-draft-q4 --half-life 16`)

| `--prefill-chunk` | `4K` Cold Prefill | `4K` Warm Prefill | Cold / Warm Decode (`K=2` STEADY) | Warm Cache Hit | Peak GTT (Headroom) | `BOOT_KLOG` |
|---:|---:|---:|---:|---:|---:|---|
| `64` *(prior baseline)* | `65.23 t/s` (`62.80 s`) | — | `28.08–30.32 t/s` | `94.6–96.1%` | `21.74 GiB` (`2.26 GiB`) | CLEAN |
| `64` *(Pass 1–3)* | **`84.12 t/s`** (`48.69 s`) | **`86.13 t/s`** (`47.55 s`) | `30.10` / `30.68 t/s` | `96.55%` | `21.74 GiB` (`2.26 GiB`) | CLEAN |
| `128` *(Pass 1–3)* | **`108.51 t/s`** (`37.75 s`) | **`113.78 t/s`** (`36.00 s`) | `29.39` / `29.96 t/s` | `95.62%` | `21.76 GiB` (`2.24 GiB`) | CLEAN |
| `256` *(Pass 1–3)* | **`141.70 t/s`** (`28.91 s`) | **`152.99 t/s`** (`26.77 s`) | `28.34` / `31.73 t/s` | `98.99%` | `21.80 GiB` (`2.20 GiB`) | CLEAN |
| **`512` (recommended)** | **`181.25 t/s`** (`22.60 s`, **`2.78×`**) | **`199.34 t/s`** (`20.55 s`, **`3.06×`**) | **`29.09` / `32.09 t/s`** | **`99.21%`** | **`21.88 GiB`** (`2.12 GiB`) | **CLEAN** |
| `1024` *(ceiling)* | **`217.91 t/s`** (`18.80 s`, **`3.34×`**) | **`240.91 t/s`** (`17.00 s`, **`3.69×`**) | **`28.45` / `32.38 t/s`** | **`100.00%`** | `22.03 GiB` (`1.98 GiB`) | CLEAN |

#### Context Length Scaling (`4K → 16K → 64K → 128K`)

| Context / Workload | Config | Prefill | Decode (`MTP K=2`) | `dft` / `ver` (`io`) | Accept / Hit | Peak GTT |
|---|---|---:|---:|---|---:|---:|
| **`4K` real** (`4,096` tok, cold / warm) | **`slots=151`, `chunk=512`** | **`181.25` / `199.34 t/s`** (`22.60` / `20.55 s`) | **`28.11–31.95 t/s`** (**`29.09–32.09`** steady) | **`11.9 / 81.5–94.2 ms`** (`5.7–23.6`) | `100.0%` / `94.8–99.2%` | `21.88 GiB` |
| **`4K` real** (`4,096` tok, cold / warm) | `slots=151`, `chunk=1024` | **`217.91` / `240.91 t/s`** (`18.80` / `17.00 s`) | **`27.84–32.64 t/s`** (**`28.45–32.38`** steady) | **`11.9 / 79.5–95.4 ms`** (`0.0–27.2`) | `100.0%` / `94.0–100.0%` | `22.03 GiB` |
| **`16K` real** (`16,384` tok) | **`slots=151`, `chunk=512`** | **`198.00 t/s`** (`82.75 s`, **`2.90×`** vs `chunk=64`) | **`26.18 t/s`** (**`25.45`** steady) | **`12.1 / 98.4 ms`** (`29.4`) | `95.5%` / `92.81%` | `21.88 GiB` |
| **`64K` probe** (`pos=65,536`, `+512` pf + `64` dec) | `slots=151`, `chunk=64` *(ref)* | `59.10 t/s` (`8.66 s`) | **`18.70 t/s`** (`ver-io = 65.2 ms`) | `12.7 / 116.1 ms` (`50.9`) | `73.1%` / `87.10%` | `21.72 GiB` |
| **`128K` probe** (`pos=130,048`, `+512` pf + `64` dec) | `slots=151`, `chunk=64` *(ref)* | `55.83 t/s` (`9.17 s`) | **`17.86 t/s`** (`ver-io = 69.0 ms`) | `13.7 / 116.2 ms` (`47.2`) | `68.5%` / `88.11%` | **`21.72 GiB`** |

*(64K and 128K probes use bench-only `--tile-kv-pos <N>` to prefill a real 512-token seed, D2D-tile real non-zero K/V/`idx_k` across all 8 trunk DSA layers + MTP `blk.40` up to `N`, and then run real 512-tok prefill + 64-tok `K=2` decode at `pos = N`.)*

### 4.2 Offline MTP Sweep (`--ctx 131072 --slots 151 --mtp-draft-q4`, `40/40` exact)

| Trial | Decode (ALL / STEADY) | `dft` / step | Accept / Hit |
|---|---:|---:|---|
| `PROSE_UNSEEN_K2` | **`13.51 / 13.86 t/s`** | `11.5 ms` | `47.5% / 50.0%` acc, `78.9%` hit |
| `PROSE_WARM_K0` | **`14.54 t/s`** | `—` | `91.1%` hit |
| `PROSE_WARM_K1` | **`16.68 t/s`** | `5.7 ms` | `62.5%` acc, `87.8%` hit |
| `PROSE_WARM_K2` | **`16.47 / 16.81 t/s`** | **`11.4 ms`** | `47.5% / 50.0%` acc, `88.1%` hit |
| `PROSE_WARM_K3` | **`15.00 / 15.61 t/s`** | `17.1 ms` | `35.1% / 37.5%` acc, `88.8%` hit |
| `CODE_SHORT_WARM_K3` | **`11.78 / 12.53 t/s`** | `17.2 ms` | `31.3% / 33.3%` acc, `80.6%` hit |

### 4.3 Live `nc5n_server` 6/6 OpenAI SSE E2E (`:8113`, `5.69 s` cold load, `21.75 GiB` peak GTT)

| Test Case | Prompt (`cached`) | Gen Tokens | TTFT | SSE Gen Speed | MTP Accept / Hit | Verification |
|---|---:|---:|---:|---:|---|---|
| `1_GREEDY_MATH` (`temp=0.0`) | `30` (`0`) | `44` | `2.23 s` | **`21.07 t/s`** | `79.4%` / `83.3%` | Exact `'714'` (`finish=stop`) |
| `2_SAMPLED_T06` (`T=0.6, top_p=0.95`) | `33` (`0`) | `314` | `1.78 s` | **`17.51 t/s`** | `59.8%` / `85.4%` | Lossless speculative rejection sampling |
| `3_TOOL_CALL` (`read_file` JSON) | `84` (`0`) | `63` | `3.07 s` | **`19.74 t/s`** | `74.0%` / `83.4%` | `finish=tool_calls`, `{"path": "/etc/hostname"}` |
| `4_TURN1_COLD` (`894`-tok dossier) | `894` (`0`) | `121` | `18.35 s` (`49.2 t/s`) | **`16.10 t/s`** | `55.3%` / `81.7%` | `'Receipt acknowledged.'` |
| `5_TURN2_PREFIX_REUSE` (stripped reasoning) | `918` (**`894`**) | `118` | **`0.75 s`** (**`24.5×`**) | **`20.72 t/s`** | `60.4%` / **`91.3%`** | Exact `'ALPHA-9482'`, `prefix_reuse_hits=1` |
| `6_DSA_LIVE_GT2K` (`3,101`-tok `>2K` DSA) | `3,101` (`0`) | `61` | `52.24 s` (**`59.6 t/s`**) | **`14.79 t/s`** | `82.6%` / `66.7%` | Exact `'ORION-7741'` needle recall |

### 4.4 Native Layer-Streamed BF16 Vision (`--mmproj --mmproj-stream`, `0 B` Idle VRAM)

Instead of pinning the `3.144 GiB` Pixtral ViT permanently in GTT (which would cost `~36` expert cache slots/layer on a `24 GiB` handheld), `--mmproj-stream` fail-closed validates all `277` GGUF tensors at startup in **`0.000 s`** with **`0 B` GPU memory**, then on each `image_url` request double-buffers a single `104.0 MiB` GPU block slab with an overlapped background `pread()` thread across the 30 ViT layers and immediately frees all temporary GPU weights and scratch buffers before returning.

- **Bit-exactness gate (`./tests/test_nc5n_vision <mmproj> <img> --compare-stream` on `gfx1103`):**
  - `640×320` (`287` vision tok): resident `0.95 s` load / `1,141 ms` warm vs streamed **`0.000 s` load / `1,379 ms` cold / `1,382 ms` warm** (`+241 ms`), **`bit_exact=YES`** (`memcmp == 0`), `0` NaNs.
  - `1280×800` full handheld screenshot (`1,362` vision tok): resident `0.54 s` load / `10,401 ms` warm vs streamed **`0.000 s` load / `11,157 ms` cold / `11,178 ms` warm** (`+7.5%`), **`bit_exact=YES`** (`memcmp == 0`), `0` NaNs.
- **Live `nc5n_server` Multimodal + Post-Vision Prefix-Reuse E2E (`:8113`, `slots=151`, `ctx=131072`, `VmSwap = 0 KiB`, `BOOT_KLOG = CLEAN`):**
  - `640×320` banner (`324` prompt tok): `1.59 s` streamed ViT + `48.8 t/s` prefill → **`20.46 t/s` SSE** (`84.1%` MTP accept), exact OCR + colored shape/position answer; GTT `21.97 →` **`22.25 GiB` peak** → `22.02 GiB` after (`+47 MiB` one-time lazy `hipblasHandle_t`).
  - `1280×800` screenshot (`1,396` prompt tok): `11.43 s` streamed ViT + **`70.2 t/s` prefill** → **`16.87 t/s` SSE** (`60.4%` accept); GTT `22.02 →` **`22.52 GiB` peak** → **`22.02 GiB` after** (`0.000 GiB` retained).
  - Post-vision 2-turn text prefix reuse (`245` tok, `233` cached): **`0.58 s` TTFT**, **`19.59 t/s` SSE**, `prefix_reuse_hits=1`, `vision_images_encoded=2`.

---

## 5. `gfx1103` Operational Gotchas & Troubleshooting

- **Use `--prefill-chunk 512` with `amdgpu.cwsr_enable=0` (or cap at `64` if `cwsr_enable=1`):** With `amdgpu.cwsr_enable=0` active, `--prefill-chunk 512` (`21.88 GiB` GTT, `2.12 GiB` headroom) and `1024` (`22.03 GiB` GTT) run cleanly across `4K` and `16K` real prefills (`BOOT_KLOG_ERRS = 0`) at **`2.8×–3.7×`** the throughput of `chunk=64`. If `amdgpu.cwsr_enable=1` is still set, cap `--prefill-chunk` at `64` to avoid `MES REMOVE_QUEUE` timeouts under compositor contention.
- **Export `HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1 HSA_XNACK=0`:** Eliminates secondary KFD queue churn, stabilizes long prefills, reduces `VmRSS`, and removes `B=4` `lm_head` jitter.
- **Avoid tight `hwmon` SMU polling loops during compute:** Polling `amdgpu` `power1_average` / `temp1_input` at high frequency (`2 Hz`) contends with the SMU mailbox under `cwsr_enable=1`. Read only `/sys/class/drm/card*/device/mem_info_gtt_used` (atomic counter) in live dashboards.
- **Never share the `24 GiB` GTT pool:** Stop games and any other local LLM server before starting `nc5n_server`.
- **Power limit recovery (Lenovo Legion Go S):** Both reboots and `amdgpu` `MODE2` resets revert Lenovo WMI PPT limits (`ppt_pl1_spl`, `ppt_pl2_sppt`, `ppt_pl3_fppt` under `/sys/class/firmware-attributes/lenovo-wmi-other-0/attributes/`) back to stock defaults; re-assert `40` W if sustained clocks drop after a reboot or reset.

## See Also
- [mistral5-flash.md](mistral5-flash.md) — Mistral 5 Flash (`422B-A24B`) & Nano (`95B-A7B`) model contracts, MZG2 format, and `128/192 GiB` `gfx1151` serving
- [README.md](README.md) — full documentation index

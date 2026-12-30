# Documentation index

Start with [getting-started.md](getting-started.md), then
[architecture.md](architecture.md). The rest is grouped by what it is for.
[The README's lane table](../README.md#which-model-are-you-running) decides which
of these apply to the binary you are running — the nine lanes do not share an
entry point.

## Using it

| Doc | What it covers |
|---|---|
| [getting-started.md](getting-started.md) | Build, obtain weights, first run |
| [architecture.md](architecture.md) | Engine structure and the decode/prefill paths |
| [agentic-api.md](agentic-api.md) | Function tools, preserved thinking, structured output |
| [deployment-profiles.md](deployment-profiles.md) | Serving profiles and agent clients |
| [observability.md](observability.md) | Production lifecycle logging, and what it excludes |
| [offline-decode-cache-analysis.md](offline-decode-cache-analysis.md) | Replaying a decode trace offline |
| [rlens-prefetch.md](rlens-prefetch.md) | Opt-in bit-exact Residual R-Lens NVMe prefetching (K3.1 & Ergo) and K3.1 Per-Layer DLFU cache |

## Kimi K3 qualification records

[qualification-128k.md](qualification-128k.md),
[qualification-filled-context.md](qualification-filled-context.md),
[qualification-output-64k.md](qualification-output-64k.md),
[qualification-decode-diagnostics.md](qualification-decode-diagnostics.md),
[qualification-observability.md](qualification-observability.md).

Each states its criteria, what passed, and — usually the more useful half — what
it does **not** license. They are dated records rather than current
documentation; where one disagrees with the code, the code is newer.

## Amazon Ergo (`Amazon-FMR/Ergo`)

| Doc | What it covers |
|---|---|
| [ergo.md](ergo.md) | Model contract, standalone MZG2-Ergo bundle, single-node serving, two-node Hybrid `TP=2 + EP=2`, paired disk KV checkpoints, and qualification gates |

## Tencent Hy4.1-Flash (`tencent/Hy4.1-flash`, `tencent/Hy4.1-flash-INT4`)

| Doc | What it covers |
|---|---|
| [hy41-flash.md](hy41-flash.md) | 42-layer hybrid MLA + LatentMoE + 4-layer SSD Engram + DFly2.1 + SigLIP2 contracts, `HY41PACK` packing and INT8-g128 quantization (`tools/hy41_pack.py`, `tools/hy41_quantize_int8`), KLD/PPL quality & Gorgon throughput across INT4/INT8/BF16, exact memory budgets, and multi-slot serving (`tools/hy41_server`) |
| [moonshine-hy41.service.example](moonshine-hy41.service.example) | Example `systemd` user unit covering `192 GiB` INT8 (`100%` resident), `128 GiB` INT4, and streamed BF16 profiles with zero-swap and `SIGINT` guardrails |

## DeepSeek V4.1-Flash-1214

| Doc | What it covers |
|---|---|
| [moonshine-ds41.service.example](moonshine-ds41.service.example) | Example `systemd` user unit for single-node 192 GiB `gfx1151` (`512K` FP16 KV, 4 NVMe-tiered slots, DSpark + R-Lens, streamed vision, zero swap) |

## inclusionAI Ling-3.3-Flash (`inclusionAI/Ling-3.3-flash`, `Ling-3.3-flash-dspark`)

| Doc | What it covers |
|---|---|
| [ling33-flash.md](ling33-flash.md) | 72-layer 7:1 KDA + MLA/CSA contracts, `LING33PACK` native FP8 & optional MXFP4 routed packing (`tools/ling33_pack.py`, `tools/ling33_dspark_pack`, `tools/ling33_fp8_to_mxfp4`), DSpark `B=5` fused rollback & lossless `T > 0` sampling, paired-1024 byte-exact prefill, KLD gates, host-RAM session caching, and OpenAI HTTP/SSE serving (`tools/ling33_server`, `tools/ling33_bench`) |
| [moonshine-ling33.service.example](moonshine-ling33.service.example) | Example `systemd` user unit covering `128 GiB` MXFP4/FP8 and `192 GiB` `512K` profiles with zero-swap, optional Bearer auth, and `SIGINT` guardrails |

## Mistral 5 Flash (`422B-A24B`) & Nano (`95B-A7B`)

| Doc | What it covers |
|---|---|
| [mistral5-flash.md](mistral5-flash.md) | 1,348-tensor Flash & 1,048-tensor Nano GGUF contracts, 4-plane 256-symbol MZG2 store, Shortcut-MoE prefetch, WMMA chunked prefill + GDP rollback, resident `blk.52`/`blk.40` MTP, static-only GGUF compaction, and single-node 128/192 GiB `gfx1151` serving |
| [handheld-gfx1103.md](handheld-gfx1103.md) | Dedicated guide for Lenovo Legion Go S and compatible 32 GB / 24 GiB GTT `gfx1103` handhelds & APUs running Mistral 5 Nano (`make nc5n`, `128K` context, SteamOS/Linux GTT & `cwsr_enable=0` tuning, scaling benchmarks) |
| [moonshine-nc5f.service.example](moonshine-nc5f.service.example) | Example `systemd` unit with zero-swap and `SIGINT` shutdown guardrails |

## MiMo V2.6 Flash

| Doc | What it covers |
|---|---|
| [mimo26-bringup.md](mimo26-bringup.md) | The artifact, its schema, and the layout traps found auditing it |
| [mimo26-precision-contract.md](mimo26-precision-contract.md) | Arithmetic decisions and what must stay bit-exact |
| [mimo26-production-candidate.md](mimo26-production-candidate.md) | Candidate qualification — explicitly not a deployment recommendation |
| [mimo26-full-model-divergence.md](mimo26-full-model-divergence.md) | A resolved full-model divergence investigation |

Packaging, activation, signing and rollback are in
[../RELEASING.md](../RELEASING.md).

## GLM 5.3 Flash

[glm53-phase4-goldens.md](glm53-phase4-goldens.md) — why the Phase-4 goldens are
regenerated rather than committed, and how. The lane itself is **not servable
from this tree**; see [GLM 5.3 Flash status](../README.md#glm-53-flash-status).

## Provenance

[provenance.md](provenance.md) — source lineage, pinned model revisions, design
influences, validation oracles, and the AI-assistance disclosure. Read it before
reusing anything here.

## Two conventions worth knowing

**"The vault", and dated note titles.** Several documents cite notes by a dated
title, sometimes as "the vault". That is the maintainer's Obsidian engineering
notebook, kept outside this repository. Those citations record *where a claim
came from*; they are not files you are missing, and nothing here depends on them.

**`Evidence/…` paths.** Qualification runs emit reports, pinned builds and logs
that are likewise kept outside the tree, identified by the SHA-256 digests quoted
alongside them. `MOONSHINE_EVIDENCE_ROOT` is how the gates in
`tests/run_mimo26_*.py` find a local copy; unset, they refuse with an
instruction rather than a confusing failure.

Both conventions exist because publishing multi-gigabyte run artifacts and a
personal notebook is not a reasonable thing to do to a git repository. The cost
is that some references are provenance only, and this page says so once rather
than each document apologising for it.

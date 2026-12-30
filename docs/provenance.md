# Provenance and acknowledgements

This document separates source lineage from design influence and validation
references. Those are not interchangeable.

## Source lineage

The initial standalone repository was extracted from the K3 work developed in
the MIT-licensed [DwarfStar / ds4](https://github.com/antirez/ds4) tree:

- DS4 development base: `0a7ad776b9068348e6cb09df8cafa9cadd285298`;
- first K3 component commit:
  `30069e829f665830bc3dc123a100426ae241dc5d`;
- extracted K3 checkpoint:
  `22c99021b54735b589b55485a945e8154a94224f`.

The DS4 development base is an upstream DS4 commit. The two K3 commits are this
maintainer's own work on a DS4 fork and were never part of the public DS4 tree.
The public `antirez/ds4` source inspected at
`54b36ed9ba42da31b24f2d1a5feb075c2475dbb1` contained no K3 backend, so no
upstream K3 implementation existed to copy or adapt.

The extracted repository retains the DS4 and GGML author notices in
[LICENSE](../LICENSE). DS4 established the small native C/CUDA-style codebase,
ROCm conventions, quantized-kernel patterns, and model-specific performance
posture in which this engine was built.

DS4 itself acknowledges
[llama.cpp](https://github.com/ggml-org/llama.cpp) and
[GGML](https://github.com/ggml-org/ggml) for quantization layouts, kernels,
tests, and inference engineering knowledge. The retained GGML notice reflects
that lineage.

No third-party source tree is vendored in this repository.

## Model and architecture references

The current 0.3.0 profile implements the tensor layout and graph described by
the [official Kimi K3.1 Pro model release](https://huggingface.co/moonshotai/Kimi-K3.1-Pro),
pinned at `6d0a0202956796543364d666ab19c6ad1a494ee1`. Its fail-closed loader
requires `KimiK31ForConditionalGeneration`, model type `kimi_k31`, and the
released 69-KDA/24-Gated-DSA layer placement and indexer geometry.

The DSA implementation also records algorithm references to SGLang's
[DSA indexer](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/dsa/dsa_indexer.py)
and [paged-MQA test oracle](https://github.com/sgl-project/sglang/blob/main/python/sglang/test/kernels/paged_mqa.py),
and vLLM's
[paged-MQA CPU kernel](https://github.com/vllm-project/vllm/blob/main/csrc/cpu/sgl-kernels/paged_mqa_logits.cpp).
These are algorithm/validation references, not runtime dependencies or evidence
of full-checkpoint equivalence.

Earlier releases implemented the
[official Kimi K3 model release](https://huggingface.co/moonshotai/Kimi-K3) at
`9f62e4e9fffbd0a83ddd60e1c209d828994b3569`, with the
[official Moonshot Kimi K3 reference repository](https://github.com/MoonshotAI/Kimi-K3)
inspected at `7c5be9599120d7993748de66a76128614f15f210`. Those pinned K3
references remain provenance for the historical implementation; they are not
the current K3.1 model identity.

Model weights are not included and are not covered by this repository's MIT
license.

### Tencent Hy4.1-Flash (`tencent/Hy4.1-flash`, `tencent/Hy4.1-flash-INT4`)

The Hy4.1 lane (`make hy41`) implements the tensor layout, 4-stream iHC residual,
12-DSA/30-SWA hybrid MLA, LatentMoE (`512` experts, `top-16`), 4-layer SSD Engram,
5-layer DFly2.1 KV/Index-Share speculative drafter, and 27-layer SigLIP2 vision
encoder of the official Tencent checkpoints:

- [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) (BF16), pinned at
  revision `e08355106a4203e212bc512c809912a28d2509ff` (132 SafeTensors shards).
- [`tencent/Hy4.1-flash-INT4`](https://huggingface.co/tencent/Hy4.1-flash-INT4) (official
  mixed-precision INT4 MoE + FP8 attention/DFly), pinned at revision
  `511b3709fccd1889fbc2f5abb8b957fbdbaf1872`.

Architecture equations, FlashEngram PCG64 hash multiplier generation, and DFly2.1
(`fuse012`, `logit_correction`, confidence head) contracts were cross-checked against
SGLang's `hunyuan_v4_flash.py` reference. No SGLang source is vendored or imported at
runtime. Model weights and packed/quantized `HY41PACK` bundles are not included and
remain governed by Tencent's upstream model license.

### inclusionAI Ling-3.3-Flash (`inclusionAI/Ling-3.3-flash`, `Ling-3.3-flash-dspark`)

The Ling 3.3 lane (`make ling33`) implements the 72-layer 7:1 hybrid architecture
(63 KDA + 9 absorbed MLA with CSA ratio-4 top-512 Lightning Indexer, 4 dense + 68
routed MoE layers with 512 experts `top-8` and `L64..71` SwiGLU clamp), native
Bailing V3 tokenizer, and companion 3-layer MoE `SWA-2048` DSpark (`B = 5`)
speculative drafter of the official inclusionAI checkpoints:

- [`inclusionAI/Ling-3.3-flash`](https://huggingface.co/inclusionAI/Ling-3.3-flash)
  (native OCP FP8 E4M3FN block `128×128` + BF16), pinned at revision
  `dc830a57e4d00d675978946b7a48f33115a6af6c` (53 SafeTensors shards).
- [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark)
  (BF16 companion drafter), pinned at revision
  `75169994ab632375fed7c84011b090390ab04abc`.

Architecture equations and DSpark contracts (`sample_from_anchor`, post-layer
captures `{55, 63, 71}`, interleaved RoPE, `swiglu_limit = 10.0` on `L64..71`,
pre-norm confidence head) were cross-checked against upstream SGLang
(`bailing_moe_v3.py`, `ling_v3_dspark.py`, `dspark.py`, `dspark_config.py`,
`dspark_draft.py`) and verified against an independent CPU FP8 reference oracle
(`tools/ling33_ref_oracle.py`). No SGLang source is vendored or imported at
runtime. Model weights and `LING33PACK` bundles remain separate from this
repository under their upstream MIT licenses.

### Amazon Ergo (`Amazon-FMR/Ergo`)

The Ergo lane implements the tensor layout, precision contract, and `<ctrl0>..<ctrl100>`
chat/tool protocol of the official
[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) release, pinned at
revision `5700ec7df58ec686f71aff5705e640c03aa530f9` (`ErgoForCausalLM`, 65 SafeTensors
shards, 1,275 tensors, official OCP MXFP4 routed experts). Architecture equations and
transposed-weight contracts were cross-checked against HuggingFace `transformers`
`modeling_ergo.py` / `conversion_mapping.py` and SGLang PR `#54467`. Model weights
are not included and remain governed by the Amazon Ergo Open-Weights License.

### GLM 5.3 Flash, and model-derived goldens

The GLM 5.3 Flash component work references the official
[`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) release,
pinned at revision `04c4e9e95c5da8862dced7e5056455116f83a7e0`, with its
`config.json` and `model.safetensors.index.json` digests recorded in
`tests/fixtures/glm53_phase4_reference.json`. Equations were checked against
Transformers GLM support at `eb4d9e2a64a013bec12289288b85d0b1210ba0aa` and
llama.cpp PR 27773 at `a771613af20f3dc60247e4b6a3d11516f0664673`.

The Phase-4 golden arrays are computed **by running those official weights**, so
they are model-derived data governed by the publisher's terms rather than by this
repository's MIT license, and their bytes are **not committed here**. What is
committed is the provenance needed to rebuild and then check them: source
identity, shard and tensor names, digests, synthetic input formulas, tolerances,
and each golden's SHA-256. See `docs/glm53-phase4-goldens.md` for the
regeneration rules, and for the one golden that still lacks a generator.

The same line applies to the K3 and MiMo material described below: pinned digests
and descriptions of a derived representation belong in the repository; bulk
weight-derived payloads do not.

## Validation oracles

The following projects informed validation but are not runtime dependencies:

- [llama.cpp](https://github.com/ggml-org/llama.cpp), Kimi K3 PR #26185 at
  `cf67f0d24511864d2d3da0769108fd6fc16d00d1`, supplied the initial
  conversion, tokenizer/chat, full-model generation, and ROCm comparison
  oracle;
- [vLLM](https://github.com/vllm-project/vllm) at
  `bb3b61f2fd2333ab165ebaba13f133db4210b9f2` and
  [SGLang](https://github.com/sgl-project/sglang) at
  `7f438a6031ec5790c2f60584f0c172f68eceecc8` were inspected as officially
  documented K3 runtimes, not selected as the `gfx1151` backend.

The executable tests in this repository contain independent small CPU/device
oracles and locked real-weight hashes so the native path can be checked without
depending on those frameworks at runtime.

The MXFP4 numerical-envelope fixture retains the maintainer's own historical
scalar reduction from K3 development commit `9a237c2` as a test-only diagnostic
oracle. It is compared with the group-vectorized production schedule introduced
by the maintainer's K3 commit `f68aa08`; neither commit was upstream DS4 code.

The tokenizer and text-only XTML implementation follows the official
`tokenization_kimi.py`, `encoding_k3.py`, `tokenizer_config.json`, and
`tiktoken.model` shipped at the pinned model revision. The official Python
implementation generated the locked multilingual and chat token-ID oracles;
it is not a runtime dependency.

## Design influence from earlier local work

The strongest operational influence is the preceding GLM 5.2 SSD-streaming
program in DS4. The K3 engine carries forward its measured lessons:

- split resident static/model-control weights from routed expert payloads;
- never pass file-backed mmap pages directly to HIP transfers on this host;
- use bounded pinned or mapped staging;
- plan memory and physical I/O before allocation;
- keep a persistent, layer-aware online expert cache;
- make decode and prefill separate schedules;
- use layer-major batches and read only their physical-order selected-expert
  union, with full-store ceilings retained in the payload-free plan;
- preserve hot cache state across agentic turns;
- prioritize exact completed-turn state reuse over repeatedly prefilling the
  same history.

Those are scheduling and systems-design lessons. The K3 SafeTensors loader,
cache policy, engine composition, and layer-major implementation in this
repository are K3-specific code.

## Exact-prefix checkpoint influence

The durable exact-prefix checkpoint design was informed by
[FreeToken](https://github.com/FlashML-org/FreeToken) at
`bd372b630a028e3faa51f4ab0ef6a98c2f2de501`, particularly its exact token radix
matching and recurrent-state snapshots at semantic boundaries. SGLang's
[Mamba radix cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/mamba_radix_cache.py)
and vLLM's
[automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)
provided corroborating exact-prefix designs.

Moonshine applies the invariant independently: token identity authorizes reuse,
while boundaries only choose checkpoint placement. Its implementation is a
bounded durable disk bundle for KDA, convolution, MLA, DSA index-key, AttnRes,
token, and directive state. It does not vendor or copy FreeToken, SGLang, or vLLM
source and does not depend on those projects at runtime.

## GPU entropy-code influence

MZG2 uses standard static rANS and a wave-coalesced renormalization structure
informed by Meta's [DietGPU](https://github.com/facebookresearch/dietgpu)
GPU ANS design. The Moonshine implementation is independent K3-specific
HIP/wave32 code; no DietGPU source is vendored or copied into this repository.
DietGPU is design prior art, not a runtime dependency.

The 2026-09-22 MiMo CPU size screen (`tests/mimo26_rans_screen.cpp`) adapts
the maintainer's local GLM byte-rANS screen and Moonshine's MZG2 symbol
ordering. The same rANS/DietGPU design acknowledgement applies; no new external
codec source was imported. Unlike the K3 format, this research candidate
preserves all 16 MXFP4 codes, including both zero encodings, and all 256 scale
bytes. It is not a K3 MZG2-compatible file format or a qualified GPU decoder.
Input bytes come from the local official `XiaomiMiMo/MiMo-V2.6-Flash-RL`
checkpoint at `3b38d063180c3e4aed9691fdc735f3d10b266ee4`; model-derived
artifacts remain separate from this repository's source license.

The 2026-09-23 test-only MiMo GPU gate (`tests/mimo26_rans_gpu_gate.cu`)
reuses that CPU histogram normalization/ordering and adapts the local
`k3_mzg2.cu` wave decoder and 32-bit checksum, extending tables to the full
16/256 alphabets. The DietGPU acknowledgement above continues to apply.
No new external codec implementation was imported. Its in-memory prototype
metadata is not a persistent MiMo format and does not modify the K3 ABI.

The same day's read-only memory investigation consulted Linux's
[VM sysctl documentation](https://kernel.org/doc/html/v6.10/admin-guide/sysctl/vm.html),
[GFP allocation documentation](https://cdn.kernel.org/doc/html/latest/core-api/mm-api.html),
and upstream v7.0 [TTM pool source](https://github.com/torvalds/linux/blob/v7.0/drivers/gpu/drm/ttm/ttm_pool.c)
to interpret actual host tracepoints. No kernel code was copied or settings
changed; upstream source is context, not a claim that Ubuntu's running kernel
is byte-identical. The local trace, not source inspection alone, identifies
the observed order-10 AMDGPU/TTM reclaim callers.

The historical standalone MZG2 bundle is a derived representation of the pinned
official Kimi K3 weights: non-routed language tensors retain exact source
BF16/F32 bytes, while routed experts retain the qualified K3 MZG2
canonicalization of redundant MXFP4 negative zero. Generated bundles are
governed by the corresponding upstream model license and are not part of this
repository's MIT-licensed source distribution. Bundle manifests preserve the
official revision, source-manifest identity, and original model-layout CRC.

K3.1 MZG2 integration and synthetic converter/resume and native identity tests
are complete. Manifests carry the source layout SHA-256 and a shared
layout-plus-profile CRC64; a generated manifest round-trips through the native
loader, and the Python/C fixture computes the same CRC. Full K3.1 conversion and
verification passed for all 92 routed layers and 82,432 experts; the verified
bundle passed the real 8K canary and natural-context gates through 63,971 tokens.
Contexts above 64K and production deployment remain open.

## Residual R-Lens speculative prefetching influence

Moonshine's Residual R-Lens speculative expert prefetchers (`k3_rlens_math.{h,c}`,
`k3_engine_rlens.inc`, `tools/k3_rlens_bench.c`, `ergo_worker_rlens.inc`,
`tools/ergo_rlens_bench.cu`, `tools/ergo_fit_r32.py`) are inspired by the
linear-lens mechanistic interpretability lineage:

- **R-Lens (RelP-modified J-Lens):** Camila Blank (`camilablank`), Agam Bhatia
  (`agam_bhatia`), and Neel Nanda,
  [R-lens: making J-lens more faithful on early layers](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers)
  (LessWrong / Alignment Forum, Aug 2026), which introduced R-Lens by applying
  RelP/LRP backward propagation rules to improve J-Lens faithfulness on early
  layers.
- **J-Lens (Jacobian Lens & Global Workspace):** Wes Gurnee et al. (Anthropic),
  [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html)
  ([arXiv:2607.15495](https://arxiv.org/abs/2607.15495),
  [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens),
  Jul 2026), which introduced the averaged Jacobian lens (J-Lens).
- **RelP (Relevance Patching / LRP):** Farnoush Rezaei Jafari, Oliver Eberle,
  Ashkan Khakzar, and Neel Nanda,
  [RelP: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching](https://arxiv.org/abs/2508.21258)
  ([FarnoushRJ/RelP](https://github.com/FarnoushRJ/RelP), Aug 2025).
- **Neuron Lens & Open R/S-Lens Catalog:** Standard Logits,
  [stdlogits/neuron-lens](https://github.com/stdlogits/neuron-lens)
  ([neuron-lens.com](https://neuron-lens.com),
  [stdlogits/rs-lenses](https://huggingface.co/stdlogits/rs-lenses), 2026),
  which pairs R-Lens with the backward-reading S-Lens across open-weights
  models.
- **Foundational Probing Lineage:**
  [Logit Lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
  (nostalgebraist, 2020) and
  [Tuned Lens](https://arxiv.org/abs/2303.08112) (Belrose et al., 2023).

Moonshine's implementation adapts this concept into a zero-backprop,
forward-only skip-prior residual transport over frozen MoE routers (`W_gate`
rather than `W_U`, collapsed to rank-0 logit-space `z_hat = c_L * z_raw + b_L`
on K3.1 and rank-32 `Logit-Res` on Ergo) for speculative NVMe I/O lookahead
with strict `0.000000` bit-exact execution: prefetched bytes only enter a
non-evicting speculative ring and are validated against the exact downstream
router before use. No external lens code or pretrained lens weights are
vendored or imported; the references above are conceptual prior art, not
runtime dependencies.

## Vendored third-party code

- `vendor/wuffs/` — Google **Wuffs** v0.4 single-file C image decoders (BMP, GIF, JPEG, PNG, TGA) used by the Mistral 5 Flash Pixtral vision encoder (`nc5f_vision.cu`) and Tencent Hy4.1-Flash SigLIP2 vision encoder (`hy41_vision.cu`) to decode OpenAI `data:image/...;base64,...` inputs with zero external image-library dependencies. Dual-licensed under the Apache License 2.0 and the MIT License; see `vendor/wuffs/LICENSE`.

## Platform dependencies

The runtime directly uses:

- AMD HIP;
- hipBLAS and hipBLASLt;
- Zstandard (`libzstd`) for the opt-in MZG1 research codec and offline screens;
- ICU's Unicode regular-expression API;
- Linux `io_uring` syscalls;
- Linux `O_DIRECT`;
- the C standard library and POSIX APIs.

Their licenses and distribution terms remain separate from this repository.

## AI assistance disclosure

The engine and its documentation were produced with strong assistance from AI
coding and review systems. The human maintainer selected the architecture,
directed experiments, reviewed changes, operated the hardware, and made
correctness and release decisions.

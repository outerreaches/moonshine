#ifndef DS41_DSPARK_H
#define DS41_DSPARK_H

#include "ds41_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native ROCm DSpark 1214 Diffusion + Markov + Confidence Drafter
 * for DeepSeek-V4.1-Flash-1214 (dspark-1214.gguf, 5.0 GiB resident).
 *
 * Architecture:
 *   - Target feature encoder: fc (Q8_0 [5120, 15360]) + enc.output_norm (eps=1e-20)
 *     from target L37/38/39 layer inputs (dsv41_hc_mean) -> per-layer SWA KV ring (W=128).
 *   - 3-layer lagged-HC DSV4.1 decoder sharing target's token_embd_bf16:
 *       * Non-causal SWA attention over [max(0, pos-127)..pos0-1] injected target KVs
 *         + ephemeral noise-block KVs [pos0..pos0+n_draft-1], shared K==V, sinks[64],
 *         uncompressed NORM RoPE (base=10000, NO YaRN), grouped wo_a + wo_b.
 *       * 128-expert Q2_K top-3 sqrtsoftplus MoE (scale=1.5, clamp=10) + Q8_0 shared expert.
 *   - Reduced draft vocab (32,768) output.weight (Q8_0) + d2t I64 mapping +
 *     chained low-rank Markov head (markov_w1/w2, rank=256) + BF16 confidence head (conf_proj).
 */

#define DS41_DSPARK_LAYERS      3u
#define DS41_DSPARK_BLOCK_SIZE  5u
#define DS41_DSPARK_DRAFT_VOCAB 32768u
#define DS41_DSPARK_MARKOV_RANK 256u
#define DS41_DSPARK_MASK_TOKEN  128799u
#define DS41_DSPARK_EXPERTS     128u
#define DS41_DSPARK_TOP_K       3u

typedef struct ds41_dspark          ds41_dspark;
typedef struct ds41_dspark_snapshot ds41_dspark_snapshot;

/* Load dspark-1214.gguf into a single contiguous GPU arena (~5.0 GiB) sharing
 * the target worker's token_embd_bf16 and HIP stream. */
bool ds41_dspark_create(ds41_dspark    **out,
                        const char      *dspark_gguf_path,
                        const uint16_t  *shared_token_embd_bf16,
                        void            *stream,
                        char            *error,
                        size_t           error_size);

void ds41_dspark_destroy(ds41_dspark *d);

/* Reset injected SWA KV ring validity (call whenever target sequence is reset). */
void ds41_dspark_reset(ds41_dspark *d);

/* Snapshot / restore SWA ring metadata (for multi-turn prefix reuse in ds41_server). */
uint32_t ds41_dspark_injected_pos(const ds41_dspark *d);

/* Exact bit-for-bit 768 KiB host snapshot of DSpark's 3-layer FP16 SWA KV ring +
 * validity bounds for decode-time preemption and resume across interleaved requests. */
bool ds41_dspark_save_snapshot(const ds41_dspark     *d,
                               ds41_dspark_snapshot **out,
                               char                  *error,
                               size_t                 error_size);
bool ds41_dspark_restore_snapshot(ds41_dspark                *d,
                                  const ds41_dspark_snapshot *snap,
                                  char                       *error,
                                  size_t                      error_size);
void ds41_dspark_snapshot_destroy(ds41_dspark_snapshot *snap);
size_t ds41_dspark_snapshot_bytes(const ds41_dspark_snapshot *snap);
bool ds41_dspark_is_device_faulted(const ds41_dspark *d);

/* Inject `count` target [L37, L38, L39] hc_mean features (device ptr [count, 15360] F32)
 * at sequence positions [pos0 .. pos0 + count - 1] into DSpark's 3-layer SWA ring. */
bool ds41_dspark_inject(ds41_dspark *d,
                        const float *target_feat_dev,
                        uint32_t     pos0,
                        uint32_t     count,
                        char        *error,
                        size_t       error_size);

/* Draft up to `n_draft` tokens (1 <= n_draft <= 5) anchored at `anchor_tok` at position `pos0`
 * (immediately following injected target KV positions [.. pos0 - 1]).
 *
 * - `p_min > 0.0f` truncates the draft chain at the first slot with conf[i] < p_min.
 * - Writes `out_draft_tokens[0 .. *out_n_emitted - 1]` (target vocabulary IDs).
 * - If `out_conf_opt != NULL`, writes confidence scores [0..n_draft-1].
 * - If `out_draft_logits_v32k_opt != NULL`, copies [*out_n_emitted, 32768] F32 final Markov-biased
 *   draft logits to host for lossless T > 0 speculative sampling (map indices via ds41_dspark_d2t()). */
bool ds41_dspark_draft(ds41_dspark *d,
                       uint32_t     anchor_tok,
                       uint32_t     pos0,
                       uint32_t     n_draft,
                       float        p_min,
                       uint32_t    *out_draft_tokens,
                       uint32_t    *out_n_emitted,
                       float       *out_conf_opt,
                       float       *out_draft_logits_v32k_opt,
                       double      *out_ms_opt,
                       char        *error,
                       size_t       error_size);

/* Host array [32768] mapping draft vocab index r -> target vocab token ID. */
const uint32_t *ds41_dspark_d2t(const ds41_dspark *d);
uint32_t        ds41_dspark_block_size(const ds41_dspark *d);

#ifdef __cplusplus
}
#endif

#endif

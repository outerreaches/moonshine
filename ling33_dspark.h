#ifndef LING33_DSPARK_H
#define LING33_DSPARK_H

#include "ling33_architecture.h"
#include "nc5f_spec_sample.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native ROCm gfx1151 DSpark Drafter for inclusionAI/Ling-3.3-flash-dspark
 * (LingV3ForCausalLMDSparkMLA):
 *   - target_proj [4096, 12288] + target_norm [4096] over target L{55, 63, 71}
 *     post-layer hidden states -> per-layer SWA-2048 absorbed MLA BF16 KV ring
 *     (3 x 2048 x 576 x 2 B = 6.75 MiB total).
 *   - 3 MoE MLA SWA-2048 layers (non-causal ENCODER_ONLY over the B=5 noise block
 *     [anchor, mask(156894), mask, mask, mask] attending to injected target KVs +
 *     noise-block KVs; 64 heads, absorbed w_kc/w_vc, head-wise sigmoid g_proj;
 *     128 routed experts top-4 group-limited 8/4 + 1 shared expert).
 *   - Supports BOTH MXFP4-routed (3.71 GiB resident) and lossless BF16 (11.97 GiB)
 *     dspark.ling33 packs via the same runtime.
 *   - Shares target's lm_head.weight (BF16 [157184, 4096]) and mask/anchor embeddings.
 *   - Chained VanillaMarkov (markov_w1/w2 [157184, 256]) + ConfidenceHead ([1, 4352]+bias)
 *     running completely on GPU with zero mid-chain host syncs.
 */

typedef struct ling33_dspark          ling33_dspark;
typedef struct ling33_dspark_snapshot ling33_dspark_snapshot;

/* Load dspark.ling33 (ROLE_DSPARK) into one contiguous GPU arena.
 * shared_lm_head_bf16_dev: target worker's device BF16 lm_head.weight [157184, 4096].
 * mask_embed_f32_host: target word_embeddings row for token 156894 ([4096] F32). */
bool ling33_dspark_create(ling33_dspark  **out,
                          const char      *dspark_pack_path,
                          const uint16_t  *shared_lm_head_bf16_dev,
                          const float     *mask_embed_f32_host,
                          void            *stream,
                          char            *error,
                          size_t           error_size);

void ling33_dspark_destroy(ling33_dspark *d);

/* Reset SWA-2048 KV ring validity (call whenever target sequence resets). */
void ling33_dspark_reset(ling33_dspark *d);

uint32_t ling33_dspark_injected_pos(const ling33_dspark *d);
bool     ling33_dspark_is_mxfp4(const ling33_dspark *d);

/* Exact 6.75 MiB snapshot / restore of SWA-2048 KV rings + validity bounds. */
size_t ling33_dspark_snapshot_bytes(void);
bool ling33_dspark_save_snapshot(const ling33_dspark     *d,
                                 ling33_dspark_snapshot **out,
                                 char                    *error,
                                 size_t                   error_size);
bool ling33_dspark_restore_snapshot(ling33_dspark                *d,
                                    const ling33_dspark_snapshot *snap,
                                    char                         *error,
                                    size_t                        error_size);
void ling33_dspark_snapshot_destroy(ling33_dspark_snapshot *snap);

/* Inject `count` target [L55; L63; L71] concatenated post-layer hidden states
 * (device ptr [count, 12288] F32) at positions [pos0 .. pos0 + count - 1]. */
bool ling33_dspark_inject(ling33_dspark *d,
                          const float   *target_feat_dev,
                          uint32_t       pos0,
                          uint32_t       count,
                          char          *error,
                          size_t         error_size);

/* Draft up to `n_draft` tokens (1 <= n_draft <= 5) anchored at `anchor_tok` at position `pos0`.
 * anchor_embed_f32_host: target word_embeddings row for anchor_tok ([4096] F32).
 * p_min > 0 truncates the draft chain at the first slot with confidence < p_min. */
bool ling33_dspark_draft(ling33_dspark *d,
                         uint32_t       anchor_tok,
                         const float   *anchor_embed_f32_host,
                         uint32_t       pos0,
                         uint32_t       n_draft,
                         float          p_min,
                         uint32_t      *out_draft_tokens,
                         uint32_t      *out_n_emitted,
                         float         *out_conf_opt,
                         double        *out_ms_opt,
                         char          *error,
                         size_t         error_size);

/* Sampled DSpark draft for lossless Leviathan et al. speculative verification (temperature > 0).
 * Populates out_draft_tokens[0..*out_n_emitted-1] and corresponding draft distributions
 * out_q_dists[0..*out_n_emitted-1] (caller must free each via nc5f_sparse_dist_free). */
bool ling33_dspark_draft_sampled(ling33_dspark    *d,
                                 uint32_t          anchor_tok,
                                 const float      *anchor_embed_f32_host,
                                 uint32_t          pos0,
                                 uint32_t          n_draft,
                                 float             p_min,
                                 float             temperature,
                                 uint32_t          top_k,
                                 float             top_p,
                                 uint64_t         *rng_state,
                                 uint32_t         *out_draft_tokens,
                                 nc5f_sparse_dist *out_q_dists,
                                 uint32_t         *out_n_emitted,
                                 float            *out_conf_opt,
                                 double           *out_ms_opt,
                                 char             *error,
                                 size_t            error_size);

#ifdef __cplusplus
}
#endif

#endif

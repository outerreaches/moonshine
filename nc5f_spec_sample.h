#ifndef NC5F_SPEC_SAMPLE_H
#define NC5F_SPEC_SAMPLE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Fast lossless speculative rejection sampling (Leviathan et al. / Chen et al.)
 * over sparse threshold-compacted vocabulary distributions (<= 4096 active
 * entries on the hot path, with exact full-vocab fallback for high-T flat tails).
 */

#define NC5F_SPEC_MAX_COMPACT 4096u

typedef struct {
    float    val;
    uint32_t id;
} nc5f_logit_cand;

typedef struct {
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint64_t rng_state;
} nc5f_sample_params;

typedef struct {
    uint32_t *ids;
    float    *probs;
    size_t    count;
    size_t    cap;
} nc5f_sparse_dist;

void nc5f_sparse_dist_free(nc5f_sparse_dist *d);

uint64_t nc5f_rng_next(uint64_t *state);
double   nc5f_rng_uniform(uint64_t *state);

/* Build normalized truncated probability distribution (temperature, top_k, top_p)
 * from pre-filtered candidates (e.g. GPU threshold-compacted logits >= max - 16*T). */
bool nc5f_sparse_dist_from_cands(const nc5f_logit_cand *cands,
                                 size_t                 cand_count,
                                 float                  max_logit,
                                 float                  temperature,
                                 uint32_t               top_k,
                                 float                  top_p,
                                 nc5f_sparse_dist      *out);

/* Full-vocabulary fallback (when compacted count > NC5F_SPEC_MAX_COMPACT or CPU tests). */
bool nc5f_sparse_dist_from_dense(const float      *logits,
                                 uint32_t          vocab,
                                 float             temperature,
                                 uint32_t          top_k,
                                 float             top_p,
                                 nc5f_sparse_dist *out);

/* Lookup probability of `token_id` in `d` (0.0f if absent). */
float nc5f_sparse_dist_prob(const nc5f_sparse_dist *d, uint32_t token_id);

/* Sample one token from `d`, optionally returning its probability. */
uint32_t nc5f_sparse_dist_sample(const nc5f_sparse_dist *d,
                                 uint64_t               *rng_state,
                                 float                  *out_prob);

/*
 * Exact lossless speculative accept/reject for one drafted token:
 *   - Accepts `draft_id` with probability min(1, p(draft_id) / q(draft_id)).
 *   - On reject, samples from normalized residual max(0, p(v) - q(v)) and
 *     stores the replacement token in *out_token.
 *   - Returns true if accepted (*out_token = draft_id), false if rejected.
 */
bool nc5f_spec_accept_or_resample(const nc5f_sparse_dist *p_target,
                                  const nc5f_sparse_dist *q_draft,
                                  uint32_t                draft_id,
                                  uint64_t               *rng_state,
                                  uint32_t               *out_token);

#ifdef __cplusplus
}
#endif

#endif

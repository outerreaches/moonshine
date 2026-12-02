#ifndef ERGO_SPECULATE_H
#define ERGO_SPECULATE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Zero-cost prompt-lookup n-gram speculative decoding helpers for Moonshine Ergo.
 *
 * Pure CPU, zero extra model weights, zero extra VRAM:
 *   - ergo_prompt_lookup_draft(): searches backward in token history (prompt +
 *     generated tokens) for the most recent suffix n-gram match (max_ngram down
 *     to min_ngram) and returns up to max_draft continuation tokens.
 *     Returns 0 immediately when no match exists (falling back to 1-token decode
 *     with zero overhead).
 *   - ergo_spec_verify_token(): exact lossless verification of one draft token
 *     against target logits (greedy argmax when temperature <= 0, exact single-draw
 *     point-mass rejection sampling when temperature > 0 — preserving the exact
 *     target marginal distribution with zero bias).
 */

#define ERGO_SPEC_MAX_DRAFT 8u
#define ERGO_SPEC_MAX_BATCH (ERGO_SPEC_MAX_DRAFT + 1u)

typedef struct {
    uint32_t max_draft;      /* 0 = disabled; 1..ERGO_SPEC_MAX_DRAFT */
    uint32_t min_ngram;      /* default 3 */
    uint32_t max_ngram;      /* default 6 */
    uint32_t search_window;  /* default 16384 most recent tokens */
} ergo_spec_config;

static inline void ergo_spec_config_init(ergo_spec_config *cfg)
{
    if (!cfg) return;
    cfg->max_draft = 0u;
    cfg->min_ngram = 3u;
    cfg->max_ngram = 6u;
    cfg->search_window = 16384u;
}

typedef struct {
    uint64_t verify_calls;
    uint64_t draft_proposed;
    uint64_t draft_accepted;
    uint64_t plain_steps;
} ergo_spec_stats;

/* Propose up to cfg->max_draft continuation tokens from history[0..history_len-1].
 * Returns number of drafted tokens (0..ERGO_SPEC_MAX_DRAFT). */
uint32_t ergo_prompt_lookup_draft(const uint32_t         *history,
                                  uint32_t                history_len,
                                  const ergo_spec_config *cfg,
                                  uint32_t               *out_draft);

/* Exact lossless single-token verification against full target logits [vocab_size].
 *   - If temperature <= 0: greedy argmax; sets *accepted = (emitted == draft_token).
 *   - If temperature > 0: exact point-mass speculative rejection sampling using
 *     top_k/top_p filtering matching ergo_worker_sample_last_logits.
 * Returns the emitted token ID (either draft_token if accepted, or a resampled
 * token from the exact residual distribution if rejected). */
uint32_t ergo_spec_verify_token(const float *logits,
                                uint32_t     vocab_size,
                                uint32_t     draft_token,
                                float        temperature,
                                float        top_p,
                                uint32_t     top_k,
                                uint64_t    *rng_state,
                                bool        *out_accepted);

/* Sample one bonus token from full target logits [vocab_size] using the exact
 * same filtering and splitmix64 PRNG as ergo_worker_sample_last_logits. */
uint32_t ergo_spec_sample_bonus(const float *logits,
                                uint32_t     vocab_size,
                                float        temperature,
                                float        top_p,
                                uint32_t     top_k,
                                uint64_t    *rng_state);

#ifdef __cplusplus
}
#endif

#endif

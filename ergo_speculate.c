#include "ergo_speculate.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t id;
    float    val;
} SpecPair;

static int cmp_spec_pair_desc(const void *a, const void *b)
{
    const SpecPair *pa = (const SpecPair *)a;
    const SpecPair *pb = (const SpecPair *)b;
    if (pa->val > pb->val) return -1;
    if (pa->val < pb->val) return 1;
    return (pa->id < pb->id) ? -1 : ((pa->id > pb->id) ? 1 : 0);
}

static uint64_t spec_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

uint32_t ergo_prompt_lookup_draft(const uint32_t         *history,
                                  uint32_t                history_len,
                                  const ergo_spec_config *cfg,
                                  uint32_t               *out_draft)
{
    if (!history || !cfg || !out_draft || cfg->max_draft == 0u) {
        return 0u;
    }
    const uint32_t max_d = (cfg->max_draft > ERGO_SPEC_MAX_DRAFT)
                               ? ERGO_SPEC_MAX_DRAFT
                               : cfg->max_draft;
    const uint32_t min_n = (cfg->min_ngram > 0u) ? cfg->min_ngram : 3u;
    uint32_t max_n = (cfg->max_ngram >= min_n) ? cfg->max_ngram : min_n;
    if (history_len <= min_n) {
        return 0u;
    }
    if (max_n >= history_len) {
        max_n = history_len - 1u;
    }

    const uint32_t win = (cfg->search_window > 0u) ? cfg->search_window : 16384u;
    const uint32_t search_start = (history_len > win) ? (history_len - win) : 0u;

    /* Search longest n-gram first (max_n down to min_n), scanning backward so
     * the most recent context occurrence takes priority. */
    for (uint32_t n = max_n; n >= min_n; --n) {
        const uint32_t *needle = history + (history_len - n);
        const uint32_t last_token = needle[n - 1u];
        /* pos + n must be < history_len so at least 1 continuation token exists. */
        if (history_len <= n + 1u) continue;
        uint32_t pos = history_len - n - 1u;
        for (;;) {
            if (history[pos + n - 1u] == last_token &&
                memcmp(history + pos, needle, (size_t)n * sizeof(uint32_t)) == 0) {
                const uint32_t avail = history_len - (pos + n);
                const uint32_t take = (avail < max_d) ? avail : max_d;
                memcpy(out_draft, history + pos + n, (size_t)take * sizeof(uint32_t));
                return take;
            }
            if (pos <= search_start) break;
            pos--;
        }
        if (n == min_n) break;
    }
    return 0u;
}

static uint32_t argmax_logits(const float *logits, uint32_t vocab_size)
{
    uint32_t best_id = 0u;
    float best_v = logits[0];
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_id = i;
        }
    }
    return best_id;
}

static uint32_t build_filtered_probs(const float *logits,
                                     uint32_t     vocab_size,
                                     float        temperature,
                                     float        top_p_in,
                                     uint32_t     top_k,
                                     SpecPair   **out_pairs,
                                     double      *out_sum_p)
{
    const float inv_temp = 1.0f / temperature;
    const float top_p = (top_p_in > 0.0f && top_p_in <= 1.0f) ? top_p_in : 1.0f;
    const uint32_t keep = (top_k > 0u && top_k < vocab_size) ? top_k : vocab_size;

    float max_l = logits[0];
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    const float cutoff = max_l - 25.0f * temperature;

    uint32_t cand = 0u;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v >= cutoff && isfinite(v)) cand++;
    }
    if (cand == 0u) {
        *out_pairs = NULL;
        *out_sum_p = 0.0;
        return 0u;
    }
    SpecPair *pairs = (SpecPair *)malloc((size_t)cand * sizeof(SpecPair));
    if (!pairs) {
        *out_pairs = NULL;
        *out_sum_p = 0.0;
        return 0u;
    }
    uint32_t w = 0u;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v >= cutoff && isfinite(v)) {
            pairs[w].id = i;
            pairs[w].val = v;
            w++;
        }
    }
    qsort(pairs, cand, sizeof(SpecPair), cmp_spec_pair_desc);
    if (keep < cand) cand = keep;

    double sum_p = 0.0;
    for (uint32_t i = 0u; i < cand; ++i) {
        const double p = exp(((double)pairs[i].val - (double)max_l) * (double)inv_temp);
        pairs[i].val = (float)p;
        sum_p += p;
    }
    if (top_p < 1.0f && sum_p > 0.0) {
        const double target = sum_p * (double)top_p;
        double cum = 0.0;
        uint32_t new_cand = 0u;
        for (uint32_t i = 0u; i < cand; ++i) {
            cum += (double)pairs[i].val;
            new_cand = i + 1u;
            if (cum >= target) break;
        }
        cand = new_cand;
        sum_p = cum;
    }
    *out_pairs = pairs;
    *out_sum_p = sum_p;
    return cand;
}

uint32_t ergo_spec_verify_token(const float *logits,
                                uint32_t     vocab_size,
                                uint32_t     draft_token,
                                float        temperature,
                                float        top_p,
                                uint32_t     top_k,
                                uint64_t    *rng_state,
                                bool        *out_accepted)
{
    if (!logits || vocab_size == 0u) {
        if (out_accepted) *out_accepted = false;
        return 0u;
    }
    if (temperature <= 0.0f) {
        const uint32_t best = argmax_logits(logits, vocab_size);
        if (out_accepted) *out_accepted = (best == draft_token);
        return best;
    }

    SpecPair *pairs = NULL;
    double sum_p = 0.0;
    const uint32_t cand = build_filtered_probs(logits, vocab_size, temperature,
                                               top_p, top_k, &pairs, &sum_p);
    if (cand == 0u || !pairs || sum_p <= 0.0) {
        free(pairs);
        const uint32_t best = argmax_logits(logits, vocab_size);
        if (out_accepted) *out_accepted = (best == draft_token);
        return best;
    }

    double w_draft = 0.0;
    for (uint32_t i = 0u; i < cand; ++i) {
        if (pairs[i].id == draft_token) {
            w_draft = (double)pairs[i].val;
            break;
        }
    }

    uint64_t dummy_rng = UINT64_C(0x123456789abcdef0);
    uint64_t *rng = rng_state ? rng_state : &dummy_rng;
    const uint64_t rbits = spec_splitmix64(rng);
    const double u_mass = ((double)(rbits >> 11u) * (1.0 / 9007199254740992.0)) * sum_p;

    if (u_mass < w_draft) {
        free(pairs);
        if (out_accepted) *out_accepted = true;
        return draft_token;
    }

    /* Rejected: u_mass - w_draft is uniform on [0, sum_p - w_draft). Sample
     * directly from the exact residual distribution (all candidates != draft). */
    const double rem_target = u_mass - w_draft;
    double acc = 0.0;
    uint32_t picked = pairs[0].id;
    bool picked_set = false;
    for (uint32_t i = 0u; i < cand; ++i) {
        if (pairs[i].id == draft_token) continue;
        picked = pairs[i].id;
        picked_set = true;
        acc += (double)pairs[i].val;
        if (acc >= rem_target) break;
    }
    if (!picked_set) {
        /* Only draft_token survived filtering (p(draft) == 1.0 within float rounding). */
        free(pairs);
        if (out_accepted) *out_accepted = true;
        return draft_token;
    }
    free(pairs);
    if (out_accepted) *out_accepted = false;
    return picked;
}

uint32_t ergo_spec_sample_bonus(const float *logits,
                                uint32_t     vocab_size,
                                float        temperature,
                                float        top_p,
                                uint32_t     top_k,
                                uint64_t    *rng_state)
{
    if (!logits || vocab_size == 0u) return 0u;
    if (temperature <= 0.0f) {
        return argmax_logits(logits, vocab_size);
    }
    SpecPair *pairs = NULL;
    double sum_p = 0.0;
    const uint32_t cand = build_filtered_probs(logits, vocab_size, temperature,
                                               top_p, top_k, &pairs, &sum_p);
    if (cand == 0u || !pairs || sum_p <= 0.0) {
        free(pairs);
        return argmax_logits(logits, vocab_size);
    }
    uint64_t dummy_rng = UINT64_C(0x123456789abcdef0);
    uint64_t *rng = rng_state ? rng_state : &dummy_rng;
    const uint64_t rbits = spec_splitmix64(rng);
    const double u_mass = ((double)(rbits >> 11u) * (1.0 / 9007199254740992.0)) * sum_p;
    double acc = 0.0;
    uint32_t picked = pairs[cand - 1u].id;
    for (uint32_t i = 0u; i < cand; ++i) {
        acc += (double)pairs[i].val;
        if (acc >= u_mass) {
            picked = pairs[i].id;
            break;
        }
    }
    free(pairs);
    return picked;
}

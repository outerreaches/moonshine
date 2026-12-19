#include "nc5f_spec_sample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void nc5f_sparse_dist_free(nc5f_sparse_dist *d)
{
    if (!d) return;
    free(d->ids);
    free(d->probs);
    d->ids = NULL;
    d->probs = NULL;
    d->count = 0u;
    d->cap = 0u;
}

static bool dist_reserve(nc5f_sparse_dist *d, size_t n)
{
    if (n <= d->cap) return true;
    size_t nc = d->cap ? d->cap * 2u : 256u;
    while (nc < n) nc *= 2u;
    uint32_t *ni = (uint32_t *)realloc(d->ids, nc * sizeof(uint32_t));
    if (!ni) return false;
    d->ids = ni;
    float *np = (float *)realloc(d->probs, nc * sizeof(float));
    if (!np) return false;
    d->probs = np;
    d->cap = nc;
    return true;
}

uint64_t nc5f_rng_next(uint64_t *state)
{
    uint64_t x = *state;
    if (x == 0u) x = UINT64_C(0x9e3779b97f4a7c15);
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

double nc5f_rng_uniform(uint64_t *state)
{
    return (double)(nc5f_rng_next(state) >> 11u) * (1.0 / 9007199254740992.0);
}

static int cmp_cand_desc(const void *a, const void *b)
{
    const nc5f_logit_cand *ca = (const nc5f_logit_cand *)a;
    const nc5f_logit_cand *cb = (const nc5f_logit_cand *)b;
    if (ca->val > cb->val) return -1;
    if (ca->val < cb->val) return  1;
    if (ca->id < cb->id)   return -1;
    if (ca->id > cb->id)   return  1;
    return 0;
}

bool nc5f_sparse_dist_from_cands(const nc5f_logit_cand *cands,
                                 size_t                 cand_count,
                                 float                  max_logit,
                                 float                  temperature,
                                 uint32_t               top_k,
                                 float                  top_p,
                                 nc5f_sparse_dist      *out)
{
    if (!out || !cands || cand_count == 0u) return false;
    out->count = 0u;

    /* Greedy degenerate case -> 100% probability on top token. */
    if (temperature <= 1e-6f) {
        size_t best = 0u;
        for (size_t i = 1u; i < cand_count; ++i) {
            if (cands[i].val > cands[best].val ||
                (cands[i].val == cands[best].val && cands[i].id < cands[best].id)) {
                best = i;
            }
        }
        if (!dist_reserve(out, 1u)) return false;
        out->ids[0] = cands[best].id;
        out->probs[0] = 1.0f;
        out->count = 1u;
        return true;
    }

    nc5f_logit_cand stack_buf[NC5F_SPEC_MAX_COMPACT];
    nc5f_logit_cand *work = stack_buf;
    bool heap = false;
    if (cand_count > NC5F_SPEC_MAX_COMPACT) {
        work = (nc5f_logit_cand *)malloc(cand_count * sizeof(nc5f_logit_cand));
        if (!work) return false;
        heap = true;
    }
    memcpy(work, cands, cand_count * sizeof(nc5f_logit_cand));
    qsort(work, cand_count, sizeof(nc5f_logit_cand), cmp_cand_desc);

    size_t keep = cand_count;
    if (top_k > 0u && top_k < keep) keep = top_k;

    const double inv_t = 1.0 / (double)temperature;
    const double peak  = (double)work[0].val > (double)max_logit ? (double)work[0].val : (double)max_logit;

    if (!dist_reserve(out, keep)) {
        if (heap) free(work);
        return false;
    }

    double sum_p = 0.0;
    for (size_t i = 0u; i < keep; ++i) {
        const double p = exp(((double)work[i].val - peak) * inv_t);
        out->ids[i] = work[i].id;
        out->probs[i] = (float)p;
        sum_p += p;
    }
    if (heap) free(work);

    if (sum_p <= 0.0) {
        out->probs[0] = 1.0f;
        out->count = 1u;
        return true;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        const double cutoff = (double)top_p * sum_p;
        double cum = 0.0;
        for (size_t i = 0u; i < keep; ++i) {
            cum += (double)out->probs[i];
            if (cum >= cutoff) {
                keep = i + 1u;
                sum_p = cum;
                break;
            }
        }
    }

    const double inv_sum = 1.0 / sum_p;
    for (size_t i = 0u; i < keep; ++i) {
        out->probs[i] = (float)((double)out->probs[i] * inv_sum);
    }
    out->count = keep;
    return true;
}

bool nc5f_sparse_dist_from_dense(const float      *logits,
                                 uint32_t          vocab,
                                 float             temperature,
                                 uint32_t          top_k,
                                 float             top_p,
                                 nc5f_sparse_dist *out)
{
    if (!logits || vocab == 0u || !out) return false;
    float max_v = logits[0];
    uint32_t max_id = 0u;
    for (uint32_t i = 1u; i < vocab; ++i) {
        if (logits[i] > max_v) { max_v = logits[i]; max_id = i; }
    }
    if (temperature <= 1e-6f) {
        nc5f_logit_cand one = { max_v, max_id };
        return nc5f_sparse_dist_from_cands(&one, 1u, max_v, temperature, top_k, top_p, out);
    }
    const float thresh = max_v - 20.0f * temperature;
    size_t cap = 1024u, n = 0u;
    nc5f_logit_cand *buf = (nc5f_logit_cand *)malloc(cap * sizeof(nc5f_logit_cand));
    if (!buf) return false;
    for (uint32_t i = 0u; i < vocab; ++i) {
        if (logits[i] >= thresh) {
            if (n == cap) {
                cap *= 2u;
                nc5f_logit_cand *nb = (nc5f_logit_cand *)realloc(buf, cap * sizeof(nc5f_logit_cand));
                if (!nb) { free(buf); return false; }
                buf = nb;
            }
            buf[n].val = logits[i];
            buf[n].id  = i;
            n++;
        }
    }
    const bool ok = nc5f_sparse_dist_from_cands(buf, n, max_v, temperature, top_k, top_p, out);
    free(buf);
    return ok;
}

float nc5f_sparse_dist_prob(const nc5f_sparse_dist *d, uint32_t token_id)
{
    if (!d) return 0.0f;
    for (size_t i = 0u; i < d->count; ++i) {
        if (d->ids[i] == token_id) return d->probs[i];
    }
    return 0.0f;
}

uint32_t nc5f_sparse_dist_sample(const nc5f_sparse_dist *d,
                                 uint64_t               *rng_state,
                                 float                  *out_prob)
{
    if (!d || d->count == 0u) {
        if (out_prob) *out_prob = 0.0f;
        return 0u;
    }
    if (d->count == 1u) {
        if (out_prob) *out_prob = d->probs[0];
        return d->ids[0];
    }
    const double u = nc5f_rng_uniform(rng_state);
    double acc = 0.0;
    for (size_t i = 0u; i < d->count; ++i) {
        acc += (double)d->probs[i];
        if (u < acc) {
            if (out_prob) *out_prob = d->probs[i];
            return d->ids[i];
        }
    }
    if (out_prob) *out_prob = d->probs[d->count - 1u];
    return d->ids[d->count - 1u];
}

bool nc5f_spec_accept_or_resample(const nc5f_sparse_dist *p_target,
                                  const nc5f_sparse_dist *q_draft,
                                  uint32_t                draft_id,
                                  uint64_t               *rng_state,
                                  uint32_t               *out_token)
{
    const double p_x = (double)nc5f_sparse_dist_prob(p_target, draft_id);
    const double q_x = (double)nc5f_sparse_dist_prob(q_draft, draft_id);

    if (q_x > 0.0 && p_x >= q_x) {
        *out_token = draft_id;
        return true;
    }
    if (q_x > 0.0 && p_x > 0.0) {
        const double u = nc5f_rng_uniform(rng_state);
        if (u * q_x <= p_x) {
            *out_token = draft_id;
            return true;
        }
    }

    /* Rejected: sample from residual r(v) = max(0, p_target(v) - q_draft(v)). */
    double res_sum = 0.0;
    const size_t n = p_target->count;
    double stack_res[NC5F_SPEC_MAX_COMPACT];
    double *res = stack_res;
    bool heap = false;
    if (n > NC5F_SPEC_MAX_COMPACT) {
        res = (double *)malloc(n * sizeof(double));
        if (!res) {
            *out_token = nc5f_sparse_dist_sample(p_target, rng_state, NULL);
            return false;
        }
        heap = true;
    }
    for (size_t i = 0u; i < n; ++i) {
        const double pv = (double)p_target->probs[i];
        const double qv = (double)nc5f_sparse_dist_prob(q_draft, p_target->ids[i]);
        const double r = (pv > qv) ? (pv - qv) : 0.0;
        res[i] = r;
        res_sum += r;
    }

    if (res_sum <= 1e-12) {
        if (heap) free(res);
        *out_token = nc5f_sparse_dist_sample(p_target, rng_state, NULL);
        return false;
    }

    const double target = nc5f_rng_uniform(rng_state) * res_sum;
    double acc = 0.0;
    uint32_t chosen = p_target->ids[n - 1u];
    for (size_t i = 0u; i < n; ++i) {
        if (res[i] <= 0.0) continue;
        acc += res[i];
        if (target < acc) {
            chosen = p_target->ids[i];
            break;
        }
    }
    if (heap) free(res);
    *out_token = chosen;
    return false;
}

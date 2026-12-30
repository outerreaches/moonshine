#include "nc5f_spec_sample.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool run_dist_gate(const char *name,
                          const float *p_logits,
                          const float *q_logits,
                          uint32_t     vocab,
                          float        temp,
                          uint32_t     top_k,
                          float        top_p,
                          int          trials,
                          bool         expect_match)
{
    nc5f_sparse_dist p = {0}, q = {0};
    if (!nc5f_sparse_dist_from_dense(p_logits, vocab, temp, top_k, top_p, &p) ||
        !nc5f_sparse_dist_from_dense(q_logits, vocab, temp, top_k, top_p, &q)) {
        fprintf(stderr, "FAIL [%s]: dist build failed\n", name);
        return false;
    }

    uint64_t rng = UINT64_C(0x123456789abcdef0);
    int *counts = (int *)calloc(vocab, sizeof(int));
    int accepts = 0;
    for (int t = 0; t < trials; ++t) {
        const uint32_t x = nc5f_sparse_dist_sample(&q, &rng, NULL);
        uint32_t out = 0u;
        if (nc5f_spec_accept_or_resample(&p, &q, x, &rng, &out)) accepts++;
        counts[out]++;
    }

    /* Compare empirical distribution against exact p_target (TV distance + chi-square). */
    double tv = 0.0;
    double chi2 = 0.0;
    int df = 0;
    for (uint32_t i = 0u; i < vocab; ++i) {
        const double emp = (double)counts[i] / (double)trials;
        const double exp_p = (double)nc5f_sparse_dist_prob(&p, i);
        tv += 0.5 * fabs(emp - exp_p);
        if (exp_p * trials >= 5.0) {
            const double diff = (double)counts[i] - exp_p * trials;
            chi2 += (diff * diff) / (exp_p * trials);
            df++;
        } else if (exp_p == 0.0 && counts[i] > 0) {
            fprintf(stderr, "FAIL [%s]: sampled zero-prob token %u (%d times)!\n", name, i, counts[i]);
            free(counts);
            nc5f_sparse_dist_free(&p);
            nc5f_sparse_dist_free(&q);
            return false;
        }
    }
    free(counts);
    nc5f_sparse_dist_free(&p);
    nc5f_sparse_dist_free(&q);

    const bool pass = expect_match ? (tv < 0.008) : (tv > 0.05);
    printf("%s [%s]: trials=%d accept=%.1f%% TV=%.5f chi2=%.1f (df=%d)\n",
           pass ? "PASS" : "FAIL", name, trials, 100.0 * accepts / trials, tv, chi2, df);
    return pass;
}

static bool ref_linear_accept_or_resample(const nc5f_sparse_dist *p_target,
                                          const nc5f_sparse_dist *q_draft,
                                          uint32_t                draft_id,
                                          uint64_t               *rng_state,
                                          uint32_t               *out_token)
{
    const double p_x = (double)nc5f_sparse_dist_prob(p_target, draft_id);
    const double q_x = (double)nc5f_sparse_dist_prob(q_draft, draft_id);
    if (q_x > 0.0 && p_x >= q_x) { *out_token = draft_id; return true; }
    if (q_x > 0.0 && p_x > 0.0) {
        if (nc5f_rng_uniform(rng_state) * q_x <= p_x) { *out_token = draft_id; return true; }
    }
    const size_t n = p_target->count;
    double *res = (double *)malloc(n * sizeof(double));
    double res_sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double pv = (double)p_target->probs[i];
        const double qv = (double)nc5f_sparse_dist_prob(q_draft, p_target->ids[i]);
        res[i] = (pv > qv) ? (pv - qv) : 0.0;
        res_sum += res[i];
    }
    if (res_sum <= 1e-12) {
        free(res);
        *out_token = nc5f_sparse_dist_sample(p_target, rng_state, NULL);
        return false;
    }
    const double target = nc5f_rng_uniform(rng_state) * res_sum;
    double acc = 0.0;
    uint32_t chosen = p_target->ids[n - 1u];
    for (size_t i = 0u; i < n; ++i) {
        if (res[i] <= 0.0) continue;
        acc += res[i];
        if (target < acc) { chosen = p_target->ids[i]; break; }
    }
    free(res);
    *out_token = chosen;
    return false;
}

static bool test_large_support_exact_parity(void)
{
    /* Exercise O(N+M) lookup table, small-n crossover guard, duplicate-ID precedence, and >2^20 fallback */
    static const struct {
        const char *label;
        size_t      p_n;
        size_t      q_n;
        uint32_t    id_stride;
        uint32_t    id_base;
        bool        dup_q;
    } kCases[] = {
        { "large_table_157k",  2048u, 2048u, 73u, 0u,          false },
        { "small_n_guard",       16u, 4114u, 37u, 0u,          false },
        { "dup_q_precedence",   512u,  512u, 11u, 0u,          true  },
        { "id_over_1M_fallback",512u,  512u,  7u, (1u << 20),  false },
    };

    for (size_t c = 0u; c < sizeof(kCases) / sizeof(kCases[0]); ++c) {
        const size_t pn = kCases[c].p_n;
        const size_t qn = kCases[c].q_n;
        nc5f_sparse_dist p = { (uint32_t *)malloc(pn * 4u), (float *)malloc(pn * 4u), pn, pn };
        nc5f_sparse_dist q = { (uint32_t *)malloc(qn * 4u), (float *)malloc(qn * 4u), qn, qn };
        double ps = 0.0, qs = 0.0;
        for (size_t i = 0u; i < pn; ++i) {
            p.ids[i]   = kCases[c].id_base + (uint32_t)((i * kCases[c].id_stride) % 157184u);
            p.probs[i] = (float)(1.0 / (double)(i + 5u));
            ps += p.probs[i];
        }
        for (size_t i = 0u; i < qn; ++i) {
            q.ids[i]   = kCases[c].id_base + (uint32_t)(((i + 3u) * kCases[c].id_stride) % 157184u);
            if (kCases[c].dup_q && i > 0u && (i % 17u) == 0u) q.ids[i] = q.ids[0];
            q.probs[i] = (float)(1.0 / (double)(i + 3u));
            qs += q.probs[i];
        }
        for (size_t i = 0u; i < pn; ++i) p.probs[i] = (float)(p.probs[i] / ps);
        for (size_t i = 0u; i < qn; ++i) q.probs[i] = (float)(q.probs[i] / qs);

        for (int trial = 0; trial < 32; ++trial) {
            uint64_t r1 = UINT64_C(0x9e3779b97f4a7c15) ^ (uint64_t)(c * 1000u + (size_t)trial + 1u);
            uint64_t r2 = r1;
            const uint32_t draft_id = q.ids[(size_t)trial % qn];
            uint32_t t1 = 0u, t2 = 0u;
            const bool a1 = nc5f_spec_accept_or_resample(&p, &q, draft_id, &r1, &t1);
            const bool a2 = ref_linear_accept_or_resample(&p, &q, draft_id, &r2, &t2);
            if (a1 != a2 || t1 != t2 || r1 != r2) {
                fprintf(stderr, "FAIL [%s] trial=%d: fast=(%d,%u,%llu) ref=(%d,%u,%llu)\n",
                        kCases[c].label, trial, a1, t1, (unsigned long long)r1,
                        a2, t2, (unsigned long long)r2);
                nc5f_sparse_dist_free(&p);
                nc5f_sparse_dist_free(&q);
                return false;
            }
        }
        nc5f_sparse_dist_free(&p);
        nc5f_sparse_dist_free(&q);
        printf("PASS [residual parity: %s]: 32/32 bit-exact (accept, token, rng)\n", kCases[c].label);
    }
    return true;
}

static int ref_cmp_cand_desc(const void *a, const void *b)
{
    const nc5f_logit_cand *ca = (const nc5f_logit_cand *)a;
    const nc5f_logit_cand *cb = (const nc5f_logit_cand *)b;
    if (ca->val > cb->val) return -1;
    if (ca->val < cb->val) return  1;
    if (ca->id < cb->id)   return -1;
    if (ca->id > cb->id)   return  1;
    return 0;
}

static bool test_radix_sort_exact_parity(void)
{
    /* Verify 3-pass radix sort (>=2048 finite ascending IDs) matches the qsort fallback path
     * byte-for-byte on ties, signed zeros (+/-0.0f), and negative/positive floats. */
    const size_t N = 4096u;
    nc5f_logit_cand *cands    = (nc5f_logit_cand *)malloc(N * sizeof *cands);
    nc5f_logit_cand *shuffled = (nc5f_logit_cand *)malloc(N * sizeof *shuffled);
    nc5f_logit_cand *ref      = (nc5f_logit_cand *)malloc(N * sizeof *ref);
    if (!cands || !shuffled || !ref) { free(cands); free(shuffled); free(ref); return false; }

    uint64_t rng = UINT64_C(0x20261230abcdef01);
    float max_l = -1e30f;
    for (size_t i = 0u; i < N; ++i) {
        float v = 0.0f;
        if (i % 64u == 0u)      v =  0.0f;
        else if (i % 64u == 1u) v = -0.0f;
        else if (i % 16u == 0u) v =  2.5f;
        else if (i % 16u == 1u) v = -2.5f;
        else                    v = (float)(nc5f_rng_uniform(&rng) * 20.0 - 10.0);
        cands[i].id  = (uint32_t)(i * 37u);
        cands[i].val = v;
        if (v > max_l) max_l = v;
    }
    /* Reversed copy forces qsort fallback inside nc5f_sparse_dist_from_cands (non-ascending IDs). */
    for (size_t i = 0u; i < N; ++i) shuffled[i] = cands[N - 1u - i];
    memcpy(ref, cands, N * sizeof *ref);
    qsort(ref, N, sizeof *ref, ref_cmp_cand_desc);

    nc5f_sparse_dist got_radix = {0}, got_qsort = {0};
    if (!nc5f_sparse_dist_from_cands(cands, N, max_l, 1.25f, 0u, 1.0f, &got_radix) ||
        !nc5f_sparse_dist_from_cands(shuffled, N, max_l, 1.25f, 0u, 1.0f, &got_qsort) ||
        got_radix.count != N || got_qsort.count != N) {
        fprintf(stderr, "FAIL [radix parity]: build failed\n");
        nc5f_sparse_dist_free(&got_radix);
        nc5f_sparse_dist_free(&got_qsort);
        free(cands); free(shuffled); free(ref);
        return false;
    }
    for (size_t i = 0u; i < N; ++i) {
        if (got_radix.ids[i] != ref[i].id || got_radix.ids[i] != got_qsort.ids[i] ||
            memcmp(&got_radix.probs[i], &got_qsort.probs[i], sizeof(float)) != 0) {
            fprintf(stderr, "FAIL [radix parity] idx=%zu: radix=(%u,%.8g) qsort=(%u,%.8g) ref_id=%u\n",
                    i, got_radix.ids[i], got_radix.probs[i],
                    got_qsort.ids[i], got_qsort.probs[i], ref[i].id);
            nc5f_sparse_dist_free(&got_radix);
            nc5f_sparse_dist_free(&got_qsort);
            free(cands); free(shuffled); free(ref);
            return false;
        }
    }
    nc5f_sparse_dist_free(&got_radix);
    nc5f_sparse_dist_free(&got_qsort);
    free(cands);
    free(shuffled);
    free(ref);
    printf("PASS [radix sort parity]: 4096-cand radix vs qsort fallback 100%% byte-exact (ids & probs)\n");
    return true;
}

int main(void)
{
    const float p1[16] = { 4.2f, 3.8f, 3.1f, 2.5f, 1.9f, 1.0f, 0.2f, -1.0f,
                          -2.0f, -3.0f, -4.0f, -5.0f, -6.0f, -7.0f, -8.0f, -9.0f };
    /* Mismatched draft q1 (sharper/shifted) */
    const float q1[16] = { 3.5f, 4.4f, 2.0f, 3.2f, 0.5f, 2.1f, 1.4f, 0.1f,
                          -1.5f, -2.5f, -3.5f, -4.5f, -5.5f, -6.5f, -7.5f, -8.5f };
    /* Badly shifted draft q2 (tests heavy rejection + residual path) */
    const float q2[16] = { 0.5f, 0.8f, 1.2f, 4.8f, 4.1f, 3.9f, 3.0f, 2.0f,
                           1.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f };

    if (!run_dist_gate("T=0.6 top_p=0.95 top_k=8 (shifted q1)", p1, q1, 16u, 0.6f, 8u, 0.95f, 200000, true)) return 1;
    if (!run_dist_gate("T=1.0 top_p=0.90 top_k=0 (heavy reject q2)", p1, q2, 16u, 1.0f, 0u, 0.90f, 200000, true)) return 1;
    if (!run_dist_gate("T=0.8 identical p==q (100% accept)", p1, p1, 16u, 0.8f, 0u, 0.95f, 200000, true)) return 1;
    if (!test_large_support_exact_parity()) return 1;
    if (!test_radix_sort_exact_parity()) return 1;

    /* Negative control: verify wrong target distribution fails TV gate! */
    nc5f_sparse_dist p_true = {0}, p_wrong = {0};
    nc5f_sparse_dist_from_dense(p1, 16u, 0.6f, 8u, 0.95f, &p_true);
    nc5f_sparse_dist_from_dense(q2, 16u, 0.6f, 8u, 0.95f, &p_wrong);
    double ctrl_tv = 0.0;
    for (uint32_t i = 0u; i < 16u; ++i) {
        ctrl_tv += 0.5 * fabs((double)nc5f_sparse_dist_prob(&p_true, i) - (double)nc5f_sparse_dist_prob(&p_wrong, i));
    }
    nc5f_sparse_dist_free(&p_true);
    nc5f_sparse_dist_free(&p_wrong);
    if (ctrl_tv <= 0.30) {
        fprintf(stderr, "FAIL [negative control]: ctrl_tv=%.4f too small\n", ctrl_tv);
        return 1;
    }
    printf("PASS [negative control]: wrong distribution TV=%.4f cleanly separated\n", ctrl_tv);
    printf("ALL NC5F SPEC SAMPLE TESTS PASSED\n");
    return 0;
}

#include "nc5f_spec_sample.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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

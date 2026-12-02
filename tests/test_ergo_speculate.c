#include "ergo_speculate.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void test_ngram_draft(void)
{
    ergo_spec_config cfg;
    ergo_spec_config_init(&cfg);
    cfg.max_draft = 4u;
    cfg.min_ngram = 3u;
    cfg.max_ngram = 5u;

    uint32_t out[ERGO_SPEC_MAX_DRAFT];

    /* 1. Disabled returns 0. */
    ergo_spec_config off = cfg;
    off.max_draft = 0u;
    const uint32_t hist1[] = {10, 20, 30, 40, 50, 10, 20, 30};
    assert(ergo_prompt_lookup_draft(hist1, 8u, &off, out) == 0u);

    /* 2. Exact 3-gram match returns continuation [40, 50, 10, 20]. */
    uint32_t n = ergo_prompt_lookup_draft(hist1, 8u, &cfg, out);
    assert(n == 4u);
    assert(out[0] == 40u && out[1] == 50u && out[2] == 10u && out[3] == 20u);

    /* 3. Most recent match wins over earlier match of same length. */
    const uint32_t hist2[] = {1, 2, 3, 99, 98, 1, 2, 3, 77, 76, 75, 1, 2, 3};
    n = ergo_prompt_lookup_draft(hist2, 14u, &cfg, out);
    assert(n == 4u);
    assert(out[0] == 77u && out[1] == 76u && out[2] == 75u && out[3] == 1u);

    /* 4. Longer n-gram match takes priority over shorter recent match. */
    const uint32_t hist3[] = {1, 2, 3, 4, 88, 87, 9, 2, 3, 4, 66, 65, 1, 2, 3, 4};
    n = ergo_prompt_lookup_draft(hist3, 16u, &cfg, out);
    assert(n == 4u);
    assert(out[0] == 88u && out[1] == 87u && out[2] == 9u && out[3] == 2u);

    /* 5. No match returns 0 cleanly. */
    const uint32_t hist4[] = {1, 2, 3, 4, 5, 6, 7, 8};
    assert(ergo_prompt_lookup_draft(hist4, 8u, &cfg, out) == 0u);
}

static void test_verify_greedy_and_stochastic(void)
{
    /* Greedy exactness */
    const float logits[4] = {1.0f, 3.5f, 2.0f, 0.5f};
    bool acc = false;
    uint32_t t = ergo_spec_verify_token(logits, 4u, 1u, 0.0f, 1.0f, 0u, NULL, &acc);
    assert(acc && t == 1u);
    t = ergo_spec_verify_token(logits, 4u, 2u, 0.0f, 1.0f, 0u, NULL, &acc);
    assert(!acc && t == 1u);

    /* Stochastic exactness: verify marginal distribution matches softmax(logits/T)
     * across 400,000 draws regardless of which draft token is proposed! */
    const float sl[4] = {0.5f, 1.2f, -0.3f, 0.8f};
    double expected[4], z = 0.0;
    for (int i = 0; i < 4; ++i) { expected[i] = exp((double)sl[i]); z += expected[i]; }
    for (int i = 0; i < 4; ++i) expected[i] /= z;

    for (uint32_t draft = 0u; draft < 4u; ++draft) {
        uint64_t rng = UINT64_C(0xdeadbeef12345678) + draft;
        uint64_t counts[4] = {0, 0, 0, 0};
        uint64_t accepts = 0u;
        const uint64_t N = 200000u;
        for (uint64_t i = 0u; i < N; ++i) {
            bool a = false;
            uint32_t tok = ergo_spec_verify_token(sl, 4u, draft, 1.0f, 1.0f, 0u, &rng, &a);
            assert(tok < 4u);
            counts[tok]++;
            if (a) {
                assert(tok == draft);
                accepts++;
            } else {
                assert(tok != draft);
            }
        }
        assert(fabs((double)accepts / (double)N - expected[draft]) < 0.005);
        for (int k = 0; k < 4; ++k) {
            const double obs = (double)counts[k] / (double)N;
            assert(fabs(obs - expected[k]) < 0.005);
        }
    }
}

int main(void)
{
    test_ngram_draft();
    test_verify_greedy_and_stochastic();
    printf("test_ergo_speculate: OK (n-gram draft + lossless greedy/stochastic verify)\n");
    return 0;
}

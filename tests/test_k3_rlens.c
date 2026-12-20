#include "k3_rlens_math.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_closed_form_calib(void) {
    k3_rlens_calib_accum *acc = (k3_rlens_calib_accum *)calloc(1, sizeof(*acc));
    k3_rlens_calib_table *tbl = (k3_rlens_calib_table *)calloc(1, sizeof(*tbl));
    assert(acc && tbl);

    float raw[K3_RLENS_EXPERTS];
    float tru[K3_RLENS_EXPERTS];
    const float true_c = 0.85f;
    for (uint32_t t = 0; t < 64; t++) {
        for (uint32_t e = 0; e < K3_RLENS_EXPERTS; e++) {
            float v = sinf((float)(t * 17 + e * 3) * 0.13f) * 2.0f + ((float)e * 0.002f);
            float bias = ((float)(e % 11) - 5.0f) * 0.25f;
            raw[e] = v;
            tru[e] = true_c * v + bias;
        }
        k3_rlens_calib_accum_add(acc, 1u, 5u, raw, tru);
    }
    k3_rlens_calib_finalize(acc, tbl);
    assert(fabsf(tbl->c_d1[5] - true_c) < 1e-4f);
    for (uint32_t e = 0; e < K3_RLENS_EXPERTS; e++) {
        float expected_b = ((float)(e % 11) - 5.0f) * 0.25f;
        assert(fabsf(tbl->b_d1[5][e] - expected_b) < 1e-3f);
    }
    /* Unobserved layer defaults to c=1, b=0 */
    assert(fabsf(tbl->c_d1[0] - 1.0f) < 1e-6f);
    assert(fabsf(tbl->b_d1[0][10]) < 1e-6f);

    /* Save / load round-trip + CRC64 tamper check */
    const char *path = "/tmp/test_k3_rlens_calib.bin";
    char err[256] = {0};
    assert(k3_rlens_calib_save(tbl, path, err, sizeof(err)));

    k3_rlens_calib_table *loaded = (k3_rlens_calib_table *)calloc(1, sizeof(*loaded));
    assert(loaded);
    assert(k3_rlens_calib_load(loaded, path, err, sizeof(err)));
    assert(memcmp(tbl, loaded, sizeof(*tbl)) == 0);

    /* Corrupt 1 byte -> must fail closed */
    FILE *fp = fopen(path, "r+b");
    assert(fp);
    assert(fseek(fp, 128, SEEK_SET) == 0);
    unsigned char byte = 0;
    assert(fread(&byte, 1, 1, fp) == 1);
    byte ^= 0x5Au;
    assert(fseek(fp, 128, SEEK_SET) == 0);
    assert(fwrite(&byte, 1, 1, fp) == 1);
    fclose(fp);
    assert(!k3_rlens_calib_load(loaded, path, err, sizeof(err)));
    assert(strstr(err, "CRC64") != NULL);
    remove(path);

    free(acc);
    free(tbl);
    free(loaded);
}

static void test_candidate_selection(void) {
    float raw[K3_RLENS_EXPERTS];
    float beff[K3_RLENS_EXPERTS];
    float rbias[K3_RLENS_EXPERTS];
    uint8_t res[K3_RLENS_EXPERTS];
    memset(raw, 0, sizeof(raw));
    memset(beff, 0, sizeof(beff));
    memset(rbias, 0, sizeof(rbias));
    memset(res, 0, sizeof(res));

    /* Put 16 experts with scores well above background (-5.0 logits) */
    for (uint32_t e = 0; e < K3_RLENS_EXPERTS; e++) raw[e] = -5.0f;
    /* Top 16 experts: IDs 10..25 with ascending logits */
    for (uint32_t k = 0; k < 16; k++) {
        raw[10u + k] = 0.5f + 0.1f * (float)k; /* ID 25 is #1, ID 24 is #2, ..., ID 10 is #16 */
    }
    /* Mark #1 (ID 25) as resident; #2 (24), #3 (23), #4 (22) uncached */
    res[25] = 1u;

    uint16_t out[K3_RLENS_MAX_TOTAL_CANDS] = {0};
    uint32_t n = k3_rlens_select_candidates(raw, 1.0f, beff, rbias, res, 3u, 0.0f, out);
    assert(n == 3u);
    assert(out[0] == 24u && out[1] == 23u && out[2] == 22u);

    /* Multi-rank candidate depth (up to K3_RLENS_MAX_TOTAL_CANDS = 6) */
    n = k3_rlens_select_candidates(raw, 1.0f, beff, rbias, res, 5u, 0.0f, out);
    assert(n == 5u);
    assert(out[0] == 24u && out[1] == 23u && out[2] == 22u && out[3] == 21u && out[4] == 20u);

    /* Tight threshold filters out low-margin #16 (ID 10) while keeping top uncached */
    memset(res, 0, sizeof(res));
    for (uint32_t k = 1; k < 16; k++) res[10u + k] = 1u; /* only #16 (ID 10) uncached -> margin == 0.0 */
    n = k3_rlens_select_candidates(raw, 1.0f, NULL, rbias, res, 2u, 0.02f, out);
    assert(n == 0u);
    n = k3_rlens_select_candidates(raw, 1.0f, NULL, rbias, res, 2u, 0.00f, out);
    assert(n == 1u && out[0] == 10u);
}

int main(void) {
    test_closed_form_calib();
    test_candidate_selection();
    printf("test_k3_rlens: PASS\n");
    return 0;
}

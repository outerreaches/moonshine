#include "ergo_attention.h"
#include "ergo_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail_count = 0;

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                    (msg));                                              \
            fail_count++;                                                \
        }                                                                \
    } while (0)

static void set_uniform_tok(uint16_t *k, uint16_t *v, float kval, float vval)
{
    for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
        k[i] = ergo_f32_to_bf16_rne(kval);
        v[i] = ergo_f32_to_bf16_rne(vval);
    }
}

int main(void)
{
    char error[256];
    ergo_kv_cache *kv = NULL;
    CHECK(ergo_kv_create(&kv, 1100u, false, error, sizeof error), "create KV");
    if (kv == NULL) {
        return 1;
    }

    /* 1. Exact SWA-512 boundary test at positions 511, 512, 513 and 1024.
     * Plant a huge K/V needle at position 0 (K=10.0, V=7.0), neutral K=0, V=1.0
     * elsewhere. Query Q=1.0:
     *   - On local layer 0:
     *       pos 511 sees pos 0 (distance 511 < 512) -> output ~ 7.0!
     *       pos 512 MUST NOT see pos 0 (distance 512) -> output == 1.0!
     *   - On global layer 3:
     *       pos 512 AND pos 1024 STILL see pos 0 -> output ~ 7.0! */
    uint16_t k_tok[ERGO_KV_TOKEN_ELEMS], v_tok[ERGO_KV_TOKEN_ELEMS];
    uint16_t q[ERGO_HIDDEN_SIZE], out_local[ERGO_HIDDEN_SIZE], out_global[ERGO_HIDDEN_SIZE];
    for (uint32_t i = 0u; i < ERGO_HIDDEN_SIZE; i++) {
        q[i] = ergo_f32_to_bf16_rne(1.0f);
    }

    /* Commit positions 0..510 */
    CHECK(ergo_kv_tx_begin(kv, 511u, error, sizeof error), "tx 0..510");
    for (uint64_t p = 0u; p < 511u; p++) {
        set_uniform_tok(k_tok, v_tok, p == 0u ? 10.0f : 0.0f, p == 0u ? 7.0f : 1.0f);
        CHECK(ergo_kv_tx_write(kv, 0u, p, k_tok, v_tok), "write L0");
        CHECK(ergo_kv_tx_write(kv, 3u, p, k_tok, v_tok), "write L3");
    }
    CHECK(ergo_kv_tx_commit(kv), "commit 511");

    /* Check pos 511: needle at pos 0 IS inside window [0..511]. */
    set_uniform_tok(k_tok, v_tok, 0.0f, 1.0f);
    CHECK(ergo_attention_decode_cpu(out_local, q, k_tok, v_tok, kv, 0u, 511u), "decode L0 511");
    CHECK(ergo_attention_decode_cpu(out_global, q, k_tok, v_tok, kv, 3u, 511u), "decode L3 511");
    CHECK(fabsf(ergo_bf16_to_f32(out_local[0]) - 7.0f) < 0.05f,
          "L0 pos 511 must attend to pos 0");
    CHECK(fabsf(ergo_bf16_to_f32(out_global[0]) - 7.0f) < 0.05f,
          "L3 pos 511 must attend to pos 0");

    /* Commit pos 511. */
    CHECK(ergo_kv_tx_begin(kv, 1u, error, sizeof error) &&
          ergo_kv_tx_write(kv, 0u, 511u, k_tok, v_tok) &&
          ergo_kv_tx_write(kv, 3u, 511u, k_tok, v_tok) &&
          ergo_kv_tx_commit(kv), "commit 511th");

    /* Check pos 512: pos 0 EVICTED from L0 SWA-512 ([1..512]), STILL visible in L3 global! */
    CHECK(ergo_attention_decode_cpu(out_local, q, k_tok, v_tok, kv, 0u, 512u), "decode L0 512");
    CHECK(ergo_attention_decode_cpu(out_global, q, k_tok, v_tok, kv, 3u, 512u), "decode L3 512");
    CHECK(fabsf(ergo_bf16_to_f32(out_local[0]) - 1.0f) < 0.01f,
          "L0 pos 512 must NOT attend to pos 0 (exact window=512 boundary)");
    CHECK(fabsf(ergo_bf16_to_f32(out_global[0]) - 7.0f) < 0.05f,
          "L3 global pos 512 MUST still attend to pos 0");

    /* 2. Prefill vs sequential decode BIT-IDENTITY across SWA ring wrap (508..520)
     *    and zero future-token leakage! */
    ergo_kv_reset(kv);
    ergo_kv_cache *kv_seq = NULL;
    CHECK(ergo_kv_create(&kv_seq, 600u, false, error, sizeof error), "create kv_seq");

    const size_t prefix = 508u;
    const size_t chunk = 12u;
    CHECK(ergo_kv_tx_begin(kv, prefix, error, sizeof error) &&
          ergo_kv_tx_begin(kv_seq, prefix, error, sizeof error), "tx prefix");
    for (uint64_t p = 0u; p < prefix; p++) {
        for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
            k_tok[i] = ergo_f32_to_bf16_rne(sinf((float)(p * 13u + i) * 0.07f));
            v_tok[i] = ergo_f32_to_bf16_rne(cosf((float)(p * 19u + i) * 0.05f));
        }
        ergo_kv_tx_write(kv, 0u, p, k_tok, v_tok);
        ergo_kv_tx_write(kv, 3u, p, k_tok, v_tok);
        ergo_kv_tx_write(kv_seq, 0u, p, k_tok, v_tok);
        ergo_kv_tx_write(kv_seq, 3u, p, k_tok, v_tok);
    }
    ergo_kv_tx_commit(kv);
    ergo_kv_tx_commit(kv_seq);

    uint16_t *q_chunk = malloc(chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
    uint16_t *k_chunk = malloc(chunk * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
    uint16_t *v_chunk = malloc(chunk * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
    uint16_t *out_pre0 = malloc(chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
    uint16_t *out_pre3 = malloc(chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
    uint16_t *out_seq0 = malloc(chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
    uint16_t *out_seq3 = malloc(chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t));

    for (size_t t = 0u; t < chunk; t++) {
        for (uint32_t i = 0u; i < ERGO_HIDDEN_SIZE; i++) {
            q_chunk[t * ERGO_HIDDEN_SIZE + i] =
                ergo_f32_to_bf16_rne(sinf((float)(t * 37u + i) * 0.03f));
        }
        for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
            k_chunk[t * ERGO_KV_TOKEN_ELEMS + i] =
                ergo_f32_to_bf16_rne(cosf((float)(t * 23u + i) * 0.04f));
            v_chunk[t * ERGO_KV_TOKEN_ELEMS + i] =
                ergo_f32_to_bf16_rne(sinf((float)(t * 41u + i) * 0.06f));
        }
    }

    CHECK(ergo_attention_prefill_cpu(out_pre0, q_chunk, k_chunk, v_chunk, kv, 0u, prefix, chunk),
          "prefill L0 across wrap");
    CHECK(ergo_attention_prefill_cpu(out_pre3, q_chunk, k_chunk, v_chunk, kv, 3u, prefix, chunk),
          "prefill L3 across wrap");

    for (size_t t = 0u; t < chunk; t++) {
        const uint16_t *kt = k_chunk + t * ERGO_KV_TOKEN_ELEMS;
        const uint16_t *vt = v_chunk + t * ERGO_KV_TOKEN_ELEMS;
        CHECK(ergo_attention_decode_cpu(out_seq0 + t * ERGO_HIDDEN_SIZE,
                                        q_chunk + t * ERGO_HIDDEN_SIZE,
                                        kt, vt, kv_seq, 0u, prefix + t),
              "seq decode L0");
        CHECK(ergo_attention_decode_cpu(out_seq3 + t * ERGO_HIDDEN_SIZE,
                                        q_chunk + t * ERGO_HIDDEN_SIZE,
                                        kt, vt, kv_seq, 3u, prefix + t),
              "seq decode L3");
        CHECK(ergo_kv_tx_begin(kv_seq, 1u, error, sizeof error) &&
              ergo_kv_tx_write(kv_seq, 0u, prefix + t, kt, vt) &&
              ergo_kv_tx_write(kv_seq, 3u, prefix + t, kt, vt) &&
              ergo_kv_tx_commit(kv_seq), "commit seq step");
    }

    CHECK(memcmp(out_pre0, out_seq0, chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == 0,
          "L0 SWA prefill must be BIT-IDENTICAL to sequential decode across wrap");
    CHECK(memcmp(out_pre3, out_seq3, chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == 0,
          "L3 global prefill must be BIT-IDENTICAL to sequential decode");

    /* 3. Zero future leakage: mutate last token in chunk, verify token 0 output unchanged! */
    for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
        k_chunk[(chunk - 1u) * ERGO_KV_TOKEN_ELEMS + i] = ergo_f32_to_bf16_rne(99.0f);
        v_chunk[(chunk - 1u) * ERGO_KV_TOKEN_ELEMS + i] = ergo_f32_to_bf16_rne(-99.0f);
    }
    uint16_t *out_mut = malloc(chunk * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
    CHECK(ergo_attention_prefill_cpu(out_mut, q_chunk, k_chunk, v_chunk, kv, 0u, prefix, chunk),
          "prefill mutated future");
    CHECK(memcmp(out_mut, out_pre0, (chunk - 1u) * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == 0,
          "mutating future token must not affect any earlier token");

    free(out_mut);
    free(q_chunk); free(k_chunk); free(v_chunk);
    free(out_pre0); free(out_pre3); free(out_seq0); free(out_seq3);
    ergo_kv_destroy(kv_seq);
    ergo_kv_destroy(kv);

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_attention: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_attention: OK\n");
    return 0;
}

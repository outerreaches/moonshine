#include "ergo_kv.h"
#include "ergo_ops.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <unistd.h>

static int fail_count = 0;

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                    (msg));                                              \
            fail_count++;                                                \
        }                                                                \
    } while (0)

static void fill_token(uint16_t *k, uint16_t *v, uint32_t layer, uint64_t pos)
{
    for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
        const float kf = (float)((layer * 131u + pos * 17u + i) & 255u) * 0.01f;
        const float vf = (float)((layer * 97u + pos * 31u + i) & 255u) * -0.01f;
        k[i] = ergo_f32_to_bf16_rne(kf);
        v[i] = ergo_f32_to_bf16_rne(vf);
    }
}

/* Helpers for Test 7: paired TP=2 canonical ERGOKV1 export/import. */
typedef struct {
    ergo_kv_cache *r1_kv;
    int            begin_calls;
    int            finish_calls;
} test_tp2_peer_ctx;

static bool test_peer_read(void     *ctx,
                           uint32_t  layer,
                           uint64_t  first_pos,
                           uint64_t  num_tokens,
                           uint16_t *k_r1_out,
                           uint16_t *v_r1_out,
                           char     *error,
                           size_t    error_size)
{
    (void)error;
    (void)error_size;
    const test_tp2_peer_ctx *c = (const test_tp2_peer_ctx *)ctx;
    const size_t half_bytes = (ERGO_KV_TOKEN_ELEMS / 2u) * sizeof(uint16_t);
    for (uint64_t t = 0u; t < num_tokens; t++) {
        memcpy(k_r1_out + t * (ERGO_KV_TOKEN_ELEMS / 2u),
               ergo_kv_k_ptr(c->r1_kv, layer, first_pos + t), half_bytes);
        memcpy(v_r1_out + t * (ERGO_KV_TOKEN_ELEMS / 2u),
               ergo_kv_v_ptr(c->r1_kv, layer, first_pos + t), half_bytes);
    }
    return true;
}

static bool test_peer_begin(void *ctx, uint64_t committed_len, char *error, size_t error_size)
{
    (void)committed_len;
    (void)error;
    (void)error_size;
    ((test_tp2_peer_ctx *)ctx)->begin_calls++;
    return true;
}

static bool test_peer_write(void           *ctx,
                            uint32_t        layer,
                            uint64_t        first_pos,
                            uint64_t        num_tokens,
                            const uint16_t *k_r1_in,
                            const uint16_t *v_r1_in,
                            char           *error,
                            size_t          error_size)
{
    (void)error;
    (void)error_size;
    test_tp2_peer_ctx *c = (test_tp2_peer_ctx *)ctx;
    const size_t half_bytes = (ERGO_KV_TOKEN_ELEMS / 2u) * sizeof(uint16_t);
    for (uint64_t t = 0u; t < num_tokens; t++) {
        memcpy(ergo_kv_k_ptr(c->r1_kv, layer, first_pos + t),
               k_r1_in + t * (ERGO_KV_TOKEN_ELEMS / 2u), half_bytes);
        memcpy(ergo_kv_v_ptr(c->r1_kv, layer, first_pos + t),
               v_r1_in + t * (ERGO_KV_TOKEN_ELEMS / 2u), half_bytes);
    }
    return true;
}

static bool test_peer_finish(void *ctx, uint64_t committed_len, char *error, size_t error_size)
{
    (void)error;
    (void)error_size;
    test_tp2_peer_ctx *c = (test_tp2_peer_ctx *)ctx;
    c->r1_kv->committed_len = committed_len;
    c->finish_calls++;
    return true;
}

int main(void)
{
    char error[256];
    ergo_kv_cache *kv = NULL;
    CHECK(ergo_kv_create(&kv, 1200u, false, error, sizeof error), "create KV");
    if (kv == NULL) {
        return 1;
    }

    uint16_t k_tok[ERGO_KV_TOKEN_ELEMS];
    uint16_t v_tok[ERGO_KV_TOKEN_ELEMS];

    /* 1. Fill 600 tokens across ring wrap boundary (511 -> 512 -> 513 -> 600). */
    CHECK(ergo_kv_tx_begin(kv, 600u, error, sizeof error), "tx_begin 600");
    for (uint64_t p = 0u; p < 600u; p++) {
        for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
            fill_token(k_tok, v_tok, l, p);
            CHECK(ergo_kv_tx_write(kv, l, p, k_tok, v_tok), "tx_write");
        }
    }
    CHECK(ergo_kv_tx_commit(kv), "tx_commit 600");
    CHECK(kv->committed_len == 600u, "committed_len == 600");

    const uint64_t fp_before = ergo_kv_fingerprint(kv);

    /* 2. Transactional rollback after SWA ring overwrite (positions 600..650 overwrite
     * slots 88..138 on all 48 SWA layers!). Abort must restore EVERY byte identically. */
    CHECK(ergo_kv_tx_begin(kv, 50u, error, sizeof error), "tx_begin 50");
    for (uint64_t p = 600u; p < 650u; p++) {
        for (uint32_t l = 0u; l < 40u; l++) { /* simulated mid-layer abort! */
            fill_token(k_tok, v_tok, l, p + 9999u);
            CHECK(ergo_kv_tx_write(kv, l, p, k_tok, v_tok), "tx_write aborting");
        }
    }
    ergo_kv_tx_rollback(kv);
    CHECK(kv->committed_len == 600u, "rollback restores committed_len");
    CHECK(ergo_kv_fingerprint(kv) == fp_before,
          "rollback must restore every SWA/global byte identically");

    /* 3. Truncation safety: after 600 tokens (>512), truncating to 550 MUST refuse! */
    CHECK(!ergo_kv_can_truncate(kv, 550u),
          "truncate after SWA ring wrap must be refused");
    CHECK(!ergo_kv_truncate(kv, 550u), "ergo_kv_truncate must fail closed");
    CHECK(ergo_kv_can_truncate(kv, 600u), "truncate to same len allowed");
    CHECK(ergo_kv_can_truncate(kv, 0u), "truncate to 0 allowed");

    /* 4. Checkpoint export / import + negative corruption tests. */
    char ckpt_path[] = "/tmp/ergo_kv_test_XXXXXX";
    int fd = mkstemp(ckpt_path);
    CHECK(fd >= 0, "mkstemp");
    if (fd >= 0) {
        close(fd);
        CHECK(ergo_kv_export_file(kv, ckpt_path, error, sizeof error),
              "export checkpoint");

        ergo_kv_cache *kv2 = NULL;
        CHECK(ergo_kv_create(&kv2, 1200u, false, error, sizeof error), "create kv2");
        CHECK(ergo_kv_import_file(kv2, ckpt_path, error, sizeof error),
              "import checkpoint");
        CHECK(kv2->committed_len == 600u && ergo_kv_fingerprint(kv2) == fp_before,
              "imported KV fingerprint must match exported exactly");

        /* Negative test A: bitflip in payload must fail AND leave kv2 untouched. */
        FILE *f = fopen(ckpt_path, "r+b");
        fseek(f, 200, SEEK_SET);
        int b = fgetc(f);
        fseek(f, 200, SEEK_SET);
        fputc(b ^ 0x01, f);
        fclose(f);
        CHECK(!ergo_kv_import_file(kv2, ckpt_path, error, sizeof error),
              "payload bitflip must be rejected");
        CHECK(kv2->committed_len == 600u && ergo_kv_fingerprint(kv2) == fp_before,
              "rejected import must not mutate live KV");

        /* Negative test B: bitflip in header must fail. */
        f = fopen(ckpt_path, "r+b");
        fseek(f, 200, SEEK_SET); fputc(b, f); /* restore payload */
        fseek(f, 16, SEEK_SET);
        int hb = fgetc(f);
        fseek(f, 16, SEEK_SET);
        fputc(hb ^ 0x80, f);
        fclose(f);
        CHECK(!ergo_kv_import_file(kv2, ckpt_path, error, sizeof error),
              "header bitflip must be rejected");

        /* Negative test C: truncated file must fail. */
        CHECK(truncate(ckpt_path, 150) == 0, "truncate ckpt");
        CHECK(!ergo_kv_import_file(kv2, ckpt_path, error, sizeof error),
              "truncated checkpoint must be rejected");

        ergo_kv_destroy(kv2);
        unlink(ckpt_path);
    }

    /* 5. Truncation allowed when committed_len <= 512. */
    ergo_kv_reset(kv);
    CHECK(ergo_kv_tx_begin(kv, 300u, error, sizeof error) && ergo_kv_tx_commit(kv),
          "commit 300");
    CHECK(ergo_kv_can_truncate(kv, 150u) && ergo_kv_truncate(kv, 150u) &&
              kv->committed_len == 150u,
          "truncate within <= 512 must succeed");

    ergo_kv_destroy(kv);

    /* 6. Strided external KV (TP=2: 512 elems/token) + partial tx commit past SWA wraparound. */
    {
        const uint32_t stride = 512u;
        const uint64_t max_ctx = 1024u;
        uint16_t *ek[ERGO_LAYER_COUNT];
        uint16_t *ev[ERGO_LAYER_COUNT];
        for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
            const uint64_t cap = ergo_layer_is_global(l) ? max_ctx : (uint64_t)ERGO_LOCAL_WINDOW;
            ek[l] = calloc(cap * stride, sizeof(uint16_t));
            ev[l] = calloc(cap * stride, sizeof(uint16_t));
            CHECK(ek[l] && ev[l], "alloc strided external KV");
        }
        ergo_kv_cache *skv = NULL;
        CHECK(ergo_kv_create_external_strided(&skv, max_ctx, stride, ek, ev, error, sizeof error),
              "create strided KV");
        uint16_t tk[512], tv[512];
        /* Fill 520 tokens (past SWA-512 wraparound). */
        CHECK(ergo_kv_tx_begin(skv, 520u, error, sizeof error), "begin 520");
        for (uint64_t p = 0u; p < 520u; p++) {
            for (uint32_t i = 0u; i < stride; i++) {
                tk[i] = (uint16_t)((p * 17u + i) & 0xffffu);
                tv[i] = (uint16_t)((p * 31u + i + 7u) & 0xffffu);
            }
            for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
                CHECK(ergo_kv_tx_write(skv, l, p, tk, tv), "strided write");
            }
        }
        CHECK(ergo_kv_tx_commit(skv), "commit 520");

        /* Snapshot reference values at SWA slots for pos 522..524 (currently holding pos 10..12). */
        uint16_t saved_k522[512], saved_v524[512];
        memcpy(saved_k522, ergo_kv_k_ptr(skv, 0u, 522u), sizeof saved_k522);
        memcpy(saved_v524, ergo_kv_v_ptr(skv, 0u, 524u), sizeof saved_v524);

        /* Speculative batch of 5 tokens [520..524], accept only 2 [520..521]. */
        CHECK(ergo_kv_tx_begin(skv, 5u, error, sizeof error), "begin spec 5");
        for (uint64_t p = 520u; p < 525u; p++) {
            for (uint32_t i = 0u; i < stride; i++) {
                tk[i] = (uint16_t)(0xa000u + p);
                tv[i] = (uint16_t)(0xb000u + p);
            }
            for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
                CHECK(ergo_kv_tx_write(skv, l, p, tk, tv), "spec write");
            }
        }
        CHECK(ergo_kv_tx_commit_partial(skv, 2u), "partial commit 2/5");
        CHECK(skv->committed_len == 522u, "committed_len == 522");
        /* Accepted pos 520..521 retained new values; rejected pos 522..524 restored byte-identically! */
        CHECK(ergo_kv_k_ptr(skv, 0u, 521u)[0] == (uint16_t)(0xa000u + 521u), "accepted 521 kept");
        CHECK(memcmp(ergo_kv_k_ptr(skv, 0u, 522u), saved_k522, sizeof saved_k522) == 0,
              "rejected SWA slot 522 restored byte-identically");
        CHECK(memcmp(ergo_kv_v_ptr(skv, 0u, 524u), saved_v524, sizeof saved_v524) == 0,
              "rejected SWA slot 524 restored byte-identically");
        /* Export/import must fail closed on half-width TP=2 KV. */
        CHECK(!ergo_kv_export_file(skv, "/tmp/should_not_exist_tp2.kv", error, sizeof error),
              "strided KV export rejected fail-closed");

        /* 7. Paired TP=2 canonical ERGOKV1 export/import + TP=1 cross-compatibility + corruption guard. */
        {
            uint16_t *r1k[ERGO_LAYER_COUNT], *r1v[ERGO_LAYER_COUNT];
            uint16_t *d0k[ERGO_LAYER_COUNT], *d0v[ERGO_LAYER_COUNT];
            uint16_t *d1k[ERGO_LAYER_COUNT], *d1v[ERGO_LAYER_COUNT];
            for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
                const uint64_t cap = ergo_layer_is_global(l) ? max_ctx : (uint64_t)ERGO_LOCAL_WINDOW;
                r1k[l] = calloc(cap * stride, sizeof(uint16_t));
                r1v[l] = calloc(cap * stride, sizeof(uint16_t));
                d0k[l] = calloc(cap * stride, sizeof(uint16_t));
                d0v[l] = calloc(cap * stride, sizeof(uint16_t));
                d1k[l] = calloc(cap * stride, sizeof(uint16_t));
                d1v[l] = calloc(cap * stride, sizeof(uint16_t));
                CHECK(r1k[l] && r1v[l] && d0k[l] && d0v[l] && d1k[l] && d1v[l], "alloc TP=2 test KV");
            }
            ergo_kv_cache *r1kv = NULL, *d0kv = NULL, *d1kv = NULL, *full_kv = NULL;
            CHECK(ergo_kv_create_external_strided(&r1kv, max_ctx, stride, r1k, r1v, error, sizeof error), "create r1kv");
            CHECK(ergo_kv_create_external_strided(&d0kv, max_ctx, stride, d0k, d0v, error, sizeof error), "create d0kv");
            CHECK(ergo_kv_create_external_strided(&d1kv, max_ctx, stride, d1k, d1v, error, sizeof error), "create d1kv");
            CHECK(ergo_kv_create(&full_kv, max_ctx, false, error, sizeof error), "create full_kv");

            CHECK(ergo_kv_tx_begin(r1kv, 522u, error, sizeof error), "begin r1kv 522");
            for (uint64_t p = 0u; p < 522u; p++) {
                for (uint32_t i = 0u; i < stride; i++) {
                    tk[i] = (uint16_t)((p * 43u + i + 0x5000u) & 0xffffu);
                    tv[i] = (uint16_t)((p * 59u + i + 0x7000u) & 0xffffu);
                }
                for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
                    CHECK(ergo_kv_tx_write(r1kv, l, p, tk, tv), "r1 write");
                }
            }
            CHECK(ergo_kv_tx_commit(r1kv), "commit r1kv 522");

            char tp2_path[128];
            snprintf(tp2_path, sizeof tp2_path, "/tmp/test_ergo_kv_tp2_%ld.ergokv", (long)getpid());
            test_tp2_peer_ctx exp_ctx = { r1kv, 0, 0 };
            CHECK(ergo_kv_export_file_tp2(skv, tp2_path, test_peer_read, &exp_ctx, error, sizeof error),
                  "TP=2 canonical export succeeded");

            /* Cross-compatibility: single-rank import must accept TP=2 file and match [R0 || R1]! */
            CHECK(ergo_kv_import_file(full_kv, tp2_path, error, sizeof error),
                  "TP=1 import of TP=2 file succeeded");
            CHECK(full_kv->committed_len == 522u, "full_kv committed_len == 522");
            CHECK(memcmp(ergo_kv_k_ptr(full_kv, 0u, 521u), ergo_kv_k_ptr(skv, 0u, 521u), stride * 2u) == 0,
                  "full_kv SWA K R0 half matches");
            CHECK(memcmp(ergo_kv_k_ptr(full_kv, 0u, 521u) + stride, ergo_kv_k_ptr(r1kv, 0u, 521u), stride * 2u) == 0,
                  "full_kv SWA K R1 half matches");
            CHECK(memcmp(ergo_kv_v_ptr(full_kv, 3u, 17u), ergo_kv_v_ptr(skv, 3u, 17u), stride * 2u) == 0,
                  "full_kv Global V R0 half matches");
            CHECK(memcmp(ergo_kv_v_ptr(full_kv, 3u, 17u) + stride, ergo_kv_v_ptr(r1kv, 3u, 17u), stride * 2u) == 0,
                  "full_kv Global V R1 half matches");

            /* Paired TP=2 import into fresh d0kv + d1kv must match fingerprints bit-identically! */
            test_tp2_peer_ctx imp_ctx = { d1kv, 0, 0 };
            CHECK(ergo_kv_import_file_tp2(d0kv, tp2_path, test_peer_begin, test_peer_write,
                                          test_peer_finish, &imp_ctx, error, sizeof error),
                  "TP=2 import succeeded");
            CHECK(imp_ctx.begin_calls == 1 && imp_ctx.finish_calls == 1, "peer begin/finish called once");
            CHECK(ergo_kv_fingerprint(d0kv) == ergo_kv_fingerprint(skv), "d0kv fingerprint matches skv");
            CHECK(ergo_kv_fingerprint(d1kv) == ergo_kv_fingerprint(r1kv), "d1kv fingerprint matches r1kv");

            /* Negative corruption test: flip 1 byte in payload -> refused BEFORE peer_begin! */
            FILE *cf = fopen(tp2_path, "r+b");
            CHECK(cf != NULL, "reopen tp2_path for corruption test");
            if (cf) {
                CHECK(fseek(cf, 256, SEEK_SET) == 0, "seek payload");
                int b = fgetc(cf);
                CHECK(b != EOF, "read byte");
                CHECK(fseek(cf, 256, SEEK_SET) == 0, "seek back");
                fputc(b ^ 0x01, cf);
                fclose(cf);
            }
            const uint64_t fp0_before = ergo_kv_fingerprint(d0kv);
            const uint64_t fp1_before = ergo_kv_fingerprint(d1kv);
            test_tp2_peer_ctx bad_ctx = { d1kv, 0, 0 };
            CHECK(!ergo_kv_import_file_tp2(d0kv, tp2_path, test_peer_begin, test_peer_write,
                                           test_peer_finish, &bad_ctx, error, sizeof error),
                  "corrupted TP=2 checkpoint rejected");
            CHECK(bad_ctx.begin_calls == 0 && bad_ctx.finish_calls == 0,
                  "peer_begin not invoked on corrupt checkpoint");
            CHECK(ergo_kv_fingerprint(d0kv) == fp0_before && ergo_kv_fingerprint(d1kv) == fp1_before,
                  "live R0/R1 KV untouched on corrupt checkpoint");
            (void)remove(tp2_path);

            ergo_kv_destroy(r1kv);
            ergo_kv_destroy(d0kv);
            ergo_kv_destroy(d1kv);
            ergo_kv_destroy(full_kv);
            for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
                free(r1k[l]); free(r1v[l]);
                free(d0k[l]); free(d0v[l]);
                free(d1k[l]); free(d1v[l]);
            }
        }

        ergo_kv_destroy(skv);
        for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
            free(ek[l]);
            free(ev[l]);
        }
    }

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_kv: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_kv: OK\n");
    return 0;
}

#include "ergo_kv.h"
#include "ergo_ops.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_kv: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_kv: OK\n");
    return 0;
}

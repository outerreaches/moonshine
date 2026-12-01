#include "ergo_worker.h"

#include "ergo_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int fail_count = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);         \
            fail_count++;                                                     \
        }                                                                     \
    } while (0)

static double rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)a[i] * (double)a[i];
    }
    return sqrt(num / (den + 1e-30));
}

static double elapsed_s(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

int main(int argc, char **argv)
{
    ergo_worker_config cfg;
    ergo_worker_config_init(&cfg);
    cfg.max_context = 4096u;
    cfg.chunk_tokens = 16u;
    cfg.cache_slots = 32u;
    cfg.io_qd = 2u;
    cfg.pre_touch = false;
    cfg.exact_mxfp4_prefill = true;
    cfg.use_blas_prefill = false;

    const char *kv_ckpt_path = "/tmp/ergo_m4_gate_kv.bin";
    uint32_t bench_decode_steps = 8u;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) {
            cfg.model_root = argv[++i];
        } else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) {
            cfg.index_path = argv[++i];
        } else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            cfg.config_path = argv[++i];
        } else if (strcmp(argv[i], "--partial") == 0 && i + 1 < argc) {
            cfg.partial_shards = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) {
            cfg.max_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--cache-slots") == 0 && i + 1 < argc) {
            cfg.cache_slots = (uint16_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--mzg2") == 0 && i + 1 < argc) {
            cfg.mzg2_store_path = argv[++i];
        } else if (strcmp(argv[i], "--manifest-sha256") == 0 && i + 1 < argc) {
            cfg.mzg2_manifest_sha256 = argv[++i];
        } else if (strcmp(argv[i], "--skip-lm-head") == 0) {
            cfg.skip_lm_head = true;
        } else if (strcmp(argv[i], "--bench-steps") == 0 && i + 1 < argc) {
            bench_decode_steps = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }
    if (!cfg.model_root) {
        fprintf(stderr,
                "usage: %s --root <dir> [--index <path>] [--partial <N>] "
                "[--max-layers <L>] [--cache-slots <S>] [--mzg2 <path> --manifest-sha256 <hex>]\n",
                argv[0]);
        return 2;
    }

    char err[512];
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    ergo_worker *w = NULL;
    if (!ergo_worker_create(&w, &cfg, err, sizeof err)) {
        fprintf(stderr, "ergo_worker_create failed: %s\n", err);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const uint32_t nlayers = ergo_worker_active_layers(w);
    printf("worker ready: active_layers=%u cache_slots=%u load_time=%.2fs\n",
           nlayers, cfg.cache_slots, elapsed_s(t0, t1));

    /* 12 real Ergo prompt tokens ("System<ctrl0>You are a helpful coding assistant.") */
    const uint32_t prompt[12] = {
        4536u, 7u, 3630u, 711u, 267u, 11850u, 17901u, 16171u, 15u, 248u, 7u, 9642u
    };

    float *h_seq_cold = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *h_pre_exact = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *h_seq_warm = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *h_after_ckpt = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *h_after_trunc = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *h_after_fault = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));

    /* ---- Gate 1: Sequential cold-cache decode over 12 tokens ---- */
    ergo_step_result res_seq_cold;
    memset(&res_seq_cold, 0, sizeof res_seq_cold);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t i = 0u; i < 12u; i++) {
        CHECK(ergo_worker_decode_token(w, prompt[i], (i == 11u), &res_seq_cold,
                                       err, sizeof err),
              "seq cold decode");
        if (err[0]) fprintf(stderr, "  err: %s\n", err);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double seq_cold_s = elapsed_s(t0, t1);
    const uint64_t fp_seq_cold = ergo_worker_kv_fingerprint(w);
    CHECK(ergo_worker_copy_last_hidden(w, h_seq_cold, err, sizeof err), "copy h_seq_cold");
    ergo_worker_stats st_cold;
    ergo_worker_get_stats(w, &st_cold);
    printf("[Gate 1] seq cold 12 tok: %.3fs (%.1f ms/tok) hits=%llu misses=%llu fp=0x%016llx next=%u (%.4f)\n",
           seq_cold_s, seq_cold_s * 1000.0 / 12.0,
           (unsigned long long)st_cold.cache_hits,
           (unsigned long long)st_cold.cache_misses,
           (unsigned long long)fp_seq_cold,
           res_seq_cold.next_token, res_seq_cold.next_logit);

    /* ---- Gate 2: Chunked prefill (chunk=16 -> 1 chunk of 12, exact MXFP4)
     *             MUST be BIT-IDENTICAL to sequential decode! ---- */
    ergo_worker_reset_state(w);
    CHECK(ergo_worker_reset_expert_cache(w, err, sizeof err), "reset cache");
    ergo_step_result res_pre;
    memset(&res_pre, 0, sizeof res_pre);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    CHECK(ergo_worker_prefill_tokens(w, prompt, 12u, true, &res_pre, err, sizeof err),
          "prefill 12 tok exact");
    if (err[0]) fprintf(stderr, "  err: %s\n", err);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double pre_s = elapsed_s(t0, t1);
    const uint64_t fp_pre = ergo_worker_kv_fingerprint(w);
    CHECK(ergo_worker_copy_last_hidden(w, h_pre_exact, err, sizeof err), "copy h_pre_exact");
    const double diff_pre = rel_l2(h_seq_cold, h_pre_exact, ERGO_HIDDEN_SIZE);
    printf("[Gate 2] prefill exact 12 tok: %.3fs (%.1f tok/s) rel_L2=%.3e fp_match=%d bit_exact=%d next=%u\n",
           pre_s, 12.0 / pre_s, diff_pre,
           (fp_pre == fp_seq_cold) ? 1 : 0,
           (memcmp(h_seq_cold, h_pre_exact, ERGO_HIDDEN_SIZE * sizeof(float)) == 0) ? 1 : 0,
           res_pre.next_token);
    CHECK(fp_pre == fp_seq_cold, "prefill KV fingerprint must equal sequential decode");
    CHECK(memcmp(h_seq_cold, h_pre_exact, ERGO_HIDDEN_SIZE * sizeof(float)) == 0,
          "exact prefill hidden must be BIT-IDENTICAL to sequential decode");
    if (res_seq_cold.has_next_token) {
        CHECK(res_pre.next_token == res_seq_cold.next_token,
              "prefill argmax token must match sequential decode");
    }

    /* ---- Gate 3: Warm-cache sequential decode (order-independence & speed) ---- */
    ergo_worker_reset_state(w);
    /* Run once to warm cache (or run 12 tok directly, cache fills on pass 1, hits on pass 2). */
    for (uint32_t i = 0u; i < 12u; i++) {
        CHECK(ergo_worker_decode_token(w, prompt[i], false, NULL, err, sizeof err), "warm fill");
    }
    ergo_worker_reset_state(w);
    ergo_worker_stats st_before_warm;
    ergo_worker_get_stats(w, &st_before_warm);
    ergo_step_result res_warm;
    memset(&res_warm, 0, sizeof res_warm);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t i = 0u; i < 12u; i++) {
        CHECK(ergo_worker_decode_token(w, prompt[i], (i == 11u), &res_warm,
                                       err, sizeof err),
              "seq warm decode");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double seq_warm_s = elapsed_s(t0, t1);
    ergo_worker_stats st_after_warm;
    ergo_worker_get_stats(w, &st_after_warm);
    const uint64_t fp_warm = ergo_worker_kv_fingerprint(w);
    CHECK(ergo_worker_copy_last_hidden(w, h_seq_warm, err, sizeof err), "copy h_seq_warm");
    printf("[Gate 3] seq warm 12 tok: %.3fs (%.1f ms/tok) delta_hits=%llu delta_misses=%llu bit_exact=%d\n",
           seq_warm_s, seq_warm_s * 1000.0 / 12.0,
           (unsigned long long)(st_after_warm.cache_hits - st_before_warm.cache_hits),
           (unsigned long long)(st_after_warm.cache_misses - st_before_warm.cache_misses),
           (memcmp(h_seq_cold, h_seq_warm, ERGO_HIDDEN_SIZE * sizeof(float)) == 0) ? 1 : 0);
    CHECK(fp_warm == fp_seq_cold, "warm cache KV must be bit-identical to cold cache");
    CHECK(memcmp(h_seq_cold, h_seq_warm, ERGO_HIDDEN_SIZE * sizeof(float)) == 0,
          "warm cache hidden must be BIT-IDENTICAL to cold cache");

    /* ---- Gate 4: Double-CRC64 KV checkpoint export/import + prefix truncation ---- */
    /* Truncate back from 12 -> 8, export, reset, import, decode tokens 8..11. */
    CHECK(ergo_worker_can_truncate(w, 8u), "can_truncate(8)");
    CHECK(ergo_worker_truncate(w, 8u, err, sizeof err), "truncate(8)");
    CHECK(ergo_worker_committed_len(w) == 8u, "len == 8 after truncate");
    const uint64_t fp_at_8 = ergo_worker_kv_fingerprint(w);
    CHECK(ergo_worker_export_kv(w, kv_ckpt_path, err, sizeof err), "export_kv");

    /* Continue from truncated state (tokens 8..11). */
    for (uint32_t i = 8u; i < 12u; i++) {
        CHECK(ergo_worker_decode_token(w, prompt[i], (i == 11u), NULL, err, sizeof err),
              "decode after truncate");
    }
    CHECK(ergo_worker_copy_last_hidden(w, h_after_trunc, err, sizeof err), "copy h_after_trunc");
    CHECK(ergo_worker_kv_fingerprint(w) == fp_seq_cold, "truncated continuation KV exact");
    CHECK(memcmp(h_seq_cold, h_after_trunc, ERGO_HIDDEN_SIZE * sizeof(float)) == 0,
          "truncated continuation hidden BIT-IDENTICAL");

    /* Reset, import KV at len 8, verify fingerprint, continue tokens 8..11. */
    ergo_worker_reset_state(w);
    CHECK(ergo_worker_committed_len(w) == 0u, "len == 0 after reset");
    CHECK(ergo_worker_import_kv(w, kv_ckpt_path, err, sizeof err), "import_kv");
    CHECK(ergo_worker_committed_len(w) == 8u, "len == 8 after import");
    CHECK(ergo_worker_kv_fingerprint(w) == fp_at_8, "imported KV fingerprint exact");
    for (uint32_t i = 8u; i < 12u; i++) {
        CHECK(ergo_worker_decode_token(w, prompt[i], (i == 11u), NULL, err, sizeof err),
              "decode after import");
    }
    CHECK(ergo_worker_copy_last_hidden(w, h_after_ckpt, err, sizeof err), "copy h_after_ckpt");
    CHECK(ergo_worker_kv_fingerprint(w) == fp_seq_cold, "imported continuation KV exact");
    CHECK(memcmp(h_seq_cold, h_after_ckpt, ERGO_HIDDEN_SIZE * sizeof(float)) == 0,
          "imported continuation hidden BIT-IDENTICAL");
    (void)unlink(kv_ckpt_path);
    printf("[Gate 4] KV export/import + prefix truncate(12->8->12): BIT-IDENTICAL\n");

    /* ---- Gate 5: Active I/O fault injection -> byte-identical KV rollback ---- */
    if (nlayers >= 3u) {
        CHECK(ergo_worker_truncate(w, 8u, err, sizeof err), "truncate to 8 for fault test");
        CHECK(ergo_worker_reset_expert_cache(w, err, sizeof err), "clear cache so L2 reads");
        const uint64_t fp_before_fault = ergo_worker_kv_fingerprint(w);
        const uint64_t len_before_fault = ergo_worker_committed_len(w);
        ergo_worker_set_fault_injection(w, true, 2u, 1u);
        const bool should_fail = ergo_worker_decode_token(w, prompt[8], false, NULL,
                                                          err, sizeof err);
        ergo_worker_set_fault_injection(w, false, 0u, 0u);
        CHECK(!should_fail, "injected I/O fault on layer 2 MUST fail decode");
        CHECK(ergo_worker_committed_len(w) == len_before_fault,
              "committed_len must roll back identically on I/O fault");
        CHECK(ergo_worker_kv_fingerprint(w) == fp_before_fault,
              "KV bytes must roll back byte-identically on I/O fault");

        /* Clean continuation after rollback must still be bit-identical! */
        for (uint32_t i = 8u; i < 12u; i++) {
            CHECK(ergo_worker_decode_token(w, prompt[i], (i == 11u), NULL, err, sizeof err),
                  "clean decode after fault rollback");
        }
        CHECK(ergo_worker_copy_last_hidden(w, h_after_fault, err, sizeof err),
              "copy h_after_fault");
        CHECK(ergo_worker_kv_fingerprint(w) == fp_seq_cold,
              "post-rollback continuation KV must be bit-identical");
        CHECK(memcmp(h_seq_cold, h_after_fault, ERGO_HIDDEN_SIZE * sizeof(float)) == 0,
              "post-rollback continuation hidden must be BIT-IDENTICAL");
        printf("[Gate 5] active I/O fault rollback (L2 miss #1): BIT-IDENTICAL\n");
    }

    /* ---- Optional extra greedy decode telemetry ---- */
    if (bench_decode_steps > 0u) {
        uint32_t cur = res_seq_cold.has_next_token ? res_seq_cold.next_token : 267u;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (uint32_t s = 0u; s < bench_decode_steps; s++) {
            ergo_step_result sr;
            CHECK(ergo_worker_decode_token(w, cur, true, &sr, err, sizeof err), "bench decode");
            if (sr.has_next_token) cur = sr.next_token;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double bs = elapsed_s(t0, t1);
        ergo_worker_stats st_end;
        ergo_worker_get_stats(w, &st_end);
        printf("[Bench] %u decode steps (%u layers): %.3fs (%.1f ms/tok) total_ssd=%.2f GiB raw=%llu mzg2=%llu\n",
               bench_decode_steps, nlayers, bs, bs * 1000.0 / (double)bench_decode_steps,
               (double)st_end.ssd_bytes_read / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)st_end.raw_experts_read,
               (unsigned long long)st_end.mzg2_blocks_decoded);
    }

    free(h_seq_cold); free(h_pre_exact); free(h_seq_warm);
    free(h_after_ckpt); free(h_after_trunc); free(h_after_fault);
    ergo_worker_destroy(w);

    if (fail_count != 0) {
        fprintf(stderr, "ergo_m4_gate: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("ergo_m4_gate: ALL GATES PASSED\n");
    return 0;
}

#include "nc5f_worker.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static size_t parse_u32_csv(const char *s, uint32_t *out, size_t cap)
{
    size_t n = 0u;
    const char *p = s;
    while (*p && n < cap) {
        while (*p == 32 || *p == 44 || *p == 9 || *p == 10 || *p == 13) p++;
        if (!*p) break;
        char *end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = static_cast<uint32_t>(v);
        p = end;
    }
    return n;
}

static size_t load_csv_file(const char *path, uint32_t *out, size_t cap)
{
    FILE *f = fopen(path, "r");
    if (!f) return 0u;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = static_cast<char *>(malloc((size_t)sz + 1u));
    if (!buf) { fclose(f); return 0u; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nr] = 0;
    size_t n = parse_u32_csv(buf, out, cap);
    free(buf);
    return n;
}

static bool run_batch_exact_test(nc5f_worker *w, const uint32_t *prompt, size_t n_prompt)
{
    if (n_prompt < 8u) return true;
    char err[512];
    float *logits_b1 = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *logits_b4 = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    float *logits_rb = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    if (!logits_b1 || !logits_b4 || !logits_rb) return false;

    const size_t prefix = (n_prompt > 8u) ? 4u : (n_prompt - 4u);
    printf("\n=== BATCH & ROLLBACK EXACTNESS GATE (prefix=%zu, verify B=4) ===\n", prefix);

    /* 1. Reference: B=1 for prefix + 4 tokens */
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    for (size_t i = 0u; i < prefix; ++i) {
        if (!nc5f_worker_step_token(w, prompt[i], false, nullptr, nullptr, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    }
    uint32_t ref_ids[4]{};
    float ref_logs[4]{};
    for (uint32_t j = 0u; j < 4u; ++j) {
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, prompt[prefix + j], true, (j == 3u) ? logits_b1 : nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return false;
        }
        ref_ids[j] = st.next_token_id;
        ref_logs[j] = st.next_token_logit;
    }

    /* 2. Batched B=4 with save_snapshots=true */
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    for (size_t i = 0u; i < prefix; ++i) {
        if (!nc5f_worker_step_token(w, prompt[i], false, nullptr, nullptr, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    }
    uint32_t b4_ids[4]{};
    float b4_logs[4]{};
    nc5f_step_stats bst{};
    if (!nc5f_worker_step_batch(w, prompt + prefix, 4u, true, true, b4_ids, b4_logs, logits_b4, &bst, err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        return false;
    }

    float max_abs_b4 = 0.0f;
    for (uint32_t v = 0u; v < NC5F_VOCAB_SIZE; ++v) {
        float d = fabsf(logits_b4[v] - logits_b1[v]);
        if (d > max_abs_b4) max_abs_b4 = d;
    }
    bool ids_match = true;
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (b4_ids[j] != ref_ids[j]) ids_match = false;
    }
    printf("  B=4 vs B=1: ids_match=%s max_abs_logit_diff=%.6f (%.1f ms | uniq=%.1f/L)\n",
           ids_match ? "PASS" : "FAIL", max_abs_b4, bst.total_ms, (double)bst.unique_experts / 36.0);
    for (uint32_t j = 0u; j < 4u; ++j) {
        printf("    tok[%u]: B1=%u (%.4f) vs B4=%u (%.4f)\n", j, ref_ids[j], ref_logs[j], b4_ids[j], b4_logs[j]);
    }

    /* 3. Rollback zero-leakage gate: [tok0, JUNK1, JUNK2, JUNK3] -> rollback(1) -> [tok1..3]
     *    MUST be bit-identical (MAX_ABS == 0.000000) to [tok0, tok1, tok2, tok3] -> rollback(1) -> [tok1..3]! */
    if (!nc5f_worker_rollback(w, 1u, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    uint32_t rb_ids[4]{ b4_ids[0], 0u, 0u, 0u };
    for (uint32_t j = 1u; j < 4u; ++j) {
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, prompt[prefix + j], true, (j == 3u) ? logits_rb : nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return false;
        }
        rb_ids[j] = st.next_token_id;
    }
    /* Now repeat with 3 totally different rejected junk tokens in positions 1..3! */
    float *logits_junk_rb = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
    if (!nc5f_worker_reset_state(w, false, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    for (size_t i = 0u; i < prefix; ++i) {
        if (!nc5f_worker_step_token(w, prompt[i], false, nullptr, nullptr, err, sizeof err)) { fprintf(stderr, "%s\n", err); return false; }
    }
    uint32_t junk_batch[4] = { prompt[prefix], 42u, 1337u, 99999u };
    if (!nc5f_worker_step_batch(w, junk_batch, 4u, false, true, nullptr, nullptr, nullptr, nullptr, err, sizeof err) ||
        !nc5f_worker_rollback(w, 1u, err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        free(logits_junk_rb);
        return false;
    }
    for (uint32_t j = 1u; j < 4u; ++j) {
        nc5f_step_stats st{};
        if (!nc5f_worker_step_token(w, prompt[prefix + j], true, (j == 3u) ? logits_junk_rb : nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            free(logits_junk_rb);
            return false;
        }
    }
    float max_abs_leak = 0.0f;
    for (uint32_t v = 0u; v < NC5F_VOCAB_SIZE; ++v) {
        float d = fabsf(logits_rb[v] - logits_junk_rb[v]);
        if (d > max_abs_leak) max_abs_leak = d;
    }
    free(logits_junk_rb);
    bool rb_ok = (rb_ids[1] == ref_ids[1] && rb_ids[2] == ref_ids[2] && rb_ids[3] == ref_ids[3] && max_abs_leak == 0.0f);
    printf("  Rollback(keep=1) zero-leakage (real vs JUNK1..3): %s max_abs_leak=%.6f (ids=%u,%u,%u)\n",
           rb_ok ? "PASS" : "FAIL", max_abs_leak, rb_ids[1], rb_ids[2], rb_ids[3]);
    fflush(stdout);

    free(logits_b1);
    free(logits_b4);
    free(logits_rb);
    return ids_match && rb_ok;
}

static bool run_trial(nc5f_worker    *w,
                      const char     *label,
                      const uint32_t *prompt,
                      size_t          n_prompt,
                      uint32_t        n_gen,
                      const uint32_t *ref_ids,
                      size_t          n_ref,
                      bool            reset_cache,
                      bool            batch_prefill,
                      uint32_t        mtp_k)
{
    char err[512];
    if (!nc5f_worker_reset_state(w, reset_cache, err, sizeof err)) {
        fprintf(stderr, "[%s] reset failed: %s\n", label, err);
        return false;
    }

    printf("\n=== TRIAL: %s (prompt=%zu tok, gen=%u tok, reset_cache=%d, batch_pf=%d, mtp_k=%u) ===\n",
           label, n_prompt, n_gen, (int)reset_cache, (int)batch_prefill, mtp_k);
    fflush(stdout);

    uint32_t cur_tok = 0u;
    float cur_logit = 0.0f;
    nc5f_step_stats pf_st{};
    if (!nc5f_worker_prefill(w, prompt, n_prompt, batch_prefill, &cur_tok, &cur_logit, &pf_st, err, sizeof err)) {
        fprintf(stderr, "[%s] prefill failed: %s\n", label, err);
        return false;
    }
    const double pf_s = pf_st.total_ms / 1000.0;
    const uint64_t pf_tot = (uint64_t)pf_st.cache_hits + pf_st.cache_misses;
    printf("  prefill: %zu tok in %.2fs (%.2f t/s) | hits=%u misses=%u (%.1f%%) io_wait=%.1fms | tok0=%u (logit=%.3f)\n",
           n_prompt, pf_s, (double)n_prompt / pf_s,
           pf_st.cache_hits, pf_st.cache_misses,
           pf_tot ? 100.0 * (double)pf_st.cache_hits / (double)pf_tot : 100.0,
           pf_st.io_wait_ms, cur_tok, cur_logit);
    fflush(stdout);

    uint32_t *gen = static_cast<uint32_t *>(calloc(n_gen + 8u, sizeof(uint32_t)));
    gen[0] = cur_tok;

    uint32_t generated = 1u;
    if (mtp_k == 0u) {
        double dec_ms = 0.0, dec_io_ms = 0.0, dec_rt_ms = 0.0;
        double steady_ms = 0.0, steady_io_ms = 0.0;
        uint64_t dec_hits = 0u, dec_misses = 0u, dec_mzg2 = 0u, dec_raw = 0u;
        uint64_t steady_hits = 0u, steady_misses = 0u;
        uint32_t steady_n = 0u;

        for (uint32_t g = 1u; g < n_gen; ++g) {
            nc5f_step_stats st{};
            if (!nc5f_worker_step_token(w, cur_tok, true, nullptr, &st, err, sizeof err)) {
                fprintf(stderr, "[%s] decode step %u failed: %s\n", label, g, err);
                free(gen);
                return false;
            }
            cur_tok = st.next_token_id;
            gen[g] = cur_tok;
            generated++;
            dec_ms += st.total_ms;
            dec_io_ms += st.io_wait_ms;
            dec_rt_ms += st.router_sync_ms;
            dec_hits += st.cache_hits;
            dec_misses += st.cache_misses;
            dec_mzg2 += st.mzg2_misses;
            dec_raw += st.raw_misses;
            if (g >= 8u) {
                steady_ms += st.total_ms;
                steady_io_ms += st.io_wait_ms;
                steady_hits += st.cache_hits;
                steady_misses += st.cache_misses;
                steady_n++;
            }
            if (g <= 6u || g == n_gen - 1u || (g % 32u) == 0u) {
                printf("    step %3u: id=%6u logit=%6.2f | %6.1f ms (io=%5.1f rt=%4.1f) | miss=%u (mzg2=%u raw=%u)\n",
                       g, cur_tok, st.next_token_logit, st.total_ms, st.io_wait_ms, st.router_sync_ms,
                       st.cache_misses, st.mzg2_misses, st.raw_misses);
                fflush(stdout);
            }
        }
        const uint32_t dec_steps = (n_gen > 1u) ? (n_gen - 1u) : 1u;
        printf("  DECODE ALL (%u steps): %.2f t/s (%.1f ms/tok | io=%.1f ms | rt=%.1f ms) | hit=%.2f%% (%.2f miss/L; mzg2=%llu raw=%llu)\n",
               dec_steps, 1000.0 * (double)dec_steps / dec_ms,
               dec_ms / dec_steps, dec_io_ms / dec_steps, dec_rt_ms / dec_steps,
               100.0 * (double)dec_hits / (double)(dec_hits + dec_misses),
               (double)dec_misses / ((double)dec_steps * NC5F_MOE_LAYER_COUNT),
               (unsigned long long)dec_mzg2, (unsigned long long)dec_raw);
        if (steady_n > 0u) {
            printf("  DECODE STEADY (%u steps): %.2f t/s (%.1f ms/tok | io=%.1f ms) | hit=%.2f%% (%.2f miss/L) | VmRSS=%.2f GiB VmSwap=%llu KiB\n",
                   steady_n, 1000.0 * (double)steady_n / steady_ms,
                   steady_ms / steady_n, steady_io_ms / steady_n,
                   100.0 * (double)steady_hits / (double)(steady_hits + steady_misses),
                   (double)steady_misses / ((double)steady_n * NC5F_MOE_LAYER_COUNT),
                   (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
                   (unsigned long long)nc5f_worker_vm_swap_kib());
        }
    } else {
        /* MTP speculative decoding loop (K = 1..3) */
        double tot_ms = 0.0, dft_ms = 0.0, ver_ms = 0.0, io_ms = 0.0, rb_ms = 0.0, cu_ms = 0.0;
        double steady_ms = 0.0, steady_io_ms = 0.0;
        uint64_t tot_steps = 0u, tot_drafted = 0u, tot_accepted = 0u, tot_emitted = 0u;
        uint64_t steady_emitted = 0u, steady_steps = 0u, steady_drafted = 0u, steady_accepted = 0u;
        uint64_t tot_hits = 0u, tot_misses = 0u, tot_mzg2 = 0u, tot_raw = 0u, tot_uniq = 0u;

        while (generated < n_gen) {
            nc5f_spec_stats sp{};
            if (!nc5f_worker_speculate_step(w, cur_tok, mtp_k, &sp, err, sizeof err)) {
                fprintf(stderr, "[%s] speculate step %llu failed: %s\n", label, (unsigned long long)tot_steps, err);
                free(gen);
                return false;
            }
            tot_steps++;
            tot_ms += sp.total_ms;
            dft_ms += sp.draft_ms;
            ver_ms += sp.verify_ms;
            io_ms += sp.verify_io_wait_ms;
            rb_ms += sp.rollback_ms;
            cu_ms += sp.mtp_catchup_ms;
            tot_drafted += sp.k_drafted;
            tot_accepted += sp.accepted_drafts;
            tot_emitted += sp.emitted_tokens;
            tot_hits += sp.cache_hits;
            tot_misses += sp.cache_misses;
            tot_mzg2 += sp.mzg2_misses;
            tot_raw += sp.raw_misses;
            tot_uniq += sp.unique_experts;

            for (uint32_t j = 0u; j < sp.emitted_tokens; ++j) {
                if (generated < n_gen + 8u) gen[generated] = sp.emitted_ids[j];
                generated++;
            }
            cur_tok = sp.emitted_ids[sp.emitted_tokens - 1u];

            if (tot_steps > 3u) {
                steady_steps++;
                steady_ms += sp.total_ms;
                steady_io_ms += sp.verify_io_wait_ms;
                steady_drafted += sp.k_drafted;
                steady_accepted += sp.accepted_drafts;
                steady_emitted += sp.emitted_tokens;
            }
            if (tot_steps <= 5u || generated >= n_gen || (tot_steps % 15u) == 0u) {
                printf("    spec %3llu (tok=%3u): acc=%u/%u (+%u) | %6.1f ms (dft=%4.1f ver=%5.1f io=%5.1f cu=%3.1f) | miss=%u uniq=%.1f/L\n",
                       (unsigned long long)tot_steps, generated, sp.accepted_drafts, sp.k_drafted, sp.emitted_tokens,
                       sp.total_ms, sp.draft_ms, sp.verify_ms, sp.verify_io_wait_ms, sp.mtp_catchup_ms,
                       sp.cache_misses, (double)sp.unique_experts / (double)NC5F_MOE_LAYER_COUNT);
                fflush(stdout);
            }
        }
        printf("  MTP(K=%u) ALL (%llu steps, %llu tok): %.2f t/s (%.1f ms/tok | %.1f ms/step: dft=%.1f ver=%.1f io=%.1f rb=%.2f cu=%.2f)\n",
               mtp_k, (unsigned long long)tot_steps, (unsigned long long)tot_emitted,
               1000.0 * (double)tot_emitted / tot_ms, tot_ms / (double)tot_emitted,
               tot_ms / (double)tot_steps, dft_ms / (double)tot_steps, ver_ms / (double)tot_steps,
               io_ms / (double)tot_steps, rb_ms / (double)tot_steps, cu_ms / (double)tot_steps);
        printf("  MTP(K=%u) ACCEPT: %llu/%llu (%.1f%%) mean=%.2f tok/step | hit=%.2f%% (mzg2=%llu raw=%llu) uniq=%.1f/L\n",
               mtp_k, (unsigned long long)tot_accepted, (unsigned long long)tot_drafted,
               100.0 * (double)tot_accepted / (double)tot_drafted,
               (double)tot_emitted / (double)tot_steps,
               100.0 * (double)tot_hits / (double)(tot_hits + tot_misses),
               (unsigned long long)tot_mzg2, (unsigned long long)tot_raw,
               (double)tot_uniq / ((double)tot_steps * NC5F_MOE_LAYER_COUNT));
        if (steady_steps > 0u) {
            printf("  MTP(K=%u) STEADY (%llu steps, %llu tok): %.2f t/s (%.1f ms/tok | io=%.1f ms/step) | acc=%.1f%% mean=%.2f tok/step | VmRSS=%.2f GiB VmSwap=%llu KiB\n",
                   mtp_k, (unsigned long long)steady_steps, (unsigned long long)steady_emitted,
                   1000.0 * (double)steady_emitted / steady_ms, steady_ms / (double)steady_emitted,
                   steady_io_ms / (double)steady_steps,
                   100.0 * (double)steady_accepted / (double)steady_drafted,
                   (double)steady_emitted / (double)steady_steps,
                   (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
                   (unsigned long long)nc5f_worker_vm_swap_kib());
        }
    }

    bool parity_ok = true;
    if (n_ref > 0u) {
        size_t cmp = (n_gen < n_ref) ? n_gen : n_ref;
        size_t matches = 0u;
        int first_diff = -1;
        for (size_t i = 0u; i < cmp; ++i) {
            if (gen[i] == ref_ids[i]) matches++;
            else if (first_diff < 0) first_diff = (int)i;
        }
        printf("  PARITY vs REF: %zu/%zu exact (first_diff=%d)\n", matches, cmp, first_diff);
        if (matches != cmp) {
            parity_ok = false;
            printf("    got:");
            for (size_t i = 0u; i < cmp && i < 16u; ++i) printf(" %u", gen[i]);
            printf("\n    ref:");
            for (size_t i = 0u; i < cmp && i < 16u; ++i) printf(" %u", ref_ids[i]);
            printf("\n");
        }
    }
    fflush(stdout);
    free(gen);
    return parity_ok;
}

int main(int argc, char **argv)
{
    nc5f_worker_config cfg{};
    cfg.max_context = 8192u;
    cfg.slots_per_layer = 208u;
    cfg.cache_policy = ERGO_CACHE_POLICY_GLOBAL_DLFU;
    cfg.dlfu_half_life = 32.0;
    cfg.static_q8 = false;
    cfg.shortcut_prefetch = true;
    cfg.force_raw_gguf = false;
    cfg.drive0_pct = 50u;

    const char *prompt_csv = nullptr, *prompt_file = nullptr;
    const char *ref_csv = nullptr, *ref_file = nullptr;
    const char *warm_file = nullptr, *warm_ref_file = nullptr;
    uint32_t n_gen = 40u, warm_gen = 64u, mtp_k = 0u;
    bool ab_shortcut = false, batch_prefill = false, mtp_sweep = false, test_batch_exact = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) cfg.mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) cfg.mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) cfg.mtp_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--mtp-k") == 0 && i + 1 < argc) mtp_k = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--mtp-sweep") == 0) mtp_sweep = true;
        else if (strcmp(argv[i], "--batch-prefill") == 0) batch_prefill = true;
        else if (strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) cfg.prefill_chunk_size = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--test-batch-exact") == 0) { test_batch_exact = true; cfg.enable_rollback = true; }
        else if (strcmp(argv[i], "--mirror") == 0) cfg.mzg2_dir2_is_mirror = true;
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) cfg.slots_per_layer = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg.max_context = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--static-q8") == 0) cfg.static_q8 = true;
        else if (strcmp(argv[i], "--no-shortcut") == 0) cfg.shortcut_prefetch = false;
        else if (strcmp(argv[i], "--force-raw") == 0) cfg.force_raw_gguf = true;
        else if (strcmp(argv[i], "--ab-shortcut") == 0) ab_shortcut = true;
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) n_gen = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--warm-gen") == 0 && i + 1 < argc) warm_gen = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_csv = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--ref-ids") == 0 && i + 1 < argc) ref_csv = argv[++i];
        else if (strcmp(argv[i], "--ref-file") == 0 && i + 1 < argc) ref_file = argv[++i];
        else if (strcmp(argv[i], "--warm-prompt-file") == 0 && i + 1 < argc) warm_file = argv[++i];
        else if (strcmp(argv[i], "--warm-ref-file") == 0 && i + 1 < argc) warm_ref_file = argv[++i];
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!cfg.model_dir || (!prompt_csv && !prompt_file)) {
        fprintf(stderr, "missing --model-dir or --prompt-ids/--prompt-file\n");
        return 2;
    }

    uint32_t *prompt = static_cast<uint32_t *>(malloc(32768u * sizeof(uint32_t)));
    uint32_t *warm_p = static_cast<uint32_t *>(malloc(32768u * sizeof(uint32_t)));
    uint32_t ref_ids[1024], warm_ref[1024];
    size_t n_prompt = prompt_file ? load_csv_file(prompt_file, prompt, 32768u)
                                  : parse_u32_csv(prompt_csv, prompt, 32768u);
    size_t n_ref = ref_file ? load_csv_file(ref_file, ref_ids, 1024u)
                            : (ref_csv ? parse_u32_csv(ref_csv, ref_ids, 1024u) : 0u);
    size_t n_warm = warm_file ? load_csv_file(warm_file, warm_p, 32768u) : 0u;
    size_t n_wref = warm_ref_file ? load_csv_file(warm_ref_file, warm_ref, 1024u) : 0u;

    char err[512];
    nc5f_worker *w = nullptr;
    if (!nc5f_worker_create(&w, &cfg, err, sizeof err)) {
        fprintf(stderr, "nc5f_worker_create failed: %s\n", err);
        return 1;
    }

    bool ok = true;
    if (test_batch_exact) {
        ok = run_batch_exact_test(w, n_warm > 0u ? warm_p : prompt, n_warm > 0u ? n_warm : n_prompt);
    }

    if (ok && mtp_sweep && nc5f_worker_has_mtp(w)) {
        bool all_par = true;
        if (n_warm > 0u) {
            all_par &= run_trial(w, "WARMUP_CODE_SHORT_K2", warm_p, n_warm, warm_gen, warm_ref, n_wref, true, true, 2u);
        }
        /* True unseen prose at K=2 right after code_short warmup! */
        all_par &= run_trial(w, "PROSE_UNSEEN_K2", prompt, n_prompt, n_gen, ref_ids, n_ref, false, true, 2u);
        /* Warm scaling curve K = 0, 1, 2, 3 on prose */
        const uint32_t ks[4] = { 0u, 1u, 2u, 3u };
        for (int ki = 0; ki < 4; ++ki) {
            char lbl[64];
            snprintf(lbl, sizeof lbl, "PROSE_WARM_K%u", ks[ki]);
            all_par &= run_trial(w, lbl, prompt, n_prompt, n_gen, ref_ids, n_ref, false, true, ks[ki]);
        }
        /* Code warm ceiling at K=3 */
        if (n_warm > 0u) {
            all_par &= run_trial(w, "CODE_SHORT_WARM_K3", warm_p, n_warm, warm_gen, warm_ref, n_wref, false, true, 3u);
        }
        ok = all_par;
    } else if (ok && n_warm > 0u) {
        nc5f_worker_set_shortcut_prefetch(w, true);
        ok = run_trial(w, "WARMUP_PROMPT", warm_p, n_warm, warm_gen, warm_ref, n_wref, true, batch_prefill, mtp_k);
        if (ok && ab_shortcut) {
            nc5f_worker_set_shortcut_prefetch(w, true);
            ok = run_trial(w, "UNSEEN_SHORTCUT_ON", prompt, n_prompt, n_gen, ref_ids, n_ref, false, batch_prefill, mtp_k);
        } else if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, cfg.shortcut_prefetch);
            ok = run_trial(w, cfg.shortcut_prefetch ? "UNSEEN_SHORTCUT_ON" : "UNSEEN_SHORTCUT_OFF",
                           prompt, n_prompt, n_gen, ref_ids, n_ref, false, batch_prefill, mtp_k);
        }
    } else if (ok && ab_shortcut) {
        nc5f_worker_set_shortcut_prefetch(w, true);
        ok = run_trial(w, "SHORTCUT_ON_COLD", prompt, n_prompt, n_gen, ref_ids, n_ref, true, batch_prefill, mtp_k);
        if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, false);
            ok = run_trial(w, "SHORTCUT_OFF_COLD", prompt, n_prompt, n_gen, ref_ids, n_ref, true, batch_prefill, mtp_k);
        }
        if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, true);
            ok = run_trial(w, "SHORTCUT_ON_WARM", prompt, n_prompt, n_gen, ref_ids, n_ref, false, batch_prefill, mtp_k);
        }
    } else if (ok) {
        ok = run_trial(w, cfg.shortcut_prefetch ? "SHORTCUT_ON" : "SHORTCUT_OFF",
                       prompt, n_prompt, n_gen, ref_ids, n_ref, false, batch_prefill, mtp_k);
    }

    nc5f_worker_destroy(w);
    free(prompt);
    free(warm_p);
    return ok ? 0 : 1;
}

#include "nc5f_worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double elapsed_s(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

static size_t parse_u32_csv(const char *csv, uint32_t *out, size_t cap)
{
    size_t n = 0u;
    const char *p = csv;
    while (*p && n < cap) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (!*p) break;
        char *end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = static_cast<uint32_t>(v);
        p = end;
        if (*p == ',') p++;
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
    if (sz <= 0) { fclose(f); return 0u; }
    char *buf = static_cast<char *>(malloc((size_t)sz + 1u));
    if (!buf) { fclose(f); return 0u; }
    size_t rd = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    size_t n = parse_u32_csv(buf, out, cap);
    free(buf);
    return n;
}

static bool run_trial(nc5f_worker    *w,
                      const char     *label,
                      const uint32_t *prompt,
                      size_t          n_prompt,
                      uint32_t        n_gen,
                      const uint32_t *ref_ids,
                      size_t          n_ref,
                      bool            reset_cache)
{
    char err[512];
    if (!nc5f_worker_reset_state(w, reset_cache, err, sizeof err)) {
        fprintf(stderr, "[%s] reset failed: %s\n", label, err);
        return false;
    }

    printf("\n=== TRIAL: %s (prompt=%zu tok, gen=%u tok, reset_cache=%d) ===\n",
           label, n_prompt, n_gen, reset_cache ? 1 : 0);
    fflush(stdout);

    struct timespec p0, p1;
    clock_gettime(CLOCK_MONOTONIC, &p0);
    nc5f_step_stats st{};
    uint64_t pf_hits = 0u, pf_misses = 0u;
    double pf_io_ms = 0.0;
    for (size_t i = 0u; i < n_prompt; ++i) {
        const bool is_last = (i + 1u == n_prompt);
        if (!nc5f_worker_step_token(w, prompt[i], is_last, nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "[%s] prefill tok %zu failed: %s\n", label, i, err);
            return false;
        }
        pf_hits += st.cache_hits;
        pf_misses += st.cache_misses;
        pf_io_ms += st.io_wait_ms;
    }
    clock_gettime(CLOCK_MONOTONIC, &p1);
    const double pf_s = elapsed_s(p0, p1);
    printf("  prefill: %zu tok in %.2fs (%.2f t/s) | hits=%llu misses=%llu (%.1f%%) io_wait=%.1fms | tok0=%u (logit=%.3f)\n",
           n_prompt, pf_s, (double)n_prompt / pf_s,
           (unsigned long long)pf_hits, (unsigned long long)pf_misses,
           100.0 * (double)pf_hits / (double)(pf_hits + pf_misses + 1e-9),
           pf_io_ms, st.next_token_id, st.next_token_logit);

    uint32_t gen_ids[1024];
    if (n_gen > 1024u) n_gen = 1024u;
    uint32_t cur_tok = st.next_token_id;
    gen_ids[0] = cur_tok;

    double dec_total_ms = 0.0, dec_io_ms = 0.0, dec_rt_ms = 0.0;
    uint64_t dec_hits = 0u, dec_misses = 0u, dec_mzg2 = 0u, dec_raw = 0u;
    const uint32_t ss_start = (n_gen > 20u) ? 8u : 0u;
    double ss_ms = 0.0, ss_io_ms = 0.0;
    uint64_t ss_hits = 0u, ss_misses = 0u;
    uint32_t ss_cnt = 0u;

    for (uint32_t g = 1u; g < n_gen; ++g) {
        if (!nc5f_worker_step_token(w, cur_tok, true, nullptr, &st, err, sizeof err)) {
            fprintf(stderr, "[%s] decode tok %u failed: %s\n", label, g, err);
            return false;
        }
        cur_tok = st.next_token_id;
        gen_ids[g] = cur_tok;
        dec_total_ms += st.total_ms;
        dec_io_ms += st.io_wait_ms;
        dec_rt_ms += st.router_sync_ms;
        dec_hits += st.cache_hits;
        dec_misses += st.cache_misses;
        dec_mzg2 += st.mzg2_misses;
        dec_raw += st.raw_misses;
        if (g >= ss_start) {
            ss_ms += st.total_ms;
            ss_io_ms += st.io_wait_ms;
            ss_hits += st.cache_hits;
            ss_misses += st.cache_misses;
            ss_cnt++;
        }
        if (g <= 6u || g % 32u == 0u || g + 1u == n_gen) {
            printf("    step %3u: id=%6u logit=%6.2f | %6.1f ms (io=%5.1f rt=%4.1f) | miss=%2u (mzg2=%u raw=%u)\n",
                   g, cur_tok, st.next_token_logit, st.total_ms, st.io_wait_ms, st.router_sync_ms,
                   st.cache_misses, st.mzg2_misses, st.raw_misses);
            fflush(stdout);
        }
    }

    const uint32_t dec_n = (n_gen > 1u) ? (n_gen - 1u) : 1u;
    printf("  DECODE ALL (%u steps): %.2f t/s (%.1f ms/tok | io=%.1f ms | rt=%.1f ms) | "
           "hit=%.2f%% (%.2f miss/L; mzg2=%llu raw=%llu)\n",
           dec_n, 1000.0 * (double)dec_n / dec_total_ms, dec_total_ms / (double)dec_n,
           dec_io_ms / (double)dec_n, dec_rt_ms / (double)dec_n,
           100.0 * (double)dec_hits / (double)(dec_hits + dec_misses + 1e-9),
           (double)dec_misses / ((double)dec_n * NC5F_MOE_LAYER_COUNT),
           (unsigned long long)dec_mzg2, (unsigned long long)dec_raw);
    if (ss_cnt > 0u) {
        printf("  DECODE STEADY (%u steps): %.2f t/s (%.1f ms/tok | io=%.1f ms) | "
               "hit=%.2f%% (%.2f miss/L) | VmRSS=%.2f GiB VmSwap=%llu KiB\n",
               ss_cnt, 1000.0 * (double)ss_cnt / ss_ms, ss_ms / (double)ss_cnt,
               ss_io_ms / (double)ss_cnt,
               100.0 * (double)ss_hits / (double)(ss_hits + ss_misses + 1e-9),
               (double)ss_misses / ((double)ss_cnt * NC5F_MOE_LAYER_COUNT),
               (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
               (unsigned long long)nc5f_worker_vm_swap_kib());
    }

    if (ref_ids && n_ref > 0u) {
        size_t cmp = (n_gen < n_ref) ? n_gen : n_ref;
        size_t match = 0u;
        int first_diff = -1;
        for (size_t i = 0u; i < cmp; ++i) {
            if (gen_ids[i] == ref_ids[i]) match++;
            else if (first_diff < 0) first_diff = (int)i;
        }
        printf("  PARITY vs REF: %zu/%zu exact (first_diff=%d)\n", match, cmp, first_diff);
    }
    fflush(stdout);
    return true;
}

int main(int argc, char **argv)
{
    nc5f_worker_config cfg{};
    cfg.max_context = 16384u;
    cfg.slots_per_layer = 228u;
    cfg.cache_policy = ERGO_CACHE_POLICY_GLOBAL_DLFU;
    cfg.dlfu_half_life = 32.0;
    cfg.static_q8 = false;
    cfg.shortcut_prefetch = true;
    cfg.force_raw_gguf = false;
    cfg.drive0_pct = 50u;

    const char *prompt_csv = nullptr, *prompt_file = nullptr;
    const char *ref_csv = nullptr, *ref_file = nullptr;
    const char *warm_file = nullptr, *warm_ref_file = nullptr;
    uint32_t n_gen = 40u, warm_gen = 64u;
    bool ab_shortcut = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) cfg.mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) cfg.mzg2_dir2 = argv[++i];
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
    if (n_warm > 0u) {
        nc5f_worker_set_shortcut_prefetch(w, true);
        ok = run_trial(w, "WARMUP_PROMPT", warm_p, n_warm, warm_gen, warm_ref, n_wref, true);
        if (ok && ab_shortcut) {
            nc5f_worker_set_shortcut_prefetch(w, true);
            ok = run_trial(w, "UNSEEN_SHORTCUT_ON", prompt, n_prompt, n_gen, ref_ids, n_ref, false);
        } else if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, cfg.shortcut_prefetch);
            ok = run_trial(w, cfg.shortcut_prefetch ? "UNSEEN_SHORTCUT_ON" : "UNSEEN_SHORTCUT_OFF",
                           prompt, n_prompt, n_gen, ref_ids, n_ref, false);
        }
    } else if (ab_shortcut) {
        nc5f_worker_set_shortcut_prefetch(w, true);
        ok = run_trial(w, "SHORTCUT_ON_COLD", prompt, n_prompt, n_gen, ref_ids, n_ref, true);
        if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, false);
            ok = run_trial(w, "SHORTCUT_OFF_COLD", prompt, n_prompt, n_gen, ref_ids, n_ref, true);
        }
        if (ok) {
            nc5f_worker_set_shortcut_prefetch(w, true);
            ok = run_trial(w, "SHORTCUT_ON_WARM", prompt, n_prompt, n_gen, ref_ids, n_ref, false);
        }
    } else {
        ok = run_trial(w, cfg.shortcut_prefetch ? "SHORTCUT_ON" : "SHORTCUT_OFF",
                       prompt, n_prompt, n_gen, ref_ids, n_ref, false);
    }

    nc5f_worker_destroy(w);
    free(prompt);
    free(warm_p);
    return ok ? 0 : 1;
}

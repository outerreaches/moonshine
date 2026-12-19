#include "ergo_tokenizer.h"
#include "ergo_worker.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static long read_proc_kb(const char *key) {
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -1;
    char line[256];
    long val = -1;
    const size_t klen = strlen(key);
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, key, klen) == 0) {
            val = strtol(line + klen, NULL, 10);
            break;
        }
    }
    fclose(fp);
    return val;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double pct_sorted(const double *s, uint32_t n, double q) {
    if (n == 0u) return 0.0;
    double idx = q * (double)(n - 1u);
    uint32_t lo = (uint32_t)floor(idx), hi = (uint32_t)ceil(idx);
    if (hi >= n) hi = n - 1u;
    return s[lo] * (1.0 - (idx - (double)lo)) + s[hi] * (idx - (double)lo);
}

static bool encode_ergo_prompt(const ergo_tokenizer *tok, const char *sys, const char *user,
                               ergo_token_buffer *out, char *err, size_t err_sz) {
    ergo_chat_message msgs[2];
    size_t n = 0u;
    if (sys && sys[0]) {
        memset(&msgs[n], 0, sizeof(msgs[n]));
        msgs[n].role = ERGO_ROLE_SYSTEM;
        msgs[n].content = sys;
        n++;
    }
    memset(&msgs[n], 0, sizeof(msgs[n]));
    msgs[n].role = ERGO_ROLE_USER;
    msgs[n].content = user;
    n++;
    ergo_chat_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.add_generation_prompt = true;
    opt.enable_thinking = true;
    return ergo_chat_render(tok, msgs, n, &opt, out, err, err_sz);
}

static void get_eval_prompt(int pid, const char **name, const char **sys, const char **user) {
    static const char *kSysEng = "You are a principal systems engineer providing rigorous, concrete technical designs.";
    static const char *kSysHist = "You are an aerospace systems historian writing precise technical explanations.";
    static const char *kSysJson = "You are a backend platform architect. Output clean OpenAI tool schemas and JSON specifications.";
    if (pid == 0) {
        *name = "dev_rust_btree"; *sys = kSysEng;
        *user = "Design and implement in Rust a cache-conscious B+ tree map with optimistic lock coupling "
                "(OLC), version counters, node split/merge protocols, prefix compression, and range iterators. "
                "Explain memory layout, ABA prevention, Epoch-based reclamation, and exact invariants.";
    } else if (pid == 1) {
        *name = "confirm_code_go_wal"; *sys = kSysEng;
        *user = "Write a complete Go engineering specification for a crash-safe write-ahead log (WAL) and "
                "replicated state machine using Raft with segmented log compaction, CRC32C record framing, "
                "group commit batching, torn-write detection on recovery, leader-lease linearizable reads, "
                "and joint-consensus membership changes.";
    } else if (pid == 2) {
        *name = "confirm_prose_apollo"; *sys = kSysHist;
        *user = "Write a detailed technical analysis of the Apollo 11 Lunar Module Guidance Computer (AGC) "
                "1202 and 1201 program alarms during powered descent. Explain the rendezvous radar cycle-stealing "
                "hardware fault, the Executive fixed-priority job scheduler, Waitlist timers, core-set exhaustion, "
                "and restart-protected BAILOUT recovery.";
    } else {
        *name = "confirm_tools_json"; *sys = kSysJson;
        *user = "Define a strict JSON Schema and OpenAI function-calling tool catalog for a multi-node GPU "
                "inference scheduler supporting admission control, KV-cache prefix affinity routing, health probes, "
                "graceful draining, and deterministic rollback.";
    }
}

typedef struct {
    char              name[96];
    ergo_rlens_config cfg;
} bench_arm;

static bool parse_arm(const char *spec, bench_arm *out) {
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", spec);
    out->cfg.mode = ERGO_RLENS_OFF;
    out->cfg.tau = 0.05f;
    out->cfg.prefix_frac = 0.60f;
    out->cfg.parity_hash = true;
    if (strcmp(spec, "OFF") == 0) return true;
    if (strcmp(spec, "SHADOW_D1") == 0) { out->cfg.mode = ERGO_RLENS_SHADOW_D1; return true; }

    char copy[160];
    snprintf(copy, sizeof(copy), "%s", spec);
    char *save = nullptr;
    char *tok = strtok_r(copy, ":", &save);
    if (!tok) return false;
    if (strcmp(tok, "B1B_D1") == 0) out->cfg.mode = ERGO_RLENS_B1B_D1;
    else if (strcmp(tok, "R32_D1") == 0) out->cfg.mode = ERGO_RLENS_R32_D1;
    else return false;

    while ((tok = strtok_r(nullptr, ":", &save)) != nullptr) {
        if (strncmp(tok, "tau=", 4) == 0) out->cfg.tau = strtof(tok + 4, nullptr);
        else if (strncmp(tok, "pref=", 5) == 0) out->cfg.prefix_frac = strtof(tok + 5, nullptr);
        else if (strncmp(tok, "fire=", 5) == 0) out->cfg.fire_at_inflight = (uint8_t)atoi(tok + 5);
        else if (strncmp(tok, "mbm=", 4) == 0) out->cfg.prefix_bytes_miss = (uint32_t)(strtod(tok + 4, nullptr) * 1024.0 * 1024.0);
        else if (strncmp(tok, "mb0=", 4) == 0) out->cfg.prefix_bytes_0miss = (uint32_t)(strtod(tok + 4, nullptr) * 1024.0 * 1024.0);
        else return false;
    }
    return true;
}

typedef struct {
    char             name[96];
    ergo_rlens_mode  mode;
    uint32_t         n_tokens;
    uint32_t        *tokens;
    double          *tok_ms;
    float           *last_logits;
    uint64_t         kv_fp;
    double           wall_s;
    double           p50_ms;
    double           p95_ms;
    double           max_ms;
    ergo_rlens_stats stats;
    long             vmswap_kb;
} arm_result;

static bool run_arm(ergo_worker *w, const uint32_t *prompt_ids, uint32_t prompt_len,
                    uint32_t first_tok, const bench_arm *arm, uint32_t max_tokens,
                    arm_result *res, char *err, size_t err_sz) {
    memset(res, 0, sizeof(*res));
    snprintf(res->name, sizeof(res->name), "%s", arm->name);
    res->mode = arm->cfg.mode;
    res->tokens = (uint32_t *)calloc(max_tokens ? max_tokens : 1u, sizeof(uint32_t));
    res->tok_ms = (double *)calloc(max_tokens ? max_tokens : 1u, sizeof(double));
    res->last_logits = (float *)calloc(ERGO_VOCAB_SIZE, sizeof(float));
    if (!res->tokens || !res->tok_ms || !res->last_logits) {
        snprintf(err, err_sz, "OOM");
        return false;
    }

    ergo_rlens_config off = { ERGO_RLENS_OFF, 0.0f, 1.0f, false, nullptr, 0u, 0u, 0u };
    if (!ergo_worker_rlens_configure(w, &off, err, err_sz)) return false;
    ergo_worker_reset_state(w);
    if (!ergo_worker_reset_expert_cache(w, err, err_sz)) return false;

    /* Prefill prompt identically (cold cache start before prefill, exact same warm state post-prefill). */
    ergo_step_result pr;
    if (!ergo_worker_prefill_tokens(w, prompt_ids, prompt_len, true, &pr, err, err_sz)) return false;
    uint32_t cur = pr.next_token;
    (void)first_tok;

    if (!ergo_worker_rlens_configure(w, &arm->cfg, err, err_sz)) return false;
    ergo_worker_rlens_reset_stats(w);

    const double t0 = now_s();
    for (uint32_t i = 0u; i < max_tokens; i++) {
        ergo_step_result sr;
        const double ts0 = now_s();
        if (!ergo_worker_decode_token(w, cur, true, &sr, err, err_sz)) return false;
        res->tok_ms[res->n_tokens] = (now_s() - ts0) * 1e3;
        res->tokens[res->n_tokens++] = sr.next_token;
        cur = sr.next_token;
        if (cur == ERGO_TOKEN_EOS || cur == ERGO_TOKEN_CTRL100) break;
    }
    res->wall_s = now_s() - t0;

    if (res->n_tokens > 0u) {
        double *sorted = (double *)malloc(res->n_tokens * sizeof(double));
        if (sorted) {
            memcpy(sorted, res->tok_ms, res->n_tokens * sizeof(double));
            qsort(sorted, res->n_tokens, sizeof(double), cmp_dbl);
            res->p50_ms = pct_sorted(sorted, res->n_tokens, 0.50);
            res->p95_ms = pct_sorted(sorted, res->n_tokens, 0.95);
            res->max_ms = sorted[res->n_tokens - 1u];
            free(sorted);
        }
    }
    if (!ergo_worker_copy_logits(w, res->last_logits, ERGO_VOCAB_SIZE, err, err_sz)) return false;
    res->kv_fp = ergo_worker_kv_fingerprint(w);
    ergo_worker_rlens_get_stats(w, &res->stats);
    res->vmswap_kb = read_proc_kb("VmSwap:");

    const ergo_rlens_stats *s = &res->stats;
    const double tps = res->n_tokens / (res->wall_s > 1e-9 ? res->wall_s : 1e-9);
    const double ms_tok = (res->wall_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double prec = s->pf_submitted ? 100.0 * (double)s->pf_matched / (double)s->pf_submitted : 0.0;
    const uint64_t total_phys = s->demand_read_bytes + s->pf_false_bytes;
    const double amp = s->demand_read_bytes ? (double)total_phys / (double)s->demand_read_bytes : 1.0;
    const double lead_ms = s->pf_lead_count ? (s->pf_lead_s * 1e3) / (double)s->pf_lead_count : 0.0;
    const double clean_ms = s->demand_io_clean_n ? (s->demand_io_clean_s * 1e3) / (double)s->demand_io_clean_n : 0.0;
    const double false_ms = s->demand_io_false_n ? (s->demand_io_false_s * 1e3) / (double)s->demand_io_false_n : 0.0;

    printf("  %-32s | %.4f t/s | mean=%6.1f p50=%6.1f p95=%6.1f max=%6.1f ms | "
           "pf=%4llu/%4llu (P=%4.1f%% d=%llu j=%llu 0m=%llu) | "
           "amp=%.4fx (pref=%.1fM suf=%.1fM false=%.1fM dem=%.1fM) | "
           "lead=%.2fms pfW=%.1f sufW=%.1f ho=%.2f dr=%.1f | dClean=%.2f dFalse=%.2f ms/m | swap=%ldkB\n",
           res->name, tps, ms_tok, res->p50_ms, res->p95_ms, res->max_ms,
           (unsigned long long)s->pf_matched, (unsigned long long)s->pf_submitted, prec,
           (unsigned long long)s->pf_done_before_demand, (unsigned long long)s->pf_joined,
           (unsigned long long)s->pf_submitted_0miss_prev,
           amp, (double)s->pf_prefix_bytes / (1024.0 * 1024.0),
           (double)s->pf_suffix_bytes / (1024.0 * 1024.0),
           (double)s->pf_false_bytes / (1024.0 * 1024.0),
           (double)s->demand_read_bytes / (1024.0 * 1024.0),
           lead_ms,
           (s->pf_prefix_wait_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u),
           (s->pf_suffix_wait_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u),
           (s->pf_handoff_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u),
           (s->pf_unmatched_drain_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u),
           clean_ms, false_ms, res->vmswap_kb);
    if (arm->cfg.mode == ERGO_RLENS_SHADOW_D1) {
        const double m_mean = s->shadow_miss_n ? s->shadow_miss_sum_ms / (double)s->shadow_miss_n : 0.0;
        const double z_mean = s->shadow_0miss_n ? s->shadow_0miss_sum_ms / (double)s->shadow_0miss_n : 0.0;
        printf("    [SHADOW_D1 T_opp] prev_miss>=1 (n=%llu): mean=%.3f p10=%.3f p50=%.3f p90=%.3f ms | "
               "prev_0miss (n=%llu): mean=%.3f p10=%.3f p50=%.3f p90=%.3f ms | hint_wait=%.2f ms/tok\n",
               (unsigned long long)s->shadow_miss_n, m_mean,
               s->shadow_miss_p10_ms, s->shadow_miss_p50_ms, s->shadow_miss_p90_ms,
               (unsigned long long)s->shadow_0miss_n, z_mean,
               s->shadow_0miss_p10_ms, s->shadow_0miss_p50_ms, s->shadow_0miss_p90_ms,
               (s->hint_wait_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u));
    }
    fflush(stdout);
    return true;
}

static bool check_exact(const arm_result *ref, const arm_result *cand) {
    uint32_t mm = 0u;
    const uint32_t n = ref->n_tokens < cand->n_tokens ? ref->n_tokens : cand->n_tokens;
    for (uint32_t i = 0u; i < n; i++) if (ref->tokens[i] != cand->tokens[i]) mm++;
    if (ref->n_tokens != cand->n_tokens) mm += 1000u;
    float max_ldiff = 0.0f;
    for (uint32_t v = 0u; v < ERGO_VOCAB_SIZE; v++) {
        float d = fabsf(ref->last_logits[v] - cand->last_logits[v]);
        if (d > max_ldiff) max_ldiff = d;
    }
    const bool kv_ok = (ref->kv_fp == cand->kv_fp);
    const bool st_ok = (ref->stats.route_fnv64 == cand->stats.route_fnv64) &&
                       (ref->stats.weight_fnv64 == cand->stats.weight_fnv64) &&
                       (ref->stats.cache_fnv64 == cand->stats.cache_fnv64);
    const bool m_ok = (ref->stats.demand_misses == cand->stats.demand_misses) &&
                      (ref->stats.demand_read_bytes == cand->stats.demand_read_bytes);
    const bool ok = (mm == 0u && max_ldiff == 0.0f && kv_ok && st_ok && m_ok);
    const double gain = ((ref->wall_s / cand->wall_s) - 1.0) * 100.0;
    const double saved = (ref->wall_s - cand->wall_s) * 1e3 / (double)(n ? n : 1u);
    printf("    -> %-30s | %s | gain=%+6.2f%% (%+6.1f ms/tok) | dp95=%+6.1fms | "
           "tok=%u/%u maxL=%.6f kv=%s step3=%s misses=%llu/%llu\n",
           cand->name, ok ? "EXACT PASS" : "EXACT FAIL", gain, saved, cand->p95_ms - ref->p95_ms,
           mm, ref->n_tokens, max_ldiff, kv_ok ? "OK" : "DIFF", st_ok ? "OK" : "DIFF",
           (unsigned long long)cand->stats.demand_misses, (unsigned long long)ref->stats.demand_misses);
    fflush(stdout);
    return ok;
}

int main(int argc, char **argv) {
    const char *model_root = getenv("MOONSHINE_ERGO_MODEL");
    const char *dump_calib = nullptr;
    const char *r32_path = nullptr;
    const char *arms_arg = nullptr;
    const char *csv_path = nullptr;
    uint16_t slots = 58u;
    uint32_t tokens = 64u;
    uint32_t calib_tokens = 160u;
    int prompt_id = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_root = argv[++i];
        else if (strcmp(argv[i], "--dump-calib") == 0 && i + 1 < argc) dump_calib = argv[++i];
        else if (strcmp(argv[i], "--r32") == 0 && i + 1 < argc) r32_path = argv[++i];
        else if (strcmp(argv[i], "--arms") == 0 && i + 1 < argc) arms_arg = argv[++i];
        else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--calib-tokens") == 0 && i + 1 < argc) calib_tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_id = atoi(argv[++i]);
        else {
            fprintf(stderr, "Usage: ergo_rlens_bench [--model DIR] [--dump-calib OUT] [--r32 FILE] "
                            "[--arms LIST] [--slots N] [--tokens N] [--prompt 0..3] [--csv OUT]\n");
            return 2;
        }
    }

    if (!model_root || !model_root[0]) {
        fprintf(stderr, "Error: pass --model <Ergo-MZG2-bundle-dir> or set MOONSHINE_ERGO_MODEL\n");
        return 2;
    }
    char err[512] = {0};
    ergo_tokenizer *tok = nullptr;
    if (!ergo_tokenizer_create(&tok, model_root, err, sizeof(err))) {
        fprintf(stderr, "tokenizer failed: %s\n", err);
        return 1;
    }

    ergo_worker_config cfg;
    ergo_worker_config_init(&cfg);
    cfg.model_root = model_root;
    cfg.max_context = 4096u;
    cfg.chunk_tokens = 512u;
    cfg.cache_slots = slots;
    cfg.io_qd = 2u;
    cfg.cache_half_life = 16.0;
    cfg.static_q8 = true;
    cfg.prefill_warm_cache = true;
    cfg.check_headroom = false;

    const double t_init = now_s();
    ergo_worker *w = nullptr;
    if (!ergo_worker_create(&w, &cfg, err, sizeof(err))) {
        fprintf(stderr, "ergo_worker_create failed: %s\n", err);
        return 1;
    }
    printf("[INIT] Ergo ready in %.2fs | slots=%u/L | mzg2=%d | swap=%ldkB\n",
           now_s() - t_init, slots, ergo_worker_using_mzg2(w) ? 1 : 0, read_proc_kb("VmSwap:"));
    fflush(stdout);

    if (dump_calib) {
        static const char *kSys = "You are a concise, precise technical expert.";
        static const char *kTrain[3] = {
            "Write a lock-free C++17 single-producer single-consumer ring buffer with explicit memory_order_acquire and memory_order_release semantics, cache-line padding to prevent false sharing, and a brief proof of progress.",
            "Explain the unified-memory roofline tradeoffs of running 400B-to-1.5T Mixture-of-Experts models from local NVMe SSDs on a 192 GB APU versus discrete GPUs, covering PCIe bandwidth, LPDDR5X saturation, and expert cache hit rates.",
            "Prove rigorously that there are infinitely many prime numbers congruent to 3 modulo 4, explain why the naive Euclidean product fails for 1 modulo 4, and show how quadratic reciprocity resolves the 1 modulo 4 case."
        };
        ergo_rlens_config dcfg = { ERGO_RLENS_DUMP_CALIB, 0.0f, 1.0f, false, dump_calib, 0u, 0u, 0u };
        if (!ergo_worker_rlens_configure(w, &dcfg, err, sizeof(err))) {
            fprintf(stderr, "dump configure failed: %s\n", err);
            return 1;
        }
        const double td0 = now_s();
        for (int p = 0; p < 3; p++) {
            ergo_token_buffer tb = {};
            if (!encode_ergo_prompt(tok, kSys, kTrain[p], &tb, err, sizeof(err))) return 1;
            ergo_worker_reset_state(w);
            ergo_step_result sr;
            if (!ergo_worker_prefill_tokens(w, tb.ids, (uint32_t)tb.count, true, &sr, err, sizeof(err))) return 1;
            printf("[DUMP %d/3] prefilled %zu tok -> decoding %u tok...\n", p + 1, tb.count, calib_tokens);
            fflush(stdout);
            uint32_t cur = sr.next_token;
            for (uint32_t t = 0u; t < calib_tokens; t++) {
                if (!ergo_worker_decode_token(w, cur, true, &sr, err, sizeof(err))) return 1;
                cur = sr.next_token;
                if (cur == ERGO_TOKEN_EOS || cur == ERGO_TOKEN_CTRL100) break;
            }
            ergo_token_buffer_free(&tb);
        }
        ergo_rlens_config off = { ERGO_RLENS_OFF, 0.0f, 1.0f, false, nullptr, 0u, 0u, 0u };
        (void)ergo_worker_rlens_configure(w, &off, err, sizeof(err));
        printf("[DUMP DONE] %.2fs | wrote %s | swap=%ldkB\n", now_s() - td0, dump_calib, read_proc_kb("VmSwap:"));
        if (!arms_arg) {
            ergo_worker_destroy(w);
            ergo_tokenizer_destroy(tok);
            return 0;
        }
    }

    if (r32_path) {
        if (!ergo_worker_rlens_load_r32(w, r32_path, err, sizeof(err))) {
            fprintf(stderr, "load r32 failed: %s\n", err);
            return 1;
        }
        printf("[R32] loaded %s\n", r32_path);
    }

    const char *pname = nullptr, *psys = nullptr, *puser = nullptr;
    get_eval_prompt(prompt_id, &pname, &psys, &puser);
    ergo_token_buffer ptb = {};
    if (!encode_ergo_prompt(tok, psys, puser, &ptb, err, sizeof(err))) {
        fprintf(stderr, "prompt encode failed: %s\n", err);
        return 1;
    }

    const char *astr = arms_arg ? arms_arg : "OFF,SHADOW_D1,B1B_D1:pref=0.50:tau=0.07";
    bench_arm arms[24];
    int n_arms = 0;
    char *acopy = strdup(astr);
    char *save = nullptr;
    for (char *p = strtok_r(acopy, ",", &save); p && n_arms < 24; p = strtok_r(nullptr, ",", &save)) {
        if (!parse_arm(p, &arms[n_arms])) {
            fprintf(stderr, "bad arm spec: %s\n", p);
            return 2;
        }
        n_arms++;
    }
    free(acopy);

    int ref_idx = 0;
    for (int i = 0; i < n_arms; i++) if (arms[i].cfg.mode == ERGO_RLENS_OFF) { ref_idx = i; break; }

    arm_result results[24];
    printf("\n==================== ERGO R-LENS BENCH [%s] (%u tok, slots=%u/L) ====================\n",
           pname, tokens, slots);
    for (int i = 0; i < n_arms; i++) {
        if (!run_arm(w, ptb.ids, (uint32_t)ptb.count, 0u, &arms[i], tokens, &results[i], err, sizeof(err))) {
            fprintf(stderr, "arm %s failed: %s\n", arms[i].name, err);
            return 1;
        }
    }

    bool all_ok = true;
    printf("  --- PARITY & PAIRED DELTA vs %s (ref arm #%d) ---\n", results[ref_idx].name, ref_idx);
    for (int i = 0; i < n_arms; i++) {
        if (i == ref_idx) continue;
        if (!check_exact(&results[ref_idx], &results[i])) all_ok = false;
    }

    if (csv_path) {
        FILE *cf = fopen(csv_path, "w");
        if (cf) {
            fprintf(cf, "prompt,arm,order_idx,tok_idx,tok_id,tok_ms\n");
            for (int i = 0; i < n_arms; i++) {
                for (uint32_t t = 0u; t < results[i].n_tokens; t++) {
                    fprintf(cf, "%s,%s,%d,%u,%u,%.4f\n",
                            pname, results[i].name, i, t, results[i].tokens[t], results[i].tok_ms[t]);
                }
            }
            fclose(cf);
            printf("[CSV] wrote %s\n", csv_path);
        }
    }

    for (int i = 0; i < n_arms; i++) {
        free(results[i].tokens);
        free(results[i].tok_ms);
        free(results[i].last_logits);
    }
    ergo_token_buffer_free(&ptb);
    ergo_worker_destroy(w);
    ergo_tokenizer_destroy(tok);
    return all_ok ? 0 : 3;
}

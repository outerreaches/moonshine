#include "k3_engine.h"
#include "k3_rlens_math.h"
#include "k3_tokenizer.h"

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

static bool encode_prompt(k3_tokenizer *tok, const char *sys, const char *user,
                          bool thinking, const char *effort,
                          k3_token_buffer *out, char *err, size_t err_sz) {
    k3_chat_message msgs[2];
    size_t nmsg = 0u;
    if (sys && sys[0]) {
        memset(&msgs[nmsg], 0, sizeof(msgs[nmsg]));
        msgs[nmsg].role = K3_CHAT_ROLE_SYSTEM;
        msgs[nmsg].content = sys;
        nmsg++;
    }
    memset(&msgs[nmsg], 0, sizeof(msgs[nmsg]));
    msgs[nmsg].role = K3_CHAT_ROLE_USER;
    msgs[nmsg].content = user;
    nmsg++;

    k3_chat_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.add_generation_prompt = true;
    opt.thinking = thinking;
    opt.thinking_effort = effort;
    return k3_tokenizer_encode_chat(tok, msgs, nmsg, &opt, out, err, err_sz);
}

typedef struct {
    char            name[96];
    k3_rlens_config cfg;
} bench_arm;

static bool parse_arm(const char *spec, bench_arm *out) {
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", spec);
    out->cfg.mode = K3_RLENS_OFF;
    out->cfg.qd = 2u;
    out->cfg.tau_kda = 0.02f;
    out->cfg.tau_dsa = 0.02f;
    out->cfg.skip_attnres_boundary = true;
    out->cfg.d05_layer1_fallback = false;
    out->cfg.d05_boundary_tau = 100.0f;
    out->cfg.fire_at_inflight = 1u;

    if (strcmp(spec, "OFF") == 0) return true;

    char copy[128];
    snprintf(copy, sizeof(copy), "%s", spec);
    char *save_inner = NULL;
    char *tok = strtok_r(copy, ":", &save_inner);
    if (!tok) return false;
    if (strcmp(tok, "B1A_D05") == 0) { out->cfg.mode = K3_RLENS_B1A_D05; out->cfg.qd = 1u; }
    else if (strcmp(tok, "R0_D05") == 0) { out->cfg.mode = K3_RLENS_R0_D05; out->cfg.qd = 1u; }
    else if (strcmp(tok, "R0_D1") == 0) { out->cfg.mode = K3_RLENS_R0_D1; out->cfg.qd = 2u; }
    else return false;

    bool set_taud = false;
    while ((tok = strtok_r(NULL, ":", &save_inner)) != NULL) {
        if (strncmp(tok, "qd=", 3) == 0) out->cfg.qd = (uint32_t)strtoul(tok + 3, NULL, 10);
        else if (strncmp(tok, "tau=", 4) == 0) {
            out->cfg.tau_kda = strtof(tok + 4, NULL);
            if (!set_taud) out->cfg.tau_dsa = out->cfg.tau_kda;
        }
        else if (strncmp(tok, "taud=", 5) == 0) { out->cfg.tau_dsa = strtof(tok + 5, NULL); set_taud = true; }
        else if (strncmp(tok, "fire=", 5) == 0) out->cfg.fire_at_inflight = (uint32_t)strtoul(tok + 5, NULL, 10);
        else if (strncmp(tok, "l1=", 3) == 0) out->cfg.d05_layer1_fallback = (atoi(tok + 3) != 0);
        else if (strncmp(tok, "btau=", 5) == 0) out->cfg.d05_boundary_tau = strtof(tok + 5, NULL);
        else if (strncmp(tok, "skip=", 5) == 0) out->cfg.skip_attnres_boundary = (atoi(tok + 5) != 0);
        else return false;
    }
    return true;
}

typedef struct {
    char                   name[96];
    uint32_t               n_tokens;
    uint32_t              *tokens;
    double                 wall_s;
    k3_rlens_stats         stats;
    k3_engine_state_digest digest;
    long                   vmswap_kb;
} arm_result;

static bool run_arm(k3_engine *engine, const char *state_path, uint32_t first_tok,
                    const bench_arm *arm, uint32_t max_tokens, arm_result *res,
                    char *err, size_t err_sz) {
    memset(res, 0, sizeof(*res));
    memcpy(res->name, arm->name, sizeof(res->name)); res->name[sizeof(res->name)-1] = 0;
    res->tokens = (uint32_t *)calloc(max_tokens, sizeof(uint32_t));
    if (!res->tokens) {
        snprintf(err, err_sz, "OOM allocating token buffer");
        return false;
    }

    if (!k3_engine_reset_state(engine, true, err, err_sz)) return false;
    k3_engine_state_file_info finfo;
    if (!k3_engine_import_state(engine, state_path, &finfo, err, err_sz)) return false;
    if (!k3_engine_rlens_configure(engine, &arm->cfg, err, err_sz)) return false;
    k3_engine_rlens_reset_stats(engine);

    const double t0 = now_s();
    uint32_t cur = first_tok;
    for (uint32_t t = 0u; t < max_tokens; t++) {
        uint32_t nxt = 0u;
        float val = 0.0f;
        if (!k3_engine_forward_token(engine, cur, &nxt, &val, err, err_sz)) return false;
        res->tokens[t] = nxt;
        res->n_tokens = t + 1u;
        cur = nxt;
        if (nxt == K3_TOKEN_EOS || nxt == K3_TOKEN_END_OF_MSG) break;
    }
    res->wall_s = now_s() - t0;
    k3_engine_rlens_get_stats(engine, &res->stats);
    res->vmswap_kb = read_proc_kb("VmSwap:");
    if (!k3_engine_get_state_digest(engine, &res->digest, err, err_sz)) return false;

    const k3_rlens_stats *s = &res->stats;
    const double tps = res->n_tokens / (res->wall_s > 1e-9 ? res->wall_s : 1e-9);
    const double ms_tok = 1000.0 * res->wall_s / (res->n_tokens ? res->n_tokens : 1u);
    const double hit_pct = s->demand_accesses ? (100.0 * s->demand_hits / s->demand_accesses) : 0.0;
    const double prec = s->pf_submitted ? (100.0 * s->pf_matched / s->pf_submitted) : 0.0;
    const double kda_p = s->pf_kda_submitted ? (100.0 * s->pf_kda_matched / s->pf_kda_submitted) : 0.0;
    const double dsa_p = s->pf_dsa_submitted ? (100.0 * s->pf_dsa_matched / s->pf_dsa_submitted) : 0.0;
    const double amp = s->demand_read_bytes
        ? ((double)(s->demand_read_bytes + s->pf_false_bytes) / (double)s->demand_read_bytes)
        : 1.0;
    const double lead = s->pf_lead_count ? (1000.0 * s->pf_lead_s / s->pf_lead_count) : 0.0;
    const double pre_kda = s->kda_layers ? (1000.0 * s->kda_pre_moe_s / s->kda_layers) : 0.0;
    const double pre_dsa = s->dsa_layers ? (1000.0 * s->dsa_pre_moe_s / s->dsa_layers) : 0.0;
    const double esync = s->layers_decoded ? (1000.0 * s->expert_sync_s / s->layers_decoded) : 0.0;
    const double iow = 1000.0 * s->io_wait_demand_s / (res->n_tokens ? res->n_tokens : 1u);
    const double pfw = 1000.0 * s->pf_wait_s / (res->n_tokens ? res->n_tokens : 1u);
    const double sub = 1000.0 * s->pf_submit_s / (res->n_tokens ? res->n_tokens : 1u);

    printf("  %-34s | %6.4f t/s | %6.1f ms/tok | hit=%5.2f%% | pf=%5llu/%5llu (P=%4.1f%% K=%4.1f%% D=%4.1f%% done=%llu join=%llu) | amp=%.3fx | lead=%.2fms | pre=%.2f/%.2f es=%.2f sub=%.1f ioW=%.1f+%.1f | swap=%ldkB\n",
           res->name, tps, ms_tok, hit_pct,
           (unsigned long long)s->pf_matched, (unsigned long long)s->pf_submitted,
           prec, kda_p, dsa_p,
           (unsigned long long)s->pf_done_before_demand, (unsigned long long)s->pf_joined,
           amp, lead, pre_kda, pre_dsa, esync, sub, iow, pfw, res->vmswap_kb);
    fflush(stdout);
    return true;
}

static bool check_exact(const arm_result *ref, const arm_result *cand) {
    uint32_t mm = 0u;
    const uint32_t n = ref->n_tokens < cand->n_tokens ? ref->n_tokens : cand->n_tokens;
    for (uint32_t i = 0u; i < n; i++) {
        if (ref->tokens[i] != cand->tokens[i]) mm++;
    }
    const bool tok_ok = (ref->n_tokens == cand->n_tokens) && (mm == 0u);
    const bool hash_ok =
        ref->digest.token_position == cand->digest.token_position &&
        ref->digest.kda_state_hash == cand->digest.kda_state_hash &&
        ref->digest.kda_conv_hash == cand->digest.kda_conv_hash &&
        ref->digest.mla_cache_hash == cand->digest.mla_cache_hash &&
        ref->digest.dsa_index_cache_hash == cand->digest.dsa_index_cache_hash &&
        ref->digest.attn_res_hash == cand->digest.attn_res_hash;
    const bool miss_ok = (ref->stats.demand_misses == cand->stats.demand_misses);
    const double gain = 100.0 * ((cand->n_tokens / cand->wall_s) / (ref->n_tokens / ref->wall_s) - 1.0);
    const bool ok = tok_ok && hash_ok && miss_ok;
    printf("    -> %s | gain=%+6.2f%% | tok_mm=%u/%u | 5_hashes=%s | misses=%llu/%llu\n",
           ok ? "EXACT PASS" : "EXACT FAIL!!!", gain, mm, n,
           hash_ok ? "OK" : "MISMATCH",
           (unsigned long long)cand->stats.demand_misses,
           (unsigned long long)ref->stats.demand_misses);
    fflush(stdout);
    return ok;
}

int main(int argc, char **argv) {
    const char *model_root = getenv("MOONSHINE_MODEL");
    const char *calib_out = NULL;
    const char *calib_in = NULL;
    const char *state_path = "/tmp/k3_rlens_audit_state.bin";
    const char *arms_arg = NULL;
    uint16_t slots = 54u;
    uint32_t context = 2048u;
    uint32_t tokens = 64u;
    bool reuse_state = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_root = argv[++i];
        else if (strcmp(argv[i], "--calibrate") == 0 && i + 1 < argc) calib_out = argv[++i];
        else if (strcmp(argv[i], "--calib") == 0 && i + 1 < argc) calib_in = argv[++i];
        else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) state_path = argv[++i];
        else if (strcmp(argv[i], "--arms") == 0 && i + 1 < argc) arms_arg = argv[++i];
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) context = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--reuse-state") == 0) reuse_state = true;
        else {
            fprintf(stderr, "Usage: k3_rlens_bench [--model DIR] [--calibrate OUT] [--calib IN] [--arms LIST] [--slots N] [--tokens N] [--state PATH] [--reuse-state]\n");
            return 2;
        }
    }

    if (!model_root || !model_root[0]) {
        fprintf(stderr, "Error: pass --model <K3.1-bundle-dir> or set MOONSHINE_MODEL\n");
        return 2;
    }
    char err[512] = {0};
    k3_tokenizer *tok = NULL;
    if (!k3_tokenizer_create(&tok, model_root, err, sizeof(err))) {
        fprintf(stderr, "tokenizer failed: %s\n", err);
        return 1;
    }
    k3_engine *engine = NULL;
    k3_engine_stats estats;
    if (!k3_engine_create(&engine, model_root, context, slots, 16u, true, &estats, err, sizeof(err))) {
        fprintf(stderr, "k3_engine_create failed: %s\n", err);
        return 1;
    }
    printf("[INIT] K3.1 ready in %.2fs | slots=%u/L (%.2f GiB) | mzg2=%d | swap=%ldkB\n",
           estats.startup_seconds, slots, estats.cache_bytes / (1024.0 * 1024.0 * 1024.0),
           (int)estats.mzg2_store, read_proc_kb("VmSwap:"));
    fflush(stdout);

    if (calib_out) {
        static const char *cal_prompts[3] = {
            "Write a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 with acquire-release atomics and cache-line padding to prevent false sharing. Explain each memory ordering choice.",
            "Write a concise systems engineering essay comparing unified-memory APUs with discrete PCIe GPUs for sparse Mixture-of-Experts inference, focusing on memory bandwidth and NVMe streaming bottlenecks.",
            "Prove rigorously that there are infinitely many prime numbers congruent to 3 modulo 4, and explain why the exact same elementary proof template fails for primes congruent to 1 modulo 4."
        };
        k3_rlens_config ccfg;
        memset(&ccfg, 0, sizeof(ccfg));
        ccfg.mode = K3_RLENS_CALIB_R0;
        ccfg.qd = 1u;
        ccfg.skip_attnres_boundary = true;
        ccfg.d05_boundary_tau = 100.0f;
        if (!k3_engine_rlens_configure(engine, &ccfg, err, sizeof(err))) {
            fprintf(stderr, "calib configure failed: %s\n", err);
            return 1;
        }
        const double t0 = now_s();
        for (int p = 0; p < 3; p++) {
            k3_token_buffer tb = {0};
            if (!encode_prompt(tok, "You are a helpful technical assistant.", cal_prompts[p], true, "low", &tb, err, sizeof(err)) ||
                !k3_engine_reset_state(engine, true, err, sizeof(err))) {
                fprintf(stderr, "calib prep %d failed: %s\n", p, err);
                return 1;
            }
            uint32_t cur = 0u;
            float val = 0.0f;
            k3_engine_prefill_stats ps;
            if (!k3_engine_forward_range(engine, tb.data, (uint32_t)tb.count, &cur, &val, &ps, err, sizeof(err))) {
                fprintf(stderr, "calib prefill %d failed: %s\n", p, err);
                return 1;
            }
            printf("[CALIB %d/3] prefilled %zu tok -> decoding %u tok...\n", p + 1, tb.count, tokens);
            fflush(stdout);
            for (uint32_t t = 0u; t < tokens; t++) {
                uint32_t nxt = 0u;
                if (!k3_engine_forward_token(engine, cur, &nxt, &val, err, sizeof(err))) {
                    fprintf(stderr, "calib decode failed: %s\n", err);
                    return 1;
                }
                cur = nxt;
                if (nxt == K3_TOKEN_EOS || nxt == K3_TOKEN_END_OF_MSG) break;
            }
            k3_token_buffer_free(&tb);
        }
        if (!k3_engine_rlens_save_calib(engine, calib_out, err, sizeof(err))) {
            fprintf(stderr, "save calib failed: %s\n", err);
            return 1;
        }
        printf("[CALIB DONE] %.2fs | saved %s | swap=%ldkB\n", now_s() - t0, calib_out, read_proc_kb("VmSwap:"));
        if (!arms_arg) {
            k3_engine_destroy(engine);
            k3_tokenizer_destroy(tok);
            return 0;
        }
        calib_in = calib_out;
    }

    if (calib_in) {
        if (!k3_engine_rlens_load_calib(engine, calib_in, err, sizeof(err))) {
            fprintf(stderr, "load calib failed: %s\n", err);
            return 1;
        }
    }

    uint32_t first_tok = 0u;
    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s.tok", state_path);
    bool loaded_tok = false;
    if (reuse_state) {
        FILE *fp = fopen(tok_path, "rb");
        if (fp) {
            loaded_tok = (fread(&first_tok, sizeof(uint32_t), 1u, fp) == 1u);
            fclose(fp);
        }
    }
    if (!loaded_tok) {
        k3_token_buffer tb = {0};
        const char *prompt =
            "Write a comprehensive engineering specification and complete Rust architectural design for a Raft-based distributed key-value store with crash-safe write-ahead logging, segmented log compaction, snapshot streaming, linearizable leader-lease reads, and joint-consensus membership changes. Detail all core structs, disk frame layouts, state machine invariants, concurrency locking rules, and failure-recovery edge cases thoroughly without skipping any section.";
        if (!encode_prompt(tok, "You are a principal systems engineer providing rigorous, detailed technical designs.",
                           prompt, true, "high", &tb, err, sizeof(err)) ||
            !k3_engine_reset_state(engine, true, err, sizeof(err))) {
            fprintf(stderr, "prompt prep failed: %s\n", err);
            return 1;
        }
        k3_rlens_config off_cfg;
        memset(&off_cfg, 0, sizeof(off_cfg));
        off_cfg.mode = K3_RLENS_OFF;
        off_cfg.qd = 1u;
        off_cfg.d05_boundary_tau = 100.0f;
        (void)k3_engine_rlens_configure(engine, &off_cfg, err, sizeof(err));
        float val = 0.0f;
        k3_engine_prefill_stats ps;
        const double t0 = now_s();
        if (!k3_engine_forward_range(engine, tb.data, (uint32_t)tb.count, &first_tok, &val, &ps, err, sizeof(err))) {
            fprintf(stderr, "prefill failed: %s\n", err);
            return 1;
        }
        k3_engine_state_file_info finfo;
        if (!k3_engine_export_state(engine, state_path, &finfo, err, sizeof(err))) {
            fprintf(stderr, "export failed: %s\n", err);
            return 1;
        }
        FILE *fp = fopen(tok_path, "wb");
        if (fp) { fwrite(&first_tok, sizeof(uint32_t), 1u, fp); fclose(fp); }
        printf("[PREFILL] %zu tok in %.2fs -> first_tok=%u | state=%s\n", tb.count, now_s() - t0, first_tok, state_path);
        k3_token_buffer_free(&tb);
    }

    const char *astr = arms_arg ? arms_arg : "OFF,R0_D1:qd=2:tau=0.02:fire=1,R0_D1:qd=2:tau=0.00:fire=1";
    bench_arm arms[24];
    int n_arms = 0;
    char *acopy = strdup(astr);
    char *save_outer = NULL;
    for (char *p = strtok_r(acopy, ",", &save_outer); p && n_arms < 24; p = strtok_r(NULL, ",", &save_outer)) {
        if (!parse_arm(p, &arms[n_arms])) {
            fprintf(stderr, "bad arm spec: %s\n", p);
            return 2;
        }
        n_arms++;
    }
    free(acopy);

    arm_result results[24];
    bool all_ok = true;
    printf("\n==================== K3.1 R-LENS AUDIT (%u tok, slots=%u/L) ====================\n", tokens, slots);
    for (int i = 0; i < n_arms; i++) {
        if (!run_arm(engine, state_path, first_tok, &arms[i], tokens, &results[i], err, sizeof(err))) {
            fprintf(stderr, "arm %s failed: %s\n", arms[i].name, err);
            return 1;
        }
        if (i > 0) {
            if (!check_exact(&results[0], &results[i])) all_ok = false;
        }
    }

    for (int i = 0; i < n_arms; i++) free(results[i].tokens);
    k3_engine_destroy(engine);
    k3_tokenizer_destroy(tok);
    return all_ok ? 0 : 3;
}

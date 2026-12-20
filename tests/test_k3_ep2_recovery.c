#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "k3_engine.h"
#include "k3_prefill.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * K3 / K3.1 Pro EP=2 boundary parity & fault-injection recovery regression test.
 *
 * Build with fault hooks enabled:
 *   make tests/test_k3_ep2_recovery
 * (Compiles k3_engine with -DMOONSHINE_ENABLE_FAULT_INJECT.)
 *
 * Run against a live k3_tp_follower (e.g. Sparky) + single-node oracle:
 *   # Step 1 (optional, once): generate single-node oracle on Gorgon
 *   ./tests/test_k3_ep2_recovery --model <MODEL_DIR> --mode oracle --oracle /tmp/k3_oracle.txt
 *   # Step 2: run all 6 EP=2 fault & recovery regressions (incl. pthread_create EAGAIN fallback)
 *   MOONSHINE_EP_PEER0=<PEER>:51820 ./tests/test_k3_ep2_recovery \
 *       --model <MODEL_DIR> --mode recovery --oracle /tmp/k3_oracle.txt
 */

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static long read_vmswap_kb(void) {
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmSwap:", 7) == 0) {
            kb = strtol(line + 7, NULL, 10);
            break;
        }
    }
    fclose(fp);
    return kb;
}

static void fill_tokens(uint32_t *buf, uint32_t count, uint32_t seed) {
    uint64_t x = UINT64_C(0x9e3779b97f4a7c15) ^ (uint64_t)seed * UINT64_C(0xbf58476d1ce4e5b9);
    for (uint32_t i = 0u; i < count; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint64_t v = x * UINT64_C(2685821657736338717);
        buf[i] = 1000u + (uint32_t)(v % 50000u);
    }
}

typedef struct {
    char     name[64];
    uint32_t next_tok;
    uint32_t logit_bits;
    uint32_t cont_toks[4];
    uint32_t cont_bits[4];
    uint64_t route_ids_fnv64;
    uint64_t weight_fnv64;
    uint64_t logit_fnv64;
    uint64_t logit_hash_count;
    k3_engine_state_digest d;
} case_record;

static bool record_case_from_engine(k3_engine *engine, const char *name,
                                    uint32_t first_tok, float first_val,
                                    uint32_t cont_n, case_record *rec,
                                    char *err, size_t err_sz) {
    memset(rec, 0, sizeof(*rec));
    snprintf(rec->name, sizeof(rec->name), "%s", name);
    rec->next_tok = first_tok;
    rec->logit_bits = f32_bits(first_val);

    k3_rlens_config rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.mode = K3_RLENS_OFF;
    rcfg.qd = 1u;
    rcfg.d05_boundary_tau = 100.0f;
    rcfg.parity_hash = (cont_n > 0u);
    if (!k3_engine_rlens_configure(engine, &rcfg, err, err_sz)) return false;
    k3_engine_rlens_reset_stats(engine);

    uint32_t cur = first_tok;
    for (uint32_t i = 0u; i < cont_n && i < 4u; ++i) {
        uint32_t nxt = 0u;
        float val = 0.0f;
        if (!k3_engine_forward_token(engine, cur, &nxt, &val, err, err_sz)) return false;
        rec->cont_toks[i] = nxt;
        rec->cont_bits[i] = f32_bits(val);
        cur = nxt;
    }
    if (cont_n > 0u) {
        k3_rlens_stats rs;
        k3_engine_rlens_get_stats(engine, &rs);
        rec->route_ids_fnv64 = rs.route_ids_fnv64;
        rec->weight_fnv64 = rs.weight_fnv64;
        rec->logit_fnv64 = rs.logit_fnv64;
        rec->logit_hash_count = rs.logit_hash_count;
    }
    return k3_engine_get_state_digest(engine, &rec->d, err, err_sz);
}

static bool write_record(FILE *fp, const case_record *r) {
    return fprintf(fp,
        "%s %u %08x %u %08x %u %08x %u %08x %u %08x "
        "%016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %" PRIu64 " "
        "%016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %u\n",
        r->name, r->next_tok, r->logit_bits,
        r->cont_toks[0], r->cont_bits[0],
        r->cont_toks[1], r->cont_bits[1],
        r->cont_toks[2], r->cont_bits[2],
        r->cont_toks[3], r->cont_bits[3],
        r->route_ids_fnv64, r->weight_fnv64, r->logit_fnv64, r->logit_hash_count,
        r->d.kda_state_hash, r->d.kda_conv_hash, r->d.mla_cache_hash,
        r->d.dsa_index_cache_hash, r->d.attn_res_hash, r->d.token_position) > 0;
}

static int load_records(const char *path, case_record *recs, int max_n) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    int n = 0;
    while (n < max_n) {
        case_record *r = &recs[n];
        memset(r, 0, sizeof(*r));
        int got = fscanf(fp,
            "%63s %u %x %u %x %u %x %u %x %u %x "
            "%" SCNx64 " %" SCNx64 " %" SCNx64 " %" SCNu64 " "
            "%" SCNx64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %u",
            r->name, &r->next_tok, &r->logit_bits,
            &r->cont_toks[0], &r->cont_bits[0],
            &r->cont_toks[1], &r->cont_bits[1],
            &r->cont_toks[2], &r->cont_bits[2],
            &r->cont_toks[3], &r->cont_bits[3],
            &r->route_ids_fnv64, &r->weight_fnv64, &r->logit_fnv64, &r->logit_hash_count,
            &r->d.kda_state_hash, &r->d.kda_conv_hash, &r->d.mla_cache_hash,
            &r->d.dsa_index_cache_hash, &r->d.attn_res_hash, &r->d.token_position);
        if (got != 21) break;
        n++;
    }
    fclose(fp);
    return n;
}

static const case_record *find_record(const case_record *recs, int n, const char *name) {
    for (int i = 0; i < n; ++i) {
        if (strcmp(recs[i].name, name) == 0) return &recs[i];
    }
    return NULL;
}

static bool compare_records(const char *label, const case_record *ref, const case_record *got, bool check_cont) {
    bool ok = true;
    if (ref->next_tok != got->next_tok || ref->logit_bits != got->logit_bits) ok = false;
    if (ref->d.kda_state_hash != got->d.kda_state_hash ||
        ref->d.kda_conv_hash != got->d.kda_conv_hash ||
        ref->d.mla_cache_hash != got->d.mla_cache_hash ||
        ref->d.dsa_index_cache_hash != got->d.dsa_index_cache_hash ||
        ref->d.attn_res_hash != got->d.attn_res_hash ||
        ref->d.token_position != got->d.token_position) {
        ok = false;
    }
    if (check_cont) {
        for (int i = 0; i < 4; ++i) {
            if (ref->cont_toks[i] != got->cont_toks[i] ||
                ref->cont_bits[i] != got->cont_bits[i]) ok = false;
        }
        if (ref->route_ids_fnv64 != got->route_ids_fnv64 ||
            ref->weight_fnv64 != got->weight_fnv64 ||
            ref->logit_fnv64 != got->logit_fnv64 ||
            got->logit_hash_count != 4u) {
            ok = false;
        }
    }
    printf("  [%s] %-28s | tok=%u/%u hex=%08x/%08x pos=%u/%u state5=%s",
           ok ? "PASS" : "FAIL", label,
           got->next_tok, ref->next_tok, got->logit_bits, ref->logit_bits,
           got->d.token_position, ref->d.token_position,
           (ref->d.kda_state_hash == got->d.kda_state_hash &&
            ref->d.kda_conv_hash == got->d.kda_conv_hash &&
            ref->d.mla_cache_hash == got->d.mla_cache_hash &&
            ref->d.dsa_index_cache_hash == got->d.dsa_index_cache_hash &&
            ref->d.attn_res_hash == got->d.attn_res_hash) ? "5/5" : "DIFF");
    if (check_cont) {
        printf(" | cont4=%s r_id=%s w=%s l=%s(%" PRIu64 "/4)",
               (memcmp(ref->cont_toks, got->cont_toks, sizeof(ref->cont_toks)) == 0 &&
                memcmp(ref->cont_bits, got->cont_bits, sizeof(ref->cont_bits)) == 0) ? "OK" : "DIFF",
               ref->route_ids_fnv64 == got->route_ids_fnv64 ? "OK" : "DIFF",
               ref->weight_fnv64 == got->weight_fnv64 ? "OK" : "DIFF",
               ref->logit_fnv64 == got->logit_fnv64 ? "OK" : "DIFF",
               got->logit_hash_count);
    }
    printf(" | swap=%ldkB\n", read_vmswap_kb());
    fflush(stdout);
    return ok;
}

static bool check_ledger(const char *tag, const k3_engine_prefill_stats *ps, bool expect_ep) {
    const uint64_t sum = (uint64_t)ps->ep_l1_hit_experts +
                         (uint64_t)ps->ep_l2_hit_experts +
                         (uint64_t)ps->expert_read_requests +
                         (uint64_t)ps->ep_r1_read_requests;
    const bool ok = (ps->routed_layer_sweeps == 92u &&
                     sum == ps->unique_experts_across_layers &&
                     (!expect_ep || (ps->ep_r1_read_requests + ps->ep_l2_hit_experts > 0u)));
    printf("    ledger %-20s: %s | wall=%.2fs waves=%u unique=%" PRIu64 " = l1(%u)+l2(%u)+r0(%u)+r1(%u) r0=%.2fG r1=%.2fG\n",
           tag, ok ? "OK" : "FAIL", ps->wall_seconds, ps->ep_wave_count,
           ps->unique_experts_across_layers,
           ps->ep_l1_hit_experts, ps->ep_l2_hit_experts,
           ps->expert_read_requests, ps->ep_r1_read_requests,
           (double)ps->routed_physical_read_bytes / 1073741824.0,
           (double)ps->ep_r1_physical_read_bytes / 1073741824.0);
    fflush(stdout);
    return ok;
}

static bool run_single_chunk_ps(k3_engine *engine, const uint32_t *toks, uint32_t n,
                                bool clear_cache, const char *name, uint32_t cont_n,
                                bool expect_ep, case_record *out,
                                k3_engine_prefill_stats *out_ps,
                                char *err, size_t err_sz) {
    if (!k3_engine_reset_state(engine, clear_cache, err, err_sz)) return false;
    uint32_t nxt = 0u;
    float val = 0.0f;
    k3_engine_prefill_stats ps;
    if (!k3_engine_forward_range(engine, toks, n, &nxt, &val, &ps, err, err_sz)) return false;
    if (!check_ledger(name, &ps, expect_ep)) {
        snprintf(err, err_sz, "ledger mismatch on %s", name);
        return false;
    }
    if (out_ps) *out_ps = ps;
    return record_case_from_engine(engine, name, nxt, val, cont_n, out, err, err_sz);
}

static bool run_single_chunk(k3_engine *engine, const uint32_t *toks, uint32_t n,
                             bool clear_cache, const char *name, uint32_t cont_n,
                             bool expect_ep, case_record *out, char *err, size_t err_sz) {
    return run_single_chunk_ps(engine, toks, n, clear_cache, name, cont_n,
                               expect_ep, out, NULL, err, err_sz);
}

static bool run_two_chunks(k3_engine *engine, const uint32_t *toks, uint32_t n1, uint32_t n2,
                           const char *name, uint32_t cont_n, bool expect_ep,
                           case_record *out, char *err, size_t err_sz) {
    if (!k3_engine_reset_state(engine, true, err, err_sz)) return false;
    uint32_t nxt = 0u;
    float val = 0.0f;
    k3_engine_prefill_stats ps1, ps2;
    if (!k3_engine_forward_range(engine, toks, n1, &nxt, &val, &ps1, err, err_sz)) return false;
    if (!check_ledger("chunk1", &ps1, expect_ep)) {
        snprintf(err, err_sz, "chunk1 ledger mismatch on %s", name);
        return false;
    }
    if (!k3_engine_forward_range(engine, toks + n1, n2, &nxt, &val, &ps2, err, err_sz)) return false;
    if (!check_ledger("chunk2", &ps2, expect_ep)) {
        snprintf(err, err_sz, "chunk2 ledger mismatch on %s", name);
        return false;
    }
    return record_case_from_engine(engine, name, nxt, val, cont_n, out, err, err_sz);
}

int main(int argc, char **argv) {
    const char *model_root = "/srv/modelstore/models/Kimi-K3.1-Pro-Moonshine-MZG2-v1";
    const char *mode = "recovery";
    const char *oracle_path = NULL;
    uint16_t slots = 68u;
    uint32_t context = 10240u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_root = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) oracle_path = argv[++i];
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) context = (uint32_t)atoi(argv[++i]);
    }

    const bool is_ep2 = (strcmp(mode, "ep2") == 0);
    const bool is_recovery = (strcmp(mode, "recovery") == 0);
    const bool is_oracle = (strcmp(mode, "oracle") == 0);
    char err[512] = {0};

    uint32_t *toks_a = (uint32_t *)malloc(9000u * sizeof(uint32_t));
    uint32_t *toks_b = (uint32_t *)malloc(9000u * sizeof(uint32_t));
    fill_tokens(toks_a, 9000u, 101u);
    fill_tokens(toks_b, 9000u, 202u);

    k3_engine *engine = NULL;
    k3_engine_stats estats;
    const double t_init = now_s();
    if (!k3_engine_create(&engine, model_root, context, slots, 16u, true, &estats, err, sizeof(err))) {
        fprintf(stderr, "k3_engine_create failed: %s\n", err);
        return 1;
    }
    printf("[INIT %s] ready in %.2fs | ctx=%u slots=%u/L swap=%ldkB\n",
           mode, now_s() - t_init, context, slots, read_vmswap_kb());
    fflush(stdout);

    if (is_oracle) {
        const char *out_path = oracle_path ? oracle_path : "/tmp/k3_boundary_oracle.txt";
        FILE *fp = fopen(out_path, "w");
        if (!fp) { fprintf(stderr, "cannot open %s\n", out_path); return 1; }
        case_record r;
        const uint32_t lens[] = { 511u, 512u, 513u, 1024u, 2200u };
        const char *names[] = { "tok_511", "tok_512", "tok_513", "tok_1024", "tok_2200" };
        for (int i = 0; i < 5; ++i) {
            if (!run_single_chunk(engine, toks_a, lens[i], true, names[i], 0u, false, &r, err, sizeof(err))) {
                fprintf(stderr, "oracle %s failed: %s\n", names[i], err); return 1;
            }
            write_record(fp, &r);
            printf("[ORACLE] %s tok=%u hex=%08x pos=%u\n", r.name, r.next_tok, r.logit_bits, r.d.token_position);
        }
        const uint32_t sfx[] = { 7u, 8u, 9u };
        const char *snames[] = { "vis_767", "vis_768", "vis_769" };
        for (int i = 0; i < 3; ++i) {
            if (!run_two_chunks(engine, toks_a, 760u, sfx[i], snames[i], 0u, false, &r, err, sizeof(err))) {
                fprintf(stderr, "oracle %s failed: %s\n", snames[i], err); return 1;
            }
            write_record(fp, &r);
            printf("[ORACLE] %s tok=%u hex=%08x pos=%u\n", r.name, r.next_tok, r.logit_bits, r.d.token_position);
        }
        if (!run_single_chunk(engine, toks_a, 512u, true, "promptA_512_c4", 4u, false, &r, err, sizeof(err))) {
            fprintf(stderr, "oracle promptA failed: %s\n", err); return 1;
        }
        write_record(fp, &r);
        printf("[ORACLE] %s tok=%u hex=%08x cont=[%u,%u,%u,%u] l_cnt=%" PRIu64 "\n",
               r.name, r.next_tok, r.logit_bits,
               r.cont_toks[0], r.cont_toks[1], r.cont_toks[2], r.cont_toks[3], r.logit_hash_count);
        fclose(fp);
        printf("[ORACLE DONE] wrote %s | swap=%ldkB\n", out_path, read_vmswap_kb());
        k3_engine_destroy(engine);
        free(toks_a); free(toks_b);
        return 0;
    }

    case_record oracles[32];
    int n_oracles = 0;
    if (oracle_path) {
        n_oracles = load_records(oracle_path, oracles, 32);
        if (n_oracles <= 0) {
            fprintf(stderr, "failed to load oracle %s\n", oracle_path);
            return 1;
        }
    }
    bool all_ok = true;

    if (is_ep2) {
        if (n_oracles <= 0) {
            fprintf(stderr, "--mode ep2 requires --oracle <path>\n");
            return 1;
        }
        printf("\n=== 1. BOUNDARY MATRIX (511/512/513, 767/768/769, 512+512 vs 1024, 2200 waves) ===\n");
        case_record r;
        const uint32_t lens[] = { 511u, 512u, 513u, 1024u, 2200u };
        const char *names[] = { "tok_511", "tok_512", "tok_513", "tok_1024", "tok_2200" };
        for (int i = 0; i < 5; ++i) {
            if (!run_single_chunk(engine, toks_a, lens[i], true, names[i], 0u, true, &r, err, sizeof(err))) {
                fprintf(stderr, "EP2 %s failed: %s\n", names[i], err); return 1;
            }
            const case_record *ref = find_record(oracles, n_oracles, names[i]);
            if (!ref || !compare_records(names[i], ref, &r, false)) all_ok = false;
        }
        if (!run_two_chunks(engine, toks_a, 512u, 512u, "split_512_512", 0u, true, &r, err, sizeof(err))) {
            fprintf(stderr, "EP2 split_512_512 failed: %s\n", err); return 1;
        }
        const case_record *ref1024 = find_record(oracles, n_oracles, "tok_1024");
        if (!ref1024 || !compare_records("split_512+512_vs_1024", ref1024, &r, false)) all_ok = false;

        const uint32_t sfx[] = { 7u, 8u, 9u };
        const char *snames[] = { "vis_767", "vis_768", "vis_769" };
        for (int i = 0; i < 3; ++i) {
            if (!run_two_chunks(engine, toks_a, 760u, sfx[i], snames[i], 0u, true, &r, err, sizeof(err))) {
                fprintf(stderr, "EP2 %s failed: %s\n", snames[i], err); return 1;
            }
            const case_record *ref = find_record(oracles, n_oracles, snames[i]);
            if (!ref || !compare_records(snames[i], ref, &r, false)) all_ok = false;
        }
    }

    if (is_ep2 || is_recovery) {
        printf("\n=== EP=2 FAULT-INJECTION & CACHE/LINK RECOVERY SUITE (6 CASES) ===\n");
        case_record cleanA;
        if (!run_single_chunk(engine, toks_a, 512u, true, "clean_promptA", 4u, true, &cleanA, err, sizeof(err))) {
            fprintf(stderr, "clean Prompt A failed: %s\n", err); return 1;
        }
        const case_record *refA = find_record(oracles, n_oracles, "promptA_512_c4");
        if (oracle_path != NULL && refA == NULL) {
            fprintf(stderr, "FAIL: explicit --oracle %s does not contain required promptA_512_c4 record\n",
                    oracle_path);
            k3_engine_destroy(engine);
            free(toks_a); free(toks_b);
            return 1;
        }
        if (refA) {
            if (!compare_records("clean_promptA_vs_oracle", refA, &cleanA, true)) all_ok = false;
        } else {
            printf("  [INFO] no external oracle given; using clean EP=2 Prompt A (tok=%u hex=%08x) as reference\n",
                   cleanA.next_tok, cleanA.logit_bits);
            refA = &cleanA;
        }

        /* Fault 1: after_l1_write */
        {
            case_record tmp;
            if (!run_single_chunk(engine, toks_a, 512u, true, "fill_f1", 0u, true, &tmp, err, sizeof(err))) {
                fprintf(stderr, "fill_f1 failed: %s\n", err); return 1;
            }
            if (!k3_engine_reset_state(engine, false, err, sizeof(err))) return 1;
            setenv("MOONSHINE_EP_TEST_FAULT", "after_l1_write", 1);
            uint32_t nt = 0u; float nv = 0.0f; k3_engine_prefill_stats ps;
            bool ok_b = k3_engine_forward_range(engine, toks_b, 512u, &nt, &nv, &ps, err, sizeof(err));
            unsetenv("MOONSHINE_EP_TEST_FAULT");
            const bool f1_ok = (!ok_b && strstr(err, "injected fault after L1 write") != NULL);
            printf("  [%s] fault1 after_l1_write injected: ok=%d err='%s'\n", f1_ok ? "PASS" : "FAIL", (int)ok_b, err);
            if (!f1_ok) all_ok = false;
            case_record recA;
            if (!run_single_chunk(engine, toks_a, 512u, false, "recover_f1", 4u, true, &recA, err, sizeof(err))) {
                fprintf(stderr, "recover_f1 failed: %s\n", err); return 1;
            }
            if (!compare_records("recover_after_l1_write", refA, &recA, true)) all_ok = false;
        }

        /* Fault 2: after_l2_wave (Wave 0 ADMIT_L2 already written on Sparky; retain cache on reset!) */
        {
            case_record tmp;
            if (!run_single_chunk(engine, toks_a, 512u, true, "fill_f2", 0u, true, &tmp, err, sizeof(err))) {
                fprintf(stderr, "fill_f2 failed: %s\n", err); return 1;
            }
            if (!k3_engine_reset_state(engine, false, err, sizeof(err))) return 1;
            setenv("MOONSHINE_EP_TEST_FAULT", "after_l2_wave", 1);
            uint32_t nt = 0u; float nv = 0.0f; k3_engine_prefill_stats ps;
            bool ok_b = k3_engine_forward_range(engine, toks_b, 512u, &nt, &nv, &ps, err, sizeof(err));
            unsetenv("MOONSHINE_EP_TEST_FAULT");
            const bool f2_ok = (!ok_b && strstr(err, "injected fault after completed L2 wave") != NULL);
            printf("  [%s] fault2 after_l2_wave injected: ok=%d err='%s'\n", f2_ok ? "PASS" : "FAIL", (int)ok_b, err);
            if (!f2_ok) all_ok = false;
            case_record recA;
            k3_engine_prefill_stats rec_ps;
            if (!run_single_chunk_ps(engine, toks_a, 512u, false, "recover_f2_retain", 4u, true,
                                     &recA, &rec_ps, err, sizeof(err))) {
                fprintf(stderr, "recover_f2 failed: %s\n", err); return 1;
            }
            const bool f2_retained = (rec_ps.ep_l1_hit_experts > 0u && rec_ps.ep_l2_hit_experts > 0u);
            printf("  [%s] fault2 retained cache verified: l1_hits=%u l2_hits=%u\n",
                   f2_retained ? "PASS" : "FAIL", rec_ps.ep_l1_hit_experts, rec_ps.ep_l2_hit_experts);
            if (!f2_retained) all_ok = false;
            if (!compare_records("recover_after_l2_wave", refA, &recA, true)) all_ok = false;
        }

        /* Fault 3: mid_wave_desync (active recv thread -> fail closed until reset reconnects!) */
        {
            case_record tmp;
            if (!run_single_chunk(engine, toks_a, 512u, true, "fill_f3", 0u, true, &tmp, err, sizeof(err))) {
                fprintf(stderr, "fill_f3 failed: %s\n", err); return 1;
            }
            if (!k3_engine_reset_state(engine, false, err, sizeof(err))) return 1;
            setenv("MOONSHINE_EP_TEST_FAULT", "mid_wave_desync", 1);
            uint32_t nt = 0u; float nv = 0.0f; k3_engine_prefill_stats ps;
            bool ok_b = k3_engine_forward_range(engine, toks_b, 512u, &nt, &nv, &ps, err, sizeof(err));
            unsetenv("MOONSHINE_EP_TEST_FAULT");
            const bool f3_ok = (!ok_b && strstr(err, "injected fault mid-wave while recv active") != NULL);
            printf("  [%s] fault3 mid_wave_desync injected: ok=%d err='%s'\n", f3_ok ? "PASS" : "FAIL", (int)ok_b, err);
            if (!f3_ok) all_ok = false;
            bool ok_unreset = k3_engine_forward_range(engine, toks_a, 512u, &nt, &nv, &ps, err, sizeof(err));
            const bool f3_blk = (!ok_unreset && strstr(err, "desynced") != NULL);
            printf("  [%s] fault3 unreset retry blocked: ok=%d err='%s'\n", f3_blk ? "PASS" : "FAIL", (int)ok_unreset, err);
            if (!f3_blk) all_ok = false;
            case_record recA;
            if (!run_single_chunk(engine, toks_a, 512u, false, "recover_f3_reconn", 4u, true, &recA, err, sizeof(err))) {
                fprintf(stderr, "recover_f3 failed: %s\n", err); return 1;
            }
            if (!compare_records("recover_mid_wave_desync", refA, &recA, true)) all_ok = false;
        }

        /* Fault 4: mid_decode_desync (R1 decode RPC inflight -> fail closed until reset reconnects!) */
        {
            case_record tmp;
            if (!run_single_chunk(engine, toks_a, 512u, true, "fill_f4", 0u, true, &tmp, err, sizeof(err))) {
                fprintf(stderr, "fill_f4 failed: %s\n", err); return 1;
            }
            setenv("MOONSHINE_EP_TEST_FAULT", "mid_decode_desync", 1);
            uint32_t nt = 0u; float nv = 0.0f;
            bool ok_d = k3_engine_forward_token(engine, tmp.next_tok, &nt, &nv, err, sizeof(err));
            unsetenv("MOONSHINE_EP_TEST_FAULT");
            const bool f4_ok = (!ok_d && strstr(err, "injected fault mid-decode with R1 RPC inflight") != NULL);
            printf("  [%s] fault4 mid_decode_desync injected: ok=%d err='%s'\n", f4_ok ? "PASS" : "FAIL", (int)ok_d, err);
            if (!f4_ok) all_ok = false;
            bool ok_unreset = k3_engine_forward_token(engine, tmp.next_tok, &nt, &nv, err, sizeof(err));
            const bool f4_blk = (!ok_unreset && strstr(err, "desynced") != NULL);
            printf("  [%s] fault4 unreset decode blocked: ok=%d err='%s'\n", f4_blk ? "PASS" : "FAIL", (int)ok_unreset, err);
            if (!f4_blk) all_ok = false;
            case_record recA;
            if (!run_single_chunk(engine, toks_a, 512u, false, "recover_f4_reconn", 4u, true, &recA, err, sizeof(err))) {
                fprintf(stderr, "recover_f4 failed: %s\n", err); return 1;
            }
            if (!compare_records("recover_mid_decode_desync", refA, &recA, true)) all_ok = false;
        }

        /* Fault 5: pthread_create EAGAIN fallback + local L1 write fault with L2 wave in flight!
         * Must mark link desynced via reply_pending (even with thread_active=false),
         * block unreset retries, then auto-reconnect + reset + match fresh continuation oracle! */
        {
            case_record tmp;
            if (!run_single_chunk(engine, toks_a, 512u, true, "fill_f5", 0u, true, &tmp, err, sizeof(err))) {
                fprintf(stderr, "fill_f5 failed: %s\n", err); return 1;
            }
            if (!k3_engine_reset_state(engine, false, err, sizeof(err))) return 1;
            setenv("MOONSHINE_EP_TEST_FAULT", "pthread_eagain_after_l1", 1);
            uint32_t nt = 0u; float nv = 0.0f; k3_engine_prefill_stats ps;
            bool ok_b = k3_engine_forward_range(engine, toks_b, 512u, &nt, &nv, &ps, err, sizeof(err));
            unsetenv("MOONSHINE_EP_TEST_FAULT");
            const bool f5_ok = (!ok_b && strstr(err, "injected fault after L1 write during sync fallback") != NULL);
            printf("  [%s] fault5 pthread_eagain_after_l1 injected: ok=%d err='%s'\n",
                   f5_ok ? "PASS" : "FAIL", (int)ok_b, err);
            if (!f5_ok) all_ok = false;
            /* Unreset retry MUST fail closed because EpRecvGuard marked desync on reply_pending! */
            bool ok_unreset = k3_engine_forward_range(engine, toks_a, 512u, &nt, &nv, &ps, err, sizeof(err));
            const bool f5_blk = (!ok_unreset && strstr(err, "desynced") != NULL);
            printf("  [%s] fault5 unreset retry blocked (desync armed): ok=%d err='%s'\n",
                   f5_blk ? "PASS" : "FAIL", (int)ok_unreset, err);
            if (!f5_blk) all_ok = false;
            /* Reset must reconnect, reset both tiers, and match fresh continuation oracle! */
            case_record recA;
            if (!run_single_chunk(engine, toks_a, 512u, false, "recover_f5_sync_desync", 4u, true, &recA, err, sizeof(err))) {
                fprintf(stderr, "recover_f5 failed: %s\n", err); return 1;
            }
            if (!compare_records("recover_pthread_eagain_l1", refA, &recA, true)) all_ok = false;
        }

        /* Fault 6: pthread_create EAGAIN fallback WITHOUT local fault -> synchronous receive
         * path must execute on every wave, leave link healthy, and match oracle bit-exact! */
        {
            setenv("MOONSHINE_EP_TEST_FAULT", "pthread_eagain_ok", 1);
            case_record syncA;
            k3_engine_prefill_stats sync_ps;
            memset(&sync_ps, 0, sizeof(sync_ps));
            bool ok_sync = run_single_chunk_ps(engine, toks_a, 512u, true, "sync_fallback_ok", 4u, true,
                                               &syncA, &sync_ps, err, sizeof(err));
            unsetenv("MOONSHINE_EP_TEST_FAULT");
            const bool f6_sync_used = (ok_sync && sync_ps.ep_wave_count >= 92u &&
                                       sync_ps.ep_prefill_sync_fallbacks == sync_ps.ep_wave_count);
            printf("  [%s] fault6 pthread_eagain_ok sync fallback proved: ok=%d sync_fallbacks=%u/%u err='%s'\n",
                   f6_sync_used ? "PASS" : "FAIL", (int)ok_sync,
                   sync_ps.ep_prefill_sync_fallbacks, sync_ps.ep_wave_count,
                   ok_sync ? "none" : err);
            if (!f6_sync_used) all_ok = false;
            else if (!compare_records("sync_fallback_vs_oracle", refA, &syncA, true)) all_ok = false;
        }
    }

    printf("\n==================== EP=2 RECOVERY RESULT: %s (swap=%ldkB) ====================\n",
           all_ok ? "ALL PASS" : "FAILED", read_vmswap_kb());
    k3_engine_destroy(engine);
    free(toks_a);
    free(toks_b);
    return all_ok ? 0 : 1;
}

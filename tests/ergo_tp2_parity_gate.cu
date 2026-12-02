#include "ergo_worker.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void vec_metrics(const float *a, const float *b, size_t n,
                        double *out_cos, double *out_rel_l2, double *out_max_abs)
{
    double dot = 0.0, na = 0.0, nb = 0.0, diff = 0.0, mabs = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double va = (double)a[i];
        const double vb = (double)b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = va - vb;
        diff += d * d;
        if (fabs(d) > mabs) mabs = fabs(d);
    }
    *out_cos = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    *out_rel_l2 = (na > 0.0) ? sqrt(diff / na) : sqrt(diff);
    *out_max_abs = mabs;
}

int main(int argc, char **argv)
{
    const char *root = NULL;
    const char *peer0 = NULL;
    const char *peer1 = NULL;
    uint32_t max_layers = 4u;
    uint16_t r0_slots = 4u;
    bool static_q8 = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) root = argv[++i];
        else if (strcmp(argv[i], "--tp-peer0") == 0 && i + 1 < argc) peer0 = argv[++i];
        else if (strcmp(argv[i], "--tp-peer1") == 0 && i + 1 < argc) peer1 = argv[++i];
        else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) max_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--r0-slots") == 0 && i + 1 < argc) r0_slots = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--static-q8") == 0) static_q8 = true;
    }
    if (!root || !peer0) {
        fprintf(stderr, "Usage: %s --root BUNDLE --tp-peer0 IP:PORT [--tp-peer1 IP:PORT] [--max-layers 4] [--r0-slots 4] [--static-q8]\n", argv[0]);
        return 2;
    }

    const uint32_t prompt[16] = {
        1u, 15496u, 995u, 11u, 703u, 389u, 345u, 1804u,
        1909u, 30u, 314u, 716u, 4077u, 284u, 1037u, 13u
    };
    const uint32_t dec_steps = 16u;

    float *ref_pf_h = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *ref_pf_l = (float *)malloc(ERGO_VOCAB_SIZE * sizeof(float));
    float *ref_dec_h = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    uint32_t ref_toks[16];
    float *tp_pf_h = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *tp_pf_l = (float *)malloc(ERGO_VOCAB_SIZE * sizeof(float));
    float *tp_dec_h = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    uint32_t tp_toks[16];

    char err[512];

    /* 1. Single-node TP=1 reference */
    {
        ergo_worker_config cfg;
        ergo_worker_config_init(&cfg);
        cfg.model_root = root;
        cfg.max_layers = max_layers;
        cfg.max_context = 4096u;
        cfg.chunk_tokens = 64u;
        cfg.cache_slots = 12u;
        cfg.static_q8 = static_q8;
        cfg.exact_mxfp4_prefill = true;
        cfg.verify_bundle_sha256 = false;
        cfg.pre_touch = false;
        cfg.check_headroom = false;

        ergo_worker *w = NULL;
        if (!ergo_worker_create(&w, &cfg, err, sizeof err)) {
            fprintf(stderr, "TP=1 ref create failed: %s\n", err);
            return 1;
        }
        ergo_step_result res;
        if (!ergo_worker_prefill_tokens(w, prompt, 16u, true, &res, err, sizeof err) ||
            !ergo_worker_copy_last_hidden(w, ref_pf_h, err, sizeof err) ||
            !ergo_worker_copy_logits(w, ref_pf_l, ERGO_VOCAB_SIZE, err, sizeof err)) {
            fprintf(stderr, "TP=1 ref prefill failed: %s\n", err);
            ergo_worker_destroy(w);
            return 1;
        }
        ref_toks[0] = res.next_token;
        for (uint32_t s = 1u; s < dec_steps; ++s) {
            if (!ergo_worker_decode_token(w, ref_toks[s - 1u], true, &res, err, sizeof err)) {
                fprintf(stderr, "TP=1 ref decode %u failed: %s\n", s, err);
                ergo_worker_destroy(w);
                return 1;
            }
            ref_toks[s] = res.next_token;
        }
        if (!ergo_worker_copy_last_hidden(w, ref_dec_h, err, sizeof err)) {
            fprintf(stderr, "TP=1 ref copy hidden failed: %s\n", err);
            ergo_worker_destroy(w);
            return 1;
        }
        ergo_worker_destroy(w);
        printf("TP=1 reference done (first token=%u, last token=%u)\n", ref_toks[0], ref_toks[dec_steps - 1u]);
    }

    /* 2. Live Hybrid TP=2 + Exclusive 2-Tier EP=2 */
    {
        ergo_worker_config cfg;
        ergo_worker_config_init(&cfg);
        cfg.model_root = root;
        cfg.max_layers = max_layers;
        cfg.max_context = 4096u;
        cfg.chunk_tokens = 64u;
        cfg.cache_slots = r0_slots;
        cfg.static_q8 = static_q8;
        cfg.exact_mxfp4_prefill = true;
        cfg.verify_bundle_sha256 = false;
        cfg.pre_touch = false;
        cfg.check_headroom = false;
        cfg.tp_peer0 = peer0;
        cfg.tp_peer1 = peer1;

        ergo_worker *w = NULL;
        if (!ergo_worker_create(&w, &cfg, err, sizeof err)) {
            fprintf(stderr, "TP=2 create failed: %s\n", err);
            return 1;
        }
        ergo_step_result res;
        if (!ergo_worker_prefill_tokens(w, prompt, 16u, true, &res, err, sizeof err) ||
            !ergo_worker_copy_last_hidden(w, tp_pf_h, err, sizeof err) ||
            !ergo_worker_copy_logits(w, tp_pf_l, ERGO_VOCAB_SIZE, err, sizeof err)) {
            fprintf(stderr, "TP=2 prefill failed: %s\n", err);
            ergo_worker_destroy(w);
            return 1;
        }
        tp_toks[0] = res.next_token;
        /* Feed exact ref_toks[s-1] so hidden parity is measured on identical input tokens! */
        uint32_t greedy_matches = (tp_toks[0] == ref_toks[0]) ? 1u : 0u;
        for (uint32_t s = 1u; s < dec_steps; ++s) {
            if (!ergo_worker_decode_token(w, ref_toks[s - 1u], true, &res, err, sizeof err)) {
                fprintf(stderr, "TP=2 decode %u failed: %s\n", s, err);
                ergo_worker_destroy(w);
                return 1;
            }
            tp_toks[s] = res.next_token;
            if (tp_toks[s] == ref_toks[s]) greedy_matches++;
        }
        if (!ergo_worker_copy_last_hidden(w, tp_dec_h, err, sizeof err)) {
            fprintf(stderr, "TP=2 copy hidden failed: %s\n", err);
            ergo_worker_destroy(w);
            return 1;
        }

        /* Also test truncate + continuation + second prefill hitting Sparky L2! */
        if (!ergo_worker_truncate(w, 16u, err, sizeof err)) {
            fprintf(stderr, "TP=2 truncate failed: %s\n", err);
            ergo_worker_destroy(w);
            return 1;
        }
        ergo_step_result res2;
        if (!ergo_worker_decode_token(w, ref_toks[0], true, &res2, err, sizeof err)) {
            fprintf(stderr, "TP=2 post-truncate decode failed: %s\n", err);
            ergo_worker_destroy(w);
            return 1;
        }
        const bool trunc_exact = (res2.next_token == tp_toks[1]);

        /* Second full prefill to exercise Sparky L2 prefill hits too! */
        ergo_worker_reset_state(w);
        ergo_step_result res3;
        if (!ergo_worker_prefill_tokens(w, prompt, 16u, true, &res3, err, sizeof err)) {
            fprintf(stderr, "TP=2 warm prefill failed: %s\n", err);
            ergo_worker_destroy(w);
            return 1;
        }
        const bool warm_pf_exact = (res3.next_token == tp_toks[0]);

        ergo_worker_stats st;
        ergo_worker_get_stats(w, &st);
        ergo_memory_stats mem;
        ergo_worker_get_memory_stats(w, &mem);
        ergo_worker_destroy(w);

        double pf_h_cos, pf_h_l2, pf_h_max;
        double pf_l_cos, pf_l_l2, pf_l_max;
        double dec_h_cos, dec_h_l2, dec_h_max;
        vec_metrics(ref_pf_h, tp_pf_h, ERGO_HIDDEN_SIZE, &pf_h_cos, &pf_h_l2, &pf_h_max);
        vec_metrics(ref_pf_l, tp_pf_l, ERGO_VOCAB_SIZE, &pf_l_cos, &pf_l_l2, &pf_l_max);
        vec_metrics(ref_dec_h, tp_dec_h, ERGO_HIDDEN_SIZE, &dec_h_cos, &dec_h_l2, &dec_h_max);

        printf("Prefill hidden: cos=%.7f rel_L2=%.6f max_abs=%.5f\n", pf_h_cos, pf_h_l2, pf_h_max);
        printf("Prefill logits: cos=%.7f rel_L2=%.6f max_abs=%.5f\n", pf_l_cos, pf_l_l2, pf_l_max);
        printf("Decode  hidden: cos=%.7f rel_L2=%.6f max_abs=%.5f\n", dec_h_cos, dec_h_l2, dec_h_max);
        printf("Greedy match: %u/%u  truncate_exact=%d  warm_prefill_exact=%d\n",
               greedy_matches, dec_steps, trunc_exact ? 1 : 0, warm_pf_exact ? 1 : 0);
        printf("TP=2+EP=2 stats: r1_hits=%llu fills_sent=%llu fills_acked=%llu fills_dropped=%llu wire=%.3fs swap=%.2f MiB\n",
               (unsigned long long)st.tp_r1_hits,
               (unsigned long long)st.tp_r1_fills_sent,
               (unsigned long long)st.tp_r1_fills_acked,
               (unsigned long long)st.tp_r1_fills_dropped,
               st.tp_wire_seconds,
               (double)mem.vm_swap_bytes / (1024.0 * 1024.0));

        const bool pass = (pf_h_cos >= 0.9999) && (pf_l_cos >= 0.9999) &&
                          (dec_h_cos >= 0.9995) && (greedy_matches == dec_steps) &&
                          trunc_exact && warm_pf_exact &&
                          (!peer1 || (st.tp_r1_fills_acked > 0u && st.tp_r1_hits > 0u)) &&
                          (mem.vm_swap_bytes == 0u);
        printf("ergo_tp2_parity_gate: %s\n", pass ? "PASS" : "FAIL");
        free(ref_pf_h); free(ref_pf_l); free(ref_dec_h);
        free(tp_pf_h); free(tp_pf_l); free(tp_dec_h);
        return pass ? 0 : 1;
    }
}

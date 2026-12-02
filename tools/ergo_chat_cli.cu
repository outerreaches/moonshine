#include "ergo_tokenizer.h"
#include "ergo_worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double elapsed_s(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

static uint64_t fnv1a_tokens(const uint32_t *ids, uint32_t count)
{
    uint64_t h = UINT64_C(14695981039346656037);
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t v = ids[i];
        for (int b = 0; b < 4; b++) {
            h ^= (uint8_t)(v & 0xffu);
            h *= UINT64_C(1099511628211);
            v >>= 8;
        }
    }
    return h;
}

static void print_profile(const char *label, const ergo_decode_profile *p)
{
    if (!p || p->tokens == 0u) return;
    const double n = (double)p->tokens;
    const double misses_per_tok = (double)p->total_misses / n;
    const double hit_pct = (p->total_hits + p->total_misses) > 0u
                               ? (100.0 * (double)p->total_hits /
                                  (double)(p->total_hits + p->total_misses))
                               : 0.0;
    fprintf(stderr,
            "profile[%s] toks=%llu wall=%.2f ms/tok (%.2f tok/s) hit=%.1f%% "
            "misses=%.1f/tok 0miss_layers=%.1f/tok\n"
            "  l0+l1_wait=%.2f  attn+router_wait=%.2f  io_loop=%.2f "
            "(mzg2_cpu=%.2f)  expert_tail=%.2f (0miss=%.2f)  "
            "combine_enq=%.2f  lm_head=%.2f ms/tok\n",
            label,
            (unsigned long long)p->tokens,
            p->wall_ms / n,
            p->wall_ms > 0.0 ? (1000.0 * n / p->wall_ms) : 0.0,
            hit_pct,
            misses_per_tok,
            (double)p->zero_miss_layers / n,
            p->l0_plus_l1_wait_ms / n,
            p->attn_router_wait_ms / n,
            p->io_uring_loop_ms / n,
            p->mzg2_launch_cpu_ms / n,
            p->expert_tail_sync_ms / n,
            p->expert_tail_0miss_ms / n,
            p->combine_enqueue_ms / n,
            p->lm_head_ms / n);
}

int main(int argc, char **argv)
{
    ergo_worker_config cfg;
    ergo_worker_config_init(&cfg);
    cfg.pre_touch = false;
    cfg.check_headroom = true;

    const char *tokenizer_path = NULL;
    const char *system_prompt = ERGO_DEFAULT_SYSTEM_PROMPT;
    const char *user_prompt = "Write a concise one-line C function to compute popcount.";
    uint32_t max_tokens = 128u;
    bool enable_thinking = true;
    bool print_prof = false;
    uint32_t prof_split = 20u;
    ergo_sample_params sample = { 0.0f, 1.0f, 0u, UINT64_C(0x123456789abcdef0) };

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) cfg.model_root = argv[++i];
        else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) cfg.index_path = argv[++i];
        else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) cfg.config_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tokenizer_path = argv[++i];
        else if (strcmp(argv[i], "--mzg2") == 0 && i + 1 < argc) cfg.mzg2_store_path = argv[++i];
        else if (strcmp(argv[i], "--manifest-sha256") == 0 && i + 1 < argc) cfg.mzg2_manifest_sha256 = argv[++i];
        else if (strcmp(argv[i], "--route-trace") == 0 && i + 1 < argc) cfg.route_trace_path = argv[++i];
        else if (strcmp(argv[i], "--partial") == 0 && i + 1 < argc) cfg.partial_shards = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) cfg.max_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) cfg.max_context = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) cfg.chunk_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--cache-slots") == 0 && i + 1 < argc) cfg.cache_slots = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--io-qd") == 0 && i + 1 < argc) cfg.io_qd = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--cache-policy") == 0 && i + 1 < argc) {
            if (!ergo_cache_policy_parse(argv[++i], &cfg.cache_policy)) {
                fprintf(stderr, "invalid --cache-policy (use lru|dlfu|global-lru|global-dlfu)\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--cache-half-life") == 0 && i + 1 < argc) cfg.cache_half_life = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--no-prefill-warm") == 0) cfg.prefill_warm_cache = false;
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) user_prompt = argv[++i];
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) system_prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) sample.temperature = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) sample.top_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) sample.top_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) sample.rng_state = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-thinking") == 0) enable_thinking = false;
        else if (strcmp(argv[i], "--pre-touch") == 0) cfg.pre_touch = true;
        else if (strcmp(argv[i], "--no-headroom-check") == 0) cfg.check_headroom = false;
        else if (strcmp(argv[i], "--no-bundle-sha256") == 0) cfg.verify_bundle_sha256 = false;
        else if (strcmp(argv[i], "--exact-prefill") == 0) cfg.exact_mxfp4_prefill = true;
        else if (strcmp(argv[i], "--blas-prefill") == 0) cfg.use_blas_prefill = true;
        else if (strcmp(argv[i], "--static-q8") == 0) cfg.static_q8 = true;
        else if (strcmp(argv[i], "--profile") == 0) print_prof = true;
        else if (strcmp(argv[i], "--profile-split") == 0 && i + 1 < argc) {
            print_prof = true;
            prof_split = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
        else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }
    if (!cfg.model_root) {
        fprintf(stderr,
                "usage: %s --root <model-or-bundle-dir> [--tokenizer <path>] "
                "[--prompt <text>] [--max-tokens <N>] [--cache-slots <S>] "
                "[--context <C>] [--mzg2 <dir> --manifest-sha256 <hex>] "
                "[--route-trace <csv>]\n",
                argv[0]);
        return 2;
    }

    char err[512];
    ergo_tokenizer *tok = NULL;
    const bool tok_ok = tokenizer_path
                            ? ergo_tokenizer_create_file(&tok, tokenizer_path, err, sizeof err)
                            : ergo_tokenizer_create(&tok, cfg.model_root, err, sizeof err);
    if (!tok_ok) {
        fprintf(stderr, "tokenizer load failed: %s\n", err);
        return 1;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    ergo_worker *w = NULL;
    if (!ergo_worker_create(&w, &cfg, err, sizeof err)) {
        fprintf(stderr, "worker create failed: %s\n", err);
        ergo_tokenizer_destroy(tok);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ergo_memory_stats mem;
    ergo_worker_get_memory_stats(w, &mem);
    fprintf(stderr,
            "ergo_chat_cli ready: layers=%u bundle=%d mzg2=%d load=%.2fs "
            "rss=%.2f GiB swap=%.2f MiB avail=%.2f GiB\n",
            ergo_worker_active_layers(w),
            ergo_worker_using_bundle(w) ? 1 : 0,
            ergo_worker_using_mzg2(w) ? 1 : 0,
            elapsed_s(t0, t1),
            (double)mem.vm_rss_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)mem.vm_swap_bytes / (1024.0 * 1024.0),
            (double)mem.mem_available_bytes / (1024.0 * 1024.0 * 1024.0));

    ergo_chat_message msgs[2];
    memset(msgs, 0, sizeof msgs);
    msgs[0].role = ERGO_ROLE_SYSTEM;
    msgs[0].content = system_prompt;
    msgs[1].role = ERGO_ROLE_USER;
    msgs[1].content = user_prompt;
    ergo_chat_options opts;
    memset(&opts, 0, sizeof opts);
    opts.add_generation_prompt = true;
    opts.enable_thinking = enable_thinking;

    ergo_token_buffer prompt_ids;
    memset(&prompt_ids, 0, sizeof prompt_ids);
    if (!ergo_chat_render(tok, msgs, 2u, &opts, &prompt_ids, err, sizeof err)) {
        fprintf(stderr, "chat render failed: %s\n", err);
        ergo_worker_destroy(w);
        ergo_tokenizer_destroy(tok);
        return 1;
    }

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ergo_step_result res;
    if (!ergo_worker_prefill_tokens(w, prompt_ids.ids, (uint32_t)prompt_ids.count,
                                    true, &res, err, sizeof err)) {
        fprintf(stderr, "prefill failed: %s\n", err);
        ergo_token_buffer_free(&prompt_ids);
        ergo_worker_destroy(w);
        ergo_tokenizer_destroy(tok);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double prefill_s = elapsed_s(t0, t1);
    fprintf(stderr, "prefill %zu tokens in %.3fs (%.1f tok/s)\n",
            prompt_ids.count, prefill_s, (double)prompt_ids.count / prefill_s);

    uint32_t *gen_ids = (uint32_t *)malloc((size_t)max_tokens * sizeof(uint32_t));
    uint32_t gen_count = 0u;
    bool in_reasoning = enable_thinking;
    if (in_reasoning) {
        printf("<reasoning>\n");
        fflush(stdout);
    }

    ergo_decode_profile prof_cold;
    memset(&prof_cold, 0, sizeof prof_cold);
    bool captured_cold = false;
    ergo_worker_reset_profile(w);

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t step = 0u; step < max_tokens; step++) {
        uint32_t next_id = 0u;
        float next_logit = 0.0f;
        if (!ergo_worker_sample_last_logits(w, &sample, &next_id, &next_logit,
                                            err, sizeof err)) {
            fprintf(stderr, "\nsample failed: %s\n", err);
            break;
        }
        gen_ids[gen_count++] = next_id;
        if (next_id == ERGO_TOKEN_EOS || next_id == ERGO_TOKEN_CTRL100) {
            break;
        }
        if (next_id == ERGO_TOKEN_CTRL2 && in_reasoning) {
            in_reasoning = false;
            printf("\n</reasoning>\n");
            fflush(stdout);
        } else {
            const uint8_t *piece = NULL;
            size_t psz = 0u;
            bool is_sp = false;
            if (ergo_tokenizer_piece(tok, next_id, &piece, &psz, &is_sp) && !is_sp) {
                fwrite(piece, 1u, psz, stdout);
                fflush(stdout);
            }
        }
        if (step + 1u < max_tokens) {
            if (!ergo_worker_decode_token(w, next_id, true, &res, err, sizeof err)) {
                fprintf(stderr, "\ndecode failed at step %u: %s\n", step, err);
                break;
            }
            if (print_prof && !captured_cold && step + 1u == prof_split) {
                ergo_worker_get_profile(w, &prof_cold);
                ergo_worker_reset_profile(w);
                captured_cold = true;
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("\n");

    const double dec_s = elapsed_s(t0, t1);
    ergo_worker_stats st;
    ergo_worker_get_stats(w, &st);
    const double hit_pct = (st.cache_hits + st.cache_misses) > 0u
                               ? (100.0 * (double)st.cache_hits /
                                  (double)(st.cache_hits + st.cache_misses))
                               : 0.0;
    ergo_worker_get_memory_stats(w, &mem);
    fprintf(stderr,
            "decode %u tokens in %.3fs (%.2f tok/s) cache_hit=%.1f%% "
            "(hits=%llu misses=%llu) ssd=%.2f GiB swap=%.2f MiB tok_fnv=0x%016llx\n",
            gen_count, dec_s, dec_s > 0.0 ? (double)gen_count / dec_s : 0.0,
            hit_pct,
            (unsigned long long)st.cache_hits,
            (unsigned long long)st.cache_misses,
            (double)st.ssd_bytes_read / (1024.0 * 1024.0 * 1024.0),
            (double)mem.vm_swap_bytes / (1024.0 * 1024.0),
            (unsigned long long)fnv1a_tokens(gen_ids, gen_count));
    if (print_prof) {
        ergo_decode_profile prof_warm;
        ergo_worker_get_profile(w, &prof_warm);
        if (captured_cold) {
            print_profile("cold", &prof_cold);
            print_profile("warm", &prof_warm);
        } else {
            print_profile("all", &prof_warm);
        }
    }

    free(gen_ids);
    ergo_token_buffer_free(&prompt_ids);
    ergo_worker_destroy(w);
    ergo_tokenizer_destroy(tok);
    return 0;
}

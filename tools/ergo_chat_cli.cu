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
        else if (strcmp(argv[i], "--exact-prefill") == 0) cfg.exact_mxfp4_prefill = true;
        else if (strcmp(argv[i], "--blas-prefill") == 0) cfg.use_blas_prefill = true;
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
            "(hits=%llu misses=%llu) ssd=%.2f GiB swap=%.2f MiB\n",
            gen_count, dec_s, dec_s > 0.0 ? (double)gen_count / dec_s : 0.0,
            hit_pct,
            (unsigned long long)st.cache_hits,
            (unsigned long long)st.cache_misses,
            (double)st.ssd_bytes_read / (1024.0 * 1024.0 * 1024.0),
            (double)mem.vm_swap_bytes / (1024.0 * 1024.0));

    free(gen_ids);
    ergo_token_buffer_free(&prompt_ids);
    ergo_worker_destroy(w);
    ergo_tokenizer_destroy(tok);
    return 0;
}

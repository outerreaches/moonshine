#include "ds41_worker.h"
#include "ds41_dspark.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  --static-gguf <path>    Static-only GGUF or Shard 1 GGUF (required)\n"
        "  --engram-gguf <path>    Shard 2 Engram GGUF (required unless --no-engram)\n"
        "  --mzg2-dir <dir>        MZG2-DS41 directory (40 layers)\n"
        "  --mzg2-dir2 <dir>       Optional second MZG2 mirror directory\n"
        "  --drive0-pct <N>        Mirror split %% [10..90] (default 50)\n"
        "  --slots <N>             Expert cache slots/layer (default 224)\n"
        "  --ctx <N>               Max context length (default 131072)\n"
        "  --chunk <N>             Prefill chunk size (default 512, max 1024)\n"
        "  --fp16-kv               Use FP16 compressed KV & idx_k (default: compact NVFP4/MXFP4)\n"
        "  --compact-kv            Use compact NVFP4 latent + MXFP4 idx_k (default)\n"
        "  --no-tail-skip          Disable YOCO tail-skip during prefill\n"
        "  --force-raw             Read routed experts raw from Shard 1 GGUF\n"
        "  --no-engram             Disable Engram lookup (diagnostic)\n"
        "  --prompt-tokens <csv>   Comma-separated prompt token IDs (e.g. 0,19923,315,...)\n"
        "  --prompt-file <path>    File containing whitespace/comma-separated uint32 token IDs\n"
        "  --prompt-repeat <N>     Repeat/truncate prompt tokens to exact length N\n"
        "  --decode <N>            Greedy decode N tokens after prefill (default 16)\n"
        "  --step-prefill          Run prompt token-by-token via step_token (for parity A/B)\n"
        "  --dump-logits <path>    Dump final prompt logits [129280] F32 to binary file\n"
        "  --dump-layer <L> <path> Dump last prompt token inpL [20480] F32 after layer L\n"
        "  --cold-decode-check     Also reset cache and verify bit-exact cold vs warm decode\n"
        "  --verify-parity-check   Verify B=5 verify_tokens + even/odd rollback bit-exact vs T=1\n"
        "  --dspark-gguf <path>    Enable native ROCm DSpark 1214 speculative drafter\n"
        "  --draft-max <N>         DSpark draft length [1..5] (default 4)\n"
        "  --draft-p-min <F>       DSpark confidence threshold (default 0.0 = disabled)\n"
        "  --dspark-parity-check   Compare DSpark greedy decode bit-exact against plain K=0 decode\n"
        "  --rlens <mode>          R-Lens prefetch: off | screen | same | cross (default off)\n"
        "  --rlens-k <N>           R-Lens predicted top-K/token [1..12] (default 6)\n"
        "  --rlens-min-layer <L>   First layer to enable R-Lens prefetch (default 0)\n",
        prog);
}

static bool parse_token_list(const char *s, std::vector<uint32_t> &out)
{
    const char *p = s;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') ++p;
        if (!*p) break;
        char *end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) return false;
        out.push_back(static_cast<uint32_t>(v));
        p = end;
    }
    return true;
}

static bool load_token_file(const char *path, std::vector<uint32_t> &out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    std::string buf(static_cast<size_t>(sz), '\0');
    if (fread(&buf[0], 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
        fclose(f);
        return false;
    }
    fclose(f);
    return parse_token_list(buf.c_str(), out);
}

static void print_mem(const char *tag)
{
    ds41_memory_stats ms{};
    if (ds41_worker_get_memory_stats(&ms)) {
        printf("[mem:%s] MemAvail=%.2f GiB VmRSS=%.2f GiB VmSwap=%llu KiB\n",
               tag,
               static_cast<double>(ms.mem_available_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(ms.vm_rss_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<unsigned long long>(ms.vm_swap_bytes / 1024ull));
    }
}

int main(int argc, char **argv)
{
    ds41_worker_config cfg;
    ds41_worker_config_init(&cfg);

    std::vector<uint32_t> prompt;
    uint32_t prompt_repeat = 0u;
    uint32_t n_decode = 16u;
    bool step_prefill = false;
    bool cold_decode_check = false;
    bool verify_parity_check = false;
    const char *dspark_gguf_path = nullptr;
    uint32_t draft_max = 4u;
    float draft_p_min = 0.0f;
    bool dspark_parity_check = false;
    bool dspark_trace = false;
    const char *dump_logits_path = nullptr;
    int32_t dump_layer = -1;
    const char *dump_layer_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--static-gguf") == 0 && i + 1 < argc) cfg.static_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--engram-gguf") == 0 && i + 1 < argc) cfg.engram_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) cfg.mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) cfg.mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--drive0-pct") == 0 && i + 1 < argc) cfg.drive0_pct = static_cast<uint32_t>(atoi(argv[++i]));
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) cfg.slots_per_layer = static_cast<uint32_t>(atoi(argv[++i]));
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg.max_context = static_cast<uint32_t>(atoi(argv[++i]));
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) cfg.prefill_chunk_size = static_cast<uint32_t>(atoi(argv[++i]));
        else if (strcmp(argv[i], "--fp16-kv") == 0) cfg.compact_kv = false;
        else if (strcmp(argv[i], "--compact-kv") == 0) cfg.compact_kv = true;
        else if (strcmp(argv[i], "--no-tail-skip") == 0) cfg.enable_yoco_tail_skip = false;
        else if (strcmp(argv[i], "--force-raw") == 0) cfg.force_raw_gguf = true;
        else if (strcmp(argv[i], "--no-engram") == 0) cfg.disable_engram = true;
        else if (strcmp(argv[i], "--prompt-tokens") == 0 && i + 1 < argc) {
            if (!parse_token_list(argv[++i], prompt)) {
                fprintf(stderr, "invalid --prompt-tokens\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            if (!load_token_file(argv[++i], prompt)) {
                fprintf(stderr, "failed reading --prompt-file\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--prompt-repeat") == 0 && i + 1 < argc) {
            prompt_repeat = static_cast<uint32_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "--decode") == 0 && i + 1 < argc) {
            n_decode = static_cast<uint32_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "--step-prefill") == 0) {
            step_prefill = true;
        } else if (strcmp(argv[i], "--cold-decode-check") == 0) {
            cold_decode_check = true;
        } else if (strcmp(argv[i], "--verify-parity-check") == 0) {
            verify_parity_check = true;
        } else if (strcmp(argv[i], "--dspark-gguf") == 0 && i + 1 < argc) {
            dspark_gguf_path = argv[++i];
        } else if (strcmp(argv[i], "--draft-max") == 0 && i + 1 < argc) {
            draft_max = static_cast<uint32_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "--draft-p-min") == 0 && i + 1 < argc) {
            draft_p_min = static_cast<float>(atof(argv[++i]));
        } else if (strcmp(argv[i], "--dspark-parity-check") == 0) {
            dspark_parity_check = true;
        } else if (strcmp(argv[i], "--dspark-trace") == 0) {
            dspark_trace = true;
        } else if (strcmp(argv[i], "--rlens") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "off") == 0) cfg.rlens_mode = DS41_RLENS_OFF;
            else if (strcmp(m, "screen") == 0) cfg.rlens_mode = DS41_RLENS_SCREEN;
            else if (strcmp(m, "same") == 0) cfg.rlens_mode = DS41_RLENS_SAME_LAYER;
            else if (strcmp(m, "cross") == 0) cfg.rlens_mode = DS41_RLENS_CROSS_LAYER;
            else {
                fprintf(stderr, "invalid --rlens mode: %s\n", m);
                return 1;
            }
        } else if (strcmp(argv[i], "--rlens-k") == 0 && i + 1 < argc) {
            cfg.rlens_top_k = static_cast<uint32_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "--rlens-min-layer") == 0 && i + 1 < argc) {
            cfg.rlens_min_layer = static_cast<uint32_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-layer") == 0 && i + 2 < argc) {
            dump_layer = atoi(argv[++i]);
            dump_layer_path = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!cfg.static_gguf_path) {
        print_usage(argv[0]);
        return 1;
    }
    if (prompt.empty()) {
        /* Default short smoke prompt: BOS (0) + a few common tokens. */
        prompt = { 0u, 19923u, 315u, 279u, 1917u, 11u, 1148u, 374u, 279u, 6864u, 315u, 9822u, 30u };
    }
    if (prompt_repeat > 0u) {
        std::vector<uint32_t> expanded;
        expanded.reserve(prompt_repeat);
        for (uint32_t i = 0u; i < prompt_repeat; ++i) expanded.push_back(prompt[i % prompt.size()]);
        prompt.swap(expanded);
    }

    char err[512];
    err[0] = '\0';
    ds41_worker *w = nullptr;
    printf("ds41_bench: loading static=%s engram=%s mzg2=%s slots=%u ctx=%u chunk=%u kv=%s yoco=%d\n",
           cfg.static_gguf_path,
           cfg.disable_engram ? "<disabled>" : (cfg.engram_gguf_path ? cfg.engram_gguf_path : "<none>"),
           cfg.mzg2_dir ? cfg.mzg2_dir : "<raw>",
           cfg.slots_per_layer, cfg.max_context, cfg.prefill_chunk_size,
           cfg.compact_kv ? "NVFP4+MXFP4" : "FP16",
           cfg.enable_yoco_tail_skip ? 1 : 0);
    fflush(stdout);

    if (!ds41_worker_create(&w, &cfg, err, sizeof(err))) {
        fprintf(stderr, "ds41_worker_create FAILED: %s\n", err);
        return 1;
    }

    ds41_dspark *dspark = nullptr;
    if (dspark_gguf_path) {
        if (!ds41_worker_set_dspark_capture(w, true, err, sizeof(err)) ||
            !ds41_dspark_create(&dspark, dspark_gguf_path, ds41_worker_get_token_embd_bf16(w),
                                ds41_worker_get_stream(w), err, sizeof(err))) {
            fprintf(stderr, "ds41_dspark_create FAILED: %s\n", err);
            ds41_worker_destroy(w);
            return 1;
        }
        printf("dspark: loaded %s (draft_max=%u p_min=%.2f)\n", dspark_gguf_path, draft_max, draft_p_min);
    }
    print_mem("loaded");

    std::vector<float> logits;
    if (dump_logits_path) logits.resize(DS41_VOCAB_SIZE);
    std::vector<float> layer_dump;
    if (dump_layer >= 0 && dump_layer_path) {
        layer_dump.resize(DS41_HC_DIM);
        ds41_worker_set_layer_dump(w, dump_layer, layer_dump.data());
    }

    /* Prefill */
    uint32_t next_tok = 0u;
    float next_logit = 0.0f;
    ds41_step_stats pstats{};
    if (step_prefill) {
        for (size_t i = 0u; i < prompt.size(); ++i) {
            ds41_step_stats st{};
            const bool last = (i + 1u == prompt.size());
            if (!ds41_worker_step_token(w, prompt[i], last, last && dump_logits_path ? logits.data() : nullptr,
                                        &st, err, sizeof(err))) {
                fprintf(stderr, "step_prefill FAILED at %zu: %s\n", i, err);
                ds41_worker_destroy(w);
                return 1;
            }
            pstats.total_ms += st.total_ms;
            pstats.engram_wait_ms += st.engram_wait_ms;
            pstats.router_sync_ms += st.router_sync_ms;
            pstats.io_wait_ms += st.io_wait_ms;
            pstats.cache_hits += st.cache_hits;
            pstats.cache_misses += st.cache_misses;
            pstats.mzg2_misses += st.mzg2_misses;
            pstats.raw_misses += st.raw_misses;
            if (last) { next_tok = st.next_token_id; next_logit = st.next_token_logit; }
        }
    } else {
        if (!ds41_worker_prefill(w, prompt.data(), prompt.size(), &next_tok, &next_logit,
                                 dump_logits_path ? logits.data() : nullptr, &pstats, err, sizeof(err))) {
            fprintf(stderr, "prefill FAILED: %s\n", err);
            ds41_worker_destroy(w);
            return 1;
        }
    }

    const double prefill_tps = (pstats.total_ms > 0.0) ? (static_cast<double>(prompt.size()) * 1000.0 / pstats.total_ms) : 0.0;
    printf("prefill: n=%zu wall=%.1f ms (%.2f tok/s) engram_wait=%.1f ms io_wait=%.1f ms router=%.1f ms "
           "hits=%u misses=%u (mzg2=%u raw=%u) first_tok=%u (logit=%.4f)\n",
           prompt.size(), pstats.total_ms, prefill_tps,
           pstats.engram_wait_ms, pstats.io_wait_ms, pstats.router_sync_ms,
           pstats.cache_hits, pstats.cache_misses, pstats.mzg2_misses, pstats.raw_misses,
           next_tok, next_logit);

    if (dump_logits_path) {
        FILE *f = fopen(dump_logits_path, "wb");
        if (f) { fwrite(logits.data(), sizeof(float), logits.size(), f); fclose(f); }
    }
    if (dump_layer >= 0 && dump_layer_path) {
        FILE *f = fopen(dump_layer_path, "wb");
        if (f) { fwrite(layer_dump.data(), sizeof(float), layer_dump.size(), f); fclose(f); }
        ds41_worker_set_layer_dump(w, -1, nullptr);
    }

    /* Greedy decode (DSpark speculative when --dspark-gguf is set, unless --dspark-parity-check runs K=0 first) */
    std::vector<uint32_t> gen_tokens;
    std::vector<float>    gen_logits;
    gen_tokens.reserve(n_decode);
    gen_logits.reserve(n_decode);
    if (n_decode > 0u) {
        gen_tokens.push_back(next_tok);
        gen_logits.push_back(next_logit);
    }

    const bool run_plain_first = (!dspark || dspark_parity_check);
    if (run_plain_first) {
        if (cfg.rlens_mode == DS41_RLENS_SCREEN) ds41_worker_reset_rlens_screen(w);
        ds41_step_stats dsum{};
        uint32_t cur_tok = next_tok;
        for (uint32_t s = 1u; s < n_decode; ++s) {
            ds41_step_stats st{};
            if (!ds41_worker_step_token(w, cur_tok, true, nullptr, &st, err, sizeof(err))) {
                fprintf(stderr, "decode FAILED at step %u: %s\n", s, err);
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 1;
            }
            dsum.total_ms += st.total_ms;
            dsum.engram_wait_ms += st.engram_wait_ms;
            dsum.router_sync_ms += st.router_sync_ms;
            dsum.io_wait_ms += st.io_wait_ms;
            dsum.cache_hits += st.cache_hits;
            dsum.cache_misses += st.cache_misses;
            dsum.mzg2_misses += st.mzg2_misses;
            dsum.raw_misses += st.raw_misses;
            dsum.rlens_submitted += st.rlens_submitted;
            dsum.rlens_hits += st.rlens_hits;
            dsum.rlens_ready_hits += st.rlens_ready_hits;
            cur_tok = st.next_token_id;
            gen_tokens.push_back(cur_tok);
            gen_logits.push_back(st.next_token_logit);
        }

        if (n_decode > 1u) {
            const uint32_t steps = n_decode - 1u;
            const double hit_pct = (dsum.cache_hits + dsum.cache_misses > 0u)
                ? (100.0 * static_cast<double>(dsum.cache_hits) / static_cast<double>(dsum.cache_hits + dsum.cache_misses))
                : 0.0;
            printf("decode(%u steps): wall=%.1f ms (%.2f tok/s, %.2f ms/tok) engram_wait=%.1f ms io_wait=%.1f ms "
                   "router=%.1f ms hits=%u misses=%u (%.2f%% hit)",
                   steps, dsum.total_ms,
                   static_cast<double>(steps) * 1000.0 / dsum.total_ms,
                   dsum.total_ms / static_cast<double>(steps),
                   dsum.engram_wait_ms, dsum.io_wait_ms, dsum.router_sync_ms,
                   dsum.cache_hits, dsum.cache_misses, hit_pct);
            if (dsum.rlens_submitted > 0u) {
                printf(" rlens(sub=%u hit=%u ready=%u prec=%.1f%% rec=%.1f%%)",
                       dsum.rlens_submitted, dsum.rlens_hits, dsum.rlens_ready_hits,
                       100.0 * static_cast<double>(dsum.rlens_hits) / static_cast<double>(dsum.rlens_submitted),
                       dsum.cache_misses > 0u ? (100.0 * static_cast<double>(dsum.rlens_hits) / static_cast<double>(dsum.cache_misses)) : 0.0);
            }
            printf("\n");
            if (cfg.rlens_mode == DS41_RLENS_SCREEN) {
                printf("--- R-Lens Screen (Plain T=1 Decode) ---\n");
                ds41_worker_print_rlens_screen(w);
            }
        }
        printf("generated_ids:");
        for (uint32_t id : gen_tokens) printf(" %u", id);
        printf("\n");
    }

    if (dspark && n_decode > 1u) {
        /* If plain decode already ran, reset sequence state (keep warm cache!) and re-prefill. */
        uint32_t sp_first = next_tok;
        float sp_logit = next_logit;
        if (run_plain_first) {
            if (!ds41_worker_reset_state(w, false, err, sizeof(err))) {
                fprintf(stderr, "dspark reset FAILED: %s\n", err);
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 1;
            }
            ds41_dspark_reset(dspark);
            ds41_step_stats p2{};
            if (!ds41_worker_prefill(w, prompt.data(), prompt.size(), &sp_first, &sp_logit, nullptr, &p2, err, sizeof(err))) {
                fprintf(stderr, "dspark re-prefill FAILED: %s\n", err);
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 1;
            }
        }

        /* Inject trailing prompt target features [L37/38/39] into DSpark SWA ring! */
        uint32_t f_pos0 = 0u, f_cnt = 0u;
        const float *f_dev = ds41_worker_get_dspark_features(w, &f_pos0, &f_cnt);
        if (!ds41_dspark_inject(dspark, f_dev, f_pos0, f_cnt, err, sizeof(err))) {
            fprintf(stderr, "dspark initial inject FAILED: %s\n", err);
            ds41_dspark_destroy(dspark);
            ds41_worker_destroy(w);
            return 1;
        }

        std::vector<uint32_t> sp_tokens;
        std::vector<float>    sp_logits;
        sp_tokens.reserve(n_decode);
        sp_logits.reserve(n_decode);
        sp_tokens.push_back(sp_first);
        sp_logits.push_back(sp_logit);

        uint32_t anchor = sp_first;
        uint32_t steps_n = 0u;
        uint32_t total_drafted = 0u;
        uint32_t total_accepted = 0u;
        double draft_ms_sum = 0.0;
        double verify_ms_sum = 0.0;
        ds41_step_stats vsum{};
        if (cfg.rlens_mode == DS41_RLENS_SCREEN) ds41_worker_reset_rlens_screen(w);
        const auto sp_t0 = std::chrono::steady_clock::now();

        while (sp_tokens.size() < n_decode) {
            const uint32_t rem = static_cast<uint32_t>(n_decode - sp_tokens.size());
            const uint32_t want_draft = (rem > draft_max) ? draft_max : rem;
            const uint32_t pos0 = ds41_worker_seq_pos(w);

            uint32_t drafts[DS41_DSPARK_BLOCK_SIZE]{};
            float confs[DS41_DSPARK_BLOCK_SIZE]{};
            uint32_t n_emit = 0u;
            double d_ms = 0.0;
            if (!ds41_dspark_draft(dspark, anchor, pos0, want_draft, draft_p_min,
                                   drafts, &n_emit, dspark_trace ? confs : nullptr, nullptr, &d_ms, err, sizeof(err))) {
                fprintf(stderr, "dspark_draft FAILED: %s\n", err);
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 1;
            }
            draft_ms_sum += d_ms;
            total_drafted += n_emit;

            uint32_t batch[DS41_DSPARK_BLOCK_SIZE + 1u];
            batch[0] = anchor;
            for (uint32_t j = 0u; j < n_emit; ++j) batch[1u + j] = drafts[j];
            const uint32_t B = 1u + n_emit;

            uint32_t out_ids[DS41_DSPARK_BLOCK_SIZE + 1u]{};
            float out_vals[DS41_DSPARK_BLOCK_SIZE + 1u]{};
            ds41_step_stats vst{};
            if (!ds41_worker_verify_tokens(w, batch, B, out_ids, out_vals, nullptr, &vst, err, sizeof(err))) {
                fprintf(stderr, "dspark verify_tokens FAILED: %s\n", err);
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 1;
            }
            verify_ms_sum += vst.total_ms;
            vsum.engram_wait_ms += vst.engram_wait_ms;
            vsum.router_sync_ms += vst.router_sync_ms;
            vsum.io_wait_ms += vst.io_wait_ms;
            vsum.cache_hits += vst.cache_hits;
            vsum.cache_misses += vst.cache_misses;
            vsum.unique_experts += vst.unique_experts;
            vsum.rlens_submitted += vst.rlens_submitted;
            vsum.rlens_hits += vst.rlens_hits;
            vsum.rlens_ready_hits += vst.rlens_ready_hits;

            uint32_t n_acc = 0u;
            while (n_acc < n_emit && out_ids[n_acc] == drafts[n_acc]) {
                if (sp_tokens.size() < n_decode) {
                    sp_tokens.push_back(out_ids[n_acc]);
                    sp_logits.push_back(out_vals[n_acc]);
                }
                n_acc++;
            }
            if (dspark_trace) {
                printf("  [step %2u pos=%u anchor=%u] acc=%u/%u drafts=[", steps_n, pos0, anchor, n_acc, n_emit);
                for (uint32_t j = 0u; j < n_emit; ++j) printf("%s%u(%.2f)", j ? "," : "", drafts[j], confs[j]);
                printf("] target=[");
                for (uint32_t j = 0u; j < B; ++j) printf("%s%u", j ? "," : "", out_ids[j]);
                printf("]\n");
            }
            total_accepted += n_acc;

            const uint32_t bonus = out_ids[n_acc];
            if (sp_tokens.size() < n_decode) {
                sp_tokens.push_back(bonus);
                sp_logits.push_back(out_vals[n_acc]);
            }

            const uint32_t commit = 1u + n_acc;
            if (!ds41_worker_rollback(w, pos0 + commit, err, sizeof(err))) {
                fprintf(stderr, "dspark rollback FAILED: %s\n", err);
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 1;
            }

            /* Inject ONLY the accepted `commit` tokens' L37/38/39 features into DSpark! */
            const float *cf_dev = ds41_worker_get_dspark_features(w, &f_pos0, &f_cnt);
            if (!ds41_dspark_inject(dspark, cf_dev, f_pos0, f_cnt, err, sizeof(err))) {
                fprintf(stderr, "dspark step inject FAILED: %s\n", err);
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 1;
            }
            anchor = bonus;
            steps_n++;
        }

        const uint32_t gen_steps = static_cast<uint32_t>(sp_tokens.size()) - 1u;
        const double total_wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - sp_t0).count();
        const double acc_rate = (total_drafted > 0u) ? (100.0 * total_accepted / total_drafted) : 0.0;
        const double tok_per_step = (steps_n > 0u) ? (static_cast<double>(gen_steps) / steps_n) : 0.0;
        const double hit_pct = (vsum.cache_hits + vsum.cache_misses > 0u)
            ? (100.0 * vsum.cache_hits / (vsum.cache_hits + vsum.cache_misses)) : 0.0;

        printf("dspark_decode(%u toks in %u steps): wall=%.1f ms (%.2f tok/s, %.2f ms/tok) "
               "draft=%.1f ms (%.2f ms/step) verify=%.1f ms (%.2f ms/step) "
               "acc=%u/%u (%.1f%%, %.2f tok/step) io_wait=%.1f ms hits=%u misses=%u (%.2f%% hit)",
               gen_steps, steps_n, total_wall,
               static_cast<double>(gen_steps) * 1000.0 / total_wall,
               total_wall / static_cast<double>(gen_steps),
               draft_ms_sum, (steps_n > 0u) ? (draft_ms_sum / steps_n) : 0.0,
               verify_ms_sum, (steps_n > 0u) ? (verify_ms_sum / steps_n) : 0.0,
               total_accepted, total_drafted, acc_rate, tok_per_step,
               vsum.io_wait_ms, vsum.cache_hits, vsum.cache_misses, hit_pct);
        if (vsum.rlens_submitted > 0u) {
            printf(" rlens(sub=%u hit=%u ready=%u prec=%.1f%% rec=%.1f%%)",
                   vsum.rlens_submitted, vsum.rlens_hits, vsum.rlens_ready_hits,
                   100.0 * static_cast<double>(vsum.rlens_hits) / static_cast<double>(vsum.rlens_submitted),
                   vsum.cache_misses > 0u ? (100.0 * static_cast<double>(vsum.rlens_hits) / static_cast<double>(vsum.cache_misses)) : 0.0);
        }
        printf("\n");
        if (cfg.rlens_mode == DS41_RLENS_SCREEN) {
            printf("--- R-Lens Screen (DSpark Verify) ---\n");
            ds41_worker_print_rlens_screen(w);
        }

        if (!run_plain_first) {
            printf("generated_ids:");
            for (uint32_t id : sp_tokens) printf(" %u", id);
            printf("\n");
        } else if (dspark_parity_check) {
            uint32_t match = 0u;
            float max_diff = 0.0f;
            for (size_t i = 0u; i < gen_tokens.size() && i < sp_tokens.size(); ++i) {
                if (sp_tokens[i] == gen_tokens[i]) match++;
                float d = fabsf(sp_logits[i] - gen_logits[i]);
                if (d > max_diff) max_diff = d;
            }
            printf("dspark_vs_plain: %u/%zu exact tokens, max_top1_logit_diff=%.6f\n",
                   match, gen_tokens.size(), max_diff);
            if (match != gen_tokens.size() || max_diff > 1e-4f) {
                fprintf(stderr, "DSPARK PARITY MISMATCH!\n");
                ds41_dspark_destroy(dspark);
                ds41_worker_destroy(w);
                return 2;
            }
        }
    }

    if (cold_decode_check && n_decode > 0u) {
        if (!ds41_worker_reset_state(w, true, err, sizeof(err))) {
            fprintf(stderr, "reset_state FAILED: %s\n", err);
            ds41_worker_destroy(w);
            return 1;
        }
        uint32_t c_first = 0u;
        float c_logit = 0.0f;
        ds41_step_stats cstats{};
        if (!ds41_worker_prefill(w, prompt.data(), prompt.size(), &c_first, &c_logit, nullptr, &cstats, err, sizeof(err))) {
            fprintf(stderr, "cold prefill FAILED: %s\n", err);
            ds41_worker_destroy(w);
            return 1;
        }
        uint32_t match = (c_first == gen_tokens[0]) ? 1u : 0u;
        float max_diff = fabsf(c_logit - gen_logits[0]);
        uint32_t ct = c_first;
        for (uint32_t s = 1u; s < n_decode; ++s) {
            ds41_step_stats st{};
            if (!ds41_worker_step_token(w, ct, true, nullptr, &st, err, sizeof(err))) {
                fprintf(stderr, "cold decode FAILED at %u: %s\n", s, err);
                ds41_worker_destroy(w);
                return 1;
            }
            ct = st.next_token_id;
            if (ct == gen_tokens[s]) match++;
            float d = fabsf(st.next_token_logit - gen_logits[s]);
            if (d > max_diff) max_diff = d;
        }
        printf("cold_vs_warm: %u/%u exact tokens, max_top1_logit_diff=%.6f\n", match, n_decode, max_diff);
        if (match != n_decode || max_diff > 0.0f) {
            fprintf(stderr, "COLD VS WARM DETERMINISM MISMATCH!\n");
            ds41_worker_destroy(w);
            return 2;
        }
    }

    if (verify_parity_check && n_decode >= 12u) {
        /* Test B=5 verify_tokens + rollback across even/odd boundaries with synthetic wrong drafts! */
        if (!ds41_worker_reset_state(w, false, err, sizeof(err))) {
            fprintf(stderr, "verify_parity reset FAILED: %s\n", err);
            ds41_worker_destroy(w);
            return 1;
        }
        uint32_t v_first = 0u;
        float v_logit = 0.0f;
        ds41_step_stats p2{};
        if (!ds41_worker_prefill(w, prompt.data(), prompt.size(), &v_first, &v_logit, nullptr, &p2, err, sizeof(err))) {
            fprintf(stderr, "verify_parity prefill FAILED: %s\n", err);
            ds41_worker_destroy(w);
            return 1;
        }
        /* Sequence of verification steps with mixed acceptance counts (testing 1, 2, 3, 5 commits -> even & odd rollbacks!). */
        const uint32_t forced_accepts[4] = { 1u, 2u, 3u, 5u };
        uint32_t produced = 1u; /* gen_tokens[0] */
        uint32_t v_match = (v_first == gen_tokens[0]) ? 1u : 0u;
        float v_max_diff = fabsf(v_logit - gen_logits[0]);
        uint32_t anchor = v_first;
        double v_ms_sum = 0.0;
        uint32_t v_calls = 0u;
        uint32_t step_i = 0u;

        while (produced < n_decode) {
            const uint32_t rem = n_decode - produced;
            const uint32_t B = (rem >= 5u) ? 5u : rem;
            const uint32_t want_commit = (step_i < 4u && forced_accepts[step_i] <= B) ? forced_accepts[step_i] : B;
            uint32_t batch[5];
            batch[0] = anchor;
            for (uint32_t j = 1u; j < B; ++j) {
                /* Inject true tokens up to want_commit-1, then deliberately wrong token to force rollback! */
                if (j < want_commit && produced + j - 1u < gen_tokens.size()) {
                    batch[j] = gen_tokens[produced + j - 1u];
                } else {
                    batch[j] = (gen_tokens[(produced + j - 1u) % gen_tokens.size()] + 77u) % DS41_VOCAB_SIZE;
                }
            }
            uint32_t out_ids[5]{};
            float out_vals[5]{};
            ds41_step_stats vst{};
            const uint32_t pos_before = ds41_worker_seq_pos(w);
            if (!ds41_worker_verify_tokens(w, batch, B, out_ids, out_vals, nullptr, &vst, err, sizeof(err))) {
                fprintf(stderr, "verify_tokens FAILED: %s\n", err);
                ds41_worker_destroy(w);
                return 1;
            }
            v_ms_sum += vst.total_ms;
            v_calls++;

            /* Standard speculative acceptance loop */
            uint32_t n_acc = 0u;
            while (n_acc + 1u < B && out_ids[n_acc] == batch[n_acc + 1u]) {
                if (produced < n_decode) {
                    if (out_ids[n_acc] == gen_tokens[produced]) v_match++;
                    float d = fabsf(out_vals[n_acc] - gen_logits[produced]);
                    if (d > v_max_diff) v_max_diff = d;
                    produced++;
                }
                n_acc++;
            }
            /* Replacement / bonus token at out_ids[n_acc] */
            const uint32_t bonus = out_ids[n_acc];
            if (produced < n_decode) {
                if (bonus == gen_tokens[produced]) v_match++;
                float d = fabsf(out_vals[n_acc] - gen_logits[produced]);
                if (d > v_max_diff) v_max_diff = d;
                produced++;
            }
            const uint32_t commit = n_acc + 1u;
            if (!ds41_worker_rollback(w, pos_before + commit, err, sizeof(err))) {
                fprintf(stderr, "rollback FAILED: %s\n", err);
                ds41_worker_destroy(w);
                return 1;
            }
            anchor = bonus;
            step_i++;
        }
        printf("verify_parity: %u/%u exact tokens, max_top1_logit_diff=%.6f, verify_calls=%u avg=%.2f ms/call\n",
               v_match, n_decode, v_max_diff, v_calls, (v_calls > 0u) ? (v_ms_sum / v_calls) : 0.0);
        if (v_match != n_decode || v_max_diff > 1e-4f) {
            fprintf(stderr, "VERIFY PARITY MISMATCH!\n");
            ds41_worker_destroy(w);
            return 2;
        }
    }

    print_mem("done");
    ds41_dspark_destroy(dspark);
    ds41_worker_destroy(w);
    return 0;
}

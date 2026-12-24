#include "ds41_worker.h"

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
        "  --cold-decode-check     Also reset cache and verify bit-exact cold vs warm decode\n",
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

    /* Greedy decode */
    std::vector<uint32_t> gen_tokens;
    std::vector<float>    gen_logits;
    gen_tokens.reserve(n_decode);
    gen_logits.reserve(n_decode);
    if (n_decode > 0u) {
        gen_tokens.push_back(next_tok);
        gen_logits.push_back(next_logit);
    }

    ds41_step_stats dsum{};
    uint32_t cur_tok = next_tok;
    for (uint32_t s = 1u; s < n_decode; ++s) {
        ds41_step_stats st{};
        if (!ds41_worker_step_token(w, cur_tok, true, nullptr, &st, err, sizeof(err))) {
            fprintf(stderr, "decode FAILED at step %u: %s\n", s, err);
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
               "router=%.1f ms hits=%u misses=%u (%.2f%% hit)\n",
               steps, dsum.total_ms,
               static_cast<double>(steps) * 1000.0 / dsum.total_ms,
               dsum.total_ms / static_cast<double>(steps),
               dsum.engram_wait_ms, dsum.io_wait_ms, dsum.router_sync_ms,
               dsum.cache_hits, dsum.cache_misses, hit_pct);
    }
    printf("generated_ids:");
    for (uint32_t id : gen_tokens) printf(" %u", id);
    printf("\n");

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

    print_mem("done");
    ds41_worker_destroy(w);
    return 0;
}

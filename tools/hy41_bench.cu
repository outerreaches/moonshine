#include "hy41_architecture.h"
#include "hy41_tokenizer.h"
#include "hy41_worker.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --bundle <dir>       Moonshine HY41 bundle directory (manifest.json + *.hy41)\n"
            "  --engram <path>      Optional explicit path to engram.hy41\n"
            "  --synthetic          Run weight-free 42-layer synthetic self-test & benchmark\n"
            "  --prompt <text>      User prompt (rendered with Hy4.1 chat template)\n"
            "  --raw-prompt <text>  Raw prompt (encoded directly without chat template)\n"
            "  --tokens <csv>       Explicit comma-separated token IDs (e.g. 120000,42,99)\n"
            "  --max-ctx <N>        KV cache max context (default 32768)\n"
            "  --chunk <N>          Prefill chunk size (default 64)\n"
            "  --gen <N>            Number of greedy decode tokens (default 32)\n"
            "  --no-think           Set reasoning_effort=no_think\n"
            "  --no-engram          Disable 4-layer SSD Engram (ablation / bring-up)\n"
            "  --engram-bf16-eps    Use bf16_eps (SGLang eager) instead of FLT_EPSILON for Engram Q/K norm\n"
            "  --engram-buffered    Use buffered pread instead of O_DIRECT + io_uring\n"
            "  --quiet              Reduce stderr diagnostics\n",
            prog);
}

static bool parse_csv_tokens(const char *csv, std::vector<uint32_t> &out)
{
    const char *p = csv;
    while (*p) {
        char *end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) return false;
        out.push_back(static_cast<uint32_t>(v));
        p = end;
        if (*p == ',') ++p;
        else if (*p != '\0') return false;
    }
    return !out.empty();
}

static int run_synthetic_selftest(uint32_t max_ctx, uint32_t chunk_size, uint32_t n_gen)
{
    char err[256];
    hy41_worker *w = nullptr;
    if (!hy41_worker_create_synthetic(&w, max_ctx, chunk_size, err, sizeof err)) {
        fprintf(stderr, "hy41_worker_create_synthetic failed: %s\n", err);
        return 1;
    }
    hy41_worker_info info;
    hy41_worker_get_info(w, &info);
    printf("hy41_bench [synthetic]: 42 layers (12 DSA / 30 SWA / 4 Engram / L0 dense / 41 INT4 LatentMoE)\n"
           "  GPU static=%.2f MiB experts=%.2f MiB kv=%.2f MiB scratch=%.2f MiB\n",
           static_cast<double>(info.static_gpu_bytes) / (1024.0 * 1024.0),
           static_cast<double>(info.experts_gpu_bytes) / (1024.0 * 1024.0),
           static_cast<double>(info.kv_gpu_bytes) / (1024.0 * 1024.0),
           static_cast<double>(info.scratch_gpu_bytes) / (1024.0 * 1024.0));

    /* 1. Verify chunked prefill (11 tokens across misaligned 4-token IndexPool boundaries!)
     *    matches 1-by-1 token decode! */
    const uint32_t prompt[11] = { 17u, 42u, 108u, 255u, 7u, 99u, 301u, 12u, 64u, 511u, 88u };
    std::vector<float> logits_chunk(1024u), logits_step(1024u);
    uint32_t id_chunk = 0u, id_step = 0u;
    float val_chunk = 0.0f, val_step = 0.0f;
    hy41_forward_stats st_pf;

    if (!hy41_worker_forward(w, prompt, 11u, logits_chunk.data(), &id_chunk, &val_chunk, &st_pf, err, sizeof err)) {
        fprintf(stderr, "synthetic prefill failed: %s\n", err);
        hy41_worker_destroy(w);
        return 1;
    }

    hy41_worker_reset(w);
    for (uint32_t i = 0u; i < 11u; ++i) {
        const bool last = (i == 10u);
        if (!hy41_worker_forward(w, &prompt[i], 1u, last ? logits_step.data() : nullptr,
                                 last ? &id_step : nullptr, last ? &val_step : nullptr, nullptr, err, sizeof err)) {
            fprintf(stderr, "synthetic 1-by-1 step %u failed: %s\n", i, err);
            hy41_worker_destroy(w);
            return 1;
        }
    }

    double max_diff = 0.0;
    for (size_t i = 0u; i < logits_chunk.size(); ++i) {
        if (!isfinite(logits_chunk[i]) || !isfinite(logits_step[i])) {
            fprintf(stderr, "FAIL: non-finite logit at %zu\n", i);
            hy41_worker_destroy(w);
            return 1;
        }
        double d = fabs(static_cast<double>(logits_chunk[i]) - static_cast<double>(logits_step[i]));
        if (d > max_diff) max_diff = d;
    }
    printf("  11-tok prefill vs 1-by-1 decode: id_chunk=%u (%.5f) vs id_step=%u (%.5f), max_logit_diff=%.6e\n",
           id_chunk, val_chunk, id_step, val_step, max_diff);
    if (max_diff > 5e-2) {
        fprintf(stderr, "FAIL: prefill vs 1-by-1 decode diverged (%.6e)\n", max_diff);
        hy41_worker_destroy(w);
        return 1;
    }

    /* 2. Run greedy decode benchmark for n_gen tokens. */
    uint32_t cur_tok = id_step;
    double dec_ms = 0.0;
    for (uint32_t g = 0u; g < n_gen; ++g) {
        hy41_forward_stats st;
        if (!hy41_worker_forward(w, &cur_tok, 1u, nullptr, &cur_tok, &val_step, &st, err, sizeof err)) {
            fprintf(stderr, "synthetic decode step %u failed: %s\n", g, err);
            hy41_worker_destroy(w);
            return 1;
        }
        if (g >= 2u) dec_ms += st.total_ms; /* exclude 2 warmup steps */
    }
    const uint32_t measured = (n_gen > 2u) ? (n_gen - 2u) : 1u;
    const double tps = (dec_ms > 0.0) ? (1000.0 * static_cast<double>(measured) / dec_ms) : 0.0;
    printf("  prefill: 11 tok in %.2f ms (%.2f tok/s) | decode(%u steady): %.2f ms/tok (%.2f tok/s)\n",
           st_pf.total_ms, 1000.0 * 11.0 / st_pf.total_ms,
           measured, dec_ms / static_cast<double>(measured), tps);
    printf("hy41_bench [synthetic]: PASS\n");
    hy41_worker_destroy(w);
    return 0;
}

int main(int argc, char **argv)
{
    hy41_worker_config cfg;
    hy41_worker_config_init(&cfg);
    cfg.verbose = true;

    bool synthetic = false;
    bool no_think  = false;
    const char *prompt_text = nullptr;
    const char *raw_prompt  = nullptr;
    const char *tokens_csv  = nullptr;
    uint32_t n_gen = 32u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bundle") == 0 && i + 1 < argc)           cfg.bundle_dir = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)      cfg.engram_path_override = argv[++i];
        else if (strcmp(argv[i], "--synthetic") == 0)                   synthetic = true;
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)      prompt_text = argv[++i];
        else if (strcmp(argv[i], "--raw-prompt") == 0 && i + 1 < argc)  raw_prompt = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)      tokens_csv = argv[++i];
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc)     cfg.max_context = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc)       cfg.chunk_size = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc)         n_gen = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--no-think") == 0)                    no_think = true;
        else if (strcmp(argv[i], "--no-engram") == 0)                   cfg.disable_engram = true;
        else if (strcmp(argv[i], "--engram-bf16-eps") == 0)             cfg.engram_bf16_eps = true;
        else if (strcmp(argv[i], "--engram-buffered") == 0)             cfg.engram_direct_io = false;
        else if (strcmp(argv[i], "--quiet") == 0)                       cfg.verbose = false;
        else { print_usage(argv[0]); return 2; }
    }

    if (synthetic) {
        return run_synthetic_selftest(cfg.max_context > 4096u ? 2048u : cfg.max_context,
                                      cfg.chunk_size > 32u ? 32u : cfg.chunk_size,
                                      n_gen > 10u ? 10u : n_gen);
    }
    if (!cfg.bundle_dir) {
        print_usage(argv[0]);
        return 2;
    }

    char err[256];
    hy41_tokenizer *tok = nullptr;
    std::vector<uint32_t> prompt_ids;

    if (tokens_csv) {
        if (!parse_csv_tokens(tokens_csv, prompt_ids)) {
            fprintf(stderr, "invalid --tokens CSV\n");
            return 2;
        }
    } else {
        char tok_path[1024];
        snprintf(tok_path, sizeof tok_path, "%s/tokenizer.json", cfg.bundle_dir);
        if (!hy41_tokenizer_create_file(&tok, tok_path, err, sizeof err)) {
            fprintf(stderr, "tokenizer load failed: %s\n", err);
            return 1;
        }
        ergo_token_buffer tb = { nullptr, 0u, 0u };
        if (raw_prompt) {
            if (!hy41_tokenizer_encode(tok, raw_prompt, strlen(raw_prompt), &tb, err, sizeof err)) {
                fprintf(stderr, "encode failed: %s\n", err);
                hy41_tokenizer_destroy(tok);
                return 1;
            }
        } else {
            const char *msg_text = prompt_text ? prompt_text : "Explain what 2 + 2 equals in one sentence.";
            ergo_chat_message m;
            memset(&m, 0, sizeof m);
            m.role = ERGO_ROLE_USER;
            m.content = msg_text;
            hy41_chat_options copts;
            hy41_chat_options_init(&copts);
            if (no_think) copts.reasoning_effort = "no_think";
            if (!hy41_chat_render(tok, &m, 1u, &copts, &tb, err, sizeof err)) {
                fprintf(stderr, "chat render failed: %s\n", err);
                hy41_tokenizer_destroy(tok);
                return 1;
            }
        }
        prompt_ids.assign(tb.ids, tb.ids + tb.count);
        ergo_token_buffer_free(&tb);
    }

    hy41_worker *w = nullptr;
    if (!hy41_worker_create(&w, &cfg, err, sizeof err)) {
        fprintf(stderr, "hy41_worker_create failed: %s\n", err);
        hy41_tokenizer_destroy(tok);
        return 1;
    }

    uint32_t next_id = 0u;
    float next_val = 0.0f;
    hy41_forward_stats pf_st;
    if (!hy41_worker_forward(w, prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()),
                             nullptr, &next_id, &next_val, &pf_st, err, sizeof err)) {
        fprintf(stderr, "prefill failed: %s\n", err);
        hy41_worker_destroy(w);
        hy41_tokenizer_destroy(tok);
        return 1;
    }
    fprintf(stderr, "[hy41] prefill %zu tok in %.2f ms (%.2f tok/s, engram_io=%.2f ms, rows=%" PRIu64 ")\n",
            prompt_ids.size(), pf_st.total_ms,
            1000.0 * static_cast<double>(prompt_ids.size()) / pf_st.total_ms,
            pf_st.engram_io_ms, pf_st.engram_rows_read);

    std::vector<uint32_t> generated;
    generated.push_back(next_id);
    double dec_ms = 0.0, dec_io_ms = 0.0;
    uint64_t dec_rows = 0u;

    for (uint32_t step = 1u; step < n_gen; ++step) {
        if (next_id == HY41_TOKEN_END || next_id == HY41_TOKEN_EOT) break;
        hy41_forward_stats st;
        if (!hy41_worker_forward(w, &next_id, 1u, nullptr, &next_id, &next_val, &st, err, sizeof err)) {
            fprintf(stderr, "decode step %u failed: %s\n", step, err);
            break;
        }
        generated.push_back(next_id);
        dec_ms    += st.total_ms;
        dec_io_ms += st.engram_io_ms;
        dec_rows  += st.engram_rows_read;
    }

    const uint32_t dec_steps = generated.size() > 1u ? static_cast<uint32_t>(generated.size() - 1u) : 0u;
    if (dec_steps > 0u) {
        fprintf(stderr, "[hy41] decode %u tok in %.2f ms (%.2f tok/s, %.2f ms/tok, engram_io=%.2f ms/tok, rows=%" PRIu64 ")\n",
                dec_steps, dec_ms, 1000.0 * dec_steps / dec_ms,
                dec_ms / dec_steps, dec_io_ms / dec_steps, dec_rows);
    }

    printf("Generated IDs (%zu):", generated.size());
    for (uint32_t id : generated) printf(" %u", id);
    printf("\n");
    if (tok) {
        char *text = nullptr;
        if (hy41_tokenizer_decode(tok, generated.data(), generated.size(), false, &text, nullptr)) {
            printf("--- Output ---\n%s\n", text);
            free(text);
        }
    }

    hy41_worker_destroy(w);
    hy41_tokenizer_destroy(tok);
    return 0;
}

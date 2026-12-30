#include "ling33_architecture.h"
#include "ling33_tokenizer.h"
#include "ling33_worker.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

static double now_s()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static uint32_t argmax_f32(const float *v, uint32_t n, float *best_val)
{
    uint32_t bi = 0u;
    float bv = v[0];
    for (uint32_t i = 1u; i < n; ++i) {
        if (v[i] > bv) { bv = v[i]; bi = i; }
    }
    if (best_val) *best_val = bv;
    return bi;
}

static bool parse_u32_range(const char *s, uint32_t lo, uint32_t hi, uint32_t *out)
{
    if (!s || !s[0] || !out) return false;
    uint64_t v = 0u;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10u + static_cast<uint64_t>(*p - '0');
        if (v > hi) return false;
    }
    if (v < lo || v > hi) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

static bool parse_f32_unit(const char *s, float *out)
{
    if (!s || !s[0] || !out) return false;
    if (s[0] == ' ' || s[0] == '\t' || s[0] == '+' || s[0] == '-') return false;
    char *end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v < 0.0f || v > 1.0f) return false;
    *out = v;
    return true;
}

static void print_usage(const char *argv0)
{
    std::fprintf(stderr,
        "Usage: %s --bundle <dir> [options]\n"
        "  --slots <N>           Expert cache slots per MoE layer (default 80)\n"
        "  --ctx <N>             Max context length (default 131072)\n"
        "  --chunk <N>           Prefill chunk size (default 512, range 1..1024)\n"
        "  --half-life <N>       Global-DLFU half-life (default 32)\n"
        "  --prefill-pow <N>     Prefill recency warming exponent (default 1; 3 = cubic)\n"
        "  --max-layers <N>      Run only first N layers (default 72)\n"
        "  --dspark <path>       Enable DSpark B=5 speculative decoding (dspark.ling33)\n"
        "  --dspark-pmin <f>     DSpark confidence truncation threshold (default 0.0)\n"
        "  --resident-embed      Keep word_embeddings in GPU RAM instead of --disk-embed\n"
        "  --no-direct-io        Disable O_DIRECT + io_uring\n"
        "  --tokens <id,id,...>  Comma-separated prompt token IDs\n"
        "  --prompt <text>       Encode prompt with bundle/tokenizer.json using official Bailing V3 chat template\n"
        "  --raw-prompt <text>   Encode raw UTF-8 prompt without chat template\n"
        "  --no-think            Disable thinking mode when using --prompt\n"
        "  --gen <N>             Greedy decode tokens (default 16)\n"
        "  --dump-logits <path>  Write final prompt F32 [157184] logits to binary file (for KLD/parity)\n"
        "  --dump-hidden <path>  Write final prompt F32 [4096] hidden state to binary file\n"
        "  --kld-prompts <file>  Line-delimited prompts file: load model once, reset state, dump logits/prompt\n"
        "  --kld-out-dir <dir>   Output directory for --kld-prompts (writes prompt_000.bin ..)\n"
        "  --eval-seq-logits <p> Dump teacher-forced [eval_tail, 157184] F32 logits for last --eval-tail tokens\n"
        "  --eval-tail <N>       Number of teacher-forced next-token positions for --eval-seq-logits (default 64)\n"
        "  --test-rollback       Verify 0.000000 KDA+CSA state snapshot/restore parity\n",
        argv0);
}

int main(int argc, char **argv)
{
    ling33_worker_config cfg;
    ling33_worker_config_defaults(&cfg);

    std::vector<uint32_t> prompt_tokens = { 157151u, 39u, 116171u, 157152u, 2372u, 341u, 220u, 17u, 10u, 17u, 30u, 156895u };
    const char *chat_prompt = nullptr;
    const char *raw_prompt  = nullptr;
    bool enable_thinking    = true;
    uint32_t gen_tokens = 16u;
    const char *dump_logits_path = nullptr;
    const char *dump_hidden_path = nullptr;
    const char *kld_prompts_path = nullptr;
    const char *kld_out_dir      = nullptr;
    const char *eval_seq_path    = nullptr;
    uint32_t    eval_tail        = 64u;
    bool test_rollback = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bundle") == 0 && i + 1 < argc) cfg.bundle_dir = argv[++i];
        else if (std::strcmp(argv[i], "--slots") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 1u, LING33_ROUTED_EXPERTS, &cfg.slots_per_layer)) {
                std::fprintf(stderr, "invalid --slots '%s' (expected integer 1..%u)\n", raw, LING33_ROUTED_EXPERTS);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 1u, LING33_MAX_CONTEXT, &cfg.max_context)) {
                std::fprintf(stderr, "invalid --ctx '%s' (expected integer 1..%u)\n", raw, LING33_MAX_CONTEXT);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 1u, 1024u, &cfg.prefill_chunk)) {
                std::fprintf(stderr, "invalid --chunk '%s' (expected integer 1..1024)\n", raw);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--half-life") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 1u, 1000000u, &cfg.cache_half_life)) {
                std::fprintf(stderr, "invalid --half-life '%s'\n", raw);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--prefill-pow") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 1u, 8u, &cfg.cache_prefill_pow)) {
                std::fprintf(stderr, "invalid --prefill-pow '%s' (expected 1..8)\n", raw);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 0u, LING33_LAYER_COUNT, &cfg.max_layers)) {
                std::fprintf(stderr, "invalid --max-layers '%s' (expected integer 0..%u)\n", raw, LING33_LAYER_COUNT);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--dspark") == 0 && i + 1 < argc) cfg.dspark_pack_path = argv[++i];
        else if (std::strcmp(argv[i], "--dspark-pmin") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_f32_unit(raw, &cfg.dspark_p_min)) {
                std::fprintf(stderr, "invalid --dspark-pmin '%s' (expected finite float 0..1)\n", raw);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--resident-embed") == 0) cfg.disk_embed = false;
        else if (std::strcmp(argv[i], "--no-direct-io") == 0) cfg.use_direct_io = false;
        else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 0u, LING33_MAX_CONTEXT, &gen_tokens)) {
                std::fprintf(stderr, "invalid --gen '%s' (expected integer 0..%u)\n", raw, LING33_MAX_CONTEXT);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_logits_path = argv[++i];
        else if (std::strcmp(argv[i], "--dump-hidden") == 0 && i + 1 < argc) dump_hidden_path = argv[++i];
        else if (std::strcmp(argv[i], "--kld-prompts") == 0 && i + 1 < argc) kld_prompts_path = argv[++i];
        else if (std::strcmp(argv[i], "--kld-out-dir") == 0 && i + 1 < argc) kld_out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--eval-seq-logits") == 0 && i + 1 < argc) eval_seq_path = argv[++i];
        else if (std::strcmp(argv[i], "--eval-tail") == 0 && i + 1 < argc) {
            const char *raw = argv[++i];
            if (!parse_u32_range(raw, 1u, LING33_MAX_CONTEXT, &eval_tail)) {
                std::fprintf(stderr, "invalid --eval-tail '%s' (expected integer 1..%u)\n", raw, LING33_MAX_CONTEXT);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--test-rollback") == 0) test_rollback = true;
        else if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) chat_prompt = argv[++i];
        else if (std::strcmp(argv[i], "--raw-prompt") == 0 && i + 1 < argc) raw_prompt = argv[++i];
        else if (std::strcmp(argv[i], "--no-think") == 0) enable_thinking = false;
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            prompt_tokens.clear();
            const char *p = argv[++i];
            for (;;) {
                const char *sep = std::strchr(p, ',');
                const std::string field(p, sep ? static_cast<size_t>(sep - p) : std::strlen(p));
                uint32_t id = 0u;
                if (!parse_u32_range(field.c_str(), 0u, LING33_VOCAB_SIZE - 1u, &id)) {
                    std::fprintf(stderr, "invalid --tokens entry '%s' (expected integer 0..%u)\n",
                                 field.c_str(), LING33_VOCAB_SIZE - 1u);
                    return 2;
                }
                prompt_tokens.push_back(id);
                if (!sep) break;
                p = sep + 1;
            }
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }
    if (!cfg.bundle_dir || prompt_tokens.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if ((kld_prompts_path == nullptr) != (kld_out_dir == nullptr)) {
        std::fprintf(stderr, "--kld-prompts and --kld-out-dir must be provided together\n");
        return 2;
    }
    if (kld_prompts_path && eval_seq_path) {
        std::fprintf(stderr, "choose one of --kld-prompts and --eval-seq-logits\n");
        return 2;
    }

    char err[512];
    err[0] = '\0';

    ling33_tokenizer *tok = nullptr;
    {
        char tok_path[1024];
        std::snprintf(tok_path, sizeof tok_path, "%s/tokenizer.json", cfg.bundle_dir);
        FILE *tf = std::fopen(tok_path, "rb");
        if (tf) {
            std::fclose(tf);
            if (!ling33_tokenizer_create_file(&tok, tok_path, err, sizeof err)) {
                std::fprintf(stderr, "warning: tokenizer load failed (%s)\n", err);
                tok = nullptr;
            }
        }
    }
    if (chat_prompt || raw_prompt) {
        if (!tok) {
            std::fprintf(stderr, "error: --prompt/--raw-prompt requires %s/tokenizer.json\n", cfg.bundle_dir);
            return 1;
        }
        ergo_token_buffer tb = { nullptr, 0u, 0u };
        bool ok = false;
        if (chat_prompt) {
            ling33_chat_message msg = {};
            msg.role = "user";
            msg.content = chat_prompt;
            msg.content_size = std::strlen(chat_prompt);
            ling33_chat_options opts = { enable_thinking, true, true };
            ok = ling33_tokenizer_render_chat(tok, &msg, 1u, &opts, &tb, err, sizeof err);
        } else {
            ok = ling33_tokenizer_encode(tok, raw_prompt, std::strlen(raw_prompt), &tb, err, sizeof err);
        }
        if (!ok) {
            std::fprintf(stderr, "tokenize failed: %s\n", err);
            ergo_token_buffer_free(&tb);
            ling33_tokenizer_destroy(tok);
            return 1;
        }
        prompt_tokens.assign(tb.ids, tb.ids + tb.count);
        ergo_token_buffer_free(&tb);
        std::printf("tokenized prompt: %zu tokens\n", prompt_tokens.size());
    }

    const double t_load0 = now_s();
    ling33_worker *w = nullptr;
    if (!ling33_worker_create(&w, &cfg, err, sizeof err)) {
        std::fprintf(stderr, "ling33_worker_create failed: %s\n", err);
        return 1;
    }
    const double load_s = now_s() - t_load0;

    ling33_worker_stats st;
    ling33_worker_get_stats(w, &st);
    std::printf("ling33_worker ready in %.2fs (layers=%u, fp8_moe=%u, mxfp4_moe=%u, slots=%u/L, ctx=%u, disk_embed=%s)\n",
                load_s, cfg.max_layers ? cfg.max_layers : 72u,
                st.fp8_moe_layers, st.mxfp4_moe_layers, st.slots_per_layer, cfg.max_context,
                cfg.disk_embed ? "ON" : "OFF");

    std::vector<float> logits(LING33_VOCAB_SIZE);
    std::vector<float> hidden(LING33_HIDDEN_SIZE);

    if (kld_prompts_path && kld_out_dir) {
        if (!tok) {
            std::fprintf(stderr, "error: --kld-prompts requires %s/tokenizer.json\n", cfg.bundle_dir);
            ling33_worker_destroy(w);
            return 1;
        }
        std::ifstream pf(kld_prompts_path);
        if (!pf) {
            std::perror("fopen --kld-prompts");
            ling33_tokenizer_destroy(tok);
            ling33_worker_destroy(w);
            return 1;
        }
        std::string line;
        uint32_t idx = 0u;
        while (std::getline(pf, line)) {
            size_t len = line.size();
            while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) --len;
            line.resize(len);
            if (len == 0u) continue;
            ergo_token_buffer tb = { nullptr, 0u, 0u };
            ling33_chat_message msg = {};
            msg.role = "user";
            msg.content = line.c_str();
            msg.content_size = len;
            ling33_chat_options opts = { enable_thinking, true, true };
            if (!ling33_tokenizer_render_chat(tok, &msg, 1u, &opts, &tb, err, sizeof err) ||
                !ling33_worker_reset_state(w, err, sizeof err) ||
                !ling33_worker_forward(w, tb.ids, static_cast<uint32_t>(tb.count), true, logits.data(), nullptr, err, sizeof err)) {
                std::fprintf(stderr, "kld prompt %u failed: %s\n", idx, err);
                ergo_token_buffer_free(&tb);
                ling33_tokenizer_destroy(tok);
                ling33_worker_destroy(w);
                return 1;
            }
            char outp[1024];
            std::snprintf(outp, sizeof outp, "%s/prompt_%03u.bin", kld_out_dir, idx);
            FILE *of = std::fopen(outp, "wb");
            if (!of || std::fwrite(logits.data(), 4, logits.size(), of) != logits.size()) {
                std::fprintf(stderr, "failed writing %s\n", outp);
                if (of) std::fclose(of);
                ergo_token_buffer_free(&tb);
                ling33_tokenizer_destroy(tok);
                ling33_worker_destroy(w);
                return 1;
            }
            std::fclose(of);
            float bv = 0.0f;
            const uint32_t t1 = argmax_f32(logits.data(), LING33_VOCAB_SIZE, &bv);
            std::printf("[kld %03u] %zu tok -> top1=%u (logit=%.4f) -> %s\n", idx, tb.count, t1, bv, outp);
            std::fflush(stdout);
            ergo_token_buffer_free(&tb);
            idx++;
        }
        if (pf.bad() || !pf.eof()) {
            std::fprintf(stderr, "error reading --kld-prompts after %u records\n", idx);
            ling33_tokenizer_destroy(tok);
            ling33_worker_destroy(w);
            return 1;
        }
        ling33_tokenizer_destroy(tok);
        ling33_worker_destroy(w);
        return 0;
    }

    if (eval_seq_path) {
        if (eval_tail == 0u || prompt_tokens.size() <= eval_tail) {
            std::fprintf(stderr, "error: prompt (%zu tok) must exceed --eval-tail (%u)\n", prompt_tokens.size(), eval_tail);
            if (tok) ling33_tokenizer_destroy(tok);
            ling33_worker_destroy(w);
            return 1;
        }
        const uint32_t prefix_len = static_cast<uint32_t>(prompt_tokens.size()) - eval_tail;
        FILE *ef = std::fopen(eval_seq_path, "wb");
        if (!ef) {
            std::perror("fopen --eval-seq-logits");
            if (tok) ling33_tokenizer_destroy(tok);
            ling33_worker_destroy(w);
            return 1;
        }
        const double te0 = now_s();
        if (!ling33_worker_forward(w, prompt_tokens.data(), prefix_len, true, logits.data(), nullptr, err, sizeof err) ||
            std::fwrite(logits.data(), 4, logits.size(), ef) != logits.size()) {
            std::fprintf(stderr, "eval-seq prefill/write failed: %s\n", err);
            std::fclose(ef);
            if (tok) ling33_tokenizer_destroy(tok);
            ling33_worker_destroy(w);
            return 1;
        }
        for (uint32_t k = 0u; k + 1u < eval_tail; ++k) {
            const uint32_t tid = prompt_tokens[prefix_len + k];
            if (!ling33_worker_forward(w, &tid, 1u, false, logits.data(), nullptr, err, sizeof err) ||
                std::fwrite(logits.data(), 4, logits.size(), ef) != logits.size()) {
                std::fprintf(stderr, "eval-seq step %u failed: %s\n", k, err);
                std::fclose(ef);
                if (tok) ling33_tokenizer_destroy(tok);
                ling33_worker_destroy(w);
                return 1;
            }
        }
        std::fclose(ef);
        std::printf("eval-seq: prefix=%u + %u teacher-forced steps in %.2fs -> %s\n",
                    prefix_len, eval_tail, now_s() - te0, eval_seq_path);
        if (tok) ling33_tokenizer_destroy(tok);
        ling33_worker_destroy(w);
        return 0;
    }

    const double tp0 = now_s();
    if (!ling33_worker_forward(w, prompt_tokens.data(), static_cast<uint32_t>(prompt_tokens.size()),
                               true, logits.data(), dump_hidden_path ? hidden.data() : nullptr, err, sizeof err)) {
        std::fprintf(stderr, "prefill failed: %s\n", err);
        ling33_worker_destroy(w);
        return 1;
    }
    const double prefill_s = now_s() - tp0;

    if (dump_logits_path) {
        FILE *f = std::fopen(dump_logits_path, "wb");
        if (!f || std::fwrite(logits.data(), 4, logits.size(), f) != logits.size()) {
            std::fprintf(stderr, "failed writing %s\n", dump_logits_path);
            if (f) std::fclose(f);
            ling33_worker_destroy(w);
            return 1;
        }
        std::fclose(f);
        std::printf("wrote logits -> %s\n", dump_logits_path);
    }
    if (dump_hidden_path) {
        FILE *f = std::fopen(dump_hidden_path, "wb");
        if (!f || std::fwrite(hidden.data(), 4, hidden.size(), f) != hidden.size()) {
            std::fprintf(stderr, "failed writing %s\n", dump_hidden_path);
            if (f) std::fclose(f);
            ling33_worker_destroy(w);
            return 1;
        }
        std::fclose(f);
        std::printf("wrote hidden -> %s\n", dump_hidden_path);
    }

    float best_v = 0.0f;
    uint32_t next_tok = argmax_f32(logits.data(), LING33_VOCAB_SIZE, &best_v);
    ling33_worker_stats st_pf;
    ling33_worker_get_stats(w, &st_pf);
    const char *io_mode = st_pf.using_io_uring ? "io_uring" : "pread";
    std::printf("prefill %zu tok in %.3fs (%.2f t/s) | pf_misses=%llu (%.2f GiB, reap_wait=%.1f ms, life=%.1f ms, %s) -> first tok=%u (logit=%.4f)\n",
                prompt_tokens.size(), prefill_s, static_cast<double>(prompt_tokens.size()) / std::max(prefill_s, 1e-6),
                static_cast<unsigned long long>(st_pf.prefill_misses),
                static_cast<double>(st_pf.expert_io_bytes) / (1024.0 * 1024.0 * 1024.0),
                st_pf.expert_reap_wait_ms, st_pf.expert_io_ms, io_mode,
                next_tok, best_v);

    if (test_rollback) {
        if (!ling33_worker_snapshot_state(w, err, sizeof err)) {
            std::fprintf(stderr, "snapshot failed: %s\n", err);
            ling33_worker_destroy(w);
            return 1;
        }
        std::vector<float> l_a(LING33_VOCAB_SIZE), l_b(LING33_VOCAB_SIZE), l_c(LING33_VOCAB_SIZE);
        uint32_t probe_tok = next_tok;
        if (!ling33_worker_forward(w, &probe_tok, 1u, false, l_a.data(), nullptr, err, sizeof err) ||
            !ling33_worker_restore_state(w, err, sizeof err) ||
            !ling33_worker_forward(w, &probe_tok, 1u, false, l_b.data(), nullptr, err, sizeof err) ||
            !ling33_worker_restore_state(w, err, sizeof err) ||
            !ling33_worker_forward(w, &probe_tok, 1u, false, l_c.data(), nullptr, err, sizeof err)) {
            std::fprintf(stderr, "rollback test failed: %s\n", err);
            ling33_worker_destroy(w);
            return 1;
        }
        float diff_ab = 0.0f, diff_bc = 0.0f;
        for (size_t i = 0; i < l_a.size(); ++i) {
            if (!std::isfinite(l_a[i]) || !std::isfinite(l_b[i]) || !std::isfinite(l_c[i])) {
                std::fprintf(stderr, "non-finite rollback logit at index %zu\n", i);
                ling33_worker_destroy(w);
                return 1;
            }
            diff_ab = std::max(diff_ab, std::fabs(l_a[i] - l_b[i]));
            diff_bc = std::max(diff_bc, std::fabs(l_b[i] - l_c[i]));
        }
        const size_t bytes = l_a.size() * sizeof(float);
        const bool exact = (std::memcmp(l_a.data(), l_b.data(), bytes) == 0) &&
                           (std::memcmp(l_b.data(), l_c.data(), bytes) == 0);
        std::printf("rollback check: cold->warm=%.7f warm->warm=%.7f (%s)\n",
                    diff_ab, diff_bc, exact ? "BIT-EXACT" : "DIFF");
        if (!exact) {
            ling33_worker_destroy(w);
            return 1;
        }
        if (!ling33_worker_restore_state(w, err, sizeof err)) {
            ling33_worker_destroy(w);
            return 1;
        }
    }

    ling33_worker_stats st_dec0;
    ling33_worker_get_stats(w, &st_dec0);

    std::vector<uint32_t> generated;
    if (gen_tokens > 0u) generated.push_back(next_tok);
    const double td0 = now_s();
    if (st_dec0.dspark_enabled && gen_tokens > 1u && next_tok != LING33_TOKEN_EOS) {
        while (generated.size() < gen_tokens) {
            ling33_worker_stats cur;
            ling33_worker_get_stats(w, &cur);
            if (cur.seq_pos >= cfg.max_context) break;
            const uint32_t rem = gen_tokens - static_cast<uint32_t>(generated.size());
            uint32_t emitted[LING33_DSPARK_BLOCK_SIZE + 1u];
            uint32_t n_emit = 0u, n_dr = 0u, n_acc = 0u;
            if (!ling33_worker_spec_step(w, next_tok, rem, emitted, &n_emit, &n_dr, &n_acc, err, sizeof err)) {
                std::fprintf(stderr, "dspark spec_step failed: %s\n", err);
                ling33_worker_destroy(w);
                return 1;
            }
            bool hit_eos = false;
            for (uint32_t i = 0u; i < n_emit; ++i) {
                generated.push_back(emitted[i]);
                next_tok = emitted[i];
                if (next_tok == LING33_TOKEN_EOS) { hit_eos = true; break; }
            }
            if (hit_eos) break;
        }
    } else {
        for (uint32_t step = 1u; step < gen_tokens; ++step) {
            if (next_tok == LING33_TOKEN_EOS) break;
            ling33_worker_stats cur;
            ling33_worker_get_stats(w, &cur);
            if (cur.seq_pos >= cfg.max_context) break;
            if (!ling33_worker_forward(w, &next_tok, 1u, false, logits.data(), nullptr, err, sizeof err)) {
                std::fprintf(stderr, "decode step %u failed: %s\n", step, err);
                ling33_worker_destroy(w);
                return 1;
            }
            next_tok = argmax_f32(logits.data(), LING33_VOCAB_SIZE, &best_v);
            generated.push_back(next_tok);
            if (next_tok == LING33_TOKEN_EOS) break;
        }
    }
    const double dec_s = now_s() - td0;

    ling33_worker_get_stats(w, &st);
    const uint64_t dec_hits    = st.decode_hits   - st_dec0.decode_hits;
    const uint64_t dec_misses  = st.decode_misses - st_dec0.decode_misses;
    const uint64_t tot_dec     = dec_hits + dec_misses;
    const double   dec_reap_ms = st.expert_reap_wait_ms - st_dec0.expert_reap_wait_ms;
    const double   dec_life_ms = st.expert_io_ms        - st_dec0.expert_io_ms;
    const uint64_t dec_bytes   = st.expert_io_bytes     - st_dec0.expert_io_bytes;
    const uint64_t dec_rounds  = st.dspark_rounds       - st_dec0.dspark_rounds;
    const uint64_t dec_drafted = st.dspark_drafted      - st_dec0.dspark_drafted;
    const uint64_t dec_acc     = st.dspark_accepted     - st_dec0.dspark_accepted;
    const double   dec_dr_ms   = st.dspark_draft_ms     - st_dec0.dspark_draft_ms;
    std::printf("decode %zu tok in %.3fs (%.2f t/s) | decode_hit=%.2f%% (%llu/%llu, miss=%llu, %.2f GiB) | reap_wait=%.1f ms (life=%.1f ms, %s)",
                generated.size(), dec_s,
                (generated.size() > 1u) ? static_cast<double>(generated.size() - 1u) / std::max(dec_s, 1e-6) : 0.0,
                tot_dec ? 100.0 * static_cast<double>(dec_hits) / static_cast<double>(tot_dec) : 100.0,
                static_cast<unsigned long long>(dec_hits),
                static_cast<unsigned long long>(tot_dec),
                static_cast<unsigned long long>(dec_misses),
                static_cast<double>(dec_bytes) / (1024.0 * 1024.0 * 1024.0),
                dec_reap_ms, dec_life_ms, io_mode);
    if (st.dspark_enabled && dec_rounds > 0u) {
        const double al = static_cast<double>(dec_rounds + dec_acc) / static_cast<double>(dec_rounds);
        const double ar = dec_drafted ? 100.0 * static_cast<double>(dec_acc) / static_cast<double>(dec_drafted) : 0.0;
        std::printf(" | dspark AL=%.2f (%llu/%llu=%.1f%%, draft=%.1f ms/rnd)",
                    al,
                    static_cast<unsigned long long>(dec_acc),
                    static_cast<unsigned long long>(dec_drafted),
                    ar,
                    dec_dr_ms / static_cast<double>(dec_rounds));
    }
    std::printf("\n");
    std::printf("generated IDs:");
    for (uint32_t id : generated) std::printf(" %u", id);
    std::printf("\n");
    if (tok) {
        char *decoded = nullptr;
        size_t dlen = 0u;
        if (!generated.empty() && ling33_tokenizer_decode(tok, generated.data(), generated.size(), false, &decoded, &dlen)) {
            std::printf("generated text:\n%.*s\n", static_cast<int>(dlen), decoded);
            std::free(decoded);
        }
        ling33_tokenizer_destroy(tok);
    }

    {
        FILE *sf = std::fopen("/proc/self/status", "r");
        if (sf) {
            char line[256];
            long rss_kb = -1, hwm_kb = -1, swap_kb = -1;
            while (std::fgets(line, sizeof line, sf)) {
                if (std::strncmp(line, "VmRSS:", 6) == 0) std::sscanf(line + 6, "%ld", &rss_kb);
                else if (std::strncmp(line, "VmHWM:", 6) == 0) std::sscanf(line + 6, "%ld", &hwm_kb);
                else if (std::strncmp(line, "VmSwap:", 7) == 0) std::sscanf(line + 7, "%ld", &swap_kb);
            }
            std::fclose(sf);
            std::printf("mem: VmRSS=%.2f GiB | VmHWM=%.2f GiB | VmSwap=%ld KiB\n",
                        static_cast<double>(rss_kb) / (1024.0 * 1024.0),
                        static_cast<double>(hwm_kb) / (1024.0 * 1024.0),
                        swap_kb);
        }
    }

    ling33_worker_destroy(w);
    return 0;
}

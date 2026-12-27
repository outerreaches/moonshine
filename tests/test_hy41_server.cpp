#include "ergo_openai.h"
#include "nc5f_spec_sample.h"

#include <stdio.h>

/* Test-only fault injection hooks for sampling & SSE serialization error-path verification. */
static int g_dist_call_count = 0;
static int g_fail_dist_on    = 0; /* 1-based call index to fail, 0 = disabled */
static int g_sse_call_count  = 0;
static int g_fail_sse_on     = 0; /* 1-based call index to fail, 0 = disabled */

static bool test_sparse_dist_from_dense(const float *logits, uint32_t vocab,
                                        float temperature, uint32_t top_k, float top_p,
                                        nc5f_sparse_dist *out)
{
    ++g_dist_call_count;
    if (g_fail_dist_on > 0 && g_dist_call_count == g_fail_dist_on) return false;
    return nc5f_sparse_dist_from_dense(logits, vocab, temperature, top_k, top_p, out);
}

static bool test_build_sse_chunk(const char *completion_id, time_t created, const char *model,
                                 const char *system_fingerprint, bool include_role,
                                 const char *reasoning_delta, size_t reasoning_delta_len,
                                 const char *content_delta, size_t content_delta_len,
                                 const char *finish_reason, bool include_usage,
                                 uint32_t prompt_tokens, uint32_t cached_tokens,
                                 uint32_t completion_tokens, char **out_frame, size_t *out_len,
                                 char *error, size_t error_size)
{
    ++g_sse_call_count;
    if (g_fail_sse_on > 0 && g_sse_call_count == g_fail_sse_on) {
        if (error && error_size) snprintf(error, error_size, "injected SSE frame build failure #%d", g_sse_call_count);
        return false;
    }
    return ergo_openai_build_sse_chunk(completion_id, created, model, system_fingerprint, include_role,
                                       reasoning_delta, reasoning_delta_len, content_delta, content_delta_len,
                                       finish_reason, include_usage, prompt_tokens, cached_tokens,
                                       completion_tokens, out_frame, out_len, error, error_size);
}

#define nc5f_sparse_dist_from_dense test_sparse_dist_from_dense
#define ergo_openai_build_sse_chunk test_build_sse_chunk

#define HY41_SERVER_TESTING 1
#include "tools/hy41_server.cu"

#undef nc5f_sparse_dist_from_dense
#undef ergo_openai_build_sse_chunk

#include <atomic>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

struct hy41_worker {
    uint32_t max_context = 4096u;
    uint32_t kv_slots    = 4u;
    uint32_t active_slot = 0u;
    bool     dfly_enabled = true;
    uint32_t slot_pos[8]  = {};

    /* Test script controls */
    std::vector<uint32_t> reply_tokens;
    size_t                reply_cursor = 0u;
    bool                  fail_base_decode = false;
    bool                  fail_dfly_decode = false;
    bool                  fail_rewind      = false;
    bool                  fail_unaligned_rewind = false;
    bool                  return_zero_emitted = false;
    uint32_t              reset_calls  = 0u;
    uint32_t              rewind_calls = 0u;
    uint32_t              spec_calls   = 0u;
    std::vector<uint32_t> seen_max_drafts;
    uint32_t              last_prefill_new_tokens = 0u;
};

struct hy41_vision {
    bool on_demand = false;
};

extern "C" {

void hy41_spec_params_init(hy41_spec_params *p)
{
    if (!p) return;
    memset(p, 0, sizeof *p);
    p->max_draft   = 7u;
    p->conf_thresh = 0.50f;
}

bool hy41_worker_select_slot(hy41_worker *w, uint32_t slot)
{
    if (!w || slot >= w->kv_slots) return false;
    w->active_slot = slot;
    return true;
}

void hy41_worker_reset(hy41_worker *w)
{
    if (!w) return;
    w->slot_pos[w->active_slot] = 0u;
    w->reset_calls++;
}

bool hy41_worker_rewind(hy41_worker    *w,
                        uint32_t        new_seq_pos,
                        const uint32_t  prev_engram_tokens_opt[2],
                        char           *error,
                        size_t          error_size)
{
    (void)prev_engram_tokens_opt;
    if (!w) return false;
    w->rewind_calls++;
    if (w->fail_rewind || (w->fail_unaligned_rewind && (new_seq_pos & 3u) != 0u) ||
        new_seq_pos > w->slot_pos[w->active_slot]) {
        if (error && error_size) snprintf(error, error_size, "mock rewind refused");
        return false;
    }
    w->slot_pos[w->active_slot] = new_seq_pos;
    return true;
}

void hy41_worker_get_info(const hy41_worker *w, hy41_worker_info *info)
{
    if (!info) return;
    memset(info, 0, sizeof *info);
    if (!w) return;
    info->max_context  = w->max_context;
    info->kv_slots     = w->kv_slots;
    info->active_slot  = w->active_slot;
    info->seq_pos      = w->slot_pos[w->active_slot];
    info->dfly_enabled = w->dfly_enabled;
}

static uint32_t mock_next_tok(hy41_worker *w)
{
    if (w->reply_cursor < w->reply_tokens.size()) {
        return w->reply_tokens[w->reply_cursor++];
    }
    return HY41_TOKEN_END;
}

bool hy41_worker_forward(hy41_worker        *w,
                         const uint32_t     *tokens,
                         uint32_t            token_count,
                         float              *out_logits_last_opt,
                         uint32_t           *out_argmax_id_opt,
                         float              *out_argmax_val_opt,
                         hy41_forward_stats *stats_opt,
                         char               *error,
                         size_t              error_size)
{
    (void)tokens;
    if (!w) return false;
    if (token_count == 1u && w->fail_base_decode && w->slot_pos[w->active_slot] > 0u) {
        if (error && error_size) snprintf(error, error_size, "injected base decode GPU failure");
        return false;
    }
    if (token_count > 1u || w->slot_pos[w->active_slot] == 0u) {
        w->last_prefill_new_tokens = token_count;
    }
    w->slot_pos[w->active_slot] += token_count;
    const uint32_t tok = mock_next_tok(w);
    if (out_logits_last_opt) {
        memset(out_logits_last_opt, 0, sizeof(float) * HY41_VOCAB_SIZE);
        if (tok < HY41_VOCAB_SIZE) out_logits_last_opt[tok] = 50.0f;
    }
    if (out_argmax_id_opt)  *out_argmax_id_opt  = tok;
    if (out_argmax_val_opt) *out_argmax_val_opt = 50.0f;
    if (stats_opt) {
        memset(stats_opt, 0, sizeof *stats_opt);
        stats_opt->tokens_processed = token_count;
    }
    return true;
}

bool hy41_worker_forward_multimodal(hy41_worker        *w,
                                    const uint32_t     *tokens,
                                    uint32_t            token_count,
                                    const float        *vis_embeds_host_opt,
                                    uint32_t            vis_embed_count,
                                    const int32_t      *pos_xyz_host_opt,
                                    bool                set_mrope_delta,
                                    int32_t             mrope_delta_after,
                                    float              *out_logits_last_opt,
                                    uint32_t           *out_argmax_id_opt,
                                    float              *out_argmax_val_opt,
                                    hy41_forward_stats *stats_opt,
                                    char               *error,
                                    size_t              error_size)
{
    (void)vis_embeds_host_opt; (void)vis_embed_count; (void)pos_xyz_host_opt;
    (void)set_mrope_delta; (void)mrope_delta_after;
    return hy41_worker_forward(w, tokens, token_count, out_logits_last_opt,
                               out_argmax_id_opt, out_argmax_val_opt, stats_opt, error, error_size);
}

bool hy41_worker_spec_decode_step(hy41_worker            *w,
                                  uint32_t                bonus_token,
                                  const hy41_spec_params *params,
                                  hy41_spec_step_result  *res,
                                  char                   *error,
                                  size_t                  error_size)
{
    (void)bonus_token;
    if (!w || !res) return false;
    memset(res, 0, sizeof *res);
    w->spec_calls++;
    const uint32_t k = (params && params->max_draft > 0u) ? params->max_draft : 7u;
    w->seen_max_drafts.push_back(k);

    if (w->fail_dfly_decode) {
        if (error && error_size) snprintf(error, error_size, "injected DFly decode GPU failure");
        return false;
    }
    if (w->return_zero_emitted) {
        res->emitted_count = 0u;
        return true;
    }

    /* Simulate exact DFly acceptance: commit bonus_token + up to k non-stop draft tokens,
     * stopping BEFORE committing any HY41_TOKEN_END / HY41_TOKEN_EOT (matching hy41_worker.cu). */
    uint32_t accepted = 0u;
    uint32_t bonus_out = 0u;
    bool hit_stop = false;
    for (uint32_t j = 0u; j < k; ++j) {
        const uint32_t t = mock_next_tok(w);
        if (hy41_token_is_stop(t)) {
            bonus_out = t;
            hit_stop = true;
            break;
        }
        res->out_tokens[accepted++] = t;
    }
    if (!hit_stop) {
        bonus_out = mock_next_tok(w);
    }
    res->out_tokens[accepted] = bonus_out;
    res->drafted_count        = k;
    res->accepted_count       = accepted;
    res->emitted_count        = accepted + 1u;
    w->slot_pos[w->active_slot] += (1u + accepted);
    return true;
}

bool hy41_vision_encode_memory(hy41_vision *, const uint8_t *, size_t, hy41_vision_output *, char *err, size_t esz)
{
    if (err && esz) snprintf(err, esz, "mock vision unused");
    return false;
}

void hy41_vision_output_free(hy41_vision_output *out)
{
    if (out) memset(out, 0, sizeof *out);
}

bool hy41_build_mrope_positions(const uint32_t *, size_t, const uint32_t *, const uint32_t *,
                                size_t, int32_t *, int32_t *, char *err, size_t esz)
{
    if (err && esz) snprintf(err, esz, "mock mrope unused");
    return false;
}

} /* extern "C" */

static std::string post_chat(server_state &st, const std::string &body)
{
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return "";
    std::string resp;
    std::thread reader([&]() {
        char buf[4096];
        for (;;) {
            ssize_t n = recv(fds[1], buf, sizeof buf, 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<size_t>(n));
        }
        close(fds[1]);
    });

    http_request hreq;
    snprintf(hreq.method, sizeof hreq.method, "POST");
    snprintf(hreq.path, sizeof hreq.path, "/v1/chat/completions");
    hreq.body.assign(body.begin(), body.end());
    hreq.body.push_back('\0');
    handle_chat_completion(fds[0], st, hreq);
    shutdown(fds[0], SHUT_WR);
    close(fds[0]);
    reader.join();
    return resp;
}

static bool extract_json_body(const std::string &http_resp, std::string &out_body)
{
    const size_t pos = http_resp.find("\r\n\r\n");
    if (pos == std::string::npos) return false;
    out_body = http_resp.substr(pos + 4u);
    return true;
}

static void reset_server(server_state &st, hy41_worker &w, bool dfly)
{
    g_dist_call_count = 0;
    g_fail_dist_on    = 0;
    g_sse_call_count  = 0;
    g_fail_sse_on     = 0;
    w = hy41_worker{};
    w.dfly_enabled = dfly;
    st.dfly_active = dfly;
    st.dfly_k      = 7u;
    st.dfly_conf   = 0.50f;
    st.req_counter = 0u;
    st.lru_clock   = 0u;
    st.slots.assign(w.kv_slots, kv_slot_entry{});
}

static int test_decode_failure_paths(hy41_tokenizer *tok, uint32_t tok_a)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    const std::string req_json =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const std::string req_sse =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":true,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";

    /* 1. Base decode failure (JSON & SSE) */
    reset_server(st, w, false);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_base_decode = true;
    {
        const std::string r = post_chat(st, req_json);
        CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "base JSON decode fail must return HTTP 500");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "base JSON decode fail must carry decode_failed");
        CHECK(r.find("\"finish_reason\"") == std::string::npos, "base JSON decode fail must not look like completion");
        CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "base JSON decode fail must clear slot & reset");
    }
    reset_server(st, w, false);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_base_decode = true;
    {
        const std::string r = post_chat(st, req_sse);
        CHECK(r.find("data: {\"error\":") != std::string::npos, "base SSE decode fail must emit error event");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "base SSE decode fail must include decode_failed");
        CHECK(r.find("data: [DONE]") != std::string::npos, "base SSE decode fail must end with [DONE]");
        CHECK(r.find("\"finish_reason\":\"length\"") == std::string::npos, "base SSE fail must not report finish_reason=length");
    }

    /* 2. DFly decode failure (JSON & SSE) */
    reset_server(st, w, true);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_dfly_decode = true;
    {
        const std::string r = post_chat(st, req_json);
        CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "dfly JSON decode fail must return HTTP 500");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "dfly JSON decode fail must carry decode_failed");
        CHECK(r.find("\"finish_reason\"") == std::string::npos, "dfly JSON decode fail must not look like completion");
        CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "dfly JSON decode fail must clear slot & reset");
    }
    reset_server(st, w, true);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_dfly_decode = true;
    {
        const std::string r = post_chat(st, req_sse);
        CHECK(r.find("data: {\"error\":") != std::string::npos, "dfly SSE decode fail must emit error event");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "dfly SSE decode fail must include decode_failed");
        CHECK(r.find("data: [DONE]") != std::string::npos, "dfly SSE decode fail must end with [DONE]");
        CHECK(r.find("\"finish_reason\":\"length\"") == std::string::npos, "dfly SSE fail must not report finish_reason=length");
    }

    /* 3. DFly defensive zero-emitted guard */
    reset_server(st, w, true);
    w.reply_tokens = { tok_a };
    w.return_zero_emitted = true;
    {
        const std::string r = post_chat(st, req_json);
        CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "zero-emitted DFly must return HTTP 500");
    }

    return 0;
}

static int test_dfly_budget_and_prefix_reuse(hy41_tokenizer *tok, const std::vector<uint32_t> &tok_seq)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    const uint32_t limits[4] = { 1u, 2u, 4u, 16u };
    for (int mode = 0; mode < 3; ++mode) {
        const bool stream  = (mode == 1);
        const bool sampled = (mode == 2);
        const char *temp_s = sampled ? "0.7" : "0";
        for (uint32_t lim : limits) {
            reset_server(st, w, true);
            w.reply_tokens = tok_seq;

            char req1[512];
            snprintf(req1, sizeof req1,
                     "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":%u,\"temperature\":%s,\"seed\":42,"
                     "\"reasoning_effort\":\"no_think\",\"stream\":%s,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"count\"}]}",
                     lim, temp_s, stream ? "true" : "false");

            const std::string r1 = post_chat(st, req1);
            CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "turn 1 must succeed with 200 OK");
            if (stream) {
                CHECK(r1.find("data: [DONE]") != std::string::npos, "turn 1 SSE must end with [DONE]");
            }

            /* Decode the exact emitted reply prefix of length `lim` so Turn 2 matches what client saw. */
            char *reply_text = nullptr;
            size_t reply_len = 0u;
            CHECK(hy41_tokenizer_decode(tok, tok_seq.data(), lim, false, &reply_text, &reply_len), "decode reply");
            const std::string reply_str(reply_text, reply_len);
            free(reply_text);

            /* Verify draft budget was capped and slot NEVER over-cached past prompt + lim! */
            if (lim == 1u) {
                CHECK(w.spec_calls == 0u, "max_tokens=1 must not invoke spec_decode_step");
            } else {
                for (uint32_t md : w.seen_max_drafts) {
                    CHECK(md <= lim - 1u && md <= st.dfly_k, "max_draft must not exceed remaining budget");
                }
            }
            const size_t cached_after_t1 = st.slots[0].tokens.size();
            const uint32_t t1_prompt_len = w.last_prefill_new_tokens;
            const size_t expected_cache  = (lim == 1u) ? t1_prompt_len : (t1_prompt_len + lim);
            CHECK(cached_after_t1 == expected_cache, "slot cached length must equal exact reply budget");

            /* Turn 2: append assistant reply + new user prompt -> must reuse 100% of cached_after_t1! */
            w.reply_cursor = 0u;
            w.reply_tokens = { tok_seq[0], HY41_TOKEN_END };
            char req2[1024];
            snprintf(req2, sizeof req2,
                     "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":%s,\"seed\":42,"
                     "\"reasoning_effort\":\"no_think\",\"stream\":false,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"count\"},"
                     "{\"role\":\"assistant\",\"content\":\"%s\"},"
                     "{\"role\":\"user\",\"content\":\"first?\"}]}",
                     temp_s, reply_str.c_str());

            const std::string r2 = post_chat(st, req2);
            CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "turn 2 must succeed with 200 OK");
            std::string body2;
            CHECK(extract_json_body(r2, body2), "extract turn 2 json");
            char want_cached[64];
            snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%zu", cached_after_t1);
            CHECK(body2.find(want_cached) != std::string::npos, "turn 2 must reuse 100% of Turn 1 KV cache");
        }
    }
    return 0;
}

static int test_eot_stop_and_prefix_reuse(hy41_tokenizer *tok, uint32_t tok_a, uint32_t tok_b)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    reset_server(st, w, true);
    /* Emit [tok_a, tok_b, HY41_TOKEN_EOT (120008), tok_a (junk after EOT)]. */
    w.reply_tokens = { tok_a, tok_b, HY41_TOKEN_EOT, tok_a };

    const std::string req1 =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"say ab\"}]}";
    const std::string r1 = post_chat(st, req1);
    CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "EOT turn 1 must return 200 OK");
    CHECK(r1.find("\"finish_reason\":\"stop\"") != std::string::npos, "EOT turn 1 must finish with stop");

    const size_t cached_after_t1 = st.slots[0].tokens.size();
    const uint32_t t1_prompt_len = w.last_prefill_new_tokens;
    CHECK(cached_after_t1 == t1_prompt_len + 2u, "EOT and post-EOT draft must not be committed into KV");

    const uint32_t ab[2] = { tok_a, tok_b };
    char *reply_text = nullptr;
    size_t reply_len = 0u;
    CHECK(hy41_tokenizer_decode(tok, ab, 2u, false, &reply_text, &reply_len), "decode ab");
    const std::string ab_str(reply_text, reply_len);
    free(reply_text);

    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    char req2[1024];
    snprintf(req2, sizeof req2,
             "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
             "\"reasoning_effort\":\"no_think\",\"stream\":false,"
             "\"messages\":[{\"role\":\"user\",\"content\":\"say ab\"},"
             "{\"role\":\"assistant\",\"content\":\"%s\"},"
             "{\"role\":\"user\",\"content\":\"next\"}]}",
             ab_str.c_str());
    const std::string r2 = post_chat(st, req2);
    CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "EOT turn 2 must return 200 OK");
    char want_cached[64];
    snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%zu", cached_after_t1);
    CHECK(r2.find(want_cached) != std::string::npos, "EOT turn 2 must reuse 100% of Turn 1 KV cache");
    return 0;
}

static int test_sampling_and_sse_faults(hy41_tokenizer *tok, uint32_t tok_a, uint32_t tok_b, uint32_t tok_c)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    const std::string req_samp_json =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0.7,\"seed\":1,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    const std::string req_samp_sse =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0.7,\"seed\":1,"
        "\"reasoning_effort\":\"no_think\",\"stream\":true,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    const std::string req_greedy_sse =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":true,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";

    /* 1. Initial sampling distribution failure (before SSE headers!) in base & DFly, JSON & SSE. */
    for (int eng = 0; eng < 2; ++eng) {
        const bool dfly = (eng == 1);
        for (int sm = 0; sm < 2; ++sm) {
            reset_server(st, w, dfly);
            w.reply_tokens = { tok_a, tok_b, tok_c, HY41_TOKEN_END };
            g_fail_dist_on = 1;
            const std::string r = post_chat(st, sm ? req_samp_sse : req_samp_json);
            CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u,
                  "initial sampling failure must return HTTP 500 before headers");
            CHECK(r.find("\"sample_failed\"") != std::string::npos, "must report sample_failed");
            CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "must reset worker & clear slot");
        }
    }

    /* 2. Second sampling distribution failure in base decode (JSON & SSE). */
    for (int sm = 0; sm < 2; ++sm) {
        reset_server(st, w, false);
        w.reply_tokens = { tok_a, tok_b, tok_c, HY41_TOKEN_END };
        g_fail_dist_on = 2;
        const std::string r = post_chat(st, sm ? req_samp_sse : req_samp_json);
        if (!sm) {
            CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "2nd sample fail JSON must return HTTP 500");
            CHECK(r.find("\"sample_failed\"") != std::string::npos, "2nd sample fail JSON must report sample_failed");
        } else {
            CHECK(r.find("data: {\"error\":") != std::string::npos, "2nd sample fail SSE must emit error");
            CHECK(r.find("\"sample_failed\"") != std::string::npos, "2nd sample fail SSE must report sample_failed");
            CHECK(r.find("data: [DONE]") != std::string::npos, "2nd sample fail SSE must end with [DONE]");
            CHECK(r.find("\"finish_reason\":\"stop\"") == std::string::npos, "2nd sample fail SSE must suppress normal stop");
        }
        CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "2nd sample fail must clear slot & reset");
    }

    /* 3. SSE frame build failures: call #1 = role, call #3 = token B, call #5 = final finish frame. */
    const int sse_fail_points[3] = { 1, 3, 5 };
    for (int eng = 0; eng < 2; ++eng) {
        const bool dfly = (eng == 1);
        for (int fp : sse_fail_points) {
            reset_server(st, w, dfly);
            w.reply_tokens = { tok_a, tok_b, tok_c, HY41_TOKEN_END };
            g_fail_sse_on = fp;
            const std::string r = post_chat(st, req_greedy_sse);
            CHECK(r.find("data: {\"error\":") != std::string::npos, "SSE serialize fail must emit error event");
            CHECK(r.find("\"serialize_failed\"") != std::string::npos, "SSE serialize fail must report serialize_failed");
            CHECK(r.find("data: [DONE]") != std::string::npos, "SSE serialize fail must end with [DONE]");
            CHECK(r.find("\"finish_reason\":\"stop\"") == std::string::npos, "SSE serialize fail must suppress normal finish");
            CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "SSE serialize fail must clear slot & reset");
        }
    }
    return 0;
}

static int test_custom_stop_rewind(hy41_tokenizer *tok)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    /* Encode "1,2,3,4," into individual byte tokens with the synthetic test tokenizer. */
    ergo_token_buffer seq_tb = { nullptr, 0u, 0u };
    char err[256];
    const char *raw = "1,2,3,4,";
    CHECK(hy41_tokenizer_encode(tok, raw, strlen(raw), &seq_tb, err, sizeof err), err);
    CHECK(seq_tb.count == 8u, "expected 8 byte tokens for '1,2,3,4,'");
    std::vector<uint32_t> seq(seq_tb.ids, seq_tb.ids + seq_tb.count);
    ergo_token_buffer_free(&seq_tb);

    struct stop_case {
        bool        dfly;
        const char *stop_json;
        const char *want_visible;
        uint32_t    want_reply_toks;
    };
    const stop_case cases[4] = {
        { true,  "[\"3\"]",   "1,2,", 4u },
        { false, "[\"3\"]",   "1,2,", 4u },
        { true,  "[\",3,\"]", "1,2",  3u },
        { false, "[\",3,\"]", "1,2",  3u },
    };

    for (const auto &tc : cases) {
        reset_server(st, w, tc.dfly);
        w.reply_tokens = seq;
        char req1[512];
        snprintf(req1, sizeof req1,
                 "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
                 "\"reasoning_effort\":\"no_think\",\"stop\":%s,\"stream\":false,"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"}]}",
                 tc.stop_json);
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "stop turn 1 must return 200 OK");
        CHECK(r1.find("\"finish_reason\":\"stop\"") != std::string::npos, "stop turn 1 must finish with stop");

        const uint32_t p1 = w.last_prefill_new_tokens;
        const uint32_t want_pos = p1 + tc.want_reply_toks;
        CHECK(st.slots[0].tokens.size() == want_pos, "slot.tokens must rewind to exact pre-stop boundary");
        CHECK(w.slot_pos[0] == want_pos, "worker seq_pos must match rewound slot.tokens");

        w.reply_cursor = 0u;
        w.reply_tokens = { seq[0], HY41_TOKEN_END };
        char req2[512];
        snprintf(req2, sizeof req2,
                 "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
                 "\"reasoning_effort\":\"no_think\",\"stream\":false,"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"},"
                 "{\"role\":\"assistant\",\"content\":\"%s\"},"
                 "{\"role\":\"user\",\"content\":\"first?\"}]}",
                 tc.want_visible);
        const std::string r2 = post_chat(st, req2);
        CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "stop turn 2 must return 200 OK");
        char want_cached[64];
        snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%u", want_pos);
        CHECK(r2.find(want_cached) != std::string::npos, "stop turn 2 must reuse full pre-stop prefix");
    }

    /* Partial-token stop ("the" merged into token 301, stop=["he"]) must NOT rewind past split token. */
    {
        ergo_token_buffer the_tb = { nullptr, 0u, 0u };
        CHECK(hy41_tokenizer_encode(tok, "the", 3u, &the_tb, err, sizeof err), err);
        CHECK(the_tb.count == 1u && the_tb.ids[0] == 301u, "expected merged 'the' -> 301");
        const uint32_t tok_the = the_tb.ids[0];
        ergo_token_buffer_free(&the_tb);

        reset_server(st, w, true);
        w.reply_tokens = { seq[0], tok_the, seq[1], seq[2], HY41_TOKEN_END };
        const std::string req1 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stop\":[\"he\"],\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"split\"}]}";
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "split-token stop must succeed");
        CHECK(w.rewind_calls == 0u, "split-token stop must keep replay fallback and skip rewind");
        CHECK(st.slots[0].tokens.size() == w.slot_pos[0], "slot.tokens must stay synced with live worker pos");
    }

    /* Fail-closed rewind refusal must leave slot.tokens synced with live worker pos. */
    {
        reset_server(st, w, true);
        w.fail_rewind = true;
        w.reply_tokens = seq;
        const std::string req1 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stop\":[\"3\"],\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"refuse\"}]}";
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "refused rewind must still return 200 OK");
        CHECK(w.rewind_calls >= 1u, "rewind should be attempted");
        CHECK(st.slots[0].tokens.size() == w.slot_pos[0], "refused rewind must preserve slot.tokens == seq_pos");
    }

    /* Aligned 4-token group fallback: when unaligned target_pos is refused (overwritten tk_ring),
     * server falls back to target_pos & ~3u and preserves almost the entire cached prefix! */
    {
        reset_server(st, w, true);
        w.fail_unaligned_rewind = true;
        w.reply_tokens = seq;
        const std::string req1 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stop\":[\"3\"],\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"}]}";
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "aligned fallback turn 1 must return 200 OK");
        const uint32_t p1 = w.last_prefill_new_tokens;
        const uint32_t unaligned = p1 + 4u; /* 58 + 4 = 62 (62 & 3 == 2) */
        const uint32_t aligned   = unaligned & ~3u; /* 60 */
        CHECK((unaligned & 3u) != 0u, "test prompt must produce unaligned target_pos");
        CHECK(w.rewind_calls == 2u, "must attempt exact rewind then 4-aligned fallback");
        CHECK(w.slot_pos[0] == aligned && st.slots[0].tokens.size() == aligned,
              "slot must fall back cleanly to complete 4-token group boundary");

        w.reply_cursor = 0u;
        w.reply_tokens = { seq[0], HY41_TOKEN_END };
        const std::string req2 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"},"
            "{\"role\":\"assistant\",\"content\":\"1,2,\"},"
            "{\"role\":\"user\",\"content\":\"first?\"}]}";
        const std::string r2 = post_chat(st, req2);
        CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "aligned fallback turn 2 must return 200 OK");
        char want_cached[64];
        snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%u", aligned);
        CHECK(r2.find(want_cached) != std::string::npos, "turn 2 must reuse 4-aligned prefix");
    }
    return 0;
}

int main(void)
{
    char err[256];
    hy41_tokenizer *tok = nullptr;
    CHECK(hy41_tokenizer_create_test(&tok, err, sizeof err), err);

    /* Encode deterministic ASCII letters via the test tokenizer so multi-turn roundtrip is exact. */
    ergo_token_buffer tb = { nullptr, 0u, 0u };
    const char *letters = "abcdefghijklmnopqr";
    CHECK(hy41_tokenizer_encode(tok, letters, strlen(letters), &tb, err, sizeof err), err);
    CHECK(tb.count >= 18u, "expected >= 18 byte tokens from test tokenizer");
    std::vector<uint32_t> tok_seq(tb.ids, tb.ids + tb.count);
    ergo_token_buffer_free(&tb);

    if (test_decode_failure_paths(tok, tok_seq[0]) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_dfly_budget_and_prefix_reuse(tok, tok_seq) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_eot_stop_and_prefix_reuse(tok, tok_seq[0], tok_seq[1]) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_sampling_and_sse_faults(tok, tok_seq[0], tok_seq[1], tok_seq[2]) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_custom_stop_rewind(tok) != 0) { hy41_tokenizer_destroy(tok); return 1; }

    hy41_tokenizer_destroy(tok);
    printf("test_hy41_server: OK\n");
    return 0;
}

#include "ergo_openai.h"
#include "nc5f_spec_sample.h"

#include <stdio.h>

/* Test-only fault injection hooks for sampling & SSE serialization error paths. */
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
        if (error && error_size) {
            snprintf(error, error_size, "injected SSE frame build failure #%d", g_sse_call_count);
        }
        return false;
    }
    return ergo_openai_build_sse_chunk(completion_id, created, model, system_fingerprint, include_role,
                                       reasoning_delta, reasoning_delta_len, content_delta, content_delta_len,
                                       finish_reason, include_usage, prompt_tokens, cached_tokens,
                                       completion_tokens, out_frame, out_len, error, error_size);
}

#define nc5f_sparse_dist_from_dense test_sparse_dist_from_dense
#define ergo_openai_build_sse_chunk test_build_sse_chunk

#define LING33_SERVER_TESTING 1
#include "tools/ling33_server.cu"

#undef nc5f_sparse_dist_from_dense
#undef ergo_openai_build_sse_chunk

#include <cmath>
#include <limits>
#include <thread>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

struct ling33_session_snapshot {
    uint32_t              seq_pos = 0u;
    size_t                bytes   = 0u;
    std::vector<uint32_t> saved_tokens;
};

struct ling33_worker {
    uint32_t              max_context      = 4096u;
    uint32_t              slots_per_layer  = 80u;
    uint32_t              seq_pos          = 0u;
    bool                  dspark_enabled   = true;
    bool                  dspark_is_mxfp4  = true;
    bool                  using_io_uring   = true;
    bool                  needs_recovery   = false;
    std::vector<uint32_t> committed_tokens;

    /* Scripted outputs & fault knobs */
    std::vector<uint32_t> reply_tokens;
    size_t                reply_cursor       = 0u;
    uint32_t              dspark_chunk_size  = 3u; /* tokens per spec_step (1..6) */
    bool                  fail_prefill       = false;
    bool                  fail_base_decode   = false;
    bool                  fail_spec_decode   = false;
    bool                  nan_logits         = false;
    bool                  fail_import        = false;
    size_t                mock_snap_bytes    = 64u * 1024u * 1024u;

    /* Telemetry counters */
    uint32_t              reset_calls        = 0u;
    uint32_t              forward_calls      = 0u;
    uint32_t              spec_calls         = 0u;
    uint32_t              export_calls       = 0u;
    uint32_t              import_calls       = 0u;
    uint32_t              snaps_live         = 0u;
    bool                  last_spec_sampled  = false;
    float                 last_spec_temp     = 0.0f;
    uint32_t              last_spec_topk     = 0u;
    float                 last_spec_topp     = 0.0f;
    std::vector<uint32_t> seen_prefill_chunks;
};

static uint32_t mock_next_reply(ling33_worker *w)
{
    if (w->reply_cursor < w->reply_tokens.size()) {
        return w->reply_tokens[w->reply_cursor++];
    }
    return LING33_TOKEN_EOS;
}

static void fill_peaked_logits(float *logits, uint32_t winner, bool make_nan)
{
    if (make_nan) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (uint32_t i = 0u; i < LING33_VOCAB_SIZE; ++i) logits[i] = qnan;
        return;
    }
    for (uint32_t i = 0u; i < LING33_VOCAB_SIZE; ++i) logits[i] = -20.0f;
    logits[winner % LING33_VOCAB_SIZE] = 20.0f;
}

extern "C" {

void ling33_worker_config_defaults(ling33_worker_config *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    cfg->max_context       = 131072u;
    cfg->slots_per_layer   = 80u;
    cfg->prefill_chunk     = 512u;
    cfg->cache_half_life   = 32u;
    cfg->cache_prefill_pow = 1u;
    cfg->disk_embed        = true;
    cfg->use_direct_io     = true;
}

bool ling33_worker_reset_state(ling33_worker *w, char *error, size_t error_size)
{
    (void)error;
    (void)error_size;
    if (!w) return false;
    w->seq_pos = 0u;
    w->committed_tokens.clear();
    w->needs_recovery = false;
    w->reset_calls++;
    return true;
}

bool ling33_worker_forward(ling33_worker  *w,
                           const uint32_t *token_ids,
                           uint32_t        T,
                           bool            is_prefill,
                           float          *out_logits_opt,
                           float          *out_hidden_opt,
                           char           *error,
                           size_t          error_size)
{
    (void)out_hidden_opt;
    if (!w || !token_ids || T == 0u) return false;
    w->forward_calls++;
    if (is_prefill) {
        w->seen_prefill_chunks.push_back(T);
        if (w->fail_prefill) {
            w->needs_recovery = true;
            if (error && error_size) snprintf(error, error_size, "mock prefill error");
            return false;
        }
    } else if (w->fail_base_decode) {
        w->needs_recovery = true;
        if (error && error_size) snprintf(error, error_size, "mock base decode error");
        return false;
    }
    if (w->seq_pos + T > w->max_context) {
        if (error && error_size) snprintf(error, error_size, "mock context overflow");
        return false;
    }
    w->committed_tokens.insert(w->committed_tokens.end(), token_ids, token_ids + T);
    w->seq_pos += T;
    if (out_logits_opt) {
        const uint32_t tok = mock_next_reply(w);
        fill_peaked_logits(out_logits_opt, tok, w->nan_logits);
    }
    return true;
}

bool ling33_worker_spec_step_ex(ling33_worker                   *w,
                                uint32_t                         anchor_tok,
                                uint32_t                         max_new_tokens,
                                const ling33_spec_sample_params *sample_opt,
                                uint32_t                        *out_emitted_tokens,
                                uint32_t                        *out_n_emitted,
                                uint32_t                        *out_n_drafted,
                                uint32_t                        *out_n_accepted,
                                char                            *error,
                                size_t                           error_size)
{
    if (!w || !out_emitted_tokens || !out_n_emitted || max_new_tokens == 0u) return false;
    w->spec_calls++;
    w->last_spec_sampled = (sample_opt != nullptr && sample_opt->temperature > 0.0f);
    w->last_spec_temp    = sample_opt ? sample_opt->temperature : 0.0f;
    w->last_spec_topk    = sample_opt ? sample_opt->top_k : 0u;
    w->last_spec_topp    = sample_opt ? sample_opt->top_p : 0.0f;

    if (w->fail_spec_decode) {
        w->needs_recovery = true;
        if (error && error_size) snprintf(error, error_size, "mock dspark failure");
        return false;
    }
    const uint32_t avail_ctx = (w->max_context > w->seq_pos) ? (w->max_context - w->seq_pos) : 0u;
    if (avail_ctx == 0u) return false;
    uint32_t want = w->dspark_chunk_size;
    if (want < 1u) want = 1u;
    if (want > LING33_DSPARK_BLOCK_SIZE + 1u) want = LING33_DSPARK_BLOCK_SIZE + 1u;
    if (want > max_new_tokens) want = max_new_tokens;
    if (want > avail_ctx) want = avail_ctx;

    uint32_t emitted = 0u;
    for (uint32_t i = 0u; i < want; ++i) {
        const uint32_t t = mock_next_reply(w);
        out_emitted_tokens[emitted++] = t;
        if (ling33_token_is_stop(t)) break;
    }
    const uint32_t n_acc = emitted - 1u;
    w->committed_tokens.push_back(anchor_tok);
    for (uint32_t i = 0u; i < n_acc; ++i) w->committed_tokens.push_back(out_emitted_tokens[i]);
    w->seq_pos += emitted;

    *out_n_emitted = emitted;
    if (out_n_drafted)  *out_n_drafted  = want - 1u;
    if (out_n_accepted) *out_n_accepted = n_acc;
    return true;
}

size_t ling33_worker_estimate_session_bytes(uint32_t seq_pos, bool with_dspark)
{
    (void)seq_pos;
    (void)with_dspark;
    return 64u * 1024u * 1024u;
}

size_t ling33_session_snapshot_bytes(const ling33_session_snapshot *snap)
{
    return snap ? snap->bytes : 0u;
}

uint32_t ling33_session_snapshot_seq_pos(const ling33_session_snapshot *snap)
{
    return snap ? snap->seq_pos : 0u;
}

bool ling33_worker_export_session(const ling33_worker      *w,
                                  ling33_session_snapshot **out,
                                  char                     *error,
                                  size_t                    error_size)
{
    if (!w || !out || w->needs_recovery) {
        if (error && error_size) snprintf(error, error_size, "mock export refused");
        return false;
    }
    auto *mw = const_cast<ling33_worker *>(w);
    mw->export_calls++;
    ling33_session_snapshot *snap = new ling33_session_snapshot();
    snap->seq_pos      = w->seq_pos;
    snap->bytes        = w->mock_snap_bytes;
    snap->saved_tokens = w->committed_tokens;
    mw->snaps_live++;
    *out = snap;
    return true;
}

bool ling33_worker_import_session(ling33_worker                 *w,
                                  const ling33_session_snapshot *snap,
                                  char                          *error,
                                  size_t                         error_size)
{
    if (!w || !snap) return false;
    w->import_calls++;
    if (w->fail_import) {
        if (error && error_size) snprintf(error, error_size, "mock import failure");
        return false;
    }
    w->seq_pos          = snap->seq_pos;
    w->committed_tokens = snap->saved_tokens;
    w->needs_recovery   = false;
    return true;
}

void ling33_session_snapshot_destroy(ling33_session_snapshot *snap)
{
    delete snap;
}

void ling33_worker_get_stats(const ling33_worker *w, ling33_worker_stats *out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!w) return;
    out->seq_pos          = w->seq_pos;
    out->slots_per_layer  = w->slots_per_layer;
    out->dspark_enabled   = w->dspark_enabled;
    out->dspark_is_mxfp4  = w->dspark_is_mxfp4;
    out->using_io_uring   = w->using_io_uring;
    out->needs_recovery   = w->needs_recovery;
    out->cache_hits       = 90u;
    out->cache_misses     = 10u;
    out->decode_hits      = 80u;
    out->decode_misses    = 20u;
    out->dspark_drafted   = 10u;
    out->dspark_accepted  = 7u;
}

} /* extern "C" */

static std::string send_raw_http(server_state &st, const std::string &raw_req)
{
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return "";
    std::thread server_thr([&]() {
        dispatch_http_connection(sv[0], st);
        close(sv[0]);
    });
    size_t off = 0u;
    while (off < raw_req.size()) {
        ssize_t n = send(sv[1], raw_req.data() + off, raw_req.size() - off, MSG_NOSIGNAL);
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
    /* Half-close write side to confirm server never falsely treats SHUT_WR as dead peer! */
    shutdown(sv[1], SHUT_WR);
    std::string resp;
    char buf[4096];
    for (;;) {
        ssize_t n = recv(sv[1], buf, sizeof buf, 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    close(sv[1]);
    server_thr.join();
    return resp;
}

static std::string make_post(const std::string &path, const std::string &body, const std::string &auth = "")
{
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n";
    if (!auth.empty()) req += "Authorization: " + auth + "\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    return req;
}

static std::string make_get(const std::string &path, const std::string &auth = "")
{
    std::string req = "GET " + path + " HTTP/1.1\r\nHost: localhost\r\n";
    if (!auth.empty()) req += "Authorization: " + auth + "\r\n";
    req += "\r\n";
    return req;
}

static std::vector<uint32_t> encode_bytes(const char *s)
{
    std::vector<uint32_t> v;
    for (size_t i = 0u; s[i]; ++i) v.push_back(static_cast<uint8_t>(s[i]));
    return v;
}

static void init_test_server(server_state &st, ling33_worker &w, ling33_tokenizer *tok)
{
    st = server_state{};
    st.worker                   = &w;
    st.tok                      = tok;
    st.model_id                 = "ling-3.3-flash-mxfp4";
    st.variant                  = "mxfp4";
    st.fingerprint              = "moonshine-ling33-mxfp4";
    st.max_context              = w.max_context;
    st.prefill_chunk            = 512u;
    st.default_max_tokens       = 128u;
    st.dspark_enabled           = w.dspark_enabled;
    st.default_thinking         = true;
    st.session_slots_max        = 4u;
    st.session_ram_budget_bytes = UINT64_C(256) * 1024u * 1024u;
    st.logits_buf.resize(LING33_VOCAB_SIZE);
}

static int test_cli_validation()
{
    ling33_server_cli_config cfg;
    char err[256] = "";

    /* Valid minimal args */
    {
        char *argv[] = { (char *)"ling33_server", (char *)"--bundle", (char *)"/tmp/b" };
        CHECK(parse_cli_args(3, argv, cfg, err, sizeof err), "valid minimal CLI");
        CHECK(std::strcmp(cfg.host, "127.0.0.1") == 0, "default host is loopback");
        CHECK(cfg.port == 8134u, "default port is 8134");
        CHECK(cfg.worker_cfg.disk_embed == true, "disk_embed default true");
        CHECK(cfg.session_slots == 4u && cfg.session_ram_mib == 2048u, "default session cache");
    }
    /* Full valid args */
    {
        char *argv[] = {
            (char *)"ling33_server", (char *)"--bundle", (char *)"/b",
            (char *)"--dspark", (char *)"/d.ling33", (char *)"--dspark-pmin", (char *)"0.25",
            (char *)"--host", (char *)"0.0.0.0", (char *)"--port", (char *)"9000",
            (char *)"--api-key", (char *)"sec", (char *)"--model-id", (char *)"my-ling",
            (char *)"--slots", (char *)"136", (char *)"--ctx", (char *)"262144",
            (char *)"--chunk", (char *)"1024", (char *)"--half-life", (char *)"64",
            (char *)"--prefill-pow", (char *)"3", (char *)"--max-layers", (char *)"8",
            (char *)"--max-tokens", (char *)"2048", (char *)"--session-slots", (char *)"8",
            (char *)"--session-ram-mib", (char *)"4096", (char *)"--resident-embed",
            (char *)"--no-direct-io", (char *)"--no-prefix-reuse", (char *)"--no-think-default"
        };
        CHECK(parse_cli_args(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv, cfg, err, sizeof err), "valid full CLI");
        CHECK(cfg.port == 9000u && cfg.worker_cfg.slots_per_layer == 136u && cfg.worker_cfg.prefill_chunk == 1024u, "parsed numeric flags");
        CHECK(!cfg.worker_cfg.disk_embed && !cfg.worker_cfg.use_direct_io && !cfg.reuse_prefix && !cfg.default_thinking, "parsed bool flags");
    }
    /* Help flag */
    {
        char *argv[] = { (char *)"ling33_server", (char *)"--help" };
        CHECK(parse_cli_args(2, argv, cfg, err, sizeof err) && cfg.show_help, "--help ok");
    }
    /* Invalid cases */
    const char *bad_cases[][4] = {
        { "ling33_server", nullptr, nullptr, nullptr },
        { "ling33_server", "--bundle", "/b", "--unknown" },
        { "ling33_server", "--bundle", "/b", "--port" },
    };
    for (size_t i = 0u; i < 3u; ++i) {
        int ac = 0;
        char *av[4] = {};
        while (ac < 4 && bad_cases[i][ac]) { av[ac] = const_cast<char *>(bad_cases[i][ac]); ++ac; }
        CHECK(!parse_cli_args(ac, av, cfg, err, sizeof err), "bad CLI rejected");
    }
    const char *bad_pairs[][2] = {
        { "--port", "0" }, { "--port", "65536" }, { "--port", "80a" },
        { "--slots", "0" }, { "--slots", "513" },
        { "--ctx", "0" }, { "--ctx", "1048577" },
        { "--chunk", "0" }, { "--chunk", "1025" },
        { "--dspark-pmin", "-0.1" }, { "--dspark-pmin", "1.1" }, { "--dspark-pmin", "nan" },
        { "--session-slots", "33" }, { "--session-ram-mib", "65537" },
        { "--max-layers", "73" }, { "--prefill-pow", "9" }, { "--max-tokens", "0" }
    };
    for (const auto &bp : bad_pairs) {
        char *av[] = { (char *)"ling33_server", (char *)"--bundle", (char *)"/b",
                       const_cast<char *>(bp[0]), const_cast<char *>(bp[1]) };
        CHECK(!parse_cli_args(5, av, cfg, err, sizeof err), "out-of-range CLI flag rejected");
    }
    return 0;
}

static int test_http_framing_and_auth(ling33_tokenizer *tok)
{
    ling33_worker w;
    server_state st;
    init_test_server(st, w, tok);
    st.api_key = "top-secret-key-42";

    /* OPTIONS & /health stay open without auth */
    std::string r = send_raw_http(st, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(r.find("204 No Content") != std::string::npos, "OPTIONS returns 204");

    r = send_raw_http(st, make_get("/health"));
    CHECK(r.find("200 OK") != std::string::npos, "/health open without auth");
    CHECK(r.find("\"variant\":\"mxfp4\"") != std::string::npos, "/health reports variant");
    CHECK(r.find("\"dspark\":true") != std::string::npos, "/health reports dspark");
    CHECK(r.find("\"using_io_uring\":true") != std::string::npos, "/health reports io_uring");

    /* /v1/models requires valid Bearer auth */
    r = send_raw_http(st, make_get("/v1/models"));
    CHECK(r.find("401 Unauthorized") != std::string::npos && r.find("WWW-Authenticate: Bearer") != std::string::npos,
          "missing key -> 401");
    r = send_raw_http(st, make_get("/v1/models", "Bearer wrong-key"));
    CHECK(r.find("401 Unauthorized") != std::string::npos, "wrong key -> 401");
    r = send_raw_http(st, make_get("/v1/models", "Basic top-secret-key-42"));
    CHECK(r.find("401 Unauthorized") != std::string::npos, "wrong scheme -> 401");
    r = send_raw_http(st, make_get("/v1/models", "Bearer top-secret-key-42"));
    CHECK(r.find("200 OK") != std::string::npos && r.find("\"id\":\"ling-3.3-flash-mxfp4\"") != std::string::npos,
          "valid Bearer key -> 200");

    /* 404, 501 chunked, 400 malformed/duplicate Content-Length, 413 oversized body, 431 oversized header */
    r = send_raw_http(st, make_get("/v1/unknown", "Bearer top-secret-key-42"));
    CHECK(r.find("404 Not Found") != std::string::npos, "unknown path -> 404");

    r = send_raw_http(st, "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    CHECK(r.find("501 Not Implemented") != std::string::npos, "chunked -> 501");

    r = send_raw_http(st, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 12xyz\r\n\r\n{}");
    CHECK(r.find("400 Bad Request") != std::string::npos, "malformed Content-Length -> 400");

    r = send_raw_http(st, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}");
    CHECK(r.find("400 Bad Request") != std::string::npos, "conflicting Content-Length -> 400");

    r = send_raw_http(st, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 20000000\r\n\r\n");
    CHECK(r.find("413 Payload Too Large") != std::string::npos, "oversized Content-Length -> 413");

    std::string huge_hdr = "GET /health HTTP/1.1\r\nX-Pad: ";
    huge_hdr.append(70000u, 'a');
    huge_hdr += "\r\n\r\n";
    r = send_raw_http(st, huge_hdr);
    CHECK(r.find("431 Request Header Fields Too Large") != std::string::npos, "oversized header -> 431");

    destroy_all_parked_sessions(st);
    return 0;
}

static int test_request_validation_and_multimodal(ling33_tokenizer *tok)
{
    ling33_worker w;
    server_state st;
    init_test_server(st, w, tok);

    /* Malformed JSON */
    std::string r = send_raw_http(st, make_post("/v1/chat/completions", "{bad"));
    CHECK(r.find("400 Bad Request") != std::string::npos, "bad JSON -> 400");

    /* Fail-closed multimodal image_url & video_url */
    const std::string img_body =
        "{\"messages\":[{\"role\":\"user\",\"content\":["
        "{\"type\":\"text\",\"text\":\"describe\"},"
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}]}";
    r = send_raw_http(st, make_post("/v1/chat/completions", img_body));
    CHECK(r.find("400 Bad Request") != std::string::npos && r.find("vision_not_enabled") != std::string::npos,
          "image_url fails closed");

    const std::string vid_body =
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"x\"}}]}]}";
    r = send_raw_http(st, make_post("/v1/chat/completions", vid_body));
    CHECK(r.find("400 Bad Request") != std::string::npos && r.find("vision_not_enabled") != std::string::npos,
          "video_url fails closed");

    /* Text-only content parts array + omitted model -> uses st.model_id, NOT Amazon-FMR/Ergo */
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'O', 'K', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    const std::string txt_parts =
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Hi\"}]}]}";
    r = send_raw_http(st, make_post("/v1/chat/completions", txt_parts));
    CHECK(r.find("200 OK") != std::string::npos, "text-only parts array -> 200");
    CHECK(r.find("\"model\":\"ling-3.3-flash-mxfp4\"") != std::string::npos, "omitted model uses server model_id");
    CHECK(r.find("\"content\":\"OK\"") != std::string::npos, "answer parsed");

    /* --no-think-default: omitted enable_thinking starts in ANSWER; explicit enable_thinking:true overrides to THINK */
    st.default_thinking = false;
    w.reply_tokens = { 'N', 'o', 'T', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
                                    "{\"messages\":[{\"role\":\"user\",\"content\":\"Fast\"}]}"));
    CHECK(r.find("\"content\":\"NoT\"") != std::string::npos && r.find("reasoning_content") == std::string::npos,
          "--no-think-default skips THINK");

    w.reply_tokens = { 'R', LING33_TOKEN_THINK_CLOSE, 'A', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
                                    "{\"enable_thinking\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Think\"}]}"));
    CHECK(r.find("\"reasoning_content\":\"R\"") != std::string::npos && r.find("\"content\":\"A\"") != std::string::npos,
          "explicit enable_thinking overrides --no-think-default");

    destroy_all_parked_sessions(st);
    return 0;
}

static int test_streaming_tools_paired1024_and_stops(ling33_tokenizer *tok)
{
    ling33_worker w;
    w.max_context = 4096u;
    server_state st;
    init_test_server(st, w, tok);

    /* 1. Paired-1024 prefill split parity (prompt ~1636 in (1536, 2048) -> chunks 1024, 512, remainder) + SSE keepalives */
    st.prefill_chunk = 1024u;
    std::string long_user(1000u, 'a');
    w.reply_tokens = {
        't', 'h', LING33_TOKEN_THINK_CLOSE, 'h', 'i',
        LING33_TOKEN_TOOLCALL_OPEN, 'f', 'n', '\n',
        LING33_TOKEN_ARGKEY_OPEN, 'k', LING33_TOKEN_ARGKEY_CLOSE, '\n',
        LING33_TOKEN_ARGVAL_OPEN, '7', LING33_TOKEN_ARGVAL_CLOSE, '\n',
        LING33_TOKEN_TOOLCALL_CLOSE, LING33_TOKEN_EOS
    };
    w.reply_cursor = 0u;
    w.seen_prefill_chunks.clear();
    const std::string body =
        "{\"stream\":true,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\",\"parameters\":{}}}],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"" + long_user + "\"}]}";
    std::string r = send_raw_http(st, make_post("/v1/chat/completions", body));
    CHECK(r.find("HTTP/1.1 200 OK") != std::string::npos && r.find("text/event-stream") != std::string::npos,
          "SSE headers sent");
    CHECK(w.seen_prefill_chunks.size() == 3u &&
          w.seen_prefill_chunks[0] == 1024u &&
          w.seen_prefill_chunks[1] == 512u &&
          w.seen_prefill_chunks[2] < 512u,
          "paired-1024 split preserved (1024 + 512 + rem)");
    CHECK(r.find(": keepalive\n\n") != std::string::npos, "SSE keepalive emitted between prefill chunks");
    CHECK(r.find("\"reasoning_content\":\"t") != std::string::npos, "SSE reasoning delta emitted");
    CHECK(r.find("\"content\":\"h") != std::string::npos, "SSE content delta emitted");
    CHECK(r.find("\"name\":\"fn\"") != std::string::npos && r.find("\\\"k\\\":7") != std::string::npos,
          "SSE tool_calls delta emitted");
    CHECK(r.find("\"finish_reason\":\"tool_calls\"") != std::string::npos, "SSE finish_reason=tool_calls");
    CHECK(r.find("data: [DONE]\n\n") != std::string::npos, "SSE terminated with [DONE]");
    CHECK(st.active_tokens.size() == w.seq_pos, "active_tokens matches seq_pos after SSE");

    /* 2. Custom stop_seq & max_tokens */
    w.reply_tokens = encode_bytes("helloSTOPworld");
    w.reply_tokens.insert(w.reply_tokens.begin(), LING33_TOKEN_THINK_CLOSE);
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
                                    "{\"stop\":[\"STOP\"],\"messages\":[{\"role\":\"user\",\"content\":\"s\"}]}"));
    CHECK(r.find("\"content\":\"hello\"") != std::string::npos && r.find("\"finish_reason\":\"stop\"") != std::string::npos,
          "custom stop sequence truncates cleanly");

    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'a', 'b', 'c', 'd', 'e', 'f' };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
                                    "{\"max_tokens\":3,\"messages\":[{\"role\":\"user\",\"content\":\"m\"}]}"));
    CHECK(r.find("\"content\":\"ab\"") != std::string::npos && r.find("\"finish_reason\":\"length\"") != std::string::npos,
          "max_tokens=3 caps output with finish_reason=length");

    /* 3. Schema-typed string tool arguments (JSON & SSE) + inline <think> history with preserve_thinking=false */
    {
        const std::vector<uint32_t> tc_reply = {
            LING33_TOKEN_THINK_CLOSE,
            LING33_TOKEN_TOOLCALL_OPEN, 'l', 'o', 'o', 'k', 'u', 'p', '\n',
            LING33_TOKEN_ARGKEY_OPEN, 'z', 'i', 'p', LING33_TOKEN_ARGKEY_CLOSE, '\n',
            LING33_TOKEN_ARGVAL_OPEN, '1', '0', '0', '0', '1', LING33_TOKEN_ARGVAL_CLOSE, '\n',
            LING33_TOKEN_ARGKEY_OPEN, 'f', 'l', 'a', 'g', LING33_TOKEN_ARGKEY_CLOSE, '\n',
            LING33_TOKEN_ARGVAL_OPEN, 'f', 'a', 'l', 's', 'e', LING33_TOKEN_ARGVAL_CLOSE, '\n',
            LING33_TOKEN_ARGKEY_OPEN, 'e', 'm', 'p', 't', 'y', LING33_TOKEN_ARGKEY_CLOSE, '\n',
            LING33_TOKEN_ARGVAL_OPEN, 'n', 'u', 'l', 'l', LING33_TOKEN_ARGVAL_CLOSE, '\n',
            LING33_TOKEN_ARGKEY_OPEN, 'a', 's', 't', 'r', LING33_TOKEN_ARGKEY_CLOSE, '\n',
            LING33_TOKEN_ARGVAL_OPEN, '[', '1', ',', '2', ']', LING33_TOKEN_ARGVAL_CLOSE, '\n',
            LING33_TOKEN_ARGKEY_OPEN, 'n', LING33_TOKEN_ARGKEY_CLOSE, '\n',
            LING33_TOKEN_ARGVAL_OPEN, '7', LING33_TOKEN_ARGVAL_CLOSE, '\n',
            LING33_TOKEN_ARGKEY_OPEN, 'n', 'u', 'm', 's', LING33_TOKEN_ARGKEY_CLOSE, '\n',
            LING33_TOKEN_ARGVAL_OPEN, '[', '1', ',', '2', ']', LING33_TOKEN_ARGVAL_CLOSE, '\n',
            LING33_TOKEN_TOOLCALL_CLOSE, LING33_TOKEN_EOS
        };
        const std::string tool_schema =
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{"
            "\"zip\":{\"type\":[\"string\",\"null\"]},\"flag\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"null\"}]},"
            "\"empty\":{\"type\":\"string\"},\"astr\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"},\"nums\":{\"type\":\"array\"}}}}}],";
        for (int stream_mode = 0; stream_mode <= 1; ++stream_mode) {
            w.reply_tokens = tc_reply;
            w.reply_cursor = 0u;
            const std::string req_b = std::string("{") + (stream_mode ? "\"stream\":true," : "") + tool_schema +
                "\"messages\":[{\"role\":\"user\",\"content\":\"lookup\"}]}";
            r = send_raw_http(st, make_post("/v1/chat/completions", req_b));
            CHECK(r.find("200 OK") != std::string::npos, "schema tool call 200");
            const std::string expected_id = "\"id\":\"call_chatcmpl-ling33-" + std::to_string(st.req_counter) + "_0\"";
            CHECK(r.find(expected_id) != std::string::npos, "tool_call id is completion-scoped and unique per turn");
            CHECK(r.find("\\\"zip\\\":\\\"10001\\\"") != std::string::npos, "zip stays JSON string");
            CHECK(r.find("\\\"flag\\\":\\\"false\\\"") != std::string::npos, "flag stays JSON string");
            CHECK(r.find("\\\"empty\\\":\\\"null\\\"") != std::string::npos, "null-text stays JSON string");
            CHECK(r.find("\\\"astr\\\":\\\"[1,2]\\\"") != std::string::npos, "array-text stays JSON string");
            CHECK(r.find("\\\"n\\\":7") != std::string::npos, "integer n stays JSON number");
            CHECK(r.find("\\\"nums\\\":[1,2]") != std::string::npos, "array nums stays JSON array");
        }

        /* Invalid / non-object historical tool arguments must return HTTP 400 and never invoke the worker */
        const char *bad_hist_args[] = { "\"[1,2]\"", "\"{\\\"a\\\":\"", "3" };
        const uint32_t fwd_before = w.forward_calls;
        for (const char *ba : bad_hist_args) {
            const std::string bad_req =
                std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"q\"},"
                            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
                            "\"function\":{\"name\":\"lookup\",\"arguments\":") + ba +
                "}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"ok\"}]}";
            r = send_raw_http(st, make_post("/v1/chat/completions", bad_req));
            CHECK(r.find("400 Bad Request") != std::string::npos && r.find("template_error") != std::string::npos,
                  "invalid historical tool arguments rejected with 400");
        }
        CHECK(w.forward_calls == fwd_before, "rejected bad tool history never called worker");

        /* Inline <think>...</think> in historical assistant message must be stripped when preserve_thinking=false */
        w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'O', 'K', LING33_TOKEN_EOS };
        w.reply_cursor = 0u;
        r = send_raw_http(st, make_post("/v1/chat/completions",
            "{\"preserve_thinking\":false,\"messages\":["
            "{\"role\":\"user\",\"content\":\"Q1\"},"
            "{\"role\":\"assistant\",\"content\":\"<think>SECRET_PLAN</think>A1\"},"
            "{\"role\":\"user\",\"content\":\"Q2\"}]}"));
        CHECK(r.find("200 OK") != std::string::npos, "inline preserve_thinking=false -> 200");
        char *fed_txt = nullptr;
        size_t fed_len = 0u;
        CHECK(ling33_tokenizer_decode(tok, w.committed_tokens.data(), w.committed_tokens.size(), false, &fed_txt, &fed_len),
              "decode fed prompt");
        const bool leaked  = (std::strstr(fed_txt, "SECRET_PLAN") != nullptr);
        const bool kept_a1 = (std::strstr(fed_txt, "A1") != nullptr);
        std::free(fed_txt);
        CHECK(!leaked && kept_a1, "inline thinking stripped from prompt when preserve_thinking=false");
    }

    destroy_all_parked_sessions(st);
    return 0;
}

static int test_session_prefix_and_ram_lru(ling33_tokenizer *tok)
{
    ling33_worker w;
    server_state st;
    init_test_server(st, w, tok);
    st.session_slots_max        = 2u;
    st.session_ram_budget_bytes = UINT64_C(128) * 1024u * 1024u; /* fits 2 x 64 MiB mock snapshots */

    /* Turn 1 of Session A */
    w.reply_tokens = { 'p', LING33_TOKEN_THINK_CLOSE, '4', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    std::string r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"SessionA: 2+2?\"}]}"));
    CHECK(r.find("\"cached_tokens\":0") != std::string::npos, "Turn 1 cold prefill");
    const size_t a_t1_len = st.active_tokens.size();
    CHECK(a_t1_len == w.seq_pos && a_t1_len > 10u, "Session A active_tokens matches seq_pos");

    /* Turn 2 of Session A -> hot GPU exact prefix hit! */
    w.reply_tokens = { 'q', LING33_TOKEN_THINK_CLOSE, '8', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"SessionA: 2+2?\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\"p\",\"content\":\"4\"},"
        "{\"role\":\"user\",\"content\":\"Times 2?\"}]}"));
    CHECK(st.prefix_gpu_hits == 1u && w.export_calls == 0u && w.import_calls == 0u, "Turn 2 hit hot GPU slot");
    CHECK(r.find("\"cached_tokens\":" + std::to_string(a_t1_len)) != std::string::npos, "exact Turn 1 prefix reused");
    const size_t a_t2_len = st.active_tokens.size();

    /* Switch to Session B -> parks Session A in host RAM */
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'B', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"SessionB: hello\"}]}"));
    CHECK(st.session_ram_parks == 1u && w.export_calls == 1u && st.parked.size() == 1u, "Session A parked in RAM");
    CHECK(r.find("\"cached_tokens\":0") != std::string::npos, "Session B cold");

    /* Return to Session A (Turn 3) -> parks Session B, imports Session A from RAM! */
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, '9', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"SessionA: 2+2?\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\"p\",\"content\":\"4\"},"
        "{\"role\":\"user\",\"content\":\"Times 2?\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\"q\",\"content\":\"8\"},"
        "{\"role\":\"user\",\"content\":\"Plus 1?\"}]}"));
    CHECK(st.session_ram_parks == 2u && st.session_ram_reloads == 1u && w.import_calls == 1u,
          "Session A restored from RAM and Session B parked");
    CHECK(r.find("\"cached_tokens\":" + std::to_string(a_t2_len)) != std::string::npos,
          "Session A Turn 2 full prefix restored from RAM");

    /* Session C & Session D force LRU eviction while keeping parked.size() <= session_slots_max (2) */
    for (const char *msg : { "SessionC", "SessionD" }) {
        w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'X', LING33_TOKEN_EOS };
        w.reply_cursor = 0u;
        r = send_raw_http(st, make_post("/v1/chat/completions",
            std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"") + msg + "\"}]}"));
        CHECK(r.find("200 OK") != std::string::npos, "Session C/D ok");
        CHECK(st.parked.size() <= st.session_slots_max, "LRU cap respected");
        CHECK(compute_parked_ram_bytes(st) <= st.session_ram_budget_bytes, "RAM budget respected");
    }

    /* Verify --no-prefix-reuse disables both hot GPU and RAM prefix reuse */
    {
        st.reuse_prefix = false;
        std::string hr = send_raw_http(st, make_get("/health"));
        CHECK(hr.find("\"prefix_reuse\":false") != std::string::npos, "/health reports prefix_reuse=false");

        const uint64_t gpu_hits_before = st.prefix_gpu_hits;
        const uint32_t exports_before  = w.export_calls;
        w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, '1', LING33_TOKEN_EOS };
        w.reply_cursor = 0u;
        r = send_raw_http(st, make_post("/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"ReplayTest\"}]}"));
        CHECK(r.find("\"cached_tokens\":0") != std::string::npos, "--no-prefix-reuse turn 1 cached=0");

        w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, '2', LING33_TOKEN_EOS };
        w.reply_cursor = 0u;
        r = send_raw_http(st, make_post("/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"ReplayTest\"},"
            "{\"role\":\"assistant\",\"content\":\"1\"},"
            "{\"role\":\"user\",\"content\":\"Again\"}]}"));
        CHECK(r.find("\"cached_tokens\":0") != std::string::npos, "--no-prefix-reuse turn 2 cached=0");
        CHECK(st.prefix_gpu_hits == gpu_hits_before && w.export_calls == exports_before,
              "--no-prefix-reuse skips GPU hits and RAM parking");
    }

    destroy_all_parked_sessions(st);
    return 0;
}

static int test_decode_modes_and_fault_recovery(ling33_tokenizer *tok)
{
    ling33_worker w;
    server_state st;
    init_test_server(st, w, tok);

    /* 1. Greedy DSpark vs Lossless T>0 Sampled DSpark */
    w.dspark_enabled = true;
    st.dspark_enabled = true;
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'G', 'R', 'D', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    std::string r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"g\"}]}"));
    CHECK(r.find("\"content\":\"GRD\"") != std::string::npos && !w.last_spec_sampled, "greedy DSpark");

    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'S', 'M', 'P', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"temperature\":0.8,\"top_p\":0.95,\"top_k\":20,\"seed\":42,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"s\"}]}"));
    CHECK(r.find("\"content\":\"SMP\"") != std::string::npos && w.last_spec_sampled &&
          std::fabs(w.last_spec_temp - 0.8f) < 1e-5f && w.last_spec_topk == 20u,
          "sampled T>0 DSpark forwards exact sampling params");

    /* 2. Base decode (dspark off) both greedy and T>0 */
    w.dspark_enabled = false;
    st.dspark_enabled = false;
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'B', 'A', 'S', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"temperature\":0.7,\"seed\":7,\"messages\":[{\"role\":\"user\",\"content\":\"b\"}]}"));
    CHECK(r.find("\"content\":\"BAS\"") != std::string::npos && st.active_tokens.size() == w.seq_pos,
          "base T>0 decode ok");

    /* 3. Fault injection: prefill_failed (non-stream + stream) -> auto-recovery! */
    auto verify_recovers = [&](const char *label) -> int {
        w.fail_prefill = w.fail_base_decode = w.fail_spec_decode = w.nan_logits = false;
        g_fail_dist_on = 0;
        g_fail_sse_on  = 0;
        CHECK(!w.needs_recovery, label);
        w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'O', 'K', LING33_TOKEN_EOS };
        w.reply_cursor = 0u;
        std::string okr = send_raw_http(st, make_post("/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"recover\"}]}"));
        CHECK(okr.find("200 OK") != std::string::npos && okr.find("\"content\":\"OK\"") != std::string::npos, label);
        return 0;
    };

    w.fail_prefill = true;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"fp1\"}]}"));
    CHECK(r.find("500 Internal Server Error") != std::string::npos && r.find("prefill_failed") != std::string::npos,
          "non-stream prefill_failed -> 500");
    if (verify_recovers("recover after non-stream prefill_failed")) return 1;

    w.fail_prefill = true;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"fp2\"}]}"));
    CHECK(r.find("prefill_failed") != std::string::npos && r.find("data: [DONE]\n\n") != std::string::npos,
          "stream prefill_failed -> SSE error + [DONE]");
    if (verify_recovers("recover after stream prefill_failed")) return 1;

    /* 4. Base decode_failed & DSpark decode_failed */
    w.fail_base_decode = true;
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'X', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"fd1\"}]}"));
    CHECK(r.find("500 Internal Server Error") != std::string::npos && r.find("decode_failed") != std::string::npos,
          "base decode_failed -> 500");
    if (verify_recovers("recover after base decode_failed")) return 1;

    w.dspark_enabled = true;
    st.dspark_enabled = true;
    w.fail_spec_decode = true;
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'X', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"fd2\"}]}"));
    CHECK(r.find("decode_failed") != std::string::npos && r.find("data: [DONE]\n\n") != std::string::npos,
          "dspark decode_failed -> SSE error + [DONE]");
    if (verify_recovers("recover after dspark decode_failed")) return 1;

    /* 5. NaN logits & sampling failure */
    w.nan_logits = true;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"nan\"}]}"));
    CHECK(r.find("500 Internal Server Error") != std::string::npos && r.find("sample_failed") != std::string::npos,
          "NaN logits -> sample_failed 500");
    if (verify_recovers("recover after NaN logits")) return 1;

    g_dist_call_count = 0;
    g_fail_dist_on    = 1;
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'X', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"temperature\":0.8,\"messages\":[{\"role\":\"user\",\"content\":\"distfail\"}]}"));
    CHECK(r.find("500 Internal Server Error") != std::string::npos && r.find("sample_failed") != std::string::npos,
          "injected dist failure -> sample_failed 500");
    if (verify_recovers("recover after dist failure")) return 1;

    /* 6. Injected SSE serialization failure (first chunk & final chunk) */
    g_sse_call_count = 0;
    g_fail_sse_on    = 1;
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'Z', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"sse1\"}]}"));
    CHECK(r.find("serialize_failed") != std::string::npos && r.find("data: [DONE]\n\n") != std::string::npos,
          "SSE first-chunk serialize_failed -> SSE error + [DONE]");
    if (verify_recovers("recover after SSE first-chunk failure")) return 1;

    /* Final SSE chunk failure (role=1, content=2, final=3) */
    g_sse_call_count = 0;
    g_fail_sse_on    = 3;
    w.reply_tokens = { LING33_TOKEN_THINK_CLOSE, 'Z', LING33_TOKEN_EOS };
    w.reply_cursor = 0u;
    r = send_raw_http(st, make_post("/v1/chat/completions",
        "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"sse3\"}]}"));
    CHECK(r.find("serialize_failed") != std::string::npos && r.find("data: [DONE]\n\n") != std::string::npos,
          "SSE final-chunk serialize_failed -> SSE error + [DONE]");
    if (verify_recovers("recover after SSE final-chunk failure")) return 1;

    /* 7. Client abrupt disconnect mid-prefill (close peer before response) */
    {
        st.prefill_chunk = 8u;
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        const std::string body =
            "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"0123456789abcdef0123456789abcdef\"}]}";
        const std::string req = make_post("/v1/chat/completions", body);
        (void)send(sv[1], req.data(), req.size(), MSG_NOSIGNAL);
        close(sv[1]); /* immediate full close so server hits EPIPE on SSE header/keepalive */
        dispatch_http_connection(sv[0], st);
        close(sv[0]);
        st.prefill_chunk = 512u;
        if (verify_recovers("recover after abrupt client disconnect")) return 1;
    }

    CHECK(st.requests_failed >= 7u, "failed requests counted in telemetry");
    destroy_all_parked_sessions(st);
    return 0;
}

int main()
{
    char err[256] = "";
    ling33_tokenizer *tok = nullptr;
    CHECK(ling33_tokenizer_create_test(&tok, err, sizeof err), "create test tokenizer");

    if (test_cli_validation() != 0) return 1;
    if (test_http_framing_and_auth(tok) != 0) return 1;
    if (test_request_validation_and_multimodal(tok) != 0) return 1;
    if (test_streaming_tools_paired1024_and_stops(tok) != 0) return 1;
    if (test_session_prefix_and_ram_lru(tok) != 0) return 1;
    if (test_decode_modes_and_fault_recovery(tok) != 0) return 1;

    ling33_tokenizer_destroy(tok);
    puts("test_ling33_server: ALL PASSED (CLI, HTTP, Bearer auth, multimodal fail-closed, paired-1024 SSE, tools, RAM LRU sessions, greedy+sampled DSpark, fault recovery)");
    return 0;
}

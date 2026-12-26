#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ergo_openai.h"
#include "hy41_architecture.h"
#include "hy41_tokenizer.h"
#include "hy41_worker.h"
#include "k3_json.h"
#include "nc5f_spec_sample.h"

#include <arpa/inet.h>
#include <errno.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

static volatile sig_atomic_t g_stop = 0;

static void handle_signal(int)
{
    g_stop = 1;
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static bool send_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static void send_http_json(int fd, int status, const char *status_text, const char *body, size_t body_len)
{
    char hdr[512];
    int n = snprintf(hdr, sizeof hdr,
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: application/json\r\n"
                     "Content-Length: %zu\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Connection: close\r\n\r\n",
                     status, status_text, body_len);
    if (n > 0) (void)send_all(fd, hdr, static_cast<size_t>(n));
    if (body && body_len > 0u) (void)send_all(fd, body, body_len);
}

static void send_http_error(int fd, int status, const char *status_text,
                            const char *type, const char *code, const char *msg)
{
    char *json = nullptr;
    size_t sz = 0u;
    if (ergo_openai_build_error_json(type, code, msg, &json, &sz)) {
        send_http_json(fd, status, status_text, json, sz);
        free(json);
    } else {
        const char *fallback = "{\"error\":{\"message\":\"internal error\"}}";
        send_http_json(fd, status, status_text, fallback, strlen(fallback));
    }
}

static bool send_sse_headers(int fd)
{
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, strlen(hdr));
}

struct http_request {
    char method[16];
    char path[256];
    std::vector<char> body;
};

static bool read_http_request(int fd, http_request &out, size_t max_body_bytes)
{
    std::vector<char> raw;
    raw.reserve(4096u);
    char tmp[4096];
    size_t hdr_end = 0u;
    size_t content_len = 0u;
    bool have_hdr = false;

    while (!have_hdr) {
        ssize_t n = recv(fd, tmp, sizeof tmp, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        raw.insert(raw.end(), tmp, tmp + n);
        if (raw.size() > 65536u && !have_hdr) return false;
        for (size_t i = 0u; i + 3u < raw.size(); ++i) {
            if (raw[i] == '\r' && raw[i + 1u] == '\n' && raw[i + 2u] == '\r' && raw[i + 3u] == '\n') {
                hdr_end = i + 4u;
                have_hdr = true;
                break;
            }
        }
    }

    /* Parse request line & Content-Length header. */
    std::string hdr_str(raw.data(), hdr_end);
    size_t sp1 = hdr_str.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? hdr_str.find(' ', sp1 + 1u) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    snprintf(out.method, sizeof out.method, "%.*s", static_cast<int>(sp1), hdr_str.c_str());
    snprintf(out.path, sizeof out.path, "%.*s", static_cast<int>(sp2 - sp1 - 1u), hdr_str.c_str() + sp1 + 1u);
    /* Strip query string if present. */
    char *q = strchr(out.path, '?');
    if (q) *q = '\0';

    size_t pos = 0u;
    while (pos < hdr_str.size()) {
        size_t eol = hdr_str.find("\r\n", pos);
        if (eol == std::string::npos) break;
        if (eol > pos) {
            const char *line = hdr_str.c_str() + pos;
            if (strncasecmp(line, "Content-Length:", 15u) == 0) {
                content_len = static_cast<size_t>(strtoull(line + 15u, nullptr, 10));
            }
        }
        pos = eol + 2u;
    }
    if (content_len > max_body_bytes) return false;

    out.body.clear();
    out.body.reserve(content_len + 1u);
    if (raw.size() > hdr_end) {
        size_t take = raw.size() - hdr_end;
        if (take > content_len) take = content_len;
        out.body.insert(out.body.end(), raw.data() + hdr_end, raw.data() + hdr_end + take);
    }
    while (out.body.size() < content_len) {
        size_t want = content_len - out.body.size();
        if (want > sizeof tmp) want = sizeof tmp;
        ssize_t n = recv(fd, tmp, want, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        out.body.insert(out.body.end(), tmp, tmp + n);
    }
    out.body.push_back('\0');
    return true;
}

static void extract_reasoning_effort(const char *json, size_t len, bool enable_thinking_fallback, const char **out_effort)
{
    *out_effort = enable_thinking_fallback ? "high" : "no_think";
    k3_json_document doc;
    char err[64];
    if (!k3_json_parse(&doc, json, len, err, sizeof err)) return;
    const int32_t re = k3_json_object_get(&doc, doc.root, "reasoning_effort");
    if (re >= 0 && doc.tokens[re].type == K3_JSON_STRING) {
        if (k3_json_string_equal(&doc, re, "no_think") || k3_json_string_equal(&doc, re, "none")) {
            *out_effort = "no_think";
        } else if (k3_json_string_equal(&doc, re, "high") || k3_json_string_equal(&doc, re, "medium") ||
                   k3_json_string_equal(&doc, re, "low")) {
            *out_effort = "high";
        }
    }
    k3_json_document_free(&doc);
}

struct server_state {
    hy41_worker         *worker;
    hy41_tokenizer      *tok;
    const char          *model_id;
    const char          *fingerprint;
    uint32_t             max_context;
    uint32_t             default_max_tokens;
    uint64_t             req_counter;
    std::vector<uint32_t> cached_tokens; /* exact prefix-reuse history for active KV state */
    std::vector<float>    logits_buf;
};

static uint32_t sample_next_token(const std::vector<float> &logits,
                                  uint32_t                  vocab,
                                  const ergo_openai_request &req,
                                  uint64_t                 *rng_state)
{
    nc5f_sparse_dist dist;
    memset(&dist, 0, sizeof dist);
    uint32_t tok_id = 0u;
    if (nc5f_sparse_dist_from_dense(logits.data(), vocab, req.temperature, req.top_k, req.top_p, &dist)) {
        tok_id = nc5f_sparse_dist_sample(&dist, rng_state, nullptr);
        nc5f_sparse_dist_free(&dist);
    }
    return tok_id;
}

static void handle_chat_completion(int cfd, server_state &st, const http_request &hreq)
{
    char err[256];
    ergo_openai_request req;
    memset(&req, 0, sizeof req);
    const size_t body_len = hreq.body.empty() ? 0u : (hreq.body.size() - 1u);
    if (!ergo_openai_parse_request(hreq.body.data(), body_len, st.default_max_tokens, st.max_context, &req, err, sizeof err)) {
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "bad_request", err);
        return;
    }

    const char *effort = "high";
    extract_reasoning_effort(hreq.body.data(), body_len, req.enable_thinking, &effort);

    hy41_chat_options copts;
    hy41_chat_options_init(&copts);
    copts.reasoning_effort = effort;
    copts.tools_json       = (req.tool_choice == ERGO_TOOL_CHOICE_NONE) ? nullptr : req.tools_json;

    ergo_token_buffer prompt_tb = { nullptr, 0u, 0u };
    if (!hy41_chat_render(st.tok, req.messages, req.message_count, &copts, &prompt_tb, err, sizeof err)) {
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "template_error", err);
        ergo_openai_request_free(&req);
        return;
    }
    if (prompt_tb.count == 0u || prompt_tb.count >= st.max_context) {
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "context_length_exceeded",
                        "prompt exceeds max_context");
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }

    uint32_t max_gen = req.max_tokens;
    const uint32_t avail = st.max_context - static_cast<uint32_t>(prompt_tb.count);
    if (max_gen > avail) max_gen = avail;
    if (max_gen == 0u) max_gen = 1u;

    /* Exact prefix KV reuse when the active worker state is a strict prefix of this prompt. */
    uint32_t cached_prefix = 0u;
    if (!st.cached_tokens.empty() && st.cached_tokens.size() < prompt_tb.count &&
        memcmp(st.cached_tokens.data(), prompt_tb.ids, st.cached_tokens.size() * sizeof(uint32_t)) == 0) {
        cached_prefix = static_cast<uint32_t>(st.cached_tokens.size());
    } else {
        hy41_worker_reset(st.worker);
        st.cached_tokens.clear();
    }

    const uint32_t new_prompt = static_cast<uint32_t>(prompt_tb.count) - cached_prefix;
    const bool greedy = (req.temperature <= 0.0f);
    uint64_t rng_state = req.has_seed ? req.seed : (static_cast<uint64_t>(time(nullptr)) ^ (++st.req_counter * UINT64_C(0x9E3779B97F4A7C15)));
    if (rng_state == 0u) rng_state = 1u;

    const uint64_t req_id_num = ++st.req_counter;
    char comp_id[64];
    snprintf(comp_id, sizeof comp_id, "chatcmpl-hy41-%" PRIu64, req_id_num);
    const time_t created = time(nullptr);
    const char *model_name = (req.model && req.model[0]) ? req.model : st.model_id;

    bool thinking_open = true;
    (void)hy41_chat_resolve_mode(&copts, &thinking_open, nullptr, nullptr, 0u);
    const bool allow_tools = (copts.tools_json != nullptr && req.tool_name_count > 0u);

    hy41_stream_parser sp;
    if (!hy41_stream_parser_init(&sp, st.tok, thinking_open, allow_tools,
                                 const_cast<const char *const *>(req.tool_names), req.tool_name_count,
                                 const_cast<const char *const *>(req.stop_seqs), req.stop_count,
                                 err, sizeof err)) {
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "parser_init", err);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }

    const double t0 = now_sec();
    uint32_t next_id = 0u;
    hy41_forward_stats pf_st;
    memset(&pf_st, 0, sizeof pf_st);
    if (!hy41_worker_forward(st.worker, prompt_tb.ids + cached_prefix, new_prompt,
                             greedy ? nullptr : st.logits_buf.data(),
                             greedy ? &next_id : nullptr, nullptr, &pf_st, err, sizeof err)) {
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "prefill_failed", err);
        hy41_stream_parser_free(&sp);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        hy41_worker_reset(st.worker);
        st.cached_tokens.clear();
        return;
    }
    if (!greedy) next_id = sample_next_token(st.logits_buf, HY41_VOCAB_SIZE, req, &rng_state);
    st.cached_tokens.assign(prompt_tb.ids, prompt_tb.ids + prompt_tb.count);
    const double t_pf_end = now_sec();

    bool client_ok = true;
    if (req.stream) {
        client_ok = send_sse_headers(cfd);
        if (client_ok) {
            char *frame = nullptr; size_t fsz = 0u;
            if (ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint,
                                            true, nullptr, 0u, nullptr, 0u, nullptr,
                                            false, 0u, 0u, 0u, &frame, &fsz, err, sizeof err)) {
                client_ok = send_all(cfd, frame, fsz);
                free(frame);
            }
        }
    }

    auto emit_sse_delta = [&](const hy41_stream_delta &d) {
        if (!req.stream || !client_ok) return;
        if (d.reasoning_delta_len > 0u || d.content_delta_len > 0u) {
            char *frame = nullptr; size_t fsz = 0u;
            if (ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint,
                                            false, d.reasoning_delta, d.reasoning_delta_len,
                                            d.content_delta, d.content_delta_len, nullptr,
                                            false, 0u, 0u, 0u, &frame, &fsz, err, sizeof err)) {
                client_ok = send_all(cfd, frame, fsz);
                free(frame);
            }
        }
        for (size_t ti = 0u; ti < d.tool_calls_delta_count && client_ok; ++ti) {
            const size_t idx = sp.tool_call_count - d.tool_calls_delta_count + ti;
            char *frame = nullptr; size_t fsz = 0u;
            if (ergo_openai_build_sse_tool_call_chunk(comp_id, created, model_name, st.fingerprint,
                                                      idx, d.tool_calls_delta[ti], &frame, &fsz, err, sizeof err)) {
                client_ok = send_all(cfd, frame, fsz);
                free(frame);
            }
        }
    };

    uint32_t gen_tokens = 0u;
    double dec_io_ms = 0.0;
    for (uint32_t step = 0u; step < max_gen && client_ok && !g_stop; ++step) {
        gen_tokens++;
        hy41_stream_delta d;
        if (!hy41_stream_parser_push(&sp, next_id, &d, err, sizeof err)) break;
        emit_sse_delta(d);
        if (sp.stopped || step + 1u >= max_gen) break;

        const uint32_t fed_id = next_id;
        hy41_forward_stats dst;
        memset(&dst, 0, sizeof dst);
        if (!hy41_worker_forward(st.worker, &fed_id, 1u,
                                 greedy ? nullptr : st.logits_buf.data(),
                                 greedy ? &next_id : nullptr, nullptr, &dst, err, sizeof err)) {
            hy41_worker_reset(st.worker);
            st.cached_tokens.clear();
            break;
        }
        st.cached_tokens.push_back(fed_id); /* exact token written into KV cache */
        dec_io_ms += dst.engram_io_ms;
        if (!greedy) next_id = sample_next_token(st.logits_buf, HY41_VOCAB_SIZE, req, &rng_state);
    }

    /* Fixup: cached_tokens holds exactly the tokens whose KV entries have been written into worker. */
    hy41_worker_info wi;
    hy41_worker_get_info(st.worker, &wi);
    if (st.cached_tokens.size() > wi.seq_pos) st.cached_tokens.resize(wi.seq_pos);

    hy41_stream_delta dfin;
    (void)hy41_stream_parser_finish(&sp, &dfin, err, sizeof err);
    emit_sse_delta(dfin);

    if (req.stream && client_ok) {
        char *frame = nullptr; size_t fsz = 0u;
        if (ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint,
                                        false, nullptr, 0u, nullptr, 0u, sp.finish_reason,
                                        true, static_cast<uint32_t>(prompt_tb.count), cached_prefix, gen_tokens,
                                        &frame, &fsz, err, sizeof err)) {
            (void)send_all(cfd, frame, fsz);
            free(frame);
        }
        const char *done_ev = "data: [DONE]\n\n";
        (void)send_all(cfd, done_ev, strlen(done_ev));
    } else if (!req.stream) {
        ergo_openai_completion comp;
        memset(&comp, 0, sizeof comp);
        comp.completion_id      = comp_id;
        comp.created            = created;
        comp.model              = model_name;
        comp.system_fingerprint = st.fingerprint;
        comp.finish_reason      = sp.finish_reason;
        comp.reasoning          = sp.reasoning;
        comp.reasoning_size     = sp.reasoning_size;
        comp.content            = sp.content ? sp.content : "";
        comp.content_size       = sp.content_size;
        comp.tool_call_jsons    = const_cast<const char *const *>(sp.tool_call_jsons);
        comp.tool_call_count    = sp.tool_call_count;
        comp.prompt_tokens      = static_cast<uint32_t>(prompt_tb.count);
        comp.cached_tokens      = cached_prefix;
        comp.completion_tokens  = gen_tokens;

        char *json = nullptr; size_t jsz = 0u;
        if (ergo_openai_build_completion_json(&comp, &json, &jsz, err, sizeof err)) {
            send_http_json(cfd, 200, "OK", json, jsz);
            free(json);
        } else {
            send_http_error(cfd, 500, "Internal Server Error", "server_error", "serialize_failed", err);
        }
    }

    const double t_end = now_sec();
    const double pf_s  = t_pf_end - t0;
    const double dec_s = t_end - t_pf_end;
    fprintf(stderr,
            "[REQ %s] stream=%d temp=%.2f effort=%s prompt=%zu(cached=%u,new=%u %.2fs %.1f t/s) "
            "gen=%u (%.2fs, %.2f t/s, engram_io=%.2fms/t) finish=%s\n",
            comp_id, req.stream ? 1 : 0, req.temperature, effort,
            prompt_tb.count, cached_prefix, new_prompt, pf_s,
            pf_s > 1e-6 ? static_cast<double>(new_prompt) / pf_s : 0.0,
            gen_tokens, dec_s,
            (gen_tokens > 1u && dec_s > 1e-6) ? static_cast<double>(gen_tokens - 1u) / dec_s : 0.0,
            (gen_tokens > 1u) ? (dec_io_ms / static_cast<double>(gen_tokens - 1u)) : 0.0,
            sp.finish_reason);

    hy41_stream_parser_free(&sp);
    ergo_token_buffer_free(&prompt_tb);
    ergo_openai_request_free(&req);
}

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s --bundle <dir> [options]\n"
            "  --bundle <dir>       Moonshine HY41 bundle directory\n"
            "  --engram <path>      Optional explicit path to engram.hy41\n"
            "  --host <ip>          Bind IP (default 0.0.0.0)\n"
            "  --port <port>        Listen port (default 8141)\n"
            "  --model-id <name>    Advertised OpenAI model ID (default hy4.1-flash-int4)\n"
            "  --max-ctx <N>        KV cache max context (default 131072)\n"
            "  --chunk <N>          Prefill chunk size (default 64)\n"
            "  --max-tokens <N>     Default max_tokens (default 4096)\n"
            "  --no-engram          Disable SSD Engram\n"
            "  --engram-bf16-eps    Use bf16_eps for Engram Q/K RMSNorm\n"
            "  --engram-buffered    Use buffered pread instead of O_DIRECT + io_uring\n",
            prog);
}

} /* namespace */

int main(int argc, char **argv)
{
    hy41_worker_config cfg;
    hy41_worker_config_init(&cfg);
    cfg.max_context = 131072u;
    cfg.verbose     = true;

    const char *host     = "0.0.0.0";
    uint16_t    port     = 8141u;
    const char *model_id = "hy4.1-flash-int4";
    uint32_t    def_max  = 4096u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bundle") == 0 && i + 1 < argc)          cfg.bundle_dir = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)     cfg.engram_path_override = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)       host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)       port = static_cast<uint16_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc)   model_id = argv[++i];
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc)    cfg.max_context = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc)      cfg.chunk_size = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) def_max = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--no-engram") == 0)                  cfg.disable_engram = true;
        else if (strcmp(argv[i], "--engram-bf16-eps") == 0)            cfg.engram_bf16_eps = true;
        else if (strcmp(argv[i], "--engram-buffered") == 0)            cfg.engram_direct_io = false;
        else { print_usage(argv[0]); return 2; }
    }
    if (!cfg.bundle_dir) { print_usage(argv[0]); return 2; }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);

    char err[256];
    char tok_path[1024];
    snprintf(tok_path, sizeof tok_path, "%s/tokenizer.json", cfg.bundle_dir);
    hy41_tokenizer *tok = nullptr;
    if (!hy41_tokenizer_create_file(&tok, tok_path, err, sizeof err)) {
        fprintf(stderr, "hy41_server: tokenizer load failed: %s\n", err);
        return 1;
    }

    hy41_worker *worker = nullptr;
    if (!hy41_worker_create(&worker, &cfg, err, sizeof err)) {
        fprintf(stderr, "hy41_server: worker create failed: %s\n", err);
        hy41_tokenizer_destroy(tok);
        return 1;
    }

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "socket: %s\n", strerror(errno));
        hy41_worker_destroy(worker);
        hy41_tokenizer_destroy(tok);
        return 1;
    }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "invalid bind host: %s\n", host);
        close(lfd);
        hy41_worker_destroy(worker);
        hy41_tokenizer_destroy(tok);
        return 1;
    }
    if (bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof addr) != 0 || listen(lfd, 16) != 0) {
        fprintf(stderr, "bind/listen %s:%u failed: %s\n", host, port, strerror(errno));
        close(lfd);
        hy41_worker_destroy(worker);
        hy41_tokenizer_destroy(tok);
        return 1;
    }

    server_state st;
    st.worker             = worker;
    st.tok                = tok;
    st.model_id           = model_id;
    st.fingerprint        = HY41_FINGERPRINT_PREFIX "-int4";
    st.max_context        = cfg.max_context;
    st.default_max_tokens = def_max;
    st.req_counter        = 0u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    fprintf(stderr, "[hy41_server] listening on http://%s:%u (model=%s, max_ctx=%u)\n",
            host, port, model_id, cfg.max_context);

    while (!g_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        struct timeval tv = { 0, 250000 };
        int rv = select(lfd + 1, &rfds, nullptr, nullptr, &tv);
        if (rv <= 0) continue;

        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);

        http_request hreq;
        if (read_http_request(cfd, hreq, 16u * 1024u * 1024u)) {
            if (strcmp(hreq.method, "OPTIONS") == 0) {
                const char *cors =
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                    "Connection: close\r\n\r\n";
                (void)send_all(cfd, cors, strlen(cors));
            } else if (strcmp(hreq.method, "GET") == 0 && strcmp(hreq.path, "/health") == 0) {
                hy41_worker_info wi;
                hy41_worker_get_info(st.worker, &wi);
                char body[512];
                int n = snprintf(body, sizeof body,
                                 "{\"status\":\"ok\",\"model\":\"%s\",\"max_context\":%u,\"seq_pos\":%u,"
                                 "\"engram\":%s,\"engram_direct_io\":%s}\n",
                                 st.model_id, wi.max_context, wi.seq_pos,
                                 wi.engram_enabled ? "true" : "false",
                                 wi.engram_using_direct_io ? "true" : "false");
                send_http_json(cfd, 200, "OK", body, static_cast<size_t>(n));
            } else if (strcmp(hreq.method, "GET") == 0 && strcmp(hreq.path, "/v1/models") == 0) {
                char body[512];
                int n = snprintf(body, sizeof body,
                                 "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                                 "\"owned_by\":\"moonshine\",\"context_length\":%u}]}\n",
                                 st.model_id, st.max_context);
                send_http_json(cfd, 200, "OK", body, static_cast<size_t>(n));
            } else if (strcmp(hreq.method, "POST") == 0 && strcmp(hreq.path, "/v1/chat/completions") == 0) {
                handle_chat_completion(cfd, st, hreq);
            } else {
                send_http_error(cfd, 404, "Not Found", "invalid_request_error", "not_found", "unknown endpoint");
            }
        }
        close(cfd);
    }

    fprintf(stderr, "[hy41_server] shutting down cleanly\n");
    close(lfd);
    hy41_worker_destroy(worker);
    hy41_tokenizer_destroy(tok);
    return 0;
}

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ergo_openai.h"
#include "k3_json.h"
#include "ling33_architecture.h"
#include "ling33_tokenizer.h"
#include "ling33_worker.h"
#include "nc5f_spec_sample.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

static volatile sig_atomic_t g_stop = 0;

#ifndef LING33_SERVER_TESTING
static void handle_signal(int)
{
    g_stop = 1;
}
#endif

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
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

static bool ct_streq(const char *a, const char *b)
{
    if (!a || !b) return false;
    const size_t la = std::strlen(a);
    const size_t lb = std::strlen(b);
    const size_t n  = (la > lb) ? la : lb;
    unsigned char diff = static_cast<unsigned char>((la != lb) ? 1u : 0u);
    for (size_t i = 0u; i < n; ++i) {
        const unsigned char ca = (i < la) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < lb) ? static_cast<unsigned char>(b[i]) : 0u;
        diff |= static_cast<unsigned char>(ca ^ cb);
    }
    return diff == 0u;
}

static bool read_proc_mem(double *out_rss_mib, long *out_swap_kib)
{
    if (out_rss_mib)  *out_rss_mib  = 0.0;
    if (out_swap_kib) *out_swap_kib = -1;
    FILE *sf = std::fopen("/proc/self/status", "r");
    if (!sf) return false;
    char line[256];
    long rss_kb = -1, swap_kb = -1;
    while (std::fgets(line, sizeof line, sf)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0)       std::sscanf(line + 6, "%ld", &rss_kb);
        else if (std::strncmp(line, "VmSwap:", 7) == 0) std::sscanf(line + 7, "%ld", &swap_kb);
    }
    std::fclose(sf);
    if (out_rss_mib  && rss_kb >= 0)  *out_rss_mib  = static_cast<double>(rss_kb) / 1024.0;
    if (out_swap_kib && swap_kb >= 0) *out_swap_kib = swap_kb;
    return true;
}

/* ---------------- CLI Configuration ---------------- */

struct ling33_server_cli_config {
    ling33_worker_config worker_cfg{};
    const char          *host              = "127.0.0.1";
    uint16_t             port              = 8134u;
    const char          *api_key           = nullptr;
    const char          *model_id          = nullptr;
    uint32_t             default_max_tokens = 4096u;
    uint32_t             session_slots     = 4u;
    uint32_t             session_ram_mib   = 2048u;
    bool                 default_thinking  = true;
    bool                 reuse_prefix      = true;
    bool                 show_help         = false;
};

static bool parse_cli_args(int                       argc,
                           char                    **argv,
                           ling33_server_cli_config &out,
                           char                     *error,
                           size_t                    error_size)
{
    if (error && error_size) error[0] = '\0';
    ling33_worker_config_defaults(&out.worker_cfg);
    out.host               = "127.0.0.1";
    out.port               = 8134u;
    out.api_key            = nullptr;
    out.model_id           = nullptr;
    out.default_max_tokens = 4096u;
    out.session_slots      = 4u;
    out.session_ram_mib    = 2048u;
    out.default_thinking   = true;
    out.reuse_prefix       = true;
    out.show_help          = false;

    auto set_err = [&](const char *msg) -> bool {
        if (error && error_size) std::snprintf(error, error_size, "%s", msg);
        return false;
    };

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        auto need_val = [&](const char *flag) -> const char * {
            if (i + 1 >= argc) {
                if (error && error_size) std::snprintf(error, error_size, "missing value for %s", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            out.show_help = true;
            return true;
        } else if (std::strcmp(arg, "--bundle") == 0) {
            const char *v = need_val(arg);
            if (!v || !v[0]) return set_err("empty --bundle path");
            out.worker_cfg.bundle_dir = v;
        } else if (std::strcmp(arg, "--dspark") == 0) {
            const char *v = need_val(arg);
            if (!v || !v[0]) return set_err("empty --dspark path");
            out.worker_cfg.dspark_pack_path = v;
        } else if (std::strcmp(arg, "--dspark-pmin") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_f32_unit(v, &out.worker_cfg.dspark_p_min)) {
                return set_err("invalid --dspark-pmin (expected finite float in [0, 1])");
            }
        } else if (std::strcmp(arg, "--host") == 0) {
            const char *v = need_val(arg);
            if (!v || !v[0]) return set_err("empty --host");
            out.host = v;
        } else if (std::strcmp(arg, "--port") == 0) {
            const char *v = need_val(arg);
            uint32_t p = 0u;
            if (!v) return false;
            if (!parse_u32_range(v, 1u, 65535u, &p)) {
                return set_err("invalid --port (expected integer 1..65535)");
            }
            out.port = static_cast<uint16_t>(p);
        } else if (std::strcmp(arg, "--api-key") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            out.api_key = v;
        } else if (std::strcmp(arg, "--model-id") == 0) {
            const char *v = need_val(arg);
            if (!v || !v[0]) return set_err("empty --model-id");
            out.model_id = v;
        } else if (std::strcmp(arg, "--slots") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 1u, LING33_ROUTED_EXPERTS, &out.worker_cfg.slots_per_layer)) {
                return set_err("invalid --slots (expected integer 1..512)");
            }
        } else if (std::strcmp(arg, "--ctx") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 1u, LING33_MAX_CONTEXT, &out.worker_cfg.max_context)) {
                return set_err("invalid --ctx (expected integer 1..1048576)");
            }
        } else if (std::strcmp(arg, "--chunk") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 1u, 1024u, &out.worker_cfg.prefill_chunk)) {
                return set_err("invalid --chunk (expected integer 1..1024)");
            }
        } else if (std::strcmp(arg, "--half-life") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 1u, 1000000u, &out.worker_cfg.cache_half_life)) {
                return set_err("invalid --half-life (expected integer 1..1000000)");
            }
        } else if (std::strcmp(arg, "--prefill-pow") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 1u, 8u, &out.worker_cfg.cache_prefill_pow)) {
                return set_err("invalid --prefill-pow (expected integer 1..8)");
            }
        } else if (std::strcmp(arg, "--max-layers") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 0u, LING33_LAYER_COUNT, &out.worker_cfg.max_layers)) {
                return set_err("invalid --max-layers (expected integer 0..72)");
            }
        } else if (std::strcmp(arg, "--max-tokens") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 1u, LING33_MAX_CONTEXT, &out.default_max_tokens)) {
                return set_err("invalid --max-tokens (expected integer 1..1048576)");
            }
        } else if (std::strcmp(arg, "--session-slots") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 0u, 32u, &out.session_slots)) {
                return set_err("invalid --session-slots (expected integer 0..32)");
            }
        } else if (std::strcmp(arg, "--session-ram-mib") == 0) {
            const char *v = need_val(arg);
            if (!v) return false;
            if (!parse_u32_range(v, 0u, 65536u, &out.session_ram_mib)) {
                return set_err("invalid --session-ram-mib (expected integer 0..65536)");
            }
        } else if (std::strcmp(arg, "--resident-embed") == 0) {
            out.worker_cfg.disk_embed = false;
        } else if (std::strcmp(arg, "--no-direct-io") == 0) {
            out.worker_cfg.use_direct_io = false;
        } else if (std::strcmp(arg, "--no-prefix-reuse") == 0) {
            out.reuse_prefix = false;
        } else if (std::strcmp(arg, "--no-think-default") == 0) {
            out.default_thinking = false;
        } else {
            if (error && error_size) std::snprintf(error, error_size, "unknown option '%s'", arg);
            return false;
        }
    }

    if (!out.worker_cfg.bundle_dir) {
        return set_err("missing required --bundle <dir>");
    }
    return true;
}

/* ---------------- HTTP Transport & Hardened Parser ---------------- */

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

static bool peer_socket_dead(int fd)
{
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = 0;
    pfd.revents = 0;
    int r = poll(&pfd, 1, 0);
    if (r < 0) return false;
    return (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0;
}

static void send_http_json(int fd, int status, const char *status_text,
                           const char *body, size_t body_len,
                           const char *extra_headers = nullptr)
{
    char hdr[768];
    int n = std::snprintf(hdr, sizeof hdr,
                          "HTTP/1.1 %d %s\r\n"
                          "Content-Type: application/json\r\n"
                          "Content-Length: %zu\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "%s"
                          "Connection: close\r\n\r\n",
                          status, status_text, body_len,
                          extra_headers ? extra_headers : "");
    if (n > 0) (void)send_all(fd, hdr, static_cast<size_t>(n));
    if (body && body_len > 0u) (void)send_all(fd, body, body_len);
}

static void send_http_error(int fd, int status, const char *status_text,
                            const char *type, const char *code, const char *msg,
                            const char *extra_headers = nullptr)
{
    char *json = nullptr;
    size_t sz = 0u;
    if (ergo_openai_build_error_json(type, code, msg, &json, &sz)) {
        send_http_json(fd, status, status_text, json, sz, extra_headers);
        std::free(json);
    } else {
        const char *fallback = "{\"error\":{\"message\":\"internal error\"}}";
        send_http_json(fd, status, status_text, fallback, std::strlen(fallback), extra_headers);
    }
}

static void send_sse_error_and_done(int fd, const char *type, const char *code, const char *msg)
{
    char *json = nullptr;
    size_t sz = 0u;
    std::string payload;
    if (ergo_openai_build_error_json(type, code, msg, &json, &sz) && json) {
        payload.reserve(sz + 32u);
        payload.append("data: ");
        payload.append(json, sz);
        payload.append("\n\ndata: [DONE]\n\n");
        std::free(json);
    } else {
        payload = "data: {\"error\":{\"message\":\"internal error\"}}\n\ndata: [DONE]\n\n";
    }
    (void)send_all(fd, payload.data(), payload.size());
}

static bool send_sse_headers(int fd)
{
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, std::strlen(hdr));
}

struct http_request {
    char              method[16]{};
    char              path[256]{};
    std::string       authorization;
    std::vector<char> body;
};

enum http_read_status {
    HTTP_READ_OK                = 0,
    HTTP_READ_EOF               = 1,
    HTTP_READ_BAD_REQUEST       = 400,
    HTTP_READ_PAYLOAD_TOO_LARGE = 413,
    HTTP_READ_HDR_TOO_LARGE     = 431,
    HTTP_READ_NOT_IMPLEMENTED   = 501
};

static bool parse_strict_content_length(const char *val, size_t len, size_t *out)
{
    size_t s = 0u;
    while (s < len && (val[s] == ' ' || val[s] == '\t')) ++s;
    size_t e = len;
    while (e > s && (val[e - 1u] == ' ' || val[e - 1u] == '\t')) --e;
    if (s == e) return false;
    uint64_t v = 0u;
    for (size_t i = s; i < e; ++i) {
        const unsigned char c = static_cast<unsigned char>(val[i]);
        if (c < '0' || c > '9') return false;
        if (v > (UINT64_MAX - 9u) / 10u) return false;
        v = v * 10u + static_cast<uint64_t>(c - '0');
    }
    *out = static_cast<size_t>(v);
    return true;
}

static http_read_status read_http_request(int fd, http_request &out, size_t max_body_bytes)
{
    constexpr size_t kMaxHeaderBytes = 65536u;
    out.method[0] = '\0';
    out.path[0]   = '\0';
    out.authorization.clear();
    out.body.clear();

    std::vector<char> raw;
    raw.reserve(4096u);
    char tmp[8192];
    size_t hdr_end = 0u;
    bool have_hdr = false;

    while (!have_hdr) {
        ssize_t n = recv(fd, tmp, sizeof tmp, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return HTTP_READ_EOF;
        }
        if (n == 0) return raw.empty() ? HTTP_READ_EOF : HTTP_READ_BAD_REQUEST;
        const size_t prev_sz = raw.size();
        raw.insert(raw.end(), tmp, tmp + n);
        const size_t scan_start = (prev_sz >= 3u) ? (prev_sz - 3u) : 0u;
        for (size_t i = scan_start; i + 3u < raw.size(); ++i) {
            if (raw[i] == '\r' && raw[i + 1u] == '\n' && raw[i + 2u] == '\r' && raw[i + 3u] == '\n') {
                hdr_end = i + 4u;
                have_hdr = true;
                break;
            }
        }
        if (!have_hdr && raw.size() > kMaxHeaderBytes) return HTTP_READ_HDR_TOO_LARGE;
        if (have_hdr && hdr_end > kMaxHeaderBytes) return HTTP_READ_HDR_TOO_LARGE;
    }

    const std::string hdr_str(raw.data(), hdr_end);
    const size_t line0_end = hdr_str.find("\r\n");
    if (line0_end == std::string::npos || line0_end == 0u) return HTTP_READ_BAD_REQUEST;

    const size_t sp1 = hdr_str.find(' ');
    const size_t sp2 = (sp1 != std::string::npos && sp1 < line0_end) ? hdr_str.find(' ', sp1 + 1u) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos || sp2 >= line0_end ||
        sp1 == 0u || sp2 <= sp1 + 1u) {
        return HTTP_READ_BAD_REQUEST;
    }
    if (sp1 >= sizeof(out.method) || (sp2 - sp1 - 1u) >= sizeof(out.path)) {
        return HTTP_READ_BAD_REQUEST;
    }
    std::memcpy(out.method, hdr_str.data(), sp1);
    out.method[sp1] = '\0';
    std::memcpy(out.path, hdr_str.data() + sp1 + 1u, sp2 - sp1 - 1u);
    out.path[sp2 - sp1 - 1u] = '\0';
    if (char *q = std::strchr(out.path, '?')) *q = '\0';

    size_t content_len = 0u;
    bool have_content_len = false;
    bool have_chunked     = false;

    size_t pos = line0_end + 2u;
    while (pos < hdr_str.size()) {
        const size_t eol = hdr_str.find("\r\n", pos);
        if (eol == std::string::npos || eol == pos) break;
        const char *line = hdr_str.c_str() + pos;
        const size_t llen = eol - pos;
        if (llen > 15u && strncasecmp(line, "Content-Length:", 15u) == 0) {
            size_t parsed = 0u;
            if (!parse_strict_content_length(line + 15u, llen - 15u, &parsed)) {
                return HTTP_READ_BAD_REQUEST;
            }
            if (have_content_len && parsed != content_len) {
                return HTTP_READ_BAD_REQUEST;
            }
            content_len = parsed;
            have_content_len = true;
        } else if (llen > 18u && strncasecmp(line, "Transfer-Encoding:", 18u) == 0) {
            std::string te(line + 18u, llen - 18u);
            for (char &ch : te) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (te.find("chunked") != std::string::npos) {
                have_chunked = true;
            }
        } else if (llen > 14u && strncasecmp(line, "Authorization:", 14u) == 0) {
            size_t s = 14u;
            while (s < llen && (line[s] == ' ' || line[s] == '\t')) ++s;
            size_t e = llen;
            while (e > s && (line[e - 1u] == ' ' || line[e - 1u] == '\t')) --e;
            out.authorization.assign(line + s, e - s);
        }
        pos = eol + 2u;
    }

    if (have_chunked) return HTTP_READ_NOT_IMPLEMENTED;
    if (content_len > max_body_bytes) return HTTP_READ_PAYLOAD_TOO_LARGE;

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
            return HTTP_READ_EOF;
        }
        if (n == 0) return HTTP_READ_BAD_REQUEST;
        out.body.insert(out.body.end(), tmp, tmp + n);
    }
    out.body.push_back('\0');
    return HTTP_READ_OK;
}

static bool authorize_request(const std::string &api_key, const http_request &hreq)
{
    if (api_key.empty()) return true;
    const std::string &auth = hreq.authorization;
    if (auth.size() <= 7u || strncasecmp(auth.c_str(), "Bearer ", 7u) != 0) return false;
    size_t pos = 7u;
    while (pos < auth.size() && (auth[pos] == ' ' || auth[pos] == '\t')) ++pos;
    return ct_streq(auth.c_str() + pos, api_key.c_str());
}

/* ---------------- Request Extension & Multimodal Inspection ---------------- */

struct ling33_req_ext {
    bool has_explicit_model = false;
    bool enable_thinking    = true;
    bool preserve_thinking  = true;
};

static bool inspect_request_json(const char     *body,
                                 size_t          body_len,
                                 bool            default_thinking,
                                 ling33_req_ext &ext,
                                 const char    **out_err_code,
                                 char           *error,
                                 size_t          error_size)
{
    ext.has_explicit_model = false;
    ext.enable_thinking    = default_thinking;
    ext.preserve_thinking  = true;
    if (out_err_code) *out_err_code = "bad_request";

    if (!body || body_len == 0u) {
        if (error && error_size) std::snprintf(error, error_size, "empty request body");
        return false;
    }

    k3_json_document doc;
    std::memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, body, body_len, error, error_size)) {
        k3_json_document_free(&doc);
        return false;
    }
    if (doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        if (error && error_size) std::snprintf(error, error_size, "request body must be a JSON object");
        return false;
    }

    /* Fail closed with an explicit error on multimodal image/video parts. */
    const int32_t msgs_tok = k3_json_object_get(&doc, doc.root, "messages");
    if (msgs_tok >= 0 && doc.tokens[msgs_tok].type == K3_JSON_ARRAY) {
        const size_t nm = doc.tokens[msgs_tok].size;
        for (size_t mi = 0u; mi < nm; ++mi) {
            const int32_t mt = k3_json_array_get(&doc, msgs_tok, mi);
            if (mt < 0 || doc.tokens[mt].type != K3_JSON_OBJECT) continue;
            const int32_t ct = k3_json_object_get(&doc, mt, "content");
            if (ct < 0 || doc.tokens[ct].type != K3_JSON_ARRAY) continue;
            const size_t np = doc.tokens[ct].size;
            for (size_t pi = 0u; pi < np; ++pi) {
                const int32_t pt = k3_json_array_get(&doc, ct, pi);
                if (pt < 0 || doc.tokens[pt].type != K3_JSON_OBJECT) continue;
                const int32_t tt = k3_json_object_get(&doc, pt, "type");
                if (tt < 0 || doc.tokens[tt].type != K3_JSON_STRING) continue;
                if (k3_json_string_equal(&doc, tt, "image_url") ||
                    k3_json_string_equal(&doc, tt, "image") ||
                    k3_json_string_equal(&doc, tt, "video") ||
                    k3_json_string_equal(&doc, tt, "video_url")) {
                    k3_json_document_free(&doc);
                    if (out_err_code) *out_err_code = "vision_not_enabled";
                    if (error && error_size) {
                        std::snprintf(error, error_size, "multimodal vision is not yet enabled in ling33_server");
                    }
                    return false;
                }
            }
        }
    }

    const int32_t model_tok = k3_json_object_get(&doc, doc.root, "model");
    if (model_tok >= 0 && doc.tokens[model_tok].type == K3_JSON_STRING) {
        ext.has_explicit_model = true;
    }

    /* Resolve thinking mode: server default -> reasoning_effort -> enable_thinking -> chat_template_kwargs. */
    const int32_t re_tok = k3_json_object_get(&doc, doc.root, "reasoning_effort");
    if (re_tok >= 0 && doc.tokens[re_tok].type != K3_JSON_NULL) {
        if (doc.tokens[re_tok].type != K3_JSON_STRING) {
            k3_json_document_free(&doc);
            if (error && error_size) std::snprintf(error, error_size, "'reasoning_effort' must be a string");
            return false;
        }
        if (k3_json_string_equal(&doc, re_tok, "none") || k3_json_string_equal(&doc, re_tok, "no_think")) {
            ext.enable_thinking = false;
        } else if (k3_json_string_equal(&doc, re_tok, "low") ||
                   k3_json_string_equal(&doc, re_tok, "medium") ||
                   k3_json_string_equal(&doc, re_tok, "high")) {
            ext.enable_thinking = true;
        } else {
            k3_json_document_free(&doc);
            if (error && error_size) {
                std::snprintf(error, error_size, "unsupported 'reasoning_effort' (use none/no_think/low/medium/high)");
            }
            return false;
        }
    }

    const int32_t eth_tok = k3_json_object_get(&doc, doc.root, "enable_thinking");
    if (eth_tok >= 0) {
        if (!k3_json_bool(&doc, eth_tok, &ext.enable_thinking)) {
            k3_json_document_free(&doc);
            if (error && error_size) std::snprintf(error, error_size, "'enable_thinking' must be boolean");
            return false;
        }
    }
    const int32_t pt_tok = k3_json_object_get(&doc, doc.root, "preserve_thinking");
    if (pt_tok >= 0) {
        if (!k3_json_bool(&doc, pt_tok, &ext.preserve_thinking)) {
            k3_json_document_free(&doc);
            if (error && error_size) std::snprintf(error, error_size, "'preserve_thinking' must be boolean");
            return false;
        }
    }

    const int32_t ctk_tok = k3_json_object_get(&doc, doc.root, "chat_template_kwargs");
    if (ctk_tok >= 0 && doc.tokens[ctk_tok].type == K3_JSON_OBJECT) {
        const int32_t t2 = k3_json_object_get(&doc, ctk_tok, "enable_thinking");
        if (t2 >= 0 && !k3_json_bool(&doc, t2, &ext.enable_thinking)) {
            k3_json_document_free(&doc);
            if (error && error_size) {
                std::snprintf(error, error_size, "'chat_template_kwargs.enable_thinking' must be boolean");
            }
            return false;
        }
        const int32_t p2 = k3_json_object_get(&doc, ctk_tok, "preserve_thinking");
        if (p2 >= 0 && !k3_json_bool(&doc, p2, &ext.preserve_thinking)) {
            k3_json_document_free(&doc);
            if (error && error_size) {
                std::snprintf(error, error_size, "'chat_template_kwargs.preserve_thinking' must be boolean");
            }
            return false;
        }
    }

    k3_json_document_free(&doc);
    return true;
}

/* ---------------- Session State & Host-RAM LRU Prefix Cache ---------------- */

struct parked_session {
    std::vector<uint32_t>    tokens;
    ling33_session_snapshot *snap      = nullptr;
    uint64_t                 last_used = 0u;
};

struct server_state {
    ling33_worker              *worker                   = nullptr;
    ling33_tokenizer           *tok                      = nullptr;
    std::string                 model_id;
    std::string                 variant;
    std::string                 fingerprint;
    std::string                 api_key;
    uint32_t                    max_context              = 131072u;
    uint32_t                    prefill_chunk            = 512u;
    uint32_t                    default_max_tokens       = 4096u;
    float                       dspark_p_min             = 0.0f;
    bool                        dspark_enabled           = false;
    bool                        default_thinking         = true;
    bool                        reuse_prefix             = true;

    uint32_t                    session_slots_max        = 4u;
    uint64_t                    session_ram_budget_bytes = UINT64_C(2048) * 1024u * 1024u;
    uint64_t                    inflight_ram_bytes       = 0u;
    uint64_t                    lru_clock                = 0u;
    uint64_t                    req_counter              = 0u;
    uint64_t                    requests_failed          = 0u;
    uint64_t                    prefix_gpu_hits          = 0u;
    uint64_t                    session_ram_parks        = 0u;
    uint64_t                    session_ram_reloads      = 0u;

    std::vector<uint32_t>       active_tokens;
    std::vector<parked_session> parked;
    std::vector<float>          logits_buf;
};

static uint64_t compute_parked_ram_bytes(const server_state &st)
{
    uint64_t sum = st.inflight_ram_bytes;
    for (const auto &p : st.parked) {
        if (p.snap) sum += static_cast<uint64_t>(ling33_session_snapshot_bytes(p.snap));
    }
    return sum;
}

static void destroy_all_parked_sessions(server_state &st)
{
    for (auto &p : st.parked) {
        if (p.snap) {
            ling33_session_snapshot_destroy(p.snap);
            p.snap = nullptr;
        }
        p.tokens.clear();
    }
    st.parked.clear();
    st.inflight_ram_bytes = 0u;
}

static bool reset_active_session(server_state &st, char *error, size_t error_size)
{
    st.active_tokens.clear();
    return ling33_worker_reset_state(st.worker, error, error_size);
}

static void park_active_session_if_possible(server_state &st)
{
    if (st.session_slots_max == 0u || st.session_ram_budget_bytes == 0u || st.active_tokens.empty()) {
        return;
    }
    ling33_worker_stats wi{};
    ling33_worker_get_stats(st.worker, &wi);
    if (wi.needs_recovery || wi.seq_pos == 0u || wi.seq_pos != st.active_tokens.size()) {
        return;
    }

    const uint64_t need = static_cast<uint64_t>(
        ling33_worker_estimate_session_bytes(wi.seq_pos, wi.dspark_enabled));
    if (need == 0u || st.inflight_ram_bytes > st.session_ram_budget_bytes ||
        need > st.session_ram_budget_bytes - st.inflight_ram_bytes) {
        return;
    }

    /* Evict oldest LRU parked sessions until both RAM budget and slot count allow admission. */
    while (!st.parked.empty() &&
           (st.parked.size() >= st.session_slots_max ||
            compute_parked_ram_bytes(st) + need > st.session_ram_budget_bytes)) {
        size_t lru = 0u;
        for (size_t i = 1u; i < st.parked.size(); ++i) {
            if (st.parked[i].last_used < st.parked[lru].last_used) lru = i;
        }
        if (st.parked[lru].snap) ling33_session_snapshot_destroy(st.parked[lru].snap);
        st.parked.erase(st.parked.begin() + static_cast<ptrdiff_t>(lru));
    }
    if (compute_parked_ram_bytes(st) + need > st.session_ram_budget_bytes) {
        return;
    }

    char perr[256] = "";
    ling33_session_snapshot *snap = nullptr;
    if (!ling33_worker_export_session(st.worker, &snap, perr, sizeof perr) || !snap) {
        std::fprintf(stderr, "[ling33_server] WARN: RAM session export failed (%s)\n", perr);
        return;
    }

    parked_session ps;
    ps.tokens    = std::move(st.active_tokens);
    ps.snap      = snap;
    ps.last_used = ++st.lru_clock;
    st.active_tokens.clear();
    st.parked.push_back(std::move(ps));
    st.session_ram_parks++;
}

static bool prepare_session_for_prompt(server_state   &st,
                                       const uint32_t *prompt_ids,
                                       size_t          prompt_len,
                                       uint32_t       *out_cached_prefix,
                                       char           *error,
                                       size_t          error_size)
{
    *out_cached_prefix = 0u;
    /* Force identical prefill boundaries regardless of prior requests when disabled. */
    if (!st.reuse_prefix) return reset_active_session(st, error, error_size);

    ling33_worker_stats wi{};
    ling33_worker_get_stats(st.worker, &wi);
    if (wi.needs_recovery || wi.seq_pos != st.active_tokens.size()) {
        if (!reset_active_session(st, error, error_size)) return false;
        ling33_worker_get_stats(st.worker, &wi);
    }

    /* Strict prefix (< prompt_len) guarantees at least 1 final token computes fresh logits. */
    size_t gpu_match = 0u;
    if (!st.active_tokens.empty() && st.active_tokens.size() < prompt_len &&
        std::memcmp(st.active_tokens.data(), prompt_ids, st.active_tokens.size() * sizeof(uint32_t)) == 0) {
        gpu_match = st.active_tokens.size();
    }

    int best_park = -1;
    size_t best_park_len = 0u;
    for (size_t i = 0u; i < st.parked.size(); ++i) {
        const auto &p = st.parked[i];
        if (!p.snap || p.tokens.empty() || p.tokens.size() >= prompt_len) continue;
        if (p.tokens.size() > best_park_len &&
            std::memcmp(p.tokens.data(), prompt_ids, p.tokens.size() * sizeof(uint32_t)) == 0) {
            best_park = static_cast<int>(i);
            best_park_len = p.tokens.size();
        }
    }

    /* Case A: Hot GPU slot wins or ties (zero copies). */
    if (gpu_match > 0u && gpu_match >= best_park_len) {
        *out_cached_prefix = static_cast<uint32_t>(gpu_match);
        st.prefix_gpu_hits++;
        return true;
    }

    /* Case B: Parked host-RAM session has a strictly longer exact prefix. */
    if (best_park >= 0) {
        parked_session chosen = std::move(st.parked[static_cast<size_t>(best_park)]);
        st.parked.erase(st.parked.begin() + best_park);
        st.inflight_ram_bytes = static_cast<uint64_t>(ling33_session_snapshot_bytes(chosen.snap));

        park_active_session_if_possible(st);
        st.active_tokens.clear();

        char ierr[256] = "";
        const bool restored = ling33_worker_import_session(st.worker, chosen.snap, ierr, sizeof ierr);
        ling33_session_snapshot_destroy(chosen.snap);
        chosen.snap = nullptr;
        st.inflight_ram_bytes = 0u;

        if (restored) {
            st.active_tokens = std::move(chosen.tokens);
            *out_cached_prefix = static_cast<uint32_t>(st.active_tokens.size());
            st.session_ram_reloads++;
            return true;
        }
        std::fprintf(stderr, "[ling33_server] WARN: parked session restore failed (%s); falling back to cold prefill\n", ierr);
        return reset_active_session(st, error, error_size);
    }

    /* Case C: Miss — park current active session (if any) and reset for cold prefill. */
    park_active_session_if_possible(st);
    return reset_active_session(st, error, error_size);
}

/* ---------------- Sampling Helpers ---------------- */

static bool argmax_finite_f32(const std::vector<float> &logits, uint32_t *out_tok, char *error, size_t error_size)
{
    if (logits.empty()) {
        if (error && error_size) std::snprintf(error, error_size, "empty logits buffer");
        return false;
    }
    bool found = false;
    uint32_t bi = 0u;
    float bv = 0.0f;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(logits.size()); ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (!found || v > bv) {
            found = true;
            bv = v;
            bi = i;
        }
    }
    if (!found) {
        if (error && error_size) std::snprintf(error, error_size, "all logits non-finite");
        return false;
    }
    *out_tok = bi;
    return true;
}

static bool sample_next_token(const std::vector<float>  &logits,
                              uint32_t                   vocab,
                              const ergo_openai_request &req,
                              uint64_t                  *rng_state,
                              uint32_t                  *out_tok,
                              char                      *error,
                              size_t                     error_size)
{
    nc5f_sparse_dist dist;
    std::memset(&dist, 0, sizeof dist);
    if (!nc5f_sparse_dist_from_dense(logits.data(), vocab, req.temperature, req.top_k, req.top_p, &dist)) {
        if (error && error_size) std::snprintf(error, error_size, "sampling distribution construction failed");
        return false;
    }
    *out_tok = nc5f_sparse_dist_sample(&dist, rng_state, nullptr);
    nc5f_sparse_dist_free(&dist);
    return true;
}

/* ---------------- OpenAI /v1/chat/completions Handler ---------------- */

static void handle_chat_completion(int cfd, server_state &st, const http_request &hreq)
{
    char err[256] = "";
    const uint64_t req_id_num = ++st.req_counter;
    const size_t raw_body_len = hreq.body.empty() ? 0u : (hreq.body.size() - 1u);

    ling33_req_ext ext{};
    const char *ext_code = "bad_request";
    if (!inspect_request_json(hreq.body.data(), raw_body_len, st.default_thinking, ext, &ext_code, err, sizeof err)) {
        st.requests_failed++;
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", ext_code, err);
        return;
    }

    ergo_openai_request req;
    std::memset(&req, 0, sizeof req);
    if (!ergo_openai_parse_request(hreq.body.data(), raw_body_len, st.default_max_tokens, st.max_context,
                                   &req, err, sizeof err)) {
        st.requests_failed++;
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "bad_request", err);
        return;
    }

    ling33_openai_chat_options copts;
    ling33_openai_chat_options_init(&copts);
    copts.enable_thinking       = ext.enable_thinking;
    copts.preserve_thinking     = ext.preserve_thinking;
    copts.add_generation_prompt = true;
    copts.tools_json            = (req.tool_choice == ERGO_TOOL_CHOICE_NONE) ? nullptr : req.tools_json;

    ergo_token_buffer prompt_tb = { nullptr, 0u, 0u };
    if (!ling33_chat_render_openai(st.tok, req.messages, req.message_count, &copts, &prompt_tb, err, sizeof err)) {
        st.requests_failed++;
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "template_error", err);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }
    if (prompt_tb.count == 0u || prompt_tb.count >= st.max_context) {
        st.requests_failed++;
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

    uint32_t cached_prefix = 0u;
    if (!prepare_session_for_prompt(st, prompt_tb.ids, prompt_tb.count, &cached_prefix, err, sizeof err)) {
        st.requests_failed++;
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "session_prepare_failed", err);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }

    const uint32_t new_prompt = static_cast<uint32_t>(prompt_tb.count) - cached_prefix;
    const bool greedy = (req.temperature <= 0.0f);
    uint64_t rng_state = req.has_seed
        ? req.seed
        : (static_cast<uint64_t>(time(nullptr)) ^ (req_id_num * UINT64_C(0x9E3779B97F4A7C15)));
    if (rng_state == 0u) rng_state = 1u;

    char comp_id[64];
    std::snprintf(comp_id, sizeof comp_id, "chatcmpl-ling33-%" PRIu64, req_id_num);
    const time_t created = time(nullptr);
    const char *model_name = (ext.has_explicit_model && req.model && req.model[0]) ? req.model : st.model_id.c_str();
    const bool allow_tools = (copts.tools_json != nullptr && req.tool_name_count > 0u);

    ling33_stream_parser sp;
    if (!ling33_stream_parser_init(&sp, st.tok, copts.enable_thinking, allow_tools,
                                   const_cast<const char *const *>(req.tool_names), req.tool_name_count,
                                   const_cast<const char *const *>(req.stop_seqs), req.stop_count,
                                   err, sizeof err)) {
        st.requests_failed++;
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "parser_init", err);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }
    sp.tools_json = copts.tools_json;

    /* Send SSE headers before prefill so long prompts can emit `: keepalive\n\n` comments
     * between chunks and abort promptly if the client disconnects. */
    bool sse_started   = false;
    bool client_ok     = true;
    bool decode_failed = false;
    const char *fail_code = "prefill_failed";

    if (req.stream) {
        client_ok = send_sse_headers(cfd);
        sse_started = client_ok;
    }

    /* Chunk-by-chunk prefill preserving paired-1024 byte-exact split semantics. */
    const double t_pf0 = now_sec();
    uint32_t pf_done = 0u;
    while (pf_done < new_prompt && client_ok && !g_stop) {
        const uint32_t rem = new_prompt - pf_done;
        uint32_t chunk = (rem < st.prefill_chunk) ? rem : st.prefill_chunk;
        if (st.prefill_chunk == 1024u && chunk > 512u && chunk < 1024u) {
            chunk = 512u;
        }
        const bool is_last = (pf_done + chunk == new_prompt);
        const uint32_t *chunk_ids = prompt_tb.ids + cached_prefix + pf_done;

        if (!ling33_worker_forward(st.worker, chunk_ids, chunk, true,
                                   is_last ? st.logits_buf.data() : nullptr,
                                   nullptr, err, sizeof err)) {
            char rerr[128] = "";
            (void)reset_active_session(st, rerr, sizeof rerr);
            decode_failed = true;
            fail_code = "prefill_failed";
            break;
        }
        st.active_tokens.insert(st.active_tokens.end(), chunk_ids, chunk_ids + chunk);
        pf_done += chunk;

        if (!is_last) {
            if (req.stream) {
                static const char kKeepAlive[] = ": keepalive\n\n";
                client_ok = send_all(cfd, kKeepAlive, sizeof(kKeepAlive) - 1u);
            } else if (peer_socket_dead(cfd)) {
                client_ok = false;
            }
        }
    }
    const double t_pf_end = now_sec();

    if (!decode_failed && pf_done < new_prompt) {
        /* Aborted mid-prefill due to client disconnect or server shutdown; active_tokens already matches seq_pos. */
        if (g_stop && client_ok) {
            st.requests_failed++;
            if (sse_started) {
                send_sse_error_and_done(cfd, "server_error", "server_shutdown", "server shutting down");
            } else if (!req.stream) {
                send_http_error(cfd, 503, "Service Unavailable", "server_error", "server_shutdown",
                                "server shutting down");
            }
        }
        ling33_stream_parser_free(&sp);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }

    uint32_t next_id = 0u;
    if (!decode_failed) {
        const bool tok_ok = greedy
            ? argmax_finite_f32(st.logits_buf, &next_id, err, sizeof err)
            : sample_next_token(st.logits_buf, LING33_VOCAB_SIZE, req, &rng_state, &next_id, err, sizeof err);
        if (!tok_ok) {
            char rerr[128] = "";
            (void)reset_active_session(st, rerr, sizeof rerr);
            decode_failed = true;
            fail_code = "sample_failed";
        }
    }

    if (!decode_failed && req.stream && client_ok) {
        char *frame = nullptr;
        size_t fsz = 0u;
        if (!ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint.c_str(),
                                         true, nullptr, 0u, nullptr, 0u, nullptr,
                                         false, 0u, 0u, 0u, &frame, &fsz, err, sizeof err)) {
            decode_failed = true;
            fail_code = "serialize_failed";
        } else {
            client_ok = send_all(cfd, frame, fsz);
            std::free(frame);
        }
    }

    auto emit_sse_delta = [&](const ling33_stream_delta &d) {
        if (!req.stream || !client_ok || decode_failed) return;
        if (d.reasoning_delta_len > 0u || d.content_delta_len > 0u) {
            char *frame = nullptr;
            size_t fsz = 0u;
            if (!ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint.c_str(),
                                             false, d.reasoning_delta, d.reasoning_delta_len,
                                             d.content_delta, d.content_delta_len, nullptr,
                                             false, 0u, 0u, 0u, &frame, &fsz, err, sizeof err)) {
                decode_failed = true;
                fail_code = "serialize_failed";
                return;
            }
            client_ok = send_all(cfd, frame, fsz);
            std::free(frame);
        }
        for (size_t ti = 0u; ti < d.tool_calls_delta_count && client_ok && !decode_failed; ++ti) {
            const size_t idx = sp.tool_call_count - d.tool_calls_delta_count + ti;
            char *frame = nullptr;
            size_t fsz = 0u;
            if (!ergo_openai_build_sse_tool_call_chunk(comp_id, created, model_name, st.fingerprint.c_str(),
                                                       idx, d.tool_calls_delta[ti], &frame, &fsz, err, sizeof err)) {
                decode_failed = true;
                fail_code = "serialize_failed";
                return;
            }
            client_ok = send_all(cfd, frame, fsz);
            std::free(frame);
        }
    };

    uint32_t gen_tokens       = 0u;
    uint32_t dspark_steps     = 0u;
    uint32_t dspark_emit_tot  = 0u;

    auto push_emitted = [&](uint32_t tok_id) -> bool {
        gen_tokens++;
        ling33_stream_delta d;
        if (!ling33_stream_parser_push(&sp, tok_id, &d, err, sizeof err)) {
            decode_failed = true;
            fail_code = "parser_failed";
            return false;
        }
        emit_sse_delta(d);
        return (!decode_failed && !sp.stopped && gen_tokens < max_gen && client_ok && !g_stop);
    };

    bool keep_going = (!decode_failed && client_ok && !g_stop) ? push_emitted(next_id) : false;

    if (st.dspark_enabled) {
        ling33_spec_sample_params sp_params{};
        sp_params.temperature = req.temperature;
        sp_params.top_p       = req.top_p;
        sp_params.top_k       = req.top_k;
        sp_params.rng_state   = greedy ? nullptr : &rng_state;

        while (keep_going && st.active_tokens.size() < st.max_context) {
            const uint32_t rem = max_gen - gen_tokens;
            const uint32_t anchor_tok = next_id;
            uint32_t emitted[LING33_DSPARK_BLOCK_SIZE + 1u] = {};
            uint32_t n_emit = 0u, n_dr = 0u, n_acc = 0u;
            if (!ling33_worker_spec_step_ex(st.worker, anchor_tok, rem,
                                            greedy ? nullptr : &sp_params,
                                            emitted, &n_emit, &n_dr, &n_acc, err, sizeof err) ||
                n_emit == 0u || n_emit > LING33_DSPARK_BLOCK_SIZE + 1u || n_acc >= n_emit) {
                if (!err[0]) std::snprintf(err, sizeof err, "speculative decode returned invalid count");
                char rerr[128] = "";
                (void)reset_active_session(st, rerr, sizeof rerr);
                decode_failed = true;
                fail_code = "decode_failed";
                break;
            }
            /* Record exact committed tokens (anchor_tok + n_acc accepted drafts) matching seq_pos. */
            st.active_tokens.push_back(anchor_tok);
            for (uint32_t j = 0u; j < n_acc; ++j) {
                st.active_tokens.push_back(emitted[j]);
            }
            dspark_steps++;
            dspark_emit_tot += n_emit;

            for (uint32_t j = 0u; j < n_emit && keep_going; ++j) {
                keep_going = push_emitted(emitted[j]);
            }
            next_id = emitted[n_emit - 1u];
        }
    } else {
        while (keep_going && st.active_tokens.size() < st.max_context) {
            const uint32_t fed_id = next_id;
            if (!ling33_worker_forward(st.worker, &fed_id, 1u, false,
                                       st.logits_buf.data(), nullptr, err, sizeof err)) {
                char rerr[128] = "";
                (void)reset_active_session(st, rerr, sizeof rerr);
                decode_failed = true;
                fail_code = "decode_failed";
                break;
            }
            st.active_tokens.push_back(fed_id);
            const bool tok_ok = greedy
                ? argmax_finite_f32(st.logits_buf, &next_id, err, sizeof err)
                : sample_next_token(st.logits_buf, LING33_VOCAB_SIZE, req, &rng_state, &next_id, err, sizeof err);
            if (!tok_ok) {
                char rerr[128] = "";
                (void)reset_active_session(st, rerr, sizeof rerr);
                decode_failed = true;
                fail_code = "sample_failed";
                break;
            }
            keep_going = push_emitted(next_id);
        }
    }

    /* Enforce invariant: active_tokens must match worker seq_pos and worker must be healthy. */
    {
        ling33_worker_stats wi{};
        ling33_worker_get_stats(st.worker, &wi);
        if (wi.needs_recovery || st.active_tokens.size() != wi.seq_pos) {
            char rerr[128] = "";
            (void)reset_active_session(st, rerr, sizeof rerr);
        }
    }

    if (!decode_failed) {
        ling33_stream_delta dfin;
        if (!ling33_stream_parser_finish(&sp, &dfin, err, sizeof err)) {
            decode_failed = true;
            fail_code = "parser_finish_failed";
        } else {
            emit_sse_delta(dfin);
        }
    }

    if (decode_failed) {
        st.requests_failed++;
        char rerr[128] = "";
        (void)reset_active_session(st, rerr, sizeof rerr);
        const char *emsg = err[0] ? err : "decode failed";
        if (sse_started) {
            if (client_ok) send_sse_error_and_done(cfd, "server_error", fail_code, emsg);
        } else if (!req.stream) {
            send_http_error(cfd, 500, "Internal Server Error", "server_error", fail_code, emsg);
        }
        const double t_end = now_sec();
        const double pf_s  = t_pf_end - t_pf0;
        const double dec_s = t_end - t_pf_end;
        std::fprintf(stderr,
                     "[REQ %s] stream=%d temp=%.2f think=%d prompt=%zu(cached=%u,new=%u %.2fs %.1f t/s) "
                     "gen=%u (%.2fs) ERROR=%s: %s\n",
                     comp_id, req.stream ? 1 : 0, req.temperature, copts.enable_thinking ? 1 : 0,
                     prompt_tb.count, cached_prefix, new_prompt, pf_s,
                     pf_s > 1e-6 ? static_cast<double>(new_prompt) / pf_s : 0.0,
                     gen_tokens, dec_s, fail_code, emsg);
        ling33_stream_parser_free(&sp);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }

    if (req.stream && client_ok) {
        char *frame = nullptr;
        size_t fsz = 0u;
        if (!ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint.c_str(),
                                         false, nullptr, 0u, nullptr, 0u, sp.finish_reason,
                                         true, static_cast<uint32_t>(prompt_tb.count), cached_prefix, gen_tokens,
                                         &frame, &fsz, err, sizeof err)) {
            st.requests_failed++;
            char rerr[128] = "";
            (void)reset_active_session(st, rerr, sizeof rerr);
            send_sse_error_and_done(cfd, "server_error", "serialize_failed",
                                    err[0] ? err : "failed to build final SSE chunk");
            ling33_stream_parser_free(&sp);
            ergo_token_buffer_free(&prompt_tb);
            ergo_openai_request_free(&req);
            return;
        }
        (void)send_all(cfd, frame, fsz);
        std::free(frame);
        const char *done_ev = "data: [DONE]\n\n";
        (void)send_all(cfd, done_ev, std::strlen(done_ev));
    } else if (!req.stream) {
        ergo_openai_completion comp;
        std::memset(&comp, 0, sizeof comp);
        comp.completion_id      = comp_id;
        comp.created            = created;
        comp.model              = model_name;
        comp.system_fingerprint = st.fingerprint.c_str();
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

        char *json = nullptr;
        size_t jsz = 0u;
        if (ergo_openai_build_completion_json(&comp, &json, &jsz, err, sizeof err)) {
            send_http_json(cfd, 200, "OK", json, jsz);
            std::free(json);
        } else {
            st.requests_failed++;
            send_http_error(cfd, 500, "Internal Server Error", "server_error", "serialize_failed", err);
        }
    }

    const double t_end = now_sec();
    const double pf_s  = t_pf_end - t_pf0;
    const double dec_s = t_end - t_pf_end;
    std::fprintf(stderr,
                 "[REQ %s] stream=%d temp=%.2f think=%d prompt=%zu(cached=%u,new=%u %.2fs %.1f t/s) "
                 "gen=%u (%.2fs, %.2f t/s%s%.2f/step) finish=%s\n",
                 comp_id, req.stream ? 1 : 0, req.temperature, copts.enable_thinking ? 1 : 0,
                 prompt_tb.count, cached_prefix, new_prompt, pf_s,
                 pf_s > 1e-6 ? static_cast<double>(new_prompt) / pf_s : 0.0,
                 gen_tokens, dec_s,
                 (gen_tokens > 1u && dec_s > 1e-6) ? static_cast<double>(gen_tokens - 1u) / dec_s : 0.0,
                 dspark_steps ? ", dspark=" : ", step=",
                 dspark_steps ? (static_cast<double>(dspark_emit_tot) / dspark_steps) : 1.0,
                 sp.finish_reason);

    ling33_stream_parser_free(&sp);
    ergo_token_buffer_free(&prompt_tb);
    ergo_openai_request_free(&req);
}

/* ---------------- Health, Models, and HTTP Connection Router ---------------- */

static std::string json_escape_std(const std::string &s)
{
    char *esc = nullptr;
    size_t elen = 0u;
    char dummy[64];
    if (k3_json_escape(s.data(), s.size(), &esc, &elen, dummy, sizeof dummy) && esc) {
        std::string out(esc, elen);
        std::free(esc);
        return out;
    }
    return "\"\"";
}

static void handle_health(int cfd, const server_state &st)
{
    ling33_worker_stats wi{};
    ling33_worker_get_stats(st.worker, &wi);

    const uint64_t tot_cache = wi.cache_hits + wi.cache_misses;
    const double cache_hit_pct = tot_cache ? (100.0 * static_cast<double>(wi.cache_hits) / static_cast<double>(tot_cache)) : 100.0;
    const uint64_t tot_dec = wi.decode_hits + wi.decode_misses;
    const double decode_hit_pct = tot_dec ? (100.0 * static_cast<double>(wi.decode_hits) / static_cast<double>(tot_dec)) : 100.0;
    const double dspark_acc_pct = wi.dspark_drafted
        ? (100.0 * static_cast<double>(wi.dspark_accepted) / static_cast<double>(wi.dspark_drafted))
        : 0.0;

    double vm_rss_mib = 0.0;
    long vm_swap_kib = 0;
    (void)read_proc_mem(&vm_rss_mib, &vm_swap_kib);

    const std::string emodel   = json_escape_std(st.model_id);
    const std::string evariant = json_escape_std(st.variant);
    const uint64_t ram_bytes   = compute_parked_ram_bytes(st);

    char body[1536];
    int n = std::snprintf(body, sizeof body,
                          "{\"status\":\"%s\",\"model\":%s,\"variant\":%s,"
                          "\"max_context\":%u,\"slots_per_layer\":%u,\"prefill_chunk\":%u,\"seq_pos\":%u,"
                          "\"dspark\":%s,\"dspark_mxfp4\":%s,\"dspark_p_min\":%.2f,"
                          "\"using_io_uring\":%s,\"prefix_reuse\":%s,"
                          "\"session_slots_max\":%u,\"session_slots_ram\":%zu,"
                          "\"session_ram_bytes\":%" PRIu64 ",\"session_ram_budget_bytes\":%" PRIu64 ","
                          "\"prefix_gpu_hits\":%" PRIu64 ",\"session_ram_parks\":%" PRIu64 ","
                          "\"session_ram_reloads\":%" PRIu64 ","
                          "\"cache_hit_pct\":%.2f,\"decode_hit_pct\":%.2f,\"dspark_accept_pct\":%.2f,"
                          "\"needs_recovery\":%s,\"vm_rss_mib\":%.1f,\"vm_swap_kib\":%ld,"
                          "\"requests_total\":%" PRIu64 ",\"requests_failed\":%" PRIu64 "}\n",
                          wi.needs_recovery ? "recovering" : "ok",
                          emodel.c_str(), evariant.c_str(),
                          st.max_context, wi.slots_per_layer, st.prefill_chunk, wi.seq_pos,
                          wi.dspark_enabled ? "true" : "false",
                          wi.dspark_is_mxfp4 ? "true" : "false",
                          st.dspark_p_min,
                          wi.using_io_uring ? "true" : "false",
                          st.reuse_prefix ? "true" : "false",
                          st.session_slots_max, st.parked.size(),
                          ram_bytes, st.session_ram_budget_bytes,
                          st.prefix_gpu_hits, st.session_ram_parks, st.session_ram_reloads,
                          cache_hit_pct, decode_hit_pct, dspark_acc_pct,
                          wi.needs_recovery ? "true" : "false",
                          vm_rss_mib, vm_swap_kib,
                          st.req_counter, st.requests_failed);
    if (n > 0) send_http_json(cfd, 200, "OK", body, static_cast<size_t>(n));
}

static void handle_models(int cfd, const server_state &st)
{
    const std::string emodel = json_escape_std(st.model_id);
    char body[512];
    int n = std::snprintf(body, sizeof body,
                          "{\"object\":\"list\",\"data\":[{\"id\":%s,\"object\":\"model\","
                          "\"owned_by\":\"moonshine\",\"context_length\":%u}]}\n",
                          emodel.c_str(), st.max_context);
    if (n > 0) send_http_json(cfd, 200, "OK", body, static_cast<size_t>(n));
}

static void dispatch_http_connection(int cfd, server_state &st)
{
    constexpr size_t kMaxRequestBodyBytes = 16u * 1024u * 1024u;
    http_request hreq;
    const http_read_status rstat = read_http_request(cfd, hreq, kMaxRequestBodyBytes);
    if (rstat != HTTP_READ_OK) {
        if (rstat == HTTP_READ_BAD_REQUEST) {
            send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "malformed_http",
                            "malformed HTTP request or Content-Length");
        } else if (rstat == HTTP_READ_PAYLOAD_TOO_LARGE) {
            send_http_error(cfd, 413, "Payload Too Large", "invalid_request_error", "payload_too_large",
                            "request body exceeds 16 MiB limit");
        } else if (rstat == HTTP_READ_HDR_TOO_LARGE) {
            send_http_error(cfd, 431, "Request Header Fields Too Large", "invalid_request_error",
                            "headers_too_large", "HTTP headers exceed 64 KiB limit");
        } else if (rstat == HTTP_READ_NOT_IMPLEMENTED) {
            send_http_error(cfd, 501, "Not Implemented", "invalid_request_error",
                            "chunked_unsupported", "Transfer-Encoding: chunked is not supported");
        }
        return;
    }

    if (std::strcmp(hreq.method, "OPTIONS") == 0) {
        const char *cors =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        (void)send_all(cfd, cors, std::strlen(cors));
        return;
    }

    if (std::strcmp(hreq.method, "GET") == 0 && std::strcmp(hreq.path, "/health") == 0) {
        handle_health(cfd, st);
        return;
    }

    if (!authorize_request(st.api_key, hreq)) {
        send_http_error(cfd, 401, "Unauthorized", "authentication_error", "invalid_api_key",
                        "missing or invalid Bearer API key",
                        "WWW-Authenticate: Bearer\r\n");
        return;
    }

    if (std::strcmp(hreq.method, "GET") == 0 && std::strcmp(hreq.path, "/v1/models") == 0) {
        handle_models(cfd, st);
    } else if (std::strcmp(hreq.method, "POST") == 0 && std::strcmp(hreq.path, "/v1/chat/completions") == 0) {
        handle_chat_completion(cfd, st, hreq);
    } else {
        send_http_error(cfd, 404, "Not Found", "invalid_request_error", "not_found", "unknown endpoint");
    }
}

#ifndef LING33_SERVER_TESTING
static void print_usage(const char *prog)
{
    std::fprintf(stderr,
                 "Usage: %s --bundle <dir> [options]\n"
                 "  --bundle <dir>         Moonshine Ling-3.3 bundle directory (static.ling33, experts/, tokenizer.json)\n"
                 "  --dspark <path>        Optional DSpark B=5 drafter pack (dspark-mxfp4.ling33 or dspark-bf16.ling33)\n"
                 "  --dspark-pmin <0..1>   DSpark confidence truncation threshold (default 0.0)\n"
                 "  --host <ip>            Bind IPv4 address (default 127.0.0.1)\n"
                 "  --port <1..65535>      Listen port (default 8134)\n"
                 "  --api-key <key>        Require Authorization: Bearer <key> (or set MOONSHINE_API_KEY)\n"
                 "  --model-id <name>      Advertised OpenAI model ID (default auto: ling-3.3-flash-fp8/mxfp4)\n"
                 "  --slots <1..512>       Expert cache slots per MoE layer (default 80)\n"
                 "  --ctx <1..1048576>     Max context length (default 131072)\n"
                 "  --chunk <1..1024>      Prefill chunk size (default 512; 1024 enables byte-exact paired reads)\n"
                 "  --half-life <N>        Global-DLFU cache decay half-life (default 32)\n"
                 "  --prefill-pow <1..8>   Prefill recency warming exponent (default 1)\n"
                 "  --max-layers <0..72>   Run only first N layers for debugging (default 0 = all 72)\n"
                 "  --max-tokens <N>       Default max_tokens when omitted by client (default 4096)\n"
                 "  --no-prefix-reuse      Prefill every request from token zero (disable GPU and RAM prefix reuse)\n"
                 "  --session-slots <0..32> Parked host-RAM sessions for multi-session prefix reuse (default 4)\n"
                 "  --session-ram-mib <N>  Host-RAM budget in MiB for parked sessions (default 2048)\n"
                 "  --resident-embed       Keep word_embeddings in GPU RAM instead of file-backed pread\n"
                 "  --no-direct-io         Disable O_DIRECT + io_uring for expert streaming\n"
                 "  --no-think-default     Default enable_thinking=false when omitted by client\n",
                 prog);
}
#endif

} /* namespace */

#ifndef LING33_SERVER_TESTING
int main(int argc, char **argv)
{
    ling33_server_cli_config cli;
    char err[512] = "";
    if (!parse_cli_args(argc, argv, cli, err, sizeof err)) {
        std::fprintf(stderr, "ling33_server: %s\n", err);
        print_usage(argv[0]);
        return 2;
    }
    if (cli.show_help) {
        print_usage(argv[0]);
        return 0;
    }

    const char *api_key = cli.api_key;
    if (!api_key) {
        const char *env_key = std::getenv("MOONSHINE_API_KEY");
        if (env_key && env_key[0]) api_key = env_key;
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);

    char tok_path[1024];
    std::snprintf(tok_path, sizeof tok_path, "%s/tokenizer.json", cli.worker_cfg.bundle_dir);
    ling33_tokenizer *tok = nullptr;
    if (!ling33_tokenizer_create_file(&tok, tok_path, err, sizeof err)) {
        std::fprintf(stderr, "ling33_server: tokenizer load failed (%s): %s\n", tok_path, err);
        return 1;
    }

    const double t0 = now_sec();
    ling33_worker *worker = nullptr;
    if (!ling33_worker_create(&worker, &cli.worker_cfg, err, sizeof err)) {
        std::fprintf(stderr, "ling33_server: worker create failed: %s\n", err);
        ling33_tokenizer_destroy(tok);
        return 1;
    }
    const double load_s = now_sec() - t0;

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        std::fprintf(stderr, "ling33_server: socket failed: %s\n", strerror(errno));
        ling33_worker_destroy(worker);
        ling33_tokenizer_destroy(tok);
        return 1;
    }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cli.port);
    if (inet_pton(AF_INET, cli.host, &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ling33_server: invalid bind host '%s'\n", cli.host);
        close(lfd);
        ling33_worker_destroy(worker);
        ling33_tokenizer_destroy(tok);
        return 1;
    }
    if (bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof addr) != 0 || listen(lfd, 16) != 0) {
        std::fprintf(stderr, "ling33_server: bind/listen %s:%u failed: %s\n", cli.host, cli.port, strerror(errno));
        close(lfd);
        ling33_worker_destroy(worker);
        ling33_tokenizer_destroy(tok);
        return 1;
    }

    ling33_worker_stats wi{};
    ling33_worker_get_stats(worker, &wi);
    const char *variant = "fp8";
    if (wi.mxfp4_moe_layers > 0u && wi.fp8_moe_layers == 0u)      variant = "mxfp4";
    else if (wi.mxfp4_moe_layers > 0u && wi.fp8_moe_layers > 0u)  variant = "hybrid";

    std::string default_model_id = std::string("ling-3.3-flash-") + variant;
    const char *model_id = cli.model_id ? cli.model_id : default_model_id.c_str();

    server_state st;
    st.worker                   = worker;
    st.tok                      = tok;
    st.model_id                 = model_id;
    st.variant                  = variant;
    st.fingerprint              = std::string("moonshine-ling33-") + variant;
    if (api_key && api_key[0]) st.api_key = api_key;
    st.max_context              = cli.worker_cfg.max_context;
    st.prefill_chunk            = cli.worker_cfg.prefill_chunk;
    st.default_max_tokens       = cli.default_max_tokens;
    st.dspark_p_min             = cli.worker_cfg.dspark_p_min;
    st.dspark_enabled           = wi.dspark_enabled;
    st.default_thinking         = cli.default_thinking;
    st.reuse_prefix             = cli.reuse_prefix;
    st.session_slots_max        = cli.session_slots;
    st.session_ram_budget_bytes = static_cast<uint64_t>(cli.session_ram_mib) * 1024u * 1024u;
    st.logits_buf.resize(LING33_VOCAB_SIZE);

    double rss_mib = 0.0;
    long swap_kib = 0;
    (void)read_proc_mem(&rss_mib, &swap_kib);
    std::fprintf(stderr,
                 "[ling33_server] ready in %.2fs — listening on http://%s:%u "
                 "(model=%s, variant=%s, ctx=%u, slots=%u/L, chunk=%u, dspark=%s[%s,pmin=%.2f], "
                 "io=%s, prefix_reuse=%s, sessions=1+%u[ram<=%uMiB], auth=%s, think_default=%s, VmRSS=%.0fMiB, VmSwap=%ldKiB)\n",
                 load_s, cli.host, cli.port, st.model_id.c_str(), variant,
                 st.max_context, wi.slots_per_layer, st.prefill_chunk,
                 wi.dspark_enabled ? "on" : "off",
                 wi.dspark_enabled ? (wi.dspark_is_mxfp4 ? "mxfp4" : "bf16") : "none",
                 st.dspark_p_min,
                 wi.using_io_uring ? "io_uring" : "pread",
                 st.reuse_prefix ? "on" : "off",
                 st.session_slots_max, cli.session_ram_mib,
                 st.api_key.empty() ? "off" : "bearer",
                 st.default_thinking ? "on" : "off",
                 rss_mib, swap_kib);

    while (!g_stop) {
        struct pollfd pfd;
        pfd.fd      = lfd;
        pfd.events  = POLLIN;
        pfd.revents = 0;
        int rv = poll(&pfd, 1, 250);
        if (rv <= 0) continue;

        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval rcv_tv;
        rcv_tv.tv_sec  = 30;
        rcv_tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof rcv_tv);

        dispatch_http_connection(cfd, st);
        close(cfd);
    }

    std::fprintf(stderr, "[ling33_server] shutting down cleanly\n");
    destroy_all_parked_sessions(st);
    close(lfd);
    ling33_worker_destroy(worker);
    ling33_tokenizer_destroy(tok);
    return 0;
}
#endif

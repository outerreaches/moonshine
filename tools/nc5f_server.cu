#include "ergo_openai.h"
#include "nc5f_kv_pool.h"
#include "nc5f_scheduler.h"
#include "nc5f_tokenizer.h"
#include "nc5f_vision.h"
#include "nc5f_worker.h"
extern "C" {
#include "k3_json.h"
#include "k3_sha256.h"
}

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint16_t kDefaultPort      = 8080u;
constexpr uint32_t kDefaultMaxOutput = 8192u;
constexpr uint32_t kMaxOutputCap     = 65536u;
constexpr size_t   kMaxHeaders        = 64u * 1024u;
constexpr size_t   kMaxBody           = 48u * 1024u * 1024u;
constexpr int      kSocketTimeoutSec  = 30;
constexpr int      kReadTimeoutMs     = 10000;
constexpr int      kJsonWriteTimeoutMs = 5000;
constexpr int      kSseWriteTimeoutMs = 2000;

volatile sig_atomic_t g_stop      = 0;
volatile int          g_listen_fd = -1;

void on_signal(int sig)
{
    (void)sig;
    g_stop = 1;
    if (g_listen_fd >= 0) {
        (void)shutdown(g_listen_fd, SHUT_RDWR);
    }
}

double elapsed_s(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

struct ServerConfig {
    nc5f_worker_config worker;
    const char        *mmproj_path;
    bool               mmproj_stream;
    const char        *host;
    const char        *api_key;
    const char        *model_id;
    const char        *reasoning_effort;
    uint16_t           port;
    uint32_t           max_output_tokens;
    uint32_t           mtp_k;
    bool               mtp_k_set;
    bool               prefix_reuse;
    uint32_t           max_queue;
    uint32_t           decode_per_prefill_chunk;
    bool               preempt_enabled;
};

struct HttpRequest {
    char   method[16];
    char   path[2048];
    char  *body;
    size_t body_size;
    char  *authorization;
};

void http_request_free(HttpRequest *r)
{
    if (!r) return;
    free(r->body);
    free(r->authorization);
    memset(r, 0, sizeof *r);
}

struct ActiveRequest;

struct HealthSnapshot {
    uint32_t       seq_pos;
    uint32_t       active_batch;
    uint32_t       queue_depth;
    uint64_t       prefill_preemptions;
    nc5f_kv_stats  kv;
    uint64_t       cache_hits;
    uint64_t       cache_misses;
};

struct VisionMetaEntry {
    uint8_t  sha256[32];
    uint32_t n_tokens;
    uint64_t last_use;
};

static constexpr size_t kVisionMetaCacheCap = 64u;

struct ServerState {
    ServerConfig         cfg;
    nc5f_tokenizer      *tok;
    nc5f_worker         *worker;
    nc5f_vision         *vision;
    char                 system_fingerprint[128];

    pthread_mutex_t      mu;
    pthread_cond_t       cv;
    nc5f_scheduler       sched;
    HealthSnapshot       health;
    bool                 ready;
    bool                 quarantined;
    uint64_t             completion_seq;
    uint64_t             requests_served;
    uint64_t             total_prompt_tokens;
    uint64_t             total_cached_tokens;
    uint64_t             prefix_reuse_hits;
    uint64_t             total_completion_tokens;
    uint64_t             vision_images_encoded;
    uint64_t             vision_prefix_reuse_hits;

    /* Worker-thread-only LRU metadata table: image_sha256 -> Pixtral n_tokens (2.5 KiB, 0 embedding RAM). */
    VisionMetaEntry      vision_meta_cache[kVisionMetaCacheCap];
    size_t               vision_meta_count;
    uint64_t             vision_meta_seq;

    std::deque<ActiveRequest *> incoming;
};

static bool vision_meta_lookup(ServerState *st, const uint8_t sha256[32], uint32_t *out_n_tokens)
{
    for (size_t i = 0u; i < st->vision_meta_count; ++i) {
        if (memcmp(st->vision_meta_cache[i].sha256, sha256, 32u) == 0) {
            st->vision_meta_cache[i].last_use = ++st->vision_meta_seq;
            if (out_n_tokens) *out_n_tokens = st->vision_meta_cache[i].n_tokens;
            return true;
        }
    }
    return false;
}

static void vision_meta_record(ServerState *st, const uint8_t sha256[32], uint32_t n_tokens)
{
    if (n_tokens == 0u) return;
    for (size_t i = 0u; i < st->vision_meta_count; ++i) {
        if (memcmp(st->vision_meta_cache[i].sha256, sha256, 32u) == 0) {
            st->vision_meta_cache[i].n_tokens = n_tokens;
            st->vision_meta_cache[i].last_use = ++st->vision_meta_seq;
            return;
        }
    }
    size_t dst = st->vision_meta_count;
    if (dst < kVisionMetaCacheCap) {
        st->vision_meta_count++;
    } else {
        dst = 0u;
        for (size_t i = 1u; i < kVisionMetaCacheCap; ++i) {
            if (st->vision_meta_cache[i].last_use < st->vision_meta_cache[dst].last_use) dst = i;
        }
    }
    memcpy(st->vision_meta_cache[dst].sha256, sha256, 32u);
    st->vision_meta_cache[dst].n_tokens = n_tokens;
    st->vision_meta_cache[dst].last_use = ++st->vision_meta_seq;
}

/* ---------------- Socket & HTTP I/O helpers ---------------- */

int64_t monotonic_ms()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000L);
}

bool write_all_fd_timeout(int fd, const void *buf, size_t n, int timeout_ms)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    const int64_t deadline = monotonic_ms() + (int64_t)timeout_ms;
    while (sent < n) {
        const int64_t rem = deadline - monotonic_ms();
        if (rem <= 0) return false;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        const int pr = poll(&pfd, 1, (int)rem);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) return false;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        ssize_t w = send(fd, p + sent, n - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (w == 0) return false;
        sent += (size_t)w;
    }
    return true;
}

bool write_all_fd(int fd, const void *buf, size_t n)
{
    return write_all_fd_timeout(fd, buf, n, kJsonWriteTimeoutMs);
}

ssize_t recv_with_deadline(int fd, void *buf, size_t cap, int64_t deadline_ms, bool *out_timed_out)
{
    if (out_timed_out) *out_timed_out = false;
    for (;;) {
        const int64_t rem = deadline_ms - monotonic_ms();
        if (rem <= 0) {
            if (out_timed_out) *out_timed_out = true;
            return -1;
        }
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int pr = poll(&pfd, 1, (int)rem);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) {
            if (out_timed_out) *out_timed_out = true;
            return -1;
        }
        ssize_t n = recv(fd, buf, cap, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return -1;
        }
        return n;
    }
}

bool client_disconnected(int fd)
{
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    pfd.revents = 0;
    const int r = poll(&pfd, 1, 0);
    if (r < 0) return errno != EINTR;
    if (r == 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char b = 0;
        ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
}

void send_http_json(int fd, int status, const char *status_text,
                    const char *body, size_t body_len)
{
    char hdr[512];
    const int n = snprintf(
        hdr, sizeof hdr,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n"
        "\r\n",
        status, status_text, body_len);
    if (n > 0) {
        (void)write_all_fd(fd, hdr, (size_t)n);
        if (body && body_len > 0u) (void)write_all_fd(fd, body, body_len);
    }
}

void send_http_cors_options(int fd)
{
    static const char kResp[] =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n"
        "\r\n";
    (void)write_all_fd(fd, kResp, sizeof(kResp) - 1u);
}

void send_http_error(int fd, int status, const char *status_text,
                     const char *type, const char *code, const char *msg)
{
    char *json = NULL;
    size_t len = 0u;
    if (ergo_openai_build_error_json(type, code, msg, &json, &len)) {
        send_http_json(fd, status, status_text, json, len);
        free(json);
    } else {
        static const char kFallback[] = "{\"error\":{\"message\":\"internal error\"}}";
        send_http_json(fd, status, status_text, kFallback, sizeof(kFallback) - 1u);
    }
}

void send_sse_error_and_done(int fd, const char *type, const char *code, const char *msg)
{
    char *json = NULL;
    size_t len = 0u;
    std::string payload;
    if (ergo_openai_build_error_json(type, code, msg, &json, &len) && json) {
        payload.reserve(len + 32u);
        payload.append("data: ");
        payload.append(json, len);
        payload.append("\n\ndata: [DONE]\n\n");
        free(json);
    } else {
        payload = "data: {\"error\":{\"message\":\"internal error\"}}\n\ndata: [DONE]\n\n";
    }
    (void)write_all_fd_timeout(fd, payload.data(), payload.size(), kSseWriteTimeoutMs);
}

bool send_sse_headers(int fd)
{
    static const char kHdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n"
        "\r\n";
    return write_all_fd_timeout(fd, kHdr, sizeof(kHdr) - 1u, kSseWriteTimeoutMs);
}

bool read_http_request(int fd, HttpRequest *req, int *out_err_status)
{
    memset(req, 0, sizeof *req);
    *out_err_status = 400;

    char *buf = (char *)malloc(kMaxHeaders + 1u);
    if (!buf) { *out_err_status = 500; return false; }
    const int64_t deadline_ms = monotonic_ms() + (int64_t)kReadTimeoutMs;
    size_t got = 0u;
    char *hdr_end = NULL;
    while (got < kMaxHeaders) {
        bool timed_out = false;
        ssize_t n = recv_with_deadline(fd, buf + got, kMaxHeaders - got, deadline_ms, &timed_out);
        if (n <= 0) {
            if (timed_out) *out_err_status = 408;
            free(buf);
            return false;
        }
        got += (size_t)n;
        buf[got] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
        if (hdr_end) break;
    }
    if (!hdr_end) {
        free(buf);
        *out_err_status = 431;
        return false;
    }
    const size_t hdr_len = (size_t)(hdr_end - buf) + 4u;

    char *line_end = strstr(buf, "\r\n");
    if (!line_end) { free(buf); return false; }
    *line_end = '\0';
    char ver[32];
    if (sscanf(buf, "%15s %2047s %31s", req->method, req->path, ver) != 3) {
        free(buf);
        return false;
    }
    char *q = strchr(req->path, '?');
    if (q) *q = '\0';

    size_t content_length = 0u;
    char *p = line_end + 2u;
    while (p < hdr_end) {
        char *next = strstr(p, "\r\n");
        if (!next) break;
        *next = '\0';
        if (strncasecmp(p, "Content-Length:", 15) == 0) {
            content_length = strtoull(p + 15, NULL, 10);
        } else if (strncasecmp(p, "Authorization:", 14) == 0) {
            const char *v = p + 14;
            while (*v == ' ' || *v == '\t') v++;
            free(req->authorization);
            req->authorization = strdup(v);
        }
        p = next + 2u;
    }

    if (content_length > kMaxBody) {
        free(buf);
        http_request_free(req);
        *out_err_status = 413;
        return false;
    }
    if (content_length > 0u) {
        req->body = (char *)malloc(content_length + 1u);
        if (!req->body) {
            free(buf);
            http_request_free(req);
            *out_err_status = 500;
            return false;
        }
        const size_t already = got - hdr_len;
        const size_t take = already < content_length ? already : content_length;
        if (take > 0u) memcpy(req->body, buf + hdr_len, take);
        size_t pos = take;
        while (pos < content_length) {
            bool timed_out = false;
            ssize_t n = recv_with_deadline(fd, req->body + pos, content_length - pos, deadline_ms, &timed_out);
            if (n <= 0) {
                if (timed_out) *out_err_status = 408;
                free(buf);
                http_request_free(req);
                return false;
            }
            pos += (size_t)n;
        }
        req->body[content_length] = '\0';
        req->body_size = content_length;
    }
    free(buf);
    return true;
}

bool check_auth(const ServerConfig *cfg, const HttpRequest *req)
{
    if (!cfg->api_key || cfg->api_key[0] == '\0') return true;
    if (!req->authorization || strncmp(req->authorization, "Bearer ", 7u) != 0) {
        return false;
    }
    return strcmp(req->authorization + 7u, cfg->api_key) == 0;
}

/* ---------------- Base64 + Fail-Closed Multimodal Extractor ---------------- */

bool decode_base64(const char *src, size_t src_len, std::vector<uint8_t> &out, size_t max_bytes)
{
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((src_len * 3u) / 4u + 4u);
    uint32_t acc = 0u;
    int bits = 0;
    for (size_t i = 0u; i < src_len; ++i) {
        const uint8_t c = static_cast<uint8_t>(src[i]);
        if (c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
        const int8_t v = kDec[c];
        if (v == -2) break; /* padding '=' */
        if (v < 0) return false;
        acc = (acc << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_bytes) return false;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return !out.empty();
}

struct JsonSpanReplace {
    size_t      start;
    size_t      end;
    std::string replacement;
};

/*
 * Scans OpenAI messages[*].content arrays for {"type":"image_url",...} parts.
 * Validates fail-closed data:image/...;base64,... URLs (no network/file access),
 * decodes image bytes, and rewrites each image part to a unique private marker text
 * part so ergo_openai_parse_request can parse the full request cleanly.
 */
bool extract_multimodal_images(const char                         *body,
                               size_t                              body_len,
                               bool                                vision_enabled,
                               uint64_t                            nonce,
                               std::string                        &out_body,
                               std::string                        &out_marker_prefix,
                               std::vector<std::vector<uint8_t>>  &out_images,
                               char                               *error,
                               size_t                              error_size)
{
    out_body.clear();
    out_marker_prefix.clear();
    out_images.clear();

    /* Fast path for text-only requests. */
    if (!body || body_len == 0u || (!strstr(body, "image_url") && !strstr(body, "\"image\""))) {
        return true;
    }

    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, body, body_len, error, error_size)) {
        k3_json_document_free(&doc);
        return false;
    }
    if (doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        return true;
    }

    const int32_t msgs_tok = k3_json_object_get(&doc, doc.root, "messages");
    if (msgs_tok < 0 || doc.tokens[msgs_tok].type != K3_JSON_ARRAY) {
        k3_json_document_free(&doc);
        return true;
    }

    /* Generate a per-request private marker prefix guaranteed absent from raw body. */
    char pfx[64];
    uint64_t salt = nonce ^ UINT64_C(0x9e3779b97f4a7c15);
    for (;;) {
        snprintf(pfx, sizeof pfx, "@@NC5FIMG_%016llx_", (unsigned long long)salt);
        if (strstr(body, pfx) == NULL) break;
        salt = salt * UINT64_C(6364136223846793005) + 1u;
    }

    constexpr size_t kMaxImagesPerReq = 16u;
    constexpr size_t kMaxImageBytes   = 24u * 1024u * 1024u;
    std::vector<JsonSpanReplace> reps;

    const size_t n_msgs = doc.tokens[msgs_tok].size;
    for (size_t mi = 0u; mi < n_msgs; ++mi) {
        const int32_t m_tok = k3_json_array_get(&doc, msgs_tok, mi);
        if (m_tok < 0 || doc.tokens[m_tok].type != K3_JSON_OBJECT) continue;
        const int32_t c_tok = k3_json_object_get(&doc, m_tok, "content");
        if (c_tok < 0 || doc.tokens[c_tok].type != K3_JSON_ARRAY) continue;

        const size_t n_parts = doc.tokens[c_tok].size;
        for (size_t pi = 0u; pi < n_parts; ++pi) {
            const int32_t part = k3_json_array_get(&doc, c_tok, pi);
            if (part < 0 || doc.tokens[part].type != K3_JSON_OBJECT) continue;
            const int32_t type_tok = k3_json_object_get(&doc, part, "type");
            if (type_tok < 0) continue;
            const bool is_img = k3_json_string_equal(&doc, type_tok, "image_url") ||
                                k3_json_string_equal(&doc, type_tok, "image");
            if (!is_img) continue;

            if (!vision_enabled) {
                snprintf(error, error_size, "vision not enabled on this server (start with --mmproj <path>)");
                k3_json_document_free(&doc);
                return false;
            }
            if (out_images.size() >= kMaxImagesPerReq) {
                snprintf(error, error_size, "too many images in request (max %zu)", kMaxImagesPerReq);
                k3_json_document_free(&doc);
                return false;
            }

            const int32_t iu_tok = k3_json_object_get(&doc, part, "image_url");
            int32_t url_tok = -1;
            if (iu_tok >= 0 && doc.tokens[iu_tok].type == K3_JSON_OBJECT) {
                url_tok = k3_json_object_get(&doc, iu_tok, "url");
            } else if (iu_tok >= 0 && doc.tokens[iu_tok].type == K3_JSON_STRING) {
                url_tok = iu_tok;
            } else {
                url_tok = k3_json_object_get(&doc, part, "url");
            }
            if (url_tok < 0 || doc.tokens[url_tok].type != K3_JSON_STRING) {
                snprintf(error, error_size, "image_url part missing string url");
                k3_json_document_free(&doc);
                return false;
            }

            char *url = NULL;
            if (!k3_json_string_dup(&doc, url_tok, &url, error, error_size) || !url) {
                k3_json_document_free(&doc);
                return false;
            }
            const bool is_data_img = (strncmp(url, "data:image/", 11u) == 0);
            const char *b64_tag = is_data_img ? strstr(url, ";base64,") : NULL;
            if (!is_data_img || !b64_tag) {
                free(url);
                snprintf(error, error_size, "only data:image/...;base64,... image_url payloads are supported");
                k3_json_document_free(&doc);
                return false;
            }
            const char *b64 = b64_tag + 8u;
            std::vector<uint8_t> raw_img;
            const bool dec_ok = decode_base64(b64, strlen(b64), raw_img, kMaxImageBytes);
            free(url);
            if (!dec_ok) {
                snprintf(error, error_size, "invalid or oversized base64 image payload");
                k3_json_document_free(&doc);
                return false;
            }

            const size_t img_idx = out_images.size();
            out_images.push_back(std::move(raw_img));
            char repl[160];
            snprintf(repl, sizeof repl, "{\"type\":\"text\",\"text\":\"%s%zu@\"}", pfx, img_idx);
            reps.push_back({ doc.tokens[part].start, doc.tokens[part].end, std::string(repl) });
        }
    }
    k3_json_document_free(&doc);

    if (reps.empty()) return true;

    std::sort(reps.begin(), reps.end(),
              [](const JsonSpanReplace &a, const JsonSpanReplace &b) { return a.start > b.start; });
    out_body.assign(body, body_len);
    for (const auto &r : reps) {
        out_body.replace(r.start, r.end - r.start, r.replacement);
    }
    out_marker_prefix = pfx;
    return true;
}

/* ---------------- UTF-8 safe split helper for SSE streaming ---------------- */

size_t utf8_complete_prefix(const std::string &s)
{
    const size_t n = s.size();
    if (n == 0u) return 0u;
    /* Scan back up to 3 trailing bytes for an incomplete multibyte lead byte. */
    size_t back = (n < 4u) ? n : 4u;
    for (size_t k = 1u; k <= back; ++k) {
        const uint8_t c = (uint8_t)s[n - k];
        if (c < 0x80u) return n; /* ASCII ends cleanly */
        if ((c & 0xC0u) != 0x80u) {
            /* Found lead byte at index (n - k) */
            size_t need = 1u;
            if ((c & 0xE0u) == 0xC0u)      need = 2u;
            else if ((c & 0xF0u) == 0xE0u) need = 3u;
            else if ((c & 0xF8u) == 0xF0u) need = 4u;
            return (k >= need) ? n : (n - k);
        }
    }
    return n;
}

/* ---------------- Mistral 5 Flash Unified Streaming + Buffered JSON Emitter ---------------- */

struct StreamEmitter {
    const nc5f_tokenizer     *tok;
    const ergo_openai_request *req;
    int                       fd;
    bool                      sse_started;
    const char               *comp_id;
    time_t                    created;
    const char               *model_name;
    const char               *fingerprint;

    enum State { ST_CONTENT = 0, ST_THINK, ST_TOOL_NAME, ST_TOOL_CALL_ID, ST_TOOL_ARGS };
    State                     state;
    std::string               utf8_reason;
    std::string               content_buf; /* holds UTF-8 + stop-seq holdback */
    std::string               tc_name;
    std::string               tc_args;
    std::string               full_reasoning;
    std::string               full_content;
    std::vector<std::string>  tool_call_jsons;
    size_t                    max_stop_len;
    size_t                    tool_idx;
    bool                      in_think;
    bool                      stopped;
    bool                      write_failed;
    const char               *finish_reason;
    std::vector<uint32_t>     gen_ids;

    void init(const nc5f_tokenizer *t, const ergo_openai_request *r, int client_fd,
              bool sse, const char *cid, time_t cr, const char *mname, const char *fp)
    {
        tok = t; req = r; fd = client_fd; sse_started = sse;
        comp_id = cid; created = cr; model_name = mname; fingerprint = fp;
        state = ST_CONTENT;
        utf8_reason.clear();
        content_buf.clear();
        tc_name.clear();
        tc_args.clear();
        full_reasoning.clear();
        full_content.clear();
        tool_call_jsons.clear();
        tool_idx = 0u;
        in_think = false;
        stopped = false;
        write_failed = false;
        finish_reason = "length";
        max_stop_len = 0u;
        if (req) {
            for (size_t i = 0u; i < req->stop_count; ++i) {
                if (req->stop_seqs[i]) {
                    const size_t sl = strlen(req->stop_seqs[i]);
                    if (sl > max_stop_len) max_stop_len = sl;
                }
            }
        }
    }

    static std::string trim_ascii(const std::string &s)
    {
        size_t a = 0u;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
        size_t b = s.size();
        while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n')) b--;
        return s.substr(a, b - a);
    }

    static bool is_declared_tool(const ergo_openai_request *r, const std::string &name)
    {
        if (!r || r->tool_choice == ERGO_TOOL_CHOICE_NONE) return false;
        if (!r->tool_names || r->tool_name_count == 0u || name.empty()) return false;
        for (size_t i = 0u; i < r->tool_name_count; ++i) {
            if (r->tool_names[i] && name == r->tool_names[i]) return true;
        }
        return false;
    }

    void emit_sse_delta(const char *r_ptr, size_t r_len, const char *c_ptr, size_t c_len)
    {
        if (r_ptr && r_len > 0u) full_reasoning.append(r_ptr, r_len);
        if (c_ptr && c_len > 0u) full_content.append(c_ptr, c_len);
        if (!sse_started || write_failed) return;
        if (r_len == 0u && c_len == 0u) return;
        char *f = NULL; size_t fl = 0u; char err[128];
        if (ergo_openai_build_sse_chunk(comp_id, created, model_name, fingerprint,
                                        false, r_ptr, r_len, c_ptr, c_len,
                                        NULL, false, 0u, 0u, 0u, &f, &fl, err, sizeof err)) {
            if (!write_all_fd_timeout(fd, f, fl, kSseWriteTimeoutMs)) {
                write_failed = true;
                stopped = true;
            }
            free(f);
        }
    }

    void flush_reasoning(bool force_all)
    {
        if (utf8_reason.empty()) return;
        const size_t n = force_all ? utf8_reason.size() : utf8_complete_prefix(utf8_reason);
        if (n > 0u) {
            emit_sse_delta(utf8_reason.data(), n, NULL, 0u);
            utf8_reason.erase(0u, n);
        }
    }

    void flush_content(bool force_all)
    {
        if (content_buf.empty()) return;
        if (force_all) {
            emit_sse_delta(NULL, 0u, content_buf.data(), content_buf.size());
            content_buf.clear();
            return;
        }
        const size_t hold = (max_stop_len > 1u) ? (max_stop_len - 1u) : 0u;
        if (content_buf.size() <= hold) return;
        const size_t avail = content_buf.size() - hold;
        std::string head = content_buf.substr(0u, avail);
        const size_t valid = utf8_complete_prefix(head);
        if (valid > 0u) {
            emit_sse_delta(NULL, 0u, content_buf.data(), valid);
            content_buf.erase(0u, valid);
        }
    }

    void flush_tool_call(bool call_terminated)
    {
        const std::string clean_name = trim_ascii(tc_name);
        const std::string clean_args = trim_ascii(tc_args);
        /* Require: terminated outside [THINK], explicit [ARGS] state, declared tool name,
         * and explicit non-empty complete JSON object (explicit "{}" works; missing args rejected). */
        if (call_terminated && !in_think && state == ST_TOOL_ARGS &&
            !clean_args.empty() && is_declared_tool(req, clean_name)) {
            char dummy[64];
            k3_json_document doc;
            memset(&doc, 0, sizeof doc);
            const bool args_ok = k3_json_parse(&doc, clean_args.data(), clean_args.size(), dummy, sizeof dummy) &&
                                 doc.root >= 0 &&
                                 doc.tokens[doc.root].type == K3_JSON_OBJECT;
            k3_json_document_free(&doc);

            if (args_ok) {
                char *name_esc = NULL; size_t nlen = 0u;
                if (k3_json_escape(clean_name.data(), clean_name.size(), &name_esc, &nlen, dummy, sizeof dummy)) {
                    std::string tc_json = "{\"name\":";
                    tc_json.append(name_esc, nlen);
                    tc_json.append(",\"arguments\":");
                    free(name_esc);
                    tc_json.append(clean_args);
                    tc_json.push_back('}');

                    tool_call_jsons.push_back(tc_json);
                    if (sse_started && !write_failed) {
                        char *f = NULL; size_t fl = 0u; char err[128];
                        if (ergo_openai_build_sse_tool_call_chunk(
                                comp_id, created, model_name, fingerprint,
                                tool_idx, tc_json.c_str(), &f, &fl, err, sizeof err)) {
                            if (!write_all_fd_timeout(fd, f, fl, kSseWriteTimeoutMs)) {
                                write_failed = true;
                                stopped = true;
                            }
                            free(f);
                        }
                    }
                    tool_idx++;
                }
            }
        }
        tc_name.clear();
        tc_args.clear();
    }

    void check_stop_sequences()
    {
        if (!req || req->stop_count == 0u || content_buf.empty()) return;
        size_t best_pos = std::string::npos;
        for (size_t i = 0u; i < req->stop_count; ++i) {
            if (!req->stop_seqs[i] || !req->stop_seqs[i][0]) continue;
            const size_t pos = content_buf.find(req->stop_seqs[i]);
            if (pos != std::string::npos && pos < best_pos) {
                best_pos = pos;
            }
        }
        if (best_pos != std::string::npos) {
            if (best_pos > 0u) {
                emit_sse_delta(NULL, 0u, content_buf.data(), best_pos);
            }
            content_buf.clear();
            stopped = true;
            finish_reason = "stop";
        }
    }

    void push_token(uint32_t id)
    {
        if (stopped) return;
        gen_ids.push_back(id);

        if (id == NC5F_TOKEN_EOS) {
            if (in_think) flush_reasoning(true);
            else if (state == ST_CONTENT) flush_content(true);
            else flush_tool_call(true);
            stopped = true;
            finish_reason = (tool_idx > 0u) ? "tool_calls" : "stop";
            return;
        }
        if (id == NC5F_TOKEN_THINK) {
            if (!in_think) {
                if (state == ST_CONTENT) flush_content(true);
                else if (state >= ST_TOOL_NAME) flush_tool_call(true);
                tc_name.clear();
                tc_args.clear();
            }
            in_think = true;
            state = ST_THINK;
            return;
        }
        if (id == NC5F_TOKEN_THINK_END) {
            if (in_think) flush_reasoning(true);
            in_think = false;
            /* Discard any incomplete tool call buffers on an unmatched [/THINK] boundary. */
            tc_name.clear();
            tc_args.clear();
            state = ST_CONTENT;
            return;
        }
        /* Suppress tool dispatch completely while inside [THINK] ... [/THINK].
         * Outside reasoning, always consume [TOOL_CALLS]/[CALL_ID]/[ARGS] structurally even when
         * tool_choice="none" or no tools are declared, so stray tool syntax never leaks into content. */
        if (id == NC5F_TOKEN_TOOL_CALLS) {
            if (in_think) return;
            if (state == ST_CONTENT) flush_content(true);
            else if (state >= ST_TOOL_NAME) flush_tool_call(true);
            tc_name.clear();
            tc_args.clear();
            state = ST_TOOL_NAME;
            return;
        }
        if (id == NC5F_TOKEN_CALL_ID) {
            if (!in_think && state == ST_TOOL_NAME) state = ST_TOOL_CALL_ID;
            return;
        }
        if (id == NC5F_TOKEN_ARGS) {
            if (!in_think && (state == ST_TOOL_NAME || state == ST_TOOL_CALL_ID)) state = ST_TOOL_ARGS;
            return;
        }

        const uint8_t *piece = NULL;
        size_t psz = 0u;
        bool is_sp = false;
        if (!nc5f_tokenizer_piece(tok, id, &piece, &psz, &is_sp) || is_sp || psz == 0u) {
            return;
        }

        if (state == ST_THINK) {
            utf8_reason.append((const char *)piece, psz);
            flush_reasoning(false);
        } else if (state == ST_TOOL_NAME) {
            tc_name.append((const char *)piece, psz);
        } else if (state == ST_TOOL_ARGS) {
            tc_args.append((const char *)piece, psz);
        } else if (state == ST_CONTENT) {
            content_buf.append((const char *)piece, psz);
            check_stop_sequences();
            if (!stopped) flush_content(false);
        }
    }

    void finalize_stream()
    {
        if (in_think) flush_reasoning(true);
        else if (state == ST_CONTENT) flush_content(true);
        else if (state >= ST_TOOL_NAME) flush_tool_call(false);
        /* Preserve finish_reason="length" whenever generation stopped without EOS/stop-seq. */
    }
};

/* ---------------- Multi-Slot ActiveRequest Container ---------------- */

struct ActiveRequest {
    uint64_t                        req_id = 0u;
    int                             fd = -1;
    bool                            sse_started = false;
    ergo_openai_request             req{};
    std::string                     effort;
    std::string                     json_schema;
    std::string                     img_marker_prefix;
    std::vector<std::vector<uint8_t>> raw_images;
    std::vector<nc5f_vision_span>   vision_spans;
    std::vector<uint8_t>            img_encoded;
    uint32_t                        imgs_encoded_count = 0u;
    uint32_t                        imgs_reused_count = 0u;
    std::vector<nc5f_vision_output> vis_outs;
    const uint16_t                **embd_overrides = NULL;
    ergo_token_buffer               prompt = { NULL, 0u, 0u };
    bool                            prompt_rendered = false;

    uint32_t                        max_gen = 0u;
    time_t                          created = 0;
    char                            comp_id[64]{};
    std::string                     model_name;
    nc5f_sample_params              sparams{};
    bool                            greedy = true;
    bool                            use_mtp = false;

    uint32_t                        slot_id = 0u;
    bool                            has_slot = false;
    uint32_t                        reused_len = 0u;
    uint32_t                        done_tokens = 0u;
    uint32_t                        first_tok = 0u;
    float                           first_logit = 0.0f;
    uint32_t                        last_tok = 0u;
    StreamEmitter                   em{};
    bool                            em_inited = false;

    struct timespec                 t_admit{};
    struct timespec                 t_dec0{};
    struct timespec                 t_last_ka{};
    double                          vis_ms = 0.0;
    double                          pf_active_s = 0.0;
    uint32_t                        pf_chunks = 0u;
    uint64_t                        pf_misses = 0u;
    uint64_t                        mtp_drafted = 0u;
    uint64_t                        mtp_accepted = 0u;
    uint64_t                        dec_hits = 0u;
    uint64_t                        dec_misses = 0u;

    void free_vision_payloads()
    {
        free(embd_overrides);
        embd_overrides = NULL;
        for (auto &vo : vis_outs) nc5f_vision_output_free(&vo);
        vis_outs.clear();
    }

    ~ActiveRequest()
    {
        free_vision_payloads();
        ergo_token_buffer_free(&prompt);
        ergo_openai_request_free(&req);
        if (fd >= 0) { close(fd); fd = -1; }
    }
};

void refresh_health_snapshot(ServerState *st)
{
    ergo_expert_cache_stats cs{};
    nc5f_worker_cache_stats(st->worker, &cs);
    nc5f_kv_stats kvs{};
    nc5f_worker_get_kv_stats(st->worker, &kvs);
    const uint32_t sp = nc5f_worker_seq_pos(st->worker);

    pthread_mutex_lock(&st->mu);
    st->health.seq_pos = sp;
    st->health.kv = kvs;
    st->health.cache_hits = cs.hits;
    st->health.cache_misses = cs.misses;
    st->health.active_batch = nc5f_scheduler_active_count(&st->sched);
    st->health.queue_depth = nc5f_scheduler_queue_depth(&st->sched);
    st->health.prefill_preemptions = st->sched.total_preemptions;
    pthread_mutex_unlock(&st->mu);
}

/* Extract Mistral-specific optional fields (reasoning_effort, json_schema) from request JSON. */
void extract_mistral_extras(const char *json, size_t json_size,
                            const char *default_effort,
                            bool        enable_thinking,
                            std::string &out_effort,
                            std::string &out_json_schema)
{
    out_effort = default_effort ? default_effort : "high";
    out_json_schema.clear();

    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    char dummy[64];
    if (!k3_json_parse(&doc, json, json_size, dummy, sizeof dummy) ||
        doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        return;
    }

    bool saw_effort = false;
    const int32_t re_tok = k3_json_object_get(&doc, doc.root, "reasoning_effort");
    if (re_tok >= 0 && doc.tokens[re_tok].type == K3_JSON_STRING) {
        char *s = NULL;
        if (k3_json_string_dup(&doc, re_tok, &s, dummy, sizeof dummy) && s) {
            if (strcmp(s, "low") == 0 || strcmp(s, "high") == 0 || strcmp(s, "max") == 0) {
                out_effort = s;
                saw_effort = true;
            }
            free(s);
        }
    }
    if (!saw_effort && !enable_thinking) {
        out_effort = "low";
    }

    const int32_t rf_tok = k3_json_object_get(&doc, doc.root, "response_format");
    if (rf_tok >= 0 && doc.tokens[rf_tok].type == K3_JSON_OBJECT) {
        const int32_t js_tok = k3_json_object_get(&doc, rf_tok, "json_schema");
        if (js_tok >= 0 && doc.tokens[js_tok].type == K3_JSON_OBJECT) {
            const int32_t sc_tok = k3_json_object_get(&doc, js_tok, "schema");
            const int32_t use_tok = (sc_tok >= 0) ? sc_tok : js_tok;
            const size_t st = doc.tokens[use_tok].start;
            const size_t en = doc.tokens[use_tok].end;
            if (en > st) out_json_schema.assign(doc.source + st, en - st);
        }
    }
    k3_json_document_free(&doc);
}

/* ---------------- HTTP Route Handlers ---------------- */

void handle_health(int fd, ServerState *st)
{
    const double rss_gib = (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0);
    const uint64_t swap_kib = nc5f_worker_vm_swap_kib();

    pthread_mutex_lock(&st->mu);
    const bool ready = st->ready && !st->quarantined;
    const char *phase = st->quarantined ? "quarantined"
                                        : nc5f_scheduler_phase_name(&st->sched);
    const HealthSnapshot hs = st->health;
    const uint32_t qdepth = nc5f_scheduler_queue_depth(&st->sched);
    const uint32_t abatch = nc5f_scheduler_active_count(&st->sched);
    const uint32_t dbatch = nc5f_scheduler_decoding_count(&st->sched);
    const bool inflight = (abatch > 0u || qdepth > 0u);
    const uint64_t reqs = st->requests_served;
    const uint64_t ptoks = st->total_prompt_tokens;
    const uint64_t cached_toks = st->total_cached_tokens;
    const uint64_t phits = st->prefix_reuse_hits;
    const uint64_t ctoks = st->total_completion_tokens;
    const uint64_t vimgs = st->vision_images_encoded;
    const uint64_t vhits = st->vision_prefix_reuse_hits;
    const uint64_t pree = st->sched.total_preemptions;
    pthread_mutex_unlock(&st->mu);

    const uint64_t total_lookups = hs.cache_hits + hs.cache_misses;
    const double hit_rate = total_lookups ? (100.0 * (double)hs.cache_hits / (double)total_lookups) : 0.0;

    char body[3584];
    const int n = snprintf(
        body, sizeof body,
        "{"
        "\"ready\":%s,"
        "\"phase\":\"%s\","
        "\"inflight\":%s,"
        "\"model\":\"%s\","
        "\"max_context\":%u,"
        "\"seq_pos\":%u,"
        "\"slots_per_layer\":%u,"
        "\"prefill_chunk\":%u,"
        "\"static_q8\":%s,"
        "\"mzg2\":%s,"
        "\"mtp\":%s,"
        "\"mtp_k\":%u,"
        "\"vision\":%s,"
        "\"vision_stream\":%s,"
        "\"prefix_reuse\":%s,"
        "\"shortcut_prefetch\":%s,"
        "\"requests_served\":%llu,"
        "\"total_prompt_tokens\":%llu,"
        "\"total_cached_tokens\":%llu,"
        "\"prefix_reuse_hits\":%llu,"
        "\"total_completion_tokens\":%llu,"
        "\"vision_images_encoded\":%llu,"
        "\"vision_prefix_reuse_hits\":%llu,"
        "\"cache_hits\":%llu,"
        "\"cache_misses\":%llu,"
        "\"cache_hit_pct\":%.2f,"
        "\"vm_rss_gib\":%.3f,"
        "\"vm_swap_kib\":%llu,"
        "\"kv_slots_total\":%u,"
        "\"kv_slots_active\":%u,"
        "\"kv_slots_parked\":%u,"
        "\"kv_pages_used\":%u,"
        "\"kv_pages_total\":%u,"
        "\"kv_pages_shared\":%u,"
        "\"kv_radix_dedup_hits\":%llu,"
        "\"kv_cow_detaches\":%llu,"
        "\"active_batch\":%u,"
        "\"decoding_batch\":%u,"
        "\"max_batch\":%u,"
        "\"queue_depth\":%u,"
        "\"prefill_preemptions\":%llu,"
        "\"slot_evictions\":%llu"
        "}",
        ready ? "true" : "false",
        phase,
        inflight ? "true" : "false",
        st->cfg.model_id,
        nc5f_worker_max_context(st->worker),
        hs.seq_pos,
        st->cfg.worker.slots_per_layer,
        st->cfg.worker.prefill_chunk_size,
        nc5f_worker_is_static_q8(st->worker) ? "true" : "false",
        nc5f_worker_using_mzg2(st->worker) ? "true" : "false",
        nc5f_worker_has_mtp(st->worker) ? "true" : "false",
        st->cfg.mtp_k,
        st->vision ? "true" : "false",
        (st->vision && nc5f_vision_is_streamed(st->vision)) ? "true" : "false",
        st->cfg.prefix_reuse ? "true" : "false",
        st->cfg.worker.shortcut_prefetch ? "true" : "false",
        (unsigned long long)reqs,
        (unsigned long long)ptoks,
        (unsigned long long)cached_toks,
        (unsigned long long)phits,
        (unsigned long long)ctoks,
        (unsigned long long)vimgs,
        (unsigned long long)vhits,
        (unsigned long long)hs.cache_hits,
        (unsigned long long)hs.cache_misses,
        hit_rate,
        rss_gib,
        (unsigned long long)swap_kib,
        hs.kv.kv_slots_total,
        hs.kv.kv_slots_active,
        hs.kv.kv_slots_parked,
        hs.kv.kv_pages_used,
        hs.kv.kv_pages_total,
        hs.kv.kv_pages_shared,
        (unsigned long long)hs.kv.kv_radix_dedup_hits,
        (unsigned long long)hs.kv.kv_cow_detaches,
        abatch,
        dbatch,
        nc5f_worker_max_batch(st->worker),
        qdepth,
        (unsigned long long)pree,
        (unsigned long long)hs.kv.slot_evictions);
    send_http_json(fd, ready ? 200 : 503, ready ? "OK" : "Service Unavailable",
                   body, (size_t)n);
}

void handle_models(int fd, const ServerState *st)
{
    char body[512];
    const int n = snprintf(
        body, sizeof body,
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\","
        "\"object\":\"model\",\"created\":1766000000,\"owned_by\":\"moonshine\"}]}",
        st->cfg.model_id);
    send_http_json(fd, 200, "OK", body, (size_t)n);
}

bool start_sse_stream_if_needed(ServerState *st, ActiveRequest *r)
{
    if (!r->req.stream || r->sse_started) return true;
    if (!send_sse_headers(r->fd)) return false;
    r->sse_started = true;
    clock_gettime(CLOCK_MONOTONIC, &r->t_last_ka);
    char *f = NULL; size_t fl = 0u; char err[128];
    if (ergo_openai_build_sse_chunk(r->comp_id, r->created, r->model_name.c_str(),
                                    st->system_fingerprint, true,
                                    NULL, 0u, NULL, 0u, NULL, false,
                                    0u, 0u, 0u, &f, &fl, err, sizeof err)) {
        const bool ok = write_all_fd_timeout(r->fd, f, fl, kSseWriteTimeoutMs);
        free(f);
        if (!ok) return false;
    }
    return true;
}

bool prepare_request_on_intake(ServerState *st, int fd, const HttpRequest *hreq,
                               ActiveRequest **out_req)
{
    *out_req = NULL;
    char err[512];

    pthread_mutex_lock(&st->mu);
    const uint64_t req_seq = ++st->completion_seq;
    pthread_mutex_unlock(&st->mu);

    ActiveRequest *r = new ActiveRequest();
    r->req_id = req_seq;
    r->fd = fd;
    r->created = time(NULL);
    clock_gettime(CLOCK_MONOTONIC, &r->t_admit);
    r->t_last_ka = r->t_admit;
    snprintf(r->comp_id, sizeof r->comp_id, "chatcmpl-nc5f-%llu", (unsigned long long)req_seq);

    /* 1. Extract multimodal image_url payloads (fail-closed on intake). */
    std::string rewritten_body;
    if (!extract_multimodal_images(hreq->body ? hreq->body : "", hreq->body_size,
                                   st->vision != NULL, req_seq ^ (uint64_t)r->created,
                                   rewritten_body, r->img_marker_prefix, r->raw_images,
                                   err, sizeof err)) {
        r->fd = -1;
        delete r;
        send_http_error(fd, 400, "Bad Request", "invalid_request_error", "vision_error", err);
        return false;
    }
    if (!r->raw_images.empty()) {
        r->vision_spans.resize(r->raw_images.size());
        for (size_t i = 0u; i < r->raw_images.size(); ++i) {
            memset(&r->vision_spans[i], 0, sizeof(nc5f_vision_span));
            k3_sha256_bytes(r->raw_images[i].data(), r->raw_images[i].size(), r->vision_spans[i].sha256);
        }
    }
    const char  *parse_body = rewritten_body.empty() ? (hreq->body ? hreq->body : "") : rewritten_body.c_str();
    const size_t parse_len  = rewritten_body.empty() ? hreq->body_size : rewritten_body.size();

    if (!ergo_openai_parse_request(parse_body, parse_len,
                                   st->cfg.max_output_tokens, kMaxOutputCap,
                                   &r->req, err, sizeof err)) {
        r->fd = -1;
        delete r;
        send_http_error(fd, 400, "Bad Request", "invalid_request_error", "invalid_request", err);
        return false;
    }

    extract_mistral_extras(parse_body, parse_len,
                           st->cfg.reasoning_effort, r->req.enable_thinking,
                           r->effort, r->json_schema);

    r->model_name = (r->req.model && strcmp(r->req.model, ERGO_OPENAI_MODEL_ID) != 0)
                        ? r->req.model
                        : st->cfg.model_id;

    const uint32_t max_ctx = nc5f_worker_max_context(st->worker);

    /* 2. Render exact prompt tokens on intake (using header-only CPU dimension measurement for
     * multimodal requests: zero GPU/ViT work at intake or while deferred!) so exact prompt_len,
     * vision_spans, max_context validation, and incremental CoW admission estimates work on both
     * tiny pools (< 8 pages) and busy pools with active image prefixes. */
    uint32_t est_prompt_len = (max_ctx > 1u && max_ctx < 2048u) ? (max_ctx - 1u) : 2048u;
    {
        nc5f_chat_options copts;
        memset(&copts, 0, sizeof copts);
        copts.tools_json = (r->req.tool_choice == ERGO_TOOL_CHOICE_NONE) ? NULL : r->req.tools_json;
        copts.reasoning_effort = r->effort.c_str();
        copts.json_schema = r->json_schema.empty() ? NULL : r->json_schema.c_str();

        std::vector<const uint16_t *> vis_ptrs;
        std::vector<uint32_t> vis_tok_counts;
        std::vector<uint32_t> img_starts;
        if (!r->raw_images.empty()) {
            const size_t n_img = r->raw_images.size();
            vis_ptrs.assign(n_img, NULL);
            vis_tok_counts.assign(n_img, 0u);
            img_starts.assign(n_img, UINT32_MAX);
            for (size_t i = 0u; i < n_img; ++i) {
                if (!nc5f_vision_measure_memory(st->vision, r->raw_images[i].data(), r->raw_images[i].size(),
                                                &vis_tok_counts[i], err, sizeof err)) {
                    r->fd = -1;
                    delete r;
                    send_http_error(fd, 400, "Bad Request", "invalid_request_error", "vision_decode_error", err);
                    return false;
                }
            }
            r->vis_outs.resize(n_img);
            r->img_encoded.assign(n_img, 0u);
            copts.image_marker_prefix = r->img_marker_prefix.c_str();
            copts.image_embds = vis_ptrs.data();
            copts.image_token_counts = vis_tok_counts.data();
            copts.image_count = n_img;
            copts.out_image_start_positions = img_starts.data();
        }

        if (!nc5f_chat_render_mm(st->tok, r->req.messages, r->req.message_count, &copts,
                                 &r->prompt, r->raw_images.empty() ? NULL : &r->embd_overrides,
                                 err, sizeof err)) {
            r->fd = -1;
            delete r;
            send_http_error(fd, 400, "Bad Request", "invalid_request_error", "template_error", err);
            return false;
        }
        for (size_t i = 0u; i < r->raw_images.size(); ++i) {
            if (img_starts[i] == UINT32_MAX ||
                (size_t)img_starts[i] + (size_t)vis_tok_counts[i] > r->prompt.count) {
                r->fd = -1;
                delete r;
                send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                "template_error", "image marker position unresolved");
                return false;
            }
            r->vision_spans[i].start_pos = img_starts[i];
            r->vision_spans[i].n_tokens = vis_tok_counts[i];
        }
        if (r->prompt.count == 0u || r->prompt.count >= max_ctx) {
            r->fd = -1;
            delete r;
            send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                            "context_length_exceeded",
                            "prompt length exceeds configured context window");
            return false;
        }
        r->prompt_rendered = true;
        est_prompt_len = (uint32_t)r->prompt.count;
        r->max_gen = r->req.max_tokens;
        if (r->prompt.count + r->max_gen > max_ctx) {
            r->max_gen = (uint32_t)(max_ctx - r->prompt.count);
        }
    }

    const uint64_t rng = r->req.has_seed
                             ? r->req.seed
                             : ((uint64_t)r->created ^ (req_seq * UINT64_C(0x9e3779b97f4a7c15)));
    r->sparams.temperature = r->req.temperature;
    r->sparams.top_p = r->req.top_p;
    r->sparams.top_k = r->req.top_k;
    r->sparams.rng_state = rng ? rng : UINT64_C(0x123456789abcdef1);
    r->greedy = (r->req.temperature <= 1e-6f);
    r->use_mtp = nc5f_worker_has_mtp(st->worker) && (st->cfg.mtp_k > 0u);

    /* 3. Two-phase admission: reserve capacity before unlocked SSE header I/O, then atomically
     * publish into the scheduler AND enqueue onto st->incoming under the same st->mu lock so the
     * worker can never observe a published scheduler entry before its ActiveRequest arrives. */
    pthread_mutex_lock(&st->mu);
    const nc5f_admit_result res = nc5f_scheduler_reserve(&st->sched);
    pthread_mutex_unlock(&st->mu);
    if (res != NC5F_ADMIT_OK) {
        r->fd = -1;
        delete r;
        if (res == NC5F_ADMIT_REJECT_FULL) {
            send_http_error(fd, 429, "Too Many Requests", "rate_limit_error",
                            "server_busy", "request queue full");
        } else if (res == NC5F_ADMIT_REJECT_STOPPING) {
            send_http_error(fd, 503, "Service Unavailable", "server_error",
                            "server_stopping", "server is shutting down");
        } else {
            send_http_error(fd, 503, "Service Unavailable", "server_error",
                            "quarantined", "worker quarantined after internal error");
        }
        return false;
    }

    /* For rendered SSE requests, send SSE headers while holding only the capacity reservation. */
    if (r->prompt_rendered && r->req.stream) {
        if (!start_sse_stream_if_needed(st, r)) {
            pthread_mutex_lock(&st->mu);
            nc5f_scheduler_unreserve(&st->sched);
            pthread_mutex_unlock(&st->mu);
            r->fd = -1;
            delete r;
            return false;
        }
    }

    pthread_mutex_lock(&st->mu);
    const nc5f_admit_result pub = nc5f_scheduler_publish(&st->sched, r->req_id, est_prompt_len,
                                                         !r->raw_images.empty());
    if (pub != NC5F_ADMIT_OK) {
        pthread_mutex_unlock(&st->mu);
        const char *code = (pub == NC5F_ADMIT_REJECT_STOPPING) ? "server_stopping"
                         : (pub == NC5F_ADMIT_REJECT_FULL)     ? "server_busy"
                                                               : "quarantined";
        const char *msg  = (pub == NC5F_ADMIT_REJECT_STOPPING) ? "server is shutting down"
                         : (pub == NC5F_ADMIT_REJECT_FULL)     ? "request queue full"
                                                               : "worker quarantined after internal error";
        if (r->sse_started) {
            send_sse_error_and_done(r->fd, "server_error", code, msg);
        } else if (pub == NC5F_ADMIT_REJECT_FULL) {
            send_http_error(fd, 429, "Too Many Requests", "rate_limit_error", code, msg);
        } else {
            send_http_error(fd, 503, "Service Unavailable", "server_error", code, msg);
        }
        r->fd = -1;
        delete r;
        return false;
    }

    st->incoming.push_back(r);
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);
    *out_req = r;
    return true;
}

void finish_and_delete_request(ServerState *st,
                               std::unordered_map<uint64_t, ActiveRequest *> &live_reqs,
                               ActiveRequest *r,
                               bool cancelled,
                               bool failed,
                               const char *fail_code,
                               const char *fail_msg,
                               int fail_http_status = 500)
{
    char err[256];
    const uint64_t rid = r->req_id;

    if (!cancelled && !failed && r->em_inited) {
        struct timespec t_gen1;
        clock_gettime(CLOCK_MONOTONIC, &t_gen1);

        r->em.finalize_stream();
        const uint32_t prompt_toks = (uint32_t)r->prompt.count;
        const uint32_t comp_toks   = (uint32_t)r->em.gen_ids.size();

        if (r->sse_started) {
            if (!r->em.write_failed) {
                char *f = NULL; size_t fl = 0u;
                if (ergo_openai_build_sse_chunk(r->comp_id, r->created, r->model_name.c_str(),
                                                st->system_fingerprint, false,
                                                NULL, 0u, NULL, 0u, r->em.finish_reason,
                                                true, prompt_toks, r->reused_len, comp_toks,
                                                &f, &fl, err, sizeof err)) {
                    (void)write_all_fd_timeout(r->fd, f, fl, kSseWriteTimeoutMs);
                    free(f);
                }
                static const char kDone[] = "data: [DONE]\n\n";
                (void)write_all_fd_timeout(r->fd, kDone, sizeof(kDone) - 1u, kSseWriteTimeoutMs);
            }
        } else {
            /* Buffered JSON reuses the exact same StreamEmitter state as SSE (100% parity). */
            std::vector<const char *> tc_ptrs;
            tc_ptrs.reserve(r->em.tool_call_jsons.size());
            for (const auto &s : r->em.tool_call_jsons) tc_ptrs.push_back(s.c_str());

            ergo_openai_completion comp;
            memset(&comp, 0, sizeof comp);
            comp.completion_id = r->comp_id;
            comp.created = r->created;
            comp.model = r->model_name.c_str();
            comp.system_fingerprint = st->system_fingerprint;
            comp.finish_reason = r->em.finish_reason;
            comp.reasoning = r->em.full_reasoning.empty() ? NULL : r->em.full_reasoning.data();
            comp.reasoning_size = r->em.full_reasoning.size();
            comp.content = r->em.full_content.empty() ? NULL : r->em.full_content.data();
            comp.content_size = r->em.full_content.size();
            comp.tool_call_jsons = tc_ptrs.empty() ? NULL : tc_ptrs.data();
            comp.tool_call_count = tc_ptrs.size();
            comp.prompt_tokens = prompt_toks;
            comp.cached_tokens = r->reused_len;
            comp.completion_tokens = comp_toks;

            char *resp_json = NULL;
            size_t resp_len = 0u;
            if (ergo_openai_build_completion_json(&comp, &resp_json, &resp_len, err, sizeof err)) {
                send_http_json(r->fd, 200, "OK", resp_json, resp_len);
                free(resp_json);
            } else {
                send_http_error(r->fd, 500, "Internal Server Error", "server_error", "encode_failed", err);
            }
        }

        pthread_mutex_lock(&st->mu);
        st->requests_served++;
        st->total_prompt_tokens += prompt_toks;
        st->total_cached_tokens += r->reused_len;
        if (r->reused_len > 0u) st->prefix_reuse_hits++;
        st->total_completion_tokens += comp_toks;
        st->vision_images_encoded += r->imgs_encoded_count;
        st->vision_prefix_reuse_hits += r->imgs_reused_count;
        pthread_mutex_unlock(&st->mu);

        const size_t pf_len = r->prompt.count - r->reused_len;
        const double pf_tps = (r->pf_active_s > 0.0) ? ((double)pf_len / r->pf_active_s) : 0.0;
        const double gen_s  = elapsed_s(r->t_dec0, t_gen1);
        const double gen_tps = (gen_s > 0.0 && comp_toks > 1u) ? ((double)(comp_toks - 1u) / gen_s) : 0.0;
        const double hit_pct = (r->dec_hits + r->dec_misses)
                                   ? (100.0 * (double)r->dec_hits / (double)(r->dec_hits + r->dec_misses))
                                   : 100.0;
        const double acc_pct = r->mtp_drafted ? (100.0 * (double)r->mtp_accepted / (double)r->mtp_drafted) : 0.0;
        fprintf(stderr,
                "[REQ %s] slot=%u stream=%d temp=%.2f effort=%s imgs=%zu(enc=%u,reused=%u,%.0fms) prompt=%u(cached=%u,new=%zu %.2fs %.1f t/s) "
                "gen=%u (%.2fs, %.2f t/s) mtp=%llu/%llu (%.1f%%) hit=%.1f%% finish=%s VmSwap=%llu KiB "
                "prefill_chunks=%u prefill_misses=%llu\n",
                r->comp_id, r->slot_id, r->req.stream ? 1 : 0, r->req.temperature, r->effort.c_str(),
                r->raw_images.size(), r->imgs_encoded_count, r->imgs_reused_count, r->vis_ms,
                prompt_toks, r->reused_len, pf_len, r->pf_active_s, pf_tps,
                comp_toks, gen_s, gen_tps,
                (unsigned long long)r->mtp_accepted, (unsigned long long)r->mtp_drafted, acc_pct,
                hit_pct, r->em.finish_reason, (unsigned long long)nc5f_worker_vm_swap_kib(),
                r->pf_chunks, (unsigned long long)r->pf_misses);
    } else if (failed) {
        const bool is_400 = (fail_code && (strcmp(fail_code, "vision_decode_error") == 0 ||
                                           strcmp(fail_code, "template_error") == 0 ||
                                           strcmp(fail_code, "context_length_exceeded") == 0));
        if (r->sse_started) {
            send_sse_error_and_done(r->fd,
                                    is_400 ? "invalid_request_error" : "server_error",
                                    fail_code ? fail_code : "internal_error",
                                    fail_msg ? fail_msg : "request failed");
        } else {
            const int status = (fail_http_status == 503) ? 503 : (is_400 ? 400 : 500);
            const char *st_text = (status == 503) ? "Service Unavailable"
                                : (status == 400) ? "Bad Request"
                                                  : "Internal Server Error";
            send_http_error(r->fd, status, st_text,
                            (status == 400) ? "invalid_request_error" : "server_error",
                            fail_code ? fail_code : "internal_error",
                            fail_msg ? fail_msg : "request failed");
        }
    }

    if (r->has_slot) {
        /* Preserve clean prefix on normal finish/client-disconnect (including tracked multimodal turns!);
         * invalidate unsafe slots on failure/quarantine! */
        const bool keep_parked = !failed && !st->quarantined &&
                                 st->cfg.prefix_reuse && (r->done_tokens > 0u || r->em_inited);
        (void)nc5f_worker_release_slot(st->worker, r->slot_id, keep_parked, err, sizeof err);
        r->has_slot = false;
    }

    pthread_mutex_lock(&st->mu);
    (void)nc5f_scheduler_on_finish(&st->sched, rid, cancelled || failed);
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);

    live_reqs.erase(rid);
    delete r;
    refresh_health_snapshot(st);
}

bool is_valid_prefill_chunk(uint32_t chunk)
{
    return chunk >= 1u && chunk <= NC5F_MAX_PREFILL_CHUNK;
}

bool parse_prefill_chunk_arg(const char *s, uint32_t *out)
{
    if (!s || !s[0] || !out) return false;
    uint64_t val = 0u;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        val = val * 10u + static_cast<uint64_t>(*p - '0');
        if (val > static_cast<uint64_t>(NC5F_MAX_PREFILL_CHUNK)) return false;
    }
    if (!is_valid_prefill_chunk(static_cast<uint32_t>(val))) return false;
    *out = static_cast<uint32_t>(val);
    return true;
}

uint32_t next_prefill_chunk(uint32_t limit, size_t remaining, size_t live_requests)
{
    /* Reuse each loaded expert across a large prompt when alone. Once another
     * request is visible, restore the previous scheduling granularity. */
    if (live_requests > 1u) limit = std::min(limit, 1024u);
    return static_cast<uint32_t>(std::min<size_t>(remaining, limit));
}

double g_keepalive_interval_s = 5.0;

void *inference_worker_thread(void *arg)
{
    ServerState *st = (ServerState *)arg;
    std::unordered_map<uint64_t, ActiveRequest *> live_reqs;
    char err[512];

    auto drain_incoming_locked = [&]() {
        while (!st->incoming.empty()) {
            ActiveRequest *r = st->incoming.front();
            st->incoming.pop_front();
            live_reqs[r->req_id] = r;
        }
    };

    auto drain_incoming = [&]() {
        pthread_mutex_lock(&st->mu);
        drain_incoming_locked();
        pthread_mutex_unlock(&st->mu);
    };

    auto mark_quarantined = [&]() {
        pthread_mutex_lock(&st->mu);
        st->quarantined = true;
        nc5f_scheduler_quarantine(&st->sched);
        pthread_cond_broadcast(&st->cv);
        pthread_mutex_unlock(&st->mu);
    };

    /* Mark server quarantined and immediately terminate EVERY waiting, paused, prefilling,
     * decoding, and in-transit client so no peer is left hanging on an open socket. */
    auto quarantine_and_drain_all = [&](const char *reason_msg) {
        pthread_mutex_lock(&st->mu);
        st->quarantined = true;
        nc5f_scheduler_quarantine(&st->sched);
        drain_incoming_locked();
        pthread_cond_broadcast(&st->cv);
        pthread_mutex_unlock(&st->mu);

        std::vector<ActiveRequest *> victims;
        victims.reserve(live_reqs.size());
        for (auto &kv : live_reqs) victims.push_back(kv.second);
        const char *msg = (reason_msg && reason_msg[0]) ? reason_msg : "worker quarantined after internal error";
        for (ActiveRequest *peer : victims) {
            finish_and_delete_request(st, live_reqs, peer, false, true, "worker_quarantined", msg, 503);
        }
    };

    auto service_keepalives_and_cancels = [&]() {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        for (auto &kv : live_reqs) {
            ActiveRequest *r = kv.second;
            if (r->sse_started && client_disconnected(r->fd)) {
                pthread_mutex_lock(&st->mu);
                (void)nc5f_scheduler_mark_cancel(&st->sched, r->req_id);
                pthread_mutex_unlock(&st->mu);
                continue;
            }
            if (r->sse_started && !r->em_inited && elapsed_s(r->t_last_ka, now) >= g_keepalive_interval_s) {
                if (!write_all_fd_timeout(r->fd, ": keepalive\n\n", 13u, kSseWriteTimeoutMs)) {
                    pthread_mutex_lock(&st->mu);
                    (void)nc5f_scheduler_mark_cancel(&st->sched, r->req_id);
                    pthread_mutex_unlock(&st->mu);
                } else {
                    r->t_last_ka = now;
                }
            }
        }
    };

    struct LayerTickCtx {
        decltype(drain_incoming)               *drain;
        decltype(service_keepalives_and_cancels) *service_ka;
    } tick_ctx{ &drain_incoming, &service_keepalives_and_cancels };
    auto on_prefill_layer_tick = [](void *ud) {
        auto *ctx = static_cast<LayerTickCtx *>(ud);
        (*ctx->drain)();
        (*ctx->service_ka)();
    };
    nc5f_worker_set_layer_tick_cb(st->worker, on_prefill_layer_tick, &tick_ctx);

    for (;;) {
        drain_incoming();

        if (g_stop) {
            while (!live_reqs.empty()) {
                ActiveRequest *r = live_reqs.begin()->second;
                finish_and_delete_request(st, live_reqs, r, true, false, NULL, NULL);
            }
            drain_incoming();
            if (live_reqs.empty()) break;
            continue;
        }

        service_keepalives_and_cancels();

        uint32_t recl_slots = 0u, recl_pages = 0u;
        nc5f_worker_get_reclaimable(st->worker, &recl_slots, &recl_pages);

        nc5f_sched_action act{};
        bool is_quarantined = false;
        pthread_mutex_lock(&st->mu);
        /* Drain incoming under the SAME lock as pick_next so a newly published request
         * is always present in live_reqs before the scheduler can select it! */
        drain_incoming_locked();
        /* Refresh exact per-waiter admission page cost (active-slot CoW fork, parked prefix
         * reuse, vision span identity, and boundary CoW copy) whenever the pool or prefixes
         * may have changed, while keeping infeasible waiters deferred without spinning. */
        for (uint32_t qi = 0u; qi < st->sched.cfg.max_queue; ++qi) {
            const nc5f_sched_req &sr = st->sched.reqs[qi];
            if (!sr.in_use || sr.state != NC5F_REQ_WAITING || sr.cancel_requested) continue;
            auto wit = live_reqs.find(sr.req_id);
            if (wit == live_reqs.end()) continue;
            const ActiveRequest *wr = wit->second;
            if (!wr->prompt_rendered || wr->prompt.count == 0u || !wr->prompt.ids) continue;
            uint32_t est_pages = nc5f_kv_pages_for_tokens((uint32_t)wr->prompt.count);
            const nc5f_select_status est_st = nc5f_worker_estimate_admission_mm(
                st->worker, wr->prompt.ids, wr->prompt.count,
                wr->vision_spans.empty() ? NULL : wr->vision_spans.data(),
                wr->vision_spans.size(),
                st->cfg.prefix_reuse, &est_pages, NULL);
            if (est_st == NC5F_SELECT_DEFER_PAGES) est_pages = UINT32_MAX;
            (void)nc5f_scheduler_set_admit_pages(&st->sched, sr.req_id, est_pages);
        }
        is_quarantined = st->quarantined;
        nc5f_scheduler_pick_next(&st->sched, recl_slots, recl_pages, &act);
        if (act.kind == NC5F_ACTION_IDLE && (!is_quarantined || live_reqs.empty()) &&
            st->incoming.empty() && !g_stop) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 100000000L; /* 100 ms poll wake for keepalives/disconnects */
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(&st->cv, &st->mu, &ts);
            pthread_mutex_unlock(&st->mu);
            continue;
        }
        pthread_mutex_unlock(&st->mu);

        if (is_quarantined && !live_reqs.empty()) {
            quarantine_and_drain_all("worker quarantined after internal error");
            continue;
        }
        if (act.kind == NC5F_ACTION_IDLE) continue;

        auto it = live_reqs.find(act.req_id);
        if (it == live_reqs.end()) {
            pthread_mutex_lock(&st->mu);
            (void)nc5f_scheduler_on_finish(&st->sched, act.req_id, true);
            pthread_mutex_unlock(&st->mu);
            continue;
        }
        ActiveRequest *r = it->second;

        if (act.kind == NC5F_ACTION_DROP_CANCELLED) {
            finish_and_delete_request(st, live_reqs, r, true, false, NULL, NULL);
            continue;
        }

        if (act.kind == NC5F_ACTION_PREEMPT_AND_START || act.kind == NC5F_ACTION_START_WAITING) {
            /* Multimodal requests: defer ViT encoding for any image_sha256 whose token count is
             * already known in vision_meta_cache so multi-turn prefix reuse skips BOTH ViT & prefill! */
            if (!r->prompt_rendered) {
                r->vis_outs.resize(r->raw_images.size());
                r->img_encoded.assign(r->raw_images.size(), 0u);
                std::vector<const uint16_t *> vis_ptrs(r->raw_images.size(), NULL);
                std::vector<uint32_t> vis_tok_counts(r->raw_images.size(), 0u);
                std::vector<uint32_t> img_starts(r->raw_images.size(), UINT32_MAX);
                bool vis_ok = true;
                for (size_t i = 0u; i < r->raw_images.size(); ++i) {
                    uint32_t cached_ntok = 0u;
                    if (st->cfg.prefix_reuse &&
                        vision_meta_lookup(st, r->vision_spans[i].sha256, &cached_ntok) &&
                        cached_ntok > 0u) {
                        vis_ptrs[i] = NULL;
                        vis_tok_counts[i] = cached_ntok;
                        continue;
                    }
                    if (!nc5f_vision_encode_memory(st->vision, r->raw_images[i].data(), r->raw_images[i].size(),
                                                   &r->vis_outs[i], err, sizeof err)) {
                        vis_ok = false;
                        break;
                    }
                    vision_meta_record(st, r->vision_spans[i].sha256, r->vis_outs[i].n_tokens);
                    vis_ptrs[i] = r->vis_outs[i].embd_bf16;
                    vis_tok_counts[i] = r->vis_outs[i].n_tokens;
                    r->img_encoded[i] = 1u;
                    r->imgs_encoded_count++;
                    r->vis_ms += r->vis_outs[i].preproc_ms + r->vis_outs[i].encode_ms;
                }
                if (!vis_ok) {
                    finish_and_delete_request(st, live_reqs, r, false, true, "vision_decode_error", err);
                    continue;
                }
                nc5f_chat_options copts;
                memset(&copts, 0, sizeof copts);
                copts.tools_json = (r->req.tool_choice == ERGO_TOOL_CHOICE_NONE) ? NULL : r->req.tools_json;
                copts.reasoning_effort = r->effort.c_str();
                copts.json_schema = r->json_schema.empty() ? NULL : r->json_schema.c_str();
                copts.image_marker_prefix = r->img_marker_prefix.c_str();
                copts.image_embds = vis_ptrs.data();
                copts.image_token_counts = vis_tok_counts.data();
                copts.image_count = r->raw_images.size();
                copts.out_image_start_positions = img_starts.data();
                if (!nc5f_chat_render_mm(st->tok, r->req.messages, r->req.message_count, &copts,
                                         &r->prompt, &r->embd_overrides, err, sizeof err)) {
                    finish_and_delete_request(st, live_reqs, r, false, true, "template_error", err);
                    continue;
                }
                for (size_t i = 0u; i < r->raw_images.size(); ++i) {
                    if (img_starts[i] == UINT32_MAX ||
                        (size_t)img_starts[i] + (size_t)vis_tok_counts[i] > r->prompt.count) {
                        finish_and_delete_request(st, live_reqs, r, false, true,
                                                  "template_error", "image marker position unresolved");
                        vis_ok = false;
                        break;
                    }
                    r->vision_spans[i].start_pos = img_starts[i];
                    r->vision_spans[i].n_tokens = vis_tok_counts[i];
                }
                if (!vis_ok) continue;
                const uint32_t max_ctx = nc5f_worker_max_context(st->worker);
                if (r->prompt.count == 0u || r->prompt.count >= max_ctx) {
                    finish_and_delete_request(st, live_reqs, r, false, true,
                                              "context_length_exceeded",
                                              "prompt length exceeds configured context window");
                    continue;
                }
                r->max_gen = r->req.max_tokens;
                if (r->prompt.count + r->max_gen > max_ctx) {
                    r->max_gen = (uint32_t)(max_ctx - r->prompt.count);
                }
                r->prompt_rendered = true;
                pthread_mutex_lock(&st->mu);
                (void)nc5f_scheduler_update_prompt_len(&st->sched, r->req_id, (uint32_t)r->prompt.count);
                pthread_mutex_unlock(&st->mu);
                if (!start_sse_stream_if_needed(st, r)) {
                    finish_and_delete_request(st, live_reqs, r, true, false, NULL, NULL);
                    continue;
                }
            }

            nc5f_select_status sel_st = NC5F_SELECT_DEFER_SLOTS;
            uint32_t sid = 0u, reused = 0u;
            if (!nc5f_worker_acquire_slot_for_prompt_mm(
                    st->worker, r->prompt.ids, r->prompt.count,
                    r->vision_spans.empty() ? NULL : r->vision_spans.data(),
                    r->vision_spans.size(),
                    st->cfg.prefix_reuse,
                    &sel_st, &sid, &reused, err, sizeof err)) {
                mark_quarantined();
                finish_and_delete_request(st, live_reqs, r, false, true, "slot_acquire_failed", err, 500);
                quarantine_and_drain_all(err);
                continue;
            }
            if (sel_st != NC5F_SELECT_OK) {
                /* Deferred cleanly (e.g. vision prompt needed more pages than currently free). */
                continue;
            }

            /* Resolve deferred multimodal images: skip ViT for spans strictly inside [0..reused),
             * or encode on demand & patch embd_overrides if the cached slot was evicted/diverged. */
            bool vis_patch_ok = true;
            for (size_t i = 0u; i < r->raw_images.size(); ++i) {
                if (r->img_encoded[i]) continue;
                const nc5f_vision_span &sp = r->vision_spans[i];
                if (sp.start_pos + sp.n_tokens <= reused) {
                    r->imgs_reused_count++;
                    continue;
                }
                if (!nc5f_vision_encode_memory(st->vision, r->raw_images[i].data(), r->raw_images[i].size(),
                                               &r->vis_outs[i], err, sizeof err)) {
                    vis_patch_ok = false;
                    break;
                }
                if (r->vis_outs[i].n_tokens != sp.n_tokens) {
                    snprintf(err, sizeof err, "vision token count mismatch (%u vs cached %u)",
                             r->vis_outs[i].n_tokens, sp.n_tokens);
                    vis_patch_ok = false;
                    break;
                }
                if (r->embd_overrides) {
                    for (uint32_t j = 0u; j < sp.n_tokens; ++j) {
                        r->embd_overrides[sp.start_pos + j] =
                            r->vis_outs[i].embd_bf16 + (size_t)j * (size_t)NC5F_HIDDEN_SIZE;
                    }
                }
                vision_meta_record(st, sp.sha256, r->vis_outs[i].n_tokens);
                r->img_encoded[i] = 1u;
                r->imgs_encoded_count++;
                r->vis_ms += r->vis_outs[i].preproc_ms + r->vis_outs[i].encode_ms;
            }
            if (!vis_patch_ok) {
                char rel_err[128];
                (void)nc5f_worker_release_slot(st->worker, sid, false, rel_err, sizeof rel_err);
                finish_and_delete_request(st, live_reqs, r, false, true, "vision_decode_error", err);
                continue;
            }
            if (!r->vision_spans.empty()) {
                if (!nc5f_worker_register_slot_vision_spans(st->worker, r->vision_spans.data(),
                                                            r->vision_spans.size(), err, sizeof err)) {
                    char rel_err[128];
                    (void)nc5f_worker_release_slot(st->worker, sid, false, rel_err, sizeof rel_err);
                    finish_and_delete_request(st, live_reqs, r, false, true, "vision_decode_error", err);
                    continue;
                }
            }

            r->has_slot = true;
            r->slot_id = sid;
            r->reused_len = reused;
            r->done_tokens = reused;
            pthread_mutex_lock(&st->mu);
            (void)nc5f_scheduler_on_started(&st->sched, r->req_id, sid, reused);
            pthread_mutex_unlock(&st->mu);
            refresh_health_snapshot(st);
            /* Immediately proceed to first prefill chunk on next step! */
            continue;
        }

        if (act.kind == NC5F_ACTION_RESUME_PAUSED || act.kind == NC5F_ACTION_RUN_PREFILL_CHUNK) {
            if (!nc5f_worker_activate_slot(st->worker, r->slot_id, err, sizeof err)) {
                mark_quarantined();
                finish_and_delete_request(st, live_reqs, r, false, true, "slot_activate_failed", err, 500);
                quarantine_and_drain_all(err);
                continue;
            }
            const size_t rem = r->prompt.count - r->done_tokens;
            const uint32_t chunk = next_prefill_chunk(st->cfg.worker.prefill_chunk_size, rem, live_reqs.size());
            const bool is_last = (r->done_tokens + chunk == r->prompt.count);

            struct timespec ct0, ct1;
            clock_gettime(CLOCK_MONOTONIC, &ct0);
            nc5f_step_stats cst{};
            const bool ok = nc5f_worker_prefill_chunk_step(
                st->worker,
                r->prompt.ids + r->done_tokens,
                r->embd_overrides ? (r->embd_overrides + r->done_tokens) : NULL,
                chunk, is_last,
                is_last ? &r->first_tok : NULL,
                is_last ? &r->first_logit : NULL,
                &cst, err, sizeof err);
            clock_gettime(CLOCK_MONOTONIC, &ct1);
            r->pf_active_s += elapsed_s(ct0, ct1);

            if (!ok) {
                mark_quarantined();
                finish_and_delete_request(st, live_reqs, r, false, true, "prefill_failed", err, 500);
                quarantine_and_drain_all(err);
                continue;
            }
            r->done_tokens += chunk;
            ++r->pf_chunks;
            r->pf_misses += cst.cache_misses;

            if (is_last) {
                r->free_vision_payloads();
                if (st->cfg.prefix_reuse) {
                    char ck_err[256];
                    if (!nc5f_worker_save_prefix_checkpoint(st->worker, ck_err, sizeof ck_err)) {
                        fprintf(stderr, "[WARN] prefix checkpoint save skipped: %s\n", ck_err);
                    }
                }
                if (!r->greedy) {
                    if (!nc5f_worker_sample_last_logits(st->worker, &r->sparams, &r->first_tok, err, sizeof err)) {
                        finish_and_delete_request(st, live_reqs, r, false, true, "sample_failed", err);
                        continue;
                    }
                }
                clock_gettime(CLOCK_MONOTONIC, &r->t_dec0);
                r->em.init(st->tok, &r->req, r->fd, r->sse_started,
                           r->comp_id, r->created, r->model_name.c_str(), st->system_fingerprint);
                r->em_inited = true;
                r->em.push_token(r->first_tok);
                r->last_tok = r->first_tok;

                pthread_mutex_lock(&st->mu);
                (void)nc5f_scheduler_on_prefill_done(&st->sched, r->req_id);
                pthread_mutex_unlock(&st->mu);

                if (r->em.write_failed) {
                    finish_and_delete_request(st, live_reqs, r, true, false, NULL, NULL);
                    continue;
                }
                if (r->em.stopped || r->em.gen_ids.size() >= r->max_gen) {
                    finish_and_delete_request(st, live_reqs, r, false, false, NULL, NULL);
                    continue;
                }
            } else {
                pthread_mutex_lock(&st->mu);
                (void)nc5f_scheduler_on_prefill_progress(&st->sched, r->req_id, r->done_tokens);
                pthread_mutex_unlock(&st->mu);
            }
            refresh_health_snapshot(st);
            continue;
        }

        if (act.kind == NC5F_ACTION_RUN_DECODE && act.batch_count >= 2u) {
            const uint32_t B = act.batch_count;
            ActiveRequest *breqs[NC5F_SCHED_MAX_BATCH]{};
            bool any_removed = false;
            const uint32_t max_ctx = nc5f_worker_max_context(st->worker);

            for (uint32_t b = 0u; b < B; ++b) {
                auto bit = live_reqs.find(act.batch_req_ids[b]);
                if (bit == live_reqs.end()) {
                    pthread_mutex_lock(&st->mu);
                    (void)nc5f_scheduler_on_finish(&st->sched, act.batch_req_ids[b], true);
                    pthread_mutex_unlock(&st->mu);
                    any_removed = true;
                    continue;
                }
                ActiveRequest *br = bit->second;
                if (br->sse_started && client_disconnected(br->fd)) {
                    finish_and_delete_request(st, live_reqs, br, true, false, NULL, NULL);
                    any_removed = true;
                    continue;
                }
                const uint32_t spos = nc5f_worker_slot_seq_pos(st->worker, br->slot_id);
                if (br->em.stopped || br->em.gen_ids.size() >= br->max_gen || spos + 1u >= max_ctx) {
                    if (!br->em.stopped && spos + 1u >= max_ctx) br->em.finish_reason = "length";
                    finish_and_delete_request(st, live_reqs, br, false, false, NULL, NULL);
                    any_removed = true;
                    continue;
                }
                breqs[b] = br;
            }
            if (any_removed) continue;

            uint32_t slot_ids[NC5F_SCHED_MAX_BATCH]{};
            uint32_t token_ids[NC5F_SCHED_MAX_BATCH]{};
            uint32_t next_ids[NC5F_SCHED_MAX_BATCH]{};
            float    next_logits[NC5F_SCHED_MAX_BATCH]{};
            for (uint32_t b = 0u; b < B; ++b) {
                slot_ids[b] = breqs[b]->slot_id;
                token_ids[b] = breqs[b]->last_tok;
            }

            /* Dynamic MTP throttling: B_req >= 2 runs K=0 continuous batch with MTP KV catch-up. */
            nc5f_step_stats mst{};
            const bool step_ok = nc5f_worker_step_multislot(
                st->worker, slot_ids, token_ids, B, next_ids, next_logits, NULL, &mst, err, sizeof err);
            if (!step_ok) {
                if (nc5f_worker_last_error_kv_exhausted(st->worker)) {
                    /* End the newest batch member cleanly to free pages so the rest continue. */
                    ActiveRequest *vic = breqs[B - 1u];
                    vic->em.finish_reason = "length";
                    finish_and_delete_request(st, live_reqs, vic, false, false, NULL, NULL);
                    continue;
                }
                mark_quarantined();
                for (uint32_t b = 0u; b < B; ++b) {
                    finish_and_delete_request(st, live_reqs, breqs[b], false, true, "batch_decode_failed", err, 500);
                }
                quarantine_and_drain_all(err);
                continue;
            }

            for (uint32_t b = 0u; b < B; ++b) {
                ActiveRequest *br = breqs[b];
                br->dec_hits += mst.cache_hits;
                br->dec_misses += mst.cache_misses;
                uint32_t next_id = next_ids[b];
                if (!br->greedy) {
                    if (!nc5f_worker_sample_logits_row(st->worker, b, &br->sparams, &next_id, err, sizeof err)) {
                        finish_and_delete_request(st, live_reqs, br, false, true, "sample_failed", err);
                        breqs[b] = NULL;
                        continue;
                    }
                }
                br->em.push_token(next_id);
                br->last_tok = next_id;
            }
            for (uint32_t b = 0u; b < B; ++b) {
                ActiveRequest *br = breqs[b];
                if (!br) continue;
                const uint32_t spos = nc5f_worker_slot_seq_pos(st->worker, br->slot_id);
                if (br->em.write_failed) {
                    finish_and_delete_request(st, live_reqs, br, true, false, NULL, NULL);
                } else if (br->em.stopped || br->em.gen_ids.size() >= br->max_gen || spos + 1u >= max_ctx) {
                    if (!br->em.stopped && spos + 1u >= max_ctx) br->em.finish_reason = "length";
                    finish_and_delete_request(st, live_reqs, br, false, false, NULL, NULL);
                }
            }
            refresh_health_snapshot(st);
            continue;
        }

        if (act.kind == NC5F_ACTION_RUN_DECODE) {
            if (r->sse_started && client_disconnected(r->fd)) {
                finish_and_delete_request(st, live_reqs, r, true, false, NULL, NULL);
                continue;
            }
            if (!nc5f_worker_activate_slot(st->worker, r->slot_id, err, sizeof err)) {
                mark_quarantined();
                finish_and_delete_request(st, live_reqs, r, false, true, "slot_activate_failed", err, 500);
                quarantine_and_drain_all(err);
                continue;
            }
            const uint32_t max_ctx = nc5f_worker_max_context(st->worker);
            const uint32_t cur_pos = nc5f_worker_seq_pos(st->worker);
            if (r->em.stopped || r->em.gen_ids.size() >= r->max_gen || cur_pos + 1u >= max_ctx) {
                if (!r->em.stopped && cur_pos + 1u >= max_ctx) r->em.finish_reason = "length";
                finish_and_delete_request(st, live_reqs, r, false, false, NULL, NULL);
                continue;
            }

            bool step_ok = true;
            uint32_t k = 0u;
            if (r->use_mtp) {
                k = st->cfg.mtp_k;
                const uint32_t rem_gen = r->max_gen - (uint32_t)r->em.gen_ids.size();
                const uint32_t rem_ctx = max_ctx - cur_pos - 1u;
                if (rem_ctx > 0u && k > rem_ctx - 1u) k = rem_ctx - 1u;
                if (rem_gen > 0u && k > rem_gen - 1u) k = rem_gen - 1u;

                /* Pre-execution typed capacity step-down (K -> K-1 -> 0) via read-only refsim
                 * preflight: never touches sampler rng_state or retries GPU/IO faults. */
                while (k > 0u && !nc5f_worker_slot_can_grow_tokens(st->worker, r->slot_id, k + 1u)) {
                    k--;
                }
            }
            if (k == 0u && !nc5f_worker_slot_can_grow_tokens(st->worker, r->slot_id, 1u)) {
                r->em.finish_reason = "length";
                finish_and_delete_request(st, live_reqs, r, false, false, NULL, NULL);
                continue;
            }

            if (k > 0u) {
                nc5f_spec_stats sp{};
                step_ok = nc5f_worker_speculate_sample_step(st->worker, r->last_tok, k,
                                                            &r->sparams, &sp, err, sizeof err);
                if (step_ok) {
                    r->mtp_drafted += sp.k_drafted;
                    r->mtp_accepted += sp.accepted_drafts;
                    r->dec_hits += sp.cache_hits;
                    r->dec_misses += sp.cache_misses;
                    for (uint32_t j = 0u; j < sp.emitted_tokens && !r->em.stopped && r->em.gen_ids.size() < r->max_gen; ++j) {
                        r->em.push_token(sp.emitted_ids[j]);
                        r->last_tok = sp.emitted_ids[j];
                    }
                }
            } else {
                nc5f_step_stats ss{};
                step_ok = nc5f_worker_step_token(st->worker, r->last_tok, true, NULL, &ss, err, sizeof err);
                if (step_ok) {
                    r->dec_hits += ss.cache_hits;
                    r->dec_misses += ss.cache_misses;
                    uint32_t next_id = ss.next_token_id;
                    if (!r->greedy) {
                        step_ok = nc5f_worker_sample_last_logits(st->worker, &r->sparams, &next_id, err, sizeof err);
                    }
                    if (step_ok) {
                        r->em.push_token(next_id);
                        r->last_tok = next_id;
                    }
                }
            }

            if (!step_ok) {
                /* If KV page pool was exhausted by active slots, end cleanly with finish_reason="length". */
                if (nc5f_worker_last_error_kv_exhausted(st->worker)) {
                    r->em.finish_reason = "length";
                    finish_and_delete_request(st, live_reqs, r, false, false, NULL, NULL);
                    continue;
                }
                mark_quarantined();
                finish_and_delete_request(st, live_reqs, r, false, true, "decode_failed", err, 500);
                quarantine_and_drain_all(err);
                continue;
            }

            if (r->em.write_failed) {
                finish_and_delete_request(st, live_reqs, r, true, false, NULL, NULL);
                continue;
            }
            if (r->em.stopped || r->em.gen_ids.size() >= r->max_gen ||
                nc5f_worker_seq_pos(st->worker) + 1u >= max_ctx) {
                if (!r->em.stopped && nc5f_worker_seq_pos(st->worker) + 1u >= max_ctx) {
                    r->em.finish_reason = "length";
                }
                finish_and_delete_request(st, live_reqs, r, false, false, NULL, NULL);
                continue;
            }
            refresh_health_snapshot(st);
            continue;
        }
    }
    nc5f_worker_set_layer_tick_cb(st->worker, NULL, NULL);
    return NULL;
}

int create_listen_socket(const char *host, uint16_t port)
{
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    char port_str[16];
    snprintf(port_str, sizeof port_str, "%u", (unsigned)port);
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) return -1;

    int lfd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        int s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s < 0) continue;
        int yes = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        if (bind(s, ai->ai_addr, ai->ai_addrlen) == 0 && listen(s, 32) == 0) {
            lfd = s;
            break;
        }
        close(s);
    }
    freeaddrinfo(res);
    return lfd;
}

void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s --model-dir <dir> [options]\n"
            "  --mzg2-dir <dir>           MZG2 compressed expert store\n"
            "  --mzg2-dir2 <dir>          Second MZG2 dir (use --mirror for dual-NVMe mirror)\n"
            "  --mirror                   Treat --mzg2-dir2 as a mirrored drive\n"
            "  --drive0-pct <10..90>      Mirror split percentage for drive 0 (default 50)\n"
            "  --mtp <path>               blk.52 MTP GGUF path\n"
            "  --mtp-k <0..3>             MTP draft length for greedy & lossless sampling (default 2 with --mtp)\n"
            "  --mmproj <path>            Optional Pixtral mmproj BF16 GGUF for native image_url vision\n"
            "  --mmproj-stream            Stream ViT layers on-demand from disk/page-cache (0 GiB idle VRAM, bit-exact BF16)\n"
            "  --no-prefix-reuse          Disable multi-turn GDP + DSA KV prefix reuse\n"
            "  --slots <N>                Expert cache slots per layer (default %u)\n"
            "  --ctx <N>                  DSA context window / paged KV pool size (default 16384)\n"
            "  --kv-slots <1..64>         Concurrent session slots sharing paged KV (default %u)\n"
            "  --max-batch <1..4>         Max concurrent continuous-batch decode sessions (default %u)\n"
            "  --decode-per-prefill-chunk <N> Batched decode steps per long prefill chunk (default 4)\n"
            "  --max-queue <1..64>        Max queued HTTP requests before HTTP 429 (default 16)\n"
            "  --gdp-host-park            Park inactive slot GDP state & checkpoints in host RAM (default ON)\n"
            "  --no-gdp-host-park         Keep parked slot GDP state & checkpoints in GPU GTT\n"
            "  --protect-min-tokens <N>   Size-aware LRU shield threshold for large sessions (default 2048)\n"
            "  --no-preempt               Disable chunk-boundary preemption of long prefills by short requests\n"
            "  --static-q8                Quantize BF16 static weights to Q8_128 (recommended)\n"
            "  --disk-embed               Keep token_embd file-backed via pread (saves 1.5-2.75 GiB RAM)\n"
            "  --prefill-chunk <1..%u>  WMMA prefill chunk size (default 64, max 1024 with other requests)\n"
            "  --reasoning-effort <lvl>   Default reasoning effort: low|high|max (default high)\n"
            "  --model-id <name>          Served model name (default %s)\n"
            "  --host <addr>              Bind address (default 127.0.0.1)\n"
            "  --port <N>                 Bind port (default 8080)\n"
            "  --api-key <secret>         Optional Bearer token\n"
            "  --max-output-tokens <N>    Default max_tokens (default 8192)\n"
            "  --no-shortcut              Disable Shortcut-MoE prefetch\n"
            "  --half-life <N>            DLFU decay half-life in steps (default 32)\n"
            "  --per-layer-dlfu           Use per-layer DLFU instead of global DLFU\n"
            "  --mtp-draft-q4             Draft-only Q4_32 lm_head shadow for MTP (~432 MiB, quality-neutral)\n"
            "  --force-raw                Ignore MZG2 store (A/B debugging)\n",
            prog, NC5F_DEFAULT_SLOTS,
#ifdef NC5F_VARIANT_NANO
            4u, 1u,
#else
            8u, 4u,
#endif
            NC5F_MAX_PREFILL_CHUNK, NC5F_VARIANT_NAME);
}

} /* namespace */

int main(int argc, char **argv)
{
    ServerConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.worker.max_context = 16384u;
    cfg.worker.slots_per_layer = NC5F_DEFAULT_SLOTS;
    cfg.worker.cache_policy = ERGO_CACHE_POLICY_GLOBAL_DLFU;
    cfg.worker.dlfu_half_life = 32.0;
    cfg.worker.shortcut_prefetch = true;
    cfg.prefix_reuse = true;
    cfg.worker.drive0_pct = 50u;
    cfg.worker.prefill_chunk_size = 64u;
#ifdef NC5F_VARIANT_NANO
    cfg.worker.kv_slots = 4u;
    cfg.worker.max_batch = 1u;
#else
    cfg.worker.kv_slots = 8u;
    cfg.worker.max_batch = 4u;
#endif
    cfg.worker.gdp_host_park = true;
    cfg.worker.protect_min_tokens = 2048u;
    cfg.max_queue = 16u;
    cfg.decode_per_prefill_chunk = 4u;
    cfg.preempt_enabled = true;
    cfg.host = "127.0.0.1";
    cfg.port = kDefaultPort;
    cfg.model_id = NC5F_VARIANT_NAME;
    cfg.reasoning_effort = "high";
    cfg.max_output_tokens = kDefaultMaxOutput;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) cfg.worker.model_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) cfg.worker.mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) cfg.worker.mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--mirror") == 0) cfg.worker.mzg2_dir2_is_mirror = true;
        else if (strcmp(argv[i], "--drive0-pct") == 0 && i + 1 < argc) cfg.worker.drive0_pct = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) cfg.worker.mtp_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) cfg.mmproj_path = argv[++i];
        else if (strcmp(argv[i], "--mmproj-stream") == 0) cfg.mmproj_stream = true;
        else if (strcmp(argv[i], "--no-prefix-reuse") == 0) cfg.prefix_reuse = false;
        else if (strcmp(argv[i], "--mtp-k") == 0 && i + 1 < argc) { cfg.mtp_k = (uint32_t)strtoul(argv[++i], NULL, 10); cfg.mtp_k_set = true; }
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) cfg.worker.slots_per_layer = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg.worker.max_context = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--kv-slots") == 0 && i + 1 < argc) cfg.worker.kv_slots = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) cfg.worker.max_batch = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--decode-per-prefill-chunk") == 0 && i + 1 < argc) cfg.decode_per_prefill_chunk = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-queue") == 0 && i + 1 < argc) cfg.max_queue = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--gdp-host-park") == 0) cfg.worker.gdp_host_park = true;
        else if (strcmp(argv[i], "--no-gdp-host-park") == 0) cfg.worker.gdp_host_park = false;
        else if (strcmp(argv[i], "--protect-min-tokens") == 0 && i + 1 < argc) cfg.worker.protect_min_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-preempt") == 0) cfg.preempt_enabled = false;
        else if (strcmp(argv[i], "--static-q8") == 0) cfg.worker.static_q8 = true;
        else if (strcmp(argv[i], "--disk-embed") == 0) cfg.worker.disk_embed = true;
        else if (strcmp(argv[i], "--mtp-draft-q4") == 0) cfg.worker.mtp_draft_q4 = true;
        else if (strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) {
            const char *raw_chunk = argv[++i];
            if (!parse_prefill_chunk_arg(raw_chunk, &cfg.worker.prefill_chunk_size)) {
                fprintf(stderr, "invalid --prefill-chunk '%s' (expected integer 1..%u for %s)\n",
                        raw_chunk, NC5F_MAX_PREFILL_CHUNK, NC5F_VARIANT_NAME);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--reasoning-effort") == 0 && i + 1 < argc) cfg.reasoning_effort = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) cfg.model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) cfg.host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) cfg.port = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) cfg.api_key = argv[++i];
        else if (strcmp(argv[i], "--max-output-tokens") == 0 && i + 1 < argc) cfg.max_output_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-shortcut") == 0) cfg.worker.shortcut_prefetch = false;
        else if (strcmp(argv[i], "--half-life") == 0 && i + 1 < argc) cfg.worker.dlfu_half_life = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--per-layer-dlfu") == 0) cfg.worker.cache_policy = ERGO_CACHE_POLICY_PER_LAYER_DLFU;
        else if (strcmp(argv[i], "--force-raw") == 0) cfg.worker.force_raw_gguf = true;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!cfg.worker.model_dir) {
        print_usage(argv[0]);
        return 2;
    }
    if (!cfg.mtp_k_set) {
        cfg.mtp_k = cfg.worker.mtp_gguf_path ? 2u : 0u;
    }
    if (cfg.mtp_k > 3u) cfg.mtp_k = 3u;
    if (!is_valid_prefill_chunk(cfg.worker.prefill_chunk_size)) {
        fprintf(stderr, "invalid --prefill-chunk %u (expected 1..%u for %s)\n",
                cfg.worker.prefill_chunk_size, NC5F_MAX_PREFILL_CHUNK, NC5F_VARIANT_NAME);
        return 2;
    }
    if (cfg.worker.kv_slots == 0u) cfg.worker.kv_slots = 1u;
    if (cfg.worker.kv_slots > NC5F_SCHED_MAX_SLOTS) cfg.worker.kv_slots = NC5F_SCHED_MAX_SLOTS;
    if (cfg.worker.max_batch == 0u) cfg.worker.max_batch = 1u;
    if (cfg.worker.max_batch > NC5F_SCHED_MAX_BATCH) cfg.worker.max_batch = NC5F_SCHED_MAX_BATCH;
    if (cfg.worker.max_batch > cfg.worker.kv_slots) cfg.worker.max_batch = cfg.worker.kv_slots;
    if (cfg.max_queue == 0u) cfg.max_queue = 16u;
    if (cfg.max_queue > NC5F_SCHED_MAX_QUEUE) cfg.max_queue = NC5F_SCHED_MAX_QUEUE;

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    char err[512];
    ServerState st{};
    st.cfg = cfg;
    pthread_mutex_init(&st.mu, NULL);
    pthread_cond_init(&st.cv, NULL);
    nc5f_scheduler_config scfg;
    nc5f_scheduler_config_init(&scfg);
    scfg.max_queue = cfg.max_queue;
    scfg.max_batch = cfg.worker.max_batch;
    scfg.decode_per_prefill_chunk = cfg.decode_per_prefill_chunk;
    scfg.preempt_enabled = cfg.preempt_enabled && (cfg.worker.kv_slots >= 2u);
    nc5f_scheduler_init(&st.sched, &scfg);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!nc5f_tokenizer_create(&st.tok, cfg.worker.model_dir, err, sizeof err)) {
        fprintf(stderr, "[ERROR] tokenizer load failed: %s\n", err);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "[INIT] loaded tekken-num3 tokenizer in %.1f ms (vocab=%u)\n",
            elapsed_s(t0, t1) * 1e3, nc5f_tokenizer_vocab_size(st.tok));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!nc5f_worker_create(&st.worker, &cfg.worker, err, sizeof err)) {
        fprintf(stderr, "[ERROR] worker create failed: %s\n", err);
        nc5f_tokenizer_destroy(st.tok);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if (cfg.mmproj_path && cfg.mmproj_path[0]) {
        struct timespec vt0, vt1;
        clock_gettime(CLOCK_MONOTONIC, &vt0);
        if (!nc5f_vision_create_ex(&st.vision, cfg.mmproj_path, cfg.mmproj_stream, err, sizeof err)) {
            fprintf(stderr, "[ERROR] vision encoder load failed: %s\n", err);
            nc5f_worker_destroy(st.worker);
            nc5f_tokenizer_destroy(st.tok);
            return 1;
        }
        clock_gettime(CLOCK_MONOTONIC, &vt1);
        fprintf(stderr, "[INIT] %s Pixtral vision encoder in %.2fs%s\n",
                cfg.mmproj_stream ? "indexed layer-streamed" : "loaded",
                elapsed_s(vt0, vt1),
                cfg.mmproj_stream ? " (0 B permanent VRAM)" : "");
    }

    snprintf(st.system_fingerprint, sizeof st.system_fingerprint,
             "%s-%s-%s%s%s",
             NC5F_FINGERPRINT_PREFIX,
             nc5f_worker_is_static_q8(st.worker) ? "q8" : "bf16",
             nc5f_worker_using_mzg2(st.worker) ? "mzg2" : "raw",
             nc5f_worker_has_mtp(st.worker) ? "-mtp" : "",
             st.vision ? "-vis" : "");

    const int lfd = create_listen_socket(cfg.host, cfg.port);
    if (lfd < 0) {
        fprintf(stderr, "[ERROR] bind/listen %s:%u failed: %s\n",
                cfg.host, (unsigned)cfg.port, strerror(errno));
        nc5f_vision_destroy(st.vision);
        nc5f_worker_destroy(st.worker);
        nc5f_tokenizer_destroy(st.tok);
        return 1;
    }
    g_listen_fd = lfd;

    refresh_health_snapshot(&st);
    pthread_mutex_lock(&st.mu);
    st.ready = true;
    pthread_mutex_unlock(&st.mu);

    pthread_t worker_tid;
    if (pthread_create(&worker_tid, NULL, inference_worker_thread, &st) != 0) {
        fprintf(stderr, "[ERROR] pthread_create failed\n");
        close(lfd);
        nc5f_vision_destroy(st.vision);
        nc5f_worker_destroy(st.worker);
        nc5f_tokenizer_destroy(st.tok);
        return 1;
    }

    fprintf(stderr,
            "[READY] moonshine nc5f_server on http://%s:%u (model=%s, %.2fs load, "
            "static=%s, slots=%u/L, ctx=%u, kv_slots=%u(max_batch=%u,host_park=%s,preempt=%s), max_queue=%u, "
            "chunk=%u, mzg2=%s, mtp=%s(K=%u), vision=%s, prefix_reuse=%s, shortcut=%s, "
            "VmRSS=%.2f GiB, VmSwap=%llu KiB)\n",
            cfg.host, (unsigned)cfg.port, cfg.model_id, elapsed_s(t0, t1),
            nc5f_worker_is_static_q8(st.worker) ? "Q8_128" : "BF16",
            cfg.worker.slots_per_layer, cfg.worker.max_context,
            cfg.worker.kv_slots, cfg.worker.max_batch, cfg.worker.gdp_host_park ? "ON" : "OFF",
            scfg.preempt_enabled ? "ON" : "OFF", cfg.max_queue,
            cfg.worker.prefill_chunk_size,
            nc5f_worker_using_mzg2(st.worker) ? "ON" : "OFF",
            nc5f_worker_has_mtp(st.worker) ? "ON" : "OFF", cfg.mtp_k,
            st.vision ? (nc5f_vision_is_streamed(st.vision) ? "STREAM" : "ON") : "OFF",
            cfg.prefix_reuse ? "ON" : "OFF",
            cfg.worker.shortcut_prefetch ? "ON" : "OFF",
            (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
            (unsigned long long)nc5f_worker_vm_swap_kib());

    while (!g_stop) {
        struct pollfd pfd;
        pfd.fd = lfd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int pr = poll(&pfd, 1, 250);
        if (pr <= 0) continue;

        struct sockaddr_storage ss;
        socklen_t slen = sizeof ss;
        int cfd = accept(lfd, (struct sockaddr *)&ss, &slen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (g_stop) break;
            continue;
        }
        struct timeval tv;
        tv.tv_sec = kSocketTimeoutSec;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

        HttpRequest hreq;
        int err_status = 400;
        if (!read_http_request(cfd, &hreq, &err_status)) {
            const char *st_text = (err_status == 408) ? "Request Timeout"
                                : (err_status == 413) ? "Payload Too Large"
                                : (err_status == 431) ? "Request Header Fields Too Large"
                                                      : "Bad Request";
            send_http_error(cfd, err_status, st_text,
                            "invalid_request_error", "http_parse", "malformed or timed-out HTTP request");
            close(cfd);
            continue;
        }

        if (strcmp(hreq.method, "OPTIONS") == 0) {
            send_http_cors_options(cfd);
            http_request_free(&hreq);
            close(cfd);
            continue;
        }
        if (strcmp(hreq.method, "GET") == 0 && strcmp(hreq.path, "/health") == 0) {
            handle_health(cfd, &st);
            http_request_free(&hreq);
            close(cfd);
            continue;
        }
        if (!check_auth(&cfg, &hreq)) {
            send_http_error(cfd, 401, "Unauthorized", "authentication_error",
                            "invalid_api_key", "missing or invalid Bearer token");
            http_request_free(&hreq);
            close(cfd);
            continue;
        }
        if (strcmp(hreq.method, "GET") == 0 && strcmp(hreq.path, "/v1/models") == 0) {
            handle_models(cfd, &st);
            http_request_free(&hreq);
            close(cfd);
            continue;
        }
        if (strcmp(hreq.method, "POST") == 0 && strcmp(hreq.path, "/v1/chat/completions") == 0) {
            ActiveRequest *admitted = NULL;
            const bool ok = prepare_request_on_intake(&st, cfd, &hreq, &admitted);
            http_request_free(&hreq);
            if (!ok) {
                close(cfd);
            }
            continue;
        }

        send_http_error(cfd, 404, "Not Found", "invalid_request_error",
                        "not_found", "unknown endpoint");
        http_request_free(&hreq);
        close(cfd);
    }

    fprintf(stderr, "[SHUTDOWN] stopping moonshine nc5f_server...\n");
    pthread_mutex_lock(&st.mu);
    nc5f_scheduler_stop(&st.sched);
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);

    pthread_join(worker_tid, NULL);
    close(lfd);
    nc5f_vision_destroy(st.vision);
    nc5f_worker_destroy(st.worker);
    nc5f_tokenizer_destroy(st.tok);
    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    fprintf(stderr, "[SHUTDOWN] clean exit.\n");
    return 0;
}

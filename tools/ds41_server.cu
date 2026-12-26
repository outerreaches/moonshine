#include "ds41_dspark.h"
#include "ds41_tokenizer.h"
#include "ds41_vision.h"
#include "ds41_worker.h"
#include "ergo_openai.h"
extern "C" {
#include "k3_json.h"
#include "nc5f_spec_sample.h"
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
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <deque>
#include <new>
#include <string>
#include <vector>

namespace {

constexpr uint16_t kDefaultPort           = 8080u;
constexpr uint32_t kDefaultMaxOutput      = 8192u;
constexpr uint32_t kMaxOutputCap          = 65536u;
constexpr uint32_t kDefaultMaxQueue       = 16u;
constexpr uint32_t kMaxQueueCap           = 64u;
constexpr uint32_t kDefaultParkRamMiB     = 1024u;
constexpr uint32_t kShortPrefillThreshold         = 1024u;
constexpr uint32_t kMaxPreemptionsPerReq          = 8u;
constexpr uint32_t kMaxDecodePreemptionsPerReq    = 8u;
constexpr uint32_t kDecodePreemptFirstSliceTokens = 8u;
constexpr uint32_t kDecodePreemptSliceTokens      = 16u;
constexpr uint32_t kDecodePreemptMinRemaining     = 16u;
constexpr uint32_t kSmallDecodeRemaining          = 128u;
constexpr uint32_t kDecodeRrSliceShortCtx         = 64u;
constexpr uint32_t kDecodeRrSliceMedCtx           = 128u;
constexpr uint32_t kDecodeRrSliceLongCtx          = 256u;
constexpr uint32_t kMaxBypassesPerReq             = 8u;
constexpr uint32_t kMaxDecodeTurnsBypassingWaiting = 8u;
constexpr uint32_t kSoloWriterColdWaitMult        = 4u;
constexpr uint32_t kPrefillRrChunksShortCtx       = 1u;
constexpr uint32_t kPrefillRrChunksMedCtx         = 2u;
constexpr uint32_t kPrefillRrChunksLongCtx        = 4u;
constexpr uint64_t kLiveCkptCloneMinAvailBytes    = 4ull * 1024ull * 1024ull * 1024ull;
constexpr double   kSseKeepaliveSec       = 5.0;
constexpr size_t   kMaxHeaders            = 64u * 1024u;
constexpr size_t   kMaxBody               = 48u * 1024u * 1024u;
constexpr int      kSocketTimeoutSec      = 30;
constexpr int      kSseWriteTimeoutSec    = 5;
constexpr char     kDefaultModelId[]      = "DeepSeek-V4.1-Flash-1214";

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

const char *rlens_mode_name(ds41_rlens_mode m)
{
    switch (m) {
        case DS41_RLENS_OFF:         return "off";
        case DS41_RLENS_SCREEN:      return "screen";
        case DS41_RLENS_SAME_LAYER:  return "same";
        case DS41_RLENS_CROSS_LAYER: return "cross";
        default:                     return "unknown";
    }
}

struct ServerConfig {
    ds41_worker_config worker;
    bool               slots_explicit;
    const char        *dspark_path;
    uint32_t           draft_max;
    bool               draft_max_set;
    float              draft_p_min;
    const char        *mmproj_path;
    bool               mmproj_stream;
    const char        *host;
    const char        *api_key;
    const char        *model_id;
    const char        *reasoning_effort;
    uint16_t           port;
    uint32_t           max_output_tokens;
    uint32_t           kv_slots;
    bool               prefix_reuse;
    uint32_t           max_queue;
    bool               preempt_enabled;
    const char        *kv_park_dir;
    uint32_t           kv_park_ram_mib;
};

struct Ds41SessionSlot {
    bool                   valid = false;
    std::vector<uint32_t>  token_ids;
    uint32_t               wmma_len = 0u;
    uint64_t               last_used_seq = 0u;
    char                   owner_comp_id[64]{};
    ds41_session_snapshot *snapshot = NULL; /* non-NULL when parked in host RAM */
    std::string            disk_path;       /* non-empty when spilled to NVMe park dir */
    size_t                 disk_bytes = 0u;
    ds41_snapshot_meta     meta{};          /* mirrors snapshot metadata for 0-I/O prefix scoring */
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
    memset(r, 0, sizeof(*r));
}

struct Ds41StreamEmitter;

enum Ds41ReqState {
    DS41_REQ_WAITING          = 0,
    DS41_REQ_PREEMPTED        = 1,
    DS41_REQ_DECODE_PREEMPTED = 2,
    DS41_REQ_ACTIVE           = 3
};

struct Ds41PendingReq {
    uint64_t                           req_seq = 0u;
    int                                fd = -1;
    Ds41ReqState                       state = DS41_REQ_WAITING;
    time_t                             created = 0;
    char                               comp_id[64]{};
    std::string                        model_name;
    ergo_openai_request                req{};
    bool                               req_parsed = false;
    std::string                        effort;
    std::string                        json_schema;
    bool                               thinking_explicit = false;
    bool                               drop_thinking = true;
    bool                               thinking_open = true;
    int                                think_budget = 60;
    std::string                        img_marker_prefix;
    std::vector<std::vector<uint8_t>>  raw_images;
    std::vector<ds41_vision_output>    vis_outs;
    double                             vis_ms = 0.0;
    ergo_token_buffer                  prompt{ NULL, 0u, 0u };
    const float                      **embd_overrides = NULL;
    std::vector<ds41_prefill_span>     spans;
    bool                               prompt_rendered = false;
    bool                               sse_started = false;
    uint32_t                           max_gen = 0u;
    uint32_t                           reused_len = 0u;
    size_t                             pf_len = 0u;
    bool                               greedy = true;

    /* Per-turn cache-source & queue/active timing telemetry */
    int                                cache_src_slot = -1;
    const char                        *cache_src_tier = "none";
    char                               cache_src_comp_id[64]{};
    size_t                             first_est_new = 0u;
    bool                               has_first_est = false;
    bool                               ever_dispatched = false;
    struct timespec                    t_first_dispatch{};
    double                             active_inf_s = 0.0;

    /* Cooperative prefill/decode preemption & fairness state */
    ds41_prefill_cursor               *pf_cursor = NULL;
    ds41_session_snapshot             *preempt_snap = NULL;
    std::string                        preempt_disk_path;
    size_t                             preempt_disk_bytes = 0u;
    uint32_t                           preempt_count = 0u;
    uint32_t                           decode_preempt_count = 0u;
    uint32_t                           waiting_interruptions = 0u;
    uint32_t                           bypass_count = 0u;
    uint32_t                           decode_turn_bypasses = 0u;
    uint64_t                           last_run_seq = 0u;
    double                             pf_accum_s = 0.0;
    ds41_step_stats                    pf_stats{};

    /* Persistent decode state across DS41_REQ_DECODE_PREEMPTED yields */
    Ds41StreamEmitter                 *decode_em = NULL;
    bool                               decode_started = false;
    bool                               decode_use_dspark = false;
    bool                               decode_claim_kv_slot = false;
    uint32_t                           decode_anchor = 0u;
    nc5f_sample_params                 decode_sparams{};
    double                             gen_accum_s = 0.0;
    uint64_t                           decode_sp_drafted = 0u;
    uint64_t                           decode_sp_accepted = 0u;
    uint64_t                           decode_dec_hits = 0u;
    uint64_t                           decode_dec_misses = 0u;
    std::vector<uint32_t>              decode_cached_ids;
    ds41_dspark_snapshot              *decode_dspark_snap = NULL;
    ds41_boundary_checkpoint          *decode_boundary_ckpt = NULL;
    bool                               decode_ckpt_clone_failed = false;

    struct timespec                    t_admit{};
    struct timespec                    t_last_ka{};
};

void pending_req_destroy(Ds41PendingReq *r);

struct ServerState {
    ServerConfig          cfg;
    ds41_tokenizer       *tok;
    ds41_worker          *worker;
    ds41_dspark          *dspark;
    ds41_vision          *vision;
    char                  system_fingerprint[128];

    /* Multi-slot RAM/NVMe-tiered session table (0 B extra GTT; active_slot is resident in worker). */
    std::vector<Ds41SessionSlot> kv_slots;
    int                          active_slot;
    std::vector<uint32_t>        cached_seq_ids;
    bool                         cached_seq_valid;
    bool                         borrowed_live_prefix;
    bool                         live_ckpt_clone_failed;
    char                         active_decode_comp_id[64];
    uint64_t                     park_file_seq;
    uint64_t                     dispatch_seq;

    /* Reusable host logits buffer for T > 0 sampling ([DS41_MAX_VERIFY_TOKENS, 129280] F32). */
    std::vector<float>           sample_logits_buf;

    /* Multi-request queues: incoming is locked by mu; ready_queue is worker-thread private. */
    pthread_mutex_t              tok_mu;
    pthread_mutex_t              mu;
    pthread_cond_t               cv;
    std::deque<Ds41PendingReq *> incoming;
    std::deque<Ds41PendingReq *> ready_queue;
    uint32_t                     in_flight_count;
    const char                  *phase;
    bool                         stopping;
    bool                         ready;
    bool                         quarantined;
    char                         quarantine_reason[256];

    uint64_t                     completion_seq;
    uint64_t                     requests_served;
    uint64_t                     total_prompt_tokens;
    uint64_t                     total_cached_tokens;
    uint64_t                     prefix_reuse_hits;
    uint64_t                     kv_slot_switches;
    uint64_t                     kv_slot_evictions;
    uint64_t                     kv_parked_bytes;
    uint64_t                     kv_parked_aux_bytes;
    uint64_t                     kv_parked_disk_bytes;
    uint64_t                     kv_disk_spills;
    uint64_t                     kv_disk_spill_failures;
    uint64_t                     kv_disk_reloads;
    uint32_t                     kv_disk_slots;
    uint32_t                     kv_slots_used;
    bool                         kv_disk_degraded;
    bool                         kv_park_over_budget;
    uint64_t                     prefill_preemptions;
    uint64_t                     decode_preemptions;
    uint64_t                     total_completion_tokens;
    uint64_t                     vision_images_encoded;
    bool                         rlens_paused;
    uint32_t                     cache_res_lower;
    uint32_t                     cache_res_upper;
};

/* ---------------- Socket & HTTP I/O helpers ---------------- */

bool write_all_fd(int fd, const void *buf, size_t n)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    while (sent < n) {
        ssize_t w = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        sent += (size_t)w;
    }
    return true;
}

bool client_disconnected(int fd)
{
    if (fd < 0) return true;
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
        hdr, sizeof(hdr),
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
    (void)write_all_fd(fd, payload.data(), payload.size());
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
    return write_all_fd(fd, kHdr, sizeof(kHdr) - 1u);
}

bool read_http_request(int fd, HttpRequest *req, int *out_err_status)
{
    memset(req, 0, sizeof(*req));
    *out_err_status = 400;

    char *buf = (char *)malloc(kMaxHeaders + 1u);
    if (!buf) { *out_err_status = 500; return false; }
    size_t got = 0u;
    char *hdr_end = NULL;
    while (got < kMaxHeaders) {
        ssize_t n = recv(fd, buf + got, kMaxHeaders - got, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { free(buf); return false; }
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
            ssize_t n = recv(fd, req->body + pos, content_length - pos, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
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
        if (v == -2) break;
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

    if (!body || body_len == 0u || (!strstr(body, "image_url") && !strstr(body, "\"image\""))) {
        return true;
    }

    k3_json_document doc;
    memset(&doc, 0, sizeof(doc));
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

    char pfx[64];
    uint64_t salt = nonce ^ UINT64_C(0x9e3779b97f4a7c15);
    for (;;) {
        snprintf(pfx, sizeof(pfx), "@@DS41IMG_%016llx_", (unsigned long long)salt);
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
            snprintf(repl, sizeof(repl), "{\"type\":\"text\",\"text\":\"%s%zu>\"}", pfx, img_idx);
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

/* ---------------- DS4.1 Streaming Emitter ---------------- */

struct Ds41StreamEmitter {
    const ds41_tokenizer      *tok = NULL;
    const ergo_openai_request *req = NULL;
    int                        fd = -1;
    bool                       sse_started = false;
    bool                       thinking_open = false;
    bool                       allow_tools = false;
    const char                *comp_id = NULL;
    time_t                     created = 0;
    const char                *model_name = NULL;
    const char                *fingerprint = NULL;

    ds41_stream_parser         parser{};
    bool                       parser_inited = false;
    size_t                     content_emitted_bytes = 0u;
    size_t                     tool_idx = 0u;
    bool                       stopped = false;
    bool                       parse_error = false;
    const char                *finish_reason = "length";
    size_t                     gen_count = 0u;

    ~Ds41StreamEmitter()
    {
        if (parser_inited) {
            ds41_stream_parser_free(&parser);
            parser_inited = false;
        }
    }

    void init(const ds41_tokenizer *t, const ergo_openai_request *r, int client_fd,
              bool sse, bool think_open, const char *cid, time_t cr,
              const char *mname, const char *fp)
    {
        if (parser_inited) {
            ds41_stream_parser_free(&parser);
            parser_inited = false;
        }
        tok = t; req = r; fd = client_fd; sse_started = sse; thinking_open = think_open;
        const bool has_tools = (r && r->tool_name_count > 0u && r->tool_names != NULL);
        allow_tools = has_tools && (r->tool_choice != ERGO_TOOL_CHOICE_NONE);
        comp_id = cid; created = cr; model_name = mname; fingerprint = fp;
        content_emitted_bytes = 0u;
        tool_idx = 0u;
        stopped = false;
        parse_error = false;
        finish_reason = "length";
        gen_count = 0u;

        char err[128];
        parser_inited = ds41_stream_parser_init(
            &parser, t, think_open, allow_tools,
            allow_tools ? (const char *const *)r->tool_names : NULL,
            allow_tools ? r->tool_name_count : 0u,
            (r && r->stop_count > 0u) ? (const char *const *)r->stop_seqs : NULL,
            r ? r->stop_count : 0u,
            err, sizeof(err));
        if (!parser_inited) parse_error = true;
    }

    void emit_delta(const ds41_stream_delta &d)
    {
        if (d.content_delta && d.content_delta_len > 0u) {
            content_emitted_bytes += d.content_delta_len;
        }
        if (sse_started && (d.reasoning_delta_len > 0u || d.content_delta_len > 0u)) {
            char *f = NULL; size_t fl = 0u; char err[128];
            if (ergo_openai_build_sse_chunk(comp_id, created, model_name, fingerprint,
                                            false,
                                            d.reasoning_delta, d.reasoning_delta_len,
                                            d.content_delta, d.content_delta_len,
                                            NULL, false, 0u, 0u, 0u,
                                            &f, &fl, err, sizeof(err))) {
                (void)write_all_fd(fd, f, fl);
                free(f);
            }
        }
        for (size_t i = 0u; i < d.tool_calls_delta_count; ++i) {
            if (sse_started) {
                char *f = NULL; size_t fl = 0u; char err[128];
                if (ergo_openai_build_sse_tool_call_chunk(
                        comp_id, created, model_name, fingerprint,
                        tool_idx, d.tool_calls_delta[i], &f, &fl, err, sizeof(err))) {
                    (void)write_all_fd(fd, f, fl);
                    free(f);
                }
            }
            tool_idx++;
        }
    }

    void push_token(uint32_t id)
    {
        if (stopped || !parser_inited) return;
        ++gen_count;
        ds41_stream_delta d{};
        char err[128];
        if (!ds41_stream_parser_push(&parser, id, &d, err, sizeof(err))) {
            parse_error = true;
            stopped = true;
            return;
        }
        emit_delta(d);
        stopped = parser.stopped;
        finish_reason = parser.finish_reason;
    }

    void finalize_stream()
    {
        if (!parser_inited) return;
        ds41_stream_delta d{};
        char err[128];
        if (!ds41_stream_parser_finish(&parser, &d, err, sizeof(err))) {
            parse_error = true;
            return;
        }
        emit_delta(d);
        stopped = parser.stopped;
        finish_reason = parser.finish_reason;
    }
};

void pending_req_destroy(Ds41PendingReq *r)
{
    if (!r) return;
    delete r->decode_em;
    r->decode_em = NULL;
    ds41_dspark_snapshot_destroy(r->decode_dspark_snap);
    r->decode_dspark_snap = NULL;
    ds41_boundary_checkpoint_destroy(r->decode_boundary_ckpt);
    r->decode_boundary_ckpt = NULL;
    ds41_prefill_cursor_destroy(r->pf_cursor);
    r->pf_cursor = NULL;
    ds41_session_snapshot_destroy(r->preempt_snap);
    r->preempt_snap = NULL;
    if (!r->preempt_disk_path.empty()) {
        (void)unlink(r->preempt_disk_path.c_str());
        r->preempt_disk_path.clear();
        r->preempt_disk_bytes = 0u;
    }
    free(r->embd_overrides);
    r->embd_overrides = NULL;
    for (auto &vo : r->vis_outs) ds41_vision_output_free(&vo);
    r->vis_outs.clear();
    ergo_token_buffer_free(&r->prompt);
    if (r->req_parsed) {
        ergo_openai_request_free(&r->req);
        r->req_parsed = false;
    }
    if (r->fd >= 0) {
        close(r->fd);
        r->fd = -1;
    }
    delete r;
}

/* Extract DS4.1 optional fields (reasoning_effort, enable_thinking, drop_thinking, response_format). */
void extract_ds41_extras(const char *json, size_t json_size,
                         const char *default_effort,
                         bool        parsed_enable_thinking,
                         std::string &out_effort,
                         bool        &out_thinking_explicit,
                         bool        &out_drop_thinking,
                         std::string &out_json_schema)
{
    out_effort = default_effort ? default_effort : "high";
    out_thinking_explicit = false;
    out_drop_thinking = true;
    out_json_schema.clear();

    k3_json_document doc;
    memset(&doc, 0, sizeof(doc));
    char dummy[64];
    if (!k3_json_parse(&doc, json, json_size, dummy, sizeof(dummy)) ||
        doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        return;
    }

    bool saw_effort = false;
    const int32_t re_tok = k3_json_object_get(&doc, doc.root, "reasoning_effort");
    if (re_tok >= 0 && doc.tokens[re_tok].type == K3_JSON_STRING) {
        char *s = NULL;
        if (k3_json_string_dup(&doc, re_tok, &s, dummy, sizeof(dummy)) && s && s[0]) {
            out_effort = s;
            saw_effort = true;
            free(s);
        }
    }
    const int32_t et_tok = k3_json_object_get(&doc, doc.root, "enable_thinking");
    bool tmp_b = false;
    if (et_tok >= 0 && k3_json_bool(&doc, et_tok, &tmp_b)) {
        out_thinking_explicit = true;
    }
    const int32_t ctk = k3_json_object_get(&doc, doc.root, "chat_template_kwargs");
    if (ctk >= 0 && doc.tokens[ctk].type == K3_JSON_OBJECT) {
        const int32_t cet = k3_json_object_get(&doc, ctk, "enable_thinking");
        if (cet >= 0 && k3_json_bool(&doc, cet, &tmp_b)) {
            out_thinking_explicit = true;
        }
        const int32_t cdt = k3_json_object_get(&doc, ctk, "drop_thinking");
        if (cdt >= 0 && k3_json_bool(&doc, cdt, &tmp_b)) {
            out_drop_thinking = tmp_b;
        }
    }
    if (!saw_effort && !parsed_enable_thinking) {
        out_effort = "none";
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

/* Sample one token from F32 logits[DS41_VOCAB_SIZE] using exact temperature/top_k/top_p. */
bool sample_dense_logits(const float *logits_f32, nc5f_sample_params *sp, uint32_t *out_tok)
{
    nc5f_sparse_dist p{};
    if (!nc5f_sparse_dist_from_dense(logits_f32, DS41_VOCAB_SIZE, sp->temperature, sp->top_k, sp->top_p, &p)) {
        return false;
    }
    *out_tok = nc5f_sparse_dist_sample(&p, &sp->rng_state, NULL);
    nc5f_sparse_dist_free(&p);
    return true;
}

/* ---------------- Tiered RAM -> Disk Session Slot Management ---------------- */

void clear_session_slot(Ds41SessionSlot &sl)
{
    ds41_session_snapshot_destroy(sl.snapshot);
    sl.snapshot = NULL;
    if (!sl.disk_path.empty()) {
        (void)unlink(sl.disk_path.c_str());
        sl.disk_path.clear();
        sl.disk_bytes = 0u;
    }
    sl.valid = false;
    sl.token_ids.clear();
    sl.wmma_len = 0u;
    sl.owner_comp_id[0] = '\0';
    memset(&sl.meta, 0, sizeof(sl.meta));
}

void update_slot_telemetry(ServerState *st, uint64_t add_sw, uint64_t add_ev)
{
    uint64_t ram_bytes = 0u;
    uint64_t aux_bytes = 0u;
    uint64_t disk_bytes = 0u;
    uint32_t disk_slots = 0u;
    uint32_t used = 0u;
    for (const auto &sl : st->kv_slots) {
        if (sl.valid) used++;
        if (sl.snapshot) ram_bytes += ds41_session_snapshot_bytes(sl.snapshot);
        if (!sl.disk_path.empty()) {
            disk_bytes += sl.disk_bytes;
            disk_slots++;
        }
    }
    for (const Ds41PendingReq *r : st->ready_queue) {
        if (r->preempt_snap) ram_bytes += ds41_session_snapshot_bytes(r->preempt_snap);
        if (!r->preempt_disk_path.empty()) disk_bytes += r->preempt_disk_bytes;
        if (r->decode_boundary_ckpt) aux_bytes += ds41_boundary_checkpoint_bytes(r->decode_boundary_ckpt);
        if (r->decode_dspark_snap) aux_bytes += ds41_dspark_snapshot_bytes(r->decode_dspark_snap);
        if (!r->decode_cached_ids.empty()) aux_bytes += r->decode_cached_ids.size() * sizeof(uint32_t);
    }
    const bool over_budget = (st->cfg.kv_park_dir && st->cfg.kv_park_dir[0]) &&
        (ram_bytes > (uint64_t)st->cfg.kv_park_ram_mib * 1024ull * 1024ull);
    const bool rlens_paused = ds41_worker_is_rlens_paused(st->worker);
    uint32_t res_lower = 0u, res_upper = 0u;
    ds41_worker_get_yoco_residency(st->worker, &res_lower, &res_upper);
    pthread_mutex_lock(&st->mu);
    st->kv_slot_switches += add_sw;
    st->kv_slot_evictions += add_ev;
    st->kv_parked_bytes = ram_bytes;
    st->kv_parked_aux_bytes = aux_bytes;
    st->kv_parked_disk_bytes = disk_bytes;
    st->kv_disk_slots = disk_slots;
    st->kv_slots_used = used;
    st->kv_park_over_budget = over_budget;
    st->rlens_paused = rlens_paused;
    st->cache_res_lower = res_lower;
    st->cache_res_upper = res_upper;
    pthread_mutex_unlock(&st->mu);
}

bool make_park_file_path(ServerState *st, std::string &out_path)
{
    if (!st->cfg.kv_park_dir || !st->cfg.kv_park_dir[0]) return false;
    char buf[1024];
    const unsigned long long seq = ++st->park_file_seq;
    const int n = snprintf(buf, sizeof(buf), "%s/ds41_park_%ld_%llu.m41s",
                           st->cfg.kv_park_dir, (long)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return false;
    out_path.assign(buf, (size_t)n);
    return true;
}

void enforce_park_ram_budget(ServerState *st)
{
    if (!st->cfg.kv_park_dir || !st->cfg.kv_park_dir[0]) return;
    const uint64_t budget = (uint64_t)st->cfg.kv_park_ram_mib * 1024ull * 1024ull;
    bool spill_failed = false;
    uint64_t fallback_evictions = 0u;

    for (;;) {
        uint64_t ram_bytes = 0u;
        int best_slot = -1;
        size_t best_slot_b = 0u;
        for (int i = 0; i < (int)st->kv_slots.size(); ++i) {
            const Ds41SessionSlot &sl = st->kv_slots[(size_t)i];
            if (!sl.snapshot) continue;
            const size_t b = ds41_session_snapshot_bytes(sl.snapshot);
            ram_bytes += b;
            if (best_slot < 0 || b > best_slot_b ||
                (b == best_slot_b && sl.last_used_seq < st->kv_slots[(size_t)best_slot].last_used_seq)) {
                best_slot = i;
                best_slot_b = b;
            }
        }
        Ds41PendingReq *best_preempt = NULL;
        size_t best_preempt_b = 0u;
        for (Ds41PendingReq *r : st->ready_queue) {
            if (!r->preempt_snap) continue;
            const size_t b = ds41_session_snapshot_bytes(r->preempt_snap);
            ram_bytes += b;
            if (!best_preempt || b > best_preempt_b ||
                (b == best_preempt_b && r->req_seq < best_preempt->req_seq)) {
                best_preempt = r;
                best_preempt_b = b;
            }
        }
        if (ram_bytes <= budget) break;

        std::string path;
        char perr[256];
        if (!make_park_file_path(st, path)) {
            spill_failed = true;
            break;
        }

        if (best_slot >= 0) {
            Ds41SessionSlot &sl = st->kv_slots[(size_t)best_slot];
            if (!ds41_session_snapshot_save_file(sl.snapshot, path.c_str(), perr, sizeof(perr))) {
                fprintf(stderr, "[WARN] disk spill slot %d failed: %s\n", best_slot, perr);
                spill_failed = true;
                break;
            }
            sl.disk_path = path;
            sl.disk_bytes = ds41_session_snapshot_bytes(sl.snapshot);
            ds41_session_snapshot_destroy(sl.snapshot);
            sl.snapshot = NULL;
            st->kv_disk_degraded = false;
            pthread_mutex_lock(&st->mu);
            st->kv_disk_spills++;
            pthread_mutex_unlock(&st->mu);
            continue;
        }
        if (best_preempt != NULL) {
            if (!ds41_session_snapshot_save_file(best_preempt->preempt_snap, path.c_str(), perr, sizeof(perr))) {
                fprintf(stderr, "[WARN] disk spill preempted req %s failed: %s\n", best_preempt->comp_id, perr);
                spill_failed = true;
                break;
            }
            best_preempt->preempt_disk_path = path;
            best_preempt->preempt_disk_bytes = ds41_session_snapshot_bytes(best_preempt->preempt_snap);
            ds41_session_snapshot_destroy(best_preempt->preempt_snap);
            best_preempt->preempt_snap = NULL;
            st->kv_disk_degraded = false;
            pthread_mutex_lock(&st->mu);
            st->kv_disk_spills++;
            pthread_mutex_unlock(&st->mu);
            continue;
        }
        break;
    }

    if (spill_failed) {
        st->kv_disk_degraded = true;
        pthread_mutex_lock(&st->mu);
        st->kv_disk_spill_failures++;
        pthread_mutex_unlock(&st->mu);

        /* Enforce RAM budget even when disk storage fails: evict replaceable completed RAM-parked
         * sessions (smallest/oldest first), while NEVER evicting paused mid-prefill requests. */
        for (;;) {
            uint64_t ram_bytes = 0u;
            constexpr uint32_t kProtectMinTokens = 2048u;
            int evict_small = -1;
            int evict_any = -1;
            for (int i = 0; i < (int)st->kv_slots.size(); ++i) {
                const Ds41SessionSlot &sl = st->kv_slots[(size_t)i];
                if (!sl.snapshot) continue;
                ram_bytes += ds41_session_snapshot_bytes(sl.snapshot);
                if (evict_any < 0 || sl.last_used_seq < st->kv_slots[(size_t)evict_any].last_used_seq) {
                    evict_any = i;
                }
                if (sl.wmma_len < kProtectMinTokens) {
                    if (evict_small < 0 || sl.last_used_seq < st->kv_slots[(size_t)evict_small].last_used_seq) {
                        evict_small = i;
                    }
                }
            }
            for (const Ds41PendingReq *r : st->ready_queue) {
                if (r->preempt_snap) ram_bytes += ds41_session_snapshot_bytes(r->preempt_snap);
            }
            if (ram_bytes <= budget) break;
            const int victim = (evict_small >= 0) ? evict_small : evict_any;
            if (victim < 0) break; /* only protected paused mid-prefill snapshots remain */
            fprintf(stderr, "[WARN] evicting replaceable parked slot %d to stay within %u MiB RAM budget\n",
                    victim, st->cfg.kv_park_ram_mib);
            clear_session_slot(st->kv_slots[(size_t)victim]);
            fallback_evictions++;
        }
    }

    update_slot_telemetry(st, 0u, fallback_evictions);
}

void sync_active_slot_metadata(ServerState *st)
{
    if (st->active_slot >= 0 && (size_t)st->active_slot < st->kv_slots.size()) {
        Ds41SessionSlot &asl = st->kv_slots[(size_t)st->active_slot];
        asl.valid = st->cached_seq_valid && !st->cached_seq_ids.empty();
        if (asl.valid) {
            if (asl.token_ids.size() != st->cached_seq_ids.size() || asl.token_ids != st->cached_seq_ids) {
                try {
                    asl.token_ids = st->cached_seq_ids;
                } catch (const std::bad_alloc &) {
                    asl.valid = false;
                    asl.token_ids.clear();
                    return;
                }
            }
            asl.wmma_len = ds41_worker_wmma_prefix_len(st->worker);
        }
    }
}

void park_active_slot(ServerState *st)
{
    if (st->borrowed_live_prefix) {
        ds41_worker_clear_boundary_checkpoint(st->worker);
    }
    st->borrowed_live_prefix = false;
    st->live_ckpt_clone_failed = false;
    st->active_decode_comp_id[0] = '\0';
    if (st->active_slot < 0 || (size_t)st->active_slot >= st->kv_slots.size()) {
        st->active_slot = -1;
        st->cached_seq_valid = false;
        st->cached_seq_ids.clear();
        return;
    }
    Ds41SessionSlot &cur = st->kv_slots[(size_t)st->active_slot];
    ds41_session_snapshot_destroy(cur.snapshot);
    cur.snapshot = NULL;
    if (!cur.disk_path.empty()) {
        (void)unlink(cur.disk_path.c_str());
        cur.disk_path.clear();
        cur.disk_bytes = 0u;
    }
    if (!st->cached_seq_valid || st->cached_seq_ids.empty()) {
        clear_session_slot(cur);
        st->active_slot = -1;
        return;
    }
    /* Truncate active worker to its reusable even full-WMMA prefix before snapshotting so long
     * assistant replies never waste trailing raw/DSpark snapshot rows on non-reusable decode rows. */
    const uint32_t wmma_even = ds41_worker_wmma_prefix_len(st->worker) & ~1u;
    const uint32_t cur_pos = ds41_worker_seq_pos(st->worker);
    char perr[256];
    if (wmma_even >= 64u && wmma_even < cur_pos) {
        if (!ds41_worker_truncate(st->worker, wmma_even, perr, sizeof(perr))) {
            clear_session_slot(cur);
            st->active_slot = -1;
            st->cached_seq_valid = false;
            st->cached_seq_ids.clear();
            return;
        }
        if (st->cached_seq_ids.size() > wmma_even) st->cached_seq_ids.resize(wmma_even);
    }
    if (wmma_even < 64u || !ds41_worker_can_truncate(st->worker, wmma_even)) {
        clear_session_slot(cur);
        st->active_slot = -1;
        st->cached_seq_valid = false;
        st->cached_seq_ids.clear();
        return;
    }
    ds41_session_snapshot *snap = NULL;
    if (!ds41_worker_save_snapshot(st->worker, 512u, &snap, perr, sizeof(perr))) {
        fprintf(stderr, "[WARN] park slot %d failed: %s\n", st->active_slot, perr);
        clear_session_slot(cur);
        st->active_slot = -1;
        st->cached_seq_valid = false;
        st->cached_seq_ids.clear();
        return;
    }
    cur.valid = true;
    cur.token_ids = std::move(st->cached_seq_ids);
    cur.wmma_len = ds41_worker_wmma_prefix_len(st->worker);
    cur.snapshot = snap;
    ds41_session_snapshot_get_meta(snap, &cur.meta);

    st->active_slot = -1;
    st->cached_seq_valid = false;
    st->cached_seq_ids.clear();
    enforce_park_ram_budget(st);
}

int pick_victim_slot(const ServerState *st)
{
    const int n = (int)st->kv_slots.size();
    if (n <= 0) return -1;
    for (int i = 0; i < n; ++i) {
        if (!st->kv_slots[(size_t)i].valid) return i;
    }
    /* Two-tier size-aware LRU: evict small (< 2048 tok) sessions before large coding chats! */
    constexpr uint32_t kProtectMinTokens = 2048u;
    int best_small = -1;
    int best_any = 0;
    for (int i = 0; i < n; ++i) {
        const Ds41SessionSlot &sl = st->kv_slots[(size_t)i];
        if (sl.last_used_seq < st->kv_slots[(size_t)best_any].last_used_seq) best_any = i;
        if (sl.wmma_len < kProtectMinTokens) {
            if (best_small < 0 || sl.last_used_seq < st->kv_slots[(size_t)best_small].last_used_seq) {
                best_small = i;
            }
        }
    }
    return (best_small >= 0) ? best_small : best_any;
}

uint32_t score_single_slot(const ServerState *st, int si, const uint32_t *prompt_ids, size_t prompt_count)
{
    const Ds41SessionSlot &sl = st->kv_slots[(size_t)si];
    if (!sl.valid || sl.token_ids.empty()) return 0u;
    const bool is_live = (si == st->active_slot);
    if (!is_live && sl.snapshot == NULL && sl.disk_path.empty()) return 0u;

    const uint32_t chunk_cap = ds41_worker_prefill_chunk_cap(st->worker);
    const uint32_t tail_cap = ds41_worker_yoco_tail_chunk_cap(st->worker);
    const bool yoco_on = ds41_worker_yoco_enabled(st->worker);
    const bool append_skip_on = ds41_worker_yoco_append_skip_enabled(st->worker);

    size_t lcp = 0u;
    const size_t lim = std::min(sl.token_ids.size(), prompt_count);
    while (lcp < lim && sl.token_ids[lcp] == prompt_ids[lcp]) lcp++;
    const uint32_t wmma_cap = is_live ? ds41_worker_wmma_prefix_len(st->worker) : sl.meta.wmma_prefix_valid_to;
    const uint32_t yoco_floor = is_live ? ds41_worker_yoco_valid_from(st->worker) : sl.meta.yoco_valid_from;
    if (!ds41_yoco_rewind_safe_ex(yoco_floor, prompt_count, chunk_cap, tail_cap, yoco_on, st->dspark != NULL)) {
        return 0u;
    }
    const size_t wmma_lcp = std::min(lcp, (size_t)wmma_cap);
    if (wmma_lcp < 64u) return 0u;

    auto can_trunc = [&](uint32_t k) -> bool {
        return is_live ? ds41_worker_can_truncate(st->worker, k)
                       : ds41_snapshot_meta_can_truncate(&sl.meta, k);
    };
    auto has_hist = [&](uint32_t p0, uint32_t cnt) -> bool {
        return is_live ? ds41_worker_has_dspark_history(st->worker, p0, cnt)
                       : ds41_snapshot_meta_has_dspark_history(&sl.meta, p0, cnt);
    };

    uint32_t keep = 0u;
    if (st->dspark != NULL) {
        const uint32_t k_fast = ds41_align_prefix_keep_ex(prompt_count, (uint32_t)wmma_lcp, chunk_cap, tail_cap, yoco_on);
        if (k_fast >= 64u && can_trunc(k_fast)) {
            const uint32_t need_from = (prompt_count > DS41_DSPARK_INJECT_KEEP)
                ? (uint32_t)(prompt_count - DS41_DSPARK_INJECT_KEEP) : 0u;
            const bool hist_ok = (k_fast <= need_from) || has_hist(need_from, k_fast - need_from);
            if (hist_ok) keep = k_fast;
        }
        if (keep == 0u && wmma_lcp > DS41_DSPARK_INJECT_KEEP) {
            const uint32_t k_ord = ds41_align_prefix_keep_ex(
                prompt_count, (uint32_t)(wmma_lcp - DS41_DSPARK_INJECT_KEEP), chunk_cap, tail_cap, yoco_on);
            if (k_ord >= 64u && can_trunc(k_ord)) keep = k_ord;
        }
    } else {
        const uint32_t k_plain = ds41_align_prefix_keep_ex(prompt_count, (uint32_t)wmma_lcp, chunk_cap, tail_cap, yoco_on);
        if (k_plain >= 64u && can_trunc(k_plain)) keep = k_plain;
    }
    if (keep >= 64u) {
        const bool will_append_skip = append_skip_on && yoco_on &&
            (ds41_yoco_compute_append_skip_len(keep, prompt_count - keep, chunk_cap, tail_cap, true) > 0u);
        if (!will_append_skip && ds41_should_yoco_restart(prompt_count, keep, yoco_on)) {
            keep = 0u;
        }
    }
    return (keep >= 64u) ? keep : 0u;
}

void find_best_prefix_slot(const ServerState *st,
                           const uint32_t    *prompt_ids,
                           size_t             prompt_count,
                           int               *out_slot,
                           uint32_t          *out_keep)
{
    int best_slot = -1;
    uint32_t best_keep = 0u;
    if (st->cfg.prefix_reuse && !st->kv_slots.empty() && prompt_ids && prompt_count > 0u) {
        for (int si = 0; si < (int)st->kv_slots.size(); ++si) {
            const uint32_t k = score_single_slot(st, si, prompt_ids, prompt_count);
            if (k > best_keep ||
                (k > 0u && k == best_keep &&
                 (si == st->active_slot ||
                  (best_slot != st->active_slot &&
                   st->kv_slots[(size_t)si].last_used_seq > st->kv_slots[(size_t)best_slot].last_used_seq)))) {
                best_keep = k;
                best_slot = si;
            }
        }
    }
    if (out_slot) *out_slot = best_slot;
    if (out_keep) *out_keep = best_keep;
}

/* Allow cloning the active decode's ~19 MiB boundary checkpoint for a waiting duplicate retry
 * only when host RAM headroom is healthy and the park budget is not exceeded. */
bool can_clone_live_boundary_ckpt(const ServerState *st)
{
    if (!st || st->kv_park_over_budget || st->live_ckpt_clone_failed) return false;
    if (!ds41_worker_has_boundary_checkpoint(st->worker, NULL)) return false;
    ds41_memory_stats ms{};
    if (!ds41_worker_get_memory_stats(&ms) ||
        ms.mem_available_bytes < kLiveCkptCloneMinAvailBytes) {
        return false;
    }
    return true;
}

/* Score a waiting prompt against the in-flight active decode's live GPU KV prefix (or the
 * live prefix just yielded by a paused decode). Prefers the live 2048-row rings (zero clone),
 * and when allow_ckpt is true also checks the worker's boundary_ckpt so retries arriving after
 * a resumed decode wraps past 512 raw/DSpark rows still reuse the prompt prefix. Sets
 * *out_needs_ckpt = true only when boundary_ckpt strictly improves the reusable keep length. */
uint32_t score_live_worker_prefix_ex(const ServerState *st,
                                     const uint32_t    *prompt_ids,
                                     size_t             prompt_count,
                                     bool               allow_ckpt,
                                     bool              *out_needs_ckpt)
{
    if (out_needs_ckpt) *out_needs_ckpt = false;
    if (!st || !st->cfg.prefix_reuse || st->active_slot >= 0 || !st->cached_seq_valid ||
        st->cached_seq_ids.empty() || !prompt_ids || prompt_count == 0u) {
        return 0u;
    }

    const uint32_t chunk_cap = ds41_worker_prefill_chunk_cap(st->worker);
    const uint32_t tail_cap = ds41_worker_yoco_tail_chunk_cap(st->worker);
    const bool yoco_on = ds41_worker_yoco_enabled(st->worker);
    const bool append_skip_on = ds41_worker_yoco_append_skip_enabled(st->worker);

    size_t lcp = 0u;
    const size_t lim = std::min(st->cached_seq_ids.size(), prompt_count);
    while (lcp < lim && st->cached_seq_ids[lcp] == prompt_ids[lcp]) lcp++;
    const uint32_t wmma_cap = ds41_worker_wmma_prefix_len(st->worker);
    const uint32_t yoco_floor = ds41_worker_yoco_valid_from(st->worker);
    if (!ds41_yoco_rewind_safe_ex(yoco_floor, prompt_count, chunk_cap, tail_cap, yoco_on, st->dspark != NULL)) {
        return 0u;
    }
    const size_t wmma_lcp = std::min(lcp, (size_t)wmma_cap);
    if (wmma_lcp < 64u) return 0u;

    auto eval_keep = [&](bool use_ckpt) -> uint32_t {
        auto can_trunc = [&](uint32_t pos) -> bool {
            return use_ckpt ? ds41_worker_can_truncate(st->worker, pos)
                            : ds41_worker_can_truncate_live(st->worker, pos);
        };
        auto has_hist = [&](uint32_t pos0, uint32_t cnt) -> bool {
            return use_ckpt ? ds41_worker_has_dspark_history(st->worker, pos0, cnt)
                            : ds41_worker_has_dspark_history_live(st->worker, pos0, cnt);
        };

        uint32_t keep = 0u;
        if (st->dspark != NULL) {
            const uint32_t k_fast = ds41_align_prefix_keep_ex(prompt_count, (uint32_t)wmma_lcp, chunk_cap, tail_cap, yoco_on);
            if (k_fast >= 64u && can_trunc(k_fast)) {
                const uint32_t need_from = (prompt_count > DS41_DSPARK_INJECT_KEEP)
                    ? (uint32_t)(prompt_count - DS41_DSPARK_INJECT_KEEP) : 0u;
                const bool hist_ok = (k_fast <= need_from) || has_hist(need_from, k_fast - need_from);
                if (hist_ok) keep = k_fast;
            }
            if (keep == 0u && wmma_lcp > DS41_DSPARK_INJECT_KEEP) {
                const uint32_t k_ord = ds41_align_prefix_keep_ex(
                    prompt_count, (uint32_t)(wmma_lcp - DS41_DSPARK_INJECT_KEEP), chunk_cap, tail_cap, yoco_on);
                if (k_ord >= 64u && can_trunc(k_ord)) keep = k_ord;
            }
        } else {
            const uint32_t k_plain = ds41_align_prefix_keep_ex(prompt_count, (uint32_t)wmma_lcp, chunk_cap, tail_cap, yoco_on);
            if (k_plain >= 64u && can_trunc(k_plain)) keep = k_plain;
        }
        if (keep >= 64u) {
            const bool will_append_skip = append_skip_on && yoco_on &&
                (ds41_yoco_compute_append_skip_len(keep, prompt_count - keep, chunk_cap, tail_cap, true) > 0u);
            if (!will_append_skip && ds41_should_yoco_restart(prompt_count, keep, yoco_on)) {
                keep = 0u;
            }
        }
        return (keep >= 64u) ? keep : 0u;
    };

    const uint32_t live_keep = eval_keep(false);
    uint32_t best_keep = live_keep;
    bool needs_ckpt = false;
    if (allow_ckpt && ds41_worker_has_boundary_checkpoint(st->worker, NULL)) {
        const uint32_t ckpt_keep = eval_keep(true);
        if (ckpt_keep > live_keep) {
            best_keep = ckpt_keep;
            needs_ckpt = true;
        }
    }
    if (out_needs_ckpt) *out_needs_ckpt = needs_ckpt;
    return best_keep;
}

uint32_t score_live_worker_prefix(const ServerState *st, const uint32_t *prompt_ids, size_t prompt_count)
{
    const bool allow_ckpt = st && (st->borrowed_live_prefix || can_clone_live_boundary_ckpt(st));
    return score_live_worker_prefix_ex(st, prompt_ids, prompt_count, allow_ckpt, NULL);
}

bool is_backend_device_faulted(const ServerState *st)
{
    if (!st) return false;
    if (ds41_worker_is_device_faulted(st->worker)) return true;
    if (st->dspark && ds41_dspark_is_device_faulted(st->dspark)) return true;
    return false;
}

bool restore_parked_snapshot_to_worker(ServerState            *st,
                                       ds41_session_snapshot *&snap_ref,
                                       std::string            &disk_path_ref,
                                       size_t                 &disk_bytes_ref,
                                       char                   *err,
                                       size_t                  err_size,
                                       bool                   *out_device_fault = NULL)
{
    if (out_device_fault) *out_device_fault = false;
    ds41_session_snapshot *snap = snap_ref;
    snap_ref = NULL;
    if (!snap && !disk_path_ref.empty()) {
        const bool loaded = ds41_session_snapshot_load_file(disk_path_ref.c_str(), &snap, err, err_size);
        (void)unlink(disk_path_ref.c_str());
        disk_path_ref.clear();
        disk_bytes_ref = 0u;
        if (!loaded) return false;
        pthread_mutex_lock(&st->mu);
        st->kv_disk_reloads++;
        pthread_mutex_unlock(&st->mu);
    }
    if (!snap) {
        snprintf(err, err_size, "parked snapshot missing");
        return false;
    }
    const bool ok = ds41_worker_restore_snapshot(st->worker, snap, err, err_size);
    ds41_session_snapshot_destroy(snap);
    if (!ok && ds41_worker_is_device_faulted(st->worker)) {
        if (out_device_fault) *out_device_fault = true;
    }
    return ok;
}

/* ---------------- HTTP Route Handlers & Intake ---------------- */

void handle_health(int fd, ServerState *st)
{
    ds41_memory_stats ms{};
    (void)ds41_worker_get_memory_stats(&ms);
    const double avail_gib = (double)ms.mem_available_bytes / (1024.0 * 1024.0 * 1024.0);
    const double rss_gib   = (double)ms.vm_rss_bytes / (1024.0 * 1024.0 * 1024.0);
    const uint64_t swap_kib = ms.vm_swap_bytes / 1024ull;

    pthread_mutex_lock(&st->mu);
    const bool ready = st->ready && !st->quarantined && !st->stopping;
    const char *phase = st->quarantined ? "quarantined" : (st->stopping ? "stopping" : st->phase);
    const uint32_t qdepth = st->in_flight_count;
    const bool inflight = (qdepth > 0u);
    const uint64_t reqs = st->requests_served;
    const uint64_t ptoks = st->total_prompt_tokens;
    const uint64_t cached_toks = st->total_cached_tokens;
    const uint64_t phits = st->prefix_reuse_hits;
    const uint64_t kv_sw = st->kv_slot_switches;
    const uint64_t kv_ev = st->kv_slot_evictions;
    const double   kv_parked_mib = (double)st->kv_parked_bytes / (1024.0 * 1024.0);
    const double   kv_parked_aux_mib = (double)st->kv_parked_aux_bytes / (1024.0 * 1024.0);
    const double   kv_parked_disk_mib = (double)st->kv_parked_disk_bytes / (1024.0 * 1024.0);
    const uint64_t kv_spills = st->kv_disk_spills;
    const uint64_t kv_spill_fails = st->kv_disk_spill_failures;
    const uint64_t kv_reloads = st->kv_disk_reloads;
    const uint32_t kv_disk_slots = st->kv_disk_slots;
    const uint32_t kv_used = st->kv_slots_used;
    const bool     kv_over_budget = st->kv_park_over_budget;
    const uint64_t pree = st->prefill_preemptions;
    const uint64_t dec_pree = st->decode_preemptions;
    const uint64_t ctoks = st->total_completion_tokens;
    const uint64_t vimgs = st->vision_images_encoded;
    const bool     rlens_paused = st->rlens_paused;
    const uint32_t res_lower = st->cache_res_lower;
    const uint32_t res_upper = st->cache_res_upper;
    const char *status_str = ready ? "ok" : (st->quarantined ? "quarantined" : (st->stopping ? "stopping" : "loading"));
    pthread_mutex_unlock(&st->mu);

    char body[4096];
    const int n = snprintf(
        body, sizeof(body),
        "{"
        "\"status\":\"%s\","
        "\"ready\":%s,"
        "\"phase\":\"%s\","
        "\"inflight\":%s,"
        "\"queue_depth\":%u,"
        "\"max_queue\":%u,"
        "\"preempt_enabled\":%s,"
        "\"prefill_preemptions\":%llu,"
        "\"decode_preemptions\":%llu,"
        "\"model\":\"%s\","
        "\"max_context\":%u,"
        "\"seq_pos\":%u,"
        "\"slots_per_layer\":%u,"
        "\"prefill_chunk\":%u,"
        "\"compact_kv\":%s,"
        "\"dspark\":%s,"
        "\"draft_max\":%u,"
        "\"draft_p_min\":%.2f,"
        "\"rlens\":\"%s\","
        "\"rlens_adaptive\":%s,"
        "\"rlens_paused\":%s,"
        "\"cache_res_lower\":%u,"
        "\"cache_res_upper\":%u,"
        "\"vision\":%s,"
        "\"vision_stream\":%s,"
        "\"prefix_reuse\":%s,"
        "\"kv_slots_total\":%u,"
        "\"kv_slots_used\":%u,"
        "\"kv_parked_mib\":%.2f,"
        "\"kv_parked_aux_mib\":%.2f,"
        "\"kv_parked_disk_mib\":%.2f,"
        "\"kv_park_ram_mib\":%u,"
        "\"kv_park_over_budget\":%s,"
        "\"kv_disk_slots\":%u,"
        "\"kv_disk_spills\":%llu,"
        "\"kv_disk_spill_failures\":%llu,"
        "\"kv_disk_reloads\":%llu,"
        "\"kv_slot_switches\":%llu,"
        "\"kv_slot_evictions\":%llu,"
        "\"requests_served\":%llu,"
        "\"total_prompt_tokens\":%llu,"
        "\"total_cached_tokens\":%llu,"
        "\"prefix_reuse_hits\":%llu,"
        "\"total_completion_tokens\":%llu,"
        "\"vision_images_encoded\":%llu,"
        "\"mem_avail_gib\":%.3f,"
        "\"vm_rss_gib\":%.3f,"
        "\"vm_swap_kib\":%llu"
        "}",
        status_str,
        ready ? "true" : "false",
        phase,
        inflight ? "true" : "false",
        qdepth,
        st->cfg.max_queue,
        st->cfg.preempt_enabled ? "true" : "false",
        (unsigned long long)pree,
        (unsigned long long)dec_pree,
        st->cfg.model_id,
        ds41_worker_max_context(st->worker),
        ds41_worker_seq_pos(st->worker),
        st->cfg.worker.slots_per_layer,
        st->cfg.worker.prefill_chunk_size,
        ds41_worker_is_compact_kv(st->worker) ? "true" : "false",
        st->dspark ? "true" : "false",
        st->dspark ? st->cfg.draft_max : 0u,
        st->cfg.draft_p_min,
        rlens_mode_name(st->cfg.worker.rlens_mode),
        ds41_worker_is_rlens_adaptive(st->worker) ? "true" : "false",
        rlens_paused ? "true" : "false",
        res_lower,
        res_upper,
        st->vision ? "true" : "false",
        (st->vision && ds41_vision_is_streamed(st->vision)) ? "true" : "false",
        st->cfg.prefix_reuse ? "true" : "false",
        st->cfg.kv_slots,
        kv_used,
        kv_parked_mib,
        kv_parked_aux_mib,
        kv_parked_disk_mib,
        st->cfg.kv_park_ram_mib,
        kv_over_budget ? "true" : "false",
        kv_disk_slots,
        (unsigned long long)kv_spills,
        (unsigned long long)kv_spill_fails,
        (unsigned long long)kv_reloads,
        (unsigned long long)kv_sw,
        (unsigned long long)kv_ev,
        (unsigned long long)reqs,
        (unsigned long long)ptoks,
        (unsigned long long)cached_toks,
        (unsigned long long)phits,
        (unsigned long long)ctoks,
        (unsigned long long)vimgs,
        avail_gib,
        rss_gib,
        (unsigned long long)swap_kib);
    send_http_json(fd, ready ? 200 : 503, ready ? "OK" : "Service Unavailable", body, (size_t)n);
}

void handle_models(int fd, const ServerState *st)
{
    char body[512];
    const int n = snprintf(
        body, sizeof(body),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\","
        "\"object\":\"model\",\"created\":1766500000,\"owned_by\":\"moonshine\"}]}",
        st->cfg.model_id);
    send_http_json(fd, 200, "OK", body, (size_t)n);
}

/* Parse, validate, render text-only prompts, send SSE admission headers, and enqueue into st->incoming.
 * Takes ownership of `cfd` on success (returns true); on failure sends an HTTP error response and
 * leaves `cfd` for caller to close (returns false). */
bool admit_chat_completion(ServerState *st, int cfd, const HttpRequest *hreq)
{
    pthread_mutex_lock(&st->mu);
    if (st->quarantined) {
        pthread_mutex_unlock(&st->mu);
        send_http_error(cfd, 503, "Service Unavailable", "server_error",
                        "quarantined", "worker quarantined after internal error");
        return false;
    }
    if (st->stopping || g_stop) {
        pthread_mutex_unlock(&st->mu);
        send_http_error(cfd, 503, "Service Unavailable", "server_error",
                        "server_stopping", "server is shutting down");
        return false;
    }
    if (st->in_flight_count >= st->cfg.max_queue) {
        pthread_mutex_unlock(&st->mu);
        send_http_error(cfd, 429, "Too Many Requests", "rate_limit_error",
                        "server_busy", "request queue full");
        return false;
    }
    st->in_flight_count++;
    const uint64_t req_seq = ++st->completion_seq;
    pthread_mutex_unlock(&st->mu);

    auto release_reservation = [&]() {
        pthread_mutex_lock(&st->mu);
        if (st->in_flight_count > 0u) st->in_flight_count--;
        pthread_cond_broadcast(&st->cv);
        pthread_mutex_unlock(&st->mu);
    };

    Ds41PendingReq *r = new (std::nothrow) Ds41PendingReq();
    if (!r) {
        release_reservation();
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "oom", "out of memory");
        return false;
    }
    r->req_seq = req_seq;
    r->fd = cfd;
    r->created = time(NULL);
    snprintf(r->comp_id, sizeof(r->comp_id), "chatcmpl-ds41-%llu", (unsigned long long)req_seq);
    clock_gettime(CLOCK_MONOTONIC, &r->t_admit);
    r->t_last_ka = r->t_admit;

    char err[512];
    err[0] = '\0';

    std::string rewritten_body;
    if (!extract_multimodal_images(hreq->body ? hreq->body : "", hreq->body_size,
                                   st->vision != NULL, req_seq ^ (uint64_t)r->created,
                                   rewritten_body, r->img_marker_prefix, r->raw_images,
                                   err, sizeof(err))) {
        r->fd = -1;
        pending_req_destroy(r);
        release_reservation();
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "vision_error", err);
        return false;
    }
    const char  *parse_body = rewritten_body.empty() ? (hreq->body ? hreq->body : "") : rewritten_body.c_str();
    const size_t parse_len  = rewritten_body.empty() ? hreq->body_size : rewritten_body.size();

    if (!ergo_openai_parse_request(parse_body, parse_len,
                                   st->cfg.max_output_tokens, kMaxOutputCap,
                                   &r->req, err, sizeof(err))) {
        r->fd = -1;
        pending_req_destroy(r);
        release_reservation();
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "invalid_request", err);
        return false;
    }
    r->req_parsed = true;

    extract_ds41_extras(parse_body, parse_len, st->cfg.reasoning_effort, r->req.enable_thinking,
                        r->effort, r->thinking_explicit, r->drop_thinking, r->json_schema);

    ds41_chat_options copts;
    ds41_chat_options_init(&copts);
    copts.tools_json = (r->req.tool_choice == ERGO_TOOL_CHOICE_NONE) ? NULL : r->req.tools_json;
    copts.reasoning_effort = r->effort.c_str();
    copts.response_format_json = r->json_schema.empty() ? NULL : r->json_schema.c_str();
    copts.enable_thinking = r->req.enable_thinking;
    copts.thinking_explicit = r->thinking_explicit;
    copts.drop_thinking = r->drop_thinking;

    if (!ds41_chat_resolve_thinking(&copts, &r->thinking_open, &r->think_budget, err, sizeof(err))) {
        r->fd = -1;
        pending_req_destroy(r);
        release_reservation();
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "template_error", err);
        return false;
    }

    r->model_name = (r->req.model && strcmp(r->req.model, ERGO_OPENAI_MODEL_ID) != 0)
                        ? r->req.model
                        : st->cfg.model_id;
    r->greedy = (r->req.temperature <= 1e-6f);

    /* Render text-only prompts immediately on CPU (guarded by tok_mu for ICU regex safety) so
     * the scheduler knows exact prompt length & prefix reuse hit before preemption decisions. */
    if (r->raw_images.empty()) {
        pthread_mutex_lock(&st->tok_mu);
        const bool render_ok = ds41_chat_render_mm(
            st->tok, r->req.messages, r->req.message_count, &copts, &r->prompt, NULL, err, sizeof(err));
        pthread_mutex_unlock(&st->tok_mu);
        if (!render_ok) {
            r->fd = -1;
            pending_req_destroy(r);
            release_reservation();
            send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "template_error", err);
            return false;
        }
        const uint32_t max_ctx = ds41_worker_max_context(st->worker);
        if (r->prompt.count == 0u || r->prompt.count >= max_ctx) {
            r->fd = -1;
            pending_req_destroy(r);
            release_reservation();
            send_http_error(cfd, 400, "Bad Request", "invalid_request_error",
                            "context_length_exceeded",
                            "prompt length exceeds configured context window");
            return false;
        }
        r->max_gen = r->req.max_tokens;
        if (r->prompt.count + r->max_gen > max_ctx) {
            r->max_gen = (uint32_t)(max_ctx - r->prompt.count);
        }
        r->prompt_rendered = true;
    }

    /* Tighten socket write timeout so SSE keepalives/chunks never stall the worker thread. */
    struct timeval stv;
    stv.tv_sec = kSseWriteTimeoutSec;
    stv.tv_usec = 0;
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

    /* For validated text-only streaming requests, open SSE immediately so keepalives work while queued. */
    if (r->req.stream && r->prompt_rendered) {
        if (!send_sse_headers(cfd)) {
            r->fd = -1;
            pending_req_destroy(r);
            release_reservation();
            return false;
        }
        r->sse_started = true;
        char *f = NULL; size_t fl = 0u;
        if (ergo_openai_build_sse_chunk(r->comp_id, r->created, r->model_name.c_str(),
                                        st->system_fingerprint, true,
                                        NULL, 0u, NULL, 0u, NULL, false,
                                        0u, 0u, 0u, &f, &fl, err, sizeof(err))) {
            const bool wok = write_all_fd(cfd, f, fl);
            free(f);
            if (!wok) {
                r->fd = -1;
                pending_req_destroy(r);
                release_reservation();
                return false;
            }
        }
    }

    pthread_mutex_lock(&st->mu);
    if (st->stopping || g_stop || st->quarantined) {
        const bool was_quarantined = st->quarantined;
        char qmsg[256];
        if (was_quarantined) {
            snprintf(qmsg, sizeof(qmsg), "%s",
                     st->quarantine_reason[0] ? st->quarantine_reason
                                              : "worker quarantined after internal error");
        } else {
            snprintf(qmsg, sizeof(qmsg), "server is shutting down");
        }
        if (st->in_flight_count > 0u) st->in_flight_count--;
        pthread_cond_broadcast(&st->cv);
        pthread_mutex_unlock(&st->mu);
        const char *code = was_quarantined ? "quarantined" : "server_stopping";
        if (r->sse_started) {
            send_sse_error_and_done(cfd, "server_error", code, qmsg);
        } else {
            send_http_error(cfd, 503, "Service Unavailable", "server_error", code, qmsg);
        }
        r->fd = -1;
        pending_req_destroy(r);
        return false;
    }
    st->incoming.push_back(r);
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);
    return true;
}

/* ---------------- Worker Queue Servicing, Preemption & Execution ---------------- */

void finish_in_flight_decrement(ServerState *st)
{
    pthread_mutex_lock(&st->mu);
    if (st->in_flight_count > 0u) st->in_flight_count--;
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);
}

void drain_incoming_locked(ServerState *st)
{
    while (!st->incoming.empty()) {
        st->ready_queue.push_back(st->incoming.front());
        st->incoming.pop_front();
    }
}

void service_queued_requests(ServerState *st)
{
    pthread_mutex_lock(&st->mu);
    drain_incoming_locked(st);
    pthread_mutex_unlock(&st->mu);

    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    bool removed_any = false;

    for (auto it = st->ready_queue.begin(); it != st->ready_queue.end(); ) {
        Ds41PendingReq *r = *it;
        bool drop = (g_stop != 0) || client_disconnected(r->fd);
        if (!drop && r->sse_started && elapsed_s(r->t_last_ka, now) >= kSseKeepaliveSec) {
            if (!write_all_fd(r->fd, ": keepalive\n\n", 13u)) {
                drop = true;
            } else {
                r->t_last_ka = now;
            }
        }
        if (drop) {
            it = st->ready_queue.erase(it);
            pending_req_destroy(r);
            finish_in_flight_decrement(st);
            removed_any = true;
        } else {
            ++it;
        }
    }
    if (removed_any) update_slot_telemetry(st, 0u, 0u);
}

size_t estimate_request_work_tokens(const ServerState *st, Ds41PendingReq *r)
{
    if (r->state == DS41_REQ_PREEMPTED && r->pf_cursor != NULL) {
        return ds41_prefill_cursor_remaining_tokens(r->pf_cursor);
    }
    if (r->state == DS41_REQ_DECODE_PREEMPTED) {
        return (size_t)kShortPrefillThreshold + 1u;
    }
    if (!r->raw_images.empty() || !r->prompt_rendered) {
        return (size_t)kShortPrefillThreshold + 1u; /* treat unencoded multimodal as non-short */
    }
    int best_slot = -1;
    uint32_t best_keep = 0u;
    find_best_prefix_slot(st, r->prompt.ids, r->prompt.count, &best_slot, &best_keep);
    const uint32_t live_keep = score_live_worker_prefix(st, r->prompt.ids, r->prompt.count);
    if (live_keep > best_keep) best_keep = live_keep;
    const size_t est = (r->prompt.count > best_keep) ? (r->prompt.count - best_keep) : 0u;
    if (!r->has_first_est) {
        r->first_est_new = est;
        r->has_first_est = true;
    }
    return est;
}

bool has_short_waiting_request(ServerState *st)
{
    for (Ds41PendingReq *r : st->ready_queue) {
        if (r->state != DS41_REQ_WAITING) continue;
        if (estimate_request_work_tokens(st, r) <= kShortPrefillThreshold) return true;
    }
    return false;
}

bool has_decode_preempted_peer(const ServerState *st)
{
    for (const Ds41PendingReq *r : st->ready_queue) {
        if (r->state == DS41_REQ_DECODE_PREEMPTED) return true;
    }
    return false;
}

bool has_rr_preempted_peer(const ServerState *st)
{
    for (const Ds41PendingReq *r : st->ready_queue) {
        if (r->state == DS41_REQ_DECODE_PREEMPTED || r->state == DS41_REQ_PREEMPTED) return true;
    }
    return false;
}

bool has_long_waiting_request(ServerState *st)
{
    for (Ds41PendingReq *r : st->ready_queue) {
        if (r->state != DS41_REQ_WAITING) continue;
        if (estimate_request_work_tokens(st, r) > kShortPrefillThreshold) return true;
    }
    return false;
}

/* True when another paused decode, paused cold prefill, or short/warm waiting request with a
 * long-reply generation cap (> kSmallDecodeRemaining) is queued to compete for turns. */
bool has_decode_peer_competitor(ServerState *st)
{
    for (Ds41PendingReq *w : st->ready_queue) {
        if (w->state == DS41_REQ_DECODE_PREEMPTED || w->state == DS41_REQ_PREEMPTED) return true;
        if (w->state == DS41_REQ_WAITING && w->max_gen > kSmallDecodeRemaining &&
            estimate_request_work_tokens(st, w) <= kShortPrefillThreshold) {
            return true;
        }
    }
    return false;
}

uint32_t decode_rr_slice_tokens_for_pos(uint32_t seq_pos)
{
    if (seq_pos <= 32768u) return kDecodeRrSliceShortCtx;
    if (seq_pos <= 131072u) return kDecodeRrSliceMedCtx;
    return kDecodeRrSliceLongCtx;
}

uint32_t prefill_rr_chunks_for_pos(uint32_t seq_pos)
{
    if (seq_pos <= 32768u) return kPrefillRrChunksShortCtx;
    if (seq_pos <= 131072u) return kPrefillRrChunksMedCtx;
    return kPrefillRrChunksLongCtx;
}

void claim_active_slot_after_decode(ServerState *st, Ds41PendingReq *r)
{
    st->borrowed_live_prefix = false;
    st->live_ckpt_clone_failed = false;
    st->active_decode_comp_id[0] = '\0';
    if (!r || !r->decode_claim_kv_slot || !st->cached_seq_valid || st->cached_seq_ids.empty() ||
        st->kv_slots.empty()) {
        st->active_slot = -1;
        return;
    }
    uint64_t ev_inc = 0u;
    const int victim = pick_victim_slot(st);
    if (victim < 0) {
        st->active_slot = -1;
        return;
    }
    if (st->kv_slots[(size_t)victim].valid) ev_inc++;
    clear_session_slot(st->kv_slots[(size_t)victim]);
    st->active_slot = victim;
    Ds41SessionSlot &asl = st->kv_slots[(size_t)victim];
    try {
        asl.token_ids = st->cached_seq_ids;
    } catch (const std::bad_alloc &) {
        clear_session_slot(asl);
        st->active_slot = -1;
        update_slot_telemetry(st, 0u, ev_inc);
        return;
    }
    asl.valid = true;
    asl.wmma_len = ds41_worker_wmma_prefix_len(st->worker);
    asl.last_used_seq = r->req_seq;
    snprintf(asl.owner_comp_id, sizeof(asl.owner_comp_id), "%s", r->comp_id);
    update_slot_telemetry(st, 0u, ev_inc);
}

void fail_and_close_pending_req(ServerState *st, Ds41PendingReq *r,
                                int http_status, const char *status_text,
                                const char *code, const char *msg)
{
    if (!r) return;
    const char *m = (msg && msg[0]) ? msg : "internal server error";
    const char *c = (code && code[0]) ? code : "internal_error";
    if (r->sse_started) {
        send_sse_error_and_done(r->fd, "server_error", c, m);
    } else {
        send_http_error(r->fd, http_status, status_text, "server_error", c, m);
    }
    pending_req_destroy(r);
    finish_in_flight_decrement(st);
}

/* Atomically quarantine the server on worker/GPU fault, fail the triggering request, drain every
 * incoming, waiting, and preempted peer (HTTP 503 or SSE error + [DONE]), and release parked files. */
void quarantine_and_drain_all(ServerState *st, Ds41PendingReq *failed_cur,
                              const char *failed_code, const char *failed_msg)
{
    pthread_mutex_lock(&st->mu);
    st->quarantined = true;
    st->phase = "quarantined";
    if (failed_msg && failed_msg[0]) {
        snprintf(st->quarantine_reason, sizeof(st->quarantine_reason),
                 "worker quarantined after %s: %s",
                 (failed_code && failed_code[0]) ? failed_code : "internal error",
                 failed_msg);
    } else if (!st->quarantine_reason[0]) {
        snprintf(st->quarantine_reason, sizeof(st->quarantine_reason),
                 "worker quarantined after internal error");
    }
    drain_incoming_locked(st);
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);

    st->active_slot = -1;
    st->cached_seq_valid = false;
    st->cached_seq_ids.clear();
    st->borrowed_live_prefix = false;
    st->live_ckpt_clone_failed = false;
    st->active_decode_comp_id[0] = '\0';
    for (auto &sl : st->kv_slots) clear_session_slot(sl);

    if (failed_cur != NULL) {
        fail_and_close_pending_req(st, failed_cur, 500, "Internal Server Error", failed_code, failed_msg);
    }

    for (;;) {
        pthread_mutex_lock(&st->mu);
        drain_incoming_locked(st);
        pthread_mutex_unlock(&st->mu);
        if (st->ready_queue.empty()) break;
        Ds41PendingReq *peer = st->ready_queue.front();
        st->ready_queue.pop_front();
        fail_and_close_pending_req(st, peer, 503, "Service Unavailable",
                                   "quarantined", "worker quarantined after internal error");
    }
    update_slot_telemetry(st, 0u, 0u);
}

Ds41PendingReq *pick_next_request(ServerState *st)
{
    if (st->ready_queue.empty()) return NULL;

    sync_active_slot_metadata(st);

    /* 1. Strict anti-starvation for waiting, prefill-paused, and decode-paused requests: once a
     *    request hits its preemption cap, has been bypassed by younger short jobs kMaxBypassesPerReq
     *    times, OR is a waiting prompt passed by kMaxDecodeTurnsBypassingWaiting ordinary decode
     *    turns, schedule the oldest such job unconditionally. When the oldest due job is a bypassed
     *    (not interruption-capped) paused decode, break ties among bypassed paused decodes by
     *    least-recently-run (last_run_seq, then req_seq) so concurrent lookup bursts share turns
     *    evenly across paused writers instead of repeating the oldest writer. */
    auto starved_it = st->ready_queue.end();
    for (auto it = st->ready_queue.begin(); it != st->ready_queue.end(); ++it) {
        Ds41PendingReq *cand = *it;
        const bool pf_capped = (cand->state == DS41_REQ_PREEMPTED &&
                                cand->preempt_count >= kMaxPreemptionsPerReq);
        const bool dec_capped = (cand->state == DS41_REQ_DECODE_PREEMPTED &&
                                 cand->waiting_interruptions >= kMaxDecodePreemptionsPerReq);
        const bool wait_rr_due = (st->cfg.preempt_enabled &&
                                  cand->state == DS41_REQ_WAITING &&
                                  cand->decode_turn_bypasses >= kMaxDecodeTurnsBypassingWaiting);
        if (pf_capped || dec_capped || cand->bypass_count >= kMaxBypassesPerReq || wait_rr_due) {
            if (starved_it == st->ready_queue.end() || cand->req_seq < (*starved_it)->req_seq) {
                starved_it = it;
            }
        }
    }
    if (starved_it != st->ready_queue.end()) {
        auto is_bypassed_decode = [](const Ds41PendingReq *w) {
            return w->state == DS41_REQ_DECODE_PREEMPTED &&
                   w->bypass_count >= kMaxBypassesPerReq &&
                   w->waiting_interruptions < kMaxDecodePreemptionsPerReq;
        };
        if (is_bypassed_decode(*starved_it)) {
            for (auto it = st->ready_queue.begin(); it != st->ready_queue.end(); ++it) {
                if (is_bypassed_decode(*it) &&
                    ((*it)->last_run_seq < (*starved_it)->last_run_seq ||
                     ((*it)->last_run_seq == (*starved_it)->last_run_seq &&
                      (*it)->req_seq < (*starved_it)->req_seq))) {
                    starved_it = it;
                }
            }
        }
        Ds41PendingReq *r = *starved_it;
        r->bypass_count = 0u;
        r->decode_turn_bypasses = 0u;
        st->ready_queue.erase(starved_it);
        return r;
    }

    /* 2. Short cold prompt OR warm prefix hit (<= 1024 new tokens): lowest latency first,
     *    recording a bypass on every older waiting or paused request it jumps ahead of. */
    if (st->cfg.preempt_enabled) {
        auto short_it = st->ready_queue.end();
        for (auto it = st->ready_queue.begin(); it != st->ready_queue.end(); ++it) {
            if ((*it)->state == DS41_REQ_WAITING &&
                estimate_request_work_tokens(st, *it) <= kShortPrefillThreshold) {
                if (short_it == st->ready_queue.end() || (*it)->req_seq < (*short_it)->req_seq) {
                    short_it = it;
                }
            }
        }
        if (short_it != st->ready_queue.end()) {
            Ds41PendingReq *r = *short_it;
            for (Ds41PendingReq *other : st->ready_queue) {
                if (other != r && other->req_seq < r->req_seq) {
                    other->bypass_count++;
                }
            }
            r->decode_turn_bypasses = 0u;
            st->ready_queue.erase(short_it);
            return r;
        }
    }

    /* 3a. Among paused decodes with an inherently short generation cap (max_gen <= 128), prefer
     *     the oldest one so brief interrupted streams finish promptly without long mid-stream
     *     silences, while longer round-robin streams keep fair slice alternation to completion. */
    if (st->cfg.preempt_enabled) {
        auto small_dec_it = st->ready_queue.end();
        for (auto it = st->ready_queue.begin(); it != st->ready_queue.end(); ++it) {
            Ds41PendingReq *cand = *it;
            if (cand->state == DS41_REQ_DECODE_PREEMPTED && cand->decode_em != NULL &&
                cand->max_gen <= kSmallDecodeRemaining &&
                cand->max_gen <= cand->decode_em->gen_count + kSmallDecodeRemaining) {
                if (small_dec_it == st->ready_queue.end() || cand->req_seq < (*small_dec_it)->req_seq) {
                    small_dec_it = it;
                }
            }
        }
        if (small_dec_it != st->ready_queue.end()) {
            Ds41PendingReq *r = *small_dec_it;
            for (Ds41PendingReq *other : st->ready_queue) {
                if (other == r) continue;
                if (other->req_seq < r->req_seq) {
                    other->bypass_count++;
                }
                if (other->state == DS41_REQ_WAITING) {
                    other->decode_turn_bypasses++;
                }
            }
            r->bypass_count = 0u;
            r->decode_turn_bypasses = 0u;
            st->ready_queue.erase(small_dec_it);
            return r;
        }
    }

    /* 3b. Resume least-recently-run paused request (round-robin across overlapping large-max_tokens
     *     streams and interleaved cold prefills, tie-broken by oldest req_seq) before starting a
     *     brand-new long cold prefill. Ordinary paused-decode turns count toward any waiting cold
     *     prompt's bounded first-service budget so writers cannot starve waiting cold prompts. */
    auto pre_it = st->ready_queue.end();
    for (auto it = st->ready_queue.begin(); it != st->ready_queue.end(); ++it) {
        Ds41PendingReq *cand = *it;
        if (cand->state == DS41_REQ_PREEMPTED || cand->state == DS41_REQ_DECODE_PREEMPTED) {
            if (pre_it == st->ready_queue.end() ||
                cand->last_run_seq < (*pre_it)->last_run_seq ||
                (cand->last_run_seq == (*pre_it)->last_run_seq && cand->req_seq < (*pre_it)->req_seq)) {
                pre_it = it;
            }
        }
    }
    if (pre_it != st->ready_queue.end()) {
        Ds41PendingReq *r = *pre_it;
        if (st->cfg.preempt_enabled && r->state == DS41_REQ_DECODE_PREEMPTED) {
            for (Ds41PendingReq *other : st->ready_queue) {
                if (other != r && other->state == DS41_REQ_WAITING) {
                    other->decode_turn_bypasses++;
                }
            }
        }
        r->bypass_count = 0u;
        r->decode_turn_bypasses = 0u;
        st->ready_queue.erase(pre_it);
        return r;
    }

    /* 4. FIFO fallback (oldest req_seq). */
    auto fifo_it = st->ready_queue.begin();
    for (auto it = st->ready_queue.begin(); it != st->ready_queue.end(); ++it) {
        if ((*it)->req_seq < (*fifo_it)->req_seq) fifo_it = it;
    }
    Ds41PendingReq *r = *fifo_it;
    r->bypass_count = 0u;
    r->decode_turn_bypasses = 0u;
    st->ready_queue.erase(fifo_it);
    return r;
}

/* Prepare multimodal encoding + prompt rendering on the worker thread (for image requests only). */
bool prepare_multimodal_on_worker(ServerState *st, Ds41PendingReq *r, char *err, size_t err_size)
{
    if (r->prompt_rendered) return true;
    r->vis_outs.resize(r->raw_images.size());
    std::vector<const float *> vis_ptrs(r->raw_images.size(), NULL);
    std::vector<uint32_t>      vis_tok_counts(r->raw_images.size(), 0u);
    r->vis_ms = 0.0;
    for (size_t i = 0u; i < r->raw_images.size(); ++i) {
        if (!ds41_vision_encode_memory(st->vision, r->raw_images[i].data(), r->raw_images[i].size(),
                                       &r->vis_outs[i], err, err_size)) {
            if (!r->sse_started) send_http_error(r->fd, 400, "Bad Request", "invalid_request_error", "vision_decode_error", err);
            return false;
        }
        vis_ptrs[i] = r->vis_outs[i].embd_f32;
        vis_tok_counts[i] = r->vis_outs[i].n_tokens;
        r->vis_ms += r->vis_outs[i].preproc_ms + r->vis_outs[i].encode_ms;
    }

    ds41_chat_options copts;
    ds41_chat_options_init(&copts);
    copts.tools_json = (r->req.tool_choice == ERGO_TOOL_CHOICE_NONE) ? NULL : r->req.tools_json;
    copts.reasoning_effort = r->effort.c_str();
    copts.response_format_json = r->json_schema.empty() ? NULL : r->json_schema.c_str();
    copts.enable_thinking = r->req.enable_thinking;
    copts.thinking_explicit = r->thinking_explicit;
    copts.drop_thinking = r->drop_thinking;
    copts.image_marker_prefix = r->img_marker_prefix.c_str();
    copts.image_embds_f32 = vis_ptrs.data();
    copts.image_token_counts = vis_tok_counts.data();
    copts.image_count = r->raw_images.size();

    pthread_mutex_lock(&st->tok_mu);
    const bool render_ok = ds41_chat_render_mm(
        st->tok, r->req.messages, r->req.message_count, &copts, &r->prompt,
        &r->embd_overrides, err, err_size);
    pthread_mutex_unlock(&st->tok_mu);
    if (!render_ok) {
        if (!r->sse_started) send_http_error(r->fd, 400, "Bad Request", "invalid_request_error", "template_error", err);
        return false;
    }

    const uint32_t max_ctx = ds41_worker_max_context(st->worker);
    if (r->prompt.count == 0u || r->prompt.count >= max_ctx) {
        if (!r->sse_started) {
            send_http_error(r->fd, 400, "Bad Request", "invalid_request_error",
                            "context_length_exceeded",
                            "prompt length exceeds configured context window");
        }
        return false;
    }
    r->max_gen = r->req.max_tokens;
    if (r->prompt.count + r->max_gen > max_ctx) {
        r->max_gen = (uint32_t)(max_ctx - r->prompt.count);
    }
    r->prompt_rendered = true;

    if (r->req.stream && !r->sse_started) {
        if (!send_sse_headers(r->fd)) return false;
        r->sse_started = true;
        char *f = NULL; size_t fl = 0u;
        if (ergo_openai_build_sse_chunk(r->comp_id, r->created, r->model_name.c_str(),
                                        st->system_fingerprint, true,
                                        NULL, 0u, NULL, 0u, NULL, false,
                                        0u, 0u, 0u, &f, &fl, err, err_size)) {
            (void)write_all_fd(r->fd, f, fl);
            free(f);
        }
    }
    return true;
}

enum Ds41RunResult {
    DS41_RUN_FINISHED    = 0,
    DS41_RUN_PREEMPTED   = 1,
    DS41_RUN_QUARANTINED = 2
};

/* Execute one turn (or resume a preempted prefill).
 *   DS41_RUN_FINISHED:    caller destroys `r` and decrements in_flight_count.
 *   DS41_RUN_PREEMPTED:   `r` was cooperatively re-queued on st->ready_queue.
 *   DS41_RUN_QUARANTINED: quarantine_and_drain_all already failed/closed `r` and all peers. */
Ds41RunResult run_or_resume_request(ServerState *st, Ds41PendingReq *r)
{
    char err[512];
    err[0] = '\0';

    if (g_stop || client_disconnected(r->fd)) return DS41_RUN_FINISHED;

    struct timespec t_slice0;
    clock_gettime(CLOCK_MONOTONIC, &t_slice0);
    if (!r->ever_dispatched) {
        r->ever_dispatched = true;
        r->t_first_dispatch = t_slice0;
    }

    if (!r->prompt_rendered) {
        if (!prepare_multimodal_on_worker(st, r, err, sizeof(err))) return DS41_RUN_FINISHED;
    }

    if (!r->greedy && st->sample_logits_buf.size() < (size_t)DS41_MAX_VERIFY_TOKENS * DS41_VOCAB_SIZE) {
        try {
            st->sample_logits_buf.resize((size_t)DS41_MAX_VERIFY_TOKENS * DS41_VOCAB_SIZE);
        } catch (const std::bad_alloc &) {
            if (r->sse_started) {
                send_sse_error_and_done(r->fd, "server_error", "oom", "out of memory allocating sampling buffer");
            } else {
                send_http_error(r->fd, 500, "Internal Server Error", "server_error", "oom",
                                "out of memory allocating sampling buffer");
            }
            return DS41_RUN_FINISHED;
        }
    }

    uint64_t slot_sw_inc = 0u;
    uint64_t slot_ev_inc = 0u;
    bool prep_ok = false;

    if (r->state == DS41_REQ_DECODE_PREEMPTED) {
        /* Resume mid-decode at exact committed token / DSpark block boundary. */
        pthread_mutex_lock(&st->mu);
        st->phase = "decode";
        pthread_mutex_unlock(&st->mu);

        park_active_slot(st);
        if (is_backend_device_faulted(st)) {
            quarantine_and_drain_all(st, r, "decode_resume_failed",
                                     "worker device fault while parking active slot");
            return DS41_RUN_QUARANTINED;
        }
        bool dev_fault = false;
        prep_ok = restore_parked_snapshot_to_worker(st, r->preempt_snap, r->preempt_disk_path,
                                                    r->preempt_disk_bytes, err, sizeof(err), &dev_fault);
        if (prep_ok && r->decode_use_dspark) {
            prep_ok = ds41_dspark_restore_snapshot(st->dspark, r->decode_dspark_snap, err, sizeof(err));
            if (!prep_ok && ds41_dspark_is_device_faulted(st->dspark)) dev_fault = true;
        } else if (prep_ok && st->dspark) {
            ds41_dspark_reset(st->dspark);
        }
        ds41_dspark_snapshot_destroy(r->decode_dspark_snap);
        r->decode_dspark_snap = NULL;
        if (prep_ok && r->decode_boundary_ckpt != NULL) {
            ds41_worker_attach_boundary_checkpoint(st->worker, r->decode_boundary_ckpt);
            r->decode_boundary_ckpt = NULL;
        } else {
            ds41_boundary_checkpoint_destroy(r->decode_boundary_ckpt);
            r->decode_boundary_ckpt = NULL;
        }
        if (prep_ok) {
            st->cached_seq_ids = std::move(r->decode_cached_ids);
            st->cached_seq_valid = r->decode_claim_kv_slot && !st->cached_seq_ids.empty();
            st->borrowed_live_prefix = false;
            st->live_ckpt_clone_failed = r->decode_ckpt_clone_failed;
            snprintf(st->active_decode_comp_id, sizeof(st->active_decode_comp_id), "%s", r->comp_id);
            st->active_slot = -1;
            r->state = DS41_REQ_ACTIVE;
            update_slot_telemetry(st, 0u, 0u);
        } else {
            r->decode_cached_ids.clear();
            st->cached_seq_ids.clear();
            st->cached_seq_valid = false;
            st->borrowed_live_prefix = false;
            st->live_ckpt_clone_failed = false;
            st->active_decode_comp_id[0] = '\0';
            st->active_slot = -1;
            if (dev_fault || is_backend_device_faulted(st)) {
                quarantine_and_drain_all(st, r, "decode_resume_failed", err);
                return DS41_RUN_QUARANTINED;
            }
            update_slot_telemetry(st, 0u, 0u);
            if (r->sse_started) send_sse_error_and_done(r->fd, "server_error", "decode_resume_failed", err);
            else send_http_error(r->fd, 500, "Internal Server Error", "server_error", "decode_resume_failed", err);
            return DS41_RUN_FINISHED;
        }
    } else {
        pthread_mutex_lock(&st->mu);
        st->phase = "prefill";
        pthread_mutex_unlock(&st->mu);

        if (r->state == DS41_REQ_PREEMPTED) {
            /* Park any resident completed session, then restore this request's exact mid-prefill snapshot. */
            park_active_slot(st);
            if (is_backend_device_faulted(st)) {
                quarantine_and_drain_all(st, r, "prefill_resume_failed",
                                         "worker device fault while parking active slot");
                return DS41_RUN_QUARANTINED;
            }
            bool dev_fault = false;
            prep_ok = restore_parked_snapshot_to_worker(st, r->preempt_snap, r->preempt_disk_path,
                                                        r->preempt_disk_bytes, err, sizeof(err), &dev_fault);
            if (!prep_ok && (dev_fault || is_backend_device_faulted(st))) {
                quarantine_and_drain_all(st, r, "prefill_resume_failed", err);
                return DS41_RUN_QUARANTINED;
            }
            if (prep_ok && st->dspark) ds41_dspark_reset(st->dspark);
            r->state = DS41_REQ_ACTIVE;
            update_slot_telemetry(st, 0u, 0u);
        } else {
            /* Fresh request: score warm RAM/disk/resident slots AND any live prefix left on GPU
             * by a just-yielded decode; reserve selected slot before parking outgoing active slot. */
            sync_active_slot_metadata(st);
            if (!r->has_first_est) (void)estimate_request_work_tokens(st, r);
            r->reused_len = 0u;
            r->cache_src_slot = -1;
            r->cache_src_tier = "none";
            r->cache_src_comp_id[0] = '\0';

            if (r->raw_images.empty() && st->cfg.prefix_reuse && !st->kv_slots.empty()) {
                int best_slot = -1;
                uint32_t best_keep = 0u;
                find_best_prefix_slot(st, r->prompt.ids, r->prompt.count, &best_slot, &best_keep);
                const uint32_t live_keep = st->borrowed_live_prefix
                    ? score_live_worker_prefix_ex(st, r->prompt.ids, r->prompt.count, true, NULL) : 0u;

                if (live_keep >= 64u && live_keep >= best_keep) {
                    /* Direct zero-copy reuse of live GPU prefix left by a just-yielded decode!
                     * The paused decode already holds its own private snapshot + boundary_ckpt. */
                    char hit_owner[64];
                    snprintf(hit_owner, sizeof(hit_owner), "%s",
                             st->active_decode_comp_id[0] ? st->active_decode_comp_id : "unknown");
                    st->borrowed_live_prefix = false;
                    st->cached_seq_valid = false;
                    st->cached_seq_ids.clear();
                    st->active_decode_comp_id[0] = '\0';
                    prep_ok = ds41_worker_truncate(st->worker, live_keep, err, sizeof(err));
                    if (!prep_ok && is_backend_device_faulted(st)) {
                        quarantine_and_drain_all(st, r, "truncate_failed", err);
                        return DS41_RUN_QUARANTINED;
                    }
                    if (prep_ok) {
                        r->reused_len = live_keep;
                        r->cache_src_slot = -1;
                        r->cache_src_tier = "live-yield";
                        snprintf(r->cache_src_comp_id, sizeof(r->cache_src_comp_id), "%s", hit_owner);
                        if (st->dspark) ds41_dspark_reset(st->dspark);
                    }
                } else if (best_slot >= 0 && best_keep >= 64u) {
                    if (st->borrowed_live_prefix) {
                        ds41_worker_clear_boundary_checkpoint(st->worker);
                    }
                    st->borrowed_live_prefix = false;
                    st->active_decode_comp_id[0] = '\0';
                    const int hit_slot = best_slot;
                    Ds41SessionSlot &target = st->kv_slots[(size_t)best_slot];
                    const char *hit_tier = (best_slot == st->active_slot)
                        ? "live"
                        : (target.snapshot ? "ram" : (!target.disk_path.empty() ? "disk" : "none"));
                    char hit_owner[64];
                    snprintf(hit_owner, sizeof(hit_owner), "%s",
                             target.owner_comp_id[0] ? target.owner_comp_id : "unknown");

                    if (best_slot != st->active_slot) {
                        /* Transfer ownership of selected target BEFORE park_active_slot() so
                         * enforce_park_ram_budget() can never bounce or evict the incoming slot. */
                        ds41_session_snapshot *reserved_snap = target.snapshot;
                        std::string reserved_disk_path = std::move(target.disk_path);
                        size_t reserved_disk_bytes = target.disk_bytes;
                        target.snapshot = NULL;
                        target.disk_path.clear();
                        target.disk_bytes = 0u;
                        clear_session_slot(target);

                        park_active_slot(st);
                        if (is_backend_device_faulted(st)) {
                            ds41_session_snapshot_destroy(reserved_snap);
                            if (!reserved_disk_path.empty()) (void)unlink(reserved_disk_path.c_str());
                            quarantine_and_drain_all(st, r, "park_failed",
                                                     "worker device fault while parking active slot");
                            return DS41_RUN_QUARANTINED;
                        }

                        bool dev_fault = false;
                        if (restore_parked_snapshot_to_worker(st, reserved_snap, reserved_disk_path,
                                                              reserved_disk_bytes, err, sizeof(err), &dev_fault)) {
                            slot_sw_inc++;
                        } else {
                            ds41_session_snapshot_destroy(reserved_snap);
                            if (!reserved_disk_path.empty()) (void)unlink(reserved_disk_path.c_str());
                            if (dev_fault || is_backend_device_faulted(st)) {
                                quarantine_and_drain_all(st, r, "slot_restore_failed", err);
                                return DS41_RUN_QUARANTINED;
                            }
                            fprintf(stderr, "[WARN] restore slot %d failed: %s\n", best_slot, err);
                            best_keep = 0u;
                        }
                        ds41_session_snapshot_destroy(reserved_snap);
                        if (!reserved_disk_path.empty()) (void)unlink(reserved_disk_path.c_str());
                    } else {
                        /* Detach active slot while mid-prefill so preemption can never alias stale metadata. */
                        clear_session_slot(target);
                        st->active_slot = -1;
                        st->cached_seq_valid = false;
                        st->cached_seq_ids.clear();
                    }
                    if (best_keep >= 64u) {
                        prep_ok = ds41_worker_truncate(st->worker, best_keep, err, sizeof(err));
                        if (!prep_ok && is_backend_device_faulted(st)) {
                            quarantine_and_drain_all(st, r, "truncate_failed", err);
                            return DS41_RUN_QUARANTINED;
                        }
                        if (prep_ok) {
                            r->reused_len = best_keep;
                            r->cache_src_slot = hit_slot;
                            r->cache_src_tier = hit_tier;
                            snprintf(r->cache_src_comp_id, sizeof(r->cache_src_comp_id), "%s", hit_owner);
                            if (st->dspark) ds41_dspark_reset(st->dspark);
                        }
                    }
                }
            }

            if (!prep_ok) {
                r->reused_len = 0u;
                r->cache_src_slot = -1;
                r->cache_src_tier = "none";
                r->cache_src_comp_id[0] = '\0';
                park_active_slot(st);
                if (is_backend_device_faulted(st)) {
                    quarantine_and_drain_all(st, r, "park_failed",
                                             "worker device fault while parking active slot");
                    return DS41_RUN_QUARANTINED;
                }
                prep_ok = ds41_worker_reset_state(st->worker, false, err, sizeof(err));
                if (!prep_ok && is_backend_device_faulted(st)) {
                    quarantine_and_drain_all(st, r, "reset_failed", err);
                    return DS41_RUN_QUARANTINED;
                }
                if (prep_ok && st->dspark) ds41_dspark_reset(st->dspark);
            }
            update_slot_telemetry(st, slot_sw_inc, slot_ev_inc);

            if (prep_ok) {
                r->pf_len = r->prompt.count - r->reused_len;
                r->spans.clear();
                if (r->raw_images.empty()) {
                    r->spans.push_back({ r->prompt.ids + r->reused_len, NULL, r->pf_len });
                } else {
                    size_t i = 0u;
                    while (i < r->prompt.count) {
                        if (r->embd_overrides[i] == NULL) {
                            size_t j = i;
                            while (j < r->prompt.count && r->embd_overrides[j] == NULL) j++;
                            r->spans.push_back({ r->prompt.ids + i, NULL, j - i });
                            i = j;
                        } else {
                            const float *base = r->embd_overrides[i];
                            size_t j = i + 1u;
                            while (j < r->prompt.count && r->embd_overrides[j] != NULL &&
                                   r->embd_overrides[j] == base + (j - i) * DS41_HIDDEN_SIZE) {
                                j++;
                            }
                            r->spans.push_back({ NULL, base, j - i });
                            i = j;
                        }
                    }
                }
                memset(&r->pf_stats, 0, sizeof(r->pf_stats));
                prep_ok = ds41_worker_prefill_begin(st->worker, r->spans.data(), r->spans.size(),
                                                    true, &r->pf_cursor, err, sizeof(err));
            }
            r->state = DS41_REQ_ACTIVE;
        }

        if (!prep_ok) {
            if (r->sse_started) send_sse_error_and_done(r->fd, "server_error", "reset_failed", err);
            else send_http_error(r->fd, 500, "Internal Server Error", "server_error", "reset_failed", err);
            return DS41_RUN_FINISHED;
        }

        /* 2. Chunk-stepped prefill with cooperative chunk-boundary preemption & disconnect polling. */
        uint32_t first_tok = 0u;
        float first_logit = 0.0f;
        bool pf_done = false;
        bool pf_ok = true;
        uint32_t pf_slice_chunks = 0u;

        while (!pf_done) {
            if (g_stop || client_disconnected(r->fd)) {
                ds41_worker_prefill_yield(st->worker);
                if (!ds41_worker_reset_state(st->worker, false, err, sizeof(err)) &&
                    is_backend_device_faulted(st)) {
                    quarantine_and_drain_all(st, r, "cancel_reset_failed", err);
                    return DS41_RUN_QUARANTINED;
                }
                return DS41_RUN_FINISHED;
            }
            struct timespec tc0, tc1;
            clock_gettime(CLOCK_MONOTONIC, &tc0);
            bool safe_to_preempt = false;
            pf_ok = ds41_worker_prefill_step_chunk(st->worker, r->pf_cursor, true,
                                                   &first_tok, &first_logit,
                                                   r->greedy ? NULL : st->sample_logits_buf.data(),
                                                   &pf_done, &safe_to_preempt, &r->pf_stats,
                                                   err, sizeof(err));
            clock_gettime(CLOCK_MONOTONIC, &tc1);
            r->pf_accum_s += elapsed_s(tc0, tc1);

            if (!pf_ok) break;
            pf_slice_chunks++;

            /* Keep queued SSE clients alive and drop disconnected waiters between every chunk! */
            service_queued_requests(st);
            if (r->sse_started) {
                struct timespec now;
                clock_gettime(CLOCK_MONOTONIC, &now);
                if (elapsed_s(r->t_last_ka, now) >= kSseKeepaliveSec) {
                    if (!write_all_fd(r->fd, ": keepalive\n\n", 13u)) {
                        ds41_worker_prefill_yield(st->worker);
                        if (!ds41_worker_reset_state(st->worker, false, err, sizeof(err)) &&
                            is_backend_device_faulted(st)) {
                            quarantine_and_drain_all(st, r, "cancel_reset_failed", err);
                            return DS41_RUN_QUARANTINED;
                        }
                        return DS41_RUN_FINISHED;
                    }
                    r->t_last_ka = now;
                }
            }

            const bool can_pf_yield = !pf_done && safe_to_preempt && st->cfg.preempt_enabled &&
                !st->kv_disk_degraded && !st->kv_park_over_budget &&
                r->pf_len > kShortPrefillThreshold &&
                ds41_prefill_cursor_remaining_tokens(r->pf_cursor) > 256u &&
                r->preempt_count < kMaxPreemptionsPerReq;
            const bool pf_yield_short = can_pf_yield && has_short_waiting_request(st);
            const bool pf_yield_rr = can_pf_yield && !pf_yield_short &&
                (pf_slice_chunks >= prefill_rr_chunks_for_pos(ds41_worker_seq_pos(st->worker))) &&
                has_decode_preempted_peer(st);
            if (pf_yield_short || pf_yield_rr) {
                ds41_worker_prefill_yield(st->worker);
                char perr[256];
                if (ds41_worker_save_snapshot(st->worker, 512u, &r->preempt_snap, perr, sizeof(perr))) {
                    struct timespec t_yield;
                    clock_gettime(CLOCK_MONOTONIC, &t_yield);
                    r->active_inf_s += elapsed_s(t_slice0, t_yield);
                    r->t_last_ka = t_yield;
                    r->state = DS41_REQ_PREEMPTED;
                    if (pf_yield_short) r->preempt_count++;
                    r->bypass_count = 0u;
                    r->decode_turn_bypasses = 0u;
                    r->last_run_seq = ++st->dispatch_seq;
                    st->ready_queue.push_back(r);
                    pthread_mutex_lock(&st->mu);
                    st->prefill_preemptions++;
                    pthread_mutex_unlock(&st->mu);
                    enforce_park_ram_budget(st);
                    fprintf(stderr, "[PREEMPT %s] yielded(%s) at chunk %u/%u (rem=%zu tok, count=%u)\n",
                            r->comp_id, pf_yield_short ? "short" : "rr",
                            ds41_prefill_cursor_done_chunks(r->pf_cursor),
                            ds41_prefill_cursor_total_chunks(r->pf_cursor),
                            ds41_prefill_cursor_remaining_tokens(r->pf_cursor),
                            r->preempt_count);
                    return DS41_RUN_PREEMPTED; /* re-queued cleanly; caller must NOT destroy r */
                }
                if (is_backend_device_faulted(st)) {
                    ds41_prefill_cursor_destroy(r->pf_cursor);
                    r->pf_cursor = NULL;
                    quarantine_and_drain_all(st, r, "prefill_snapshot_failed", perr);
                    return DS41_RUN_QUARANTINED;
                }
                fprintf(stderr, "[WARN] preempt snapshot for %s failed: %s (continuing)\n", r->comp_id, perr);
            }
        }

        ds41_prefill_cursor_destroy(r->pf_cursor);
        r->pf_cursor = NULL;
        free(r->embd_overrides);
        r->embd_overrides = NULL;
        for (auto &vo : r->vis_outs) ds41_vision_output_free(&vo);
        r->vis_outs.clear();

        if (!pf_ok) {
            quarantine_and_drain_all(st, r, "prefill_failed", err);
            return DS41_RUN_QUARANTINED;
        }

        /* Save a lightweight ~13-25 MiB prompt-boundary checkpoint right before decode so replies
         * > 1,920 tokens never lose the reusable prompt when the 2,048-row raw SWA ring wraps.
         * Defer claiming a kv_slot until decode completes/cancels so in-flight decoding never
         * prematurely evicts a warm parked slot or aliases mid-decode preemption. */
        r->decode_claim_kv_slot = (r->raw_images.empty() && st->cfg.prefix_reuse && !st->kv_slots.empty());
        if (r->decode_claim_kv_slot) {
            st->active_slot = -1;
            try {
                st->cached_seq_ids.assign(r->prompt.ids, r->prompt.ids + r->prompt.count);
                st->cached_seq_valid = true;
            } catch (const std::bad_alloc &) {
                st->cached_seq_ids.clear();
                st->cached_seq_valid = false;
                r->decode_claim_kv_slot = false;
            }
            st->borrowed_live_prefix = false;
            st->live_ckpt_clone_failed = r->decode_ckpt_clone_failed;
            snprintf(st->active_decode_comp_id, sizeof(st->active_decode_comp_id), "%s", r->comp_id);
            const uint32_t wmma_even = ds41_worker_wmma_prefix_len(st->worker) & ~1u;
            if (r->decode_claim_kv_slot && wmma_even >= 64u) {
                char ck_err[256];
                if (!ds41_worker_save_boundary_checkpoint(st->worker, wmma_even, 256u, ck_err, sizeof(ck_err))) {
                    if (is_backend_device_faulted(st)) {
                        quarantine_and_drain_all(st, r, "boundary_ckpt_failed", ck_err);
                        return DS41_RUN_QUARANTINED;
                    }
                    fprintf(stderr, "[WARN] boundary checkpoint at %u failed: %s\n", wmma_even, ck_err);
                }
            }
        } else {
            st->active_slot = -1;
            st->cached_seq_ids.clear();
            st->cached_seq_valid = false;
            st->borrowed_live_prefix = false;
            st->active_decode_comp_id[0] = '\0';
        }

        /* Inject trailing prompt L37/38/39 features into DSpark SWA ring! */
        r->decode_use_dspark = (st->dspark != NULL) && (st->cfg.draft_max > 0u);
        if (r->decode_use_dspark) {
            uint32_t f_pos0 = 0u, f_cnt = 0u;
            const float *f_dev = ds41_worker_get_dspark_features(st->worker, &f_pos0, &f_cnt);
            if (!ds41_dspark_inject(st->dspark, f_dev, f_pos0, f_cnt, err, sizeof(err))) {
                quarantine_and_drain_all(st, r, "dspark_failed", err);
                return DS41_RUN_QUARANTINED;
            }
        }

        /* 3. Initialize autoregressive decode state (preserved across decode preemptions). */
        pthread_mutex_lock(&st->mu);
        st->phase = "decode";
        pthread_mutex_unlock(&st->mu);

        const uint64_t rng = r->req.has_seed
                                 ? r->req.seed
                                 : ((uint64_t)r->created ^ (r->req_seq * UINT64_C(0x9e3779b97f4a7c15)));
        r->decode_sparams.temperature = r->req.temperature;
        r->decode_sparams.top_p = r->req.top_p;
        r->decode_sparams.top_k = r->req.top_k;
        r->decode_sparams.rng_state = rng ? rng : UINT64_C(0x123456789abcdef1);

        if (!r->greedy) {
            if (!sample_dense_logits(st->sample_logits_buf.data(), &r->decode_sparams, &first_tok)) {
                if (r->sse_started) send_sse_error_and_done(r->fd, "server_error", "sample_failed", "sampling failed");
                else send_http_error(r->fd, 500, "Internal Server Error", "server_error", "sample_failed", "sampling failed");
                return DS41_RUN_FINISHED;
            }
        }

        r->decode_em = new (std::nothrow) Ds41StreamEmitter();
        if (!r->decode_em) {
            if (r->sse_started) send_sse_error_and_done(r->fd, "server_error", "oom", "out of memory");
            else send_http_error(r->fd, 500, "Internal Server Error", "server_error", "oom", "out of memory");
            return DS41_RUN_FINISHED;
        }
        r->decode_em->init(st->tok, &r->req, r->fd, r->sse_started, r->thinking_open, r->comp_id, r->created,
                           r->model_name.c_str(), st->system_fingerprint);
        r->decode_em->push_token(first_tok);
        r->decode_anchor = first_tok;
        r->decode_started = true;
    }

    struct timespec t_gen0, t_gen1;
    clock_gettime(CLOCK_MONOTONIC, &t_gen0);

    Ds41StreamEmitter &em = *r->decode_em;
    const size_t slice_start_gen = em.gen_count;
    const bool use_dspark = r->decode_use_dspark;
    const uint32_t max_ctx = ds41_worker_max_context(st->worker);
    bool decode_ok = true;
    bool cancelled = false;

    while (!em.stopped && em.gen_count < r->max_gen) {
        service_queued_requests(st);
        if (g_stop || client_disconnected(r->fd)) {
            cancelled = true;
            break;
        }
        const uint32_t cur_pos = ds41_worker_seq_pos(st->worker);
        if (cur_pos + 1u >= max_ctx) {
            em.finish_reason = "length";
            break;
        }

        uint32_t want_draft = 0u;
        if (use_dspark) {
            const uint32_t rem_gen = r->max_gen - (uint32_t)em.gen_count;
            const uint32_t rem_ctx = max_ctx - cur_pos - 1u;
            want_draft = st->cfg.draft_max;
            if (want_draft > rem_gen) want_draft = rem_gen;
            if (want_draft > rem_ctx) want_draft = rem_ctx;
        }

        if (use_dspark && want_draft > 0u) {
            uint32_t drafts[DS41_DSPARK_BLOCK_SIZE]{};
            uint32_t n_emit = 0u;
            if (!ds41_dspark_draft(st->dspark, r->decode_anchor, cur_pos, want_draft, st->cfg.draft_p_min,
                                   drafts, &n_emit, NULL, NULL, NULL, err, sizeof(err))) {
                decode_ok = false;
                break;
            }
            r->decode_sp_drafted += n_emit;

            uint32_t batch[DS41_DSPARK_BLOCK_SIZE + 1u];
            batch[0] = r->decode_anchor;
            for (uint32_t j = 0u; j < n_emit; ++j) batch[1u + j] = drafts[j];
            const uint32_t B = 1u + n_emit;

            uint32_t out_ids[DS41_DSPARK_BLOCK_SIZE + 1u]{};
            ds41_step_stats vst{};
            if (!ds41_worker_verify_tokens(st->worker, batch, B, out_ids, NULL,
                                           r->greedy ? NULL : st->sample_logits_buf.data(),
                                           &vst, err, sizeof(err))) {
                decode_ok = false;
                break;
            }
            r->decode_dec_hits += vst.cache_hits;
            r->decode_dec_misses += vst.cache_misses;

            uint32_t n_acc = 0u;
            uint32_t bonus = 0u;
            if (r->greedy) {
                while (n_acc < n_emit && out_ids[n_acc] == drafts[n_acc]) {
                    n_acc++;
                }
                bonus = out_ids[n_acc];
            } else {
                /* Exact lossless Leviathan/Chen rejection sampling with delta proposal q(drafts[j]) = 1. */
                bool rejected = false;
                for (uint32_t j = 0u; j < n_emit; ++j) {
                    nc5f_sparse_dist p_t{};
                    if (!nc5f_sparse_dist_from_dense(st->sample_logits_buf.data() + (size_t)j * DS41_VOCAB_SIZE,
                                                     DS41_VOCAB_SIZE, r->decode_sparams.temperature,
                                                     r->decode_sparams.top_k, r->decode_sparams.top_p, &p_t)) {
                        decode_ok = false;
                        break;
                    }
                    uint32_t q_id = drafts[j];
                    float    q_pr = 1.0f;
                    nc5f_sparse_dist q_d = { &q_id, &q_pr, 1u, 1u };
                    uint32_t repl = 0u;
                    const bool acc = nc5f_spec_accept_or_resample(&p_t, &q_d, drafts[j],
                                                                  &r->decode_sparams.rng_state, &repl);
                    nc5f_sparse_dist_free(&p_t);
                    if (acc) {
                        n_acc++;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!decode_ok) break;
                if (!rejected) {
                    if (!sample_dense_logits(st->sample_logits_buf.data() + (size_t)n_emit * DS41_VOCAB_SIZE,
                                             &r->decode_sparams, &bonus)) {
                        decode_ok = false;
                        break;
                    }
                }
            }
            r->decode_sp_accepted += n_acc;

            const uint32_t commit = 1u + n_acc;
            if (!ds41_worker_rollback(st->worker, cur_pos + commit, err, sizeof(err))) {
                decode_ok = false;
                break;
            }
            if (st->cached_seq_valid) {
                try {
                    st->cached_seq_ids.insert(st->cached_seq_ids.end(), batch, batch + commit);
                } catch (const std::bad_alloc &) {
                    st->cached_seq_valid = false;
                    st->cached_seq_ids.clear();
                }
            }

            uint32_t f_pos0 = 0u, f_cnt = 0u;
            const float *cf_dev = ds41_worker_get_dspark_features(st->worker, &f_pos0, &f_cnt);
            if (!ds41_dspark_inject(st->dspark, cf_dev, f_pos0, f_cnt, err, sizeof(err))) {
                decode_ok = false;
                break;
            }

            for (uint32_t j = 0u; j < n_acc && !em.stopped && em.gen_count < r->max_gen; ++j) {
                em.push_token(drafts[j]);
            }
            if (!em.stopped && em.gen_count < r->max_gen) {
                em.push_token(bonus);
            }
            r->decode_anchor = bonus;
        } else {
            /* Single-token path (no DSpark, or final token before limit). */
            ds41_step_stats ss{};
            if (!ds41_worker_step_token(st->worker, r->decode_anchor, true,
                                        r->greedy ? NULL : st->sample_logits_buf.data(),
                                        &ss, err, sizeof(err))) {
                decode_ok = false;
                break;
            }
            if (st->cached_seq_valid) {
                try {
                    st->cached_seq_ids.push_back(r->decode_anchor);
                } catch (const std::bad_alloc &) {
                    st->cached_seq_valid = false;
                    st->cached_seq_ids.clear();
                }
            }
            r->decode_dec_hits += ss.cache_hits;
            r->decode_dec_misses += ss.cache_misses;

            uint32_t next_id = ss.next_token_id;
            if (!r->greedy) {
                if (!sample_dense_logits(st->sample_logits_buf.data(), &r->decode_sparams, &next_id)) {
                    decode_ok = false;
                    break;
                }
            }
            em.push_token(next_id);
            r->decode_anchor = next_id;
        }

        /* Cooperative decode-boundary preemption: yield at committed DSpark/token boundaries either
         * (a) promptly to a short/warm waiting request, or (b) after a context-scaled round-robin
         * quantum to another paused decode peer when this reply still has > 128 tokens remaining. */
        service_queued_requests(st);
        const uint32_t slice_toks = (uint32_t)(em.gen_count - slice_start_gen);
        const uint32_t min_slice = (r->decode_preempt_count == 0u)
            ? kDecodePreemptFirstSliceTokens : kDecodePreemptSliceTokens;
        const uint32_t rem_gen_now = (em.gen_count < r->max_gen)
            ? (r->max_gen - (uint32_t)em.gen_count) : 0u;
        const uint32_t rr_slice = decode_rr_slice_tokens_for_pos(ds41_worker_seq_pos(st->worker));
        /* If a writer already hit the 8-interruption cap (e.g. during an earlier solo burst)
         * and a peer competitor is queued, reopen interruptions after one full RR turn.
         * Evaluated lazily so steady-state decode and --no-preempt pay zero extra queue scans. */
        if (st->cfg.preempt_enabled && !st->kv_disk_degraded && !st->kv_park_over_budget &&
            r->waiting_interruptions >= kMaxDecodePreemptionsPerReq &&
            slice_toks >= rr_slice &&
            has_decode_peer_competitor(st)) {
            r->waiting_interruptions = 0u;
        }
        const bool can_yield_now = !em.stopped && rem_gen_now >= kDecodePreemptMinRemaining &&
            st->cfg.preempt_enabled && !st->kv_disk_degraded && !st->kv_park_over_budget &&
            r->waiting_interruptions < kMaxDecodePreemptionsPerReq;
        bool yield_for_waiting = can_yield_now && (slice_toks >= min_slice) &&
            has_short_waiting_request(st);
        /* Charge the current turn toward the protected RR quantum when the next waiting yield
         * would hit the 8-interruption cap with a peer competitor queued: finish the current
         * quantum once, then yield and reset waiting_interruptions (preventing a 56+64 double
         * turn and admitting a waiting 8th-position writer, while keeping the solo cap intact). */
        const bool protect_turn = yield_for_waiting &&
            (r->waiting_interruptions + 1u == kMaxDecodePreemptionsPerReq) &&
            has_decode_peer_competitor(st);
        if (protect_turn && slice_toks < rr_slice) {
            yield_for_waiting = false;
        }
        const bool yield_for_rr = can_yield_now && !yield_for_waiting &&
            (r->max_gen > kSmallDecodeRemaining) &&
            (slice_toks >= rr_slice) &&
            has_rr_preempted_peer(st);
        const bool yield_for_cold_wait = can_yield_now && !yield_for_waiting && !yield_for_rr &&
            (r->max_gen > kSmallDecodeRemaining) &&
            (slice_toks >= kSoloWriterColdWaitMult * rr_slice) &&
            has_long_waiting_request(st);
        if (yield_for_waiting || yield_for_rr || yield_for_cold_wait) {
            char perr[256];
            perr[0] = '\0';
            ds41_session_snapshot *wsnap = NULL;
            ds41_dspark_snapshot *dsnap = NULL;
            bool snap_ok = ds41_worker_save_snapshot(st->worker, 512u, &wsnap, perr, sizeof(perr));
            if (snap_ok && use_dspark) {
                snap_ok = ds41_dspark_save_snapshot(st->dspark, &dsnap, perr, sizeof(perr));
            }
            if (snap_ok) {
                r->preempt_snap = wsnap;
                r->decode_dspark_snap = dsnap;

                /* Catch any duplicate that arrived during snapshot D2H and check whether any
                 * waiting request is actually eligible to borrow this live GPU prefix (and
                 * whether it needs a private clone of boundary_ckpt to recover wrapped rows). */
                pthread_mutex_lock(&st->mu);
                drain_incoming_locked(st);
                pthread_mutex_unlock(&st->mu);

                bool need_live_borrow = false;
                bool need_live_ckpt = false;
                if (r->decode_claim_kv_slot && st->cached_seq_valid && !st->cached_seq_ids.empty() &&
                    st->cfg.prefix_reuse && !st->kv_slots.empty()) {
                    const bool ckpt_clone_ok = can_clone_live_boundary_ckpt(st);
                    for (const Ds41PendingReq *w : st->ready_queue) {
                        if (w->state != DS41_REQ_WAITING || !w->raw_images.empty() || !w->prompt_rendered) continue;
                        int bslot = -1;
                        uint32_t bkeep = 0u;
                        find_best_prefix_slot(st, w->prompt.ids, w->prompt.count, &bslot, &bkeep);
                        bool req_needs_ckpt = false;
                        const uint32_t lkeep = score_live_worker_prefix_ex(
                            st, w->prompt.ids, w->prompt.count, ckpt_clone_ok, &req_needs_ckpt);
                        if (lkeep >= 64u && lkeep >= bkeep) {
                            need_live_borrow = true;
                            if (req_needs_ckpt) need_live_ckpt = true;
                        }
                    }
                }

                ds41_boundary_checkpoint_destroy(r->decode_boundary_ckpt);
                r->decode_boundary_ckpt = NULL;
                (void)ds41_worker_detach_boundary_checkpoint(st->worker, &r->decode_boundary_ckpt);

                /* Avoid copying cached_seq_ids unless a waiting request can borrow the live prefix;
                 * on allocation failure fall back to noexcept ownership transfer so the worker
                 * thread can never call std::terminate. */
                bool can_borrow = need_live_borrow;
                if (can_borrow) {
                    try {
                        r->decode_cached_ids = st->cached_seq_ids;
                    } catch (const std::bad_alloc &) {
                        r->decode_cached_ids = std::move(st->cached_seq_ids);
                        st->cached_seq_valid = false;
                        can_borrow = false;
                    }
                } else {
                    r->decode_cached_ids = std::move(st->cached_seq_ids);
                    st->cached_seq_valid = false;
                }
                if (can_borrow && need_live_ckpt && r->decode_boundary_ckpt != NULL) {
                    ds41_boundary_checkpoint *live_ck = ds41_boundary_checkpoint_clone(r->decode_boundary_ckpt);
                    if (live_ck != NULL) {
                        ds41_worker_attach_boundary_checkpoint(st->worker, live_ck);
                    } else {
                        r->decode_ckpt_clone_failed = true;
                        fprintf(stderr, "[WARN] boundary_ckpt clone for live-yield failed (OOM); disabling live ckpt clone for %s\n",
                                r->comp_id);
                    }
                }
                st->live_ckpt_clone_failed = false;
                st->borrowed_live_prefix = can_borrow;
                if (!st->borrowed_live_prefix) {
                    st->cached_seq_valid = false;
                    st->cached_seq_ids.clear();
                    st->active_decode_comp_id[0] = '\0';
                }
                st->active_slot = -1;

                struct timespec t_yield;
                clock_gettime(CLOCK_MONOTONIC, &t_yield);
                r->gen_accum_s += elapsed_s(t_gen0, t_yield);
                r->active_inf_s += elapsed_s(t_slice0, t_yield);
                r->t_last_ka = t_yield;

                r->state = DS41_REQ_DECODE_PREEMPTED;
                r->decode_preempt_count++;
                if (yield_for_waiting) {
                    r->waiting_interruptions = protect_turn ? 0u : (r->waiting_interruptions + 1u);
                }
                if (yield_for_cold_wait) {
                    Ds41PendingReq *oldest_wait = NULL;
                    for (Ds41PendingReq *w : st->ready_queue) {
                        if (w->state == DS41_REQ_WAITING &&
                            estimate_request_work_tokens(st, w) > kShortPrefillThreshold &&
                            (!oldest_wait || w->req_seq < oldest_wait->req_seq)) {
                            oldest_wait = w;
                        }
                    }
                    if (oldest_wait && oldest_wait->decode_turn_bypasses < kMaxDecodeTurnsBypassingWaiting) {
                        oldest_wait->decode_turn_bypasses = kMaxDecodeTurnsBypassingWaiting;
                    }
                }
                r->bypass_count = 0u;
                r->decode_turn_bypasses = 0u;
                r->last_run_seq = ++st->dispatch_seq;
                st->ready_queue.push_back(r);
                pthread_mutex_lock(&st->mu);
                st->decode_preemptions++;
                pthread_mutex_unlock(&st->mu);
                enforce_park_ram_budget(st);
                update_slot_telemetry(st, 0u, 0u);
                fprintf(stderr, "[PREEMPT-DEC %s] yielded(%s) at gen=%zu/%u seq_pos=%u (slice=%u tok, count=%u, wait_int=%u)\n",
                        r->comp_id,
                        yield_for_waiting ? "wait" : (yield_for_cold_wait ? "cold" : "rr"),
                        em.gen_count, r->max_gen,
                        ds41_worker_seq_pos(st->worker), slice_toks,
                        r->decode_preempt_count, r->waiting_interruptions);
                return DS41_RUN_PREEMPTED;
            }
            ds41_session_snapshot_destroy(wsnap);
            ds41_dspark_snapshot_destroy(dsnap);
            if (is_backend_device_faulted(st)) {
                quarantine_and_drain_all(st, r, "decode_snapshot_failed", perr);
                return DS41_RUN_QUARANTINED;
            }
            fprintf(stderr, "[WARN] decode preempt snapshot for %s failed: %s (continuing)\n",
                    r->comp_id, perr);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t_gen1);
    r->gen_accum_s += elapsed_s(t_gen0, t_gen1);
    r->active_inf_s += elapsed_s(t_slice0, t_gen1);

    if (cancelled) {
        /* Preserve the valid prompt prefix + boundary checkpoint already cached in worker! */
        claim_active_slot_after_decode(st, r);
        return DS41_RUN_FINISHED;
    }
    if (!decode_ok) {
        quarantine_and_drain_all(st, r, "decode_failed", err);
        return DS41_RUN_QUARANTINED;
    }

    claim_active_slot_after_decode(st, r);
    em.finalize_stream();
    const uint32_t prompt_toks = (uint32_t)r->prompt.count;
    const uint32_t comp_toks   = (uint32_t)em.gen_count;

    if (r->sse_started) {
        char *f = NULL; size_t fl = 0u;
        if (ergo_openai_build_sse_chunk(r->comp_id, r->created, r->model_name.c_str(),
                                        st->system_fingerprint, false,
                                        NULL, 0u, NULL, 0u, em.finish_reason,
                                        true, prompt_toks, r->reused_len, comp_toks,
                                        &f, &fl, err, sizeof(err))) {
            (void)write_all_fd(r->fd, f, fl);
            free(f);
        }
        static const char kDone[] = "data: [DONE]\n\n";
        (void)write_all_fd(r->fd, kDone, sizeof(kDone) - 1u);
    } else {
        if (em.parse_error || !em.parser_inited) {
            send_http_error(r->fd, 500, "Internal Server Error", "server_error",
                            "parse_failed", "response stream parser failed");
        } else {
            ergo_openai_completion comp;
            memset(&comp, 0, sizeof(comp));
            comp.completion_id = r->comp_id;
            comp.created = r->created;
            comp.model = r->model_name.c_str();
            comp.system_fingerprint = st->system_fingerprint;
            comp.finish_reason = em.finish_reason;
            comp.reasoning = (em.parser.reasoning_size > 0u) ? em.parser.reasoning : NULL;
            comp.reasoning_size = em.parser.reasoning_size;
            comp.content = em.parser.content;
            comp.content_size = em.parser.content_size;
            comp.tool_call_jsons = (const char *const *)em.parser.tool_call_jsons;
            comp.tool_call_count = em.parser.tool_call_count;
            comp.prompt_tokens = prompt_toks;
            comp.cached_tokens = r->reused_len;
            comp.completion_tokens = comp_toks;

            char *resp_json = NULL;
            size_t resp_len = 0u;
            if (ergo_openai_build_completion_json(&comp, &resp_json, &resp_len, err, sizeof(err))) {
                send_http_json(r->fd, 200, "OK", resp_json, resp_len);
                free(resp_json);
            } else {
                send_http_error(r->fd, 500, "Internal Server Error", "server_error", "encode_failed", err);
            }
        }
    }

    pthread_mutex_lock(&st->mu);
    st->requests_served++;
    st->total_prompt_tokens += prompt_toks;
    st->total_cached_tokens += r->reused_len;
    if (r->reused_len > 0u) st->prefix_reuse_hits++;
    st->total_completion_tokens += comp_toks;
    st->vision_images_encoded += r->raw_images.size();
    pthread_mutex_unlock(&st->mu);

    struct timespec t_done;
    clock_gettime(CLOCK_MONOTONIC, &t_done);
    const double wall_s    = elapsed_s(r->t_admit, t_done);
    const double first_q_s = elapsed_s(r->t_admit, r->t_first_dispatch);
    const double active_s  = r->active_inf_s;
    const double queue_s   = (wall_s > active_s) ? (wall_s - active_s) : 0.0;

    ds41_memory_stats ms{};
    (void)ds41_worker_get_memory_stats(&ms);
    const double pf_s  = r->pf_accum_s;
    const double gen_s = r->gen_accum_s;
    const double pf_tps  = (pf_s > 0.0) ? ((double)r->pf_len / pf_s) : 0.0;
    const double gen_tps = (gen_s > 0.0 && comp_toks > 1u) ? ((double)(comp_toks - 1u) / gen_s) : 0.0;
    const double hit_pct = (r->decode_dec_hits + r->decode_dec_misses)
                               ? (100.0 * (double)r->decode_dec_hits /
                                  (double)(r->decode_dec_hits + r->decode_dec_misses))
                               : 100.0;
    const double acc_pct = r->decode_sp_drafted
                               ? (100.0 * (double)r->decode_sp_accepted / (double)r->decode_sp_drafted)
                               : 0.0;
    char src_buf[128];
    if (r->reused_len > 0u && r->cache_src_slot >= 0) {
        snprintf(src_buf, sizeof(src_buf), "slot%d/%s/%s",
                 r->cache_src_slot, r->cache_src_tier,
                 r->cache_src_comp_id[0] ? r->cache_src_comp_id : "unknown");
    } else if (r->reused_len > 0u && r->cache_src_tier && strcmp(r->cache_src_tier, "live-yield") == 0) {
        snprintf(src_buf, sizeof(src_buf), "live-yield/%s",
                 r->cache_src_comp_id[0] ? r->cache_src_comp_id : "unknown");
    } else {
        snprintf(src_buf, sizeof(src_buf), "none");
    }
    const size_t est_new = r->has_first_est ? r->first_est_new : r->pf_len;
    fprintf(stderr,
            "[REQ %s] stream=%d temp=%.2f think=%d(%d) imgs=%zu(%.0fms) prompt=%u(cached=%u src=%s est_new=%zu,new=%zu %.2fs %.1f t/s,preempt=%u,dec_preempt=%u) "
            "gen=%u (%.2fs, %.2f t/s) wall=%.2fs queue=%.2fs(first=%.2fs) active=%.2fs dspark=%llu/%llu (%.1f%%) hit=%.1f%% finish=%s MemAvail=%.2fGiB VmSwap=%lluKiB\n",
            r->comp_id, r->req.stream ? 1 : 0, r->req.temperature, r->thinking_open ? 1 : 0, r->think_budget,
            r->raw_images.size(), r->vis_ms, prompt_toks, r->reused_len, src_buf, est_new, r->pf_len, pf_s, pf_tps,
            r->preempt_count, r->decode_preempt_count,
            comp_toks, gen_s, gen_tps, wall_s, queue_s, first_q_s, active_s,
            (unsigned long long)r->decode_sp_accepted, (unsigned long long)r->decode_sp_drafted, acc_pct,
            hit_pct, em.finish_reason,
            (double)ms.mem_available_bytes / (1024.0 * 1024.0 * 1024.0),
            (unsigned long long)(ms.vm_swap_bytes / 1024ull));
    return DS41_RUN_FINISHED;
}

void *inference_worker_thread(void *arg)
{
    ServerState *st = (ServerState *)arg;
    for (;;) {
        service_queued_requests(st);

        pthread_mutex_lock(&st->mu);
        const bool is_quarantined = st->quarantined;
        pthread_mutex_unlock(&st->mu);
        if (is_quarantined) {
            quarantine_and_drain_all(st, NULL, NULL, NULL);
            pthread_mutex_lock(&st->mu);
            st->phase = "quarantined";
            while (!st->stopping && !g_stop && st->incoming.empty()) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 100000000L;
                if (ts.tv_nsec >= 1000000000L) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1000000000L;
                }
                (void)pthread_cond_timedwait(&st->cv, &st->mu, &ts);
            }
            const bool stop_now = st->stopping || g_stop;
            drain_incoming_locked(st);
            pthread_mutex_unlock(&st->mu);
            if (!st->ready_queue.empty()) quarantine_and_drain_all(st, NULL, NULL, NULL);
            if (stop_now) break;
            continue;
        }

        if (st->ready_queue.empty()) {
            pthread_mutex_lock(&st->mu);
            st->phase = "idle";
            while (st->incoming.empty() && !st->stopping && !g_stop && !st->quarantined) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 100000000L; /* 100 ms wake */
                if (ts.tv_nsec >= 1000000000L) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1000000000L;
                }
                (void)pthread_cond_timedwait(&st->cv, &st->mu, &ts);
            }
            const bool done = st->incoming.empty() && (st->stopping || g_stop);
            drain_incoming_locked(st);
            pthread_mutex_unlock(&st->mu);
            if (done) break;
            continue;
        }

        if (st->stopping || g_stop) {
            while (!st->ready_queue.empty()) {
                Ds41PendingReq *r = st->ready_queue.front();
                st->ready_queue.pop_front();
                fail_and_close_pending_req(st, r, 503, "Service Unavailable",
                                           "server_stopping", "server is shutting down");
            }
            break;
        }

        Ds41PendingReq *r = pick_next_request(st);
        if (!r) continue;

        const Ds41RunResult res = run_or_resume_request(st, r);
        if (res == DS41_RUN_FINISHED) {
            pending_req_destroy(r);
            finish_in_flight_decrement(st);
            update_slot_telemetry(st, 0u, 0u);
        }
    }

    pthread_mutex_lock(&st->mu);
    st->phase = st->quarantined ? "quarantined" : "stopping";
    pthread_mutex_unlock(&st->mu);
    return NULL;
}

int create_listen_socket(const char *host, uint16_t port)
{
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) return -1;

    int lfd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        int s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s < 0) continue;
        int yes = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        if (bind(s, ai->ai_addr, ai->ai_addrlen) == 0 && listen(s, 32) == 0) {
            lfd = s;
            break;
        }
        close(s);
    }
    freeaddrinfo(res);
    return lfd;
}

bool ensure_park_dir_writable(const char *dir, char *err, size_t err_size)
{
    if (!dir || !dir[0]) return true;
    struct stat st;
    if (stat(dir, &st) != 0) {
        if (errno != ENOENT || mkdir(dir, 0700) != 0) {
            snprintf(err, err_size, "cannot create --kv-park-dir '%s': %s", dir, strerror(errno));
            return false;
        }
        if (stat(dir, &st) != 0) {
            snprintf(err, err_size, "stat --kv-park-dir '%s' failed: %s", dir, strerror(errno));
            return false;
        }
    }
    if (!S_ISDIR(st.st_mode)) {
        snprintf(err, err_size, "--kv-park-dir '%s' is not a directory", dir);
        return false;
    }
    if (access(dir, R_OK | W_OK | X_OK) != 0) {
        snprintf(err, err_size, "--kv-park-dir '%s' is not writable: %s", dir, strerror(errno));
        return false;
    }
    return true;
}

void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s --static-gguf <path> --engram-gguf <path> --mzg2-dir <dir> [options]\n"
            "  --static-gguf <path>       Static-only GGUF (9.56 GiB) or Shard 1 GGUF (required)\n"
            "  --engram-gguf <path>       Shard 2 Engram GGUF (required unless --no-engram)\n"
            "  --mzg2-dir <dir>           MZG2-DS41 compressed expert store (40 layers)\n"
            "  --mzg2-dir2 <dir>          Optional mirrored MZG2 directory\n"
            "  --drive0-pct <10..90>      Mirror split %% for drive 0 (default 50)\n"
            "  --dspark-gguf <path>       Native ROCm DSpark 1214 drafter GGUF (5.0 GiB resident)\n"
            "  --draft-max <0..5>         DSpark draft length (default 4 with --dspark-gguf)\n"
            "  --draft-p-min <F>          DSpark confidence threshold (default 0.55)\n"
            "  --mmproj <path>            Optional deepseek41v mmproj-1214.gguf for native vision\n"
            "  --mmproj-stream            Stream ViT layers on demand (0 B idle VRAM, default with --mmproj)\n"
            "  --mmproj-resident          Keep ViT F16 slabs resident in GPU VRAM (~785 MiB)\n"
            "  --rlens <off|same|cross>   R-Lens Shortcut-MoE prefetch (default cross)\n"
            "  --rlens-k <1..12>          R-Lens top-K experts/token (default 4)\n"
            "  --rlens-min-layer <L>      First layer for R-Lens prefetch (default 10)\n"
            "  --no-rlens-adaptive        Disable automatic R-Lens hot-cache pause/resume\n"
            "  --slots <N>                Expert cache slots/layer (default 216 with DSpark, 224 without)\n"
            "  --ctx <N>                  Max context length (default 131072, max 1048576)\n"
            "  --prefill-chunk <1..1920>  Prefill chunk size (default 512; <=1920)\n"
            "  --yoco-tail-chunk <N>      Opt-in YOCO tail chunk cap (18..1920; 0=match prefill-chunk)\n"
            "  --no-yoco-append-skip      Disable prefix-preserving YOCO skip on long text appends (default ON)\n"
            "  --no-yoco-tail-staircase   Disable causal-cone early stop inside YOCO tail chunks (default ON)\n"
            "  --fp16-kv                  Use FP16 compressed KV (default: compact NVFP4+MXFP4)\n"
            "  --no-tail-skip             Disable all YOCO tail-skip optimizations during prefill\n"
            "  --no-prefix-reuse          Disable multi-turn KV prefix reuse\n"
            "  --kv-slots <1..16>         Parked session slots (default 4; 0 B extra GTT)\n"
            "  --kv-park-dir <dir>        Optional NVMe directory for disk-backed session parking\n"
            "  --kv-park-ram-mib <N>      Host-RAM budget for parked sessions before NVMe spill (default 1024)\n"
            "  --max-queue <1..64>        Max queued HTTP requests before HTTP 429 (default 16)\n"
            "  --no-preempt               Disable cooperative prefill and decode preemption by short requests\n"
            "  --no-engram                Disable Engram lookup (diagnostic)\n"
            "  --force-raw                Read routed experts raw from Shard 1 GGUF\n"
            "  --reasoning-effort <lvl>   Default reasoning_effort: none|low|high|max|1..100 (default high)\n"
            "  --model-id <name>          Served model name (default %s)\n"
            "  --host <addr>              Bind address (default 127.0.0.1)\n"
            "  --port <N>                 Bind port (default 8080)\n"
            "  --api-key <secret>         Optional Bearer token\n"
            "  --max-output-tokens <N>    Default max_tokens (default 8192)\n",
            prog, kDefaultModelId);
}

void server_state_init(ServerState *st, const ServerConfig &cfg)
{
    st->cfg = cfg;
    st->tok = NULL;
    st->worker = NULL;
    st->dspark = NULL;
    st->vision = NULL;
    st->system_fingerprint[0] = '\0';
    st->kv_slots.clear();
    st->kv_slots.resize(cfg.kv_slots);
    st->active_slot = -1;
    st->cached_seq_ids.clear();
    st->cached_seq_valid = false;
    st->borrowed_live_prefix = false;
    st->live_ckpt_clone_failed = false;
    st->active_decode_comp_id[0] = '\0';
    st->park_file_seq = 0u;
    st->dispatch_seq = 0u;
    st->sample_logits_buf.clear();
    st->incoming.clear();
    st->ready_queue.clear();
    st->in_flight_count = 0u;
    st->phase = "idle";
    st->stopping = false;
    st->ready = false;
    st->quarantined = false;
    st->quarantine_reason[0] = '\0';
    st->completion_seq = 0u;
    st->requests_served = 0u;
    st->total_prompt_tokens = 0u;
    st->total_cached_tokens = 0u;
    st->prefix_reuse_hits = 0u;
    st->kv_slot_switches = 0u;
    st->kv_slot_evictions = 0u;
    st->kv_parked_bytes = 0u;
    st->kv_parked_aux_bytes = 0u;
    st->kv_parked_disk_bytes = 0u;
    st->kv_disk_spills = 0u;
    st->kv_disk_spill_failures = 0u;
    st->kv_disk_reloads = 0u;
    st->kv_disk_slots = 0u;
    st->kv_slots_used = 0u;
    st->kv_disk_degraded = false;
    st->kv_park_over_budget = false;
    st->prefill_preemptions = 0u;
    st->decode_preemptions = 0u;
    st->total_completion_tokens = 0u;
    st->vision_images_encoded = 0u;
    st->rlens_paused = false;
    st->cache_res_lower = 0u;
    st->cache_res_upper = 0u;
    pthread_mutex_init(&st->tok_mu, NULL);
    pthread_mutex_init(&st->mu, NULL);
    pthread_cond_init(&st->cv, NULL);
}

void server_state_cleanup_slots_and_queues(ServerState *st)
{
    while (!st->incoming.empty()) {
        pending_req_destroy(st->incoming.front());
        st->incoming.pop_front();
    }
    while (!st->ready_queue.empty()) {
        pending_req_destroy(st->ready_queue.front());
        st->ready_queue.pop_front();
    }
    for (auto &sl : st->kv_slots) {
        clear_session_slot(sl);
    }
    pthread_mutex_destroy(&st->tok_mu);
    pthread_mutex_destroy(&st->mu);
    pthread_cond_destroy(&st->cv);
}

} /* namespace */

int main(int argc, char **argv)
{
    ServerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    ds41_worker_config_init(&cfg.worker);
    cfg.worker.rlens_mode = DS41_RLENS_CROSS_LAYER;
    cfg.worker.rlens_top_k = 4u;
    cfg.worker.rlens_min_layer = 10u;
    cfg.draft_p_min = 0.55f;
    cfg.mmproj_stream = true;
    cfg.prefix_reuse = true;
    cfg.host = "127.0.0.1";
    cfg.port = kDefaultPort;
    cfg.model_id = kDefaultModelId;
    cfg.reasoning_effort = "high";
    cfg.max_output_tokens = kDefaultMaxOutput;
    cfg.kv_slots = 4u;
    cfg.max_queue = kDefaultMaxQueue;
    cfg.preempt_enabled = true;
    cfg.kv_park_dir = NULL;
    cfg.kv_park_ram_mib = kDefaultParkRamMiB;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--static-gguf") == 0 && i + 1 < argc) cfg.worker.static_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--engram-gguf") == 0 && i + 1 < argc) cfg.worker.engram_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) cfg.worker.mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) cfg.worker.mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--drive0-pct") == 0 && i + 1 < argc) cfg.worker.drive0_pct = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--dspark-gguf") == 0 && i + 1 < argc) cfg.dspark_path = argv[++i];
        else if (strcmp(argv[i], "--draft-max") == 0 && i + 1 < argc) { cfg.draft_max = (uint32_t)strtoul(argv[++i], NULL, 10); cfg.draft_max_set = true; }
        else if (strcmp(argv[i], "--draft-p-min") == 0 && i + 1 < argc) cfg.draft_p_min = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) cfg.mmproj_path = argv[++i];
        else if (strcmp(argv[i], "--mmproj-stream") == 0) cfg.mmproj_stream = true;
        else if (strcmp(argv[i], "--mmproj-resident") == 0) cfg.mmproj_stream = false;
        else if (strcmp(argv[i], "--rlens") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "off") == 0) cfg.worker.rlens_mode = DS41_RLENS_OFF;
            else if (strcmp(m, "same") == 0) cfg.worker.rlens_mode = DS41_RLENS_SAME_LAYER;
            else if (strcmp(m, "cross") == 0) cfg.worker.rlens_mode = DS41_RLENS_CROSS_LAYER;
            else { fprintf(stderr, "invalid --rlens mode: %s\n", m); return 2; }
        }
        else if (strcmp(argv[i], "--rlens-k") == 0 && i + 1 < argc) cfg.worker.rlens_top_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--rlens-min-layer") == 0 && i + 1 < argc) cfg.worker.rlens_min_layer = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-rlens-adaptive") == 0) cfg.worker.rlens_adaptive = false;
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) { cfg.worker.slots_per_layer = (uint32_t)strtoul(argv[++i], NULL, 10); cfg.slots_explicit = true; }
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg.worker.max_context = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) cfg.worker.prefill_chunk_size = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--yoco-tail-chunk") == 0 && i + 1 < argc) cfg.worker.yoco_tail_chunk_size = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--yoco-append-skip") == 0) cfg.worker.enable_yoco_append_skip = true;
        else if (strcmp(argv[i], "--no-yoco-append-skip") == 0) cfg.worker.enable_yoco_append_skip = false;
        else if (strcmp(argv[i], "--yoco-tail-staircase") == 0) cfg.worker.enable_yoco_tail_staircase = true;
        else if (strcmp(argv[i], "--no-yoco-tail-staircase") == 0) cfg.worker.enable_yoco_tail_staircase = false;
        else if (strcmp(argv[i], "--fp16-kv") == 0) cfg.worker.compact_kv = false;
        else if (strcmp(argv[i], "--compact-kv") == 0) cfg.worker.compact_kv = true;
        else if (strcmp(argv[i], "--no-tail-skip") == 0) cfg.worker.enable_yoco_tail_skip = false;
        else if (strcmp(argv[i], "--no-prefix-reuse") == 0) cfg.prefix_reuse = false;
        else if (strcmp(argv[i], "--kv-slots") == 0 && i + 1 < argc) cfg.kv_slots = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--kv-park-dir") == 0 && i + 1 < argc) cfg.kv_park_dir = argv[++i];
        else if (strcmp(argv[i], "--kv-park-ram-mib") == 0 && i + 1 < argc) cfg.kv_park_ram_mib = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-queue") == 0 && i + 1 < argc) cfg.max_queue = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-preempt") == 0) cfg.preempt_enabled = false;
        else if (strcmp(argv[i], "--no-engram") == 0) cfg.worker.disable_engram = true;
        else if (strcmp(argv[i], "--force-raw") == 0) cfg.worker.force_raw_gguf = true;
        else if (strcmp(argv[i], "--reasoning-effort") == 0 && i + 1 < argc) cfg.reasoning_effort = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) cfg.model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) cfg.host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) cfg.port = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) cfg.api_key = argv[++i];
        else if (strcmp(argv[i], "--max-output-tokens") == 0 && i + 1 < argc) cfg.max_output_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!cfg.worker.static_gguf_path) {
        print_usage(argv[0]);
        return 2;
    }
    if (!cfg.slots_explicit) {
        cfg.worker.slots_per_layer = cfg.dspark_path ? 216u : DS41_DEFAULT_SLOTS;
    }
    if (!cfg.draft_max_set) {
        cfg.draft_max = cfg.dspark_path ? 4u : 0u;
    }
    if (cfg.draft_max > DS41_DSPARK_BLOCK_SIZE) cfg.draft_max = DS41_DSPARK_BLOCK_SIZE;

    /* Validate startup parameters before allocating GPU/GTT memory. */
    if (cfg.worker.slots_per_layer == 0u) {
        fprintf(stderr, "[ERROR] invalid --slots 0 (must be >= 1)\n");
        return 2;
    }
    if (cfg.worker.max_context == 0u || cfg.worker.max_context > DS41_MAX_CONTEXT) {
        fprintf(stderr, "[ERROR] invalid --ctx %u (must be in [1..%u])\n",
                cfg.worker.max_context, DS41_MAX_CONTEXT);
        return 2;
    }
    if (cfg.worker.prefill_chunk_size == 0u || cfg.worker.prefill_chunk_size > DS41_MAX_PREFILL_CHUNK) {
        fprintf(stderr, "[ERROR] invalid --prefill-chunk %u (must be in [1..%u])\n",
                cfg.worker.prefill_chunk_size, DS41_MAX_PREFILL_CHUNK);
        return 2;
    }
    if (cfg.worker.yoco_tail_chunk_size != 0u &&
        (cfg.worker.yoco_tail_chunk_size < DS41_MIN_FULL_WMMA_CHUNK ||
         cfg.worker.yoco_tail_chunk_size > DS41_MAX_PREFILL_CHUNK)) {
        fprintf(stderr, "[ERROR] invalid --yoco-tail-chunk %u (must be 0 or in [%u..%u])\n",
                cfg.worker.yoco_tail_chunk_size, DS41_MIN_FULL_WMMA_CHUNK, DS41_MAX_PREFILL_CHUNK);
        return 2;
    }
    if (cfg.worker.rlens_top_k == 0u || cfg.worker.rlens_top_k > 12u) {
        fprintf(stderr, "[ERROR] invalid --rlens-k %u (must be in [1..12])\n",
                cfg.worker.rlens_top_k);
        return 2;
    }
    if (cfg.draft_p_min < 0.0f || cfg.draft_p_min > 1.0f) {
        fprintf(stderr, "[ERROR] invalid --draft-p-min %.3f (must be in [0.0..1.0])\n",
                cfg.draft_p_min);
        return 2;
    }
    if (cfg.kv_slots == 0u || cfg.kv_slots > 16u) {
        fprintf(stderr, "[ERROR] invalid --kv-slots %u (must be in [1..16])\n", cfg.kv_slots);
        return 2;
    }
    if (cfg.max_queue == 0u || cfg.max_queue > kMaxQueueCap) {
        fprintf(stderr, "[ERROR] invalid --max-queue %u (must be in [1..%u])\n",
                cfg.max_queue, kMaxQueueCap);
        return 2;
    }
    char err[512];
    err[0] = '\0';
    if (!ensure_park_dir_writable(cfg.kv_park_dir, err, sizeof(err))) {
        fprintf(stderr, "[ERROR] %s\n", err);
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    ServerState st;
    server_state_init(&st, cfg);

    struct timespec t0, t1, t_all0;
    clock_gettime(CLOCK_MONOTONIC, &t_all0);

    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!ds41_tokenizer_create(&st.tok, cfg.worker.static_gguf_path, err, sizeof(err))) {
        fprintf(stderr, "[ERROR] tokenizer load failed: %s\n", err);
        server_state_cleanup_slots_and_queues(&st);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "[INIT] loaded DS4.1 joyai-llm tokenizer in %.1f ms (vocab=%u)\n",
            elapsed_s(t0, t1) * 1e3, ds41_tokenizer_vocab_size(st.tok));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!ds41_worker_create(&st.worker, &cfg.worker, err, sizeof(err))) {
        fprintf(stderr, "[ERROR] ds41_worker_create failed: %s\n", err);
        ds41_tokenizer_destroy(st.tok);
        server_state_cleanup_slots_and_queues(&st);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "[INIT] loaded DS4.1 worker in %.2fs (slots=%u/L, ctx=%u, kv=%s, rlens=%s)\n",
            elapsed_s(t0, t1), cfg.worker.slots_per_layer, cfg.worker.max_context,
            cfg.worker.compact_kv ? "NVFP4+MXFP4" : "FP16",
            rlens_mode_name(cfg.worker.rlens_mode));

    if (cfg.dspark_path && cfg.dspark_path[0]) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (!ds41_worker_set_dspark_capture(st.worker, true, err, sizeof(err)) ||
            !ds41_dspark_create(&st.dspark, cfg.dspark_path,
                                ds41_worker_get_token_embd_bf16(st.worker),
                                ds41_worker_get_stream(st.worker), err, sizeof(err))) {
            fprintf(stderr, "[ERROR] ds41_dspark_create failed: %s\n", err);
            ds41_worker_destroy(st.worker);
            ds41_tokenizer_destroy(st.tok);
            server_state_cleanup_slots_and_queues(&st);
            return 1;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, "[INIT] loaded DSpark 1214 drafter in %.2fs (draft_max=%u, p_min=%.2f)\n",
                elapsed_s(t0, t1), cfg.draft_max, cfg.draft_p_min);
    }

    if (cfg.mmproj_path && cfg.mmproj_path[0]) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (!ds41_vision_create(&st.vision, cfg.mmproj_path, cfg.mmproj_stream, err, sizeof(err))) {
            fprintf(stderr, "[ERROR] ds41_vision_create failed: %s\n", err);
            ds41_dspark_destroy(st.dspark);
            ds41_worker_destroy(st.worker);
            ds41_tokenizer_destroy(st.tok);
            server_state_cleanup_slots_and_queues(&st);
            return 1;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, "[INIT] %s DS4.1 vision encoder in %.2fs%s\n",
                cfg.mmproj_stream ? "indexed layer-streamed" : "loaded",
                elapsed_s(t0, t1),
                cfg.mmproj_stream ? " (0 B permanent VRAM)" : "");
    }

    snprintf(st.system_fingerprint, sizeof(st.system_fingerprint),
             "ds41-1214-%s%s%s%s",
             cfg.worker.compact_kv ? "nvfp4kv" : "fp16kv",
             st.dspark ? "-dspark" : "",
             cfg.worker.rlens_mode != DS41_RLENS_OFF ? "-rlens" : "",
             st.vision ? "-vis" : "");

    const int lfd = create_listen_socket(cfg.host, cfg.port);
    if (lfd < 0) {
        fprintf(stderr, "[ERROR] bind/listen %s:%u failed: %s\n",
                cfg.host, (unsigned)cfg.port, strerror(errno));
        ds41_vision_destroy(st.vision);
        ds41_dspark_destroy(st.dspark);
        ds41_worker_destroy(st.worker);
        ds41_tokenizer_destroy(st.tok);
        server_state_cleanup_slots_and_queues(&st);
        return 1;
    }
    g_listen_fd = lfd;

    try {
        st.sample_logits_buf.resize((size_t)DS41_MAX_VERIFY_TOKENS * DS41_VOCAB_SIZE);
    } catch (const std::bad_alloc &) {
        fprintf(stderr, "[ERROR] failed to pre-allocate sampling logits buffer (%zu bytes)\n",
                (size_t)DS41_MAX_VERIFY_TOKENS * DS41_VOCAB_SIZE * sizeof(float));
        close(lfd);
        ds41_vision_destroy(st.vision);
        ds41_dspark_destroy(st.dspark);
        ds41_worker_destroy(st.worker);
        ds41_tokenizer_destroy(st.tok);
        server_state_cleanup_slots_and_queues(&st);
        return 1;
    }

    pthread_mutex_lock(&st.mu);
    st.ready = true;
    pthread_mutex_unlock(&st.mu);

    pthread_t worker_tid;
    if (pthread_create(&worker_tid, NULL, inference_worker_thread, &st) != 0) {
        fprintf(stderr, "[ERROR] pthread_create failed\n");
        close(lfd);
        ds41_vision_destroy(st.vision);
        ds41_dspark_destroy(st.dspark);
        ds41_worker_destroy(st.worker);
        ds41_tokenizer_destroy(st.tok);
        server_state_cleanup_slots_and_queues(&st);
        return 1;
    }

    ds41_memory_stats ms{};
    (void)ds41_worker_get_memory_stats(&ms);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr,
            "[READY] moonshine ds41_server on http://%s:%u (model=%s, %.2fs load, "
            "slots=%u/L, ctx=%u, chunk=%u(tail=%u,yoco=%d,append_skip=%d,staircase=%d), kv=%s, dspark=%s(K=%u,p=%.2f), "
            "rlens=%s(K=%u,L%u+), vision=%s, prefix_reuse=%s(kv_slots=%u,park_dir=%s,park_ram=%uMiB), "
            "max_queue=%u, preempt=%s, MemAvail=%.2f GiB, VmSwap=%llu KiB)\n",
            cfg.host, (unsigned)cfg.port, cfg.model_id, elapsed_s(t_all0, t1),
            cfg.worker.slots_per_layer, cfg.worker.max_context,
            ds41_worker_prefill_chunk_cap(st.worker), ds41_worker_yoco_tail_chunk_cap(st.worker),
            ds41_worker_yoco_enabled(st.worker) ? 1 : 0,
            ds41_worker_yoco_append_skip_enabled(st.worker) ? 1 : 0,
            ds41_worker_yoco_tail_staircase_enabled(st.worker) ? 1 : 0,
            cfg.worker.compact_kv ? "NVFP4+MXFP4" : "FP16",
            st.dspark ? "ON" : "OFF", cfg.draft_max, cfg.draft_p_min,
            rlens_mode_name(cfg.worker.rlens_mode), cfg.worker.rlens_top_k, cfg.worker.rlens_min_layer,
            st.vision ? (ds41_vision_is_streamed(st.vision) ? "STREAM" : "ON") : "OFF",
            cfg.prefix_reuse ? "ON" : "OFF", cfg.kv_slots,
            cfg.kv_park_dir ? cfg.kv_park_dir : "OFF", cfg.kv_park_ram_mib,
            cfg.max_queue, cfg.preempt_enabled ? "ON" : "OFF",
            (double)ms.mem_available_bytes / (1024.0 * 1024.0 * 1024.0),
            (unsigned long long)(ms.vm_swap_bytes / 1024ull));

    while (!g_stop) {
        struct sockaddr_storage ss;
        socklen_t slen = sizeof(ss);
        int cfd = accept(lfd, (struct sockaddr *)&ss, &slen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (g_stop) break;
            continue;
        }
        struct timeval tv;
        tv.tv_sec = kSocketTimeoutSec;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        HttpRequest hreq;
        int err_status = 400;
        if (!read_http_request(cfd, &hreq, &err_status)) {
            send_http_error(cfd, err_status,
                            err_status == 413 ? "Payload Too Large" : "Bad Request",
                            "invalid_request_error", "http_parse", "malformed HTTP request");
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
            const bool admitted = admit_chat_completion(&st, cfd, &hreq);
            http_request_free(&hreq);
            if (!admitted) close(cfd);
            continue;
        }

        send_http_error(cfd, 404, "Not Found", "invalid_request_error",
                        "not_found", "unknown endpoint");
        http_request_free(&hreq);
        close(cfd);
    }

    fprintf(stderr, "[SHUTDOWN] stopping moonshine ds41_server...\n");
    pthread_mutex_lock(&st.mu);
    st.stopping = true;
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);

    pthread_join(worker_tid, NULL);
    close(lfd);
    ds41_vision_destroy(st.vision);
    ds41_dspark_destroy(st.dspark);
    ds41_worker_destroy(st.worker);
    ds41_tokenizer_destroy(st.tok);
    server_state_cleanup_slots_and_queues(&st);
    fprintf(stderr, "[SHUTDOWN] clean exit.\n");
    return 0;
}

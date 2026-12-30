#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ergo_openai.h"
#include "hy41_architecture.h"
#include "hy41_tokenizer.h"
#include "hy41_vision.h"
#include "hy41_worker.h"
#include "k3_json.h"
#include "nc5f_spec_sample.h"

#include <algorithm>
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

static volatile sig_atomic_t g_stop = 0;

#ifndef HY41_SERVER_TESTING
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

#ifndef HY41_SERVER_TESTING
static bool file_exists(const char *path)
{
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}
#endif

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
        free(json);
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
    return send_all(fd, hdr, strlen(hdr));
}

struct http_request {
    char method[16];
    char path[256];
    std::vector<char> body;
};

#ifndef HY41_SERVER_TESTING
static bool read_http_request(int fd, http_request &out, size_t max_body_bytes)
{
    std::vector<char> raw;
    raw.reserve(4096u);
    char tmp[8192];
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

    std::string hdr_str(raw.data(), hdr_end);
    size_t sp1 = hdr_str.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? hdr_str.find(' ', sp1 + 1u) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    snprintf(out.method, sizeof out.method, "%.*s", static_cast<int>(sp1), hdr_str.c_str());
    snprintf(out.path, sizeof out.path, "%.*s", static_cast<int>(sp2 - sp1 - 1u), hdr_str.c_str() + sp1 + 1u);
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
#endif

/* ---------------- Base64 + Fail-Closed Multimodal Extractor ---------------- */

static bool decode_base64(const char *src, size_t src_len, std::vector<uint8_t> &out, size_t max_bytes)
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
    bool pad_seen = false;
    for (size_t i = 0u; i < src_len; ++i) {
        const unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        const int8_t v = kDec[c];
        if (v == -2) { pad_seen = true; continue; }
        if (v < 0 || pad_seen) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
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

static bool extract_multimodal_images(const char                        *body,
                                      size_t                             body_len,
                                      bool                               vision_enabled,
                                      uint64_t                           nonce,
                                      std::string                       &out_body,
                                      std::string                       &out_marker_prefix,
                                      std::vector<std::vector<uint8_t>> &out_images,
                                      char                              *error,
                                      size_t                             error_size)
{
    out_body.clear();
    out_marker_prefix.clear();
    out_images.clear();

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

    char pfx[64];
    uint64_t salt = nonce ^ UINT64_C(0x9e3779b97f4a7c15);
    for (;;) {
        snprintf(pfx, sizeof pfx, "@@HY41IMG_%016llx_", (unsigned long long)salt);
        if (strstr(body, pfx) == nullptr) break;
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
                snprintf(error, error_size, "vision not enabled on this server (ensure vision.hy41 is present and omit --no-vision)");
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

            char *url = nullptr;
            if (!k3_json_string_dup(&doc, url_tok, &url, error, error_size) || !url) {
                k3_json_document_free(&doc);
                return false;
            }
            const bool is_data_img = (strncmp(url, "data:image/", 11u) == 0);
            const char *b64_tag = is_data_img ? strstr(url, ";base64,") : nullptr;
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
            /* hy41_chat_render_mm expects `<prefix><idx>:` (trailing colon). */
            snprintf(repl, sizeof repl, "{\"type\":\"text\",\"text\":\"%s%zu:\"}", pfx, img_idx);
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

struct kv_slot_entry {
    std::vector<uint32_t> tokens;
    uint64_t              last_used = 0u;
    bool                  has_images = false;
    std::string           disk_base;
    hy41_kv_disk_state    disk_state{};
};

struct parked_slot_entry {
    std::vector<uint32_t> tokens;
    uint64_t              last_used = 0u;
    hy41_kv_snapshot     *ram_snap  = nullptr;
    std::string           disk_base;
    hy41_kv_disk_state    disk_state{};
};

struct server_state {
    hy41_worker                   *worker = nullptr;
    hy41_vision                   *vision = nullptr;
    hy41_tokenizer                *tok = nullptr;
    const char                    *model_id = nullptr;
    const char                    *fingerprint = nullptr;
    uint32_t                       max_context = 0u;
    uint32_t                       secondary_context = 0u;
    uint32_t                       default_max_tokens = 0u;
    uint32_t                       dfly_k = 0u;
    float                          dfly_conf = 0.0f;
    bool                           dfly_active = false;
    uint64_t                       req_counter = 0u;
    uint64_t                       lru_clock = 0u;
    std::vector<kv_slot_entry>     slots;
    std::vector<float>             logits_buf;

    /* Tiered RAM -> NVMe KV slot parking config & live state */
    uint32_t                       kv_park_slots_max = 0u;
    std::string                    kv_park_dir;
    uint64_t                       kv_park_ram_budget_bytes = UINT64_C(4096) * 1024u * 1024u;
    uint32_t                       kv_park_min_tokens = 2048u;
    uint64_t                       kv_park_max_disk_bytes = UINT64_C(48) * 1024u * 1024u * 1024u;
    uint64_t                       kv_park_max_write_bytes = 0u;
    uint64_t                       park_file_seq = 0u;
    uint64_t                       inflight_ram_bytes = 0u;
    uint64_t                       inflight_disk_bytes = 0u;
    std::vector<parked_slot_entry> parked;

    /* Parking & NVMe wear telemetry */
    uint64_t                       kv_ram_parks = 0u;
    uint64_t                       kv_ram_reloads = 0u;
    uint64_t                       kv_disk_spills = 0u;
    uint64_t                       kv_disk_reloads = 0u;
    uint64_t                       kv_disk_spill_failures = 0u;
    uint64_t                       kv_disk_skips_short = 0u;
    uint64_t                       kv_disk_bytes_written = 0u;
    uint64_t                       kv_disk_bytes_saved = 0u;
    bool                           kv_disk_write_capped = false;
};

static void unlink_disk_backing(const std::string &base)
{
    if (base.empty()) return;
    (void)unlink((base + ".kv").c_str());
    (void)unlink((base + ".meta").c_str());
    (void)unlink((base + ".meta.tmp").c_str());
}

static void detach_gpu_slot_disk(kv_slot_entry &slot)
{
    if (!slot.disk_base.empty()) {
        unlink_disk_backing(slot.disk_base);
        slot.disk_base.clear();
    }
    memset(&slot.disk_state, 0, sizeof slot.disk_state);
}

static void reset_gpu_slot(server_state &st, uint32_t idx)
{
    hy41_worker_reset(st.worker);
    detach_gpu_slot_disk(st.slots[idx]);
    st.slots[idx].tokens.clear();
    st.slots[idx].has_images = false;
}

static void clear_parked_entry(parked_slot_entry &p)
{
    if (p.ram_snap) {
        hy41_kv_snapshot_free(p.ram_snap);
        p.ram_snap = nullptr;
    }
    if (!p.disk_base.empty()) {
        unlink_disk_backing(p.disk_base);
        p.disk_base.clear();
    }
    memset(&p.disk_state, 0, sizeof p.disk_state);
    p.tokens.clear();
    p.last_used = 0u;
}

static void cleanup_all_parked_files(server_state &st)
{
    for (auto &p : st.parked) clear_parked_entry(p);
    st.parked.clear();
    for (auto &s : st.slots) detach_gpu_slot_disk(s);
    st.inflight_ram_bytes  = 0u;
    st.inflight_disk_bytes = 0u;
}

static bool sweep_orphan_park_files(const std::string &dir, char *error, size_t error_size)
{
    if (dir.empty()) return true;
    if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        if (error && error_size) snprintf(error, error_size, "mkdir(%s): %s", dir.c_str(), strerror(errno));
        return false;
    }
    DIR *dp = opendir(dir.c_str());
    if (!dp) {
        if (error && error_size) snprintf(error, error_size, "opendir(%s): %s", dir.c_str(), strerror(errno));
        return false;
    }
    uint64_t removed = 0u;
    struct dirent *ent = nullptr;
    while ((ent = readdir(dp)) != nullptr) {
        const char *name = ent->d_name;
        if (strncmp(name, "hy41_park_", 10u) != 0) continue;
        const size_t nlen = strlen(name);
        const bool match = (nlen > 3u && strcmp(name + nlen - 3u, ".kv") == 0) ||
                           (nlen > 5u && strcmp(name + nlen - 5u, ".meta") == 0) ||
                           (nlen > 9u && strcmp(name + nlen - 9u, ".meta.tmp") == 0);
        if (!match) continue;
        const std::string full = dir + "/" + name;
        if (unlink(full.c_str()) == 0) ++removed;
    }
    closedir(dp);
    if (removed > 0u) {
        fprintf(stderr, "[hy41_server] swept %" PRIu64 " stale park file(s) from %s\n", removed, dir.c_str());
    }
    return true;
}

static uint64_t compute_park_ram_bytes(const server_state &st)
{
    uint64_t sum = st.inflight_ram_bytes;
    for (const auto &p : st.parked) {
        if (p.ram_snap) sum += hy41_kv_snapshot_bytes(p.ram_snap);
    }
    return sum;
}

static uint64_t compute_park_disk_bytes(const server_state &st)
{
    uint64_t sum = st.inflight_disk_bytes;
    for (const auto &p : st.parked) {
        if (!p.disk_base.empty()) sum += p.disk_state.total_bytes;
    }
    for (const auto &s : st.slots) {
        if (!s.disk_base.empty()) sum += s.disk_state.total_bytes;
    }
    return sum;
}

static std::string make_park_base_path(server_state &st)
{
    char buf[1024];
    const unsigned long long seq = ++st.park_file_seq;
    snprintf(buf, sizeof buf, "%s/hy41_park_%ld_%llu",
             st.kv_park_dir.c_str(), static_cast<long>(getpid()), seq);
    return std::string(buf);
}

static void estimate_disk_write_and_growth(uint32_t                  seq_pos,
                                           bool                      with_dfly,
                                           const hy41_kv_disk_state &disk,
                                           bool                      has_base,
                                           uint64_t                 *out_write_bytes,
                                           uint64_t                 *out_add_disk_bytes)
{
    const uint32_t swa_count = (seq_pos < HY41_SWA_WINDOW) ? seq_pos : HY41_SWA_WINDOW;
    const uint64_t tail_b =
        static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * (4u + 16u) * HY41_INDEX_HEAD_DIM * 4u +
        static_cast<uint64_t>(HY41_SWA_LAYER_COUNT) * swa_count * HY41_KV_CACHE_DIM * 2u +
        (with_dfly ? (static_cast<uint64_t>(HY41_HIDDEN_SIZE) * 4u +
                      static_cast<uint64_t>(HY41_DFLY_LAYER_COUNT) * HY41_INDEX_TOP_K * 4u)
                   : 0u);
    const uint64_t meta_b = 512u + tail_b; /* conservative upper bound for header + tail */

    if (has_base && disk.synced_pos == seq_pos && disk.meta_synced) {
        *out_write_bytes    = 0u;
        *out_add_disk_bytes = 0u;
        return;
    }
    const bool delta_ok = has_base && disk.synced_pos > 0u && disk.synced_pos <= seq_pos;
    const uint32_t pos0 = delta_ok ? disk.synced_pos : 0u;
    uint64_t frame_b = 0u;
    if (seq_pos > pos0) {
        const uint64_t n_tok = static_cast<uint64_t>(seq_pos - pos0);
        const uint64_t n_grp = static_cast<uint64_t>((seq_pos >> 2u) - (pos0 >> 2u));
        frame_b = 48u +
                  static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * n_tok * HY41_KV_CACHE_DIM * 2u +
                  static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * n_grp * HY41_INDEX_HEAD_DIM * 2u;
    }
    *out_write_bytes = frame_b + meta_b;
    const uint64_t new_total = (delta_ok ? disk.kv_file_bytes : 0u) + frame_b + meta_b;
    const uint64_t old_total = has_base ? disk.total_bytes : 0u;
    *out_add_disk_bytes = (new_total > old_total) ? (new_total - old_total) : 0u;
}

static bool ensure_disk_space_for_spill(server_state      &st,
                                        uint64_t           add_bytes,
                                        const std::string &protect_base)
{
    if (st.kv_park_max_disk_bytes == 0u) return true;

    /* The incoming snapshot and the base we are extending cannot be evicted.
     * Reject an impossible reservation before dropping unrelated sessions. */
    uint64_t fixed = st.inflight_disk_bytes;
    if (!protect_base.empty()) {
        for (const auto &p : st.parked) {
            if (p.disk_base == protect_base) fixed += p.disk_state.total_bytes;
        }
        for (const auto &slot : st.slots) {
            if (slot.disk_base == protect_base) fixed += slot.disk_state.total_bytes;
        }
    }
    if (fixed > st.kv_park_max_disk_bytes || add_bytes > st.kv_park_max_disk_bytes - fixed) return false;
    while (compute_park_disk_bytes(st) + add_bytes > st.kv_park_max_disk_bytes) {
        /* 1. Detach redundant disk copies on RAM-parked sessions first (session stays in RAM). */
        int best_pr = -1;
        uint64_t oldest_pr = UINT64_MAX;
        for (size_t i = 0u; i < st.parked.size(); ++i) {
            const auto &p = st.parked[i];
            if (!p.ram_snap || p.disk_base.empty() || p.disk_base == protect_base) continue;
            if (p.last_used < oldest_pr) {
                oldest_pr = p.last_used;
                best_pr = static_cast<int>(i);
            }
        }
        if (best_pr >= 0) {
            auto &vp = st.parked[static_cast<size_t>(best_pr)];
            unlink_disk_backing(vp.disk_base);
            vp.disk_base.clear();
            memset(&vp.disk_state, 0, sizeof vp.disk_state);
            continue;
        }
        /* 2. Detach redundant disk copies on live GPU-hot slots (session stays live in VRAM). */
        int best_g = -1;
        uint64_t oldest_g = UINT64_MAX;
        for (size_t i = 0u; i < st.slots.size(); ++i) {
            const auto &s = st.slots[i];
            if (s.disk_base.empty() || s.disk_base == protect_base) continue;
            if (s.last_used < oldest_g) {
                oldest_g = s.last_used;
                best_g = static_cast<int>(i);
            }
        }
        if (best_g >= 0) {
            detach_gpu_slot_disk(st.slots[static_cast<size_t>(best_g)]);
            continue;
        }
        /* 3. Only evict a unique disk-only parked session as a last resort. */
        int best_p = -1;
        uint64_t oldest_p = UINT64_MAX;
        for (size_t i = 0u; i < st.parked.size(); ++i) {
            const auto &p = st.parked[i];
            if (p.ram_snap || p.disk_base.empty() || p.disk_base == protect_base) continue;
            if (p.last_used < oldest_p) {
                oldest_p = p.last_used;
                best_p = static_cast<int>(i);
            }
        }
        if (best_p >= 0) {
            clear_parked_entry(st.parked[static_cast<size_t>(best_p)]);
            st.parked.erase(st.parked.begin() + best_p);
            continue;
        }
        return false;
    }
    return true;
}

static bool try_spill_ram_parked_to_disk(server_state &st, size_t idx)
{
    if (st.kv_park_dir.empty() || idx >= st.parked.size()) return false;
    hy41_kv_snapshot *target_snap = st.parked[idx].ram_snap;
    if (!target_snap) return false;

    const size_t tok_len = st.parked[idx].tokens.size();
    if (tok_len < st.kv_park_min_tokens) {
        st.kv_disk_skips_short++;
        return false;
    }

    uint64_t est_write = 0u, est_add = 0u;
    estimate_disk_write_and_growth(static_cast<uint32_t>(tok_len), st.dfly_active,
                                   st.parked[idx].disk_state, !st.parked[idx].disk_base.empty(),
                                   &est_write, &est_add);
    if (st.kv_park_max_write_bytes > 0u && est_write > 0u &&
        st.kv_disk_bytes_written + est_write > st.kv_park_max_write_bytes) {
        st.kv_disk_write_capped = true;
        return false;
    }
    const std::string protect = st.parked[idx].disk_base;
    if (!ensure_disk_space_for_spill(st, est_add, protect)) {
        return false;
    }

    /* Re-locate entry after potential LRU disk evictions in st.parked. */
    size_t cur_idx = st.parked.size();
    for (size_t i = 0u; i < st.parked.size(); ++i) {
        if (st.parked[i].ram_snap == target_snap) { cur_idx = i; break; }
    }
    if (cur_idx >= st.parked.size()) return false;

    parked_slot_entry &p = st.parked[cur_idx];
    const bool fresh_base = p.disk_base.empty();
    if (fresh_base) p.disk_base = make_park_base_path(st);

    uint64_t written = 0u, saved = 0u;
    char err[256] = "";
    if (!hy41_kv_snapshot_spill_disk(p.ram_snap, p.disk_base.c_str(), &p.disk_state,
                                     &written, &saved, err, sizeof err)) {
        fprintf(stderr, "[hy41_server] WARN: disk spill failed (%s)\n", err);
        st.kv_disk_spill_failures++;
        if (fresh_base) {
            unlink_disk_backing(p.disk_base);
            p.disk_base.clear();
            memset(&p.disk_state, 0, sizeof p.disk_state);
        }
        return false;
    }

    hy41_kv_snapshot_free(p.ram_snap);
    p.ram_snap = nullptr;
    st.kv_disk_bytes_written += written;
    st.kv_disk_bytes_saved   += saved;
    if (written > 0u) st.kv_disk_spills++;
    return true;
}

static void enforce_park_ram_budget(server_state &st, uint64_t reserve_bytes)
{
    while (compute_park_ram_bytes(st) + reserve_bytes > st.kv_park_ram_budget_bytes) {
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0u; i < st.parked.size(); ++i) {
            if (!st.parked[i].ram_snap) continue;
            if (st.parked[i].last_used < oldest) {
                oldest = st.parked[i].last_used;
                victim = static_cast<int>(i);
            }
        }
        if (victim < 0) break;
        hy41_kv_snapshot *victim_snap = st.parked[static_cast<size_t>(victim)].ram_snap;
        if (!try_spill_ram_parked_to_disk(st, static_cast<size_t>(victim))) {
            for (size_t i = 0u; i < st.parked.size(); ++i) {
                if (st.parked[i].ram_snap == victim_snap) {
                    clear_parked_entry(st.parked[i]);
                    st.parked.erase(st.parked.begin() + static_cast<ptrdiff_t>(i));
                    break;
                }
            }
        }
    }
}

/* Park active GPU slot (caller must have already selected gpu_idx on st.worker). */
static void park_active_gpu_slot(server_state &st, uint32_t gpu_idx)
{
    kv_slot_entry &slot = st.slots[gpu_idx];
    if (st.kv_park_slots_max == 0u || slot.tokens.empty() || slot.has_images) {
        detach_gpu_slot_disk(slot);
        return;
    }

    /* Delay table eviction until admission, unless a RAM export itself
     * needs space. A skipped disk spill does not consume a table slot. */
    auto make_table_room = [&]() {
        if (st.parked.size() < st.kv_park_slots_max) return;
        size_t lru = 0u;
        for (size_t i = 1u; i < st.parked.size(); ++i) {
            if (st.parked[i].last_used < st.parked[lru].last_used) lru = i;
        }
        clear_parked_entry(st.parked[lru]);
        st.parked.erase(st.parked.begin() + static_cast<ptrdiff_t>(lru));
    };

    const uint32_t seq_pos  = static_cast<uint32_t>(slot.tokens.size());
    const uint64_t need_ram = hy41_kv_snapshot_estimate_bytes(seq_pos, st.dfly_active);
    char err[256] = "";

    /* Path A: Host-RAM park first (zero NVMe writes!). */
    if (need_ram > 0u && st.inflight_ram_bytes <= st.kv_park_ram_budget_bytes &&
        need_ram <= st.kv_park_ram_budget_bytes - st.inflight_ram_bytes) {
        if (compute_park_ram_bytes(st) + need_ram > st.kv_park_ram_budget_bytes) {
            make_table_room();
            enforce_park_ram_budget(st, need_ram);
        }
        if (compute_park_ram_bytes(st) + need_ram <= st.kv_park_ram_budget_bytes) {
            hy41_kv_snapshot *snap = nullptr;
            if (hy41_worker_export_slot_ram(st.worker, &snap, err, sizeof err)) {
                parked_slot_entry pe;
                pe.tokens     = std::move(slot.tokens);
                pe.last_used  = slot.last_used;
                pe.ram_snap   = snap;
                pe.disk_base  = std::move(slot.disk_base);
                pe.disk_state = slot.disk_state;
                slot.tokens.clear();
                slot.disk_base.clear();
                memset(&slot.disk_state, 0, sizeof slot.disk_state);
                make_table_room();
                st.parked.push_back(std::move(pe));
                st.kv_ram_parks++;
                return;
            }
            fprintf(stderr, "[hy41_server] WARN: RAM KV export failed (%s)\n", err);
        }
    }

    /* Path B: Direct chunked GPU -> NVMe delta-append spill (for slots > RAM tier). */
    if (st.kv_park_dir.empty()) {
        detach_gpu_slot_disk(slot);
        return;
    }
    if (seq_pos < st.kv_park_min_tokens) {
        st.kv_disk_skips_short++;
        detach_gpu_slot_disk(slot);
        return;
    }

    uint64_t est_write = 0u, est_add = 0u;
    estimate_disk_write_and_growth(seq_pos, st.dfly_active, slot.disk_state, !slot.disk_base.empty(),
                                   &est_write, &est_add);
    if (st.kv_park_max_write_bytes > 0u && est_write > 0u &&
        st.kv_disk_bytes_written + est_write > st.kv_park_max_write_bytes) {
        st.kv_disk_write_capped = true;
        detach_gpu_slot_disk(slot);
        return;
    }
    if (!ensure_disk_space_for_spill(st, est_add, slot.disk_base)) {
        detach_gpu_slot_disk(slot);
        return;
    }

    const bool fresh_base = slot.disk_base.empty();
    if (fresh_base) slot.disk_base = make_park_base_path(st);

    uint64_t written = 0u, saved = 0u;
    if (!hy41_worker_park_slot_disk(st.worker, slot.disk_base.c_str(), &slot.disk_state,
                                    &written, &saved, err, sizeof err)) {
        fprintf(stderr, "[hy41_server] WARN: direct NVMe KV park failed (%s)\n", err);
        st.kv_disk_spill_failures++;
        detach_gpu_slot_disk(slot);
        return;
    }

    st.kv_disk_bytes_written += written;
    st.kv_disk_bytes_saved   += saved;
    if (written > 0u) st.kv_disk_spills++;

    parked_slot_entry pe;
    pe.tokens     = std::move(slot.tokens);
    pe.last_used  = slot.last_used;
    pe.ram_snap   = nullptr;
    pe.disk_base  = std::move(slot.disk_base);
    pe.disk_state = slot.disk_state;
    slot.tokens.clear();
    slot.disk_base.clear();
    memset(&slot.disk_state, 0, sizeof slot.disk_state);
    make_table_room();
    st.parked.push_back(std::move(pe));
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
    memset(&dist, 0, sizeof dist);
    if (!nc5f_sparse_dist_from_dense(logits.data(), vocab, req.temperature, req.top_k, req.top_p, &dist)) {
        if (error && error_size) snprintf(error, error_size, "sampling distribution construction failed");
        return false;
    }
    *out_tok = nc5f_sparse_dist_sample(&dist, rng_state, nullptr);
    nc5f_sparse_dist_free(&dist);
    return true;
}

/* Slot zero always fits a validated request. Reserve room for the reply too. */
static bool slot_fits(const server_state &st, uint32_t i, size_t required)
{
    return i == 0u || !st.secondary_context || required <= st.secondary_context;
}

static uint32_t pick_victim_gpu_slot(const server_state &st, size_t required)
{
    const uint32_t n_slots = static_cast<uint32_t>(st.slots.size());
    uint32_t victim = 0u;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if (!slot_fits(st, i, required)) continue;
        if (st.slots[i].tokens.empty()) return i;
        /* Keep a long primary conversation through churn in the smaller slots. */
        if (i == 0u && st.secondary_context && required <= st.secondary_context &&
            st.slots[i].tokens.size() > st.secondary_context) continue;
        if (st.slots[i].last_used < oldest) {
            oldest = st.slots[i].last_used;
            victim = i;
        }
    }
    return victim;
}

static uint32_t select_kv_slot(server_state                &st,
                               const uint32_t              *prompt_ids,
                               size_t                       prompt_len,
                               uint32_t                     max_gen,
                               bool                         has_images,
                               uint32_t                    *out_cached_prefix)
{
    *out_cached_prefix = 0u;
    const size_t required = prompt_len + max_gen;
    const uint32_t n_slots = static_cast<uint32_t>(st.slots.size());
    if (!has_images) {
        int best_gpu = -1;
        size_t best_gpu_len = 0u;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            const kv_slot_entry &e = st.slots[i];
            if (e.has_images || e.tokens.empty() || e.tokens.size() >= prompt_len) continue;
            if (e.tokens.size() > best_gpu_len &&
                memcmp(e.tokens.data(), prompt_ids, e.tokens.size() * sizeof(uint32_t)) == 0) {
                best_gpu = static_cast<int>(i);
                best_gpu_len = e.tokens.size();
            }
        }

        int best_park = -1;
        size_t best_park_len = 0u;
        for (size_t i = 0u; i < st.parked.size(); ++i) {
            const parked_slot_entry &p = st.parked[i];
            if (p.tokens.empty() || p.tokens.size() >= prompt_len) continue;
            if (p.tokens.size() > best_park_len &&
                memcmp(p.tokens.data(), prompt_ids, p.tokens.size() * sizeof(uint32_t)) == 0) {
                best_park = static_cast<int>(i);
                best_park_len = p.tokens.size();
            }
        }

        /* A growing secondary may have the longest prefix. Copy its live rows
         * once on the GPU instead of replaying that history through the model. */
        if (best_gpu >= 0 && best_gpu_len >= best_park_len) {
            uint32_t winner = static_cast<uint32_t>(best_gpu);
            if (!slot_fits(st, winner, required)) {
                (void)hy41_worker_select_slot(st.worker, 0u);
                if (!st.slots[0].tokens.empty()) park_active_gpu_slot(st, 0u);
                detach_gpu_slot_disk(st.slots[0]);
                char err[256] = "";
                if (hy41_worker_promote_slot(st.worker, winner, err, sizeof err)) {
                    st.slots[0] = std::move(st.slots[winner]);
                    st.slots[winner] = kv_slot_entry{};
                } else {
                    fprintf(stderr, "[hy41_server] WARN: %s, replaying prompt in primary slot\n", err);
                    reset_gpu_slot(st, 0u);
                    best_gpu_len = 0u;
                }
                winner = 0u;
            }
            *out_cached_prefix = static_cast<uint32_t>(best_gpu_len);
            (void)hy41_worker_select_slot(st.worker, winner);
            st.slots[winner].last_used = ++st.lru_clock;
            return winner;
        }

        /* Restore winning parked session into an empty or LRU GPU slot! */
        if (best_park >= 0) {
            parked_slot_entry chosen = std::move(st.parked[static_cast<size_t>(best_park)]);
            st.parked.erase(st.parked.begin() + best_park);
            st.inflight_ram_bytes  = chosen.ram_snap ? hy41_kv_snapshot_bytes(chosen.ram_snap) : 0u;
            st.inflight_disk_bytes = chosen.disk_base.empty() ? 0u : chosen.disk_state.total_bytes;

            const uint32_t victim = pick_victim_gpu_slot(st, required);
            (void)hy41_worker_select_slot(st.worker, victim);
            if (!st.slots[victim].tokens.empty()) {
                park_active_gpu_slot(st, victim);
            }
            detach_gpu_slot_disk(st.slots[victim]);
            st.slots[victim].tokens.clear();
            st.slots[victim].has_images = false;

            char err[256] = "";
            bool restored = false;
            if (chosen.ram_snap) {
                restored = hy41_worker_import_slot_ram(st.worker, chosen.ram_snap, err, sizeof err);
                hy41_kv_snapshot_free(chosen.ram_snap);
                chosen.ram_snap = nullptr;
                if (restored) st.kv_ram_reloads++;
            } else if (!chosen.disk_base.empty()) {
                restored = hy41_worker_restore_slot_disk(st.worker, chosen.disk_base.c_str(),
                                                         &chosen.disk_state, err, sizeof err);
                if (restored) st.kv_disk_reloads++;
            }
            st.inflight_ram_bytes  = 0u;
            st.inflight_disk_bytes = 0u;

            if (restored) {
                st.slots[victim].tokens     = std::move(chosen.tokens);
                st.slots[victim].disk_base  = std::move(chosen.disk_base);
                st.slots[victim].disk_state = chosen.disk_state;
                st.slots[victim].has_images = false;
                st.slots[victim].last_used  = ++st.lru_clock;
                *out_cached_prefix = static_cast<uint32_t>(st.slots[victim].tokens.size());
                return victim;
            }
            fprintf(stderr, "[hy41_server] WARN: parked KV restore failed (%s); falling back to cold prefill\n", err);
            clear_parked_entry(chosen);
            reset_gpu_slot(st, victim);
            st.slots[victim].last_used = ++st.lru_clock;
            return victim;
        }
    }

    /* Miss or multimodal request: prefer empty slot, else park & evict LRU victim. */
    const uint32_t victim = pick_victim_gpu_slot(st, required);
    (void)hy41_worker_select_slot(st.worker, victim);
    if (!st.slots[victim].tokens.empty()) {
        park_active_gpu_slot(st, victim);
    }
    reset_gpu_slot(st, victim);
    st.slots[victim].has_images = has_images;
    st.slots[victim].last_used  = ++st.lru_clock;
    return victim;
}

static void handle_chat_completion(int cfd, server_state &st, const http_request &hreq)
{
    char err[256];
    const uint64_t req_id_num = ++st.req_counter;
    const size_t raw_body_len = hreq.body.empty() ? 0u : (hreq.body.size() - 1u);

    /* 1. Extract optional multimodal base64 images before OpenAI JSON parsing. */
    std::string rewritten_body;
    std::string img_marker_prefix;
    std::vector<std::vector<uint8_t>> raw_images;
    if (!extract_multimodal_images(hreq.body.data(), raw_body_len, st.vision != nullptr,
                                   req_id_num, rewritten_body, img_marker_prefix, raw_images, err, sizeof err)) {
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "image_error", err);
        return;
    }

    const char *parse_body = rewritten_body.empty() ? hreq.body.data() : rewritten_body.c_str();
    const size_t parse_len = rewritten_body.empty() ? raw_body_len : rewritten_body.size();

    ergo_openai_request req;
    memset(&req, 0, sizeof req);
    if (!ergo_openai_parse_request(parse_body, parse_len, st.default_max_tokens, st.max_context, &req, err, sizeof err)) {
        send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "bad_request", err);
        return;
    }

    const double t0 = now_sec();

    /* 2. Encode any attached images via native SigLIP2 ViT. */
    std::vector<hy41_vision_output> vouts(raw_images.size());
    std::vector<uint32_t> img_counts, img_rows, img_cols;
    std::vector<float> all_vis_embeds;
    double vis_ms = 0.0;
    for (size_t i = 0u; i < raw_images.size(); ++i) {
        memset(&vouts[i], 0, sizeof vouts[i]);
        if (!hy41_vision_encode_memory(st.vision, raw_images[i].data(), raw_images[i].size(), &vouts[i], err, sizeof err)) {
            for (size_t k = 0u; k <= i; ++k) hy41_vision_output_free(&vouts[k]);
            ergo_openai_request_free(&req);
            send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "vision_encode_failed", err);
            return;
        }
        vis_ms += vouts[i].preproc_ms + vouts[i].encode_ms;
        img_counts.push_back(vouts[i].n_tokens);
        img_rows.push_back(vouts[i].grid_rows);
        img_cols.push_back(vouts[i].grid_cols);
        const size_t n_floats = static_cast<size_t>(vouts[i].n_tokens) * HY41_VIT_OUT_HIDDEN_SIZE;
        all_vis_embeds.insert(all_vis_embeds.end(), vouts[i].embd_f32, vouts[i].embd_f32 + n_floats);
        hy41_vision_output_free(&vouts[i]);
    }
    const bool has_images = !raw_images.empty();
    const uint32_t total_vis_tokens = static_cast<uint32_t>(all_vis_embeds.size() / HY41_VIT_OUT_HIDDEN_SIZE);

    const char *effort = "high";
    extract_reasoning_effort(parse_body, parse_len, req.enable_thinking, &effort);

    hy41_chat_options copts;
    hy41_chat_options_init(&copts);
    copts.reasoning_effort = effort;
    copts.tools_json       = (req.tool_choice == ERGO_TOOL_CHOICE_NONE) ? nullptr : req.tools_json;
    if (has_images) {
        copts.image_marker_prefix = img_marker_prefix.c_str();
        copts.image_token_counts  = img_counts.data();
        copts.image_count         = img_counts.size();
    }

    ergo_token_buffer prompt_tb = { nullptr, 0u, 0u };
    if (!hy41_chat_render_mm(st.tok, req.messages, req.message_count, &copts, &prompt_tb, nullptr, err, sizeof err)) {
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

    std::vector<int32_t> pos_xyz;
    int32_t mrope_delta = 0;
    if (has_images) {
        pos_xyz.resize(prompt_tb.count * 3u);
        if (!hy41_build_mrope_positions(prompt_tb.ids, prompt_tb.count,
                                        img_rows.data(), img_cols.data(), img_rows.size(),
                                        pos_xyz.data(), &mrope_delta, err, sizeof err)) {
            send_http_error(cfd, 400, "Bad Request", "invalid_request_error", "mrope_error", err);
            ergo_token_buffer_free(&prompt_tb);
            ergo_openai_request_free(&req);
            return;
        }
    }

    uint32_t max_gen = req.max_tokens;
    const uint32_t avail = st.max_context - static_cast<uint32_t>(prompt_tb.count);
    if (max_gen > avail) max_gen = avail;
    if (max_gen == 0u) max_gen = 1u;

    /* 3. Multi-slot LRU exact prefix-matching KV selection! */
    uint32_t cached_prefix = 0u;
    const uint32_t slot_idx = select_kv_slot(st, prompt_tb.ids, prompt_tb.count, max_gen, has_images, &cached_prefix);
    kv_slot_entry &slot = st.slots[slot_idx];

    const uint32_t new_prompt = static_cast<uint32_t>(prompt_tb.count) - cached_prefix;
    const bool greedy = (req.temperature <= 0.0f);
    uint64_t rng_state = req.has_seed ? req.seed : (static_cast<uint64_t>(time(nullptr)) ^ (req_id_num * UINT64_C(0x9E3779B97F4A7C15)));
    if (rng_state == 0u) rng_state = 1u;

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

    /* 4. Prefill (text-only or multimodal with visual splice + 3D MRoPE). */
    const double t_pf0 = now_sec();
    uint32_t next_id = 0u;
    hy41_forward_stats pf_st;
    memset(&pf_st, 0, sizeof pf_st);
    const bool pf_ok = has_images
        ? hy41_worker_forward_multimodal(st.worker, prompt_tb.ids, static_cast<uint32_t>(prompt_tb.count),
                                         all_vis_embeds.data(), total_vis_tokens,
                                         pos_xyz.data(), true, mrope_delta,
                                         greedy ? nullptr : st.logits_buf.data(),
                                         greedy ? &next_id : nullptr, nullptr, &pf_st, err, sizeof err)
        : hy41_worker_forward(st.worker, prompt_tb.ids + cached_prefix, new_prompt,
                              greedy ? nullptr : st.logits_buf.data(),
                              greedy ? &next_id : nullptr, nullptr, &pf_st, err, sizeof err);
    if (!pf_ok) {
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "prefill_failed", err);
        hy41_stream_parser_free(&sp);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        reset_gpu_slot(st, slot_idx);
        return;
    }
    if (!greedy && !sample_next_token(st.logits_buf, HY41_VOCAB_SIZE, req, &rng_state, &next_id, err, sizeof err)) {
        reset_gpu_slot(st, slot_idx);
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "sample_failed", err);
        hy41_stream_parser_free(&sp);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }
    slot.tokens.assign(prompt_tb.ids, prompt_tb.ids + prompt_tb.count);
    if (!slot.disk_base.empty()) slot.disk_state.meta_synced = false;
    const double t_pf_end = now_sec();

    bool client_ok = true;
    bool decode_failed = false;
    const char *fail_code = "decode_failed";

    if (req.stream) {
        client_ok = send_sse_headers(cfd);
        if (client_ok) {
            char *frame = nullptr; size_t fsz = 0u;
            if (!ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint,
                                             true, nullptr, 0u, nullptr, 0u, nullptr,
                                             false, 0u, 0u, 0u, &frame, &fsz, err, sizeof err)) {
                decode_failed = true;
                fail_code = "serialize_failed";
            } else {
                client_ok = send_all(cfd, frame, fsz);
                free(frame);
            }
        }
    }

    auto emit_sse_delta = [&](const hy41_stream_delta &d) {
        if (!req.stream || !client_ok || decode_failed) return;
        if (d.reasoning_delta_len > 0u || d.content_delta_len > 0u) {
            char *frame = nullptr; size_t fsz = 0u;
            if (!ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint,
                                             false, d.reasoning_delta, d.reasoning_delta_len,
                                             d.content_delta, d.content_delta_len, nullptr,
                                             false, 0u, 0u, 0u, &frame, &fsz, err, sizeof err)) {
                decode_failed = true;
                fail_code = "serialize_failed";
                return;
            }
            client_ok = send_all(cfd, frame, fsz);
            free(frame);
        }
        for (size_t ti = 0u; ti < d.tool_calls_delta_count && client_ok && !decode_failed; ++ti) {
            const size_t idx = sp.tool_call_count - d.tool_calls_delta_count + ti;
            char *frame = nullptr; size_t fsz = 0u;
            if (!ergo_openai_build_sse_tool_call_chunk(comp_id, created, model_name, st.fingerprint,
                                                       idx, d.tool_calls_delta[ti], &frame, &fsz, err, sizeof err)) {
                decode_failed = true;
                fail_code = "serialize_failed";
                return;
            }
            client_ok = send_all(cfd, frame, fsz);
            free(frame);
        }
    };

    /* 5. Decode loop: DFly2.1 speculative decode (greedy & lossless sampled) or 1-tok base decode. */
    uint32_t gen_tokens = 0u;
    double dec_io_ms = 0.0;
    uint32_t dfly_steps = 0u;
    uint32_t dfly_emitted_tot = 0u;

    auto push_emitted = [&](uint32_t tok_id) -> bool {
        gen_tokens++;
        hy41_stream_delta d;
        if (!hy41_stream_parser_push(&sp, tok_id, &d, err, sizeof err)) {
            decode_failed = true;
            fail_code = "parser_failed";
            return false;
        }
        emit_sse_delta(d);
        return (!decode_failed && !sp.stopped && gen_tokens < max_gen && client_ok && !g_stop);
    };

    bool keep_going = (!decode_failed && client_ok) ? push_emitted(next_id) : false;
    if (st.dfly_active) {
        hy41_spec_params dp;
        hy41_spec_params_init(&dp);
        dp.max_draft   = st.dfly_k;
        dp.conf_thresh = st.dfly_conf;
        dp.temperature = req.temperature;
        dp.top_p       = req.top_p;
        dp.top_k       = req.top_k;
        dp.rng_state   = greedy ? nullptr : &rng_state;
        dp.skip_trimmed_sampling = !greedy && !req.has_seed;

        while (keep_going) {
            /* Cap drafts to the remaining output budget so KV never commits tokens past max_gen. */
            const uint32_t rem = (max_gen > gen_tokens) ? (max_gen - gen_tokens) : 0u;
            dp.max_draft = (rem < st.dfly_k) ? rem : st.dfly_k;

            const uint32_t bonus_fed = next_id;
            hy41_spec_step_result sr;
            if (!hy41_worker_spec_decode_step(st.worker, bonus_fed, &dp, &sr, err, sizeof err) ||
                sr.emitted_count == 0u) {
                if (!err[0]) snprintf(err, sizeof err, "speculative decode returned no tokens");
                reset_gpu_slot(st, slot_idx);
                decode_failed = true;
                fail_code = "decode_failed";
                break;
            }
            /* Record the exact 1 + accepted_count tokens committed into KV cache! */
            slot.tokens.push_back(bonus_fed);
            for (uint32_t j = 0u; j < sr.accepted_count; ++j) {
                slot.tokens.push_back(sr.out_tokens[j]);
            }
            if (!slot.disk_base.empty()) slot.disk_state.meta_synced = false;
            dec_io_ms        += sr.engram_io_ms;
            dfly_steps       += 1u;
            dfly_emitted_tot += sr.emitted_count;

            for (uint32_t j = 0u; j < sr.emitted_count && keep_going; ++j) {
                keep_going = push_emitted(sr.out_tokens[j]);
            }
            next_id = sr.out_tokens[sr.emitted_count - 1u];
        }
    } else {
        while (keep_going) {
            const uint32_t fed_id = next_id;
            hy41_forward_stats dst;
            memset(&dst, 0, sizeof dst);
            if (!hy41_worker_forward(st.worker, &fed_id, 1u,
                                     greedy ? nullptr : st.logits_buf.data(),
                                     greedy ? &next_id : nullptr, nullptr, &dst, err, sizeof err)) {
                reset_gpu_slot(st, slot_idx);
                decode_failed = true;
                fail_code = "decode_failed";
                break;
            }
            slot.tokens.push_back(fed_id);
            if (!slot.disk_base.empty()) slot.disk_state.meta_synced = false;
            dec_io_ms += dst.engram_io_ms;
            if (!greedy && !sample_next_token(st.logits_buf, HY41_VOCAB_SIZE, req, &rng_state, &next_id, err, sizeof err)) {
                reset_gpu_slot(st, slot_idx);
                decode_failed = true;
                fail_code = "sample_failed";
                break;
            }
            keep_going = push_emitted(next_id);
        }
    }

    /* Guarantee slot.tokens strictly matches live KV seq_pos. */
    hy41_worker_info wi;
    hy41_worker_get_info(st.worker, &wi);
    if (slot.tokens.size() > wi.seq_pos) slot.tokens.resize(wi.seq_pos);

    if (!decode_failed) {
        hy41_stream_delta dfin;
        if (!hy41_stream_parser_finish(&sp, &dfin, err, sizeof err)) {
            decode_failed = true;
            fail_code = "parser_finish_failed";
        } else {
            emit_sse_delta(dfin);
        }
    }

    /* If a custom stop string truncated output on a verified token boundary, rewind worker KV
     * and slot.tokens together so the next chat turn reuses the entire pre-stop prefix!
     * Falls back cleanly to current state if the match split a token or exceeded ring safety. */
    if (!decode_failed && sp.stopped_on_stop_seq && !has_images && !thinking_open &&
        sp.tool_call_count == 0u && slot.tokens.size() > prompt_tb.count) {
        const char  *visible = sp.content ? sp.content : "";
        const size_t vis_len = sp.content_size;
        size_t matched_bytes = 0u;
        size_t target_pos    = prompt_tb.count;
        bool   exact_bound   = (vis_len == 0u);
        if (vis_len > 0u) {
            for (size_t k = prompt_tb.count; k < slot.tokens.size(); ++k) {
                const uint32_t tid = slot.tokens[k];
                if (hy41_token_is_stop(tid) || tid == HY41_TOKEN_TOOLCALLS_BEGIN ||
                    tid == HY41_TOKEN_THINK_BEGIN || tid == HY41_TOKEN_THINK_END) {
                    break;
                }
                const uint8_t *piece = nullptr;
                size_t plen = 0u;
                bool is_added = false;
                if (!hy41_tokenizer_piece(st.tok, tid, &piece, &plen, &is_added) || plen == 0u) {
                    break;
                }
                if (matched_bytes + plen <= vis_len &&
                    memcmp(visible + matched_bytes, piece, plen) == 0) {
                    matched_bytes += plen;
                    target_pos = k + 1u;
                    if (matched_bytes == vis_len) {
                        exact_bound = true;
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        if (exact_bound && target_pos < slot.tokens.size()) {
            auto try_rewind = [&](size_t pos) -> bool {
                uint32_t prev2[2] = { HY41_ENGRAM_PAD_ID, HY41_ENGRAM_PAD_ID };
                if (pos >= 2u) {
                    prev2[0] = slot.tokens[pos - 2u];
                    prev2[1] = slot.tokens[pos - 1u];
                } else if (pos == 1u) {
                    prev2[1] = slot.tokens[0u];
                }
                char rw_err[128] = "";
                if (hy41_worker_rewind(st.worker, static_cast<uint32_t>(pos), prev2, rw_err, sizeof rw_err)) {
                    slot.tokens.resize(pos);
                    if (!slot.disk_base.empty()) {
                        if (pos < slot.disk_state.synced_pos) detach_gpu_slot_disk(slot);
                        else slot.disk_state.meta_synced = false;
                    }
                    return true;
                }
                return false;
            };
            if (!try_rewind(target_pos)) {
                /* If unaligned DSA token-key rows were overwritten by a long stop match,
                 * an earlier complete 4-token IndexPool group boundary needs zero carry rows. */
                const size_t aligned_pos = target_pos & ~static_cast<size_t>(3u);
                if (aligned_pos < target_pos && aligned_pos > 0u) {
                    (void)try_rewind(aligned_pos);
                }
            }
        }
    }

    if (decode_failed) {
        if (strcmp(fail_code, "decode_failed") != 0 && strcmp(fail_code, "sample_failed") != 0) {
            reset_gpu_slot(st, slot_idx);
        }
        const char *emsg = err[0] ? err : "decode failed";
        if (req.stream) {
            if (client_ok) send_sse_error_and_done(cfd, "server_error", fail_code, emsg);
        } else {
            send_http_error(cfd, 500, "Internal Server Error", "server_error", fail_code, emsg);
        }
        const double t_end = now_sec();
        const double pf_s  = t_pf_end - t_pf0;
        const double dec_s = t_end - t_pf_end;
        (void)t0;
        fprintf(stderr,
                "[REQ %s] slot=%u stream=%d temp=%.2f effort=%s imgs=%zu(%.0fms) prompt=%zu(cached=%u,new=%u %.2fs %.1f t/s) "
                "gen=%u (%.2fs) ERROR=%s: %s\n",
                comp_id, slot_idx, req.stream ? 1 : 0, req.temperature, effort,
                raw_images.size(), vis_ms,
                prompt_tb.count, cached_prefix, new_prompt, pf_s,
                pf_s > 1e-6 ? static_cast<double>(new_prompt) / pf_s : 0.0,
                gen_tokens, dec_s, fail_code, emsg);
        hy41_stream_parser_free(&sp);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }

    if (req.stream && client_ok) {
        char *frame = nullptr; size_t fsz = 0u;
        if (!ergo_openai_build_sse_chunk(comp_id, created, model_name, st.fingerprint,
                                         false, nullptr, 0u, nullptr, 0u, sp.finish_reason,
                                         true, static_cast<uint32_t>(prompt_tb.count), cached_prefix, gen_tokens,
                                         &frame, &fsz, err, sizeof err)) {
            reset_gpu_slot(st, slot_idx);
            const char *emsg = err[0] ? err : "failed to build final SSE chunk";
            send_sse_error_and_done(cfd, "server_error", "serialize_failed", emsg);
            const double t_end = now_sec();
            const double pf_s  = t_pf_end - t_pf0;
            const double dec_s = t_end - t_pf_end;
            (void)t0;
            fprintf(stderr,
                    "[REQ %s] slot=%u stream=1 temp=%.2f effort=%s imgs=%zu(%.0fms) prompt=%zu(cached=%u,new=%u %.2fs %.1f t/s) "
                    "gen=%u (%.2fs) ERROR=serialize_failed: %s\n",
                    comp_id, slot_idx, req.temperature, effort,
                    raw_images.size(), vis_ms,
                    prompt_tb.count, cached_prefix, new_prompt, pf_s,
                    pf_s > 1e-6 ? static_cast<double>(new_prompt) / pf_s : 0.0,
                    gen_tokens, dec_s, emsg);
            hy41_stream_parser_free(&sp);
            ergo_token_buffer_free(&prompt_tb);
            ergo_openai_request_free(&req);
            return;
        } else {
            (void)send_all(cfd, frame, fsz);
            free(frame);
            const char *done_ev = "data: [DONE]\n\n";
            (void)send_all(cfd, done_ev, strlen(done_ev));
        }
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
    const double pf_s  = t_pf_end - t_pf0;
    const double dec_s = t_end - t_pf_end;
    (void)t0;
    fprintf(stderr,
            "[REQ %s] slot=%u stream=%d temp=%.2f effort=%s imgs=%zu(%.0fms) prompt=%zu(cached=%u,new=%u %.2fs %.1f t/s) "
            "gen=%u (%.2fs, %.2f t/s%s%.2f/step, engram_io=%.2fms/t) finish=%s\n",
            comp_id, slot_idx, req.stream ? 1 : 0, req.temperature, effort,
            raw_images.size(), vis_ms,
            prompt_tb.count, cached_prefix, new_prompt, pf_s,
            pf_s > 1e-6 ? static_cast<double>(new_prompt) / pf_s : 0.0,
            gen_tokens, dec_s,
            (gen_tokens > 1u && dec_s > 1e-6) ? static_cast<double>(gen_tokens - 1u) / dec_s : 0.0,
            dfly_steps ? ", dfly=" : ", step=",
            dfly_steps ? (static_cast<double>(dfly_emitted_tot) / dfly_steps) : 1.0,
            (gen_tokens > 1u) ? (dec_io_ms / static_cast<double>(gen_tokens - 1u)) : 0.0,
            sp.finish_reason);

    hy41_stream_parser_free(&sp);
    ergo_token_buffer_free(&prompt_tb);
    ergo_openai_request_free(&req);
}

#ifndef HY41_SERVER_TESTING
static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s --bundle <dir> [options]\n"
            "  --bundle <dir>       Moonshine HY41 bundle directory\n"
            "  --engram <path>      Optional explicit path to engram.hy41\n"
            "  --host <ip>          Bind IP (default 0.0.0.0)\n"
            "  --port <port>        Listen port (default 8141)\n"
            "  --model-id <name>    Advertised OpenAI model ID (default hy4.1-flash-int4)\n"
            "  --max-ctx <N>            Maximum request context (default 131072)\n"
            "  --kv-secondary-ctx <N>   Context for slots 1..N-1 (default same as --max-ctx)\n"
            "  --kv-slots <1..8>        Resident GPU KV cache slots (default 4)\n"
            "  --kv-park-slots <0..32>  Additional logical parked sessions in RAM/NVMe (default 0, or 4 if --kv-park-dir)\n"
            "  --kv-park-dir <dir>      Directory for delta-append NVMe KV spillover (optional; omit for RAM-only park)\n"
            "  --kv-park-ram-mib <N>    Host-RAM budget for parked KV slots before NVMe spill (default 4096 MiB)\n"
            "  --kv-park-min-tokens <N> Minimum tokens eligible for NVMe spill (default 2048; shorter chats never touch SSD)\n"
            "  --kv-park-max-disk-gib N Hard cap on parked NVMe footprint in GiB (default 48)\n"
            "  --kv-park-max-write-gib N Optional lifetime NVMe write circuit breaker in GiB (default 0 = off)\n"
            "  --chunk <N>              Prefill chunk size (default 512)\n"
            "  --expert-cache-gib N BF16 expert GPU cache budget in GiB (0 = auto)\n"
            "  --exact-attn         Use exact F32 prefill attention instead of FP16-WMMA FlashMLA\n"
            "  --fast-attn          Use FP16-WMMA FlashMLA prefill attention (default)\n"
            "  --max-tokens <N>     Default max_tokens (default 4096)\n"
            "  --no-engram          Disable SSD Engram\n"
            "  --engram-bf16-eps    Use bf16_eps for Engram Q/K RMSNorm\n"
            "  --engram-buffered    Use buffered pread instead of O_DIRECT + io_uring\n"
            "  --no-dfly            Disable DFly2.1 speculative decoding\n"
            "  --dfly-k <1..7>      DFly2.1 draft tokens per step (default 7)\n"
            "  --dfly-conf <f>      DFly2.1 confidence early-trim threshold (default 0.50)\n"
            "  --no-vision          Disable SigLIP2 vision encoder\n"
            "  --vision-on-demand   Load vision.hy41 per image request (0 B idle GPU RAM)\n",
            prog);
}
#endif

} /* namespace */

#ifndef HY41_SERVER_TESTING
int main(int argc, char **argv)
{
    hy41_worker_config cfg;
    hy41_worker_config_init(&cfg);
    cfg.max_context = 131072u;
    cfg.kv_slots    = 4u;
    cfg.chunk_size  = 512u;
    cfg.verbose     = true;

    const char *host     = "0.0.0.0";
    uint16_t    port     = 8141u;
    const char *model_id = nullptr;
    uint32_t    def_max  = 4096u;
    uint32_t    dfly_k   = 7u;
    float       dfly_conf = 0.50f;
    bool        no_vision = false;
    bool        vision_on_demand = false;
    uint32_t    kv_park_slots = 0u;
    bool        kv_park_slots_set = false;
    const char *kv_park_dir = nullptr;
    uint32_t    kv_park_ram_mib = 4096u;
    uint32_t    kv_park_min_tokens = 2048u;
    uint32_t    kv_park_max_disk_gib = 48u;
    uint32_t    kv_park_max_write_gib = 0u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bundle") == 0 && i + 1 < argc)                 cfg.bundle_dir = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)            cfg.engram_path_override = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)              host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)              port = static_cast<uint16_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc)          model_id = argv[++i];
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc)           cfg.max_context = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--kv-slots") == 0 && i + 1 < argc)          cfg.kv_slots = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--kv-secondary-ctx") == 0 && i + 1 < argc) {
            char *end = nullptr;
            const unsigned long value = strtoul(argv[++i], &end, 10);
            if (*end || value == 0ul || value > HY41_MAX_CONTEXT) { print_usage(argv[0]); return 2; }
            cfg.secondary_context = static_cast<uint32_t>(value);
        }
        else if (strcmp(argv[i], "--kv-park-slots") == 0 && i + 1 < argc)     { kv_park_slots = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10)); kv_park_slots_set = true; }
        else if (strcmp(argv[i], "--kv-park-dir") == 0 && i + 1 < argc)       kv_park_dir = argv[++i];
        else if (strcmp(argv[i], "--kv-park-ram-mib") == 0 && i + 1 < argc)   kv_park_ram_mib = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--kv-park-min-tokens") == 0 && i + 1 < argc) kv_park_min_tokens = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--kv-park-max-disk-gib") == 0 && i + 1 < argc) kv_park_max_disk_gib = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--kv-park-max-write-gib") == 0 && i + 1 < argc) kv_park_max_write_gib = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc)             cfg.chunk_size = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--expert-cache-gib") == 0 && i + 1 < argc) cfg.expert_cache_gib = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--exact-attn") == 0)                  cfg.fast_prefill_attn = false;
        else if (strcmp(argv[i], "--fast-attn") == 0)                   cfg.fast_prefill_attn = true;
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc)  def_max = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--no-engram") == 0)                   cfg.disable_engram = true;
        else if (strcmp(argv[i], "--engram-bf16-eps") == 0)             cfg.engram_bf16_eps = true;
        else if (strcmp(argv[i], "--engram-buffered") == 0)             cfg.engram_direct_io = false;
        else if (strcmp(argv[i], "--no-dfly") == 0)                     cfg.disable_dfly = true;
        else if (strcmp(argv[i], "--dfly-k") == 0 && i + 1 < argc)      dfly_k = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--dfly-conf") == 0 && i + 1 < argc)   dfly_conf = static_cast<float>(atof(argv[++i]));
        else if (strcmp(argv[i], "--no-vision") == 0)                   no_vision = true;
        else if (strcmp(argv[i], "--vision-on-demand") == 0)            vision_on_demand = true;
        else { print_usage(argv[0]); return 2; }
    }
    if (!cfg.bundle_dir) { print_usage(argv[0]); return 2; }
    if (cfg.secondary_context && (cfg.kv_slots < 2u || cfg.kv_slots > 8u ||
        cfg.secondary_context > cfg.max_context || cfg.max_context > HY41_MAX_CONTEXT)) {
        fprintf(stderr, "--kv-secondary-ctx requires 2..8 slots and a value at most --max-ctx\n");
        return 2;
    }
    if (dfly_k < 1u) dfly_k = 1u;
    if (dfly_k > HY41_DFLY_LC_NUM_SLOTS) dfly_k = HY41_DFLY_LC_NUM_SLOTS;
    if (!kv_park_slots_set && kv_park_dir && kv_park_dir[0]) kv_park_slots = 4u;
    if (kv_park_slots > 32u) kv_park_slots = 32u;

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);

    char err[256];
    if (kv_park_dir && kv_park_dir[0]) {
        if (!sweep_orphan_park_files(kv_park_dir, err, sizeof err)) {
            fprintf(stderr, "hy41_server: kv park dir init failed: %s\n", err);
            return 1;
        }
    }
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

    hy41_vision *vision = nullptr;
    if (!no_vision) {
        char vis_path[1024];
        snprintf(vis_path, sizeof vis_path, "%s/vision.hy41", cfg.bundle_dir);
        if (file_exists(vis_path)) {
            if (!hy41_vision_create(&vision, vis_path, vision_on_demand, err, sizeof err)) {
                fprintf(stderr, "hy41_server: vision load failed: %s\n", err);
                hy41_worker_destroy(worker);
                hy41_tokenizer_destroy(tok);
                return 1;
            }
            fprintf(stderr, "[hy41_server] loaded SigLIP2 vision (%s)\n",
                    vision_on_demand ? "on-demand, 0 B idle VRAM" : "resident 0.87 GiB");
        }
    }

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "socket: %s\n", strerror(errno));
        hy41_vision_destroy(vision);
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
        hy41_vision_destroy(vision);
        hy41_worker_destroy(worker);
        hy41_tokenizer_destroy(tok);
        return 1;
    }
    if (bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof addr) != 0 || listen(lfd, 16) != 0) {
        fprintf(stderr, "bind/listen %s:%u failed: %s\n", host, port, strerror(errno));
        close(lfd);
        hy41_vision_destroy(vision);
        hy41_worker_destroy(worker);
        hy41_tokenizer_destroy(tok);
        return 1;
    }

    hy41_worker_info winfo;
    hy41_worker_get_info(worker, &winfo);
    if (!model_id) {
        if (winfo.variant == HY41_VARIANT_BF16_NATIVE)      model_id = "hy4.1-flash-bf16";
        else if (winfo.variant == HY41_VARIANT_INT8_G128)   model_id = "hy4.1-flash-int8";
        else                                                model_id = "hy4.1-flash-int4";
    }

    server_state st;
    st.worker             = worker;
    st.vision             = vision;
    st.tok                = tok;
    st.model_id           = model_id;
    st.fingerprint        = (winfo.variant == HY41_VARIANT_BF16_NATIVE)
                                ? (HY41_FINGERPRINT_PREFIX "-bf16")
                                : ((winfo.variant == HY41_VARIANT_INT8_G128)
                                       ? (HY41_FINGERPRINT_PREFIX "-int8")
                                       : (HY41_FINGERPRINT_PREFIX "-int4"));
    st.max_context        = winfo.max_context;
    st.secondary_context  = cfg.secondary_context;
    st.default_max_tokens = def_max;
    st.dfly_k             = dfly_k;
    st.dfly_conf          = dfly_conf;
    st.dfly_active        = winfo.dfly_enabled;
    st.req_counter        = 0u;
    st.lru_clock          = 0u;
    st.slots.resize(winfo.kv_slots);
    st.logits_buf.resize(HY41_VOCAB_SIZE);
    st.kv_park_slots_max       = kv_park_slots;
    if (kv_park_dir && kv_park_dir[0]) st.kv_park_dir = kv_park_dir;
    st.kv_park_ram_budget_bytes = static_cast<uint64_t>(kv_park_ram_mib) * 1024u * 1024u;
    st.kv_park_min_tokens       = kv_park_min_tokens;
    st.kv_park_max_disk_bytes   = static_cast<uint64_t>(kv_park_max_disk_gib) * 1024u * 1024u * 1024u;
    st.kv_park_max_write_bytes  = static_cast<uint64_t>(kv_park_max_write_gib) * 1024u * 1024u * 1024u;

    fprintf(stderr,
            "[hy41_server] listening on http://%s:%u (model=%s, ctx=%u, kv_slots=%u, kv_park=%u[ram=%uMiB,dir=%s,min_tok=%u,disk<=%uGiB,wr<=%uGiB], attn=%s, dfly=%s[k=%u,conf=%.2f], vision=%s)\n",
            host, port, model_id, winfo.max_context, winfo.kv_slots,
            st.kv_park_slots_max, kv_park_ram_mib,
            st.kv_park_dir.empty() ? "ram-only" : st.kv_park_dir.c_str(),
            st.kv_park_min_tokens, kv_park_max_disk_gib, kv_park_max_write_gib,
            winfo.fast_prefill_attn ? "fp16-wmma" : "f32",
            st.dfly_active ? "on" : "off", dfly_k, dfly_conf,
            vision ? (vision_on_demand ? "on-demand" : "resident") : "off");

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
        if (read_http_request(cfd, hreq, 64u * 1024u * 1024u)) {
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
                uint32_t slots_used = 0u;
                for (const auto &s : st.slots) {
                    if (!s.tokens.empty()) ++slots_used;
                }
                uint32_t park_ram_slots = 0u, park_disk_slots = 0u;
                for (const auto &p : st.parked) {
                    if (p.ram_snap) ++park_ram_slots;
                    else if (!p.disk_base.empty()) ++park_disk_slots;
                }
                const uint64_t park_ram_b  = compute_park_ram_bytes(st);
                const uint64_t park_disk_b = compute_park_disk_bytes(st);
                char body[1536];
                int n = snprintf(body, sizeof body,
                                 "{\"status\":\"ok\",\"model\":\"%s\",\"max_context\":%u,"
                                 "\"kv_slots\":%u,\"kv_secondary_ctx\":%u,\"slots_used\":%u,\"active_slot\":%u,\"seq_pos\":%u,"
                                 "\"kv_park_slots_max\":%u,\"kv_park_slots_ram\":%u,\"kv_park_slots_disk\":%u,"
                                 "\"kv_park_ram_bytes\":%" PRIu64 ",\"kv_park_disk_bytes\":%" PRIu64 ","
                                 "\"kv_disk_bytes_written\":%" PRIu64 ",\"kv_disk_bytes_saved\":%" PRIu64 ","
                                 "\"kv_disk_spills\":%" PRIu64 ",\"kv_disk_reloads\":%" PRIu64 ","
                                 "\"kv_disk_skips_short\":%" PRIu64 ",\"kv_disk_write_capped\":%s,"
                                 "\"fast_prefill_attn\":%s,"
                                 "\"dfly\":%s,\"dfly_k\":%u,\"dfly_conf\":%.2f,"
                                 "\"vision\":%s,\"vision_on_demand\":%s,"
                                 "\"engram\":%s,\"engram_direct_io\":%s}\n",
                                 st.model_id, wi.max_context,
                                 wi.kv_slots, st.secondary_context ? st.secondary_context : wi.max_context,
                                 slots_used, wi.active_slot, wi.seq_pos,
                                 st.kv_park_slots_max, park_ram_slots, park_disk_slots,
                                 park_ram_b, park_disk_b,
                                 st.kv_disk_bytes_written, st.kv_disk_bytes_saved,
                                 st.kv_disk_spills, st.kv_disk_reloads,
                                 st.kv_disk_skips_short, st.kv_disk_write_capped ? "true" : "false",
                                 wi.fast_prefill_attn ? "true" : "false",
                                 st.dfly_active ? "true" : "false", st.dfly_k, st.dfly_conf,
                                 st.vision ? "true" : "false",
                                 (st.vision && hy41_vision_is_on_demand(st.vision)) ? "true" : "false",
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
    cleanup_all_parked_files(st);
    close(lfd);
    hy41_vision_destroy(vision);
    hy41_worker_destroy(worker);
    hy41_tokenizer_destroy(tok);
    return 0;
}
#endif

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
};

struct server_state {
    hy41_worker               *worker;
    hy41_vision               *vision;
    hy41_tokenizer            *tok;
    const char                *model_id;
    const char                *fingerprint;
    uint32_t                   max_context;
    uint32_t                   default_max_tokens;
    uint32_t                   dfly_k;
    float                      dfly_conf;
    bool                       dfly_active;
    uint64_t                   req_counter;
    uint64_t                   lru_clock;
    std::vector<kv_slot_entry> slots;
    std::vector<float>         logits_buf;
};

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

static uint32_t select_kv_slot(server_state                &st,
                               const uint32_t              *prompt_ids,
                               size_t                       prompt_len,
                               bool                         has_images,
                               uint32_t                    *out_cached_prefix)
{
    *out_cached_prefix = 0u;
    const uint32_t n_slots = static_cast<uint32_t>(st.slots.size());
    if (!has_images) {
        int best = -1;
        size_t best_len = 0u;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            const kv_slot_entry &e = st.slots[i];
            if (e.has_images || e.tokens.empty() || e.tokens.size() >= prompt_len) continue;
            if (e.tokens.size() > best_len &&
                memcmp(e.tokens.data(), prompt_ids, e.tokens.size() * sizeof(uint32_t)) == 0) {
                best = static_cast<int>(i);
                best_len = e.tokens.size();
            }
        }
        if (best >= 0) {
            *out_cached_prefix = static_cast<uint32_t>(best_len);
            (void)hy41_worker_select_slot(st.worker, static_cast<uint32_t>(best));
            st.slots[best].last_used = ++st.lru_clock;
            return static_cast<uint32_t>(best);
        }
    }

    /* Miss or multimodal request: prefer empty slot, else LRU victim. */
    uint32_t victim = 0u;
    bool found_empty = false;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if (st.slots[i].tokens.empty()) {
            victim = i;
            found_empty = true;
            break;
        }
        if (st.slots[i].last_used < oldest) {
            oldest = st.slots[i].last_used;
            victim = i;
        }
    }
    (void)found_empty;
    (void)hy41_worker_select_slot(st.worker, victim);
    hy41_worker_reset(st.worker);
    st.slots[victim].tokens.clear();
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
    const uint32_t slot_idx = select_kv_slot(st, prompt_tb.ids, prompt_tb.count, has_images, &cached_prefix);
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
        hy41_worker_reset(st.worker);
        slot.tokens.clear();
        slot.has_images = false;
        return;
    }
    if (!greedy && !sample_next_token(st.logits_buf, HY41_VOCAB_SIZE, req, &rng_state, &next_id, err, sizeof err)) {
        hy41_worker_reset(st.worker);
        slot.tokens.clear();
        slot.has_images = false;
        send_http_error(cfd, 500, "Internal Server Error", "server_error", "sample_failed", err);
        hy41_stream_parser_free(&sp);
        ergo_token_buffer_free(&prompt_tb);
        ergo_openai_request_free(&req);
        return;
    }
    slot.tokens.assign(prompt_tb.ids, prompt_tb.ids + prompt_tb.count);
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

        while (keep_going) {
            /* Cap drafts to the remaining output budget so KV never commits tokens past max_gen. */
            const uint32_t rem = (max_gen > gen_tokens) ? (max_gen - gen_tokens) : 0u;
            dp.max_draft = (rem < st.dfly_k) ? rem : st.dfly_k;

            const uint32_t bonus_fed = next_id;
            hy41_spec_step_result sr;
            if (!hy41_worker_spec_decode_step(st.worker, bonus_fed, &dp, &sr, err, sizeof err) ||
                sr.emitted_count == 0u) {
                if (!err[0]) snprintf(err, sizeof err, "speculative decode returned no tokens");
                hy41_worker_reset(st.worker);
                slot.tokens.clear();
                slot.has_images = false;
                decode_failed = true;
                fail_code = "decode_failed";
                break;
            }
            /* Record the exact 1 + accepted_count tokens committed into KV cache! */
            slot.tokens.push_back(bonus_fed);
            for (uint32_t j = 0u; j < sr.accepted_count; ++j) {
                slot.tokens.push_back(sr.out_tokens[j]);
            }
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
                hy41_worker_reset(st.worker);
                slot.tokens.clear();
                slot.has_images = false;
                decode_failed = true;
                fail_code = "decode_failed";
                break;
            }
            slot.tokens.push_back(fed_id);
            dec_io_ms += dst.engram_io_ms;
            if (!greedy && !sample_next_token(st.logits_buf, HY41_VOCAB_SIZE, req, &rng_state, &next_id, err, sizeof err)) {
                hy41_worker_reset(st.worker);
                slot.tokens.clear();
                slot.has_images = false;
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
            hy41_worker_reset(st.worker);
            slot.tokens.clear();
            slot.has_images = false;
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
            hy41_worker_reset(st.worker);
            slot.tokens.clear();
            slot.has_images = false;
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
            "  --max-ctx <N>        KV cache max context per slot (default 131072)\n"
            "  --kv-slots <1..8>    Multi-slot GPU KV cache slots (default 4)\n"
            "  --chunk <N>          Prefill chunk size (default 512)\n"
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

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bundle") == 0 && i + 1 < argc)           cfg.bundle_dir = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)      cfg.engram_path_override = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc)        host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)        port = static_cast<uint16_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc)    model_id = argv[++i];
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc)     cfg.max_context = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--kv-slots") == 0 && i + 1 < argc)    cfg.kv_slots = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc)       cfg.chunk_size = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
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
    if (dfly_k < 1u) dfly_k = 1u;
    if (dfly_k > HY41_DFLY_LC_NUM_SLOTS) dfly_k = HY41_DFLY_LC_NUM_SLOTS;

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
    st.default_max_tokens = def_max;
    st.dfly_k             = dfly_k;
    st.dfly_conf          = dfly_conf;
    st.dfly_active        = winfo.dfly_enabled;
    st.req_counter        = 0u;
    st.lru_clock          = 0u;
    st.slots.resize(winfo.kv_slots);
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    fprintf(stderr,
            "[hy41_server] listening on http://%s:%u (model=%s, ctx=%u, kv_slots=%u, attn=%s, dfly=%s[k=%u,conf=%.2f], vision=%s)\n",
            host, port, model_id, winfo.max_context, winfo.kv_slots,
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
                char body[768];
                int n = snprintf(body, sizeof body,
                                 "{\"status\":\"ok\",\"model\":\"%s\",\"max_context\":%u,"
                                 "\"kv_slots\":%u,\"slots_used\":%u,\"active_slot\":%u,\"seq_pos\":%u,"
                                 "\"fast_prefill_attn\":%s,"
                                 "\"dfly\":%s,\"dfly_k\":%u,\"dfly_conf\":%.2f,"
                                 "\"vision\":%s,\"vision_on_demand\":%s,"
                                 "\"engram\":%s,\"engram_direct_io\":%s}\n",
                                 st.model_id, wi.max_context,
                                 wi.kv_slots, slots_used, wi.active_slot, wi.seq_pos,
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
    close(lfd);
    hy41_vision_destroy(vision);
    hy41_worker_destroy(worker);
    hy41_tokenizer_destroy(tok);
    return 0;
}
#endif

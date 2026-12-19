#include "ergo_openai.h"
#include "ergo_speculate.h"
#include "ergo_tokenizer.h"
#include "ergo_worker.h"
extern "C" {
#include "k3_server_slot.h"
}

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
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

namespace {

constexpr uint32_t kDefaultPort = 8080u;
constexpr uint32_t kDefaultMaxOutput = 8192u;
constexpr uint32_t kMaxOutputCap = 131072u;
constexpr size_t   kMaxHeaders = 64u * 1024u;
constexpr size_t   kMaxBody = 8u * 1024u * 1024u;
constexpr uint32_t kDefaultPrefixEntries = 8u;
constexpr uint32_t kMinPrefixCheckpointTokens = 64u;
constexpr int      kSocketTimeoutSec = 30;

volatile sig_atomic_t g_stop = 0;
volatile int g_listen_fd = -1;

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
    ergo_worker_config worker;
    const char        *tokenizer_path;
    const char        *host;
    const char        *api_key;
    const char        *prefix_dir;
    uint16_t           port;
    uint32_t           max_output_tokens;
    uint32_t           prefix_entries;
    uint32_t           prompt_lookup_k;
    bool               kv_prefix_reuse;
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

/* Bounded LRU catalog of disk prompt-boundary KV checkpoints. */
struct PrefixEntry {
    uint64_t  hash;
    uint32_t *tokens;
    uint32_t  count;
    uint64_t  last_used;
    char      path[4096];
};

struct PrefixCatalog {
    char         dir[4096];
    PrefixEntry *entries;
    uint32_t     count;
    uint32_t     capacity;
    uint64_t     clock;
};

uint64_t hash_tokens_crc64(const uint32_t *tokens, uint32_t count)
{
    return ergo_crc64_ecma(UINT64_C(0x4552474F50524658), tokens,
                           (size_t)count * sizeof(uint32_t));
}

void prefix_catalog_init(PrefixCatalog *cat, const char *dir, uint32_t cap)
{
    memset(cat, 0, sizeof *cat);
    if (!dir || dir[0] == '\0' || cap == 0u) return;
    snprintf(cat->dir, sizeof cat->dir, "%s", dir);
    (void)mkdir(cat->dir, 0755);
    cat->entries = (PrefixEntry *)calloc(cap, sizeof(PrefixEntry));
    cat->capacity = cat->entries ? cap : 0u;
}

void prefix_catalog_destroy(PrefixCatalog *cat)
{
    if (!cat) return;
    for (uint32_t i = 0u; i < cat->count; i++) {
        free(cat->entries[i].tokens);
    }
    free(cat->entries);
    memset(cat, 0, sizeof *cat);
}

/* Find longest saved prompt-boundary prefix that is a strict prefix (< prompt_len)
 * of `prompt`. Returns index or -1. */
int prefix_catalog_find_best(PrefixCatalog  *cat,
                             const uint32_t *prompt,
                             uint32_t        prompt_len)
{
    int best = -1;
    uint32_t best_len = 0u;
    for (uint32_t i = 0u; i < cat->count; i++) {
        const PrefixEntry *e = &cat->entries[i];
        if (e->count == 0u || e->count >= prompt_len || e->count <= best_len) continue;
        if (memcmp(e->tokens, prompt, (size_t)e->count * sizeof(uint32_t)) == 0) {
            best = (int)i;
            best_len = e->count;
        }
    }
    if (best >= 0) {
        cat->entries[best].last_used = ++cat->clock;
    }
    return best;
}

void prefix_catalog_save(PrefixCatalog     *cat,
                         const ergo_worker *worker,
                         const uint32_t    *tokens,
                         uint32_t           count)
{
    if (!cat || cat->capacity == 0u || count < kMinPrefixCheckpointTokens) return;
    const uint64_t h = hash_tokens_crc64(tokens, count);
    for (uint32_t i = 0u; i < cat->count; i++) {
        if (cat->entries[i].count == count && cat->entries[i].hash == h &&
            memcmp(cat->entries[i].tokens, tokens, (size_t)count * sizeof(uint32_t)) == 0) {
            cat->entries[i].last_used = ++cat->clock;
            return;
        }
    }
    uint32_t slot = 0u;
    if (cat->count < cat->capacity) {
        slot = cat->count++;
    } else {
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0u; i < cat->count; i++) {
            if (cat->entries[i].last_used < oldest) {
                oldest = cat->entries[i].last_used;
                slot = i;
            }
        }
        (void)unlink(cat->entries[slot].path);
        free(cat->entries[slot].tokens);
        memset(&cat->entries[slot], 0, sizeof(PrefixEntry));
    }
    char path[4096];
    snprintf(path, sizeof path, "%s/prefix_%016llx_%u.ergokv",
             cat->dir, (unsigned long long)h, count);
    char err[256];
    if (!ergo_worker_export_kv(worker, path, err, sizeof err)) {
        fprintf(stderr, "[WARN] prefix checkpoint export failed: %s\n", err);
        return;
    }
    uint32_t *copy = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    if (!copy) {
        (void)unlink(path);
        return;
    }
    memcpy(copy, tokens, (size_t)count * sizeof(uint32_t));
    cat->entries[slot].hash = h;
    cat->entries[slot].tokens = copy;
    cat->entries[slot].count = count;
    cat->entries[slot].last_used = ++cat->clock;
    snprintf(cat->entries[slot].path, sizeof cat->entries[slot].path, "%s", path);
}

struct ServerState {
    pthread_mutex_t      mu;
    pthread_cond_t       cv;
    ServerConfig         cfg;
    ergo_tokenizer      *tok;
    ergo_worker         *worker;
    k3_server_slot_state slot;
    bool                 ready;
    bool                 quarantined;
    bool                 has_pending;
    int                  pending_fd;
    HttpRequest          pending_req;
    char                 system_fingerprint[128];

    /* Live KV token mirror for exact in-RAM prefix reuse. */
    uint32_t            *live_tokens;
    uint32_t             live_count;
    uint32_t             live_cap;
    PrefixCatalog        prefix_cat;

    /* Telemetry. */
    uint64_t             requests_served;
    uint64_t             prefix_ram_hits;
    uint64_t             prefix_disk_hits;
    uint64_t             completion_seq;
};

bool write_all_fd(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0u) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= (size_t)n;
    }
    return true;
}

bool client_disconnected(int fd)
{
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDHUP;
    pfd.revents = 0;
    const int r = poll(&pfd, 1, 0);
    if (r < 0) return true;
    if (r == 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP)) return true;
    char peek = 0;
    if (pfd.revents & POLLIN) {
        const ssize_t n = recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
}

void send_http_json(int fd, int status, const char *status_text,
                    const char *json, size_t len)
{
    char hdr[512];
    const int n = snprintf(
        hdr, sizeof hdr,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "\r\n",
        status, status_text, len);
    if (n > 0) {
        (void)write_all_fd(fd, hdr, (size_t)n);
        if (json && len > 0u) (void)write_all_fd(fd, json, len);
    }
}

void send_http_error(int fd, int status, const char *status_text,
                     const char *type, const char *code, const char *msg)
{
    char *json = NULL;
    size_t len = 0u;
    if (ergo_openai_build_error_json(type, code, msg, &json, &len)) {
        send_http_json(fd, status, status_text, json, len);
        free(json);
    }
}

bool send_sse_headers(int fd)
{
    static const char kHdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n"
        "\r\n";
    return write_all_fd(fd, kHdr, sizeof(kHdr) - 1u);
}

bool read_http_request(int fd, HttpRequest *req, int *out_err_status)
{
    memset(req, 0, sizeof *req);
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

    /* Request line: METHOD PATH HTTP/1.x */
    char *line_end = strstr(buf, "\r\n");
    if (!line_end) { free(buf); return false; }
    *line_end = '\0';
    char ver[32];
    if (sscanf(buf, "%15s %2047s %31s", req->method, req->path, ver) != 3) {
        free(buf);
        return false;
    }
    /* Strip query string from path. */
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

void handle_health(int fd, ServerState *st)
{
    ergo_memory_stats mem;
    ergo_worker_get_memory_stats(st->worker, &mem);
    ergo_worker_stats ws;
    ergo_worker_get_stats(st->worker, &ws);

    pthread_mutex_lock(&st->mu);
    const bool ready = st->ready && !st->quarantined;
    const char *phase = st->quarantined ? "quarantined"
                                        : k3_server_slot_phase_name(st->slot.phase);
    const bool inflight = k3_server_slot_busy(&st->slot);
    const uint64_t reqs = st->requests_served;
    const uint64_t pr_ram = st->prefix_ram_hits;
    const uint64_t pr_disk = st->prefix_disk_hits;
    pthread_mutex_unlock(&st->mu);

    char body[2048];
    const int n = snprintf(
        body, sizeof body,
        "{"
        "\"ready\":%s,"
        "\"phase\":\"%s\","
        "\"inflight\":%s,"
        "\"model\":\"%s\","
        "\"active_layers\":%u,"
        "\"context\":%llu,"
        "\"cache_slots\":%u,"
        "\"prefill_chunk\":%u,"
        "\"mzg2\":%s,"
        "\"bundle\":%s,"
        "\"exact_prefill\":%s,"
        "\"blas_prefill\":%s,"
        "\"kv_prefix_reuse\":%s,"
        "\"kv_committed_len\":%llu,"
        "\"requests_served\":%llu,"
        "\"prefix_ram_hits\":%llu,"
        "\"prefix_disk_hits\":%llu,"
        "\"cache_hits\":%llu,"
        "\"cache_misses\":%llu,"
        "\"vm_rss_gib\":%.3f,"
        "\"vm_swap_mib\":%.3f,"
        "\"mem_available_gib\":%.3f"
        "}",
        ready ? "true" : "false",
        phase,
        inflight ? "true" : "false",
        ERGO_OPENAI_MODEL_ID,
        ergo_worker_active_layers(st->worker),
        (unsigned long long)ergo_worker_max_context(st->worker),
        (unsigned)st->cfg.worker.cache_slots,
        (unsigned)st->cfg.worker.chunk_tokens,
        ergo_worker_using_mzg2(st->worker) ? "true" : "false",
        ergo_worker_using_bundle(st->worker) ? "true" : "false",
        st->cfg.worker.exact_mxfp4_prefill ? "true" : "false",
        st->cfg.worker.use_blas_prefill ? "true" : "false",
        st->cfg.kv_prefix_reuse ? "true" : "false",
        (unsigned long long)ergo_worker_committed_len(st->worker),
        (unsigned long long)reqs,
        (unsigned long long)pr_ram,
        (unsigned long long)pr_disk,
        (unsigned long long)ws.cache_hits,
        (unsigned long long)ws.cache_misses,
        (double)mem.vm_rss_bytes / (1024.0 * 1024.0 * 1024.0),
        (double)mem.vm_swap_bytes / (1024.0 * 1024.0),
        (double)mem.mem_available_bytes / (1024.0 * 1024.0 * 1024.0));
    send_http_json(fd, 200, "OK", body, n > 0 ? (size_t)n : 0u);
}

void handle_models(int fd)
{
    static const char kModels[] =
        "{\"object\":\"list\",\"data\":[{\"id\":\"Amazon-FMR/Ergo\","
        "\"object\":\"model\",\"owned_by\":\"Amazon-FMR\"}]}";
    send_http_json(fd, 200, "OK", kModels, sizeof(kModels) - 1u);
}

void live_tokens_ensure(ServerState *st, uint32_t need)
{
    if (need <= st->live_cap) return;
    uint32_t nc = st->live_cap ? st->live_cap * 2u : 4096u;
    while (nc < need) nc *= 2u;
    uint32_t *p = (uint32_t *)realloc(st->live_tokens, (size_t)nc * sizeof(uint32_t));
    if (p) {
        st->live_tokens = p;
        st->live_cap = nc;
    }
}

bool match_stop_seq(const char *buf, size_t len, const ergo_openai_request *req,
                    size_t *out_trim_len)
{
    for (size_t i = 0u; i < req->stop_count; i++) {
        const size_t sl = strlen(req->stop_seqs[i]);
        if (sl > 0u && len >= sl && memcmp(buf + len - sl, req->stop_seqs[i], sl) == 0) {
            *out_trim_len = len - sl;
            return true;
        }
    }
    return false;
}

void execute_chat_request(ServerState *st, int fd, const HttpRequest *http_req)
{
    char err[512];
    ergo_openai_request req;
    if (!ergo_openai_parse_request(http_req->body, http_req->body_size,
                                   st->cfg.max_output_tokens, kMaxOutputCap,
                                   &req, err, sizeof err)) {
        send_http_error(fd, 400, "Bad Request", "invalid_request_error", "bad_request", err);
        return;
    }

    ergo_chat_options copts;
    memset(&copts, 0, sizeof copts);
    copts.tools_json = req.tools_json;
    copts.add_generation_prompt = true;
    copts.enable_thinking = req.enable_thinking;

    ergo_token_buffer prompt;
    memset(&prompt, 0, sizeof prompt);
    if (!ergo_chat_render(st->tok, req.messages, req.message_count, &copts,
                          &prompt, err, sizeof err)) {
        ergo_openai_request_free(&req);
        send_http_error(fd, 400, "Bad Request", "invalid_request_error", "chat_render", err);
        return;
    }

    const uint64_t max_ctx = ergo_worker_max_context(st->worker);
    if (prompt.count == 0u || prompt.count >= max_ctx) {
        ergo_token_buffer_free(&prompt);
        ergo_openai_request_free(&req);
        send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                        "context_length_exceeded",
                        "prompt length exceeds configured context window");
        return;
    }
    uint32_t max_gen = req.max_tokens;
    if (prompt.count + max_gen > max_ctx) {
        max_gen = (uint32_t)(max_ctx - prompt.count);
    }

    const time_t created = time(NULL);
    char comp_id[64];
    snprintf(comp_id, sizeof comp_id, "chatcmpl-ergo-%llu",
             (unsigned long long)(++st->completion_seq));
    const char *model_name = req.model ? req.model : ERGO_OPENAI_MODEL_ID;

    bool sse_started = false;
    if (req.stream) {
        if (!send_sse_headers(fd)) {
            ergo_token_buffer_free(&prompt);
            ergo_openai_request_free(&req);
            return;
        }
        sse_started = true;
        char *f = NULL; size_t fl = 0u;
        if (ergo_openai_build_sse_chunk(comp_id, created, model_name,
                                        st->system_fingerprint, true,
                                        NULL, 0u, NULL, 0u, NULL, false,
                                        0u, 0u, 0u, &f, &fl, err, sizeof err)) {
            (void)write_all_fd(fd, f, fl);
            free(f);
        }
    }

    /* ---- 1. Exact KV Prefix Reuse (pick longest of SWA-safe in-RAM vs disk checkpoint) ---- */
    uint32_t reused = 0u;
    if (st->cfg.kv_prefix_reuse) {
        uint32_t ram_lcp = 0u;
        const uint32_t max_lcp =
            (uint32_t)((st->live_count < prompt.count - 1u)
                           ? st->live_count
                           : (prompt.count - 1u));
        while (ram_lcp < max_lcp && st->live_tokens[ram_lcp] == prompt.ids[ram_lcp]) {
            ram_lcp++;
        }
        if (ram_lcp > 0u && !ergo_worker_can_truncate(st->worker, ram_lcp)) {
            ram_lcp = 0u;
        }

        int best_disk = -1;
        uint32_t disk_len = 0u;
        if (st->prefix_cat.capacity > 0u) {
            best_disk = prefix_catalog_find_best(
                &st->prefix_cat, prompt.ids, (uint32_t)prompt.count);
            if (best_disk >= 0) {
                disk_len = st->prefix_cat.entries[best_disk].count;
            }
        }

        if (best_disk >= 0 && disk_len > ram_lcp) {
            const PrefixEntry *pe = &st->prefix_cat.entries[best_disk];
            if (ergo_worker_import_kv(st->worker, pe->path, err, sizeof err)) {
                reused = pe->count;
                live_tokens_ensure(st, reused);
                memcpy(st->live_tokens, pe->tokens, (size_t)reused * sizeof(uint32_t));
                st->live_count = reused;
                pthread_mutex_lock(&st->mu);
                st->prefix_disk_hits++;
                pthread_mutex_unlock(&st->mu);
            }
        }
        if (reused == 0u && ram_lcp > 0u) {
            if (ergo_worker_truncate(st->worker, ram_lcp, err, sizeof err)) {
                reused = ram_lcp;
                st->live_count = ram_lcp;
                pthread_mutex_lock(&st->mu);
                st->prefix_ram_hits++;
                pthread_mutex_unlock(&st->mu);
            }
        }
    }
    if (reused == 0u) {
        ergo_worker_reset_state(st->worker);
        st->live_count = 0u;
    }

    /* ---- 2. Chunked Prefill with SSE keepalives & cancel check ---- */
    struct timespec t_req0, t_last_ka;
    clock_gettime(CLOCK_MONOTONIC, &t_req0);
    t_last_ka = t_req0;

    uint32_t pos = reused;
    ergo_step_result step_res;
    memset(&step_res, 0, sizeof step_res);
    bool prefill_ok = true;
    bool cancelled = false;
    while (pos < prompt.count) {
        if (g_stop || (sse_started && client_disconnected(fd))) {
            cancelled = true;
            break;
        }
        const uint32_t rem = (uint32_t)prompt.count - pos;
        const uint32_t chunk = (rem > st->cfg.worker.chunk_tokens)
                                   ? st->cfg.worker.chunk_tokens
                                   : rem;
        const bool is_last = (pos + chunk == prompt.count);
        if (!ergo_worker_prefill_tokens(st->worker, prompt.ids + pos, chunk,
                                        is_last, is_last ? &step_res : NULL,
                                        err, sizeof err)) {
            prefill_ok = false;
            break;
        }
        live_tokens_ensure(st, pos + chunk);
        memcpy(st->live_tokens + pos, prompt.ids + pos, (size_t)chunk * sizeof(uint32_t));
        st->live_count = pos + chunk;
        pos += chunk;

        if (sse_started && !is_last) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (elapsed_s(t_last_ka, now) >= 5.0) {
                (void)write_all_fd(fd, ": keepalive\n\n", 13u);
                t_last_ka = now;
            }
        }
    }

    if (cancelled) {
        ergo_token_buffer_free(&prompt);
        ergo_openai_request_free(&req);
        return;
    }
    if (!prefill_ok) {
        pthread_mutex_lock(&st->mu);
        st->quarantined = true;
        pthread_mutex_unlock(&st->mu);
        if (!sse_started) {
            send_http_error(fd, 500, "Internal Server Error", "server_error",
                            "prefill_failed", err);
        }
        ergo_token_buffer_free(&prompt);
        ergo_openai_request_free(&req);
        return;
    }

    /* Publish prompt-boundary disk checkpoint BEFORE assistant generation! */
    if (st->prefix_cat.capacity > 0u && prompt.count >= kMinPrefixCheckpointTokens) {
        prefix_catalog_save(&st->prefix_cat, st->worker, prompt.ids, (uint32_t)prompt.count);
    }

    /* ---- 3. Autoregressive Decode Loop ---- */
    ergo_sample_params sparams;
    sparams.temperature = req.temperature;
    sparams.top_p = req.top_p;
    sparams.top_k = req.top_k;
    sparams.rng_state = req.has_seed ? req.seed : ((uint64_t)created ^ (st->completion_seq * UINT64_C(0x9e3779b97f4a7c15)));

    uint32_t *gen_ids = (uint32_t *)malloc((size_t)max_gen * sizeof(uint32_t));
    uint32_t gen_count = 0u;
    bool in_reasoning = req.enable_thinking;
    bool in_tool = false;
    char *tool_buf = NULL;
    size_t tool_len = 0u, tool_cap = 0u;
    size_t tool_idx = 0u;

    char *content_acc = (char *)malloc(4096u);
    size_t content_len = 0u, content_cap = 4096u;
    if (content_acc) content_acc[0] = '\0';

    const char *finish_reason = "length";
    bool decode_ok = true;
    uint32_t spec_queue[ERGO_SPEC_MAX_BATCH];
    uint32_t spec_q_pos = 0u, spec_q_len = 0u;
    ergo_spec_config spec_cfg;
    ergo_spec_config_init(&spec_cfg);
    spec_cfg.max_draft = st->cfg.prompt_lookup_k;

    for (uint32_t step = 0u; step < max_gen; step++) {
        if (g_stop || (sse_started && client_disconnected(fd))) {
            cancelled = true;
            break;
        }
        uint32_t next_id = 0u;
        float next_logit = 0.0f;
        if (spec_q_pos < spec_q_len) {
            next_id = spec_queue[spec_q_pos++];
        } else {
            if (!ergo_worker_sample_last_logits(st->worker, &sparams, &next_id,
                                                &next_logit, err, sizeof err)) {
                decode_ok = false;
                break;
            }
        }
        gen_ids[gen_count++] = next_id;

        if (next_id == ERGO_TOKEN_EOS || next_id == ERGO_TOKEN_CTRL100) {
            finish_reason = (tool_idx > 0u) ? "tool_calls" : "stop";
            break;
        }

        if (next_id == ERGO_TOKEN_CTRL2 && in_reasoning) {
            in_reasoning = false;
        } else if (next_id == ERGO_TOKEN_CTRL3 && !in_tool) {
            in_tool = true;
            tool_len = 0u;
        } else if (next_id == ERGO_TOKEN_CTRL4 && in_tool) {
            in_tool = false;
            if (tool_buf) {
                tool_buf[tool_len] = '\0';
                if (sse_started) {
                    char *f = NULL; size_t fl = 0u;
                    if (ergo_openai_build_sse_tool_call_chunk(
                            comp_id, created, model_name, st->system_fingerprint,
                            tool_idx, tool_buf, &f, &fl, err, sizeof err)) {
                        (void)write_all_fd(fd, f, fl);
                        free(f);
                    }
                }
                tool_idx++;
            }
        } else {
            const uint8_t *piece = NULL;
            size_t psz = 0u;
            bool is_sp = false;
            if (ergo_tokenizer_piece(st->tok, next_id, &piece, &psz, &is_sp) &&
                !is_sp && psz > 0u) {
                if (in_tool) {
                    if (tool_len + psz + 1u > tool_cap) {
                        size_t nc = tool_cap ? tool_cap * 2u : 1024u;
                        while (nc < tool_len + psz + 1u) nc *= 2u;
                        char *nb = (char *)realloc(tool_buf, nc);
                        if (nb) { tool_buf = nb; tool_cap = nc; }
                    }
                    if (tool_buf && tool_len + psz + 1u <= tool_cap) {
                        memcpy(tool_buf + tool_len, piece, psz);
                        tool_len += psz;
                    }
                } else if (in_reasoning) {
                    if (sse_started) {
                        char *f = NULL; size_t fl = 0u;
                        if (ergo_openai_build_sse_chunk(
                                comp_id, created, model_name, st->system_fingerprint,
                                false, (const char *)piece, psz, NULL, 0u, NULL,
                                false, 0u, 0u, 0u, &f, &fl, err, sizeof err)) {
                            (void)write_all_fd(fd, f, fl);
                            free(f);
                        }
                    }
                } else {
                    if (content_acc) {
                        if (content_len + psz + 1u > content_cap) {
                            size_t nc = content_cap * 2u;
                            while (nc < content_len + psz + 1u) nc *= 2u;
                            char *nb = (char *)realloc(content_acc, nc);
                            if (nb) { content_acc = nb; content_cap = nc; }
                        }
                        if (content_len + psz + 1u <= content_cap) {
                            memcpy(content_acc + content_len, piece, psz);
                            content_len += psz;
                            content_acc[content_len] = '\0';
                        }
                    }
                    size_t trimmed = content_len;
                    if (req.stop_count > 0u && content_acc &&
                        match_stop_seq(content_acc, content_len, &req, &trimmed)) {
                        content_len = trimmed;
                        content_acc[content_len] = '\0';
                        finish_reason = "stop";
                        break;
                    }
                    if (sse_started) {
                        char *f = NULL; size_t fl = 0u;
                        if (ergo_openai_build_sse_chunk(
                                comp_id, created, model_name, st->system_fingerprint,
                                false, NULL, 0u, (const char *)piece, psz, NULL,
                                false, 0u, 0u, 0u, &f, &fl, err, sizeof err)) {
                            (void)write_all_fd(fd, f, fl);
                            free(f);
                        }
                    }
                }
            }
        }

        if (step + 1u < max_gen && spec_q_pos >= spec_q_len) {
            spec_q_pos = 0u;
            spec_q_len = 0u;
            uint32_t draft[ERGO_SPEC_MAX_DRAFT];
            uint32_t dlen = 0u;
            if (spec_cfg.max_draft > 0u) {
                const uint32_t rem = max_gen - (step + 1u);
                if (rem > 1u) {
                    ergo_spec_config sc = spec_cfg;
                    if (sc.max_draft >= rem) sc.max_draft = rem - 1u;
                    live_tokens_ensure(st, st->live_count + 1u);
                    st->live_tokens[st->live_count] = next_id;
                    dlen = ergo_prompt_lookup_draft(st->live_tokens, (uint32_t)(st->live_count + 1u),
                                                    &sc, draft);
                }
            }
            if (dlen > 0u) {
                uint32_t batch[ERGO_SPEC_MAX_BATCH];
                uint32_t acc_n = 0u;
                batch[0] = next_id;
                memcpy(batch + 1u, draft, (size_t)dlen * sizeof(uint32_t));
                if (!ergo_worker_verify_draft(st->worker, batch, 1u + dlen, &sparams,
                                              spec_queue, &spec_q_len, &acc_n,
                                              err, sizeof err)) {
                    decode_ok = false;
                    break;
                }
                /* verify_draft committed batch[0..spec_q_len-1] into KV. */
                live_tokens_ensure(st, st->live_count + spec_q_len);
                memcpy(st->live_tokens + st->live_count, batch,
                       (size_t)spec_q_len * sizeof(uint32_t));
                st->live_count += spec_q_len;
            } else {
                if (!ergo_worker_decode_token(st->worker, next_id, true, &step_res,
                                              err, sizeof err)) {
                    decode_ok = false;
                    break;
                }
                live_tokens_ensure(st, st->live_count + 1u);
                st->live_tokens[st->live_count++] = next_id;
            }
        }
    }

    if (!decode_ok) {
        pthread_mutex_lock(&st->mu);
        st->quarantined = true;
        pthread_mutex_unlock(&st->mu);
        if (!sse_started) {
            send_http_error(fd, 500, "Internal Server Error", "server_error",
                            "decode_failed", err);
        }
    } else if (!cancelled) {
        if (sse_started) {
            char *f = NULL; size_t fl = 0u;
            if (ergo_openai_build_sse_chunk(
                    comp_id, created, model_name, st->system_fingerprint,
                    false, NULL, 0u, NULL, 0u, finish_reason, true,
                    (uint32_t)prompt.count, reused, gen_count,
                    &f, &fl, err, sizeof err)) {
                (void)write_all_fd(fd, f, fl);
                free(f);
            }
            (void)write_all_fd(fd, "data: [DONE]\n\n", 14u);
        } else {
            ergo_parsed_response parsed;
            memset(&parsed, 0, sizeof parsed);
            const bool pok = ergo_response_parse(st->tok, gen_ids, gen_count,
                                                 req.enable_thinking, &parsed,
                                                 err, sizeof err);
            ergo_openai_completion comp;
            memset(&comp, 0, sizeof comp);
            comp.completion_id = comp_id;
            comp.created = created;
            comp.model = model_name;
            comp.system_fingerprint = st->system_fingerprint;
            comp.prompt_tokens = (uint32_t)prompt.count;
            comp.cached_tokens = reused;
            comp.completion_tokens = gen_count;
            if (pok) {
                comp.reasoning = parsed.reasoning;
                comp.reasoning_size = parsed.reasoning_size;
                comp.content = (req.stop_count > 0u && content_acc) ? content_acc : parsed.content;
                comp.content_size = (req.stop_count > 0u && content_acc) ? content_len : parsed.content_size;
                comp.tool_call_jsons = (const char *const *)parsed.tool_call_jsons;
                comp.tool_call_count = parsed.tool_call_count;
                comp.finish_reason =
                    (parsed.tool_call_count > 0u) ? "tool_calls" : finish_reason;
            } else {
                comp.content = content_acc ? content_acc : "";
                comp.content_size = content_len;
                comp.finish_reason = finish_reason;
            }
            char *resp_json = NULL;
            size_t resp_len = 0u;
            if (ergo_openai_build_completion_json(&comp, &resp_json, &resp_len,
                                                  err, sizeof err)) {
                send_http_json(fd, 200, "OK", resp_json, resp_len);
                free(resp_json);
            } else {
                send_http_error(fd, 500, "Internal Server Error", "server_error",
                                "serialize_failed", err);
            }
            if (pok) ergo_parsed_response_free(&parsed);
        }
        pthread_mutex_lock(&st->mu);
        st->requests_served++;
        pthread_mutex_unlock(&st->mu);
    }

    free(tool_buf);
    free(content_acc);
    free(gen_ids);
    ergo_token_buffer_free(&prompt);
    ergo_openai_request_free(&req);
}

void *control_thread_main(void *arg)
{
    ServerState *st = (ServerState *)arg;
    while (!g_stop) {
        struct sockaddr_storage addr;
        socklen_t alen = sizeof addr;
        int cfd = accept(g_listen_fd, (struct sockaddr *)&addr, &alen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (g_stop) break;
            continue;
        }
        struct timeval tv;
        tv.tv_sec = kSocketTimeoutSec;
        tv.tv_usec = 0;
        (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

        HttpRequest req;
        int err_status = 400;
        if (!read_http_request(cfd, &req, &err_status)) {
            send_http_error(cfd, err_status,
                            err_status == 413 ? "Payload Too Large" : "Bad Request",
                            "invalid_request_error", "http_parse",
                            "malformed or oversized HTTP request");
            close(cfd);
            continue;
        }

        if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/health") == 0) {
            handle_health(cfd, st);
            http_request_free(&req);
            close(cfd);
            continue;
        }
        if (!check_auth(&st->cfg, &req)) {
            send_http_error(cfd, 401, "Unauthorized", "authentication_error",
                            "invalid_api_key", "missing or invalid Bearer token");
            http_request_free(&req);
            close(cfd);
            continue;
        }
        if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/v1/models") == 0) {
            handle_models(cfd);
            http_request_free(&req);
            close(cfd);
            continue;
        }
        if (strcmp(req.path, "/v1/chat/completions") != 0) {
            send_http_error(cfd, 404, "Not Found", "invalid_request_error",
                            "not_found", "unknown endpoint");
            http_request_free(&req);
            close(cfd);
            continue;
        }
        if (strcmp(req.method, "POST") != 0) {
            send_http_error(cfd, 405, "Method Not Allowed", "invalid_request_error",
                            "method_not_allowed", "use POST for /v1/chat/completions");
            http_request_free(&req);
            close(cfd);
            continue;
        }

        pthread_mutex_lock(&st->mu);
        if (st->quarantined || !st->ready) {
            pthread_mutex_unlock(&st->mu);
            send_http_error(cfd, 503, "Service Unavailable", "server_error",
                            "worker_unavailable", "worker is not ready or quarantined");
            http_request_free(&req);
            close(cfd);
            continue;
        }
        const k3_server_slot_admission adm = k3_server_slot_admit(&st->slot);
        if (adm != K3_SERVER_SLOT_ADMIT_DIRECT) {
            pthread_mutex_unlock(&st->mu);
            send_http_error(cfd, 503, "Service Unavailable", "server_error",
                            "slot_busy", "single execution slot is busy");
            http_request_free(&req);
            close(cfd);
            continue;
        }
        st->pending_fd = cfd;
        st->pending_req = req;
        st->has_pending = true;
        pthread_cond_signal(&st->cv);
        pthread_mutex_unlock(&st->mu);
    }

    pthread_mutex_lock(&st->mu);
    k3_server_slot_stop(&st->slot);
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);
    return NULL;
}

int bind_listener(const char *host, uint16_t port)
{
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    char port_str[16];
    snprintf(port_str, sizeof port_str, "%u", (unsigned)port);
    if (getaddrinfo(host, port_str, &hints, &res) != 0) return -1;

    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int yes = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, 16) == 0) {
            break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

}  // namespace

int main(int argc, char **argv)
{
    ServerConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    ergo_worker_config_init(&cfg.worker);
    cfg.host = "127.0.0.1";
    cfg.port = kDefaultPort;
    cfg.max_output_tokens = kDefaultMaxOutput;
    cfg.prefix_entries = kDefaultPrefixEntries;
    cfg.kv_prefix_reuse = true;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) cfg.worker.model_root = argv[++i];
        else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) cfg.worker.index_path = argv[++i];
        else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) cfg.worker.config_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) cfg.tokenizer_path = argv[++i];
        else if (strcmp(argv[i], "--mzg2") == 0 && i + 1 < argc) cfg.worker.mzg2_store_path = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) cfg.worker.mzg2_mirror_path = argv[++i];
        else if (strcmp(argv[i], "--mzg2-split-pct") == 0 && i + 1 < argc) cfg.worker.mzg2_split_pct = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--manifest-sha256") == 0 && i + 1 < argc) cfg.worker.mzg2_manifest_sha256 = argv[++i];
        else if (strcmp(argv[i], "--route-trace") == 0 && i + 1 < argc) cfg.worker.route_trace_path = argv[++i];
        else if (strcmp(argv[i], "--partial") == 0 && i + 1 < argc) cfg.worker.partial_shards = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) cfg.worker.max_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) cfg.host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) cfg.port = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) cfg.api_key = argv[++i];
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) cfg.worker.max_context = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) cfg.worker.chunk_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--cache-slots") == 0 && i + 1 < argc) cfg.worker.cache_slots = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-output-tokens") == 0 && i + 1 < argc) cfg.max_output_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--prefix-dir") == 0 && i + 1 < argc) cfg.prefix_dir = argv[++i];
        else if (strcmp(argv[i], "--prefix-entries") == 0 && i + 1 < argc) cfg.prefix_entries = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-prefix-reuse") == 0) cfg.kv_prefix_reuse = false;
        else if (strcmp(argv[i], "--no-pre-touch") == 0) cfg.worker.pre_touch = false;
        else if (strcmp(argv[i], "--no-headroom-check") == 0) cfg.worker.check_headroom = false;
        else if (strcmp(argv[i], "--no-bundle-sha256") == 0) cfg.worker.verify_bundle_sha256 = false;
        else if (strcmp(argv[i], "--exact-prefill") == 0) cfg.worker.exact_mxfp4_prefill = true;
        else if (strcmp(argv[i], "--blas-prefill") == 0) cfg.worker.use_blas_prefill = true;
        else if (strcmp(argv[i], "--static-q8") == 0) cfg.worker.static_q8 = true;
        else if (strcmp(argv[i], "--tp-peer0") == 0 && i + 1 < argc) cfg.worker.tp_peer0 = argv[++i];
        else if (strcmp(argv[i], "--tp-peer1") == 0 && i + 1 < argc) cfg.worker.tp_peer1 = argv[++i];
        else if (strcmp(argv[i], "--prompt-lookup") == 0 && i + 1 < argc) cfg.prompt_lookup_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--io-qd") == 0 && i + 1 < argc) cfg.worker.io_qd = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--cache-policy") == 0 && i + 1 < argc) {
            if (!ergo_cache_policy_parse(argv[++i], &cfg.worker.cache_policy)) {
                fprintf(stderr, "invalid --cache-policy (use lru|dlfu|global-lru|global-dlfu)\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--cache-half-life") == 0 && i + 1 < argc) cfg.worker.cache_half_life = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--no-prefill-warm") == 0) cfg.worker.prefill_warm_cache = false;
        else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }
    if (!cfg.worker.model_root) {
        fprintf(stderr,
                "usage: %s --root <model-or-bundle-dir> [--host 127.0.0.1] [--port 8080] "
                "[--context 65536] [--cache-slots 55] [--chunk 512] [--prefix-dir <dir>] "
                "[--mzg2-dir2 <dir>] [--mzg2-split-pct <N>] "
                "[--tp-peer0 <ip:port>] [--tp-peer1 <ip:port>]\n",
                argv[0]);
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    char err[512];
    ServerState st;
    memset(&st, 0, sizeof st);
    st.cfg = cfg;
    st.pending_fd = -1;
    pthread_mutex_init(&st.mu, NULL);
    pthread_cond_init(&st.cv, NULL);
    k3_server_slot_init(&st.slot);

    const bool tok_ok = cfg.tokenizer_path
                            ? ergo_tokenizer_create_file(&st.tok, cfg.tokenizer_path, err, sizeof err)
                            : ergo_tokenizer_create(&st.tok, cfg.worker.model_root, err, sizeof err);
    if (!tok_ok) {
        fprintf(stderr, "[ERROR] tokenizer load failed: %s\n", err);
        return 1;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!ergo_worker_create(&st.worker, &cfg.worker, err, sizeof err)) {
        fprintf(stderr, "[ERROR] worker create failed: %s\n", err);
        ergo_tokenizer_destroy(st.tok);
        return 1;
    }
    /* Optional strictly bit-exact Residual R-Lens Delta=1.0 prefix prefetcher (opt-in via env). */
    const char *rl_mode = getenv("MOONSHINE_ERGO_RLENS_MODE");
    if (rl_mode && rl_mode[0] && strcmp(rl_mode, "off") != 0 && strcmp(rl_mode, "0") != 0) {
        ergo_rlens_config rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.tau = 0.035f;
        rcfg.prefix_frac = 0.60f;
        rcfg.fire_at_inflight = 1u;
        if (strcmp(rl_mode, "r32") == 0) {
            rcfg.mode = ERGO_RLENS_R32_D1;
            const char *r32_path = getenv("MOONSHINE_ERGO_RLENS_R32");
            if (!r32_path || !r32_path[0]) {
                fprintf(stderr, "[ERROR] MOONSHINE_ERGO_RLENS_MODE=r32 requires MOONSHINE_ERGO_RLENS_R32\n");
                ergo_worker_destroy(st.worker);
                ergo_tokenizer_destroy(st.tok);
                return 1;
            }
            if (!ergo_worker_rlens_load_r32(st.worker, r32_path, err, sizeof err)) {
                fprintf(stderr, "[ERROR] R-Lens load r32 failed: %s\n", err);
                ergo_worker_destroy(st.worker);
                ergo_tokenizer_destroy(st.tok);
                return 1;
            }
        } else if (strcmp(rl_mode, "b1b") == 0) {
            rcfg.mode = ERGO_RLENS_B1B_D1;
        } else {
            fprintf(stderr, "[ERROR] unknown MOONSHINE_ERGO_RLENS_MODE=%s (expected r32|b1b|off)\n", rl_mode);
            ergo_worker_destroy(st.worker);
            ergo_tokenizer_destroy(st.tok);
            return 1;
        }
        const char *env_v = nullptr;
        if ((env_v = getenv("MOONSHINE_ERGO_RLENS_TAU")) != nullptr && env_v[0])
            rcfg.tau = strtof(env_v, nullptr);
        if ((env_v = getenv("MOONSHINE_ERGO_RLENS_PREF_FRAC")) != nullptr && env_v[0])
            rcfg.prefix_frac = strtof(env_v, nullptr);
        if ((env_v = getenv("MOONSHINE_ERGO_RLENS_PREF_MB_MISS")) != nullptr && env_v[0])
            rcfg.prefix_bytes_miss = (uint32_t)(strtod(env_v, nullptr) * 1024.0 * 1024.0);
        if ((env_v = getenv("MOONSHINE_ERGO_RLENS_PREF_MB_0MISS")) != nullptr && env_v[0])
            rcfg.prefix_bytes_0miss = (uint32_t)(strtod(env_v, nullptr) * 1024.0 * 1024.0);
        if ((env_v = getenv("MOONSHINE_ERGO_RLENS_FIRE")) != nullptr && env_v[0])
            rcfg.fire_at_inflight = (uint8_t)atoi(env_v);
        if (!ergo_worker_rlens_configure(st.worker, &rcfg, err, sizeof err)) {
            fprintf(stderr, "[ERROR] R-Lens configure failed: %s\n", err);
            ergo_worker_destroy(st.worker);
            ergo_tokenizer_destroy(st.tok);
            return 1;
        }
        fprintf(stderr,
                "[INFO] Ergo R-Lens enabled: mode=%s tau=%.3f pref_frac=%.2f mb_miss=%.1f mb_0miss=%.1f fire=%u\n",
                rl_mode, rcfg.tau, rcfg.prefix_frac,
                (double)rcfg.prefix_bytes_miss / (1024.0 * 1024.0),
                (double)rcfg.prefix_bytes_0miss / (1024.0 * 1024.0),
                (unsigned)rcfg.fire_at_inflight);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    snprintf(st.system_fingerprint, sizeof st.system_fingerprint,
             "moonshine-ergo-%s-%s%s",
             ergo_worker_using_mzg2(st.worker) ? "mzg2" : "raw",
             cfg.worker.exact_mxfp4_prefill ? "exact" : "tiled",
             cfg.worker.tp_peer0 ? "-tp2" : "");
    /* Paired TP=2 canonical ERGOKV1 disk prefix checkpoints are supported in both
     * single-node and TP=2 modes (single atomic file on Rank 0; zero Sparky disk wear). */
    prefix_catalog_init(&st.prefix_cat, cfg.prefix_dir, cfg.prefix_entries);

    g_listen_fd = bind_listener(cfg.host, cfg.port);
    if (g_listen_fd < 0) {
        fprintf(stderr, "[ERROR] bind %s:%u failed: %s\n",
                cfg.host, (unsigned)cfg.port, strerror(errno));
        prefix_catalog_destroy(&st.prefix_cat);
        ergo_worker_destroy(st.worker);
        ergo_tokenizer_destroy(st.tok);
        return 1;
    }

    st.ready = true;
    ergo_memory_stats mem;
    ergo_worker_get_memory_stats(st.worker, &mem);
    fprintf(stderr,
            "[INFO] ergo_server listening on http://%s:%u (layers=%u context=%llu "
            "slots=%u mzg2=%d bundle=%d load=%.2fs rss=%.2f GiB swap=%.2f MiB avail=%.2f GiB)\n",
            cfg.host, (unsigned)cfg.port,
            ergo_worker_active_layers(st.worker),
            (unsigned long long)ergo_worker_max_context(st.worker),
            (unsigned)cfg.worker.cache_slots,
            ergo_worker_using_mzg2(st.worker) ? 1 : 0,
            ergo_worker_using_bundle(st.worker) ? 1 : 0,
            elapsed_s(t0, t1),
            (double)mem.vm_rss_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)mem.vm_swap_bytes / (1024.0 * 1024.0),
            (double)mem.mem_available_bytes / (1024.0 * 1024.0 * 1024.0));
    fflush(stderr);

    pthread_t ctrl_tid;
    if (pthread_create(&ctrl_tid, NULL, control_thread_main, &st) != 0) {
        fprintf(stderr, "[ERROR] failed to start control thread\n");
        close(g_listen_fd);
        prefix_catalog_destroy(&st.prefix_cat);
        ergo_worker_destroy(st.worker);
        ergo_tokenizer_destroy(st.tok);
        return 1;
    }

    /* GPU execution loop on main thread. */
    while (!g_stop) {
        pthread_mutex_lock(&st.mu);
        while (!st.has_pending && !g_stop) {
            pthread_cond_wait(&st.cv, &st.mu);
        }
        if (!st.has_pending) {
            pthread_mutex_unlock(&st.mu);
            break;
        }
        int cfd = st.pending_fd;
        HttpRequest req = st.pending_req;
        st.pending_fd = -1;
        memset(&st.pending_req, 0, sizeof st.pending_req);
        st.has_pending = false;
        pthread_mutex_unlock(&st.mu);

        execute_chat_request(&st, cfd, &req);
        http_request_free(&req);
        close(cfd);

        pthread_mutex_lock(&st.mu);
        (void)k3_server_slot_finish_current(&st.slot, g_stop != 0);
        pthread_mutex_unlock(&st.mu);
    }

    if (g_listen_fd >= 0) {
        (void)shutdown(g_listen_fd, SHUT_RDWR);
        close(g_listen_fd);
        g_listen_fd = -1;
    }
    pthread_join(ctrl_tid, NULL);

    free(st.live_tokens);
    prefix_catalog_destroy(&st.prefix_cat);
    ergo_worker_destroy(st.worker);
    ergo_tokenizer_destroy(st.tok);
    pthread_cond_destroy(&st.cv);
    pthread_mutex_destroy(&st.mu);
    return 0;
}

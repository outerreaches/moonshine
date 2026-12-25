#define main ds41_server_main_unused
#include "tools/ds41_server.cu"
#undef main

#include "ds41_snapshot.h"

#include <dirent.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); \
        return 1; \
    } \
} while (0)

namespace {

struct MockDs41Worker {
    uint32_t              max_context = 524288u;
    uint32_t              chunk_cap = 512u;
    uint32_t              tail_chunk_cap = 512u;
    bool                  compact_kv = false;
    bool                  yoco_on = false;
    uint32_t              seq_pos = 0u;
    uint32_t              wmma_len = 0u;
    uint32_t              yoco_valid_from = 0u;
    std::vector<uint32_t> token_history;
    uint32_t              chunk_sleep_ms = 0u;
    std::atomic<uint32_t> chunks_executed{0u};
    std::atomic<uint32_t> saves_executed{0u};
    std::atomic<uint32_t> restores_executed{0u};
    std::atomic<bool>     pause_after_chunk0{false};
    std::atomic<bool>     hit_chunk0{false};
    std::atomic<bool>     release_chunk0{false};
    std::vector<uint32_t> completed_order;
    pthread_mutex_t       order_mu = PTHREAD_MUTEX_INITIALIZER;
};

static MockDs41Worker g_w;

} /* namespace */

struct ds41_prefill_cursor {
    std::vector<uint32_t> tokens;
    uint32_t              start_pos = 0u;
    size_t                off = 0u;
    uint32_t              chunk_cap = 512u;
    uint32_t              done_chunks = 0u;
    uint32_t              total_chunks = 0u;
};

extern "C" {

void ergo_token_buffer_free(ergo_token_buffer *buf)
{
    if (!buf) return;
    free(buf->ids);
    buf->ids = NULL;
    buf->count = 0u;
    buf->capacity = 0u;
}

bool ds41_tokenizer_create(ds41_tokenizer **, const char *, char *, size_t) { return false; }
void ds41_tokenizer_destroy(ds41_tokenizer *) {}
uint32_t ds41_tokenizer_vocab_size(const ds41_tokenizer *) { return DS41_VOCAB_SIZE; }

void ds41_chat_options_init(ds41_chat_options *o)
{
    if (o) memset(o, 0, sizeof(*o));
}

bool ds41_chat_resolve_thinking(const ds41_chat_options *, bool *open, int *budget, char *, size_t)
{
    if (open) *open = false;
    if (budget) *budget = 0;
    return true;
}

/* Mock renderer encodes content tag:
 *   "TAG:<tag>:LEN:<N>" -> N deterministic tokens starting with unique tag seed, allowing exact
 *   prefix-hit and long-vs-short preemption tests! */
bool ds41_chat_render_mm(const ds41_tokenizer *, const ergo_chat_message *msgs, size_t msg_cnt,
                         const ds41_chat_options *, ergo_token_buffer *out,
                         const float ***, char *, size_t)
{
    uint32_t tag = 1u;
    size_t len = 128u;
    if (msgs && msg_cnt > 0u && msgs[0].content) {
        unsigned t = 1u, l = 128u;
        if (sscanf(msgs[0].content, "TAG:%u:LEN:%u", &t, &l) == 2) {
            tag = t;
            len = l;
        }
    }
    out->ids = (uint32_t *)malloc(len * sizeof(uint32_t));
    if (!out->ids) return false;
    for (size_t i = 0u; i < len; ++i) {
        out->ids[i] = tag * 100000u + (uint32_t)i;
    }
    out->count = len;
    out->capacity = len;
    return true;
}

bool ds41_stream_parser_init(ds41_stream_parser *p, const ds41_tokenizer *, bool, bool,
                             const char *const *, size_t, const char *const *, size_t, char *, size_t)
{
    memset(p, 0, sizeof(*p));
    p->finish_reason = "stop";
    return true;
}

bool ds41_stream_parser_push(ds41_stream_parser *p, uint32_t id, ds41_stream_delta *d, char *, size_t)
{
    memset(d, 0, sizeof(*d));
    static char s_buf[64];
    int n = snprintf(s_buf, sizeof(s_buf), "tok_%u", id);
    if (p->content == NULL) {
        p->content = (char *)malloc((size_t)n + 1u);
        memcpy(p->content, s_buf, (size_t)n + 1u);
        p->content_size = (size_t)n;
    }
    d->content_delta = s_buf;
    d->content_delta_len = (size_t)n;
    p->stopped = true;
    p->finish_reason = "stop";
    return true;
}

bool ds41_stream_parser_finish(ds41_stream_parser *, ds41_stream_delta *d, char *, size_t)
{
    memset(d, 0, sizeof(*d));
    return true;
}

void ds41_stream_parser_free(ds41_stream_parser *p)
{
    if (!p) return;
    free(p->content);
    p->content = NULL;
    p->content_size = 0u;
}

bool ds41_vision_create(ds41_vision **, const char *, bool, char *, size_t) { return false; }
void ds41_vision_destroy(ds41_vision *) {}
bool ds41_vision_is_streamed(const ds41_vision *) { return true; }
bool ds41_vision_encode_memory(ds41_vision *, const uint8_t *, size_t, ds41_vision_output *, char *, size_t) { return false; }
void ds41_vision_output_free(ds41_vision_output *) {}

bool ds41_dspark_create(ds41_dspark **, const char *, const uint16_t *, void *, char *, size_t) { return false; }
void ds41_dspark_destroy(ds41_dspark *) {}
void ds41_dspark_reset(ds41_dspark *) {}
bool ds41_dspark_inject(ds41_dspark *, const float *, uint32_t, uint32_t, char *, size_t) { return true; }
bool ds41_dspark_draft(ds41_dspark *, uint32_t, uint32_t, uint32_t, float, uint32_t *, uint32_t *n, float *, float *, double *, char *, size_t)
{
    if (n) *n = 0u;
    return true;
}

void ds41_worker_config_init(ds41_worker_config *c) { memset(c, 0, sizeof(*c)); }
bool ds41_worker_create(ds41_worker **, const ds41_worker_config *, char *, size_t) { return false; }
void ds41_worker_destroy(ds41_worker *) {}
bool ds41_worker_set_dspark_capture(ds41_worker *, bool, char *, size_t) { return true; }
const float *ds41_worker_get_dspark_features(const ds41_worker *, uint32_t *p0, uint32_t *cnt)
{
    if (p0) *p0 = 0u;
    if (cnt) *cnt = 0u;
    return NULL;
}
const uint16_t *ds41_worker_get_token_embd_bf16(const ds41_worker *) { return NULL; }
void *ds41_worker_get_stream(const ds41_worker *) { return NULL; }
uint32_t ds41_worker_seq_pos(const ds41_worker *) { return g_w.seq_pos; }
uint32_t ds41_worker_wmma_prefix_len(const ds41_worker *) { return g_w.wmma_len; }
uint32_t ds41_worker_yoco_valid_from(const ds41_worker *) { return g_w.yoco_valid_from; }
uint32_t ds41_worker_max_context(const ds41_worker *) { return g_w.max_context; }
uint32_t ds41_worker_prefill_chunk_cap(const ds41_worker *) { return g_w.chunk_cap; }
uint32_t ds41_worker_yoco_tail_chunk_cap(const ds41_worker *) { return g_w.tail_chunk_cap; }
bool ds41_worker_yoco_enabled(const ds41_worker *) { return g_w.yoco_on; }
bool ds41_worker_yoco_append_skip_enabled(const ds41_worker *) { return false; }
bool ds41_worker_yoco_tail_staircase_enabled(const ds41_worker *) { return false; }
bool ds41_worker_is_compact_kv(const ds41_worker *) { return g_w.compact_kv; }
bool ds41_worker_get_memory_stats(ds41_memory_stats *out)
{
    if (out) {
        out->mem_available_bytes = 16ull * 1024ull * 1024ull * 1024ull;
        out->vm_rss_bytes = 1024ull * 1024ull * 1024ull;
        out->vm_swap_bytes = 0ull;
    }
    return true;
}

bool ds41_worker_reset_state(ds41_worker *, bool, char *, size_t)
{
    g_w.seq_pos = 0u;
    g_w.wmma_len = 0u;
    g_w.yoco_valid_from = 0u;
    g_w.token_history.clear();
    return true;
}

bool ds41_worker_can_truncate(const ds41_worker *, uint32_t new_pos)
{
    return new_pos > 0u && new_pos <= g_w.seq_pos && (new_pos & 1u) == 0u;
}

bool ds41_worker_truncate(ds41_worker *, uint32_t new_pos, char *, size_t)
{
    if (!ds41_worker_can_truncate(NULL, new_pos)) return false;
    g_w.seq_pos = new_pos;
    if (g_w.wmma_len > new_pos) g_w.wmma_len = new_pos;
    g_w.token_history.resize(new_pos);
    return true;
}

bool ds41_worker_has_dspark_history(const ds41_worker *, uint32_t, uint32_t) { return true; }

bool ds41_worker_prefill_begin(ds41_worker *, const ds41_prefill_span *spans, size_t n_spans,
                               bool, ds41_prefill_cursor **out_cur, char *, size_t)
{
    ds41_prefill_cursor *c = new ds41_prefill_cursor();
    c->start_pos = g_w.seq_pos;
    c->chunk_cap = g_w.chunk_cap;
    for (size_t i = 0u; i < n_spans; ++i) {
        if (spans[i].token_ids) {
            c->tokens.insert(c->tokens.end(), spans[i].token_ids, spans[i].token_ids + spans[i].n_tokens);
        }
    }
    c->total_chunks = (uint32_t)((c->tokens.size() + c->chunk_cap - 1u) / c->chunk_cap);
    *out_cur = c;
    return true;
}

bool ds41_worker_prefill_step_chunk(ds41_worker *, ds41_prefill_cursor *cur, bool,
                                    uint32_t *out_first_token, float *out_first_logit,
                                    float *, bool *out_done, bool *out_safe_to_preempt,
                                    ds41_step_stats *, char *, size_t)
{
    const size_t rem = cur->tokens.size() - cur->off;
    const size_t T = (rem > cur->chunk_cap) ? cur->chunk_cap : rem;
    if (g_w.seq_pos != cur->start_pos + cur->off) return false;
    g_w.token_history.insert(g_w.token_history.end(), cur->tokens.begin() + cur->off,
                             cur->tokens.begin() + cur->off + T);
    g_w.seq_pos += (uint32_t)T;
    if (T >= DS41_MIN_FULL_WMMA_CHUNK && (cur->start_pos + cur->off) == g_w.wmma_len) {
        g_w.wmma_len = g_w.seq_pos;
    }
    cur->off += T;
    cur->done_chunks++;
    g_w.chunks_executed++;

    if (g_w.chunk_sleep_ms > 0u) {
        usleep(g_w.chunk_sleep_ms * 1000u);
    }
    if (g_w.pause_after_chunk0.load() && cur->done_chunks == 1u && cur->tokens.size() > kShortPrefillThreshold) {
        g_w.hit_chunk0.store(true);
        while (!g_w.release_chunk0.load()) usleep(2000);
    }

    const bool done = (cur->off >= cur->tokens.size());
    if (done) {
        /* Deterministic checksum token proving exact full token_history integrity after preemption + disk reload! */
        uint32_t tag = g_w.token_history.empty() ? 0u : (g_w.token_history[0] / 100000u);
        uint32_t expected_mismatch = 0u;
        for (size_t i = 0u; i < g_w.token_history.size(); ++i) {
            if (g_w.token_history[i] != tag * 100000u + (uint32_t)i) expected_mismatch++;
        }
        if (out_first_token) *out_first_token = expected_mismatch ? 999999u : (tag * 1000u + (uint32_t)g_w.token_history.size());
        if (out_first_logit) *out_first_logit = 10.0f;
        pthread_mutex_lock(&g_w.order_mu);
        g_w.completed_order.push_back(tag);
        pthread_mutex_unlock(&g_w.order_mu);
    }
    if (out_done) *out_done = done;
    if (out_safe_to_preempt) *out_safe_to_preempt = !done;
    return true;
}

void ds41_worker_prefill_yield(ds41_worker *) {}
uint32_t ds41_prefill_cursor_total_chunks(const ds41_prefill_cursor *c) { return c ? c->total_chunks : 0u; }
uint32_t ds41_prefill_cursor_done_chunks(const ds41_prefill_cursor *c) { return c ? c->done_chunks : 0u; }
size_t ds41_prefill_cursor_remaining_tokens(const ds41_prefill_cursor *c) { return c ? (c->tokens.size() - c->off) : 0u; }
void ds41_prefill_cursor_destroy(ds41_prefill_cursor *c) { delete c; }

bool ds41_worker_step_token(ds41_worker *, uint32_t tok, bool, float *, ds41_step_stats *st, char *, size_t)
{
    g_w.token_history.push_back(tok);
    g_w.seq_pos++;
    if (st) st->next_token_id = 1u;
    return true;
}
bool ds41_worker_verify_tokens(ds41_worker *, const uint32_t *, uint32_t, uint32_t *, float *, float *, ds41_step_stats *, char *, size_t) { return false; }
bool ds41_worker_rollback(ds41_worker *, uint32_t, char *, size_t) { return true; }

bool ds41_worker_save_snapshot(const ds41_worker *, uint32_t max_raw_rows, ds41_session_snapshot **out, char *err, size_t err_size)
{
    if (g_w.seq_pos == 0u || g_w.token_history.size() != g_w.seq_pos) return false;
    const uint32_t cap = (max_raw_rows == 0u) ? 512u : max_raw_rows;
    const uint32_t raw_from = (g_w.seq_pos > cap) ? (g_w.seq_pos - cap) : 0u;
    const uint32_t raw_cnt = g_w.seq_pos - raw_from;
    ds41_session_snapshot *s = ds41_session_snapshot_alloc(g_w.compact_kv, g_w.seq_pos, raw_from, raw_cnt, 0u, 0u, err, err_size);
    if (!s) return false;
    s->wmma_prefix_valid_to = g_w.wmma_len;
    s->yoco_valid_from = g_w.yoco_valid_from;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) s->raw_valid_from[l] = raw_from;
    memcpy(s->token_history, g_w.token_history.data(), (size_t)g_w.seq_pos * sizeof(uint32_t));
    /* Stamp deterministic bytes into comp_kv[3] so disk spill + reload verifies full KV payload integrity. */
    if (s->comp_kv[3] && s->comp_kv_bytes[3] >= 4u) {
        uint32_t marker = g_w.token_history[0];
        memcpy(s->comp_kv[3], &marker, 4u);
    }
    g_w.saves_executed++;
    *out = s;
    return true;
}

bool ds41_worker_restore_snapshot(ds41_worker *, const ds41_session_snapshot *snap, char *, size_t)
{
    if (!snap || snap->seq_pos == 0u) return false;
    if (snap->comp_kv[3] && snap->comp_kv_bytes[3] >= 4u) {
        uint32_t marker = 0u;
        memcpy(&marker, snap->comp_kv[3], 4u);
        if (marker != snap->token_history[0]) return false;
    }
    g_w.seq_pos = snap->seq_pos;
    g_w.wmma_len = snap->wmma_prefix_valid_to;
    g_w.yoco_valid_from = snap->yoco_valid_from;
    g_w.token_history.assign(snap->token_history, snap->token_history + snap->seq_pos);
    g_w.restores_executed++;
    return true;
}

} /* extern "C" */

namespace {

int count_files_in_dir(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) return -1;
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        n++;
    }
    closedir(d);
    return n;
}

HttpRequest make_chat_req(uint32_t tag, uint32_t len, bool stream)
{
    HttpRequest r{};
    strcpy(r.method, "POST");
    strcpy(r.path, "/v1/chat/completions");
    char body[512];
    int n = snprintf(body, sizeof(body),
                     "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"stream\":%s,\"max_tokens\":8,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"TAG:%u:LEN:%u\"}]}",
                     stream ? "true" : "false", tag, len);
    r.body = (char *)malloc((size_t)n + 1u);
    memcpy(r.body, body, (size_t)n + 1u);
    r.body_size = (size_t)n;
    return r;
}

std::string read_all_and_close(int fd)
{
    std::string out;
    char buf[4096];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        out.append(buf, (size_t)n);
    }
    close(fd);
    return out;
}

int run_preemption_and_disk_park_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_park_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    g_w.max_context = 524288u;
    g_w.chunk_cap = 512u;
    g_w.tail_chunk_cap = 512u;
    g_w.compact_kv = false;
    g_w.seq_pos = 0u;
    g_w.wmma_len = 0u;
    g_w.token_history.clear();
    g_w.chunks_executed = 0u;
    g_w.saves_executed = 0u;
    g_w.restores_executed = 0u;
    g_w.completed_order.clear();

    ServerConfig cfg{};
    cfg.worker.max_context = 524288u;
    cfg.worker.prefill_chunk_size = 512u;
    cfg.worker.slots_per_layer = 216u;
    cfg.model_id = "DeepSeek-V4.1-Flash-1214";
    cfg.reasoning_effort = "none";
    cfg.max_output_tokens = 64u;
    cfg.kv_slots = 3u;
    cfg.prefix_reuse = true;
    cfg.max_queue = 4u;
    cfg.preempt_enabled = true;
    cfg.kv_park_dir = park_dir;
    cfg.kv_park_ram_mib = 0u; /* force immediate NVMe spill on every park! */

    ServerState st;
    server_state_init(&st, cfg);
    snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
    st.ready = true;

    pthread_t tid;
    CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "worker thread create");

    /* 1. Pause long cold request (TAG 1, 2048 tokens = 4 chunks) right after chunk 0, then enqueue
     *    a short request (TAG 2, 128 tokens) -> short MUST preempt long and finish FIRST! */
    g_w.pause_after_chunk0.store(true);
    g_w.hit_chunk0.store(false);
    g_w.release_chunk0.store(false);

    int sv_long[2], sv_short[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_long) == 0, "socketpair long");
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_short) == 0, "socketpair short");

    HttpRequest h_long = make_chat_req(1u, 2048u, false);
    CHECK(admit_chat_completion(&st, sv_long[1], &h_long), "admit long");
    http_request_free(&h_long);

    while (!g_w.hit_chunk0.load()) usleep(2000);

    HttpRequest h_short = make_chat_req(2u, 128u, true);
    CHECK(admit_chat_completion(&st, sv_short[1], &h_short), "admit short");
    http_request_free(&h_short);

    g_w.pause_after_chunk0.store(false);
    g_w.release_chunk0.store(true);

    std::string resp_short = read_all_and_close(sv_short[0]);
    std::string resp_long = read_all_and_close(sv_long[0]);

    CHECK(resp_short.find("tok_2128") != std::string::npos, "short exact completion");
    CHECK(resp_short.find("data: [DONE]") != std::string::npos, "short SSE done");
    CHECK(resp_long.find("tok_3048") != std::string::npos, "long exact completion after preempt resume");
    CHECK(st.prefill_preemptions >= 1u, "prefill_preemptions >= 1");
    CHECK(st.kv_disk_spills >= 1u, "kv_disk_spills >= 1 with park_ram_mib=0");
    CHECK(st.kv_disk_reloads >= 1u, "kv_disk_reloads >= 1 on preempt resume");
    CHECK(g_w.completed_order.size() == 2u && g_w.completed_order[0] == 2u && g_w.completed_order[1] == 1u,
          "short request finished BEFORE preempted long request");

    /* 2. Now TAG 1 (2048 tok) is resident, TAG 2 (128 tok) is parked on DISK (0 B RAM)!
     *    Send TAG 3 (1024 tok) and TAG 4 (1024 tok) so TAG 1 spills to DISK too, then send
     *    TAG 1 follow-up (2176 tok) -> MUST hit disk-parked TAG 1 with 2048 cached tokens & reload! */
    int sv3[2], sv4[2], sv1b[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv3) == 0, "socketpair 3");
    HttpRequest h3 = make_chat_req(3u, 1024u, false);
    CHECK(admit_chat_completion(&st, sv3[1], &h3), "admit 3");
    http_request_free(&h3);
    std::string r3 = read_all_and_close(sv3[0]);
    CHECK(r3.find("tok_4024") != std::string::npos, "req 3 exact");

    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv4) == 0, "socketpair 4");
    HttpRequest h4 = make_chat_req(4u, 1024u, false);
    CHECK(admit_chat_completion(&st, sv4[1], &h4), "admit 4");
    http_request_free(&h4);
    std::string r4 = read_all_and_close(sv4[0]);
    CHECK(r4.find("tok_5024") != std::string::npos, "req 4 exact");
    CHECK(st.kv_parked_bytes == 0u, "0 B RAM parked when park_ram_mib=0");
    CHECK(st.kv_parked_disk_bytes > 0u, "parked sessions spilled to disk");
    CHECK(st.kv_disk_slots >= 2u, "at least 2 sessions parked on disk");
    CHECK(count_files_in_dir(park_dir) >= 2, "park_dir contains spilled .m41s files");

    const uint64_t reloads_before = st.kv_disk_reloads;
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv1b) == 0, "socketpair 1b");
    HttpRequest h1b = make_chat_req(1u, 2176u, false);
    CHECK(admit_chat_completion(&st, sv1b[1], &h1b), "admit 1b");
    http_request_free(&h1b);
    std::string r1b = read_all_and_close(sv1b[0]);
    CHECK(r1b.find("tok_3176") != std::string::npos, "req 1b exact after disk reload");
    CHECK(r1b.find("\"cached_tokens\":2048") != std::string::npos, "req 1b reused 2048 cached tokens from disk slot");
    CHECK(st.kv_disk_reloads == reloads_before + 1u, "disk reload incremented on warm disk slot hit");

    /* 3. Verify /health JSON exposes all new multi-slot / preemption / disk-park telemetry. */
    int svh[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "socketpair health");
    handle_health(svh[1], &st);
    close(svh[1]);
    std::string hresp = read_all_and_close(svh[0]);
    CHECK(hresp.find("\"queue_depth\":0") != std::string::npos, "health queue_depth");
    CHECK(hresp.find("\"max_queue\":4") != std::string::npos, "health max_queue");
    CHECK(hresp.find("\"prefill_preemptions\":1") != std::string::npos, "health prefill_preemptions");
    CHECK(hresp.find("\"kv_disk_spills\":") != std::string::npos, "health kv_disk_spills");
    CHECK(hresp.find("\"kv_disk_reloads\":") != std::string::npos, "health kv_disk_reloads");

    /* 4. Verify queue-full HTTP 429 + client disconnect cancellation cleanly drains in_flight_count. */
    g_w.pause_after_chunk0.store(true);
    g_w.hit_chunk0.store(false);
    g_w.release_chunk0.store(false);

    int sv_q[5][2];
    for (int i = 0; i < 5; ++i) CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_q[i]) == 0, "socketpair q");
    HttpRequest hq0 = make_chat_req(10u, 2048u, false);
    CHECK(admit_chat_completion(&st, sv_q[0][1], &hq0), "admit q0");
    http_request_free(&hq0);
    while (!g_w.hit_chunk0.load()) usleep(2000);

    for (int i = 1; i < 4; ++i) {
        HttpRequest hqi = make_chat_req(10u + (uint32_t)i, 128u, false);
        CHECK(admit_chat_completion(&st, sv_q[i][1], &hqi), "admit q[1..3]");
        http_request_free(&hqi);
    }
    /* 5th request exceeds max_queue=4 -> HTTP 429! */
    HttpRequest hq4 = make_chat_req(14u, 128u, false);
    CHECK(!admit_chat_completion(&st, sv_q[4][1], &hq4), "5th request rejected with 429");
    http_request_free(&hq4);
    close(sv_q[4][1]);
    std::string r429 = read_all_and_close(sv_q[4][0]);
    CHECK(r429.find("429 Too Many Requests") != std::string::npos, "HTTP 429 status returned");

    /* Disconnect queued client #2 before releasing worker -> must be dropped without running! */
    close(sv_q[2][0]);
    g_w.pause_after_chunk0.store(false);
    g_w.release_chunk0.store(true);

    std::string rq1 = read_all_and_close(sv_q[1][0]);
    std::string rq3 = read_all_and_close(sv_q[3][0]);
    std::string rq0 = read_all_and_close(sv_q[0][0]);
    CHECK(rq1.find("200 OK") != std::string::npos, "q1 succeeded");
    CHECK(rq3.find("200 OK") != std::string::npos, "q3 succeeded");
    CHECK(rq0.find("200 OK") != std::string::npos, "q0 succeeded");
    CHECK(st.in_flight_count == 0u, "in_flight_count back to 0");

    /* 5. Clean shutdown MUST unlink ALL parked .m41s files in park_dir! */
    pthread_mutex_lock(&st.mu);
    st.stopping = true;
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(tid, NULL);
    server_state_cleanup_slots_and_queues(&st);

    CHECK(count_files_in_dir(park_dir) == 0, "clean shutdown left 0 orphan files in park_dir");
    (void)rmdir(park_dir);
    return 0;
}

int run_anti_starvation_test()
{
    g_w.max_context = 524288u;
    g_w.chunk_cap = 512u;
    g_w.tail_chunk_cap = 512u;
    g_w.seq_pos = 0u;
    g_w.wmma_len = 0u;
    g_w.token_history.clear();
    g_w.completed_order.clear();

    ServerConfig cfg{};
    cfg.worker.max_context = 524288u;
    cfg.worker.prefill_chunk_size = 512u;
    cfg.worker.slots_per_layer = 216u;
    cfg.model_id = "DeepSeek-V4.1-Flash-1214";
    cfg.reasoning_effort = "none";
    cfg.max_output_tokens = 64u;
    cfg.kv_slots = 2u;
    cfg.prefix_reuse = true;
    cfg.max_queue = 16u;
    cfg.preempt_enabled = true;
    cfg.kv_park_dir = NULL;
    cfg.kv_park_ram_mib = 1024u;

    ServerState st;
    server_state_init(&st, cfg);
    st.ready = true;

    /* Put a PREEMPTED request with preempt_count == kMaxPreemptionsPerReq alongside a short WAITING
     * request in ready_queue -> pick_next_request MUST pick the starved PREEMPTED request first! */
    Ds41PendingReq *starved = new Ds41PendingReq();
    starved->req_seq = 1u;
    starved->state = DS41_REQ_PREEMPTED;
    starved->preempt_count = kMaxPreemptionsPerReq;

    Ds41PendingReq *short_w = new Ds41PendingReq();
    short_w->req_seq = 2u;
    short_w->state = DS41_REQ_WAITING;
    short_w->prompt_rendered = true;
    short_w->prompt.ids = (uint32_t *)calloc(128u, sizeof(uint32_t));
    short_w->prompt.count = 128u;
    short_w->prompt.capacity = 128u;

    st.ready_queue.push_back(short_w);
    st.ready_queue.push_back(starved);

    Ds41PendingReq *picked = pick_next_request(&st);
    CHECK(picked == starved, "anti-starvation picks preempted req at kMaxPreemptionsPerReq before short waiter");
    pending_req_destroy(picked);
    server_state_cleanup_slots_and_queues(&st);
    return 0;
}

} /* namespace */

int main(void)
{
    if (run_preemption_and_disk_park_test() != 0) return 1;
    if (run_anti_starvation_test() != 0) return 1;
    printf("test_ds41_server: ALL PASS (queue+429, chunk-boundary preemption, disk park/reload/cleanup, disconnect cancel, anti-starvation)\n");
    return 0;
}

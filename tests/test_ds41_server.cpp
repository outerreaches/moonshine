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
    uint32_t              raw_ring_valid_from = 0u;
    std::vector<uint32_t> token_history;

    /* Boundary checkpoint mirror (models Finding 3 raw SWA ring wrap recovery) */
    bool                  ckpt_valid = false;
    uint32_t              ckpt_pos = 0u;
    uint32_t              ckpt_raw_from = 0u;
    uint32_t              ckpt_saves = 0u;
    uint32_t              ckpt_restores = 0u;

    /* Decode length + failure / synchronization injection knobs */
    uint32_t              mock_decode_tokens = 1u; /* total generated tokens per turn */
    uint32_t              mock_parser_pushed = 0u;
    uint32_t              chunk_sleep_ms = 0u;
    std::atomic<uint32_t> chunks_executed{0u};
    std::atomic<uint32_t> steps_executed{0u};
    std::atomic<uint32_t> saves_executed{0u};
    std::atomic<uint32_t> restores_executed{0u};
    std::atomic<bool>     fail_next_chunk{false};
    std::atomic<bool>     pause_after_chunk0{false};
    std::atomic<bool>     pause_on_any_chunk{false};
    std::atomic<bool>     hit_chunk0{false};
    std::atomic<bool>     release_chunk0{false};
    std::vector<uint32_t> completed_order;
    pthread_mutex_t       order_mu = PTHREAD_MUTEX_INITIALIZER;

    void reset_all() {
        max_context = 524288u;
        chunk_cap = 512u;
        tail_chunk_cap = 512u;
        compact_kv = false;
        yoco_on = false;
        seq_pos = 0u;
        wmma_len = 0u;
        yoco_valid_from = 0u;
        raw_ring_valid_from = 0u;
        token_history.clear();
        ckpt_valid = false;
        ckpt_pos = 0u;
        ckpt_raw_from = 0u;
        ckpt_saves = 0u;
        ckpt_restores = 0u;
        mock_decode_tokens = 1u;
        chunk_sleep_ms = 0u;
        chunks_executed = 0u;
        steps_executed = 0u;
        saves_executed = 0u;
        restores_executed = 0u;
        fail_next_chunk = false;
        pause_after_chunk0 = false;
        pause_on_any_chunk = false;
        hit_chunk0 = false;
        release_chunk0 = false;
        pthread_mutex_lock(&order_mu);
        completed_order.clear();
        pthread_mutex_unlock(&order_mu);
    }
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
    g_w.mock_parser_pushed = 0u;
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
        d->content_delta = s_buf;
        d->content_delta_len = (size_t)n;
    }
    g_w.mock_parser_pushed++;
    if (g_w.mock_parser_pushed >= g_w.mock_decode_tokens) {
        p->stopped = true;
        p->finish_reason = "stop";
    }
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
    g_w.raw_ring_valid_from = 0u;
    g_w.token_history.clear();
    g_w.ckpt_valid = false;
    g_w.ckpt_pos = 0u;
    g_w.ckpt_raw_from = 0u;
    return true;
}

static uint32_t mock_oldest_raw(void)
{
    const uint32_t from_cur = (g_w.seq_pos > 2048u) ? (g_w.seq_pos - 2048u) : 0u;
    return (g_w.raw_ring_valid_from > from_cur) ? g_w.raw_ring_valid_from : from_cur;
}

static bool mock_live_can_truncate(uint32_t new_pos)
{
    if (new_pos == 0u || new_pos > g_w.seq_pos || (new_pos & 1u) != 0u) return false;
    const uint32_t swa_need = (new_pos > DS41_ATTN_SWA_WINDOW) ? (new_pos - DS41_ATTN_SWA_WINDOW) : 0u;
    return swa_need >= mock_oldest_raw();
}

static bool mock_ckpt_can_truncate(uint32_t new_pos)
{
    if (!g_w.ckpt_valid || new_pos == 0u || (new_pos & 1u) != 0u) return false;
    if (new_pos > g_w.ckpt_pos || g_w.ckpt_pos > g_w.seq_pos) return false;
    const uint32_t swa_need = (new_pos > DS41_ATTN_SWA_WINDOW) ? (new_pos - DS41_ATTN_SWA_WINDOW) : 0u;
    return swa_need >= g_w.ckpt_raw_from;
}

bool ds41_worker_save_boundary_checkpoint(ds41_worker *, uint32_t pos, uint32_t max_raw_rows, char *, size_t)
{
    const uint32_t target = (pos == 0u) ? (g_w.wmma_len & ~1u) : pos;
    if (target < 2u || !mock_live_can_truncate(target)) return false;
    const uint32_t cap = (max_raw_rows == 0u) ? 256u : max_raw_rows;
    uint32_t rf = (target > cap) ? (target - cap) : 0u;
    if (rf < mock_oldest_raw()) rf = mock_oldest_raw();
    g_w.ckpt_valid = true;
    g_w.ckpt_pos = target;
    g_w.ckpt_raw_from = rf;
    g_w.ckpt_saves++;
    return true;
}

void ds41_worker_clear_boundary_checkpoint(ds41_worker *)
{
    g_w.ckpt_valid = false;
    g_w.ckpt_pos = 0u;
    g_w.ckpt_raw_from = 0u;
}

bool ds41_worker_has_boundary_checkpoint(const ds41_worker *, uint32_t *out_pos)
{
    if (out_pos) *out_pos = g_w.ckpt_valid ? g_w.ckpt_pos : 0u;
    return g_w.ckpt_valid;
}

bool ds41_worker_can_truncate(const ds41_worker *, uint32_t new_pos)
{
    return mock_live_can_truncate(new_pos) || mock_ckpt_can_truncate(new_pos);
}

bool ds41_worker_truncate(ds41_worker *, uint32_t new_pos, char *, size_t)
{
    const bool live_ok = mock_live_can_truncate(new_pos);
    const bool ckpt_ok = mock_ckpt_can_truncate(new_pos);
    if (!live_ok && !ckpt_ok) return false;
    if (!live_ok) {
        g_w.raw_ring_valid_from = g_w.ckpt_raw_from;
        g_w.ckpt_restores++;
    } else {
        const uint32_t rf = mock_oldest_raw();
        if (rf > g_w.raw_ring_valid_from) g_w.raw_ring_valid_from = rf;
    }
    g_w.seq_pos = new_pos;
    if (g_w.wmma_len > new_pos) g_w.wmma_len = new_pos;
    g_w.token_history.resize(new_pos);
    g_w.ckpt_valid = false;
    return true;
}

bool ds41_worker_has_dspark_history(const ds41_worker *, uint32_t, uint32_t) { return true; }

bool ds41_worker_prefill_begin(ds41_worker *, const ds41_prefill_span *spans, size_t n_spans,
                               bool, ds41_prefill_cursor **out_cur, char *, size_t)
{
    g_w.ckpt_valid = false;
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
                                    ds41_step_stats *, char *err, size_t err_size)
{
    if (g_w.fail_next_chunk.exchange(false)) {
        if (err && err_size > 0u) snprintf(err, err_size, "injected mock GPU prefill fault");
        return false;
    }
    const size_t rem = cur->tokens.size() - cur->off;
    const size_t T = (rem > cur->chunk_cap) ? cur->chunk_cap : rem;
    if (g_w.seq_pos != cur->start_pos + cur->off) return false;
    if (g_w.seq_pos + T > 2048u) {
        const uint32_t oldest = (uint32_t)(g_w.seq_pos + T) - 2048u;
        if (oldest > g_w.raw_ring_valid_from) g_w.raw_ring_valid_from = oldest;
    }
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
    if ((g_w.pause_after_chunk0.load() && cur->done_chunks == 1u && cur->tokens.size() > kShortPrefillThreshold) ||
        g_w.pause_on_any_chunk.load()) {
        g_w.hit_chunk0.store(true);
        while (!g_w.release_chunk0.load()) usleep(2000);
    }

    const bool done = (cur->off >= cur->tokens.size());
    if (done) {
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
    g_w.steps_executed++;
    if (g_w.seq_pos + 1u > 2048u) {
        const uint32_t oldest = (g_w.seq_pos + 1u) - 2048u;
        if (oldest > g_w.raw_ring_valid_from) g_w.raw_ring_valid_from = oldest;
    }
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
    uint32_t raw_from = (g_w.seq_pos > cap) ? (g_w.seq_pos - cap) : 0u;
    if (raw_from < mock_oldest_raw()) raw_from = mock_oldest_raw();
    const uint32_t raw_cnt = g_w.seq_pos - raw_from;
    ds41_session_snapshot *s = ds41_session_snapshot_alloc(g_w.compact_kv, g_w.seq_pos, raw_from, raw_cnt, 0u, 0u, err, err_size);
    if (!s) return false;
    s->wmma_prefix_valid_to = g_w.wmma_len;
    s->yoco_valid_from = g_w.yoco_valid_from;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) s->raw_valid_from[l] = raw_from;
    memcpy(s->token_history, g_w.token_history.data(), (size_t)g_w.seq_pos * sizeof(uint32_t));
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
    g_w.raw_ring_valid_from = snap->raw_from;
    g_w.token_history.assign(snap->token_history, snap->token_history + snap->seq_pos);
    g_w.ckpt_valid = false;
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

HttpRequest make_chat_req(uint32_t tag, uint32_t len, bool stream, uint32_t max_tokens = 8u)
{
    HttpRequest r{};
    strcpy(r.method, "POST");
    strcpy(r.path, "/v1/chat/completions");
    char body[512];
    int n = snprintf(body, sizeof(body),
                     "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"stream\":%s,\"max_tokens\":%u,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"TAG:%u:LEN:%u\"}]}",
                     stream ? "true" : "false", max_tokens, tag, len);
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

ServerConfig make_test_cfg(const char *park_dir, uint32_t park_ram_mib, uint32_t kv_slots, uint32_t max_q)
{
    ServerConfig cfg{};
    cfg.worker.max_context = 524288u;
    cfg.worker.prefill_chunk_size = 512u;
    cfg.worker.slots_per_layer = 216u;
    cfg.model_id = "DeepSeek-V4.1-Flash-1214";
    cfg.reasoning_effort = "none";
    cfg.max_output_tokens = 4096u;
    cfg.kv_slots = kv_slots;
    cfg.prefix_reuse = true;
    cfg.max_queue = max_q;
    cfg.preempt_enabled = true;
    cfg.kv_park_dir = park_dir;
    cfg.kv_park_ram_mib = park_ram_mib;
    return cfg;
}

int run_preemption_and_disk_park_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_park_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);
    g_w.reset_all();

    ServerState st;
    server_state_init(&st, make_test_cfg(park_dir, 0u, 3u, 4u));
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

    /* 2. Spill TAG 1 to disk via TAG 3 & TAG 4, then reload TAG 1 from disk with 2048 cached tokens! */
    int sv3[2], sv4[2], sv1b[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv3) == 0, "socketpair 3");
    HttpRequest h3 = make_chat_req(3u, 1024u, false);
    CHECK(admit_chat_completion(&st, sv3[1], &h3), "admit 3");
    http_request_free(&h3);
    CHECK(read_all_and_close(sv3[0]).find("tok_4024") != std::string::npos, "req 3 exact");

    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv4) == 0, "socketpair 4");
    HttpRequest h4 = make_chat_req(4u, 1024u, false);
    CHECK(admit_chat_completion(&st, sv4[1], &h4), "admit 4");
    http_request_free(&h4);
    CHECK(read_all_and_close(sv4[0]).find("tok_5024") != std::string::npos, "req 4 exact");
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

    /* 3. Verify /health JSON exposes all new fields including spill failures & over-budget. */
    int svh[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "socketpair health");
    handle_health(svh[1], &st);
    close(svh[1]);
    std::string hresp = read_all_and_close(svh[0]);
    CHECK(hresp.find("\"queue_depth\":0") != std::string::npos, "health queue_depth");
    CHECK(hresp.find("\"max_queue\":4") != std::string::npos, "health max_queue");
    CHECK(hresp.find("\"prefill_preemptions\":1") != std::string::npos, "health prefill_preemptions");
    CHECK(hresp.find("\"kv_disk_spill_failures\":0") != std::string::npos, "health kv_disk_spill_failures");
    CHECK(hresp.find("\"kv_park_over_budget\":false") != std::string::npos, "health kv_park_over_budget");

    /* 4. Queue-full HTTP 429 + client disconnect cancellation. */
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
    HttpRequest hq4 = make_chat_req(14u, 128u, false);
    CHECK(!admit_chat_completion(&st, sv_q[4][1], &hq4), "5th request rejected with 429");
    http_request_free(&hq4);
    close(sv_q[4][1]);
    CHECK(read_all_and_close(sv_q[4][0]).find("429 Too Many Requests") != std::string::npos, "HTTP 429 status");

    close(sv_q[2][0]);
    g_w.pause_after_chunk0.store(false);
    g_w.release_chunk0.store(true);

    CHECK(read_all_and_close(sv_q[1][0]).find("200 OK") != std::string::npos, "q1 succeeded");
    CHECK(read_all_and_close(sv_q[3][0]).find("200 OK") != std::string::npos, "q3 succeeded");
    CHECK(read_all_and_close(sv_q[0][0]).find("200 OK") != std::string::npos, "q0 succeeded");
    CHECK(st.in_flight_count == 0u, "in_flight_count back to 0");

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

/* Finding 1: Worker fault MUST quarantine atomically, send proper HTTP 500/503 or SSE error+[DONE]
 * to failing + waiting + preempted requests, release park files, and execute ZERO further worker calls! */
int run_quarantine_drain_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_quar_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    for (int stream_trigger = 0; stream_trigger < 2; ++stream_trigger) {
        g_w.reset_all();
        ServerState st;
        server_state_init(&st, make_test_cfg(park_dir, 0u, 3u, 8u));
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "quar worker create");

        /* Start a long prompt (TAG 1) and pause at chunk 0 so it gets preempted to disk! */
        g_w.pause_after_chunk0.store(true);
        g_w.hit_chunk0.store(false);
        g_w.release_chunk0.store(false);

        int sv_p[2], sv_fail[2], sv_wait_http[2], sv_wait_sse[2], sv_after[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_p) == 0, "sp p");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_fail) == 0, "sp fail");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_wait_http) == 0, "sp wait http");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_wait_sse) == 0, "sp wait sse");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_after) == 0, "sp after");

        HttpRequest hp = make_chat_req(1u, 2048u, true);
        CHECK(admit_chat_completion(&st, sv_p[1], &hp), "admit preempt victim");
        http_request_free(&hp);
        while (!g_w.hit_chunk0.load()) usleep(2000);

        /* Enqueue failing short request + 2 waiting peers (1 HTTP, 1 SSE), arm failure for next chunk! */
        HttpRequest hf = make_chat_req(2u, 128u, stream_trigger != 0);
        HttpRequest hw1 = make_chat_req(3u, 128u, false);
        HttpRequest hw2 = make_chat_req(4u, 128u, true);
        CHECK(admit_chat_completion(&st, sv_fail[1], &hf), "admit fail req");
        CHECK(admit_chat_completion(&st, sv_wait_http[1], &hw1), "admit wait http");
        CHECK(admit_chat_completion(&st, sv_wait_sse[1], &hw2), "admit wait sse");
        http_request_free(&hf);
        http_request_free(&hw1);
        http_request_free(&hw2);

        /* Release chunk 0 -> TAG 1 yields to disk, TAG 2 runs next and hits fail_next_chunk! */
        g_w.fail_next_chunk.store(true);
        g_w.pause_after_chunk0.store(false);
        g_w.release_chunk0.store(true);

        std::string r_fail = read_all_and_close(sv_fail[0]);
        std::string r_w1 = read_all_and_close(sv_wait_http[0]);
        std::string r_w2 = read_all_and_close(sv_wait_sse[0]);
        std::string r_p = read_all_and_close(sv_p[0]);

        if (stream_trigger == 0) {
            CHECK(r_fail.find("500 Internal Server Error") != std::string::npos, "non-stream fault got 500");
        } else {
            CHECK(r_fail.find("prefill_failed") != std::string::npos && r_fail.find("data: [DONE]") != std::string::npos,
                  "stream fault got SSE error + [DONE]");
        }
        CHECK(r_w1.find("503 Service Unavailable") != std::string::npos && r_w1.find("quarantined") != std::string::npos,
              "queued HTTP peer got 503 quarantined (not 200)");
        CHECK(r_w2.find("quarantined") != std::string::npos && r_w2.find("data: [DONE]") != std::string::npos,
              "queued SSE peer got SSE quarantined error + [DONE]");
        CHECK(r_p.find("quarantined") != std::string::npos && r_p.find("data: [DONE]") != std::string::npos,
              "preempted SSE peer got SSE quarantined error + [DONE]");

        /* Wait briefly and assert ZERO further worker calls and empty queue! */
        const uint32_t chunks_at_fault = g_w.chunks_executed.load();
        const uint32_t steps_at_fault = g_w.steps_executed.load();
        CHECK(chunks_at_fault == 1u && steps_at_fault == 0u, "zero further worker calls after fault");

        /* New arrival MUST be rejected immediately with 503 quarantined. */
        HttpRequest ha = make_chat_req(5u, 128u, false);
        CHECK(!admit_chat_completion(&st, sv_after[1], &ha), "new arrival rejected after quarantine");
        http_request_free(&ha);
        close(sv_after[1]);
        CHECK(read_all_and_close(sv_after[0]).find("503 Service Unavailable") != std::string::npos,
              "post-quarantine arrival got 503");

        CHECK(st.quarantined && st.in_flight_count == 0u, "quarantined with empty queue");
        CHECK(count_files_in_dir(park_dir) == 0, "quarantine unlinked all parked files");
        CHECK(g_w.chunks_executed.load() == chunks_at_fault && g_w.steps_executed.load() == steps_at_fault,
              "worker stayed completely idle after quarantine");

        int svh[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "sp health");
        handle_health(svh[1], &st);
        close(svh[1]);
        std::string hr = read_all_and_close(svh[0]);
        CHECK(hr.find("503 Service Unavailable") != std::string::npos &&
              hr.find("\"phase\":\"quarantined\"") != std::string::npos, "health reports 503 quarantined");

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        server_state_cleanup_slots_and_queues(&st);
    }

    (void)rmdir(park_dir);
    return 0;
}

/* Finding 2: Bounded short-burst fairness for BOTH waiting AND paused 4096-tok prompts under
 * continuous 2-client short replenishment (64 back-to-back short requests must NOT starve the long job!). */
int run_short_replenishment_fairness_test()
{
    for (int mode = 0; mode < 2; ++mode) {
        /* mode 0: waiting long prompt (starts queued behind an active short request)
         * mode 1: paused long prompt (runs chunk 0 first, then yields to short replenishment) */
        g_w.reset_all();
        ServerState st;
        server_state_init(&st, make_test_cfg(NULL, 1024u, 4u, 16u));
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "fair worker create");

        int sv_long[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_long) == 0, "sp long");
        std::atomic<bool> long_done{false};
        std::string long_resp;

        if (mode == 0) {
            /* Hold a first short request on its single chunk so Long AND Short#1 are BOTH waiting
             * in ready_queue when Short#0 finishes. */
            g_w.pause_on_any_chunk.store(true);
            g_w.hit_chunk0.store(false);
            g_w.release_chunk0.store(false);
            int sv_s0[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_s0) == 0, "sp s0");
            HttpRequest hs0 = make_chat_req(90u, 128u, false);
            CHECK(admit_chat_completion(&st, sv_s0[1], &hs0), "admit s0");
            http_request_free(&hs0);
            while (!g_w.hit_chunk0.load()) usleep(2000);

            HttpRequest hl = make_chat_req(50u, 4096u, false);
            CHECK(admit_chat_completion(&st, sv_long[1], &hl), "admit waiting long");
            http_request_free(&hl);

            /* Release s0 after queuing first replenishment short below! */
            std::thread long_reader([&]() {
                long_resp = read_all_and_close(sv_long[0]);
                long_done.store(true);
            });

            int sv_cur[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_cur) == 0, "sp cur");
            HttpRequest h1 = make_chat_req(100u, 128u, false);
            CHECK(admit_chat_completion(&st, sv_cur[1], &h1), "admit first repl short");
            http_request_free(&h1);

            g_w.pause_on_any_chunk.store(false);
            g_w.release_chunk0.store(true);
            (void)read_all_and_close(sv_s0[0]);

            /* Keep replenishing a fresh short request as each completes (up to 80 shorts)
             * until Long finishes; Long MUST finish well before the replenishment cap! */
            int shorts_done = 0;
            int long_finished_at = -1;
            for (int k = 1; k <= 80; ++k) {
                /* Always enqueue next short BEFORE reading current short so ready_queue is continuously loaded! */
                int sv_next[2] = { -1, -1 };
                if (k < 80) {
                    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_next) == 0, "sp next");
                    HttpRequest hn = make_chat_req(100u + (uint32_t)k, 128u, false);
                    CHECK(admit_chat_completion(&st, sv_next[1], &hn), "admit next repl short");
                    http_request_free(&hn);
                }
                std::string rs = read_all_and_close(sv_cur[0]);
                CHECK(rs.find("200 OK") != std::string::npos, "repl short 200");
                shorts_done++;
                if (long_done.load() && long_finished_at < 0) long_finished_at = shorts_done;
                sv_cur[0] = sv_next[0];
                sv_cur[1] = sv_next[1];
                if (long_done.load() && sv_cur[0] >= 0) {
                    (void)read_all_and_close(sv_cur[0]);
                    break;
                }
            }
            long_reader.join();
            CHECK(long_done.load(), "waiting 4096-tok prompt completed under continuous short replenishment");
            CHECK(long_resp.find("tok_54096") != std::string::npos, "waiting long prompt exact output");
            CHECK(long_finished_at > 0 && long_finished_at <= 72,
                  "waiting long prompt finished within bounded short burst (<= 8 chunks * 8 bypasses)");
        } else {
            /* mode 1: Long starts chunk 0 first, yields to Short#1, then continuous replenishment runs. */
            g_w.pause_after_chunk0.store(true);
            g_w.hit_chunk0.store(false);
            g_w.release_chunk0.store(false);

            HttpRequest hl = make_chat_req(51u, 4096u, false);
            CHECK(admit_chat_completion(&st, sv_long[1], &hl), "admit paused long");
            http_request_free(&hl);
            while (!g_w.hit_chunk0.load()) usleep(2000);

            std::thread long_reader([&]() {
                long_resp = read_all_and_close(sv_long[0]);
                long_done.store(true);
            });

            int sv_cur[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_cur) == 0, "sp cur p");
            HttpRequest h1 = make_chat_req(200u, 128u, false);
            CHECK(admit_chat_completion(&st, sv_cur[1], &h1), "admit first repl short p");
            http_request_free(&h1);

            g_w.pause_after_chunk0.store(false);
            g_w.release_chunk0.store(true);

            int shorts_done = 0;
            int long_finished_at = -1;
            for (int k = 1; k <= 80; ++k) {
                int sv_next[2] = { -1, -1 };
                if (k < 80) {
                    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_next) == 0, "sp next p");
                    HttpRequest hn = make_chat_req(200u + (uint32_t)k, 128u, false);
                    CHECK(admit_chat_completion(&st, sv_next[1], &hn), "admit next repl short p");
                    http_request_free(&hn);
                }
                std::string rs = read_all_and_close(sv_cur[0]);
                CHECK(rs.find("200 OK") != std::string::npos, "repl short p 200");
                shorts_done++;
                if (long_done.load() && long_finished_at < 0) long_finished_at = shorts_done;
                sv_cur[0] = sv_next[0];
                sv_cur[1] = sv_next[1];
                if (long_done.load() && sv_cur[0] >= 0) {
                    (void)read_all_and_close(sv_cur[0]);
                    break;
                }
            }
            long_reader.join();
            CHECK(long_done.load(), "paused 4096-tok prompt completed under continuous short replenishment");
            CHECK(long_resp.find("tok_55096") != std::string::npos, "paused long prompt exact output");
            CHECK(st.prefill_preemptions >= 1u, "paused long prompt yielded cleanly");
            CHECK(long_finished_at > 0 && long_finished_at <= 64,
                  "paused long prompt finished within bounded short burst (<= 7 rem chunks * 8 bypasses)");
        }

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        server_state_cleanup_slots_and_queues(&st);
    }
    return 0;
}

/* Finding 3: Replies > 1,920 tokens wrap the 2,048-row raw SWA ring; lightweight boundary checkpoint
 * saved before decode MUST preserve full prompt reuse on BOTH direct continuation AND A -> B -> A switch! */
int run_long_decode_boundary_checkpoint_test()
{
    g_w.reset_all();
    g_w.mock_decode_tokens = 2050u; /* > 1,920 -> wraps 2,048-row raw SWA ring completely! */

    ServerState st;
    server_state_init(&st, make_test_cfg(NULL, 1024u, 4u, 8u));
    snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
    st.ready = true;

    pthread_t tid;
    CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "ckpt worker create");

    /* 1. Direct continuation: Session A (1024 tok) generates 2050 tokens (seq_pos -> 3073, raw floor 1025 > 896),
     *    then Turn A2 (1088 tok) arrives -> MUST recover boundary checkpoint and reuse all 1024 tokens! */
    int sv1[2], sv2[2], svb[2], sv3[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv1) == 0, "sp ckpt1");
    HttpRequest h1 = make_chat_req(7u, 1024u, false, 2050u);
    CHECK(admit_chat_completion(&st, sv1[1], &h1), "admit A1");
    http_request_free(&h1);
    std::string r1 = read_all_and_close(sv1[0]);
    CHECK(r1.find("200 OK") != std::string::npos, "A1 200 OK");
    CHECK(g_w.ckpt_saves >= 1u, "boundary checkpoint saved before decode");
    CHECK(g_w.raw_ring_valid_from > (1024u - DS41_ATTN_SWA_WINDOW), "2050-tok decode actually wrapped live raw ring!");

    g_w.mock_decode_tokens = 2050u;
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv2) == 0, "sp ckpt2");
    HttpRequest h2 = make_chat_req(7u, 1088u, false, 2050u);
    CHECK(admit_chat_completion(&st, sv2[1], &h2), "admit A2");
    http_request_free(&h2);
    std::string r2 = read_all_and_close(sv2[0]);
    CHECK(r2.find("\"cached_tokens\":1024") != std::string::npos,
          "direct continuation after 2050-tok decode reused all 1024 prompt tokens via boundary checkpoint");
    CHECK(g_w.ckpt_restores >= 1u, "boundary checkpoint restored on direct continuation");

    /* 2. A -> B -> A switch after a 2050-tok decode on A2 (seq_pos -> 3137, wrapped again!):
     *    Session B runs -> park_active_slot MUST recover A2 via boundary checkpoint and park 1088 tok!
     *    Then Turn A3 (1152 tok) arrives -> MUST restore parked A2 and reuse all 1088 tokens! */
    g_w.mock_decode_tokens = 1u;
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svb) == 0, "sp ckptB");
    HttpRequest hb = make_chat_req(8u, 256u, false, 8u);
    CHECK(admit_chat_completion(&st, svb[1], &hb), "admit B");
    http_request_free(&hb);
    CHECK(read_all_and_close(svb[0]).find("200 OK") != std::string::npos, "B 200 OK");
    CHECK(g_w.ckpt_restores >= 2u, "park_active_slot restored boundary checkpoint before snapshotting A2");

    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv3) == 0, "sp ckpt3");
    HttpRequest h3 = make_chat_req(7u, 1152u, false, 8u);
    CHECK(admit_chat_completion(&st, sv3[1], &h3), "admit A3");
    http_request_free(&h3);
    std::string r3 = read_all_and_close(sv3[0]);
    CHECK(r3.find("\"cached_tokens\":1088") != std::string::npos,
          "A -> B -> A switch after 2050-tok decode reused all 1088 prompt tokens!");

    pthread_mutex_lock(&st.mu);
    st.stopping = true;
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(tid, NULL);
    server_state_cleanup_slots_and_queues(&st);
    return 0;
}

/* Finding 4: If --kv-park-dir disappears/fails mid-run, enforce_park_ram_budget MUST evict
 * replaceable completed RAM snapshots down to budget, expose spill failures in /health,
 * and suppress further voluntary preemption while storage is degraded. */
int run_disk_spill_failure_budget_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_faildir_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);
    g_w.reset_all();

    ServerState st;
    server_state_init(&st, make_test_cfg(park_dir, 0u, 4u, 8u));
    snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
    st.ready = true;

    pthread_t tid;
    CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "faildir worker create");

    /* Remove park_dir AFTER startup validation to simulate mid-run disk failure/ENOSPC! */
    CHECK(rmdir(park_dir) == 0, "remove park_dir mid-run");

    for (uint32_t t = 1u; t <= 4u; ++t) {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp fd");
        HttpRequest hr = make_chat_req(t, 512u, false);
        CHECK(admit_chat_completion(&st, sv[1], &hr), "admit fd");
        http_request_free(&hr);
        CHECK(read_all_and_close(sv[0]).find("200 OK") != std::string::npos, "req 200 despite broken park dir");
    }

    CHECK(st.kv_disk_spill_failures >= 3u, "spill failures counted on broken park dir");
    CHECK(st.kv_parked_bytes == 0u, "replaceable completed RAM snapshots evicted down to 0 MiB budget!");
    CHECK(st.kv_disk_degraded, "kv_disk_degraded flag active");
    CHECK(!st.kv_park_over_budget, "RAM stays within budget after evicting replaceable sessions");

    /* While storage is degraded, voluntary preemption MUST be suppressed! */
    g_w.pause_after_chunk0.store(true);
    g_w.hit_chunk0.store(false);
    g_w.release_chunk0.store(false);
    const uint64_t pree_before = st.prefill_preemptions;

    int sv_l[2], sv_s[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_l) == 0, "sp l");
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_s) == 0, "sp s");
    HttpRequest hl = make_chat_req(20u, 2048u, false);
    CHECK(admit_chat_completion(&st, sv_l[1], &hl), "admit l");
    http_request_free(&hl);
    while (!g_w.hit_chunk0.load()) usleep(2000);

    HttpRequest hs = make_chat_req(21u, 128u, false);
    CHECK(admit_chat_completion(&st, sv_s[1], &hs), "admit s");
    http_request_free(&hs);
    g_w.pause_after_chunk0.store(false);
    g_w.release_chunk0.store(true);

    CHECK(read_all_and_close(sv_l[0]).find("200 OK") != std::string::npos, "l completed");
    CHECK(read_all_and_close(sv_s[0]).find("200 OK") != std::string::npos, "s completed");
    CHECK(st.prefill_preemptions == pree_before, "voluntary preemption suppressed while park dir degraded");

    int svh[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "sp h");
    handle_health(svh[1], &st);
    close(svh[1]);
    std::string hresp = read_all_and_close(svh[0]);
    CHECK(hresp.find("\"kv_disk_spill_failures\":0") == std::string::npos, "health exposes non-zero spill failures");
    CHECK(hresp.find("\"kv_park_over_budget\":false") != std::string::npos, "health exposes kv_park_over_budget");

    pthread_mutex_lock(&st.mu);
    st.stopping = true;
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(tid, NULL);
    server_state_cleanup_slots_and_queues(&st);
    return 0;
}

} /* namespace */

int main(void)
{
    if (run_preemption_and_disk_park_test() != 0) return 1;
    if (run_quarantine_drain_test() != 0) return 1;
    if (run_short_replenishment_fairness_test() != 0) return 1;
    if (run_long_decode_boundary_checkpoint_test() != 0) return 1;
    if (run_disk_spill_failure_budget_test() != 0) return 1;
    printf("test_ds41_server: ALL PASS (queue+429, preemption+disk, quarantine drain, short-replenish fairness, 2K-decode boundary ckpt, disk-fail RAM cap)\n");
    return 0;
}

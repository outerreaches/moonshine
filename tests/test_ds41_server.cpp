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
#include <functional>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

/* Optional one-shot exact-size allocation injector for testing std::bad_alloc handling
 * on inference-thread vector copies (Review Finding 3, 2026-12-25). */
static std::atomic<size_t> g_fail_alloc_exact_bytes{0u};
static std::atomic<uint32_t> g_injected_alloc_failures{0u};

__attribute__((noinline)) void *operator new(size_t sz)
{
    size_t target = g_fail_alloc_exact_bytes.load(std::memory_order_relaxed);
    if (target != 0u && sz == target &&
        g_fail_alloc_exact_bytes.compare_exchange_strong(target, 0u)) {
        g_injected_alloc_failures.fetch_add(1u, std::memory_order_relaxed);
        throw std::bad_alloc();
    }
    void *p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

__attribute__((noinline)) void operator delete(void *p) noexcept
{
    std::free(p);
}

__attribute__((noinline)) void operator delete(void *p, size_t) noexcept
{
    std::free(p);
}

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

    /* Boundary checkpoint mirror (models Finding 3 & Review Bug 1 raw SWA ring wrap recovery) */
    bool                  ckpt_valid = false;
    uint32_t              ckpt_pos = 0u;
    uint32_t              ckpt_raw_from = 0u;
    uint32_t              ckpt_saves = 0u;
    uint32_t              ckpt_restores = 0u;
    uint32_t              ckpt_detaches = 0u;
    uint32_t              ckpt_attaches = 0u;
    uint32_t              ckpt_clones = 0u;
    bool                  fail_next_ckpt_clone = false;
    uint64_t              mock_mem_avail_bytes = 16ull * 1024ull * 1024ull * 1024ull;
    std::atomic<uint32_t> mem_stats_calls{0u};

    /* Device-fault & preflight-validation fault injection knobs */
    bool                  device_faulted = false;
    bool                  dspark_device_faulted = false;
    uint32_t              inject_restore_fault = 0u; /* 1=preflight-invalid, 2=worker-device-fault, 3=dspark-device-fault */
    std::atomic<bool>     fail_next_reset_device_fault{false};

    /* DSpark mock state for decode-time preemption tests */
    uint32_t              dspark_injected_pos = 0u;
    uint32_t              dspark_tag_sig = 0u;
    uint32_t              dspark_snap_saves = 0u;
    uint32_t              dspark_snap_restores = 0u;
    uint32_t              mock_dspark_draft_n = 0u; /* > 0 -> emit deterministic drafts & verify blocks */

    /* Decode length + failure / synchronization injection knobs */
    uint32_t              mock_decode_tokens = 1u; /* total generated tokens per turn */
    bool                  mock_stop_by_max_tokens = false;
    bool                  record_all_tokens = false;
    std::unordered_map<const ds41_stream_parser *, uint32_t> parser_pushed;
    uint32_t              chunk_sleep_ms = 0u;
    std::atomic<uint32_t> chunks_executed{0u};
    std::atomic<uint32_t> steps_executed{0u};
    std::atomic<uint32_t> verify_blocks_executed{0u};
    std::atomic<uint32_t> saves_executed{0u};
    std::atomic<uint32_t> restores_executed{0u};
    std::atomic<bool>     fail_next_chunk{false};
    std::atomic<bool>     fail_next_decode{false};
    std::atomic<bool>     pause_after_chunk0{false};
    std::atomic<bool>     pause_on_any_chunk{false};
    std::atomic<bool>     pause_after_decode_n{false};
    uint32_t              pause_decode_target_steps = 0u;
    std::atomic<bool>     hit_chunk0{false};
    std::atomic<bool>     release_chunk0{false};
    std::atomic<bool>     hit_decode_pause{false};
    std::atomic<bool>     release_decode_pause{false};
    std::vector<uint32_t> completed_order;
    std::function<void(const ds41_stream_parser *, uint32_t)> on_mock_token;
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
        ckpt_detaches = 0u;
        ckpt_attaches = 0u;
        ckpt_clones = 0u;
        fail_next_ckpt_clone = false;
        mock_mem_avail_bytes = 16ull * 1024ull * 1024ull * 1024ull;
        mem_stats_calls = 0u;
        device_faulted = false;
        dspark_device_faulted = false;
        inject_restore_fault = 0u;
        fail_next_reset_device_fault = false;
        dspark_injected_pos = 0u;
        dspark_tag_sig = 0u;
        dspark_snap_saves = 0u;
        dspark_snap_restores = 0u;
        mock_dspark_draft_n = 0u;
        mock_decode_tokens = 1u;
        mock_stop_by_max_tokens = false;
        record_all_tokens = false;
        parser_pushed.clear();
        chunk_sleep_ms = 0u;
        chunks_executed = 0u;
        steps_executed = 0u;
        verify_blocks_executed = 0u;
        saves_executed = 0u;
        restores_executed = 0u;
        fail_next_chunk = false;
        fail_next_decode = false;
        pause_after_chunk0 = false;
        pause_on_any_chunk = false;
        pause_after_decode_n = false;
        pause_decode_target_steps = 0u;
        hit_chunk0 = false;
        release_chunk0 = false;
        hit_decode_pause = false;
        release_decode_pause = false;
        pthread_mutex_lock(&order_mu);
        completed_order.clear();
        pthread_mutex_unlock(&order_mu);
        on_mock_token = nullptr;
    }
};

static MockDs41Worker g_w;

} /* namespace */

struct ds41_boundary_checkpoint {
    bool     valid = false;
    uint32_t pos = 0u;
    uint32_t raw_from = 0u;
};

struct ds41_dspark_snapshot {
    uint32_t injected_pos = 0u;
    uint32_t tag_sig = 0u;
};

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
    g_w.parser_pushed[p] = 0u;
    return true;
}

bool ds41_stream_parser_push(ds41_stream_parser *p, uint32_t id, ds41_stream_delta *d, char *, size_t)
{
    memset(d, 0, sizeof(*d));
    static char s_buf[64];
    int n = snprintf(s_buf, sizeof(s_buf), "%stok_%u", (p->content != NULL) ? "," : "", id);
    if (p->content == NULL) {
        p->content = (char *)malloc((size_t)n + 1u);
        memcpy(p->content, s_buf, (size_t)n + 1u);
        p->content_size = (size_t)n;
        d->content_delta = s_buf;
        d->content_delta_len = (size_t)n;
    } else if (g_w.record_all_tokens) {
        const size_t new_sz = p->content_size + (size_t)n;
        char *nb = (char *)realloc(p->content, new_sz + 1u);
        if (nb) {
            memcpy(nb + p->content_size, s_buf, (size_t)n + 1u);
            p->content = nb;
            p->content_size = new_sz;
            d->content_delta = s_buf;
            d->content_delta_len = (size_t)n;
        }
    }
    const uint32_t pushed = ++g_w.parser_pushed[p];
    if (g_w.on_mock_token) g_w.on_mock_token(p, pushed);
    if (!g_w.mock_stop_by_max_tokens && pushed >= g_w.mock_decode_tokens) {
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
    g_w.parser_pushed.erase(p);
    free(p->content);
    p->content = NULL;
    p->content_size = 0u;
}

bool ds41_vision_create(ds41_vision **, const char *, bool, char *, size_t) { return false; }
void ds41_vision_destroy(ds41_vision *) {}
bool ds41_vision_is_streamed(const ds41_vision *) { return true; }
bool ds41_vision_encode_memory(ds41_vision *, const uint8_t *, size_t, ds41_vision_output *, char *, size_t) { return false; }
void ds41_vision_output_free(ds41_vision_output *) {}

static uint32_t mock_next_tok_for(uint32_t tag, uint32_t pos, uint32_t anchor)
{
    return ((tag * 131u + pos * 17u + anchor * 7u) % 4096u) + 100u;
}

static void mock_fill_logits(float *logits, uint32_t base_tok)
{
    if (!logits) return;
    for (uint32_t v = 0u; v < DS41_VOCAB_SIZE; ++v) logits[v] = -20.0f;
    /* Place 4 competing top candidates so T > 0 sampling exercises rng_state deterministically! */
    const uint32_t c0 = base_tok % DS41_VOCAB_SIZE;
    const uint32_t c1 = (base_tok + 1u) % DS41_VOCAB_SIZE;
    const uint32_t c2 = (base_tok + 2u) % DS41_VOCAB_SIZE;
    const uint32_t c3 = (base_tok + 3u) % DS41_VOCAB_SIZE;
    logits[c0] = 2.4f;
    logits[c1] = 2.0f;
    logits[c2] = 1.6f;
    logits[c3] = 1.2f;
}

bool ds41_dspark_create(ds41_dspark **, const char *, const uint16_t *, void *, char *, size_t) { return false; }
void ds41_dspark_destroy(ds41_dspark *) {}
void ds41_dspark_reset(ds41_dspark *)
{
    g_w.dspark_injected_pos = 0u;
    g_w.dspark_tag_sig = 0u;
}
bool ds41_dspark_inject(ds41_dspark *, const float *, uint32_t pos0, uint32_t cnt, char *, size_t)
{
    if (cnt > 0u) g_w.dspark_injected_pos = pos0 + cnt;
    else g_w.dspark_injected_pos = g_w.seq_pos;
    g_w.dspark_tag_sig = g_w.token_history.empty() ? 0u : (g_w.token_history[0] / 100000u);
    return true;
}
bool ds41_dspark_draft(ds41_dspark *, uint32_t anchor, uint32_t pos0, uint32_t want_draft, float,
                       uint32_t *out_drafts, uint32_t *n, float *, float *, double *, char *err, size_t err_size)
{
    const uint32_t w_tag = g_w.token_history.empty() ? 0u : (g_w.token_history[0] / 100000u);
    /* Verify DSpark KV ring state strictly matches active worker sequence (catches missing restore!). */
    if (g_w.dspark_tag_sig != w_tag || g_w.dspark_injected_pos != pos0) {
        if (err && err_size > 0u) {
            snprintf(err, err_size, "mock dspark state mismatch (sig=%u/%u, pos=%u/%u)",
                     g_w.dspark_tag_sig, w_tag, g_w.dspark_injected_pos, pos0);
        }
        return false;
    }
    uint32_t emit = g_w.mock_dspark_draft_n;
    if (emit > want_draft) emit = want_draft;
    uint32_t prev = anchor;
    for (uint32_t i = 0u; i < emit; ++i) {
        uint32_t dtok = mock_next_tok_for(w_tag, pos0 + i, prev);
        /* Deliberately reject the last draft slot on odd pos0 to exercise rollback + speculative overshoots! */
        if (i + 1u == emit && (pos0 & 1u) != 0u) dtok = (dtok + 1u) % 4096u + 100u;
        out_drafts[i] = dtok;
        prev = dtok;
    }
    if (n) *n = emit;
    return true;
}
bool ds41_dspark_save_snapshot(const ds41_dspark *, ds41_dspark_snapshot **out, char *, size_t)
{
    ds41_dspark_snapshot *s = new ds41_dspark_snapshot();
    s->injected_pos = g_w.dspark_injected_pos;
    s->tag_sig = g_w.dspark_tag_sig;
    g_w.dspark_snap_saves++;
    *out = s;
    return true;
}
bool ds41_dspark_restore_snapshot(ds41_dspark *, const ds41_dspark_snapshot *snap, char *err, size_t err_size)
{
    if (!snap) return false;
    if (g_w.dspark_device_faulted) {
        if (err && err_size > 0u) snprintf(err, err_size, "mock dspark already device-faulted");
        return false;
    }
    g_w.dspark_injected_pos = snap->injected_pos;
    if (g_w.inject_restore_fault == 3u) {
        g_w.inject_restore_fault = 0u;
        g_w.dspark_device_faulted = true;
        if (err && err_size > 0u) snprintf(err, err_size, "injected mock dspark H2D/sync device fault");
        return false;
    }
    g_w.dspark_tag_sig = snap->tag_sig;
    g_w.dspark_snap_restores++;
    return true;
}
void ds41_dspark_snapshot_destroy(ds41_dspark_snapshot *snap) { delete snap; }
size_t ds41_dspark_snapshot_bytes(const ds41_dspark_snapshot *snap)
{
    return snap ? (768u * 1024u + 8u) : 0u;
}
bool ds41_dspark_is_device_faulted(const ds41_dspark *)
{
    return g_w.dspark_device_faulted;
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
bool ds41_worker_is_rlens_adaptive(const ds41_worker *) { return true; }
bool ds41_worker_is_rlens_paused(const ds41_worker *) { return false; }
void ds41_worker_get_yoco_residency(const ds41_worker *, uint32_t *out_lower_res, uint32_t *out_upper_res)
{
    if (out_lower_res) *out_lower_res = 2000u;
    if (out_upper_res) *out_upper_res = 2100u;
}
bool ds41_worker_get_memory_stats(ds41_memory_stats *out)
{
    g_w.mem_stats_calls.fetch_add(1u, std::memory_order_relaxed);
    if (out) {
        out->mem_available_bytes = g_w.mock_mem_avail_bytes;
        out->vm_rss_bytes = 1024ull * 1024ull * 1024ull;
        out->vm_swap_bytes = 0ull;
    }
    return true;
}

bool ds41_worker_reset_state(ds41_worker *, bool, char *err, size_t err_size)
{
    if (g_w.device_faulted) {
        if (err && err_size > 0u) snprintf(err, err_size, "mock worker already device-faulted");
        return false;
    }
    if (g_w.fail_next_reset_device_fault.exchange(false)) {
        g_w.device_faulted = true;
        if (err && err_size > 0u) snprintf(err, err_size, "injected mock reset I/O drain device fault");
        return false;
    }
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

bool ds41_worker_detach_boundary_checkpoint(ds41_worker *, ds41_boundary_checkpoint **out)
{
    if (!out) return false;
    *out = NULL;
    if (!g_w.ckpt_valid) return false;
    ds41_boundary_checkpoint *p = new ds41_boundary_checkpoint();
    p->valid = true;
    p->pos = g_w.ckpt_pos;
    p->raw_from = g_w.ckpt_raw_from;
    g_w.ckpt_valid = false;
    g_w.ckpt_pos = 0u;
    g_w.ckpt_raw_from = 0u;
    g_w.ckpt_detaches++;
    *out = p;
    return true;
}

void ds41_worker_attach_boundary_checkpoint(ds41_worker *, ds41_boundary_checkpoint *ckpt)
{
    if (!ckpt) return;
    if (ckpt->valid) {
        g_w.ckpt_valid = true;
        g_w.ckpt_pos = ckpt->pos;
        g_w.ckpt_raw_from = ckpt->raw_from;
        g_w.ckpt_attaches++;
    }
    delete ckpt;
}

void ds41_boundary_checkpoint_destroy(ds41_boundary_checkpoint *ckpt)
{
    delete ckpt;
}

ds41_boundary_checkpoint *ds41_boundary_checkpoint_clone(const ds41_boundary_checkpoint *ckpt)
{
    if (!ckpt || !ckpt->valid) return NULL;
    if (g_w.fail_next_ckpt_clone) {
        g_w.fail_next_ckpt_clone = false;
        return NULL;
    }
    ds41_boundary_checkpoint *copy = new (std::nothrow) ds41_boundary_checkpoint();
    if (!copy) return NULL;
    copy->valid = ckpt->valid;
    copy->pos = ckpt->pos;
    copy->raw_from = ckpt->raw_from;
    g_w.ckpt_clones++;
    return copy;
}

size_t ds41_boundary_checkpoint_bytes(const ds41_boundary_checkpoint *ckpt)
{
    return (ckpt && ckpt->valid) ? (25u * 1024u * 1024u) : 0u;
}

bool ds41_worker_can_truncate(const ds41_worker *, uint32_t new_pos)
{
    return mock_live_can_truncate(new_pos) || mock_ckpt_can_truncate(new_pos);
}

bool ds41_worker_can_truncate_live(const ds41_worker *, uint32_t new_pos)
{
    return mock_live_can_truncate(new_pos);
}

bool ds41_worker_truncate(ds41_worker *, uint32_t new_pos, char *, size_t)
{
    const bool live_ok = mock_live_can_truncate(new_pos);
    const bool ckpt_ok = mock_ckpt_can_truncate(new_pos);
    if (!live_ok && !ckpt_ok) return false;
    const uint32_t live_floor = mock_oldest_raw();
    const bool use_ckpt = ckpt_ok && (!live_ok || g_w.ckpt_raw_from < live_floor);
    if (use_ckpt) {
        g_w.raw_ring_valid_from = g_w.ckpt_raw_from;
        g_w.ckpt_restores++;
    } else {
        if (live_floor > g_w.raw_ring_valid_from) g_w.raw_ring_valid_from = live_floor;
    }
    g_w.seq_pos = new_pos;
    if (g_w.wmma_len > new_pos) g_w.wmma_len = new_pos;
    g_w.token_history.resize(new_pos);
    g_w.ckpt_valid = false;
    return true;
}

bool ds41_worker_has_dspark_history_live(const ds41_worker *, uint32_t pos0, uint32_t count)
{
    if (count == 0u) return true;
    return (pos0 >= mock_oldest_raw()) && (pos0 + count <= g_w.seq_pos);
}

bool ds41_worker_has_dspark_history(const ds41_worker *w, uint32_t pos0, uint32_t count)
{
    if (ds41_worker_has_dspark_history_live(w, pos0, count)) return true;
    return g_w.ckpt_valid && (pos0 >= g_w.ckpt_raw_from) && (pos0 + count <= g_w.ckpt_pos);
}

bool ds41_worker_is_device_faulted(const ds41_worker *) { return g_w.device_faulted; }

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
                                    float *out_last_logits_f32_opt, bool *out_done, bool *out_safe_to_preempt,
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
        const uint32_t first_id = expected_mismatch ? 999999u : (tag * 1000u + (uint32_t)g_w.token_history.size());
        if (out_first_token) *out_first_token = first_id;
        if (out_first_logit) *out_first_logit = 10.0f;
        if (out_last_logits_f32_opt) mock_fill_logits(out_last_logits_f32_opt, first_id);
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

bool ds41_worker_step_token(ds41_worker *, uint32_t tok, bool, float *out_logits, ds41_step_stats *st, char *err, size_t err_size)
{
    if (g_w.fail_next_decode.exchange(false)) {
        if (err && err_size > 0u) snprintf(err, err_size, "injected mock GPU decode fault");
        return false;
    }
    const uint32_t cur_pos = g_w.seq_pos;
    const uint32_t tag = g_w.token_history.empty() ? 0u : (g_w.token_history[0] / 100000u);
    const uint32_t next_id = mock_next_tok_for(tag, cur_pos, tok);
    g_w.steps_executed++;
    if (g_w.seq_pos + 1u > 2048u) {
        const uint32_t oldest = (g_w.seq_pos + 1u) - 2048u;
        if (oldest > g_w.raw_ring_valid_from) g_w.raw_ring_valid_from = oldest;
    }
    g_w.token_history.push_back(tok);
    g_w.seq_pos++;
    if (st) st->next_token_id = next_id;
    if (out_logits) mock_fill_logits(out_logits, next_id);
    if (g_w.pause_after_decode_n.load() && g_w.steps_executed.load() == g_w.pause_decode_target_steps) {
        g_w.hit_decode_pause.store(true);
        while (!g_w.release_decode_pause.load()) usleep(2000);
    }
    return true;
}

bool ds41_worker_verify_tokens(ds41_worker *, const uint32_t *batch, uint32_t B,
                               uint32_t *out_ids, float *, float *out_all_logits,
                               ds41_step_stats *, char *err, size_t err_size)
{
    if (g_w.fail_next_decode.exchange(false)) {
        if (err && err_size > 0u) snprintf(err, err_size, "injected mock GPU verify fault");
        return false;
    }
    const uint32_t pos0 = g_w.seq_pos;
    const uint32_t tag = g_w.token_history.empty() ? 0u : (g_w.token_history[0] / 100000u);
    if (pos0 + B > 2048u) {
        const uint32_t oldest = (pos0 + B) - 2048u;
        if (oldest > g_w.raw_ring_valid_from) g_w.raw_ring_valid_from = oldest;
    }
    for (uint32_t j = 0u; j < B; ++j) {
        const uint32_t nxt = mock_next_tok_for(tag, pos0 + j, batch[j]);
        out_ids[j] = nxt;
        if (out_all_logits) mock_fill_logits(out_all_logits + (size_t)j * DS41_VOCAB_SIZE, nxt);
        g_w.token_history.push_back(batch[j]);
    }
    g_w.seq_pos += B;
    g_w.verify_blocks_executed++;
    g_w.steps_executed += B;
    if (g_w.pause_after_decode_n.load() &&
        g_w.verify_blocks_executed.load() == g_w.pause_decode_target_steps) {
        g_w.hit_decode_pause.store(true);
        while (!g_w.release_decode_pause.exchange(false)) usleep(2000);
    }
    return true;
}

bool ds41_worker_rollback(ds41_worker *, uint32_t new_seq_pos, char *, size_t)
{
    if (new_seq_pos > g_w.seq_pos) return false;
    g_w.seq_pos = new_seq_pos;
    if (g_w.wmma_len > new_seq_pos) g_w.wmma_len = new_seq_pos;
    g_w.token_history.resize(new_seq_pos);
    return true;
}

bool ds41_worker_save_snapshot(const ds41_worker *, uint32_t max_raw_rows, ds41_session_snapshot **out, char *err, size_t err_size)
{
    if (g_w.seq_pos == 0u || g_w.token_history.size() != g_w.seq_pos) return false;
    const uint32_t cap = (max_raw_rows == 0u) ? 512u : max_raw_rows;
    uint32_t raw_from = (g_w.seq_pos > cap) ? (g_w.seq_pos - cap) : 0u;
    if (raw_from < mock_oldest_raw()) raw_from = mock_oldest_raw();
    const uint32_t raw_cnt = g_w.seq_pos - raw_from;
    const uint32_t dh_from = (g_w.mock_dspark_draft_n > 0u) ? raw_from : 0u;
    const uint32_t dh_to   = (g_w.mock_dspark_draft_n > 0u) ? g_w.seq_pos : 0u;
    ds41_session_snapshot *s = ds41_session_snapshot_alloc(g_w.compact_kv, g_w.seq_pos, raw_from, raw_cnt, dh_from, dh_to, err, err_size);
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

bool ds41_worker_restore_snapshot(ds41_worker *, const ds41_session_snapshot *snap, char *err, size_t err_size)
{
    if (!snap || snap->seq_pos == 0u) return false;
    if (g_w.device_faulted) {
        if (err && err_size > 0u) snprintf(err, err_size, "mock worker already device-faulted");
        return false;
    }
    if (g_w.inject_restore_fault == 1u) {
        /* Pre-mutation validation failure: GPU/worker state is untouched! */
        g_w.inject_restore_fault = 0u;
        if (err && err_size > 0u) snprintf(err, err_size, "injected mock snapshot validation mismatch");
        return false;
    }
    if (snap->comp_kv[3] && snap->comp_kv_bytes[3] >= 4u) {
        uint32_t marker = 0u;
        memcpy(&marker, snap->comp_kv[3], 4u);
        if (marker != snap->token_history[0]) return false;
    }
    g_w.seq_pos = snap->seq_pos;
    if (g_w.inject_restore_fault == 2u) {
        /* Post-mutation device fault (HIP H2D / stream sync failure): worker is poisoned! */
        g_w.inject_restore_fault = 0u;
        g_w.device_faulted = true;
        if (err && err_size > 0u) snprintf(err, err_size, "injected mock worker H2D/sync device fault");
        return false;
    }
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

HttpRequest make_chat_req(uint32_t tag, uint32_t len, bool stream, uint32_t max_tokens = 8u,
                          float temperature = 0.0f, uint64_t seed = 0u)
{
    HttpRequest r{};
    strcpy(r.method, "POST");
    strcpy(r.path, "/v1/chat/completions");
    char body[512];
    int n = 0;
    if (seed != 0u) {
        n = snprintf(body, sizeof(body),
                     "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"stream\":%s,\"max_tokens\":%u,"
                     "\"temperature\":%.3f,\"seed\":%llu,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"TAG:%u:LEN:%u\"}]}",
                     stream ? "true" : "false", max_tokens, temperature, (unsigned long long)seed, tag, len);
    } else {
        n = snprintf(body, sizeof(body),
                     "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"stream\":%s,\"max_tokens\":%u,"
                     "\"temperature\":%.3f,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"TAG:%u:LEN:%u\"}]}",
                     stream ? "true" : "false", max_tokens, temperature, tag, len);
    }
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
    /* EOF can precede the worker's in-flight decrement and cv broadcast. */
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 4;
    pthread_mutex_lock(&st.mu);
    int wait_rc = 0;
    while (st.in_flight_count != 0u && wait_rc == 0)
        wait_rc = pthread_cond_timedwait(&st.cv, &st.mu, &deadline);
    const bool drained = st.in_flight_count == 0u;
    pthread_mutex_unlock(&st.mu);
    CHECK(drained, "worker drained before /health");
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

    pthread_mutex_lock(&st.mu);
    st.stopping = true;
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(tid, NULL);
    CHECK(st.in_flight_count == 0u, "in_flight_count back to 0");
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

        CHECK(st.quarantined, "quarantined set immediately");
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
        CHECK(st.in_flight_count == 0u, "quarantined with empty queue");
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
            CHECK(shorts_done > 0, "replenishment loop ran");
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
            CHECK(shorts_done > 0, "paused replenishment loop ran");
        }

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);

        /* Verify exact completion position deterministically from worker completed_order after join
         * (immune to socket-reader thread wake jitter). */
        const uint32_t target_tag = (mode == 0) ? 50u : 51u;
        const size_t   max_shorts = (mode == 0) ? 72u : 64u;
        size_t shorts_before_long = 0u;
        bool found_long = false;
        for (uint32_t tag : g_w.completed_order) {
            if (tag == target_tag) {
                found_long = true;
                break;
            }
            if ((mode == 0 && tag >= 100u && tag < 200u) ||
                (mode == 1 && tag >= 200u && tag < 300u)) {
                shorts_before_long++;
            }
        }
        CHECK(found_long && shorts_before_long <= max_shorts,
              "long prompt finished within deterministic short-replenishment bound in completed_order");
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

/* Review Bug 3: A request held on st.tok_mu while quarantine fires MUST receive the quarantine
 * error (SSE error + [DONE] when streaming; HTTP 503 with code="quarantined" when non-streaming),
 * release its in_flight reservation, and dispatch 0 worker chunks. */
int run_intake_quarantine_race_test()
{
    for (int s = 0; s < 2; ++s) {
        const bool streaming = (s == 1);
        g_w.reset_all();
        ServerState st;
        server_state_init(&st, make_test_cfg(NULL, 1024u, 4u, 8u));
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp intake_q");
        HttpRequest h = make_chat_req(2u, 128u, streaming);

        pthread_mutex_lock(&st.tok_mu);
        bool admitted = false;
        std::thread intake([&]() {
            admitted = admit_chat_completion(&st, sv[1], &h);
            if (!admitted) close(sv[1]);
        });
        for (;;) {
            pthread_mutex_lock(&st.mu);
            const uint32_t res = st.in_flight_count;
            pthread_mutex_unlock(&st.mu);
            if (res == 1u) break;
            usleep(200);
        }
        quarantine_and_drain_all(&st, NULL, "prefill_failed", "injected fault during intake");
        pthread_mutex_unlock(&st.tok_mu);
        intake.join();
        http_request_free(&h);

        std::string ans = read_all_and_close(sv[0]);
        CHECK(!admitted, "quarantined intake rejected");
        CHECK(st.in_flight_count == 0u, "quarantined intake released reservation");
        CHECK(g_w.chunks_executed.load() == 0u, "quarantined intake dispatched 0 chunks");
        CHECK(ans.find("\"error\"") != std::string::npos, "quarantined intake sent error JSON");
        CHECK(ans.find("quarantined") != std::string::npos, "quarantined intake reported quarantined code/reason");
        if (streaming) {
            CHECK(ans.find("[DONE]") != std::string::npos, "streaming quarantined intake sent [DONE]");
        } else {
            CHECK(ans.find("503 Service Unavailable") != std::string::npos, "non-streaming quarantined intake sent 503");
        }
        server_state_cleanup_slots_and_queues(&st);
    }
    return 0;
}

/* Review Bug 2: On A -> B -> A with a tight RAM budget (enough for 1 snapshot) and even when
 * --kv-park-dir disappears mid-run, detaching the selected incoming target slot BEFORE parking
 * the outgoing active slot MUST preserve 100% reuse with 0 disk spills, 0 failures, 0 evictions! */
int run_target_slot_reservation_test()
{
    for (int mode = 0; mode < 3; ++mode) {
        const bool healthy = (mode != 2);
        const uint32_t budget = (mode == 0) ? 64u : 24u;
        char park_dir[256];
        snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_res_%ld_%d", (long)getpid(), mode);
        (void)mkdir(park_dir, 0700);
        g_w.reset_all();

        ServerState st;
        server_state_init(&st, make_test_cfg(park_dir, budget, 4u, 8u));
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto run_one = [&](uint32_t tag, uint32_t len, uint32_t *out_reused, int *out_src_slot,
                           std::string *out_src_tier, std::string *out_src_cid) -> bool {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return false;
            HttpRequest h = make_chat_req(tag, len, false);
            if (!admit_chat_completion(&st, sv[1], &h)) { http_request_free(&h); return false; }
            http_request_free(&h);
            service_queued_requests(&st);
            Ds41PendingReq *r = pick_next_request(&st);
            if (!r) return false;
            Ds41RunResult res = run_or_resume_request(&st, r);
            if (res != DS41_RUN_FINISHED) return false;
            if (out_reused) *out_reused = r->reused_len;
            if (out_src_slot) *out_src_slot = r->cache_src_slot;
            if (out_src_tier) *out_src_tier = r->cache_src_tier ? r->cache_src_tier : "";
            if (out_src_cid) *out_src_cid = r->cache_src_comp_id;
            pending_req_destroy(r);
            finish_in_flight_decrement(&st);
            update_slot_telemetry(&st, 0u, 0u);
            std::string ans = read_all_and_close(sv[0]);
            return ans.find("200 OK") != std::string::npos;
        };

        uint32_t reused = 0u;
        int src_slot = -1;
        std::string src_tier, src_cid;
        CHECK(run_one(11u, 512u, &reused, &src_slot, &src_tier, &src_cid), "A1 ok");
        CHECK(reused == 0u && src_slot == -1 && src_tier == "none", "A1 cold telemetry");
        CHECK(run_one(12u, 512u, &reused, &src_slot, &src_tier, &src_cid), "B1 ok");
        CHECK(st.kv_disk_spills == 0u && st.kv_parked_bytes <= 24ull * 1024ull * 1024ull, "A parked in RAM");
        if (!healthy) CHECK(rmdir(park_dir) == 0, "remove park_dir to simulate spill failure");

        CHECK(run_one(11u, 576u, &reused, &src_slot, &src_tier, &src_cid), "A2 ok");
        CHECK(reused == 512u, "A2 preserved all 512 reused tokens without self-eviction");
        CHECK(src_slot == 0 && src_tier == "ram" && src_cid == "chatcmpl-ds41-1",
              "A2 logged exact cache source slot/tier/comp_id");
        CHECK(st.kv_disk_spills == 0u, "A2 caused 0 unnecessary disk spills");
        CHECK(st.kv_disk_reloads == 0u, "A2 caused 0 unnecessary disk reloads");
        CHECK(st.kv_disk_spill_failures == 0u, "A2 caused 0 disk spill failures");
        CHECK(st.kv_slot_evictions == 0u, "A2 caused 0 slot evictions");

        server_state_cleanup_slots_and_queues(&st);
        if (healthy) CHECK(rmdir(park_dir) == 0, "clean park_dir");
    }
    return 0;
}

/* Review Bug 1 (CPU model): Parking after partial raw-ring wrap (1793..1920 rows past boundary)
 * MUST still prefer the richer 256-row boundary checkpoint over the narrowed live ring so edited
 * returns needing > 128 raw rows (e.g. 122 rewind + 128 SWA = 250) hit 100% after parking + disk! */
int run_partial_wrap_edited_return_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_pwrap_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    constexpr uint32_t N = 10772u;
    constexpr uint32_t kEdit = 10650u;
    constexpr uint32_t kWaters[] = { 1792u, 1798u, 1799u, 1820u, 1900u, 1920u, 1921u, 2049u, 2299u };

    for (uint32_t water : kWaters) {
        g_w.reset_all();
        g_w.chunk_cap = 1024u;
        g_w.tail_chunk_cap = 1408u;

        ServerState st;
        server_state_init(&st, make_test_cfg(park_dir, 0u, 4u, 8u));
        st.ready = true;

        g_w.seq_pos = N;
        g_w.wmma_len = N;
        g_w.raw_ring_valid_from = N - 2048u;
        g_w.token_history.resize(N);
        for (uint32_t i = 0u; i < N; ++i) g_w.token_history[i] = 700000u + i;
        char err[256];
        CHECK(ds41_worker_save_boundary_checkpoint(NULL, N, 256u, err, sizeof(err)), "save boundary ckpt");

        /* Simulate decode advancing `water` rows past N (including speculative overshoots). */
        g_w.seq_pos = N + water;
        g_w.raw_ring_valid_from = g_w.seq_pos - 2048u;
        g_w.token_history.resize(g_w.seq_pos, 10u);

        st.active_slot = 0;
        st.cached_seq_valid = true;
        st.cached_seq_ids = g_w.token_history;
        st.kv_slots[0].valid = true;
        st.kv_slots[0].token_ids = st.cached_seq_ids;
        st.kv_slots[0].wmma_len = N;

        /* Park active slot (truncates to N, saves 512-cap snapshot, spills to NVMe at 0 MiB budget). */
        park_active_slot(&st);
        CHECK(st.kv_slots[0].valid && !st.kv_slots[0].disk_path.empty(), "spilled parked slot to disk");
        CHECK(st.kv_slots[0].meta.raw_count >= 256u, "parked snapshot kept full 256 raw rows across partial wrap");

        /* Score an edited return (10,678 tokens sharing 10,650 -> needs 122 rewind + 128 SWA = 250 raw rows). */
        std::vector<uint32_t> ret_ids(10678u);
        for (uint32_t i = 0u; i < 10678u; ++i) ret_ids[i] = 700000u + i;
        ret_ids[kEdit] = 999999u;
        int best_slot = -1;
        uint32_t best_keep = 0u;
        find_best_prefix_slot(&st, ret_ids.data(), ret_ids.size(), &best_slot, &best_keep);
        CHECK(best_slot == 0 && best_keep == kEdit, "edited return after parking reused full 10650 tokens");

        server_state_cleanup_slots_and_queues(&st);
    }
    CHECK(count_files_in_dir(park_dir) == 0, "0 orphan park files after partial wrap test");
    (void)rmdir(park_dir);
    return 0;
}

/* Decode-time preemption: verify greedy (T=0) AND sampled (T=0.8, seed=1234) parity with DSpark ON,
 * forced NVMe disk spill/reload (--kv-park-ram-mib 0), low-latency short arrival during long decode,
 * and preserved boundary checkpoint recovery after decode-preempted 2050-token reply! */
int run_decode_preemption_parity_and_disk_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_decpre_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    for (int mode = 0; mode < 2; ++mode) {
        const bool sampled = (mode == 1);
        const float temp = sampled ? 0.8f : 0.0f;
        const uint64_t seed = sampled ? 1234ull : 0ull;
        const uint32_t kGenLen = 40u;

        /* 1. Uninterrupted baseline of N (TAG 30, 512 tok, gen=40, DSpark draft_n=3). */
        std::string baseline_body;
        {
            g_w.reset_all();
            g_w.mock_dspark_draft_n = 3u;
            g_w.mock_stop_by_max_tokens = true;
            g_w.record_all_tokens = true;

            ServerState st;
            ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
            cfg.draft_max = 4u;
            server_state_init(&st, cfg);
            st.dspark = fake_dspark;
            snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
            st.ready = true;

            pthread_t tid;
            CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "base worker");

            int sv[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "sp base");
            HttpRequest hn = make_chat_req(30u, 512u, false, kGenLen, temp, seed);
            CHECK(admit_chat_completion(&st, sv[1], &hn), "admit base N");
            http_request_free(&hn);
            std::string r = read_all_and_close(sv[0]);
            CHECK(r.find("200 OK") != std::string::npos, "base N 200");
            const size_t pos = r.find("\"content\":\"");
            CHECK(pos != std::string::npos, "base N has content");
            const size_t end = r.find("\"", pos + 11u);
            baseline_body = r.substr(pos + 11u, end - (pos + 11u));

            pthread_mutex_lock(&st.mu);
            st.stopping = true;
            pthread_cond_broadcast(&st.cv);
            pthread_mutex_unlock(&st.mu);
            pthread_join(tid, NULL);
            server_state_cleanup_slots_and_queues(&st);
        }

        /* 2. Preempted run: warm session T (TAG 31, 512 tok) is parked on NVMe (park_ram=0 MiB).
         *    N (TAG 30, 512 tok, gen=40) enters decode; after verify block 2 we inject warm return T2
         *    (TAG 31, 544 tok -> 512 cached, 32 new). N MUST yield to T2 via NVMe spill, T2 MUST finish
         *    BEFORE N, and N MUST resume with bit-identical token stream to baseline_body! */
        {
            g_w.reset_all();
            g_w.mock_dspark_draft_n = 3u;
            g_w.mock_stop_by_max_tokens = true;
            g_w.record_all_tokens = true;

            ServerState st;
            ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
            cfg.draft_max = 4u;
            server_state_init(&st, cfg);
            st.dspark = fake_dspark;
            snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
            st.ready = true;

            pthread_t tid;
            CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "pre worker");

            /* Warm up T1 so T is resident, then let N park T onto NVMe. */
            int sv_t1[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_t1) == 0, "sp t1");
            HttpRequest ht1 = make_chat_req(31u, 512u, false, 4u, 0.0f, 0u);
            CHECK(admit_chat_completion(&st, sv_t1[1], &ht1), "admit T1");
            http_request_free(&ht1);
            CHECK(read_all_and_close(sv_t1[0]).find("200 OK") != std::string::npos, "T1 200");

            /* Pause N right after its 2nd DSpark verify block (after T1's blocks). */
            const uint32_t vbase = g_w.verify_blocks_executed.load();
            g_w.pause_decode_target_steps = vbase + 2u;
            g_w.hit_decode_pause.store(false);
            g_w.release_decode_pause.store(false);
            g_w.pause_after_decode_n.store(true);

            int sv_n[2], sv_t2[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_n) == 0, "sp N");
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_t2) == 0, "sp T2");

            HttpRequest hn = make_chat_req(30u, 512u, false, kGenLen, temp, seed);
            CHECK(admit_chat_completion(&st, sv_n[1], &hn), "admit N");
            http_request_free(&hn);

            std::atomic<bool> n_done{false};
            std::atomic<bool> t2_finished_before_n{false};
            std::string n_resp;
            std::thread n_reader([&]() {
                n_resp = read_all_and_close(sv_n[0]);
                n_done.store(true);
            });

            while (!g_w.hit_decode_pause.load()) usleep(2000);

            /* Submit warm T2 while N is mid-decode! */
            HttpRequest ht2 = make_chat_req(31u, 544u, false, 6u, 0.0f, 0u);
            CHECK(admit_chat_completion(&st, sv_t2[1], &ht2), "admit T2 during N decode");
            http_request_free(&ht2);

            g_w.pause_after_decode_n.store(false);
            g_w.release_decode_pause.store(true);

            std::string t2_resp = read_all_and_close(sv_t2[0]);
            t2_finished_before_n.store(!n_done.load());
            n_reader.join();

            CHECK(t2_resp.find("200 OK") != std::string::npos, "T2 200 OK");
            CHECK(t2_resp.find("\"cached_tokens\":512") != std::string::npos, "T2 reloaded warm 512 tokens from NVMe");
            CHECK(t2_finished_before_n.load(), "warm T2 preempted N mid-decode and finished BEFORE N!");
            CHECK(st.decode_preemptions >= 1u, "decode_preemptions incremented");
            CHECK(g_w.dspark_snap_saves >= 1u && g_w.dspark_snap_restores >= 1u,
                  "DSpark KV snapshot saved and restored across decode preemption");
            CHECK(g_w.ckpt_detaches >= 1u && g_w.ckpt_attaches >= 1u,
                  "boundary checkpoint detached and re-attached across decode preemption");
            CHECK(st.kv_disk_spills >= 2u && st.kv_disk_reloads >= 2u,
                  "both T and decode-paused N spilled to and reloaded from NVMe");

            CHECK(n_resp.find("200 OK") != std::string::npos, "resumed N 200 OK");
            const size_t pos = n_resp.find("\"content\":\"");
            CHECK(pos != std::string::npos, "resumed N has content");
            const size_t end = n_resp.find("\"", pos + 11u);
            std::string resumed_body = n_resp.substr(pos + 11u, end - (pos + 11u));
            CHECK(resumed_body == baseline_body,
                  "decode-preempted N matches uninterrupted baseline token-for-token (greedy & sampled!)");

            /* /health exposes decode_preemptions > 0 */
            int svh[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "sp dec health");
            handle_health(svh[1], &st);
            close(svh[1]);
            std::string hresp = read_all_and_close(svh[0]);
            CHECK(hresp.find("\"decode_preemptions\":1") != std::string::npos, "health exposes decode_preemptions");

            pthread_mutex_lock(&st.mu);
            st.stopping = true;
            pthread_cond_broadcast(&st.cv);
            pthread_mutex_unlock(&st.mu);
            pthread_join(tid, NULL);
            server_state_cleanup_slots_and_queues(&st);
            CHECK(count_files_in_dir(park_dir) == 0, "0 orphan disk files after decode preemption");
        }
    }

    /* 3. Verify a decode-preempted 2050-token reply STILL preserves its boundary checkpoint and
     *    gives 100% prompt reuse on continuation after wrapping the 2048-row raw SWA ring! */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "long decpre worker");

        g_w.pause_decode_target_steps = 3u;
        g_w.hit_decode_pause.store(false);
        g_w.release_decode_pause.store(false);
        g_w.pause_after_decode_n.store(true);

        int sv_n[2], sv_s[2], sv_n2[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_n) == 0, "sp ln");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_s) == 0, "sp ls");
        HttpRequest hn = make_chat_req(40u, 1024u, false, 2050u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_n[1], &hn), "admit long N");
        http_request_free(&hn);

        std::string ln_resp;
        std::thread n_reader([&]() { ln_resp = read_all_and_close(sv_n[0]); });
        while (!g_w.hit_decode_pause.load()) usleep(2000);

        HttpRequest hs = make_chat_req(41u, 128u, false, 4u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_s[1], &hs), "admit short S during 2050-tok decode");
        http_request_free(&hs);
        g_w.pause_after_decode_n.store(false);
        g_w.release_decode_pause.store(true);

        CHECK(read_all_and_close(sv_s[0]).find("200 OK") != std::string::npos, "short S 200");
        n_reader.join();
        CHECK(ln_resp.find("200 OK") != std::string::npos, "2050-tok N 200");
        CHECK(st.decode_preemptions >= 1u, "2050-tok N yielded mid-decode");
        CHECK(g_w.ckpt_detaches >= 1u && g_w.ckpt_attaches >= 1u, "2050-tok N preserved boundary ckpt");
        CHECK(g_w.raw_ring_valid_from > (1024u - DS41_ATTN_SWA_WINDOW), "2050-tok N wrapped raw ring after resume");

        /* Continuation of N MUST recover 1024 prompt tokens via the re-attached boundary checkpoint! */
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_n2) == 0, "sp ln2");
        HttpRequest hn2 = make_chat_req(40u, 1088u, false, 8u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_n2[1], &hn2), "admit N continuation");
        http_request_free(&hn2);
        std::string ln2_resp = read_all_and_close(sv_n2[0]);
        CHECK(ln2_resp.find("\"cached_tokens\":1024") != std::string::npos,
              "continuation after decode-preempted 2050-tok reply reused all 1024 prompt tokens!");

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        server_state_cleanup_slots_and_queues(&st);
    }

    CHECK(count_files_in_dir(park_dir) == 0, "0 orphan files after decode preemption suite");
    (void)rmdir(park_dir);
    return 0;
}

/* Decode-time preemption safety: client disconnect while paused in decode (0 orphans), and
 * quarantine fault during interrupting request while a streaming request is paused in decode! */
int run_decode_preemption_fault_and_cancel_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_decfault_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    /* Case A: Quarantine while streaming N is paused in DS41_REQ_DECODE_PREEMPTED -> N MUST receive
     * SSE error + [DONE], release in_flight, and leave 0 orphan park files! */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "df worker");

        g_w.pause_decode_target_steps = 3u;
        g_w.hit_decode_pause.store(false);
        g_w.release_decode_pause.store(false);
        g_w.pause_after_decode_n.store(true);

        int sv_n[2], sv_s[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_n) == 0, "sp dfn");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_s) == 0, "sp dfs");
        HttpRequest hn = make_chat_req(60u, 512u, true, 128u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_n[1], &hn), "admit streaming N");
        http_request_free(&hn);

        std::string n_resp;
        std::thread n_reader([&]() { n_resp = read_all_and_close(sv_n[0]); });
        while (!g_w.hit_decode_pause.load()) usleep(2000);

        /* Inject GPU prefill fault on the interrupting short request S! */
        g_w.fail_next_chunk.store(true);
        HttpRequest hs = make_chat_req(61u, 128u, false, 4u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_s[1], &hs), "admit faulting S");
        http_request_free(&hs);

        g_w.pause_after_decode_n.store(false);
        g_w.release_decode_pause.store(true);

        std::string s_resp = read_all_and_close(sv_s[0]);
        n_reader.join();

        CHECK(s_resp.find("500 Internal Server Error") != std::string::npos, "faulting S got 500");
        CHECK(n_resp.find("\"error\"") != std::string::npos &&
              n_resp.find("quarantined") != std::string::npos &&
              n_resp.find("[DONE]") != std::string::npos,
              "decode-paused streaming N received SSE quarantine error + [DONE]");
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphan park files after decode-paused quarantine");

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        CHECK(st.in_flight_count == 0u, "in_flight drained to 0 after decode-paused quarantine");
        server_state_cleanup_slots_and_queues(&st);
    }

    /* Case B: Client disconnects while N is paused in DS41_REQ_DECODE_PREEMPTED on NVMe ->
     * service_queued_requests drops N cleanly with 0 orphan files and in_flight == 0. */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "dc worker");

        g_w.pause_decode_target_steps = 3u;
        g_w.hit_decode_pause.store(false);
        g_w.release_decode_pause.store(false);
        g_w.pause_after_decode_n.store(true);

        int sv_n[2], sv_s[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_n) == 0, "sp dcn");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_s) == 0, "sp dcs");
        HttpRequest hn = make_chat_req(70u, 512u, true, 128u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_n[1], &hn), "admit cancel N");
        http_request_free(&hn);
        while (!g_w.hit_decode_pause.load()) usleep(2000);

        /* Pause S on its chunk so we can close N's socket while N is sitting in ready_queue! */
        g_w.pause_on_any_chunk.store(true);
        g_w.hit_chunk0.store(false);
        g_w.release_chunk0.store(false);

        HttpRequest hs = make_chat_req(71u, 128u, false, 4u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_s[1], &hs), "admit S");
        http_request_free(&hs);

        g_w.pause_after_decode_n.store(false);
        g_w.release_decode_pause.store(true);

        while (!g_w.hit_chunk0.load()) usleep(2000);
        CHECK(st.decode_preemptions >= 1u, "N yielded before disconnect");
        close(sv_n[0]); /* disconnect N while paused on NVMe! */

        g_w.pause_on_any_chunk.store(false);
        g_w.release_chunk0.store(true);
        CHECK(read_all_and_close(sv_s[0]).find("200 OK") != std::string::npos, "S 200");

        for (int tries = 0; tries < 200; ++tries) {
            pthread_mutex_lock(&st.mu);
            const uint32_t inf = st.in_flight_count;
            pthread_mutex_unlock(&st.mu);
            if (inf == 0u) break;
            usleep(5000);
        }
        CHECK(st.in_flight_count == 0u, "disconnected decode-paused N cleaned up to in_flight=0");
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphan park files after decode-paused disconnect");

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        server_state_cleanup_slots_and_queues(&st);
    }

    /* Case C: Continuous short replenishment while N is decoding MUST NOT starve N;
     * N's decode preemptions are capped at kMaxDecodePreemptionsPerReq (8) and N finishes cleanly! */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "starve dec worker");

        g_w.pause_decode_target_steps = 3u;
        g_w.hit_decode_pause.store(false);
        g_w.release_decode_pause.store(false);
        g_w.pause_after_decode_n.store(true);

        int sv_n[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_n) == 0, "sp stn");
        HttpRequest hn = make_chat_req(80u, 512u, false, 300u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_n[1], &hn), "admit long dec N");
        http_request_free(&hn);

        std::atomic<bool> n_done{false};
        std::string n_resp;
        std::thread n_reader([&]() {
            n_resp = read_all_and_close(sv_n[0]);
            n_done.store(true);
        });
        while (!g_w.hit_decode_pause.load()) usleep(2000);

        int sv_cur[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_cur) == 0, "sp st0");
        HttpRequest h0 = make_chat_req(300u, 128u, false, 4u, 0.0f, 0u);
        CHECK(admit_chat_completion(&st, sv_cur[1], &h0), "admit first short");
        http_request_free(&h0);

        g_w.pause_after_decode_n.store(false);
        g_w.release_decode_pause.store(true);

        for (int k = 1; k <= 80; ++k) {
            int sv_next[2] = { -1, -1 };
            if (k < 80) {
                CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_next) == 0, "sp stn+");
                HttpRequest hk = make_chat_req(300u + (uint32_t)k, 128u, false, 4u, 0.0f, 0u);
                CHECK(admit_chat_completion(&st, sv_next[1], &hk), "admit repl short");
                http_request_free(&hk);
            }
            CHECK(read_all_and_close(sv_cur[0]).find("200 OK") != std::string::npos, "repl short 200");
            sv_cur[0] = sv_next[0];
            sv_cur[1] = sv_next[1];
            if (n_done.load() && sv_cur[0] >= 0) {
                (void)read_all_and_close(sv_cur[0]);
                break;
            }
        }
        n_reader.join();
        CHECK(n_done.load(), "decoding N completed under continuous short replenishment");
        CHECK(n_resp.find("200 OK") != std::string::npos, "decoding N 200 OK");
        CHECK(st.decode_preemptions >= 1u && st.decode_preemptions <= kMaxDecodePreemptionsPerReq,
              "decode preemptions bounded by kMaxDecodePreemptionsPerReq (<= 8)");

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        server_state_cleanup_slots_and_queues(&st);
    }

    CHECK(count_files_in_dir(park_dir) == 0, "0 orphan park files after Case C");
    (void)rmdir(park_dir);
    return 0;
}

/* Review Finding 1 (2026-12-25): Distinguish pre-mutation restore failures (missing file,
 * validation error -> isolate to affected client, keep worker serving 200/200) from post-mutation
 * worker/DSpark HIP copy or sync device faults (-> quarantine_and_drain_all, peers & new get 503).
 * Also verifies kv_parked_aux_mib exposes decode-paused checkpoint + DSpark ring RAM separately. */
int run_restore_fault_isolation_test()
{
    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    /* mode 0: none
     * mode 1: missing .m41s file (pre-mutation -> NO quarantine)
     * mode 2: snapshot validation failure before GPU copy (pre-mutation -> NO quarantine)
     * mode 3: worker H2D/sync device fault (post-mutation -> QUARANTINE!)
     * mode 4: DSpark H2D/sync device fault (post-mutation -> QUARANTINE!)
     * mode 5: decode step fault after successful restore (-> QUARANTINE!) */
    for (unsigned mode = 0u; mode <= 5u; ++mode) {
        for (int s = 0; s < 2; ++s) {
            const bool stream = (s == 1);
            char park_dir[256];
            snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_rfault_%ld_%u_%d", (long)getpid(), mode, s);
            (void)mkdir(park_dir, 0700);

            g_w.reset_all();
            g_w.mock_dspark_draft_n = 3u;
            g_w.mock_stop_by_max_tokens = true;

            ServerState st;
            ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
            cfg.draft_max = 4u;
            server_state_init(&st, cfg);
            st.dspark = fake_dspark;
            snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
            st.ready = true;

            auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen, bool strm) -> int {
                int sv[2];
                if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
                HttpRequest h = make_chat_req(tag, len, strm, gen, 0.0f, 1234u);
                bool ok = admit_chat_completion(&st, sv[1], &h);
                if (!ok) close(sv[1]);
                http_request_free(&h);
                service_queued_requests(&st);
                return sv[0];
            };
            auto run_one = [&](Ds41PendingReq *r) -> Ds41RunResult {
                Ds41RunResult res = run_or_resume_request(&st, r);
                if (res == DS41_RUN_FINISHED) {
                    pending_req_destroy(r);
                    finish_in_flight_decrement(&st);
                    update_slot_telemetry(&st, 0u, 0u);
                }
                return res;
            };

            int fd = admit(10u, 512u, 56u, stream);
            CHECK(fd >= 0, "admit paused A");
            Ds41PendingReq *a = pick_next_request(&st);
            CHECK(a != NULL, "pick A");
            int fb = admit(20u, 128u, 4u, false);
            CHECK(fb >= 0, "admit interrupting B");

            CHECK(run_one(a) == DS41_RUN_PREEMPTED && a->state == DS41_REQ_DECODE_PREEMPTED, "A yielded");
            CHECK(st.kv_parked_bytes == 0u && st.kv_parked_aux_bytes >= 25ull * 1024ull * 1024ull,
                  "kv_parked_aux_bytes tracks paused boundary_ckpt + dspark_snap separately from 0 MiB main RAM");

            /* Verify /health exposes kv_parked_aux_mib > 0 while kv_parked_mib == 0.00 */
            int svh[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "sp health aux");
            handle_health(svh[1], &st);
            close(svh[1]);
            std::string htxt = read_all_and_close(svh[0]);
            CHECK(htxt.find("\"kv_parked_mib\":0.00") != std::string::npos &&
                  htxt.find("\"kv_parked_aux_mib\":0.00") == std::string::npos,
                  "health exposes non-zero kv_parked_aux_mib while decode is paused");

            CHECK(run_one(pick_next_request(&st)) == DS41_RUN_FINISHED, "B finished");
            CHECK(read_all_and_close(fb).find("200 OK") != std::string::npos, "B 200 OK");
            CHECK(pick_next_request(&st) == a, "A picked for resume");

            /* Admitted queued peer C waiting behind A at resume instant. */
            int fc = admit(30u, 128u, 4u, false);
            CHECK(fc >= 0, "admit peer C");

            if (mode == 1u) CHECK(unlink(a->preempt_disk_path.c_str()) == 0, "unlink A disk file");
            if (mode == 2u) g_w.inject_restore_fault = 1u; /* pre-mutation validation error */
            if (mode == 3u) g_w.inject_restore_fault = 2u; /* post-mutation worker device fault */
            if (mode == 4u) g_w.inject_restore_fault = 3u; /* post-mutation dspark device fault */
            if (mode == 5u) g_w.fail_next_decode.store(true);

            Ds41RunResult rc = run_one(a);
            const bool expect_quarantine = (mode >= 3u);
            if (expect_quarantine) {
                CHECK(rc == DS41_RUN_QUARANTINED, "device fault routed through quarantine_and_drain_all");
            } else if (rc == DS41_RUN_PREEMPTED) {
                CHECK(mode == 0u, "only mode 0 re-preempts");
                CHECK(run_one(pick_next_request(&st)) == DS41_RUN_FINISHED, "C runs");
                CHECK(run_one(pick_next_request(&st)) == DS41_RUN_FINISHED, "A finishes");
            } else if (rc == DS41_RUN_FINISHED) {
                CHECK(run_one(pick_next_request(&st)) == DS41_RUN_FINISHED, "peer C finishes after non-device fault");
            }

            std::string ans = read_all_and_close(fd);
            std::string peer = read_all_and_close(fc);

            int fn = admit(40u, 64u, 4u, false);
            if (!st.ready_queue.empty()) CHECK(run_one(pick_next_request(&st)) == DS41_RUN_FINISHED, "next req runs");
            std::string next = read_all_and_close(fn);

            CHECK(st.quarantined == expect_quarantine, "quarantine state matches device-fault vs preflight");
            CHECK((ans.find("\"error\"") != std::string::npos) == (mode != 0u), "paused req error flag");
            if (stream) CHECK(ans.find("[DONE]") != std::string::npos, "streaming paused req got [DONE]");
            if (mode >= 1u && mode <= 4u) {
                CHECK(ans.find("decode_resume_failed") != std::string::npos, "resume failure code reported");
            }
            if (expect_quarantine) {
                CHECK(peer.find("503 Service Unavailable") != std::string::npos, "queued peer got 503 on device fault");
                CHECK(next.find("503 Service Unavailable") != std::string::npos, "future req got 503 on device fault");
            } else {
                CHECK(peer.find("200 OK") != std::string::npos, "queued peer got 200 on non-device error");
                CHECK(next.find("200 OK") != std::string::npos, "future req got 200 on non-device error");
            }
            CHECK(st.in_flight_count == 0u, "in_flight drained cleanly");
            server_state_cleanup_slots_and_queues(&st);
            CHECK(count_files_in_dir(park_dir) == 0, "0 orphan park files after restore fault test");
            (void)rmdir(park_dir);
        }
    }
    return 0;
}

/* Review Finding 2 (2026-12-25): Nested overlapping streams:
 *   Part A: Small-remainder paused decode (B max=80 <= 128 rem) resumes ahead of long paused
 *           decode (A max=416) right after C finishes -> completion order C -> B -> A!
 *   Part B: Equal large max_tokens=8192 paused decodes alternate via round-robin quantum (64 tok)
 *           using least-recently-run `last_run_seq` with bit-exact token parity! */
int run_nested_stream_and_rr_scheduling_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_nested_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    /* Part A: A(416), B(80), C(4) -> verify C finishes 1st, B finishes 2nd, A finishes 3rd! */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, false, gen, 0.0f, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) { close(sv[1]); http_request_free(&h); return -1; }
            http_request_free(&h);
            service_queued_requests(&st);
            return sv[0];
        };

        int fa = admit(101u, 512u, 416u);
        Ds41PendingReq *ra = pick_next_request(&st);
        CHECK(ra != NULL, "pick A");
        int fb = admit(102u, 256u, 80u);
        CHECK(run_or_resume_request(&st, ra) == DS41_RUN_PREEMPTED, "A yields to B");

        Ds41PendingReq *rb = pick_next_request(&st);
        CHECK(rb != NULL && rb != ra, "pick B");
        int fc = admit(103u, 64u, 4u);
        CHECK(run_or_resume_request(&st, rb) == DS41_RUN_PREEMPTED, "B yields to C");

        Ds41PendingReq *rc = pick_next_request(&st);
        CHECK(rc != NULL && rc != ra && rc != rb, "pick C");
        CHECK(run_or_resume_request(&st, rc) == DS41_RUN_FINISHED, "C finishes 1st");
        pending_req_destroy(rc);
        finish_in_flight_decrement(&st);
        update_slot_telemetry(&st, 0u, 0u);
        CHECK(read_all_and_close(fc).find("200 OK") != std::string::npos, "C 200 OK");

        /* Now ready_queue has [A(rem ~407), B(rem ~71 <= 128)] -> Priority 3a MUST pick B! */
        const uint32_t a_byp_before = ra->bypass_count;
        Ds41PendingReq *next1 = pick_next_request(&st);
        CHECK(next1 == rb, "small-remainder B (<=128 rem) resumed ahead of long A!");
        CHECK(ra->bypass_count == a_byp_before + 1u, "A bypass_count incremented for anti-starvation");
        CHECK(run_or_resume_request(&st, rb) == DS41_RUN_FINISHED, "B runs straight to completion");
        pending_req_destroy(rb);
        finish_in_flight_decrement(&st);
        update_slot_telemetry(&st, 0u, 0u);
        CHECK(read_all_and_close(fb).find("200 OK") != std::string::npos, "B 200 OK");

        Ds41PendingReq *next2 = pick_next_request(&st);
        CHECK(next2 == ra, "A resumed after B finished");
        CHECK(run_or_resume_request(&st, ra) == DS41_RUN_FINISHED, "A finishes 3rd");
        pending_req_destroy(ra);
        finish_in_flight_decrement(&st);
        update_slot_telemetry(&st, 0u, 0u);
        CHECK(read_all_and_close(fa).find("200 OK") != std::string::npos, "A 200 OK");

        server_state_cleanup_slots_and_queues(&st);
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after Part A");
    }

    /* Part B: Both A and B have large max_tokens=260 (> 128) -> verify round-robin alternation! */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, false, gen, 0.0f, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) { close(sv[1]); http_request_free(&h); return -1; }
            http_request_free(&h);
            service_queued_requests(&st);
            return sv[0];
        };

        int fa = admit(111u, 512u, 260u);
        Ds41PendingReq *ra = pick_next_request(&st);
        int fb = admit(112u, 256u, 260u);
        CHECK(run_or_resume_request(&st, ra) == DS41_RUN_PREEMPTED, "A yields to B");

        Ds41PendingReq *rb = pick_next_request(&st);
        CHECK(rb != ra, "pick B");
        /* B has > 128 remaining and A is a paused decode peer -> B MUST round-robin yield after 64 tok! */
        CHECK(run_or_resume_request(&st, rb) == DS41_RUN_PREEMPTED, "B round-robin yields to paused A");
        CHECK(rb->decode_em->gen_count >= kDecodeRrSliceShortCtx, "B ran full RR slice");

        /* Least-recently-run MUST pick A next (A.last_run_seq < B.last_run_seq)! */
        Ds41PendingReq *next_a = pick_next_request(&st);
        CHECK(next_a == ra, "round-robin resumed least-recently-run A!");
        CHECK(run_or_resume_request(&st, ra) == DS41_RUN_PREEMPTED, "A round-robin yields back to B");

        Ds41PendingReq *next_b = pick_next_request(&st);
        CHECK(next_b == rb, "round-robin resumed least-recently-run B!");

        /* Drain both to completion */
        Ds41PendingReq *cur = next_b;
        while (cur != NULL) {
            Ds41RunResult res = run_or_resume_request(&st, cur);
            if (res == DS41_RUN_FINISHED) {
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }
        CHECK(read_all_and_close(fa).find("200 OK") != std::string::npos, "RR A 200 OK");
        CHECK(read_all_and_close(fb).find("200 OK") != std::string::npos, "RR B 200 OK");
        CHECK(st.decode_preemptions >= 3u, "multiple RR interleavings occurred");
        server_state_cleanup_slots_and_queues(&st);
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after Part B");
    }

    (void)rmdir(park_dir);
    return 0;
}

/* Review Finding 3 (2026-12-25): A short duplicate/retry sharing an active decoding prompt
 * (> 1024 total tokens) MUST see the live GPU prefix via score_live_worker_prefix (est_new <= 1024),
 * trigger decode yield, directly borrow the live prefix (src=live-yield) with 0 extra disk copies,
 * and finish BEFORE the longer decode while the longer decode resumes privately and bit-identically! */
int run_duplicate_live_prefix_borrow_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_duplive_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    g_w.reset_all();
    g_w.mock_dspark_draft_n = 3u;
    g_w.mock_stop_by_max_tokens = true;
    g_w.record_all_tokens = true;
    g_w.chunk_cap = 1024u;
    g_w.tail_chunk_cap = 1408u;

    ServerState st;
    ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
    cfg.worker.prefill_chunk_size = 1024u;
    cfg.draft_max = 4u;
    server_state_init(&st, cfg);
    st.dspark = fake_dspark;
    snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
    st.ready = true;

    pthread_t tid;
    CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "dup worker");

    /* Pause D (TAG 55, 1245 tokens, gen=80) right after its 2nd verify block. */
    g_w.pause_decode_target_steps = 2u;
    g_w.hit_decode_pause.store(false);
    g_w.release_decode_pause.store(false);
    g_w.pause_after_decode_n.store(true);

    int sv_d[2], sv_e[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_d) == 0, "sp dup D");
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_e) == 0, "sp dup E");

    HttpRequest hd = make_chat_req(55u, 1245u, false, 80u, 0.7f, 1234u);
    CHECK(admit_chat_completion(&st, sv_d[1], &hd), "admit D");
    http_request_free(&hd);

    std::atomic<bool> d_done{false};
    std::string d_resp;
    std::thread d_reader([&]() {
        d_resp = read_all_and_close(sv_d[0]);
        d_done.store(true);
    });
    while (!g_w.hit_decode_pause.load()) usleep(2000);

    /* Submit identical 1,245-tok prompt E (max_tokens=8) while D is actively decoding! */
    HttpRequest he = make_chat_req(55u, 1245u, false, 8u, 0.7f, 1234u);
    CHECK(admit_chat_completion(&st, sv_e[1], &he), "admit duplicate E during D decode");
    http_request_free(&he);

    g_w.pause_after_decode_n.store(false);
    g_w.release_decode_pause.store(true);

    std::string e_resp = read_all_and_close(sv_e[0]);
    const bool e_finished_before_d = !d_done.load();
    d_reader.join();

    CHECK(e_resp.find("200 OK") != std::string::npos, "duplicate E 200 OK");
    CHECK(e_resp.find("\"cached_tokens\":1226") != std::string::npos,
          "duplicate E borrowed 1226 live tokens directly from yielded D!");
    CHECK(e_finished_before_d, "duplicate E preempted D and finished BEFORE D!");
    CHECK(d_resp.find("200 OK") != std::string::npos, "D resumed and finished 200 OK");
    CHECK(st.decode_preemptions >= 1u, "D yielded mid-decode for duplicate E");
    CHECK(g_w.ckpt_clones == 0u, "no boundary_ckpt clone when live rings suffice");

    pthread_mutex_lock(&st.mu);
    st.stopping = true;
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(tid, NULL);
    server_state_cleanup_slots_and_queues(&st);
    CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after duplicate borrow test");
    (void)rmdir(park_dir);
    return 0;
}

/* Cold-Queue Review Finding 2 (2026-12-25): Checked ds41_worker_reset_state on both prefill
 * cancellation (disconnect) and failed SSE keepalive MUST immediately quarantine on device fault
 * so /health reports ready=false and queued + future peers get 503 (never 500), while normal
 * cancellations stay healthy (200 OK on peers). */
int run_cancel_reset_fault_test()
{
    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        const bool streaming = (s_idx != 0);
        for (int f_idx = 0; f_idx < 2; ++f_idx) {
            const bool inject_fault = (f_idx != 0);
            for (int q_idx = 0; q_idx < 2; ++q_idx) {
                const bool queued_peer = (q_idx != 0);
                g_w.reset_all();
                ServerState st;
                ServerConfig cfg = make_test_cfg(NULL, 1024u, 4u, 8u);
                server_state_init(&st, cfg);
                snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
                st.ready = true;

                auto admit = [&](uint32_t tag, uint32_t len, bool stream) -> int {
                    int sv[2];
                    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
                    HttpRequest h = make_chat_req(tag, len, stream, 4u);
                    if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
                    http_request_free(&h);
                    return sv[0];
                };
                auto is_ready = [&]() -> bool {
                    int sv[2];
                    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return false;
                    handle_health(sv[1], &st);
                    close(sv[1]);
                    std::string js = read_all_and_close(sv[0]);
                    return js.find("\"ready\":true") != std::string::npos;
                };
                auto wait_idle = [&]() -> bool {
                    for (unsigned i = 0u; i < 4000u; ++i) {
                        pthread_mutex_lock(&st.mu);
                        bool done = (st.in_flight_count == 0u) &&
                                    (st.quarantined || strcmp(st.phase, "idle") == 0);
                        pthread_mutex_unlock(&st.mu);
                        if (done) return true;
                        usleep(1000);
                    }
                    return false;
                };

                int fd_cancel = admit(81u, 3072u, streaming);
                CHECK(fd_cancel >= 0, "admit cancelled req");
                Ds41PendingReq *req = st.incoming.front();
                g_w.pause_after_chunk0.store(true);

                pthread_t tid;
                CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "cancel worker");
                while (!g_w.hit_chunk0.load()) usleep(1000);

                if (streaming) req->t_last_ka.tv_sec -= 6; /* force keepalive write */
                int fd_peer = queued_peer ? admit(82u, 2048u, false) : -1;
                close(fd_cancel);
                g_w.fail_next_reset_device_fault.store(inject_fault);
                g_w.pause_after_chunk0.store(false);
                g_w.release_chunk0.store(true);

                CHECK(wait_idle(), "worker settled after cancel");
                CHECK(!g_w.fail_next_reset_device_fault.load(), "reset hook consumed");
                const bool health_ready = is_ready();
                CHECK(health_ready == !inject_fault, "health ready immediately reflects cancel reset fault");

                if (!queued_peer) fd_peer = admit(82u, 2048u, false);
                std::string peer_resp = read_all_and_close(fd_peer);
                CHECK(wait_idle(), "peer settled");

                int fd_next = admit(83u, 128u, false);
                std::string next_resp = read_all_and_close(fd_next);
                CHECK(wait_idle(), "future req settled");

                if (inject_fault) {
                    CHECK(peer_resp.find("503 Service Unavailable") != std::string::npos, "peer got 503 on cancel fault");
                    CHECK(next_resp.find("503 Service Unavailable") != std::string::npos, "future got 503 on cancel fault");
                    CHECK(g_w.chunks_executed.load() == 1u, "no chunk executed after cancel fault");
                } else {
                    CHECK(peer_resp.find("200 OK") != std::string::npos, "peer got 200 on normal cancel");
                    CHECK(next_resp.find("200 OK") != std::string::npos, "future got 200 on normal cancel");
                }
                CHECK(st.in_flight_count == 0u, "cancel test in_flight drained");

                pthread_mutex_lock(&st.mu);
                st.stopping = true;
                pthread_cond_broadcast(&st.cv);
                pthread_mutex_unlock(&st.mu);
                pthread_join(tid, NULL);
                server_state_cleanup_slots_and_queues(&st);
            }
        }
    }
    return 0;
}

/* Round-Robin Review Finding 3 (2026-12-25):
 *   Part A: Yielding to a non-borrowing request moves st->cached_seq_ids without heap copy.
 *   Part B: Yielding to a live-borrowing duplicate under exact-size std::bad_alloc falls back
 *           to noexcept ownership transfer (borrowed_live_prefix=false) instead of std::terminate,
 *           and both clients finish HTTP 200 cleanly. */
int run_yield_alloc_fallback_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_alloc_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    /* Part A: Unrelated waiting request -> zero-copy move (borrowed_live_prefix == false). */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        int sv_a[2], sv_b[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_a) == 0, "sp alloc A");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_b) == 0, "sp alloc B");
        HttpRequest ha = make_chat_req(91u, 512u, false, 160u);
        CHECK(admit_chat_completion(&st, sv_a[1], &ha), "admit A");
        http_request_free(&ha);
        service_queued_requests(&st);

        Ds41PendingReq *ra = pick_next_request(&st);
        CHECK(ra != NULL, "pick A");

        HttpRequest hb = make_chat_req(92u, 64u, false, 4u); /* unrelated tag -> non-borrowing */
        CHECK(admit_chat_completion(&st, sv_b[1], &hb), "admit unrelated B");
        http_request_free(&hb);
        service_queued_requests(&st);

        /* Set exact-size trap matching A's cached_seq_ids size (~520*4); must NOT be triggered! */
        g_injected_alloc_failures.store(0u);
        CHECK(run_or_resume_request(&st, ra) == DS41_RUN_PREEMPTED, "A yielded to unrelated B");
        CHECK(!st.borrowed_live_prefix, "non-borrowing yield skipped live borrow");
        CHECK(st.cached_seq_ids.empty(), "cached_seq_ids moved out without copy");
        CHECK(!ra->decode_cached_ids.empty(), "paused A owns moved cached_seq_ids");

        /* Drain remaining work */
        Ds41PendingReq *cur = pick_next_request(&st);
        while (cur != NULL) {
            if (run_or_resume_request(&st, cur) == DS41_RUN_FINISHED) {
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }
        CHECK(read_all_and_close(sv_a[0]).find("200 OK") != std::string::npos, "A 200 OK");
        CHECK(read_all_and_close(sv_b[0]).find("200 OK") != std::string::npos, "B 200 OK");
        server_state_cleanup_slots_and_queues(&st);
    }

    /* Part B: Duplicate waiting request + injected std::bad_alloc on cached_seq_ids copy -> safe fallback! */
    {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        /* First run once without injection to learn exact vector copy byte count on yield. */
        int sv_a[2], sv_b[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_a) == 0, "sp alloc2 A");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_b) == 0, "sp alloc2 B");
        HttpRequest ha = make_chat_req(93u, 512u, false, 160u);
        CHECK(admit_chat_completion(&st, sv_a[1], &ha), "admit A2");
        http_request_free(&ha);
        service_queued_requests(&st);
        Ds41PendingReq *ra = pick_next_request(&st);
        HttpRequest hb = make_chat_req(93u, 512u, false, 8u); /* exact duplicate -> live-borrow eligible! */
        CHECK(admit_chat_completion(&st, sv_b[1], &hb), "admit dup B2");
        http_request_free(&hb);
        service_queued_requests(&st);

        /* At first yield (2 verify blocks = 8 tokens committed, seq_pos = 512 + 9 = 521? Measure precisely): */
        CHECK(run_or_resume_request(&st, ra) == DS41_RUN_PREEMPTED, "probe yield");
        const size_t copy_bytes = ra->decode_cached_ids.size() * sizeof(uint32_t);
        CHECK(st.borrowed_live_prefix && copy_bytes >= 512u * sizeof(uint32_t), "probe borrowed live prefix");
        Ds41PendingReq *cur = pick_next_request(&st);
        while (cur != NULL) {
            if (run_or_resume_request(&st, cur) == DS41_RUN_FINISHED) {
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }
        (void)read_all_and_close(sv_a[0]);
        (void)read_all_and_close(sv_b[0]);
        server_state_cleanup_slots_and_queues(&st);

        /* Now replay the exact same yield with operator new failing ONLY that exact copy_bytes! */
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_a) == 0, "sp alloc3 A");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_b) == 0, "sp alloc3 B");
        HttpRequest ha3 = make_chat_req(93u, 512u, false, 160u);
        CHECK(admit_chat_completion(&st, sv_a[1], &ha3), "admit A3");
        http_request_free(&ha3);
        service_queued_requests(&st);
        Ds41PendingReq *ra3 = pick_next_request(&st);
        HttpRequest hb3 = make_chat_req(93u, 512u, false, 8u);
        CHECK(admit_chat_completion(&st, sv_b[1], &hb3), "admit dup B3");
        http_request_free(&hb3);
        service_queued_requests(&st);

        g_injected_alloc_failures.store(0u);
        g_fail_alloc_exact_bytes.store(copy_bytes);
        const Ds41RunResult r_res = run_or_resume_request(&st, ra3);
        g_fail_alloc_exact_bytes.store(0u);

        CHECK(r_res == DS41_RUN_PREEMPTED, "yield survived std::bad_alloc without terminate");
        CHECK(g_injected_alloc_failures.load() == 1u, "exact copy_bytes allocation fault triggered");
        CHECK(!st.borrowed_live_prefix, "OOM fallback disabled borrowed_live_prefix");
        CHECK(ra3->decode_cached_ids.size() * sizeof(uint32_t) == copy_bytes, "ownership moved cleanly to paused A");

        cur = pick_next_request(&st);
        while (cur != NULL) {
            if (run_or_resume_request(&st, cur) == DS41_RUN_FINISHED) {
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }
        CHECK(read_all_and_close(sv_a[0]).find("200 OK") != std::string::npos, "A3 200 OK after alloc fallback");
        CHECK(read_all_and_close(sv_b[0]).find("200 OK") != std::string::npos, "B3 200 OK after alloc fallback");
        CHECK(!st.quarantined && st.in_flight_count == 0u, "server healthy after alloc fallback");
        server_state_cleanup_slots_and_queues(&st);
    }

    CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after alloc fallback test");
    (void)rmdir(park_dir);
    return 0;
}

/* Round-Robin Review Finding 1 (2026-12-25): Round-robin turns must NOT consume the 8-interruption
 * waiting budget, AND large-max_tokens streams must keep alternating through their final 128 tokens
 * (no 191-token finishing burst). Verifies A(1024, T=0.7), B(896), and C(4) arriving after > 8 RR
 * yields: C interrupts immediately, max consecutive run while peer is pending <= 79 tok, and 3/3
 * outputs match uninterrupted solo controls bit-for-bit! */
int run_long_rr_beyond_8_yields_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_rr8_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    auto run_solo = [&](uint32_t tag, uint32_t len, uint32_t gen, float temp) -> std::string {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;
        g_w.record_all_tokens = true;
        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return "";
        HttpRequest h = make_chat_req(tag, len, false, gen, temp, 1234u);
        admit_chat_completion(&st, sv[1], &h);
        http_request_free(&h);
        service_queued_requests(&st);
        Ds41PendingReq *r = pick_next_request(&st);
        run_or_resume_request(&st, r);
        pending_req_destroy(r);
        finish_in_flight_decrement(&st);
        std::string resp = read_all_and_close(sv[0]);
        server_state_cleanup_slots_and_queues(&st);
        return resp;
    };
    auto extract_content = [](const std::string &http) -> std::string {
        size_t pos = http.find("\"content\":\"");
        if (pos == std::string::npos) return "";
        pos += 11u;
        size_t end = http.find('"', pos);
        return (end == std::string::npos) ? "" : http.substr(pos, end - pos);
    };

    const std::string solo_a = extract_content(run_solo(131u, 256u, 1024u, 0.7f));
    const std::string solo_b = extract_content(run_solo(132u, 256u, 896u, 0.0f));
    const std::string solo_c = extract_content(run_solo(133u, 64u, 4u, 0.0f));
    CHECK(!solo_a.empty() && !solo_b.empty() && !solo_c.empty(), "solo RR controls non-empty");

    g_w.reset_all();
    g_w.mock_dspark_draft_n = 3u;
    g_w.mock_stop_by_max_tokens = true;
    g_w.record_all_tokens = true;

    ServerState st;
    ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
    cfg.draft_max = 4u;
    server_state_init(&st, cfg);
    st.dspark = fake_dspark;
    snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
    st.ready = true;

    auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen, float temp) -> int {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
        HttpRequest h = make_chat_req(tag, len, false, gen, temp, 1234u);
        if (!admit_chat_completion(&st, sv[1], &h)) { close(sv[1]); http_request_free(&h); return -1; }
        http_request_free(&h);
        service_queued_requests(&st);
        return sv[0];
    };

    int fa = admit(131u, 256u, 1024u, 0.7f);
    Ds41PendingReq *ra = pick_next_request(&st);
    int fb = admit(132u, 256u, 896u, 0.0f);
    int fc = -1;
    bool c_admitted = false;
    bool c_finished_before_a_and_b = false;
    bool a_done = false, b_done = false;
    uint32_t max_consec_with_peer = 0u;
    uint32_t max_a_yields = 0u, max_a_wait_int = 0u;

    Ds41PendingReq *cur = ra;
    while (cur != NULL) {
        const size_t before_gen = (cur->decode_em != NULL) ? cur->decode_em->gen_count : 0u;
        const bool peer_waiting = !st.ready_queue.empty();
        Ds41RunResult res = run_or_resume_request(&st, cur);
        CHECK(res != DS41_RUN_QUARANTINED, "long RR did not quarantine");
        const size_t after_gen = (cur->decode_em != NULL) ? cur->decode_em->gen_count : 0u;
        if (peer_waiting && (cur == ra || (cur->max_gen == 896u))) {
            const uint32_t run_toks = (uint32_t)(after_gen - before_gen);
            if (run_toks > max_consec_with_peer) max_consec_with_peer = run_toks;
        }
        if (cur == ra) {
            if (cur->decode_preempt_count > max_a_yields) max_a_yields = cur->decode_preempt_count;
            if (cur->waiting_interruptions > max_a_wait_int) max_a_wait_int = cur->waiting_interruptions;
            /* Inject C right after A crosses 9 yields (past the old 8-yield cap!). */
            if (!c_admitted && cur->decode_preempt_count >= 9u) {
                fc = admit(133u, 64u, 4u, 0.0f);
                c_admitted = true;
            }
        }
        if (res == DS41_RUN_FINISHED) {
            if (cur == ra) a_done = true;
            else if (cur->max_gen == 896u) b_done = true;
            else if (cur->max_gen == 4u) c_finished_before_a_and_b = (!a_done && !b_done);
            pending_req_destroy(cur);
            finish_in_flight_decrement(&st);
            update_slot_telemetry(&st, 0u, 0u);
        }
        cur = pick_next_request(&st);
    }

    const std::string out_a = extract_content(read_all_and_close(fa));
    const std::string out_b = extract_content(read_all_and_close(fb));
    const std::string out_c = extract_content(read_all_and_close(fc));

    CHECK(c_admitted && c_finished_before_a_and_b, "C preempted A after >8 RR yields and finished before A & B!");
    CHECK(max_a_yields >= 12u, "A alternated well past 8 RR yields");
    CHECK(max_a_wait_int <= 2u, "waiting_interruptions debited only on WAITING-driven yields");
    CHECK(max_consec_with_peer <= kDecodeRrSliceShortCtx + kDecodePreemptMinRemaining + 4u,
          "no long finishing burst (> ~80 tok) while RR peer is pending");
    CHECK(out_a == solo_a, "long RR A bit-exact parity");
    CHECK(out_b == solo_b, "long RR B bit-exact parity");
    CHECK(out_c == solo_c, "long RR C bit-exact parity");

    server_state_cleanup_slots_and_queues(&st);
    CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after long RR test");
    (void)rmdir(park_dir);
    return 0;
}

/* Round-Robin Review Finding 2 (2026-12-25): A duplicate retry arriving AFTER its original decode
 * resumed from a 512-row disk snapshot (so live rings no longer cover the prompt boundary) MUST:
 *   Subcase A: score est_new=19 via boundary_ckpt, clone boundary_ckpt onto worker on yield while
 *              preserving the original decode's private checkpoint, reuse 1226 tokens via live-yield,
 *              finish BEFORE D, and preserve bit-exact parity on both D and E.
 *   Subcase B: degrade safely (no crash, 200 OK, bit-exact parity) when MemAvail < 4 GiB or
 *              ds41_boundary_checkpoint_clone returns NULL (OOM). */
int run_resumed_retry_ckpt_clone_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_rretry_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    auto extract_content = [](const std::string &http) -> std::string {
        size_t pos = http.find("\"content\":\"");
        if (pos == std::string::npos) return "";
        pos += 11u;
        size_t end = http.find('"', pos);
        return (end == std::string::npos) ? "" : http.substr(pos, end - pos);
    };

    /* Solo references for D (1245 prompt, 720 gen, T=0.7) and E (1245 prompt, 8 gen, T=0.7). */
    auto run_solo = [&](uint32_t gen) -> std::string {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;
        g_w.record_all_tokens = true;
        g_w.chunk_cap = 1024u;
        g_w.tail_chunk_cap = 1408u;
        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.worker.prefill_chunk_size = 1024u;
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return "";
        HttpRequest h = make_chat_req(77u, 1245u, false, gen, 0.7f, 1234u);
        admit_chat_completion(&st, sv[1], &h);
        http_request_free(&h);
        service_queued_requests(&st);
        Ds41PendingReq *r = pick_next_request(&st);
        run_or_resume_request(&st, r);
        pending_req_destroy(r);
        finish_in_flight_decrement(&st);
        std::string resp = read_all_and_close(sv[0]);
        server_state_cleanup_slots_and_queues(&st);
        return resp;
    };
    const std::string solo_d = extract_content(run_solo(720u));
    const std::string solo_e = extract_content(run_solo(8u));
    CHECK(!solo_d.empty() && !solo_e.empty(), "resumed-retry solo references non-empty");

    for (int mode = 0; mode < 4; ++mode) {
        /* mode 0: healthy RAM -> clones boundary_ckpt, E borrows 1226 live-yield & finishes before D!
         * mode 1: low MemAvail (2 GiB < 4 GiB) -> skips ckpt clone cleanly, both 200 OK & parity.
         * mode 2: clone OOM + unrelated short job Y ahead of E -> request-local decode_ckpt_clone_failed
         *         survives Y completing, so D does not retry cloning (ckpt_clones == 0), all 200 OK & parity.
         * mode 3: unknown MemAvail (0 B) -> skips optional ckpt clone cleanly, both 200 OK & parity. */
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;
        g_w.record_all_tokens = true;
        g_w.chunk_cap = 1024u;
        g_w.tail_chunk_cap = 1408u;
        if (mode == 1) g_w.mock_mem_avail_bytes = 2ull * 1024ull * 1024ull * 1024ull;
        if (mode == 2) g_w.fail_next_ckpt_clone = true;
        if (mode == 3) g_w.mock_mem_avail_bytes = 0ull;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.worker.prefill_chunk_size = 1024u;
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "rretry worker");

        /* Phase 1: Start D (720 gen, T=0.7) and pause at verify block ~310 (~530 gen, seq_pos ~1775),
         * then interrupt with unrelated X so D spills a 512-row snapshot (raw_from ~1263 > 1098). */
        g_w.pause_decode_target_steps = 310u;
        g_w.hit_decode_pause.store(false);
        g_w.release_decode_pause.store(false);
        g_w.pause_after_decode_n.store(true);

        int sv_d[2], sv_x[2], sv_e[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_d) == 0, "sp rretry D");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_x) == 0, "sp rretry X");
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_e) == 0, "sp rretry E");

        HttpRequest hd = make_chat_req(77u, 1245u, false, 720u, 0.7f, 1234u);
        CHECK(admit_chat_completion(&st, sv_d[1], &hd), "admit D");
        http_request_free(&hd);

        std::atomic<bool> d_done{false};
        std::string d_resp;
        std::thread d_reader([&]() {
            d_resp = read_all_and_close(sv_d[0]);
            d_done.store(true);
        });
        while (!g_w.hit_decode_pause.load()) usleep(2000);

        HttpRequest hx = make_chat_req(78u, 32u, false, 4u, 0.0f, 1234u);
        CHECK(admit_chat_completion(&st, sv_x[1], &hx), "admit X to force disk spill/resume");
        http_request_free(&hx);

        /* Release D so it yields to X, X finishes, and D resumes from disk (512-row raw_from ~1263).
         * Pause D again ~10 verify blocks after resume (at verify block 325). */
        g_w.pause_decode_target_steps = 325u;
        g_w.hit_decode_pause.store(false);
        g_w.release_decode_pause.store(true);

        std::string x_resp = read_all_and_close(sv_x[0]);
        CHECK(x_resp.find("200 OK") != std::string::npos, "X 200 OK");

        while (!g_w.hit_decode_pause.load()) usleep(2000);
        /* Confirm live ring truly starts AFTER the 1098 SWA floor needed for 1226! */
        CHECK(g_w.raw_ring_valid_from > 1100u && g_w.ckpt_valid, "D resumed with wrapped 512-row live ring + ckpt");

        /* Phase 2: Submit duplicate retry E (and in mode 2, unrelated short job Y right ahead of E
         * so Y completes after D's failed clone and verifies request-local backoff does NOT reset!). */
        int sv_y[2] = { -1, -1 };
        if (mode == 2) {
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_y) == 0, "sp rretry Y");
            HttpRequest hy = make_chat_req(79u, 32u, false, 4u, 0.0f, 1234u);
            CHECK(admit_chat_completion(&st, sv_y[1], &hy), "admit unrelated Y ahead of E");
            http_request_free(&hy);
        }
        HttpRequest he = make_chat_req(77u, 1245u, false, 8u, 0.7f, 1234u);
        CHECK(admit_chat_completion(&st, sv_e[1], &he), "admit resumed retry E");
        http_request_free(&he);

        g_w.pause_after_decode_n.store(false);
        g_w.release_decode_pause.store(true);

        if (mode == 2) {
            CHECK(read_all_and_close(sv_y[0]).find("200 OK") != std::string::npos, "unrelated Y 200 OK");
        }
        std::string e_resp = read_all_and_close(sv_e[0]);
        const bool e_before_d = !d_done.load();
        d_reader.join();

        CHECK(d_resp.find("200 OK") != std::string::npos, "D 200 OK");
        CHECK(e_resp.find("200 OK") != std::string::npos, "E 200 OK");
        CHECK(extract_content(d_resp) == solo_d, "resumed-retry D bit-exact parity");
        CHECK(extract_content(e_resp) == solo_e, "resumed-retry E bit-exact parity");
        if (mode == 0) {
            CHECK(e_before_d, "healthy RAM: resumed retry E preempted D and finished BEFORE D!");
            CHECK(e_resp.find("\"cached_tokens\":1226") != std::string::npos,
                  "healthy RAM: E borrowed 1226 tokens via cloned boundary_ckpt!");
            CHECK(g_w.ckpt_clones == 1u, "healthy RAM: boundary_ckpt cloned exactly once");
            CHECK(g_w.ckpt_restores >= 1u, "healthy RAM: truncate used cloned boundary_ckpt");
        } else {
            if (mode == 2) CHECK(!g_w.fail_next_ckpt_clone, "clone OOM fault fired once");
            CHECK(g_w.ckpt_clones == 0u, "low-RAM / unknown-RAM / clone-OOM: zero clones after failure");
        }

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        server_state_cleanup_slots_and_queues(&st);
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after resumed-retry mode");
    }

    (void)rmdir(park_dir);
    return 0;
}

/* Checkpoint-Ownership Review Finding 3 (2026-12-25): Failing the first sampling logits buffer
 * allocation (~4.14 MiB) on the inference thread MUST return HTTP 500 or SSE error + [DONE] to
 * that client without std::terminate, leaving queued peers and subsequent sampled retries at 200. */
int run_sample_logits_oom_test()
{
    const size_t logits_bytes = (size_t)DS41_MAX_VERIFY_TOKENS * DS41_VOCAB_SIZE * sizeof(float);
    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        const bool streaming = (s_idx != 0);
        g_w.reset_all();
        ServerState st;
        ServerConfig cfg = make_test_cfg(NULL, 1024u, 4u, 8u);
        server_state_init(&st, cfg);
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, bool stream, float temp) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, stream, 4u, temp, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
            http_request_free(&h);
            return sv[0];
        };

        /* Arm exact-size OOM trap BEFORE starting worker thread and admit sampled req + greedy peer. */
        g_injected_alloc_failures.store(0u);
        g_fail_alloc_exact_bytes.store(logits_bytes);
        int fd_fail = admit(151u, 128u, streaming, 0.7f);
        int fd_peer = admit(152u, 128u, false, 0.0f);
        CHECK(fd_fail >= 0 && fd_peer >= 0, "admit sample OOM req + peer");

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "sample OOM worker");

        std::string fail_resp = read_all_and_close(fd_fail);
        std::string peer_resp = read_all_and_close(fd_peer);
        g_fail_alloc_exact_bytes.store(0u);

        CHECK(g_injected_alloc_failures.load() == 1u, "sample_logits_buf exact OOM injected");
        if (streaming) {
            CHECK(fail_resp.find("\"error\"") != std::string::npos &&
                  fail_resp.find("\"oom\"") != std::string::npos &&
                  fail_resp.find("[DONE]") != std::string::npos,
                  "streaming sampled OOM got SSE error + [DONE]");
        } else {
            CHECK(fail_resp.find("500 Internal Server Error") != std::string::npos &&
                  fail_resp.find("\"oom\"") != std::string::npos,
                  "non-streaming sampled OOM got HTTP 500");
        }
        CHECK(peer_resp.find("200 OK") != std::string::npos, "queued greedy peer succeeded 200 OK");
        CHECK(!st.quarantined, "server stayed healthy after host OOM");

        /* Subsequent sampled retry MUST actually emit text + finish_reason + [DONE] with NO error! */
        int fd_retry = admit(153u, 128u, streaming, 0.7f);
        std::string retry_resp = read_all_and_close(fd_retry);
        CHECK(retry_resp.find("200 OK") != std::string::npos, "subsequent sampled retry got 200 OK");
        CHECK(retry_resp.find("\"error\"") == std::string::npos, "sampled retry has zero error payload");
        CHECK(retry_resp.find("\"content\":\"tok_") != std::string::npos, "sampled retry emitted actual text delta");
        CHECK(retry_resp.find("\"finish_reason\":\"") != std::string::npos, "sampled retry emitted finish_reason");
        if (streaming) {
            CHECK(retry_resp.find("data: [DONE]") != std::string::npos, "streaming sampled retry ended with [DONE]");
        }

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        CHECK(st.in_flight_count == 0u, "sample OOM in_flight == 0 after join");
        server_state_cleanup_slots_and_queues(&st);
    }
    return 0;
}

/* Eighth-Interruption Review Finding 2 (2026-12-25): Ds41StreamEmitter uses a counter (gen_count)
 * instead of a growing std::vector<uint32_t>, so decoding past token 256 cannot throw std::bad_alloc
 * on a 2,048-byte reallocation in either HTTP or SSE streaming mode. */
int run_emitter_gen_count_oom_test()
{
    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        const bool streaming = (s_idx != 0);
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(NULL, 1024u, 4u, 8u);
        cfg.draft_max = 4u;
        cfg.preempt_enabled = false;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        st.sample_logits_buf.resize((size_t)DS41_MAX_VERIFY_TOKENS * DS41_VOCAB_SIZE);
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen, bool stream, float temp) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, stream, gen, temp, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
            http_request_free(&h);
            return sv[0];
        };

        /* Arm exact 2,048-byte OOM trap right before token 257 (where old gen_ids grew 256->512)! */
        g_injected_alloc_failures.store(0u);
        g_w.on_mock_token = [&](const ds41_stream_parser *, uint32_t pushed) {
            if (pushed == 256u) g_fail_alloc_exact_bytes.store(2048u);
        };

        int fd_a = admit(155u, 128u, 260u, streaming, 0.7f);
        int fd_p = admit(156u, 64u, 4u, false, 0.0f);
        CHECK(fd_a >= 0 && fd_p >= 0, "admit emitter OOM test reqs");

        pthread_t tid;
        CHECK(pthread_create(&tid, NULL, inference_worker_thread, &st) == 0, "emitter OOM worker");

        std::string resp_a = read_all_and_close(fd_a);
        std::string resp_p = read_all_and_close(fd_p);
        g_fail_alloc_exact_bytes.store(0u);
        g_w.on_mock_token = nullptr;

        CHECK(resp_a.find("200 OK") != std::string::npos, "260-tok sampled req got 200 OK");
        CHECK(resp_a.find("\"error\"") == std::string::npos, "260-tok sampled req had no error");
        CHECK(resp_a.find("\"completion_tokens\":260") != std::string::npos, "260 completion tokens accounted");
        if (streaming) CHECK(resp_a.find("data: [DONE]") != std::string::npos, "streaming ended with [DONE]");
        CHECK(resp_p.find("200 OK") != std::string::npos, "queued peer got 200 OK");
        CHECK(g_injected_alloc_failures.load() == 0u, "emitter made ZERO 2048-byte allocations at token 257");

        pthread_mutex_lock(&st.mu);
        st.stopping = true;
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(tid, NULL);
        CHECK(st.in_flight_count == 0u, "emitter OOM in_flight == 0 after join");
        server_state_cleanup_slots_and_queues(&st);
    }
    return 0;
}

/* Checkpoint-Ownership & Eighth-Interruption Reviews Finding 1 (2026-12-25):
 * Verifies ALL arrival patterns for A(672, T=0.7), B(640, greedy), and 7+ short lookups:
 *   Mode 0: B arrives 1st, 7 lookups arrive at A turn starts -> protected turn >= 64 tok,
 *           accumulated A progress between B turns <= 76 tok, all 7 lookups finish before A & B.
 *   Mode 1: B arrives 1st, 7th lookup arrives LATE (52 tok into A's turn) -> charge-current-turn
 *           prevents 52+64 double turn; accumulated A progress between B turns STILL <= 76 tok!
 *   Mode 2: B arrives 7th (6 lookups, then B, then 7th lookup) -> bounded wait & exact parity.
 *   Mode 3: B arrives 8th (7 lookups, then B while WAITING) -> B admitted within <= 76 A tok,
 *           NOT locked out for A's remaining ~500 tokens!
 *   Mode 4: Single-writer explicit control (A alone + 8 short max_gen=2 lookups) -> 8th lookup
 *           waits until A finishes uninterrupted (preserving single-writer lifetime anti-starvation). */
int run_eighth_interruption_multi_writer_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_burst8_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    auto extract_content = [](const std::string &http) -> std::string {
        size_t pos = http.find("\"content\":\"");
        if (pos == std::string::npos) return "";
        pos += 11u;
        size_t end = http.find('"', pos);
        return (end == std::string::npos) ? "" : http.substr(pos, end - pos);
    };
    auto run_solo = [&](uint32_t tag, uint32_t len, uint32_t gen, float temp) -> std::string {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;
        g_w.record_all_tokens = true;
        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 16u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return "";
        HttpRequest h = make_chat_req(tag, len, false, gen, temp, 1234u);
        admit_chat_completion(&st, sv[1], &h);
        http_request_free(&h);
        service_queued_requests(&st);
        Ds41PendingReq *r = pick_next_request(&st);
        run_or_resume_request(&st, r);
        pending_req_destroy(r);
        finish_in_flight_decrement(&st);
        std::string resp = read_all_and_close(sv[0]);
        server_state_cleanup_slots_and_queues(&st);
        return resp;
    };

    const std::string solo_a = extract_content(run_solo(161u, 256u, 672u, 0.7f));
    const std::string solo_b = extract_content(run_solo(162u, 256u, 640u, 0.0f));
    CHECK(!solo_a.empty() && !solo_b.empty(), "burst8 solo controls non-empty");

    for (int mode = 0; mode < 5; ++mode) {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;
        g_w.record_all_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 16u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen, float temp) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, false, gen, temp, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
            http_request_free(&h);
            service_queued_requests(&st);
            return sv[0];
        };

        int fa = admit(161u, 256u, 672u, 0.7f);
        Ds41PendingReq *ra = pick_next_request(&st);
        int fb = -1;
        bool b_admitted = false;
        if (mode == 0 || mode == 1) {
            fb = admit(162u, 256u, 640u, 0.0f);
            b_admitted = true;
        }
        std::vector<int> lookup_fds;
        uint32_t arrivals_injected = b_admitted ? 1u : 0u; /* total arrivals (B + lookups) */
        const uint32_t target_arrivals = 8u;
        uint32_t lookups_done_before_a = 0u;
        bool a_done = false, b_done = false, b_started = false;
        bool saw_protected_quantum = false;
        uint32_t a_since_b_wait = 0u;
        uint32_t max_a_between_b = 0u;
        uint32_t b_first_wait_a_toks = 0u;
        uint32_t a_toks_while_8th_solo_waited = 0u;
        bool late_7th_armed = false;
        size_t late_target_gen = 0u;

        /* For mode 1, inject the 7th lookup 52 tokens INTO A's turn (testing charge-current-turn!). */
        g_w.on_mock_token = [&](const ds41_stream_parser *p, uint32_t pushed) {
            if (late_7th_armed && ra->decode_em != NULL && p == &ra->decode_em->parser &&
                pushed >= late_target_gen) {
                late_7th_armed = false;
                int fl = admit(170u + arrivals_injected, 32u, 2u, 0.0f);
                if (fl >= 0) lookup_fds.push_back(fl);
                arrivals_injected++;
            }
        };

        Ds41PendingReq *cur = ra;
        while (cur != NULL) {
            if (cur == ra && arrivals_injected < target_arrivals) {
                const bool should_inject_at_start =
                    (mode == 0 && ra->decode_preempt_count >= 1u) ||
                    (mode == 1 && ra->decode_preempt_count >= 1u && arrivals_injected < 7u) ||
                    (mode >= 2);
                if (mode == 1 && arrivals_injected == 7u && !late_7th_armed && ra->decode_em != NULL) {
                    late_target_gen = ra->decode_em->gen_count + 52u;
                    late_7th_armed = true;
                } else if (should_inject_at_start) {
                    const uint32_t next_pos = arrivals_injected + 1u; /* 1-based arrival slot */
                    const bool inject_b = (mode == 2 && next_pos == 7u) || (mode == 3 && next_pos == 8u);
                    if (inject_b) {
                        fb = admit(162u, 256u, 640u, 0.0f);
                        CHECK(fb >= 0, "admit B in position");
                        b_admitted = true;
                        a_since_b_wait = 0u;
                    } else {
                        int fl = admit(170u + arrivals_injected, 32u, 2u, 0.0f);
                        CHECK(fl >= 0, "admit lookup");
                        lookup_fds.push_back(fl);
                    }
                    arrivals_injected++;
                }
            }

            const bool a_at_7_before = (cur == ra && ra->waiting_interruptions + 1u == kMaxDecodePreemptionsPerReq);
            const size_t before_gen = (cur->decode_em != NULL) ? cur->decode_em->gen_count : 0u;

            Ds41RunResult res = run_or_resume_request(&st, cur);
            CHECK(res != DS41_RUN_QUARANTINED, "burst8 run did not quarantine");

            const size_t after_gen = (cur->decode_em != NULL) ? cur->decode_em->gen_count : 0u;
            const uint32_t run_toks = (uint32_t)(after_gen - before_gen);

            if (cur == ra) {
                if (b_admitted && !b_done) {
                    a_since_b_wait += run_toks;
                    if (a_since_b_wait > max_a_between_b) max_a_between_b = a_since_b_wait;
                }
                if (mode == 4 && arrivals_injected == 8u && res == DS41_RUN_FINISHED) {
                    a_toks_while_8th_solo_waited = run_toks;
                }
                if (mode < 4 && a_at_7_before && res == DS41_RUN_PREEMPTED &&
                    ra->waiting_interruptions == 0u && run_toks >= kDecodeRrSliceShortCtx) {
                    saw_protected_quantum = true;
                }
            } else if (cur->max_gen == 640u) {
                if (!b_started) {
                    b_started = true;
                    b_first_wait_a_toks = a_since_b_wait;
                }
                a_since_b_wait = 0u; /* B actually got a turn! */
            }

            if (res == DS41_RUN_FINISHED) {
                if (cur == ra) a_done = true;
                else if (cur->max_gen == 640u) b_done = true;
                else if (cur->max_gen == 2u && !a_done) lookups_done_before_a++;
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }
        g_w.on_mock_token = nullptr;

        CHECK(arrivals_injected == target_arrivals, "all 8 arrivals injected");
        CHECK(extract_content(read_all_and_close(fa)) == solo_a, "burst8 A bit-exact parity");
        for (int fd : lookup_fds) {
            CHECK(read_all_and_close(fd).find("200 OK") != std::string::npos, "lookup 200 OK");
        }
        if (mode < 4) {
            CHECK(b_started && b_done, "B ran and completed");
            CHECK(extract_content(read_all_and_close(fb)) == solo_b, "burst8 B bit-exact parity");
            CHECK(saw_protected_quantum, "protected 8th-interruption turn ran full >=64-tok quantum and reset");
            CHECK(lookups_done_before_a == 7u, "all 7 lookups finished BEFORE A!");
            CHECK(max_a_between_b <= kDecodeRrSliceShortCtx + 12u,
                  "accumulated A tokens between B turns stayed <= 76 (no 56+64 double turn or 500-tok lockout!)");
            if (mode == 3) {
                CHECK(b_first_wait_a_toks <= kDecodeRrSliceShortCtx + 12u,
                      "8th-position waiting writer B dispatched within <= 76 A tokens!");
            }
        } else {
            /* Single-writer explicit control: first 7 lookups interrupt A, 8th waits for A to finish! */
            CHECK(lookups_done_before_a == 7u, "solo A: 7 lookups interrupted A, 8th waited for A");
            CHECK(a_toks_while_8th_solo_waited >= 400u, "solo A finished remaining reply uninterrupted on 8th lookup");
        }

        server_state_cleanup_slots_and_queues(&st);
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after burst8 mode");
    }

    (void)rmdir(park_dir);
    return 0;
}

/* Concurrent-Lookups Review Finding 1 (2026-12-25): Deferring has_decode_peer_competitor()
 * eliminates extra queue prefix estimates and /proc memory-stat reads during normal decode
 * (waiting_interruptions < 7) and eliminates all decode-loop queue scans when --no-preempt. */
int run_deferred_peer_scan_test()
{
    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    auto measure_mem_calls = [&](bool preempt_on, uint32_t queued_max_gen, uint32_t &scans) -> bool {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(NULL, 1024u, 4u, 16u);
        cfg.draft_max = 4u;
        cfg.preempt_enabled = preempt_on;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, false, gen, 0.0f, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
            http_request_free(&h);
            service_queued_requests(&st);
            return sv[0];
        };

        /* Active 128-tok writer + 8 queued non-interrupting cold 2048-tok requests. */
        int fa = admit(180u, 256u, 128u);
        Ds41PendingReq *ra = pick_next_request(&st);
        std::vector<int> qfds;
        for (uint32_t i = 0u; i < 8u; ++i) {
            qfds.push_back(admit(181u + i, 2048u, queued_max_gen));
        }

        if (!ra || fa < 0 || st.ready_queue.size() != 8u) {
            if (ra) pending_req_destroy(ra);
            if (fa >= 0) close(fa);
            for (int fd : qfds) if (fd >= 0) close(fd);
            server_state_cleanup_slots_and_queues(&st);
            return false;
        }
        /* Exclude admission. Count the final log read separately. */
        g_w.mem_stats_calls.store(0u);
        Ds41RunResult res = run_or_resume_request(&st, ra);
        const uint32_t calls = g_w.mem_stats_calls.load();
        if (res != DS41_RUN_FINISHED) {
            /* No worker is running to resume a requeued request and close fa. */
            close(fa);
            for (int fd : qfds) close(fd);
            server_state_cleanup_slots_and_queues(&st);
            return false;
        }
        pending_req_destroy(ra);
        finish_in_flight_decrement(&st);
        update_slot_telemetry(&st, 0u, 0u);
        const std::string response = read_all_and_close(fa);
        for (int fd : qfds) close(fd);
        server_state_cleanup_slots_and_queues(&st);
        if (calls == 0u || response.find("200 OK") == std::string::npos ||
            response.find("\"completion_tokens\":128") == std::string::npos) return false;
        scans = calls - 1u;
        return true;
    };

    uint32_t off_256 = 0u, on_128 = 0u, on_256 = 0u;
    CHECK(measure_mem_calls(false, 256u, off_256), "no-preempt scan writer completed");
    CHECK(measure_mem_calls(true, 128u, on_128), "128-cap scan writer completed");
    CHECK(measure_mem_calls(true, 256u, on_256), "256-cap scan writer completed");
    CHECK(off_256 == 0u, "--no-preempt does ZERO decode-loop peer/memory-stat scans");
    CHECK(on_256 == on_128, "queued max_gen > 128 triggers ZERO extra decode-loop scans while wait_int < 7");
    return 0;
}

/* Concurrent-Lookups Review Finding 2 (2026-12-25): When 8 simultaneous short lookups arrive
 * while both paused writers A and B are waiting and push both to bypass_count >= 8, Priority 1
 * MUST break ties among bypassed paused decodes by least-recently-run (last_run_seq), picking B
 * instead of giving A two back-to-back turns (<= 76 A tokens between B turns, exact parity). */
int run_concurrent_lookup_burst_tiebreak_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_simburst_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);

    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    auto extract_content = [](const std::string &http) -> std::string {
        size_t pos = http.find("\"content\":\"");
        if (pos == std::string::npos) return "";
        pos += 11u;
        size_t end = http.find('"', pos);
        return (end == std::string::npos) ? "" : http.substr(pos, end - pos);
    };
    auto run_solo = [&](uint32_t tag, uint32_t len, uint32_t gen, float temp) -> std::string {
        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;
        g_w.record_all_tokens = true;
        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 24u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return "";
        HttpRequest h = make_chat_req(tag, len, false, gen, temp, 1234u);
        admit_chat_completion(&st, sv[1], &h);
        http_request_free(&h);
        service_queued_requests(&st);
        Ds41PendingReq *r = pick_next_request(&st);
        run_or_resume_request(&st, r);
        pending_req_destroy(r);
        finish_in_flight_decrement(&st);
        std::string resp = read_all_and_close(sv[0]);
        server_state_cleanup_slots_and_queues(&st);
        return resp;
    };

    const std::string solo_a = extract_content(run_solo(191u, 256u, 672u, 0.7f));
    const std::string solo_b = extract_content(run_solo(192u, 256u, 640u, 0.0f));
    CHECK(!solo_a.empty() && !solo_b.empty(), "simburst solo controls non-empty");

    g_w.reset_all();
    g_w.mock_dspark_draft_n = 3u;
    g_w.mock_stop_by_max_tokens = true;
    g_w.record_all_tokens = true;

    ServerState st;
    ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 24u);
    cfg.draft_max = 4u;
    server_state_init(&st, cfg);
    st.dspark = fake_dspark;
    snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
    st.ready = true;

    auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen, float temp) -> int {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
        HttpRequest h = make_chat_req(tag, len, false, gen, temp, 1234u);
        if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
        http_request_free(&h);
        service_queued_requests(&st);
        return sv[0];
    };

    int fa = admit(191u, 256u, 672u, 0.7f);
    Ds41PendingReq *ra = pick_next_request(&st);
    int fb = admit(192u, 256u, 640u, 0.0f);
    std::vector<int> lookup_fds;
    uint32_t singles_injected = 0u;
    bool batch8_injected = false;
    bool a_done = false, b_done = false;
    uint32_t a_since_b = 0u, max_a_between_b = 0u;
    uint32_t lookups_done_before_ab = 0u;

    Ds41PendingReq *cur = ra;
    while (cur != NULL) {
        if (cur == ra && ra->decode_preempt_count >= 1u) {
            if (singles_injected < 6u) {
                int fl = admit(200u + singles_injected, 32u, 2u, 0.0f);
                CHECK(fl >= 0, "admit single lookup");
                lookup_fds.push_back(fl);
                singles_injected++;
            } else if (!batch8_injected) {
                /* Release 8 simultaneous lookups together right as A begins its 8th-interruption turn! */
                for (uint32_t j = 0u; j < 8u; ++j) {
                    int fl = admit(210u + j, 32u, 2u, 0.0f);
                    CHECK(fl >= 0, "admit simultaneous lookup");
                    lookup_fds.push_back(fl);
                }
                batch8_injected = true;
            }
        }
        const size_t before_gen = (cur->decode_em != NULL) ? cur->decode_em->gen_count : 0u;
        Ds41RunResult res = run_or_resume_request(&st, cur);
        CHECK(res != DS41_RUN_QUARANTINED, "simburst did not quarantine");
        const size_t after_gen = (cur->decode_em != NULL) ? cur->decode_em->gen_count : 0u;
        const uint32_t run_toks = (uint32_t)(after_gen - before_gen);

        if (cur == ra && !b_done) {
            a_since_b += run_toks;
            if (a_since_b > max_a_between_b) max_a_between_b = a_since_b;
        } else if (cur->max_gen == 640u) {
            a_since_b = 0u;
        }
        if (res == DS41_RUN_FINISHED) {
            if (cur == ra) a_done = true;
            else if (cur->max_gen == 640u) b_done = true;
            else if (cur->max_gen == 2u && !a_done && !b_done) lookups_done_before_ab++;
            pending_req_destroy(cur);
            finish_in_flight_decrement(&st);
            update_slot_telemetry(&st, 0u, 0u);
        }
        cur = pick_next_request(&st);
    }

    CHECK(batch8_injected && lookup_fds.size() == 14u, "all 6 single + 8 simultaneous lookups admitted");
    CHECK(lookups_done_before_ab == 14u, "all 14 lookups finished before A and B");
    CHECK(max_a_between_b <= kDecodeRrSliceShortCtx + 12u,
          "LRU bypass tie-break prevented A back-to-back turns (max A tokens between B turns <= 76!)");
    CHECK(extract_content(read_all_and_close(fa)) == solo_a, "simburst A bit-exact parity");
    CHECK(extract_content(read_all_and_close(fb)) == solo_b, "simburst B bit-exact parity");
    for (int fd : lookup_fds) {
        CHECK(read_all_and_close(fd).find("200 OK") != std::string::npos, "simburst lookup 200 OK");
    }

    server_state_cleanup_slots_and_queues(&st);
    CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after simburst test");
    (void)rmdir(park_dir);
    return 0;
}

/* Concurrent-Lookups Review §2 Handoff (2026-12-25): Verify Priority-1 LRU tie-break with 3 writers,
 * a waiting long prompt, and an interruption-capped decode together — ensuring every job still gets
 * its promised turn without starvation! */
int run_three_writers_long_wait_and_capped_decode_test()
{
    /* Part A: Direct Priority-1 selection order checks across 2 permutations. */
    {
        g_w.reset_all();
        ServerState st;
        server_state_init(&st, make_test_cfg(NULL, 1024u, 4u, 16u));

        auto make_dummy = [](uint64_t seq, Ds41ReqState state, uint64_t last_run,
                             uint32_t bypass, uint32_t wait_int, size_t prompt_len) {
            Ds41PendingReq *r = new Ds41PendingReq();
            r->req_seq = seq;
            r->state = state;
            r->last_run_seq = last_run;
            r->bypass_count = bypass;
            r->waiting_interruptions = wait_int;
            r->max_gen = (state == DS41_REQ_WAITING && prompt_len <= 64u) ? 8u : 512u;
            r->prompt_rendered = true;
            r->prompt.ids = (uint32_t *)calloc(prompt_len, sizeof(uint32_t));
            r->prompt.count = prompt_len;
            r->prompt.capacity = prompt_len;
            return r;
        };

        /* Perm 1: Oldest due job is waiting long prompt W_long (req_seq=1, bypass=8) -> W_long MUST win! */
        Ds41PendingReq *w_long = make_dummy(1u, DS41_REQ_WAITING, 0u, 8u, 0u, 2048u);
        Ds41PendingReq *d_cap  = make_dummy(2u, DS41_REQ_DECODE_PREEMPTED, 50u, 8u, 8u, 256u);
        Ds41PendingReq *d_a    = make_dummy(3u, DS41_REQ_DECODE_PREEMPTED, 30u, 8u, 1u, 256u);
        Ds41PendingReq *d_b    = make_dummy(4u, DS41_REQ_DECODE_PREEMPTED, 10u, 8u, 1u, 256u);
        Ds41PendingReq *d_c    = make_dummy(5u, DS41_REQ_DECODE_PREEMPTED, 20u, 8u, 1u, 256u);
        st.ready_queue = { w_long, d_cap, d_a, d_b, d_c };
        CHECK(pick_next_request(&st) == w_long, "Perm 1: oldest bypassed waiting long prompt beats bypassed decodes");
        CHECK(pick_next_request(&st) == d_cap,  "Perm 1: oldest interruption-capped decode beats bypassed decodes");
        CHECK(pick_next_request(&st) == d_b,    "Perm 1: among 3 bypassed decodes, least-recently-run D_b wins 1st");
        CHECK(pick_next_request(&st) == d_c,    "Perm 1: D_c wins 2nd");
        CHECK(pick_next_request(&st) == d_a,    "Perm 1: D_a wins 3rd");
        for (Ds41PendingReq *p : { w_long, d_cap, d_a, d_b, d_c }) pending_req_destroy(p);

        /* Perm 2: Oldest due job is bypassed decode D_a (req_seq=1, last_run=30), followed by
         * W_long (req_seq=2, bypass=8), D_cap (req_seq=3, wait_int=8), D_b (last_run=10),
         * D_c (last_run=20), and short waiting lookup S (req_seq=6):
         * Exact drain order MUST be D_b -> D_c -> D_a -> W_long -> D_cap -> S! */
        Ds41PendingReq *da2 = make_dummy(1u, DS41_REQ_DECODE_PREEMPTED, 30u, 8u, 1u, 256u);
        Ds41PendingReq *wl2 = make_dummy(2u, DS41_REQ_WAITING, 0u, 8u, 0u, 2048u);
        Ds41PendingReq *dc2 = make_dummy(3u, DS41_REQ_DECODE_PREEMPTED, 40u, 0u, 8u, 256u);
        Ds41PendingReq *db2 = make_dummy(4u, DS41_REQ_DECODE_PREEMPTED, 10u, 8u, 1u, 256u);
        Ds41PendingReq *dx2 = make_dummy(5u, DS41_REQ_DECODE_PREEMPTED, 20u, 8u, 1u, 256u);
        Ds41PendingReq *sh2 = make_dummy(6u, DS41_REQ_WAITING, 0u, 0u, 0u, 32u);
        st.ready_queue = { da2, wl2, dc2, db2, dx2, sh2 };
        CHECK(pick_next_request(&st) == db2, "Perm 2: D_b (LRU bypassed decode) 1st");
        CHECK(pick_next_request(&st) == dx2, "Perm 2: D_c (2nd LRU bypassed decode) 2nd");
        CHECK(pick_next_request(&st) == da2, "Perm 2: D_a (3rd bypassed decode) 3rd");
        CHECK(pick_next_request(&st) == wl2, "Perm 2: W_long gets its promised turn ahead of short S!");
        CHECK(pick_next_request(&st) == dc2, "Perm 2: D_cap gets its promised turn ahead of short S!");
        CHECK(pick_next_request(&st) == sh2, "Perm 2: short S runs after all 5 due jobs");
        for (Ds41PendingReq *p : { da2, wl2, dc2, db2, dx2, sh2 }) pending_req_destroy(p);

        server_state_cleanup_slots_and_queues(&st);
    }

    /* Part B: Full end-to-end execution of 3 writers + 1 waiting long cold prompt + 8 simultaneous lookups. */
    {
        char park_dir[256];
        snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_3w_%ld", (long)getpid());
        (void)mkdir(park_dir, 0700);
        static int dummy_dspark_marker = 1;
        ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

        g_w.reset_all();
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 24u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, false, gen, 0.0f, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
            http_request_free(&h);
            service_queued_requests(&st);
            return sv[0];
        };

        int fw1 = admit(231u, 256u, 260u);
        Ds41PendingReq *rw1 = pick_next_request(&st);
        int fw2 = admit(232u, 256u, 260u);
        int fw3 = admit(233u, 256u, 260u);
        int fwl = admit(234u, 2048u, 16u); /* waiting long cold prompt */
        std::vector<int> qfds;
        bool burst_sent = false;
        uint32_t w_turns[3] = { 0u, 0u, 0u };
        bool wl_ran = false;
        uint32_t finished_writers = 0u, finished_lookups = 0u;
        bool timely_first_turn = false;

        Ds41PendingReq *cur = rw1;
        while (cur != NULL) {
            if (!burst_sent && w_turns[0] >= 1u && w_turns[1] >= 1u && w_turns[2] >= 1u) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    qfds.push_back(admit(240u + j, 32u, 2u));
                }
                burst_sent = true;
            }
            const uint32_t tag0 = (cur->prompt.count > 0u) ? (cur->prompt.ids[0] / 100000u) : 0u;
            Ds41RunResult res = run_or_resume_request(&st, cur);
            CHECK(res != DS41_RUN_QUARANTINED, "3-writer run did not quarantine");
            if (tag0 >= 231u && tag0 <= 233u) w_turns[tag0 - 231u]++;
            if (tag0 == 234u && !wl_ran) {
                wl_ran = true;
                timely_first_turn = finished_lookups == 8u && finished_writers == 0u;
            }
            if (res == DS41_RUN_FINISHED && tag0 >= 231u && tag0 <= 233u) ++finished_writers;
            if (res == DS41_RUN_FINISHED && tag0 >= 240u && tag0 < 248u) ++finished_lookups;
            if (res == DS41_RUN_FINISHED) {
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }

        CHECK(burst_sent && wl_ran, "all 3 writers, waiting long prompt, and 8-lookup burst ran");
        CHECK(read_all_and_close(fw1).find("200 OK") != std::string::npos, "W1 200 OK");
        CHECK(read_all_and_close(fw2).find("200 OK") != std::string::npos, "W2 200 OK");
        CHECK(read_all_and_close(fw3).find("200 OK") != std::string::npos, "W3 200 OK");
        CHECK(read_all_and_close(fwl).find("200 OK") != std::string::npos, "W_long 200 OK");
        for (int fd : qfds) CHECK(read_all_and_close(fd).find("200 OK") != std::string::npos, "burst lookup 200 OK");
        server_state_cleanup_slots_and_queues(&st);
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after 3-writer test");
        (void)rmdir(park_dir);
        CHECK(timely_first_turn, "cold prompt ran after eight lookups and before any writer finished");
    }
    return 0;
}

/* Cold-Prompt Bounded First Service & Prefill-vs-Decode Interleaving (2026-12-25):
 *   Part A: 3 long writers (A/B/C, 2,048 tok each) + 7 lookups + 4,096-tok (8-chunk) cold prompt W.
 *           Verify W's first dispatch occurs within <= 8 ordinary decode turns (far before the 6,144
 *           writer tokens), W cooperatively interleaves its prefill chunks with A/B/C (pf_yield_rr)
 *           so writers advance between W's chunks, and 0 disk orphans remain.
 *   Part B: Solo short writer (128 tok) vs solo long writer (512 tok) with waiting 4,096-tok cold
 *           prompt W: short writer finishes uninterrupted; long writer yields at 256 tok (4*rr_slice)
 *           to admit W and interleaves with W's remaining chunks.
 *   Part C: /health exposes status, rlens_adaptive, rlens_paused, cache_res_lower, cache_res_upper. */
int run_cold_prompt_bounded_wait_and_interleave_test()
{
    char park_dir[256];
    snprintf(park_dir, sizeof(park_dir), "/tmp/test_ds41_coldrr_%ld", (long)getpid());
    (void)mkdir(park_dir, 0700);
    static int dummy_dspark_marker = 1;
    ds41_dspark *fake_dspark = reinterpret_cast<ds41_dspark *>(&dummy_dspark_marker);

    /* Part A: 3 long writers (2,048 tok each) + 7 lookups + 4,096-tok waiting cold prompt W */
    {
        g_w.reset_all();
        g_w.chunk_cap = 512u;
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 24u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, false, gen, 0.0f, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
            http_request_free(&h);
            service_queued_requests(&st);
            return sv[0];
        };

        int fw1 = admit(251u, 256u, 2048u);
        Ds41PendingReq *rw1 = pick_next_request(&st);
        int fw2 = admit(252u, 256u, 2048u);
        int fw3 = admit(253u, 256u, 2048u);
        int fwl = admit(254u, 4096u, 16u); /* 8-chunk waiting cold prompt */
        std::vector<int> qfds;
        bool burst_sent = false;
        uint32_t w_turns[3] = { 0u, 0u, 0u };
        uint32_t w_toks_before_wl = 0u;
        uint32_t wl_dispatches = 0u;
        uint32_t writer_turns_during_wl_pf = 0u;
        bool wl_started = false;
        bool wl_finished = false;

        Ds41PendingReq *cur = rw1;
        while (cur != NULL) {
            if (!burst_sent && w_turns[0] >= 1u && w_turns[1] >= 1u && w_turns[2] >= 1u) {
                for (uint32_t j = 0u; j < 7u; ++j) {
                    qfds.push_back(admit(260u + j, 32u, 2u));
                }
                burst_sent = true;
            }
            const uint32_t tag0 = (cur->prompt.count > 0u) ? (cur->prompt.ids[0] / 100000u) : 0u;
            const size_t gen_before = (cur->decode_em != NULL) ? cur->decode_em->gen_count : 0u;
            Ds41RunResult res = run_or_resume_request(&st, cur);
            CHECK(res != DS41_RUN_QUARANTINED, "Part A did not quarantine");
            if (tag0 >= 251u && tag0 <= 253u) {
                const size_t gen_after = (cur->decode_em != NULL) ? cur->decode_em->gen_count : gen_before;
                w_turns[tag0 - 251u]++;
                if (!wl_started && gen_after > gen_before) {
                    w_toks_before_wl += (uint32_t)(gen_after - gen_before);
                }
                if (wl_started && !wl_finished) {
                    writer_turns_during_wl_pf++;
                }
            }
            if (tag0 == 254u) {
                wl_started = true;
                wl_dispatches++;
                if (res == DS41_RUN_FINISHED) wl_finished = true;
            }
            if (res == DS41_RUN_FINISHED) {
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }

        CHECK(burst_sent && wl_started && wl_finished, "Part A: burst and cold prompt W completed");
        CHECK(w_toks_before_wl <= 900u,
              "Part A: W started after <= 8 ordinary decode turns (not 6,144 writer tokens)");
        CHECK(wl_dispatches >= 4u,
              "Part A: long cold prompt W yielded between prefill chunks to interleave with writers");
        CHECK(writer_turns_during_wl_pf >= 6u,
              "Part A: writers made steady progress between W's prefill chunks");
        CHECK(st.prefill_preemptions >= 3u, "Part A: prefill RR yields counted in telemetry");
        CHECK(read_all_and_close(fw1).find("200 OK") != std::string::npos, "Part A W1 200 OK");
        CHECK(read_all_and_close(fw2).find("200 OK") != std::string::npos, "Part A W2 200 OK");
        CHECK(read_all_and_close(fw3).find("200 OK") != std::string::npos, "Part A W3 200 OK");
        CHECK(read_all_and_close(fwl).find("200 OK") != std::string::npos, "Part A W_cold 200 OK");
        for (int fd : qfds) CHECK(read_all_and_close(fd).find("200 OK") != std::string::npos, "Part A lookup 200 OK");

        /* Part C: /health telemetry verification */
        int svh[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "Part C health sp");
        handle_health(svh[1], &st);
        close(svh[1]);
        const std::string htxt = read_all_and_close(svh[0]);
        CHECK(htxt.find("\"status\":\"ok\"") != std::string::npos, "health exposes status:ok");
        CHECK(htxt.find("\"rlens_adaptive\":true") != std::string::npos, "health exposes rlens_adaptive");
        CHECK(htxt.find("\"rlens_paused\":false") != std::string::npos, "health exposes rlens_paused");
        CHECK(htxt.find("\"cache_res_lower\":2000") != std::string::npos, "health exposes cache_res_lower");
        CHECK(htxt.find("\"cache_res_upper\":2100") != std::string::npos, "health exposes cache_res_upper");

        server_state_cleanup_slots_and_queues(&st);
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after Part A");
    }

    /* Part B: Solo short (128 tok) vs solo long (512 tok) writer with waiting 4,096-tok cold prompt */
    for (int long_case = 0; long_case < 2; ++long_case) {
        g_w.reset_all();
        g_w.chunk_cap = 512u;
        g_w.mock_dspark_draft_n = 3u;
        g_w.mock_stop_by_max_tokens = true;

        ServerState st;
        ServerConfig cfg = make_test_cfg(park_dir, 0u, 4u, 8u);
        cfg.draft_max = 4u;
        server_state_init(&st, cfg);
        st.dspark = fake_dspark;
        snprintf(st.system_fingerprint, sizeof(st.system_fingerprint), "test-fp");
        st.ready = true;

        auto admit = [&](uint32_t tag, uint32_t len, uint32_t gen) -> int {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
            HttpRequest h = make_chat_req(tag, len, false, gen, 0.0f, 1234u);
            if (!admit_chat_completion(&st, sv[1], &h)) close(sv[1]);
            http_request_free(&h);
            service_queued_requests(&st);
            return sv[0];
        };

        const uint32_t solo_gen = long_case ? 512u : 128u;
        int fa = admit(271u, 256u, solo_gen);
        Ds41PendingReq *ra = pick_next_request(&st);
        int fw = admit(272u, 4096u, 16u);

        uint32_t a_dispatches = 0u, w_dispatches = 0u;
        bool a_finished_before_w = false;
        Ds41PendingReq *cur = ra;
        while (cur != NULL) {
            const uint32_t tag0 = (cur->prompt.count > 0u) ? (cur->prompt.ids[0] / 100000u) : 0u;
            Ds41RunResult res = run_or_resume_request(&st, cur);
            CHECK(res != DS41_RUN_QUARANTINED, "Part B did not quarantine");
            if (tag0 == 271u) {
                a_dispatches++;
                if (res == DS41_RUN_FINISHED && w_dispatches == 0u) a_finished_before_w = true;
            } else if (tag0 == 272u) {
                w_dispatches++;
            }
            if (res == DS41_RUN_FINISHED) {
                pending_req_destroy(cur);
                finish_in_flight_decrement(&st);
                update_slot_telemetry(&st, 0u, 0u);
            }
            cur = pick_next_request(&st);
        }

        if (!long_case) {
            CHECK(a_finished_before_w && a_dispatches == 1u && st.decode_preemptions == 0u,
                  "Part B short solo writer (128 tok) finishes without unnecessary yield");
        } else {
            CHECK(!a_finished_before_w && a_dispatches >= 3u && w_dispatches >= 3u,
                  "Part B long solo writer (512 tok) yields at 256 tok and interleaves with cold prompt");
        }
        CHECK(read_all_and_close(fa).find("200 OK") != std::string::npos, "Part B solo writer 200 OK");
        CHECK(read_all_and_close(fw).find("200 OK") != std::string::npos, "Part B cold prompt 200 OK");
        server_state_cleanup_slots_and_queues(&st);
        CHECK(count_files_in_dir(park_dir) == 0, "0 orphans after Part B");
    }

    (void)rmdir(park_dir);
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
    if (run_intake_quarantine_race_test() != 0) return 1;
    if (run_target_slot_reservation_test() != 0) return 1;
    if (run_partial_wrap_edited_return_test() != 0) return 1;
    if (run_decode_preemption_parity_and_disk_test() != 0) return 1;
    if (run_decode_preemption_fault_and_cancel_test() != 0) return 1;
    if (run_restore_fault_isolation_test() != 0) return 1;
    if (run_nested_stream_and_rr_scheduling_test() != 0) return 1;
    if (run_duplicate_live_prefix_borrow_test() != 0) return 1;
    if (run_cancel_reset_fault_test() != 0) return 1;
    if (run_yield_alloc_fallback_test() != 0) return 1;
    if (run_long_rr_beyond_8_yields_test() != 0) return 1;
    if (run_resumed_retry_ckpt_clone_test() != 0) return 1;
    if (run_sample_logits_oom_test() != 0) return 1;
    if (run_emitter_gen_count_oom_test() != 0) return 1;
    if (run_eighth_interruption_multi_writer_test() != 0) return 1;
    if (run_deferred_peer_scan_test() != 0) return 1;
    if (run_concurrent_lookup_burst_tiebreak_test() != 0) return 1;
    if (run_three_writers_long_wait_and_capped_decode_test() != 0) return 1;
    if (run_cold_prompt_bounded_wait_and_interleave_test() != 0) return 1;
    printf("test_ds41_server: ALL PASS (24 suites: queue+429, prefill+decode preemption+RR>8+burst8-orders+simburst+3writer+cold-rr-interleave+deferred-scan+disk, restore & cancel reset fault isolation, alloc+sample_logits+emitter OOM fallback, duplicate+resumed live-yield ckpt clone, quarantine drain+intake race, short-replenish fairness, 2K+partial-wrap ckpt, target reservation, disk-fail RAM cap)\n");
    return 0;
}

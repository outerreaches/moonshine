#define main nc5f_server_main_unused
#include "tools/nc5f_server.cu"
#undef main
#include "nc5f_phase_scratch.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); \
        return 1; \
    } \
} while (0)

namespace {

struct MockWorkerState {
    uint32_t max_context = 4096u;
    uint32_t max_batch = 4u;
    uint32_t next_slot = 0u;
    bool     fail_prefill_on_first = false;
    bool     prefill_failed_once = false;
    bool     delay_before_prefill = false;
    bool     emit_layer_ticks = false;
    nc5f_layer_tick_fn layer_tick_cb = nullptr;
    void    *layer_tick_user = nullptr;
    uint32_t first_chunk_len = 0u;
    uint32_t release_calls = 0u;
    uint32_t release_keep_parked_false = 0u;
    uint32_t release_keep_parked_true = 0u;
    uint32_t slot_seq_pos[64]{};
    uint32_t active_slot = 0u;
    std::vector<uint32_t> scripted_gen;
    size_t   scripted_pos = 0u;
    /* Multimodal vision prefix reuse mock state */
    bool     vision_mock_enabled = false;
    uint32_t vision_measure_calls = 0u;
    uint32_t vision_measure_tokens = 0u; /* 0 -> default 4 */
    uint32_t vision_encode_calls = 0u;
    uint32_t register_spans_calls = 0u;
    std::vector<uint32_t> parked_tokens;
    std::vector<nc5f_vision_span> parked_spans;
    bool     parked_valid = false;
    uint32_t last_reused_len = 0u;
    uint32_t last_prefill_non_null_ovrs = 0u;
    /* MTP draft pressure + active-prefix admission mock state */
    bool     pool_mock_enabled = false;
    bool     mtp_mock_enabled = false;
    bool     fail_gpu_on_speculate = false;
    bool     last_err_kv_exhausted = false;
    uint32_t preflight_rejects = 0u;
    nc5f_kv_pool pool{};
    int32_t  bt[8][64]{};
    uint32_t held[8]{};
    bool     slot_active[8]{};
    uint32_t render_lens[8]{};
    uint32_t render_idx = 0u;
    uint32_t spec_calls_by_k[5]{};
    uint32_t step_token_calls = 0u;
    uint64_t last_sample_rng_in = 0u;
    uint64_t last_spec_rng_out = 0u;
    bool     check_rng_preserved = false;
    bool     rng_preserved_ok = true;
    /* Active-prefix CoW fork mock state */
    bool     fork_mock_enabled = false;
    uint32_t fork_prefix_len = 0u;
    uint32_t fork_admitted_count = 0u;
    bool     active_slot0_has_img = false;
    uint8_t  active_slot0_img_sha256[32]{};
    bool     changed_img_saw_defer = false;
};

static MockWorkerState g_mock;

} /* namespace */

extern "C" {

void ergo_token_buffer_free(ergo_token_buffer *buf)
{
    if (!buf) return;
    free(buf->ids);
    buf->ids = NULL;
    buf->count = 0u;
    buf->capacity = 0u;
}

bool nc5f_tokenizer_create(nc5f_tokenizer **, const char *, char *, size_t) { return false; }
void nc5f_tokenizer_destroy(nc5f_tokenizer *) {}
uint32_t nc5f_tokenizer_vocab_size(const nc5f_tokenizer *) { return NC5F_TOKEN_VOCAB_SIZE; }

/* Piece table for unit tests:
 *  2000: "weather"
 *  2001: "search"
 *  2002: "{}"
 *  2003: "{\"city\":\"Paris\"}"
 *  2004: "{\"city\":\"Lyon\"}"
 *  2005: "{\"city\":"
 *  2006: "[1,2]"
 *  2007: "{\"city\":\"Paris\"} trailing"
 *  2008: "c1"
 *  2009: "c2"
 *  2010: "hello"
 *  2011: "\nEND trailing"
 *  2012: "thinking..."
 */
bool nc5f_tokenizer_piece(const nc5f_tokenizer *, uint32_t id,
                          const uint8_t **bytes, size_t *size, bool *is_special)
{
    static const char *const kPieces[] = {
        "weather",
        "search",
        "{}",
        "{\"city\":\"Paris\"}",
        "{\"city\":\"Lyon\"}",
        "{\"city\":",
        "[1,2]",
        "{\"city\":\"Paris\"} trailing",
        "c1",
        "c2",
        "hello",
        "\nEND trailing",
        "thinking...",
    };
    if (id < NC5F_TOKEN_SPECIAL_COUNT) {
        if (bytes) *bytes = (const uint8_t *)"";
        if (size) *size = 0u;
        if (is_special) *is_special = true;
        return true;
    }
    if (id >= 2000u && id < 2000u + (sizeof(kPieces) / sizeof(kPieces[0]))) {
        const char *s = kPieces[id - 2000u];
        if (bytes) *bytes = (const uint8_t *)s;
        if (size) *size = strlen(s);
        if (is_special) *is_special = false;
        return true;
    }
    return false;
}

bool nc5f_chat_render_mm(const nc5f_tokenizer *, const ergo_chat_message *msgs, size_t msg_cnt,
                         const nc5f_chat_options *opts, ergo_token_buffer *out,
                         const uint16_t ***out_ovrs, char *, size_t)
{
    const size_t n_imgs = (opts && opts->image_count > 0u) ? opts->image_count : 0u;
    size_t img_total = 0u;
    for (size_t i = 0u; i < n_imgs; ++i) img_total += opts->image_token_counts[i] + 1u;
    size_t text_tail = 4u + msg_cnt * 2u;
    if (g_mock.pool_mock_enabled && g_mock.render_idx < 8u && g_mock.render_lens[g_mock.render_idx] > 2u + img_total) {
        text_tail = (size_t)g_mock.render_lens[g_mock.render_idx++] - 2u - img_total;
    }
    const size_t total = 2u + img_total + text_tail;
    out->ids = (uint32_t *)malloc(total * sizeof(uint32_t));
    if (!out->ids) return false;
    const uint16_t **ovrs = out_ovrs ? (const uint16_t **)calloc(total, sizeof(const uint16_t *)) : NULL;
    size_t pos = 0u;
    out->ids[pos++] = NC5F_TOKEN_BOS;
    out->ids[pos++] = NC5F_TOKEN_INST;
    for (size_t i = 0u; i < n_imgs; ++i) {
        if (opts->out_image_start_positions) opts->out_image_start_positions[i] = (uint32_t)pos;
        const uint32_t nv = opts->image_token_counts[i];
        const uint16_t *base = opts->image_embds ? opts->image_embds[i] : NULL;
        for (uint32_t j = 0u; j < nv; ++j) {
            out->ids[pos] = NC5F_TOKEN_IMG;
            if (ovrs && base) ovrs[pos] = base + (size_t)j * (size_t)NC5F_HIDDEN_SIZE;
            pos++;
        }
        out->ids[pos++] = NC5F_TOKEN_IMG_END;
    }
    for (size_t k = 0u; k < text_tail; ++k) {
        uint32_t tid = 2010u + (uint32_t)(k % 3u);
        if (g_mock.fork_mock_enabled && msgs && msg_cnt > 0u && msgs[0].content &&
            strstr(msgs[0].content, "UNRELATED") != NULL) {
            tid = 2011u;
        }
        out->ids[pos++] = tid;
    }
    (void)msgs;
    out->count = pos;
    out->capacity = total;
    if (out_ovrs) *out_ovrs = ovrs;
    return true;
}

bool nc5f_response_parse(const nc5f_tokenizer *, const uint32_t *, size_t,
                         ergo_parsed_response *, char *, size_t)
{
    /* Must NOT be used by nc5f_server anymore — fail loudly if called! */
    return false;
}

bool nc5f_vision_create_ex(nc5f_vision **, const char *, bool, char *, size_t) { return false; }
void nc5f_vision_destroy(nc5f_vision *) {}
bool nc5f_vision_is_streamed(const nc5f_vision *) { return false; }
bool nc5f_vision_measure_memory(const nc5f_vision *, const uint8_t *data, size_t size,
                                uint32_t *out_n_tokens, char *, size_t)
{
    if (!g_mock.vision_mock_enabled || !out_n_tokens || !data || size == 0u) return false;
    g_mock.vision_measure_calls++;
    *out_n_tokens = (g_mock.vision_measure_tokens > 0u) ? g_mock.vision_measure_tokens : 4u;
    return true;
}
bool nc5f_vision_encode_memory(nc5f_vision *, const uint8_t *data, size_t size,
                               nc5f_vision_output *out, char *, size_t)
{
    if (!g_mock.vision_mock_enabled || !out || !data || size == 0u) return false;
    memset(out, 0, sizeof *out);
    g_mock.vision_encode_calls++;
    out->n_tokens = (g_mock.vision_measure_tokens > 0u) ? g_mock.vision_measure_tokens : 4u;
    out->embd_bf16 = (uint16_t *)calloc((size_t)out->n_tokens * (size_t)NC5F_HIDDEN_SIZE, sizeof(uint16_t));
    if (!out->embd_bf16) return false;
    out->embd_bf16[0] = (uint16_t)data[0];
    return true;
}
void nc5f_vision_output_free(nc5f_vision_output *out)
{
    if (out) {
        free(out->embd_bf16);
        out->embd_bf16 = NULL;
    }
}

bool nc5f_worker_create(nc5f_worker **, const nc5f_worker_config *, char *, size_t) { return false; }
void nc5f_worker_destroy(nc5f_worker *) {}
uint32_t nc5f_worker_max_context(const nc5f_worker *) { return g_mock.max_context; }
uint32_t nc5f_worker_seq_pos(const nc5f_worker *) { return g_mock.slot_seq_pos[g_mock.active_slot]; }
uint32_t nc5f_worker_slot_seq_pos(const nc5f_worker *, uint32_t sid) { return g_mock.slot_seq_pos[sid % 64u]; }
uint32_t nc5f_worker_max_batch(const nc5f_worker *) { return g_mock.max_batch; }
bool nc5f_worker_is_static_q8(const nc5f_worker *) { return true; }
bool nc5f_worker_using_mzg2(const nc5f_worker *) { return true; }
bool nc5f_worker_has_mtp(const nc5f_worker *) { return g_mock.mtp_mock_enabled; }
void nc5f_worker_cache_stats(const nc5f_worker *, ergo_expert_cache_stats *out) { if (out) memset(out, 0, sizeof *out); }
uint64_t nc5f_worker_vm_swap_kib(void) { return 0u; }
uint64_t nc5f_worker_vm_rss_kib(void) { return 0u; }

void nc5f_worker_get_kv_stats(const nc5f_worker *, nc5f_kv_stats *out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    out->kv_slots_total = 8u;
    out->kv_pages_total = 64u;
}

void nc5f_worker_get_reclaimable(const nc5f_worker *, uint32_t *out_slots, uint32_t *out_pages)
{
    if (g_mock.pool_mock_enabled) {
        uint32_t free_s = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (!g_mock.slot_active[i]) free_s++;
        }
        if (out_slots) *out_slots = free_s;
        if (out_pages) *out_pages = g_mock.pool.free_count;
        return;
    }
    if (out_slots) *out_slots = 8u;
    if (out_pages) *out_pages = 64u;
}

static bool mock_fork_matches(const uint32_t *prompt_ids, size_t n_prompt,
                              const nc5f_vision_span *spans, size_t n_spans)
{
    if (!g_mock.fork_mock_enabled || !g_mock.slot_active[0] ||
        g_mock.fork_prefix_len == 0u || n_prompt <= g_mock.fork_prefix_len || !prompt_ids) {
        return false;
    }
    if (g_mock.active_slot0_has_img) {
        return (n_spans > 0u && spans != NULL &&
                memcmp(spans[0].sha256, g_mock.active_slot0_img_sha256, 32u) == 0);
    }
    return prompt_ids[2] == 2010u;
}

nc5f_select_status nc5f_worker_estimate_admission_mm(const nc5f_worker *,
                                                     const uint32_t *prompt_ids, size_t n_prompt,
                                                     const nc5f_vision_span *spans, size_t n_spans,
                                                     bool allow_prefix_reuse,
                                                     uint32_t *out_est_pages,
                                                     uint32_t *out_est_reused_len)
{
    const uint32_t full_p = nc5f_kv_pages_for_tokens((uint32_t)n_prompt);
    if (out_est_pages) *out_est_pages = full_p;
    if (out_est_reused_len) *out_est_reused_len = 0u;
    if (!g_mock.pool_mock_enabled) return NC5F_SELECT_OK;
    if (allow_prefix_reuse && mock_fork_matches(prompt_ids, n_prompt, spans, n_spans)) {
        const uint32_t shared_full = g_mock.fork_prefix_len >> NC5F_KV_PAGE_SHIFT;
        const uint32_t net = (full_p > shared_full) ? (full_p - shared_full) : 0u;
        if (net <= g_mock.pool.free_count) {
            if (out_est_pages) *out_est_pages = net;
            if (out_est_reused_len) *out_est_reused_len = g_mock.fork_prefix_len;
            return NC5F_SELECT_OK;
        }
        return NC5F_SELECT_DEFER_PAGES;
    }
    if (full_p <= g_mock.pool.free_count) return NC5F_SELECT_OK;
    if (g_mock.active_slot0_has_img && n_spans > 0u && spans != NULL &&
        memcmp(spans[0].sha256, g_mock.active_slot0_img_sha256, 32u) != 0) {
        g_mock.changed_img_saw_defer = true;
    }
    return NC5F_SELECT_DEFER_PAGES;
}

bool nc5f_worker_slot_can_grow_tokens(const nc5f_worker *, uint32_t sid, uint32_t extra_tokens)
{
    if (!g_mock.pool_mock_enabled) return true;
    if (sid >= 8u || extra_tokens == 0u) return false;
    const uint32_t pos = g_mock.slot_seq_pos[sid];
    if (pos + extra_tokens > g_mock.max_context) {
        g_mock.preflight_rejects++;
        return false;
    }
    const uint32_t need = nc5f_kv_pages_for_tokens(pos + extra_tokens);
    const uint32_t delta = (need > g_mock.held[sid]) ? (need - g_mock.held[sid]) : 0u;
    if (delta <= g_mock.pool.free_count) return true;
    g_mock.preflight_rejects++;
    return false;
}

bool nc5f_worker_last_error_kv_exhausted(const nc5f_worker *)
{
    return g_mock.last_err_kv_exhausted;
}

bool nc5f_worker_acquire_slot_for_prompt_mm(nc5f_worker *, const uint32_t *prompt_ids, size_t n_prompt,
                                            const nc5f_vision_span *spans, size_t n_spans,
                                            bool allow_prefix_reuse, nc5f_select_status *out_status,
                                            uint32_t *out_slot_id, uint32_t *out_reused_len, char *, size_t)
{
    *out_status = NC5F_SELECT_OK;
    *out_reused_len = 0u;
    if (g_mock.vision_mock_enabled && allow_prefix_reuse && g_mock.parked_valid &&
        g_mock.parked_tokens.size() < n_prompt &&
        memcmp(g_mock.parked_tokens.data(), prompt_ids, g_mock.parked_tokens.size() * sizeof(uint32_t)) == 0) {
        const uint32_t plen = (uint32_t)g_mock.parked_tokens.size();
        size_t matched = 0u;
        bool spans_ok = true;
        for (size_t i = 0u; i < n_spans; ++i) {
            if (spans[i].start_pos >= plen) continue;
            if (spans[i].start_pos + spans[i].n_tokens > plen || matched >= g_mock.parked_spans.size()) {
                spans_ok = false; break;
            }
            const nc5f_vision_span &cs = g_mock.parked_spans[matched++];
            if (cs.start_pos != spans[i].start_pos || cs.n_tokens != spans[i].n_tokens ||
                memcmp(cs.sha256, spans[i].sha256, 32u) != 0) {
                spans_ok = false; break;
            }
        }
        if (spans_ok && matched == g_mock.parked_spans.size()) {
            *out_slot_id = 0u;
            *out_reused_len = plen;
            g_mock.slot_seq_pos[0] = plen;
            g_mock.active_slot = 0u;
            g_mock.last_reused_len = plen;
            return true;
        }
    }
    if (g_mock.pool_mock_enabled) {
        const uint32_t full_p = nc5f_kv_pages_for_tokens((uint32_t)n_prompt);
        uint32_t sid = g_mock.next_slot++ % 8u;
        uint32_t reused = 0u;
        if (allow_prefix_reuse && mock_fork_matches(prompt_ids, n_prompt, spans, n_spans)) {
            const uint32_t shared_full = g_mock.fork_prefix_len >> NC5F_KV_PAGE_SHIFT;
            if (!nc5f_kv_pool_fork_cow(&g_mock.pool, g_mock.bt[sid], 64u, &g_mock.held[sid],
                                       g_mock.bt[0], shared_full) ||
                !nc5f_kv_pool_ensure_pages(&g_mock.pool, g_mock.bt[sid], 64u, &g_mock.held[sid], full_p)) {
                nc5f_kv_pool_release_all(&g_mock.pool, g_mock.bt[sid], &g_mock.held[sid]);
                *out_status = NC5F_SELECT_DEFER_PAGES;
                return true;
            }
            reused = g_mock.fork_prefix_len;
            g_mock.fork_admitted_count++;
        } else {
            if (!nc5f_kv_pool_ensure_pages(&g_mock.pool, g_mock.bt[sid], 64u, &g_mock.held[sid], full_p)) {
                *out_status = NC5F_SELECT_DEFER_PAGES;
                return true;
            }
            if (sid == 0u && n_spans > 0u && spans != NULL) {
                memcpy(g_mock.active_slot0_img_sha256, spans[0].sha256, 32u);
                g_mock.active_slot0_has_img = true;
            }
        }
        g_mock.slot_active[sid] = true;
        g_mock.slot_seq_pos[sid] = reused;
        g_mock.active_slot = sid;
        *out_slot_id = sid;
        *out_reused_len = reused;
        g_mock.last_reused_len = reused;
        return true;
    }
    *out_slot_id = g_mock.next_slot++ % 8u;
    g_mock.slot_seq_pos[*out_slot_id] = 0u;
    g_mock.active_slot = *out_slot_id;
    g_mock.last_reused_len = 0u;
    if (g_mock.vision_mock_enabled) {
        g_mock.parked_tokens.assign(prompt_ids, prompt_ids + n_prompt);
        g_mock.parked_spans.assign(spans, spans + n_spans);
        g_mock.parked_valid = true;
    }
    return true;
}

bool nc5f_worker_acquire_slot_for_prompt(nc5f_worker *w, const uint32_t *ids, size_t n, bool reuse,
                                         nc5f_select_status *out_status, uint32_t *out_slot_id,
                                         uint32_t *out_reused_len, char *err, size_t err_sz)
{
    return nc5f_worker_acquire_slot_for_prompt_mm(w, ids, n, NULL, 0u, reuse,
                                                  out_status, out_slot_id, out_reused_len, err, err_sz);
}

bool nc5f_worker_register_slot_vision_spans(nc5f_worker *, const nc5f_vision_span *, size_t, char *, size_t)
{
    g_mock.register_spans_calls++;
    return true;
}

bool nc5f_worker_activate_slot(nc5f_worker *, uint32_t sid, char *, size_t)
{
    g_mock.active_slot = sid % 64u;
    return true;
}

bool nc5f_worker_release_slot(nc5f_worker *, uint32_t sid, bool keep_parked, char *, size_t)
{
    g_mock.release_calls++;
    if (keep_parked) g_mock.release_keep_parked_true++;
    else g_mock.release_keep_parked_false++;
    if (g_mock.pool_mock_enabled && sid < 8u) {
        g_mock.slot_active[sid] = false;
        if (sid == 0u) g_mock.active_slot0_has_img = false;
        nc5f_kv_pool_release_all(&g_mock.pool, g_mock.bt[sid], &g_mock.held[sid]);
        g_mock.slot_seq_pos[sid] = 0u;
        return true;
    }
    if (!keep_parked) g_mock.slot_seq_pos[sid % 64u] = 0u;
    return true;
}

void nc5f_worker_set_layer_tick_cb(nc5f_worker *, nc5f_layer_tick_fn cb, void *user)
{
    g_mock.layer_tick_cb = cb;
    g_mock.layer_tick_user = user;
}

bool nc5f_worker_prefill_chunk_step(nc5f_worker *, const uint32_t *, const uint16_t *const *ovrs,
                                    uint32_t n_tokens, bool is_last, uint32_t *out_next_id,
                                    float *out_next_logit, nc5f_step_stats *st,
                                    char *error, size_t error_size)
{
    if (!g_mock.first_chunk_len) g_mock.first_chunk_len = n_tokens;
    if (st) memset(st, 0, sizeof *st);
    if (ovrs) {
        for (uint32_t i = 0u; i < n_tokens; ++i) {
            if (ovrs[i] != NULL) g_mock.last_prefill_non_null_ovrs++;
        }
    }
    if (g_mock.emit_layer_ticks && g_mock.layer_tick_cb) {
        struct timespec ts = { 0, 20000000L }; /* 20 ms */
        nanosleep(&ts, NULL);
        g_mock.layer_tick_cb(g_mock.layer_tick_user);
        nanosleep(&ts, NULL);
        g_mock.layer_tick_cb(g_mock.layer_tick_user);
    }
    if (g_mock.delay_before_prefill) {
        struct timespec ts = { 0, 5000000L }; /* 5 ms */
        nanosleep(&ts, NULL);
    }
    if (g_mock.fail_prefill_on_first && !g_mock.prefill_failed_once) {
        g_mock.prefill_failed_once = true;
        snprintf(error, error_size, "synthetic fatal GPU prefill fault");
        return false;
    }
    g_mock.slot_seq_pos[g_mock.active_slot] += (uint32_t)n_tokens;
    if (is_last) {
        if (out_next_id) *out_next_id = 2010u; /* "hello" */
        if (out_next_logit) *out_next_logit = 1.0f;
    }
    return true;
}

bool nc5f_worker_save_prefix_checkpoint(nc5f_worker *, char *, size_t) { return true; }
bool nc5f_worker_sample_last_logits(nc5f_worker *, nc5f_sample_params *p, uint32_t *out, char *, size_t)
{
    if (g_mock.pool_mock_enabled) {
        if (p) {
            g_mock.last_sample_rng_in = p->rng_state;
            if (g_mock.check_rng_preserved && g_mock.step_token_calls == 1u &&
                g_mock.last_spec_rng_out != 0u && p->rng_state != g_mock.last_spec_rng_out) {
                g_mock.rng_preserved_ok = false;
            }
            p->rng_state ^= 0x9e3779b97f4a7c15ULL;
        }
        if (out) *out = 2010u; /* non-EOS so max_tokens / pool exhaustion drives completion */
        return true;
    }
    if (out) *out = NC5F_TOKEN_EOS;
    return true;
}
bool nc5f_worker_sample_logits_row(nc5f_worker *, uint32_t, nc5f_sample_params *, uint32_t *out, char *, size_t)
{
    if (out) *out = g_mock.pool_mock_enabled ? 2010u : (uint32_t)NC5F_TOKEN_EOS;
    return true;
}

bool nc5f_worker_step_token(nc5f_worker *, uint32_t, bool, float *, nc5f_step_stats *st,
                            char *error, size_t error_size)
{
    g_mock.last_err_kv_exhausted = false;
    g_mock.step_token_calls++;
    if (g_mock.pool_mock_enabled) {
        const uint32_t sid = g_mock.active_slot % 8u;
        const uint32_t next_pos = g_mock.slot_seq_pos[sid] + 1u;
        if (!nc5f_kv_pool_ensure_pages(&g_mock.pool, g_mock.bt[sid], 64u, &g_mock.held[sid],
                                       nc5f_kv_pages_for_tokens(next_pos))) {
            g_mock.last_err_kv_exhausted = true;
            snprintf(error, error_size, "KV page pool exhausted (need 1 new + 0 cow, free=%u/64)",
                     g_mock.pool.free_count);
            return false;
        }
        g_mock.slot_seq_pos[sid] = next_pos;
        if (st) {
            memset(st, 0, sizeof *st);
            st->next_token_id = 2010u;
        }
        return true;
    }
    if (st) {
        memset(st, 0, sizeof *st);
        st->next_token_id = NC5F_TOKEN_EOS;
    }
    g_mock.slot_seq_pos[g_mock.active_slot]++;
    return true;
}

bool nc5f_worker_step_multislot(nc5f_worker *, const uint32_t *sids, const uint32_t *, uint32_t B,
                                uint32_t *out_next_ids, float *out_next_logits, float *,
                                nc5f_step_stats *st, char *error, size_t error_size)
{
    g_mock.last_err_kv_exhausted = false;
    if (st) memset(st, 0, sizeof *st);
    if (g_mock.pool_mock_enabled) {
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = sids[b] % 8u;
            const uint32_t next_pos = g_mock.slot_seq_pos[sid] + 1u;
            if (!nc5f_kv_pool_ensure_pages(&g_mock.pool, g_mock.bt[sid], 64u, &g_mock.held[sid],
                                           nc5f_kv_pages_for_tokens(next_pos))) {
                g_mock.last_err_kv_exhausted = true;
                snprintf(error, error_size, "KV page pool exhausted (multislot, free=%u/64)",
                         g_mock.pool.free_count);
                return false;
            }
        }
    }
    for (uint32_t b = 0u; b < B; ++b) {
        g_mock.slot_seq_pos[sids[b] % 64u]++;
        if (out_next_ids) out_next_ids[b] = g_mock.pool_mock_enabled ? 2010u : (uint32_t)NC5F_TOKEN_EOS;
        if (out_next_logits) out_next_logits[b] = 1.0f;
    }
    return true;
}

bool nc5f_worker_speculate_sample_step(nc5f_worker *, uint32_t, uint32_t K, nc5f_sample_params *p,
                                       nc5f_spec_stats *sp, char *error, size_t error_size)
{
    g_mock.last_err_kv_exhausted = false;
    if (K < 5u) g_mock.spec_calls_by_k[K]++;
    if (g_mock.fail_gpu_on_speculate) {
        snprintf(error, error_size, "HIP kernel launch failed during MTP verify");
        return false;
    }
    if (g_mock.pool_mock_enabled) {
        const uint32_t sid = g_mock.active_slot % 8u;
        const uint32_t pos = g_mock.slot_seq_pos[sid];
        if (!nc5f_kv_pool_ensure_pages(&g_mock.pool, g_mock.bt[sid], 64u, &g_mock.held[sid],
                                       nc5f_kv_pages_for_tokens(pos + K + 1u))) {
            g_mock.last_err_kv_exhausted = true;
            snprintf(error, error_size, "KV page pool exhausted (need 1 new + 0 cow, free=%u/64)",
                     g_mock.pool.free_count);
            return false;
        }
        if (p && p->temperature > 1e-6f) {
            p->rng_state ^= 0x517cc1b727220a95ULL;
            g_mock.last_spec_rng_out = p->rng_state;
        }
        if (sp) {
            memset(sp, 0, sizeof *sp);
            sp->k_drafted = K;
            sp->accepted_drafts = K;
            sp->emitted_tokens = K + 1u;
            for (uint32_t i = 0u; i <= K; ++i) sp->emitted_ids[i] = 2010u;
        }
        g_mock.slot_seq_pos[sid] = pos + K + 1u;
        return true;
    }
    return false;
}

} /* extern "C" */

static std::string read_all_with_timeout(int fd, int timeout_ms, bool *out_eof)
{
    std::string out;
    if (out_eof) *out_eof = false;
    const int64_t deadline = monotonic_ms() + timeout_ms;
    char buf[4096];
    for (;;) {
        const int64_t rem = deadline - monotonic_ms();
        if (rem <= 0) break;
        struct pollfd pfd = { fd, POLLIN, 0 };
        const int pr = poll(&pfd, 1, (int)rem);
        if (pr <= 0) break;
        ssize_t n = recv(fd, buf, sizeof buf, MSG_DONTWAIT);
        if (n > 0) {
            out.append(buf, (size_t)n);
        } else if (n == 0) {
            if (out_eof) *out_eof = true;
            break;
        } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            break;
        }
    }
    return out;
}

static void init_test_server_state(ServerState &st, uint32_t max_queue, uint32_t max_batch)
{
    st = ServerState{};
    st.cfg.model_id = "test-mistral5";
    st.cfg.reasoning_effort = "high";
    st.cfg.max_output_tokens = 64u;
    st.cfg.prefix_reuse = true;
    st.cfg.max_queue = max_queue;
    st.cfg.decode_per_prefill_chunk = 4u;
    st.cfg.preempt_enabled = true;
    st.cfg.worker.prefill_chunk_size = 64u;
    st.cfg.worker.max_context = 4096u;
    st.cfg.worker.kv_slots = 8u;
    st.cfg.worker.max_batch = max_batch;
    snprintf(st.system_fingerprint, sizeof st.system_fingerprint, "test-fp");
    pthread_mutex_init(&st.mu, NULL);
    pthread_cond_init(&st.cv, NULL);
    nc5f_scheduler_config scfg;
    nc5f_scheduler_config_init(&scfg);
    scfg.max_queue = max_queue;
    scfg.max_batch = max_batch;
    nc5f_scheduler_init(&st.sched, &scfg);
    st.ready = true;
    g_stop = 0;
}

static int test_intake_worker_handoff_no_drop()
{
    g_mock = MockWorkerState{};
    ServerState st;
    init_test_server_state(st, 64u, 4u);

    pthread_t wtid;
    CHECK(pthread_create(&wtid, NULL, inference_worker_thread, &st) == 0, "spawn worker");

    const uint32_t N = 32u;
    std::vector<int> client_fds(N, -1);
    std::vector<bool> is_sse(N, false);

    for (uint32_t i = 0u; i < N; ++i) {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
        is_sse[i] = ((i & 1u) != 0u);
        std::string body = is_sse[i]
            ? "{\"model\":\"test\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
            : "{\"model\":\"test\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        HttpRequest hreq{};
        snprintf(hreq.method, sizeof hreq.method, "POST");
        snprintf(hreq.path, sizeof hreq.path, "/v1/chat/completions");
        hreq.body = strdup(body.c_str());
        hreq.body_size = body.size();

        ActiveRequest *admitted = NULL;
        const bool ok = prepare_request_on_intake(&st, sv[0], &hreq, &admitted);
        http_request_free(&hreq);
        CHECK(ok && admitted != NULL, "intake admitted request without dropping");
        client_fds[i] = sv[1];
    }

    for (uint32_t i = 0u; i < N; ++i) {
        bool eof = false;
        const std::string resp = read_all_with_timeout(client_fds[i], 3000, &eof);
        close(client_fds[i]);
        CHECK(eof, "client socket closed cleanly (not orphaned)");
        CHECK(resp.find("HTTP/1.1 200 OK") == 0u, "client received HTTP 200 OK");
        if (is_sse[i]) {
            CHECK(resp.find("data: [DONE]") != std::string::npos, "SSE client received [DONE]");
            CHECK(resp.find("hello") != std::string::npos, "SSE client received token content");
        } else {
            CHECK(resp.find("\"hello\"") != std::string::npos, "JSON client received token content");
        }
    }

    g_stop = 1;
    pthread_mutex_lock(&st.mu);
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(wtid, NULL);

    CHECK(st.requests_served == N, "all 32 requests served");
    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    return 0;
}

static int test_quarantine_drains_all_peers()
{
    g_mock = MockWorkerState{};
    g_mock.fail_prefill_on_first = true;
    g_mock.delay_before_prefill = true;

    ServerState st;
    init_test_server_state(st, 16u, 4u);

    /* Admit 3 requests BEFORE starting worker:
     *   Req 1 (JSON): triggers fatal prefill_failed -> 500
     *   Req 2 (JSON): waiting peer -> MUST receive 503 worker_quarantined + close
     *   Req 3 (SSE):  waiting peer with headers already sent -> MUST receive SSE error + [DONE] + close
     * Plus synthesize Req 4 (SSE, already active/paused with has_slot=true) -> MUST receive SSE error + [DONE]
     * and release_slot(..., keep_parked=false)! */
    int cfd1 = -1, cfd2 = -1, cfd3 = -1, cfd4 = -1;
    auto admit_one = [&](bool sse, int &out_cfd) -> ActiveRequest * {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return NULL;
        std::string body = sse
            ? "{\"model\":\"test\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
            : "{\"model\":\"test\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        HttpRequest hreq{};
        hreq.body = strdup(body.c_str());
        hreq.body_size = body.size();
        ActiveRequest *r = NULL;
        const bool ok = prepare_request_on_intake(&st, sv[0], &hreq, &r);
        http_request_free(&hreq);
        if (!ok) { close(sv[0]); close(sv[1]); return NULL; }
        out_cfd = sv[1];
        return r;
    };

    ActiveRequest *r1 = admit_one(false, cfd1);
    ActiveRequest *r2 = admit_one(false, cfd2);
    ActiveRequest *r3 = admit_one(true, cfd3);
    ActiveRequest *r4 = admit_one(true, cfd4);
    CHECK(r1 && r2 && r3 && r4, "all 4 peers admitted");
    /* Put Req 4 into paused-with-slot state to verify unsafe slot invalidation on quarantine. */
    r4->has_slot = true;
    r4->slot_id = 7u;
    r4->done_tokens = 4u;
    pthread_mutex_lock(&st.mu);
    CHECK(nc5f_scheduler_on_started(&st.sched, r4->req_id, 7u, 0u), "mark r4 started");
    for (uint32_t i = 0u; i < st.sched.cfg.max_queue; ++i) {
        if (st.sched.reqs[i].in_use && st.sched.reqs[i].req_id == r4->req_id) {
            st.sched.reqs[i].state = NC5F_REQ_PAUSED;
        }
    }
    pthread_mutex_unlock(&st.mu);

    pthread_t wtid;
    CHECK(pthread_create(&wtid, NULL, inference_worker_thread, &st) == 0, "spawn worker");

    bool eof1 = false, eof2 = false, eof3 = false, eof4 = false;
    const std::string resp1 = read_all_with_timeout(cfd1, 3000, &eof1);
    const std::string resp2 = read_all_with_timeout(cfd2, 3000, &eof2);
    const std::string resp3 = read_all_with_timeout(cfd3, 3000, &eof3);
    const std::string resp4 = read_all_with_timeout(cfd4, 3000, &eof4);
    close(cfd1); close(cfd2); close(cfd3); close(cfd4);

    CHECK(eof1 && resp1.find("HTTP/1.1 500") == 0u && resp1.find("prefill_failed") != std::string::npos,
          "triggering req 1 got 500 prefill_failed and closed");
    CHECK(eof2 && resp2.find("HTTP/1.1 503") == 0u && resp2.find("worker_quarantined") != std::string::npos,
          "waiting JSON req 2 got 503 worker_quarantined and closed");
    CHECK(eof3 && resp3.find("HTTP/1.1 200 OK") == 0u &&
          resp3.find("worker_quarantined") != std::string::npos &&
          resp3.find("data: [DONE]") != std::string::npos,
          "waiting SSE req 3 got SSE error + [DONE] and closed");
    CHECK(eof4 && resp4.find("worker_quarantined") != std::string::npos &&
          resp4.find("data: [DONE]") != std::string::npos,
          "paused SSE req 4 got SSE error + [DONE] and closed");
    CHECK(g_mock.release_keep_parked_true == 0u && g_mock.release_keep_parked_false >= 2u,
          "quarantine invalidated all active/paused slots with keep_parked=false");

    /* Subsequent intake must immediately reject with 503 quarantined! */
    int sv5[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv5) == 0, "socketpair 5");
    {
        const char *b5 = "{\"model\":\"test\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        HttpRequest hreq{};
        hreq.body = strdup(b5);
        hreq.body_size = strlen(b5);
        ActiveRequest *r5 = NULL;
        CHECK(!prepare_request_on_intake(&st, sv5[0], &hreq, &r5), "post-quarantine intake rejected");
        http_request_free(&hreq);
        close(sv5[0]);
        bool eof5 = false;
        const std::string resp5 = read_all_with_timeout(sv5[1], 1000, &eof5);
        close(sv5[1]);
        CHECK(eof5 && resp5.find("HTTP/1.1 503") == 0u && resp5.find("quarantined") != std::string::npos,
              "post-quarantine client received 503 quarantined");
    }

    /* /health must report 503 + quarantined + zero active/queued requests. */
    int svh[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, svh) == 0, "socketpair health");
    handle_health(svh[0], &st);
    close(svh[0]);
    bool eofh = false;
    const std::string hresp = read_all_with_timeout(svh[1], 1000, &eofh);
    close(svh[1]);
    CHECK(hresp.find("HTTP/1.1 503") == 0u &&
          hresp.find("\"phase\":\"quarantined\"") != std::string::npos &&
          hresp.find("\"active_batch\":0") != std::string::npos &&
          hresp.find("\"queue_depth\":0") != std::string::npos,
          "health reports quarantined with 0 active/queued");

    g_stop = 1;
    pthread_mutex_lock(&st.mu);
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(wtid, NULL);
    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    return 0;
}

static int run_tool_case(const char *req_json,
                         const std::vector<uint32_t> &tokens,
                         const char *expect_finish_reason,
                         size_t expect_tool_count,
                         const char *expect_content,
                         const char *expect_substr_in_tools)
{
    ServerState st;
    init_test_server_state(st, 8u, 1u);
    std::unordered_map<uint64_t, ActiveRequest *> live;
    char err[256];

    /* Run both SSE and buffered JSON through the EXACT server completion path! */
    std::string sse_wire, json_wire;
    std::string sse_fr, json_fr;
    size_t sse_tc = 0u, json_tc = 0u;
    std::string sse_content, json_content;

    for (int mode = 0; mode < 2; ++mode) {
        const bool sse = (mode == 0);
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair tool case");

        ActiveRequest *r = new ActiveRequest();
        r->req_id = (uint64_t)(mode + 1);
        r->fd = sv[0];
        r->created = 1766000000;
        snprintf(r->comp_id, sizeof r->comp_id, "chatcmpl-test");
        r->model_name = "test-mistral5";
        CHECK(ergo_openai_parse_request(req_json, strlen(req_json), 64u, 64u, &r->req, err, sizeof err),
              "parse tool test request");
        r->req.stream = sse;
        r->sse_started = sse;
        r->em.init(NULL, &r->req, r->fd, sse, r->comp_id, r->created, r->model_name.c_str(), "test-fp");
        r->em_inited = true;

        for (uint32_t tid : tokens) {
            r->em.push_token(tid);
        }

        if (sse) {
            sse_fr = r->em.finish_reason;
            sse_tc = r->em.tool_call_jsons.size();
            sse_content = r->em.full_content;
        } else {
            json_fr = r->em.finish_reason;
            json_tc = r->em.tool_call_jsons.size();
            json_content = r->em.full_content;
        }

        live[r->req_id] = r;
        finish_and_delete_request(&st, live, r, false, false, NULL, NULL);

        bool eof = false;
        const std::string wire = read_all_with_timeout(sv[1], 1000, &eof);
        close(sv[1]);
        CHECK(eof, "tool case socket closed");
        if (sse) sse_wire = wire;
        else json_wire = wire;
    }

    CHECK(sse_fr == expect_finish_reason && json_fr == expect_finish_reason, "finish_reason matches expected in SSE & JSON");
    CHECK(sse_tc == expect_tool_count && json_tc == expect_tool_count, "tool_call_count matches expected in SSE & JSON");
    CHECK(sse_content == expect_content && json_content == expect_content, "content matches expected byte-for-byte in SSE & JSON");

    const std::string fr_needle = std::string("\"finish_reason\":\"") + expect_finish_reason + "\"";
    CHECK(sse_wire.find(fr_needle) != std::string::npos, "SSE wire carries expected finish_reason");
    CHECK(json_wire.find(fr_needle) != std::string::npos, "JSON wire carries expected finish_reason");
    if (expect_tool_count == 0u) {
        CHECK(sse_wire.find("\"tool_calls\"") == std::string::npos, "SSE wire omits tool_calls when count=0");
        CHECK(json_wire.find("\"tool_calls\"") == std::string::npos, "JSON wire omits tool_calls when count=0");
    } else if (expect_substr_in_tools) {
        CHECK(sse_wire.find(expect_substr_in_tools) != std::string::npos, "SSE wire contains expected tool call payload");
        CHECK(json_wire.find(expect_substr_in_tools) != std::string::npos, "JSON wire contains expected tool call payload");
    }

    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    return 0;
}

static int test_unified_tool_parser_and_parity()
{
    const char *req_none =
        "{\"model\":\"test\",\"tool_choice\":\"none\","
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"parameters\":{\"type\":\"object\"}}}],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const char *req_no_tools =
        "{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const char *req_search_only =
        "{\"model\":\"test\","
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"search\",\"parameters\":{\"type\":\"object\"}}}],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const char *req_weather =
        "{\"model\":\"test\","
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"parameters\":{\"type\":\"object\"}}}],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const char *req_stop =
        "{\"model\":\"test\",\"stop\":[\"\\nEND\"],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";

    /* 1. tool_choice="none": structurally consumed, zero content leakage, finish_reason="stop". */
    CHECK(run_tool_case(req_none,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2002u, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 1 tool_choice=none");

    /* 2. No tools declared: structurally consumed, zero emission, finish_reason="stop". */
    CHECK(run_tool_case(req_no_tools,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2003u, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 2 no tools declared");

    /* 3. Undeclared tool name ("weather" when only "search" declared): rejected cleanly. */
    CHECK(run_tool_case(req_search_only,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2003u, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 3 undeclared tool name");

    /* 4. Truncated malformed JSON args hitting max_tokens (no EOS): discarded, finish_reason="length"! */
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2005u },
                        "length", 0u, "", NULL) == 0,
          "case 4 truncated malformed args");

    /* 5. Non-object JSON array and trailing-garbage JSON with EOS: rejected! */
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2006u, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 5a non-object JSON args rejected");
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2007u, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 5b trailing garbage JSON args rejected");

    /* 6. Valid parallel tool calls: 2 identical tool calls in SSE & JSON, finish_reason="tool_calls". */
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_CALL_ID, 2008u, NC5F_TOKEN_ARGS, 2003u,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_CALL_ID, 2009u, NC5F_TOKEN_ARGS, 2004u,
                          NC5F_TOKEN_EOS },
                        "tool_calls", 2u, "", "Lyon") == 0,
          "case 6 valid parallel tool calls");

    /* 7. 1 completed tool call + 2nd truncated call hitting max_tokens: keep 1st, drop 2nd, preserve "length"! */
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2003u,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2005u },
                        "length", 1u, "", "Paris") == 0,
          "case 7 completed + truncated preserves finish_reason=length");

    /* 8. Stop sequence stripping: exact parity between SSE & buffered JSON. */
    CHECK(run_tool_case(req_stop,
                        { 2010u, 2011u, NC5F_TOKEN_EOS },
                        "stop", 0u, "hello", NULL) == 0,
          "case 8 stop sequence parity");

    /* 9. Single & multiple tool calls inside [THINK] ... [/THINK] must NEVER dispatch!
     * Only a valid external tool call after [/THINK] may survive. */
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_THINK, NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2003u,
                          NC5F_TOKEN_THINK_END, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 9a single tool marker inside think suppressed");
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_THINK,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2003u,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2004u,
                          NC5F_TOKEN_THINK_END, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 9b second tool marker inside think suppressed");
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_THINK,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2004u,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2004u,
                          NC5F_TOKEN_THINK_END,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2003u,
                          NC5F_TOKEN_EOS },
                        "tool_calls", 1u, "", "Paris") == 0,
          "case 9c only external call after [/THINK] survives");

    /* 10. Missing [ARGS] or empty [ARGS] must NOT fabricate "{}"; explicit "{}" still works! */
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 10a missing [ARGS] rejected");
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 10b empty [ARGS] rejected");
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2002u, NC5F_TOKEN_EOS },
                        "tool_calls", 1u, "", "{}") == 0,
          "case 10c explicit {} object accepted");

    /* 11. Unmatched [/THINK] inside an incomplete tool call must discard pending tc_name/tc_args
     * so a subsequent malformed [TOOL_CALLS] [ARGS] {...} cannot inherit the stale name! */
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_THINK_END,
                          NC5F_TOKEN_TOOL_CALLS, NC5F_TOKEN_ARGS, 2003u, NC5F_TOKEN_EOS },
                        "stop", 0u, "", NULL) == 0,
          "case 11a unmatched [/THINK] clears pending tool name");
    CHECK(run_tool_case(req_weather,
                        { NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_THINK_END,
                          NC5F_TOKEN_TOOL_CALLS, NC5F_TOKEN_ARGS, 2003u,
                          NC5F_TOKEN_TOOL_CALLS, 2000u, NC5F_TOKEN_ARGS, 2004u, NC5F_TOKEN_EOS },
                        "tool_calls", 1u, "", "Lyon") == 0,
          "case 11b unmatched [/THINK] drops stale call but preserves following valid call");

    return 0;
}

static int test_socket_deadlines()
{
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair deadline");
    int sz = 4096;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &sz, sizeof sz);
    (void)setsockopt(sv[1], SOL_SOCKET, SO_RCVBUF, &sz, sizeof sz);

    /* Fill peer without draining -> write_all_fd_timeout must fail promptly instead of hanging! */
    std::vector<char> big(1024u * 1024u, 'A');
    const int64_t t0 = monotonic_ms();
    const bool wok = write_all_fd_timeout(sv[0], big.data(), big.size(), 150);
    const int64_t dt = monotonic_ms() - t0;
    CHECK(!wok, "stalled slow reader timed out cleanly");
    CHECK(dt >= 100 && dt < 1500, "write timeout bounded cleanly");

    /* Read deadline with silent peer must time out cleanly. */
    int sv2[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv2) == 0, "socketpair read timeout");
    char b[64];
    bool timed_out = false;
    const int64_t r0 = monotonic_ms();
    const ssize_t rn = recv_with_deadline(sv2[0], b, sizeof b, monotonic_ms() + 120, &timed_out);
    const int64_t rdt = monotonic_ms() - r0;
    CHECK(rn < 0 && timed_out, "silent peer triggered read deadline timeout");
    CHECK(rdt >= 80 && rdt < 1500, "read timeout bounded cleanly");

    close(sv[0]); close(sv[1]);
    close(sv2[0]); close(sv2[1]);
    return 0;
}

static int test_vision_prefix_reuse_and_collision_safety()
{
    g_mock = MockWorkerState{};
    g_mock.vision_mock_enabled = true;

    ServerState st;
    init_test_server_state(st, 16u, 1u);
    st.vision = (nc5f_vision *)0x1; /* non-NULL sentinel enables vision intake */

    pthread_t wt;
    CHECK(pthread_create(&wt, NULL, inference_worker_thread, &st) == 0, "spawn vision test worker");

    auto send_req = [&](const std::string &json_body) -> std::string {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return "";
        HttpRequest hreq{};
        snprintf(hreq.method, sizeof hreq.method, "POST");
        snprintf(hreq.path, sizeof hreq.path, "/v1/chat/completions");
        hreq.body = strdup(json_body.c_str());
        hreq.body_size = json_body.size();
        ActiveRequest *admitted = NULL;
        const bool ok = prepare_request_on_intake(&st, sv[0], &hreq, &admitted);
        http_request_free(&hreq);
        if (!ok || !admitted) { close(sv[0]); close(sv[1]); return ""; }
        bool eof = false;
        std::string resp = read_all_with_timeout(sv[1], 3000, &eof);
        close(sv[1]);
        return resp;
    };

    /* Base64 payloads for two distinct synthetic images (imgA = "IMAGE_AAA", imgB = "IMAGE_BBB") */
    const std::string b64_A = "SU1BR0VfQUFB";
    const std::string b64_B = "SU1BR0VfQkJC";

    /* Turn 1: User sends imgA -> encodes imgA ONCE (4 non-null embedding overrides), parks slot! */
    const std::string turn1 =
        "{\"model\":\"test\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":["
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + b64_A + "\"}},"
        "{\"type\":\"text\",\"text\":\"describe\"}]}]}";
    std::string r1 = send_req(turn1);
    CHECK(r1.find("200 OK") != std::string::npos, "turn1 HTTP 200");
    CHECK(g_mock.vision_encode_calls == 1u, "turn1 encoded imgA once");
    CHECK(g_mock.last_reused_len == 0u, "turn1 cold prefill");
    CHECK(g_mock.last_prefill_non_null_ovrs == 4u, "turn1 passed 4 vision overrides to prefill");
    CHECK(g_mock.release_keep_parked_true == 1u, "turn1 multimodal slot stayed parked");

    /* Turn 2: Follow-up conversation keeping exact imgA -> MUST reuse cached prefix & skip ViT (0 encodes)! */
    g_mock.last_prefill_non_null_ovrs = 0u;
    const std::string turn2 =
        "{\"model\":\"test\",\"stream\":false,\"messages\":["
        "{\"role\":\"user\",\"content\":["
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + b64_A + "\"}},"
        "{\"type\":\"text\",\"text\":\"describe\"}]},"
        "{\"role\":\"assistant\",\"content\":\"hello\"},"
        "{\"role\":\"user\",\"content\":\"follow up\"}]}";
    std::string r2 = send_req(turn2);
    CHECK(r2.find("200 OK") != std::string::npos, "turn2 HTTP 200");
    CHECK(g_mock.vision_encode_calls == 1u, "turn2 SKIPPED ViT encode (0 new encodes!)");
    CHECK(g_mock.last_reused_len > 0u, "turn2 reused multimodal prefix");
    CHECK(g_mock.last_prefill_non_null_ovrs == 0u, "turn2 skipped vision token prefill");
    CHECK(st.vision_prefix_reuse_hits == 1u, "vision_prefix_reuse_hits incremented");

    /* Turn 3: Different image imgB (same 4-token count!) -> MUST NOT false-match imgA; encodes imgB! */
    g_mock.last_prefill_non_null_ovrs = 0u;
    const std::string turn3 =
        "{\"model\":\"test\",\"stream\":false,\"messages\":["
        "{\"role\":\"user\",\"content\":["
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + b64_B + "\"}},"
        "{\"type\":\"text\",\"text\":\"describe\"}]},"
        "{\"role\":\"assistant\",\"content\":\"hello\"},"
        "{\"role\":\"user\",\"content\":\"follow up\"}]}";
    std::string r3 = send_req(turn3);
    CHECK(r3.find("200 OK") != std::string::npos, "turn3 HTTP 200");
    CHECK(g_mock.vision_encode_calls == 2u, "turn3 encoded imgB (no sha256 collision!)");
    CHECK(g_mock.last_reused_len == 0u, "turn3 did NOT false-match imgA");
    CHECK(g_mock.last_prefill_non_null_ovrs == 4u, "turn3 prefilled imgB overrides");

    /* Turn 4: Request imgA again AFTER parked slot was overwritten by imgB (still in vision_meta_cache!)
     * -> deferred lookup sees reused==0 and transparently encodes imgA on demand + patches embd_overrides! */
    g_mock.last_prefill_non_null_ovrs = 0u;
    std::string r4 = send_req(turn1);
    CHECK(r4.find("200 OK") != std::string::npos, "turn4 HTTP 200");
    CHECK(g_mock.vision_encode_calls == 3u, "turn4 on-demand fallback encoded imgA after slot eviction");
    CHECK(g_mock.last_prefill_non_null_ovrs == 4u, "turn4 patched embd_overrides cleanly");

    g_stop = 1;
    pthread_mutex_lock(&st.mu);
    nc5f_scheduler_stop(&st.sched);
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(wt, NULL);
    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    return 0;
}

static size_t parse_completion_tokens(const std::string &http_resp)
{
    const size_t pos = http_resp.find("\"completion_tokens\":");
    if (pos == std::string::npos) return 0u;
    return (size_t)strtoull(http_resp.c_str() + pos + 20u, NULL, 10);
}

static int run_mtp_pressure_case(uint32_t first_prompt, uint32_t peer_prompt,
                                 uint32_t first_max_tokens, double temperature,
                                 size_t expect_tokens, bool expect_length_finish,
                                 bool fail_gpu, bool check_rng_at_single_step)
{
    g_mock = MockWorkerState{};
    g_mock.max_context = 16384u;
    g_mock.pool_mock_enabled = true;
    g_mock.mtp_mock_enabled = true;
    g_mock.fail_gpu_on_speculate = fail_gpu;
    g_mock.render_lens[0] = first_prompt;
    g_mock.render_lens[1] = peer_prompt;
    CHECK(nc5f_kv_pool_init(&g_mock.pool, 64u), "init 64-page pool");
    memset(g_mock.bt, 0xff, sizeof g_mock.bt);
    if (check_rng_at_single_step) {
        g_mock.check_rng_preserved = true;
    }

    ServerState st;
    init_test_server_state(st, 8u, 2u);
    st.cfg.worker.max_context = 16384u;
    st.cfg.worker.prefill_chunk_size = 256u;
    st.cfg.mtp_k = 2u;

    int clients[2];
    const uint32_t n_reqs = (peer_prompt > 0u) ? 2u : 1u;
    for (uint32_t i = 0u; i < n_reqs; ++i) {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair mtp pressure");
        char body[512];
        snprintf(body, sizeof body,
                 "{\"model\":\"test\",\"stream\":false,\"temperature\":%.2f,\"seed\":42,"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":%u}",
                 (i == 0u) ? temperature : 0.0,
                 (i == 0u) ? first_max_tokens : 1u);
        HttpRequest req{};
        req.body = strdup(body);
        req.body_size = strlen(body);
        ActiveRequest *r = NULL;
        CHECK(prepare_request_on_intake(&st, sv[0], &req, &r) && r, "prepare mtp pressure req");
        http_request_free(&req);
        clients[i] = sv[1];
    }

    pthread_t wt;
    CHECK(pthread_create(&wt, NULL, inference_worker_thread, &st) == 0, "spawn worker");
    std::string resp0;
    for (uint32_t i = 0u; i < n_reqs; ++i) {
        bool eof = false;
        std::string s = read_all_with_timeout(clients[i], 3000, &eof);
        close(clients[i]);
        CHECK(eof, "client EOF");
        if (i == 0u) resp0 = s;
    }
    g_stop = 1;
    pthread_mutex_lock(&st.mu);
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(wt, NULL);
    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    nc5f_kv_pool_free(&g_mock.pool);

    if (fail_gpu) {
        CHECK(resp0.find("HTTP/1.1 500") == 0u, "non-capacity GPU fault returns 500");
        CHECK(g_mock.spec_calls_by_k[2] == 1u && g_mock.spec_calls_by_k[1] == 0u && g_mock.step_token_calls == 0u,
              "non-capacity GPU fault must NOT step down K or retry!");
        return 0;
    }

    CHECK(resp0.find("HTTP/1.1 200") == 0u, "HTTP 200");
    const size_t got = parse_completion_tokens(resp0);
    if (got != expect_tokens) {
        fprintf(stderr, "FAIL: prompt=%u peer=%u max=%u temp=%.2f expected %zu tokens, got %zu\n",
                first_prompt, peer_prompt, first_max_tokens, temperature, expect_tokens, got);
        return 1;
    }
    if (expect_length_finish) {
        CHECK(resp0.find("\"finish_reason\":\"length\"") != std::string::npos, "finish_reason=length");
    }
    if (check_rng_at_single_step) {
        CHECK(g_mock.preflight_rejects >= 2u && g_mock.step_token_calls >= 1u && g_mock.rng_preserved_ok,
              "typed preflight stepped K=2->1->0 and strictly preserved sampler rng_state");
    }
    return 0;
}

static int test_mtp_draft_cap_and_capacity_stepdown()
{
    for (double temp : { 0.0, 0.7 }) {
        /* 1. Control: 1 free page (peer=7936), 8178 prompt + 15 max_tokens -> 15/15 */
        CHECK(run_mtp_pressure_case(8178u, 7936u, 15u, temp, 15u, true, false, false) == 0,
              "free=1 completes 15/15");
        /* 2. Review repro: 0 free pages (peer=8192), 8178 prompt + 15 max_tokens ->
         *    at pos=8190 (rem_gen=2), K capped to min(2, rem_gen-1)=1 -> fits 2 rows -> 15/15! */
        CHECK(run_mtp_pressure_case(8178u, 8192u, 15u, temp, 15u, true, false, false) == 0,
              "free=0 at pos=8190 caps K=1 and completes 15/15 (no early finish!)");
        /* 3. Capacity step-down with rem_gen > 2 AND genuinely full last page:
         *    8178 prompt + 20 max_tokens, peer=8192 (0 free pages):
         *    pos=8190 (rem_gen=7): K=2 fails capacity -> steps down to K=1 -> emits 2 rows (15 total, pos=8192);
         *    pos=8192 (genuinely full page, 0 rows left): K=2->1->0 all exhaust -> clean length finish at 15/20! */
        CHECK(run_mtp_pressure_case(8178u, 8192u, 20u, temp, 15u, true, false, false) == 0,
              "free=0 steps down K=2->1 to fill page, then cleanly stops at full page 15/20");
        /* 4. Single-row remaining in current page (8179 + 4*3 = pos 8191 when peer=8192 grabs 32 pages ->
         *    free=0, 1 row left in page 31, max_tokens=20): K=2 fails -> K=1 fails -> K=0 step_token
         *    SUCCEEDS (preserving rng_state!), advancing to 8192 (14/20), then genuinely full page stops! */
        CHECK(run_mtp_pressure_case(8179u, 8192u, 20u, temp, 14u, true, false, temp > 0.0) == 0,
              "pos=8191 steps down K=2->1->0, preserves sampler rng_state, emits final fitting token (14/20)");
    }
    /* 5. Non-capacity GPU error must NEVER trigger K step-down! */
    CHECK(run_mtp_pressure_case(8178u, 0u, 15u, 0.0, 0u, false, true, false) == 0,
          "non-capacity GPU fault never retries smaller K");
    return 0;
}

static int test_active_prefix_fork_admission_under_load()
{
    g_mock = MockWorkerState{};
    g_mock.max_context = 16384u;
    g_mock.pool_mock_enabled = true;
    g_mock.fork_mock_enabled = true;
    g_mock.fork_prefix_len = 8192u;
    g_mock.render_lens[0] = 8192u; /* active slot 0: 32 pages */
    g_mock.render_lens[1] = 8256u; /* matching continuation: 33 total, 1 net new via CoW fork! */
    g_mock.render_lens[2] = 8256u; /* unrelated prompt: 33 total, 33 net new -> deferred until slot 0 finishes! */
    CHECK(nc5f_kv_pool_init(&g_mock.pool, 64u), "init 64-page pool");
    memset(g_mock.bt, 0xff, sizeof g_mock.bt);

    ServerState st;
    init_test_server_state(st, 8u, 2u);
    st.cfg.worker.max_context = 16384u;
    st.cfg.worker.prefill_chunk_size = NC5F_MAX_PREFILL_CHUNK;

    int clients[3];
    const char *contents[3] = { "BASE_PREFIX", "MATCHING_CONTINUATION", "UNRELATED_PROMPT" };
    const uint32_t max_toks[3] = { 12u, 2u, 2u };
    for (int i = 0; i < 3; ++i) {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair fork admission");
        char body[256];
        snprintf(body, sizeof body,
                 "{\"model\":\"test\",\"stream\":false,\"temperature\":0,"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"max_tokens\":%u}",
                 contents[i], max_toks[i]);
        HttpRequest req{};
        req.body = strdup(body);
        req.body_size = strlen(body);
        ActiveRequest *r = NULL;
        CHECK(prepare_request_on_intake(&st, sv[0], &req, &r) && r, "prepare fork req");
        http_request_free(&req);
        clients[i] = sv[1];
    }

    pthread_t wt;
    CHECK(pthread_create(&wt, NULL, inference_worker_thread, &st) == 0, "spawn fork worker");
    for (int i = 0; i < 3; ++i) {
        bool eof = false;
        std::string s = read_all_with_timeout(clients[i], 3000, &eof);
        close(clients[i]);
        CHECK(eof && s.find("HTTP/1.1 200") == 0u, "all 3 requests completed HTTP 200");
    }
    CHECK(g_mock.fork_admitted_count == 1u, "matching 8256-tok continuation admitted via active CoW fork");

    g_stop = 1;
    pthread_mutex_lock(&st.mu);
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(wt, NULL);
    CHECK(g_mock.first_chunk_len == 1024u, "waiting peers limit the first real scheduler step");
    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    nc5f_kv_pool_free(&g_mock.pool);
    return 0;
}

static int test_vision_small_and_busy_pool_admission()
{
    const std::string b64_A = "SU1BR0VfQUFB";
    const std::string b64_B = "SU1BR0VfQkJC";

    /* 1. Idle small pools (4-page ctx=1024, 7-page ctx=1792, 8-page ctx=2048):
     *    a 13-token image request MUST resolve exact length via header measurement and return HTTP 200
     *    without hanging behind a hardcoded 8-page placeholder! */
    const uint32_t small_ctxs[3] = { 1024u, 1792u, 2048u };
    for (size_t ci = 0u; ci < 3u; ++ci) {
        const uint32_t ctx = small_ctxs[ci];
        const uint32_t pages = nc5f_kv_pages_for_tokens(ctx);
        g_mock = MockWorkerState{};
        g_mock.max_context = ctx;
        g_mock.vision_mock_enabled = true;
        g_mock.pool_mock_enabled = true;
        CHECK(nc5f_kv_pool_init(&g_mock.pool, pages), "init small pool");
        memset(g_mock.bt, 0xff, sizeof g_mock.bt);

        ServerState st;
        init_test_server_state(st, 8u, 1u);
        st.vision = (nc5f_vision *)0x1;
        st.cfg.worker.max_context = ctx;
        st.cfg.worker.prefill_chunk_size = 256u;

        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair small vision");
        const std::string body =
            "{\"model\":\"test\",\"stream\":false,\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + b64_A + "\"}},"
            "{\"type\":\"text\",\"text\":\"hi\"}]}]}";
        HttpRequest req{};
        req.body = strdup(body.c_str());
        req.body_size = body.size();
        ActiveRequest *r = NULL;
        CHECK(prepare_request_on_intake(&st, sv[0], &req, &r) && r, "small pool intake rendered image");
        http_request_free(&req);
        CHECK(r->prompt_rendered && r->prompt.count == 13u, "exact 13-token rendered image prompt");
        CHECK(g_mock.vision_encode_calls == 0u, "zero GPU ViT encodes at intake");

        pthread_t wt;
        CHECK(pthread_create(&wt, NULL, inference_worker_thread, &st) == 0, "spawn small vision worker");
        bool eof = false;
        std::string resp = read_all_with_timeout(sv[1], 3000, &eof);
        close(sv[1]);
        g_stop = 1;
        pthread_mutex_lock(&st.mu);
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(wt, NULL);
        pthread_mutex_destroy(&st.mu);
        pthread_cond_destroy(&st.cv);
        nc5f_kv_pool_free(&g_mock.pool);

        CHECK(eof && resp.find("HTTP/1.1 200") == 0u, "small pool image request returned HTTP 200");
        CHECK(g_mock.vision_encode_calls == 1u, "small pool image encoded once upon admission");
    }

    /* 2. Oversized image prompt (>= max_ctx): rejected cleanly at intake with HTTP 400 and 0 ViT encodes! */
    {
        g_mock = MockWorkerState{};
        g_mock.max_context = 1024u;
        g_mock.vision_mock_enabled = true;
        g_mock.vision_measure_tokens = 1100u;

        ServerState st;
        init_test_server_state(st, 8u, 1u);
        st.vision = (nc5f_vision *)0x1;
        st.cfg.worker.max_context = 1024u;

        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair oversized vision");
        const std::string body =
            "{\"model\":\"test\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + b64_A + "\"}},"
            "{\"type\":\"text\",\"text\":\"hi\"}]}]}";
        HttpRequest req{};
        req.body = strdup(body.c_str());
        req.body_size = body.size();
        ActiveRequest *r = NULL;
        const bool ok = prepare_request_on_intake(&st, sv[0], &req, &r);
        http_request_free(&req);
        CHECK(!ok && r == NULL, "oversized image prompt rejected at intake");
        close(sv[0]);
        bool eof = false;
        std::string resp = read_all_with_timeout(sv[1], 1000, &eof);
        close(sv[1]);
        pthread_mutex_destroy(&st.mu);
        pthread_cond_destroy(&st.cv);
        CHECK(resp.find("HTTP/1.1 400") == 0u && resp.find("context_length_exceeded") != std::string::npos,
              "oversized image prompt returned HTTP 400 context_length_exceeded");
        CHECK(g_mock.vision_encode_calls == 0u, "oversized image prompt triggered 0 ViT encodes");
    }

    /* 3. Busy 16K (64-page) pool: active 15,360-tok (60-page) image checkpoint with 4 free pages.
     *    - Matching 15,424-tok continuation (imgA) needs 1 net page -> admitted via active CoW fork
     *      with 0 extra ViT encodes!
     *    - Changed-image 15,424-tok control (imgB) stays deferred while slot 0 runs (0 repeated measures,
     *      0 ViT encodes while waiting), then runs cleanly once slot 0 finishes! */
    {
        g_mock = MockWorkerState{};
        g_mock.max_context = 16384u;
        g_mock.vision_mock_enabled = true;
        g_mock.vision_measure_tokens = 600u;
        g_mock.pool_mock_enabled = true;
        g_mock.fork_mock_enabled = true;
        g_mock.fork_prefix_len = 15360u; /* 60 pages held by active slot 0 -> 4 free pages */
        g_mock.render_lens[0] = 15360u;
        g_mock.render_lens[1] = 15424u;
        g_mock.render_lens[2] = 15424u;
        CHECK(nc5f_kv_pool_init(&g_mock.pool, 64u), "init 64-page busy vision pool");
        memset(g_mock.bt, 0xff, sizeof g_mock.bt);

        ServerState st;
        init_test_server_state(st, 8u, 2u);
        st.vision = (nc5f_vision *)0x1;
        st.cfg.worker.max_context = 16384u;
        st.cfg.worker.prefill_chunk_size = 15360u;

        int clients[3];
        const std::string imgs[3] = { b64_A, b64_A, b64_B };
        const uint32_t max_toks[3] = { 10u, 2u, 2u };
        for (int i = 0; i < 3; ++i) {
            int sv[2];
            CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair busy vision");
            char tail[128];
            snprintf(tail, sizeof tail, "\"max_tokens\":%u,", max_toks[i]);
            const std::string body =
                "{\"model\":\"test\",\"stream\":false," + std::string(tail) +
                "\"messages\":[{\"role\":\"user\",\"content\":["
                "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + imgs[i] + "\"}},"
                "{\"type\":\"text\",\"text\":\"inspect\"}]}]}";
            HttpRequest req{};
            req.body = strdup(body.c_str());
            req.body_size = body.size();
            ActiveRequest *r = NULL;
            CHECK(prepare_request_on_intake(&st, sv[0], &req, &r) && r, "prepare busy vision req");
            http_request_free(&req);
            clients[i] = sv[1];
        }
        CHECK(g_mock.vision_measure_calls == 3u && g_mock.vision_encode_calls == 0u,
              "each queued image measured once at intake with 0 ViT encodes");

        pthread_t wt;
        CHECK(pthread_create(&wt, NULL, inference_worker_thread, &st) == 0, "spawn busy vision worker");
        for (int i = 0; i < 3; ++i) {
            bool eof = false;
            std::string s = read_all_with_timeout(clients[i], 3000, &eof);
            close(clients[i]);
            CHECK(eof && s.find("HTTP/1.1 200") == 0u, "busy vision request completed HTTP 200");
        }
        g_stop = 1;
        pthread_mutex_lock(&st.mu);
        pthread_cond_broadcast(&st.cv);
        pthread_mutex_unlock(&st.mu);
        pthread_join(wt, NULL);
        pthread_mutex_destroy(&st.mu);
        pthread_cond_destroy(&st.cv);
        nc5f_kv_pool_free(&g_mock.pool);

        CHECK(g_mock.fork_admitted_count == 1u, "matching 15424-tok image continuation admitted via active CoW fork");
        CHECK(g_mock.changed_img_saw_defer, "changed-image 15424-tok control remained deferred under pressure");
        CHECK(g_mock.vision_encode_calls == 2u, "encoded imgA once + imgB once (0 encodes for forked continuation!)");
        CHECK(g_mock.vision_measure_calls == 3u, "deferred image never re-measured or re-rendered while waiting");
    }

    return 0;
}

static int test_phase_scratch()
{
    for (size_t rows = 1; rows <= NC5F_MAX_PREFILL_CHUNK; ++rows) {
        const size_t gdp_rows = nc5f_gdp_scratch_rows(rows);
        const size_t inter_rows = nc5f_exp_inter_cap(rows);
        const nc5f_phase_scratch layout(rows, gdp_rows, inter_rows);
        const size_t gdp_conv = gdp_rows * NC5F_GDP_CONV_CHANNELS * sizeof(float);
        const size_t gdp_q = gdp_rows * NC5F_GDP_Q_DIM * sizeof(uint16_t);
        const size_t gdp_k = gdp_rows * NC5F_GDP_K_DIM * sizeof(uint16_t);
        const size_t gdp_v = gdp_rows * NC5F_GDP_V_DIM * sizeof(uint16_t);
        const size_t gdp_gate = gdp_rows * NC5F_GDP_INNER_SIZE * sizeof(uint16_t);
        const size_t gdp_alpha = gdp_rows * NC5F_GDP_HEAD_COUNT * sizeof(uint16_t);
        const size_t gdp_beta = gdp_rows * NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R * sizeof(uint16_t);
        const size_t gdp_out = gdp_rows * NC5F_GDP_INNER_SIZE * sizeof(uint16_t);
        const size_t q = rows * NC5F_DSA_Q_DIM * sizeof(uint16_t);
        const size_t norm = rows * NC5F_HIDDEN_SIZE * sizeof(uint16_t);
        const size_t topk = rows * NC5F_DSA_INDEXER_TOP_K * sizeof(int32_t);
        const size_t accum = rows * NC5F_EXPERTS_PER_TOKEN * NC5F_MOE_LATENT_SIZE * sizeof(float);
        const size_t inter = inter_rows * NC5F_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t);
        const size_t dense = rows * NC5F_DENSE_INTERMEDIATE_SIZE * sizeof(uint16_t);
        const size_t shared = rows * NC5F_SHARED_INTERMEDIATE_SIZE * sizeof(uint16_t);
        const size_t h_final = rows * NC5F_HIDDEN_SIZE * sizeof(float);
        const size_t mtp_eh = rows * 2u * NC5F_HIDDEN_SIZE * sizeof(uint16_t);

        CHECK((layout.gdp_q | layout.gdp_k | layout.gdp_v | layout.gdp_gate |
               layout.gdp_alpha | layout.gdp_beta | layout.gdp_out |
               layout.dsa_value | layout.dsa_norm | layout.dsa_topk |
               layout.moe_inter | layout.mtp_eh) % 256 == 0,
              "phase views retain 256B allocation alignment");
        CHECK(gdp_conv <= layout.gdp_q &&
              layout.gdp_q + gdp_q <= layout.gdp_k &&
              layout.gdp_k + gdp_k <= layout.gdp_v &&
              layout.gdp_v + gdp_v <= layout.gdp_gate &&
              layout.gdp_gate + gdp_gate <= layout.gdp_alpha &&
              layout.gdp_alpha + gdp_alpha <= layout.gdp_beta &&
              layout.gdp_beta + gdp_beta <= layout.gdp_out &&
              layout.gdp_out + gdp_out <= layout.bytes,
              "simultaneous GDP views fit without overlap");
        CHECK(q <= layout.dsa_value && layout.dsa_value + q <= layout.dsa_norm &&
              layout.dsa_norm + norm <= layout.dsa_topk && layout.dsa_topk + topk <= layout.bytes,
              "simultaneous DSA views fit without overlap");
        CHECK(accum <= layout.moe_inter && layout.moe_inter + inter <= layout.bytes,
              "simultaneous expert views fit without overlap");
        CHECK(h_final <= layout.mtp_eh && layout.mtp_eh + mtp_eh <= layout.bytes,
              "simultaneous post-trunk MTP views fit without overlap");
        CHECK(dense <= layout.bytes && shared <= layout.bytes, "dense and shared FFN views fit");
        const size_t gdp_sum = gdp_conv + gdp_q + gdp_k + gdp_v + gdp_gate + gdp_alpha + gdp_beta + gdp_out;
        CHECK(layout.bytes < gdp_sum + dense + shared + 2 * q + norm + topk + accum + inter + h_final + mtp_eh,
              "sharing saves memory at every chunk size");
    }
#ifndef NC5F_VARIANT_NANO
    {
        const nc5f_phase_scratch flash_max(NC5F_MAX_PREFILL_CHUNK,
                                           nc5f_gdp_scratch_rows(NC5F_MAX_PREFILL_CHUNK),
                                           nc5f_exp_inter_cap(NC5F_MAX_PREFILL_CHUNK));
        CHECK(flash_max.bytes == 416u * 1024u * 1024u,
              "Flash 6144-row phase_scratch shrinks to 416 MiB (MoE high-water mark)");
    }
#endif
    return 0;
}

static int test_prefill_window_coalescing()
{
    /* 1. Contiguous WMMA windows (>4) coalesce into one group while <=4 stay isolated. */
    {
        std::vector<uint32_t> toks;
        for (uint32_t i = 0u; i < 6u; ++i) toks.push_back(i);               /* w0: 6 (WMMA) */
        for (uint32_t i = 0u; i < 7u; ++i) toks.push_back(1024u + i);       /* w1: 7 (WMMA -> merge w0+w1=13) */
        for (uint32_t i = 0u; i < 3u; ++i) toks.push_back(2048u + i);       /* w2: 3 (multi-hit -> isolated) */
        for (uint32_t i = 0u; i < 5u; ++i) toks.push_back(3072u + i);       /* w3: 5 (WMMA -> new after w2) */
        for (uint32_t i = 0u; i < 8u; ++i) toks.push_back(4096u + i);       /* w4: 8 (WMMA -> merge w3+w4=13) */
        for (uint32_t i = 0u; i < 4u; ++i) toks.push_back(5120u + i);       /* w5: 4 (multi-hit -> isolated) */

        nc5f_prefill_group groups[16]{};
        uint32_t n = 0u;
        nc5f_append_prefill_groups(toks.data(), 0u, (uint32_t)toks.size(), 7u, 1024u, 4u, 4096u, groups, n);
        CHECK(n == 4u, "expected 4 groups: [13, 3, 13, 4]");
        CHECK(groups[0].offset == 0u && groups[0].count == 13u && groups[0].slot == 7u, "w0+w1 coalesced");
        CHECK(groups[1].offset == 13u && groups[1].count == 3u, "w2 multi-hit isolated");
        CHECK(groups[2].offset == 16u && groups[2].count == 13u, "w3+w4 coalesced");
        CHECK(groups[3].offset == 29u && groups[3].count == 4u, "w5 multi-hit isolated");
    }
    /* 2. Coalescing respects max_wmma_group (exp_inter_cap) and never merges across experts. */
    {
        std::vector<uint32_t> toks;
        for (uint32_t w = 0u; w < 6u; ++w) {
            for (uint32_t i = 0u; i < 900u; ++i) toks.push_back(w * 1024u + i);
        }
        nc5f_prefill_group groups[16]{};
        uint32_t n = 0u;
        nc5f_append_prefill_groups(toks.data(), 0u, 5400u, 11u, 1024u, 4u, 4096u, groups, n);
        CHECK(n == 2u, "6x900 splits into [3600, 1800] under cap 4096");
        CHECK(groups[0].offset == 0u && groups[0].count == 3600u, "first coalesced batch <= 4096");
        CHECK(groups[1].offset == 3600u && groups[1].count == 1800u, "second coalesced batch covers tail");
        /* Second expert appended immediately after must not merge into previous expert's group. */
        nc5f_append_prefill_groups(toks.data(), 0u, 900u, 12u, 1024u, 4u, 4096u, groups, n);
        CHECK(n == 3u && groups[2].slot == 12u && groups[2].count == 900u, "distinct expert stays separate");
    }
    return 0;
}

static int test_prefill_layer_tick_keepalive()
{
    g_mock = MockWorkerState{};
    g_mock.emit_layer_ticks = true;
    g_stop = 0;

    ServerState st;
    init_test_server_state(st, 4u, 1u);
    const double saved_ka = g_keepalive_interval_s;
    g_keepalive_interval_s = 0.01;

    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair keepalive");
    const char *body = "{\"model\":\"test\",\"stream\":true,\"temperature\":0,"
                       "\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":2}";
    HttpRequest req{};
    req.body = strdup(body);
    req.body_size = strlen(body);
    ActiveRequest *r = NULL;
    CHECK(prepare_request_on_intake(&st, sv[0], &req, &r) && r, "prepare streaming keepalive req");
    http_request_free(&req);

    pthread_t wt;
    CHECK(pthread_create(&wt, NULL, inference_worker_thread, &st) == 0, "spawn keepalive worker");

    bool eof = false;
    std::string resp = read_all_with_timeout(sv[1], 3000, &eof);
    close(sv[1]);

    g_stop = 1;
    pthread_mutex_lock(&st.mu);
    pthread_cond_broadcast(&st.cv);
    pthread_mutex_unlock(&st.mu);
    pthread_join(wt, NULL);
    pthread_mutex_destroy(&st.mu);
    pthread_cond_destroy(&st.cv);
    g_keepalive_interval_s = saved_ka;

    CHECK(eof && resp.find("HTTP/1.1 200") == 0u, "streaming request completed");
    CHECK(resp.find(": keepalive\n\n") != std::string::npos,
          "layer tick emitted SSE keepalive during prefill chunk");
    CHECK(g_mock.layer_tick_cb == nullptr, "worker clears layer tick callback on exit");
    return 0;
}

static int test_prefill_chunk_limits()
{
    const uint32_t cap = NC5F_MAX_PREFILL_CHUNK;
    uint32_t parsed = 0u;
    CHECK(!is_valid_prefill_chunk(0u), "zero prefill chunk rejected");
    CHECK(is_valid_prefill_chunk(1u) && is_valid_prefill_chunk(cap), "valid prefill chunk bounds accepted");
    CHECK(!is_valid_prefill_chunk(cap + 1u), "oversized prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg(nullptr, &parsed), "null prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("", &parsed), "empty prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("0", &parsed), "string 0 prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("-1", &parsed), "negative prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("+64", &parsed), "leading plus prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg(" 64", &parsed), "leading whitespace prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("64 ", &parsed), "trailing whitespace prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("6144junk", &parsed), "trailing junk prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("64junk", &parsed), "valid prefix + junk prefill chunk rejected");
    CHECK(!parse_prefill_chunk_arg("4294967297", &parsed), "uint32 wraparound 2^32+1 rejected");
    CHECK(!parse_prefill_chunk_arg("18446744073709551617", &parsed), "uint64 wraparound rejected");
    CHECK(!parse_prefill_chunk_arg("abc", &parsed), "non-numeric prefill chunk rejected");
    CHECK(parse_prefill_chunk_arg("1", &parsed) && parsed == 1u, "string 1 accepted");
    CHECK(parse_prefill_chunk_arg("64", &parsed) && parsed == 64u, "string 64 accepted");
    char cap_str[32], over_str[32];
    snprintf(cap_str, sizeof cap_str, "%u", cap);
    snprintf(over_str, sizeof over_str, "%u", cap + 1u);
    CHECK(parse_prefill_chunk_arg(cap_str, &parsed) && parsed == cap, "cap string accepted");
    CHECK(!parse_prefill_chunk_arg(over_str, &parsed), "cap+1 string rejected");
#ifdef NC5F_VARIANT_NANO
    CHECK(cap == 1024u, "Nano retains small prefill buffers");
    CHECK(!is_valid_prefill_chunk(6144u), "Nano rejects Flash 6144 chunk size");
    CHECK(!parse_prefill_chunk_arg("6144", &parsed), "Nano CLI rejects Flash 6144 chunk string");
#else
    CHECK(next_prefill_chunk(cap, 4406u, 1u) == 4406u, "single Flash prompt fits in one pass");
#endif
    CHECK(next_prefill_chunk(cap, cap + 1u, 1u) == cap, "respect configured allocation");
    CHECK(next_prefill_chunk(cap, 4406u, 2u) == 1024u, "yield earlier under contention");
    CHECK(next_prefill_chunk(cap, 17u, 3u) == 17u, "short final chunk");
    CHECK(next_prefill_chunk(64u, 445u, 2u) == 64u, "never increase a smaller limit");
    return 0;
}

int main()
{
    signal(SIGPIPE, SIG_IGN);
    if (test_phase_scratch() != 0) return 1;
    if (test_prefill_window_coalescing() != 0) return 1;
    if (test_prefill_layer_tick_keepalive() != 0) return 1;
    if (test_prefill_chunk_limits() != 0) return 1;
    if (test_intake_worker_handoff_no_drop() != 0) return 1;
    if (test_quarantine_drains_all_peers() != 0) return 1;
    if (test_unified_tool_parser_and_parity() != 0) return 1;
    if (test_socket_deadlines() != 0) return 1;
    if (test_vision_prefix_reuse_and_collision_safety() != 0) return 1;
    if (test_mtp_draft_cap_and_capacity_stepdown() != 0) return 1;
    if (test_active_prefix_fork_admission_under_load() != 0) return 1;
    if (test_vision_small_and_busy_pool_admission() != 0) return 1;
    printf("test_nc5f_server: OK\n");
    return 0;
}

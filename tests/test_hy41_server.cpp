#include "ergo_openai.h"
#include "nc5f_spec_sample.h"

#include <stdio.h>

/* Test-only fault injection hooks for sampling & SSE serialization error-path verification. */
static int g_dist_call_count = 0;
static int g_fail_dist_on    = 0; /* 1-based call index to fail, 0 = disabled */
static int g_sse_call_count  = 0;
static int g_fail_sse_on     = 0; /* 1-based call index to fail, 0 = disabled */

static bool test_sparse_dist_from_dense(const float *logits, uint32_t vocab,
                                        float temperature, uint32_t top_k, float top_p,
                                        nc5f_sparse_dist *out)
{
    ++g_dist_call_count;
    if (g_fail_dist_on > 0 && g_dist_call_count == g_fail_dist_on) return false;
    return nc5f_sparse_dist_from_dense(logits, vocab, temperature, top_k, top_p, out);
}

static bool test_build_sse_chunk(const char *completion_id, time_t created, const char *model,
                                 const char *system_fingerprint, bool include_role,
                                 const char *reasoning_delta, size_t reasoning_delta_len,
                                 const char *content_delta, size_t content_delta_len,
                                 const char *finish_reason, bool include_usage,
                                 uint32_t prompt_tokens, uint32_t cached_tokens,
                                 uint32_t completion_tokens, char **out_frame, size_t *out_len,
                                 char *error, size_t error_size)
{
    ++g_sse_call_count;
    if (g_fail_sse_on > 0 && g_sse_call_count == g_fail_sse_on) {
        if (error && error_size) snprintf(error, error_size, "injected SSE frame build failure #%d", g_sse_call_count);
        return false;
    }
    return ergo_openai_build_sse_chunk(completion_id, created, model, system_fingerprint, include_role,
                                       reasoning_delta, reasoning_delta_len, content_delta, content_delta_len,
                                       finish_reason, include_usage, prompt_tokens, cached_tokens,
                                       completion_tokens, out_frame, out_len, error, error_size);
}

#define nc5f_sparse_dist_from_dense test_sparse_dist_from_dense
#define ergo_openai_build_sse_chunk test_build_sse_chunk

#define HY41_SERVER_TESTING 1
#include "tools/hy41_server.cu"

#undef nc5f_sparse_dist_from_dense
#undef ergo_openai_build_sse_chunk

#include <atomic>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

struct hy41_kv_snapshot {
    uint32_t seq_pos = 0u;
    uint64_t est_bytes = 0u;
    bool     dfly_valid = false;
};

struct hy41_worker {
    uint32_t max_context = 4096u;
    uint32_t kv_slots    = 4u;
    uint32_t active_slot = 0u;
    bool     dfly_enabled = true;
    uint32_t slot_pos[8]  = {};

    /* Test script controls */
    std::vector<uint32_t> reply_tokens;
    size_t                reply_cursor = 0u;
    bool                  fail_base_decode = false;
    bool                  fail_dfly_decode = false;
    bool                  fail_rewind      = false;
    bool                  fail_unaligned_rewind = false;
    bool                  fail_disk_restore = false;
    bool                  return_zero_emitted = false;
    uint32_t              reset_calls  = 0u;
    uint32_t              rewind_calls = 0u;
    uint32_t              spec_calls   = 0u;
    uint32_t              ram_export_calls = 0u;
    uint32_t              ram_import_calls = 0u;
    uint32_t              disk_park_calls  = 0u;
    uint32_t              disk_restore_calls = 0u;
    std::vector<uint32_t> seen_max_drafts;
    bool                  skipped_tail = false;
    bool                  fail_promotion = false;
    uint32_t              last_prefill_new_tokens = 0u;
};

struct hy41_vision {
    bool on_demand = false;
};

extern "C" {

void hy41_spec_params_init(hy41_spec_params *p)
{
    if (!p) return;
    memset(p, 0, sizeof *p);
    p->max_draft   = 7u;
    p->conf_thresh = 0.50f;
}

bool hy41_worker_select_slot(hy41_worker *w, uint32_t slot)
{
    if (!w || slot >= w->kv_slots) return false;
    w->active_slot = slot;
    return true;
}

bool hy41_worker_promote_slot(hy41_worker *w, uint32_t source, char *, size_t)
{
    if (w->active_slot || !source || source >= w->kv_slots || w->fail_promotion) return false;
    w->slot_pos[0] = w->slot_pos[source];
    w->slot_pos[source] = 0u;
    return true;
}

void hy41_worker_reset(hy41_worker *w)
{
    if (!w) return;
    w->slot_pos[w->active_slot] = 0u;
    w->reset_calls++;
}

bool hy41_worker_rewind(hy41_worker    *w,
                        uint32_t        new_seq_pos,
                        const uint32_t  prev_engram_tokens_opt[2],
                        char           *error,
                        size_t          error_size)
{
    (void)prev_engram_tokens_opt;
    if (!w) return false;
    w->rewind_calls++;
    if (w->fail_rewind || (w->fail_unaligned_rewind && (new_seq_pos & 3u) != 0u) ||
        new_seq_pos > w->slot_pos[w->active_slot]) {
        if (error && error_size) snprintf(error, error_size, "mock rewind refused");
        return false;
    }
    w->slot_pos[w->active_slot] = new_seq_pos;
    return true;
}

void hy41_worker_get_info(const hy41_worker *w, hy41_worker_info *info)
{
    if (!info) return;
    memset(info, 0, sizeof *info);
    if (!w) return;
    info->max_context  = w->max_context;
    info->kv_slots     = w->kv_slots;
    info->active_slot  = w->active_slot;
    info->seq_pos      = w->slot_pos[w->active_slot];
    info->dfly_enabled = w->dfly_enabled;
}

static uint32_t mock_next_tok(hy41_worker *w)
{
    if (w->reply_cursor < w->reply_tokens.size()) {
        return w->reply_tokens[w->reply_cursor++];
    }
    return HY41_TOKEN_END;
}

bool hy41_worker_forward(hy41_worker        *w,
                         const uint32_t     *tokens,
                         uint32_t            token_count,
                         float              *out_logits_last_opt,
                         uint32_t           *out_argmax_id_opt,
                         float              *out_argmax_val_opt,
                         hy41_forward_stats *stats_opt,
                         char               *error,
                         size_t              error_size)
{
    (void)tokens;
    if (!w) return false;
    if (token_count == 1u && w->fail_base_decode && w->slot_pos[w->active_slot] > 0u) {
        if (error && error_size) snprintf(error, error_size, "injected base decode GPU failure");
        return false;
    }
    if (token_count > 1u || w->slot_pos[w->active_slot] == 0u) {
        w->last_prefill_new_tokens = token_count;
    }
    w->slot_pos[w->active_slot] += token_count;
    const uint32_t tok = mock_next_tok(w);
    if (out_logits_last_opt) {
        memset(out_logits_last_opt, 0, sizeof(float) * HY41_VOCAB_SIZE);
        if (tok < HY41_VOCAB_SIZE) out_logits_last_opt[tok] = 50.0f;
    }
    if (out_argmax_id_opt)  *out_argmax_id_opt  = tok;
    if (out_argmax_val_opt) *out_argmax_val_opt = 50.0f;
    if (stats_opt) {
        memset(stats_opt, 0, sizeof *stats_opt);
        stats_opt->tokens_processed = token_count;
    }
    return true;
}

bool hy41_worker_forward_multimodal(hy41_worker        *w,
                                    const uint32_t     *tokens,
                                    uint32_t            token_count,
                                    const float        *vis_embeds_host_opt,
                                    uint32_t            vis_embed_count,
                                    const int32_t      *pos_xyz_host_opt,
                                    bool                set_mrope_delta,
                                    int32_t             mrope_delta_after,
                                    float              *out_logits_last_opt,
                                    uint32_t           *out_argmax_id_opt,
                                    float              *out_argmax_val_opt,
                                    hy41_forward_stats *stats_opt,
                                    char               *error,
                                    size_t              error_size)
{
    (void)vis_embeds_host_opt; (void)vis_embed_count; (void)pos_xyz_host_opt;
    (void)set_mrope_delta; (void)mrope_delta_after;
    return hy41_worker_forward(w, tokens, token_count, out_logits_last_opt,
                               out_argmax_id_opt, out_argmax_val_opt, stats_opt, error, error_size);
}

bool hy41_worker_spec_decode_step(hy41_worker            *w,
                                  uint32_t                bonus_token,
                                  const hy41_spec_params *params,
                                  hy41_spec_step_result  *res,
                                  char                   *error,
                                  size_t                  error_size)
{
    (void)bonus_token;
    if (!w || !res) return false;
    memset(res, 0, sizeof *res);
    w->spec_calls++;
    const uint32_t k = (params && params->max_draft > 0u) ? params->max_draft : 7u;
    w->seen_max_drafts.push_back(k);
    w->skipped_tail = params && params->skip_trimmed_sampling;

    if (w->fail_dfly_decode) {
        if (error && error_size) snprintf(error, error_size, "injected DFly decode GPU failure");
        return false;
    }
    if (w->return_zero_emitted) {
        res->emitted_count = 0u;
        return true;
    }

    /* Simulate exact DFly acceptance: commit bonus_token + up to k non-stop draft tokens,
     * stopping BEFORE committing any HY41_TOKEN_END / HY41_TOKEN_EOT (matching hy41_worker.cu). */
    uint32_t accepted = 0u;
    uint32_t bonus_out = 0u;
    bool hit_stop = false;
    for (uint32_t j = 0u; j < k; ++j) {
        const uint32_t t = mock_next_tok(w);
        if (hy41_token_is_stop(t)) {
            bonus_out = t;
            hit_stop = true;
            break;
        }
        res->out_tokens[accepted++] = t;
    }
    if (!hit_stop) {
        bonus_out = mock_next_tok(w);
    }
    res->out_tokens[accepted] = bonus_out;
    res->drafted_count        = k;
    res->accepted_count       = accepted;
    res->emitted_count        = accepted + 1u;
    w->slot_pos[w->active_slot] += (1u + accepted);
    return true;
}

bool hy41_vision_encode_memory(hy41_vision *, const uint8_t *, size_t, hy41_vision_output *, char *err, size_t esz)
{
    if (err && esz) snprintf(err, esz, "mock vision unused");
    return false;
}

void hy41_vision_output_free(hy41_vision_output *out)
{
    if (out) memset(out, 0, sizeof *out);
}

bool hy41_build_mrope_positions(const uint32_t *, size_t, const uint32_t *, const uint32_t *,
                                size_t, int32_t *, int32_t *, char *err, size_t esz)
{
    if (err && esz) snprintf(err, esz, "mock mrope unused");
    return false;
}

static bool mock_write_file(const std::string &path, uint32_t seq_pos, bool append_mode)
{
    FILE *fp = fopen(path.c_str(), append_mode ? "ab" : "wb");
    if (!fp) return false;
    const bool ok = (fwrite(&seq_pos, sizeof seq_pos, 1u, fp) == 1u);
    fclose(fp);
    return ok;
}

static bool mock_park_to_disk_common(uint32_t            seq_pos,
                                     bool                with_dfly,
                                     const char         *base_path,
                                     hy41_kv_disk_state *io_disk,
                                     uint64_t           *out_written,
                                     uint64_t           *out_saved,
                                     char               *error,
                                     size_t              error_size)
{
    if (out_written) *out_written = 0u;
    if (out_saved)   *out_saved   = 0u;
    if (!base_path || !base_path[0] || !io_disk || seq_pos == 0u) {
        if (error && error_size) snprintf(error, error_size, "invalid mock disk park args");
        return false;
    }
    const std::string kv_p   = std::string(base_path) + ".kv";
    const std::string meta_p = std::string(base_path) + ".meta";
    struct stat st;
    const bool have_kv = (io_disk->synced_pos > 0u && io_disk->synced_pos <= seq_pos &&
                          stat(kv_p.c_str(), &st) == 0);
    if (!have_kv) memset(io_disk, 0, sizeof *io_disk);
    if (have_kv && io_disk->meta_synced && io_disk->synced_pos == seq_pos && stat(meta_p.c_str(), &st) == 0) {
        if (out_saved) *out_saved = hy41_kv_snapshot_estimate_bytes(seq_pos, with_dfly);
        return true;
    }
    const uint32_t pos0   = have_kv ? io_disk->synced_pos : 0u;
    const uint64_t full_b = hy41_kv_snapshot_estimate_bytes(seq_pos, with_dfly);
    const uint64_t saved  = (pos0 > 0u) ? (static_cast<uint64_t>(pos0) * HY41_DSA_LAYER_COUNT * HY41_KV_CACHE_DIM * 2u) : 0u;
    const uint64_t wr_b   = (full_b > saved) ? (full_b - saved) : 4096u;
    if (!mock_write_file(kv_p, seq_pos, have_kv) || !mock_write_file(meta_p, seq_pos, false)) {
        if (error && error_size) snprintf(error, error_size, "mock disk park file write failed");
        return false;
    }
    io_disk->synced_pos    = seq_pos;
    io_disk->frame_count   = have_kv ? (io_disk->frame_count + 1u) : 1u;
    io_disk->kv_file_bytes = full_b;
    io_disk->total_bytes   = full_b;
    io_disk->meta_synced   = true;
    if (out_written) *out_written = wr_b;
    if (out_saved)   *out_saved   = saved;
    return true;
}

void hy41_kv_snapshot_free(hy41_kv_snapshot *snap) { delete snap; }
uint64_t hy41_kv_snapshot_bytes(const hy41_kv_snapshot *snap) { return snap ? snap->est_bytes : 0u; }

bool hy41_worker_export_slot_ram(hy41_worker *w, hy41_kv_snapshot **out_snap, char *error, size_t error_size)
{
    if (!w || !out_snap || w->slot_pos[w->active_slot] == 0u) {
        if (error && error_size) snprintf(error, error_size, "mock export empty slot");
        return false;
    }
    w->ram_export_calls++;
    hy41_kv_snapshot *s = new hy41_kv_snapshot();
    s->seq_pos    = w->slot_pos[w->active_slot];
    s->dfly_valid = w->dfly_enabled;
    s->est_bytes  = hy41_kv_snapshot_estimate_bytes(s->seq_pos, s->dfly_valid);
    *out_snap = s;
    return true;
}

bool hy41_worker_import_slot_ram(hy41_worker *w, const hy41_kv_snapshot *snap, char *error, size_t error_size)
{
    if (!w || !snap || snap->seq_pos == 0u || snap->seq_pos > w->max_context) {
        if (error && error_size) snprintf(error, error_size, "mock import invalid snap");
        return false;
    }
    w->ram_import_calls++;
    w->slot_pos[w->active_slot] = snap->seq_pos;
    return true;
}

bool hy41_worker_park_slot_disk(hy41_worker *w, const char *base_path, hy41_kv_disk_state *io_disk,
                                uint64_t *out_written_bytes, uint64_t *out_saved_bytes,
                                char *error, size_t error_size)
{
    if (!w) return false;
    w->disk_park_calls++;
    return mock_park_to_disk_common(w->slot_pos[w->active_slot], w->dfly_enabled, base_path, io_disk,
                                    out_written_bytes, out_saved_bytes, error, error_size);
}

bool hy41_kv_snapshot_spill_disk(const hy41_kv_snapshot *snap, const char *base_path, hy41_kv_disk_state *io_disk,
                                 uint64_t *out_written_bytes, uint64_t *out_saved_bytes,
                                 char *error, size_t error_size)
{
    if (!snap) return false;
    return mock_park_to_disk_common(snap->seq_pos, snap->dfly_valid, base_path, io_disk,
                                    out_written_bytes, out_saved_bytes, error, error_size);
}

bool hy41_worker_restore_slot_disk(hy41_worker *w, const char *base_path, hy41_kv_disk_state *out_disk,
                                   char *error, size_t error_size)
{
    if (!w || !base_path) return false;
    w->disk_restore_calls++;
    if (w->fail_disk_restore) {
        w->slot_pos[w->active_slot] = 0u;
        if (error && error_size) snprintf(error, error_size, "injected mock disk restore failure");
        return false;
    }
    const std::string kv_p   = std::string(base_path) + ".kv";
    const std::string meta_p = std::string(base_path) + ".meta";
    FILE *fp = fopen(meta_p.c_str(), "rb");
    struct stat st;
    if (!fp || stat(kv_p.c_str(), &st) != 0) {
        if (fp) fclose(fp);
        w->slot_pos[w->active_slot] = 0u;
        if (error && error_size) snprintf(error, error_size, "missing mock park file");
        return false;
    }
    uint32_t seq_pos = 0u;
    const bool ok = (fread(&seq_pos, sizeof seq_pos, 1u, fp) == 1u) && seq_pos > 0u && seq_pos <= w->max_context;
    fclose(fp);
    if (!ok) {
        w->slot_pos[w->active_slot] = 0u;
        if (error && error_size) snprintf(error, error_size, "corrupt mock meta file");
        return false;
    }
    w->slot_pos[w->active_slot] = seq_pos;
    if (out_disk) {
        out_disk->synced_pos  = seq_pos;
        out_disk->total_bytes = hy41_kv_snapshot_estimate_bytes(seq_pos, w->dfly_enabled);
        out_disk->meta_synced = true;
    }
    return true;
}

} /* extern "C" */

static std::string post_chat(server_state &st, const std::string &body)
{
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return "";
    std::string resp;
    std::thread reader([&]() {
        char buf[4096];
        for (;;) {
            ssize_t n = recv(fds[1], buf, sizeof buf, 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<size_t>(n));
        }
        close(fds[1]);
    });

    http_request hreq;
    snprintf(hreq.method, sizeof hreq.method, "POST");
    snprintf(hreq.path, sizeof hreq.path, "/v1/chat/completions");
    hreq.body.assign(body.begin(), body.end());
    hreq.body.push_back('\0');
    handle_chat_completion(fds[0], st, hreq);
    shutdown(fds[0], SHUT_WR);
    close(fds[0]);
    reader.join();
    return resp;
}

static bool extract_json_body(const std::string &http_resp, std::string &out_body)
{
    const size_t pos = http_resp.find("\r\n\r\n");
    if (pos == std::string::npos) return false;
    out_body = http_resp.substr(pos + 4u);
    return true;
}

static void reset_server(server_state &st, hy41_worker &w, bool dfly)
{
    g_dist_call_count = 0;
    g_fail_dist_on    = 0;
    g_sse_call_count  = 0;
    g_fail_sse_on     = 0;
    cleanup_all_parked_files(st);
    w = hy41_worker{};
    w.dfly_enabled = dfly;
    st.dfly_active = dfly;
    st.dfly_k      = 7u;
    st.dfly_conf   = 0.50f;
    st.req_counter = 0u;
    st.lru_clock   = 0u;
    st.slots.assign(w.kv_slots, kv_slot_entry{});
    st.kv_ram_parks           = 0u;
    st.kv_ram_reloads         = 0u;
    st.kv_disk_spills         = 0u;
    st.kv_disk_reloads        = 0u;
    st.kv_disk_spill_failures = 0u;
    st.kv_disk_skips_short    = 0u;
    st.kv_disk_bytes_written  = 0u;
    st.kv_disk_bytes_saved    = 0u;
    st.kv_disk_write_capped   = false;
}

static int test_decode_failure_paths(hy41_tokenizer *tok, uint32_t tok_a)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    const std::string req_json =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const std::string req_sse =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":true,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";

    /* 1. Base decode failure (JSON & SSE) */
    reset_server(st, w, false);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_base_decode = true;
    {
        const std::string r = post_chat(st, req_json);
        CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "base JSON decode fail must return HTTP 500");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "base JSON decode fail must carry decode_failed");
        CHECK(r.find("\"finish_reason\"") == std::string::npos, "base JSON decode fail must not look like completion");
        CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "base JSON decode fail must clear slot & reset");
    }
    reset_server(st, w, false);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_base_decode = true;
    {
        const std::string r = post_chat(st, req_sse);
        CHECK(r.find("data: {\"error\":") != std::string::npos, "base SSE decode fail must emit error event");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "base SSE decode fail must include decode_failed");
        CHECK(r.find("data: [DONE]") != std::string::npos, "base SSE decode fail must end with [DONE]");
        CHECK(r.find("\"finish_reason\":\"length\"") == std::string::npos, "base SSE fail must not report finish_reason=length");
    }

    /* 2. DFly decode failure (JSON & SSE) */
    reset_server(st, w, true);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_dfly_decode = true;
    {
        const std::string r = post_chat(st, req_json);
        CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "dfly JSON decode fail must return HTTP 500");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "dfly JSON decode fail must carry decode_failed");
        CHECK(r.find("\"finish_reason\"") == std::string::npos, "dfly JSON decode fail must not look like completion");
        CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "dfly JSON decode fail must clear slot & reset");
    }
    reset_server(st, w, true);
    w.reply_tokens = { tok_a, tok_a, tok_a };
    w.fail_dfly_decode = true;
    {
        const std::string r = post_chat(st, req_sse);
        CHECK(r.find("data: {\"error\":") != std::string::npos, "dfly SSE decode fail must emit error event");
        CHECK(r.find("\"decode_failed\"") != std::string::npos, "dfly SSE decode fail must include decode_failed");
        CHECK(r.find("data: [DONE]") != std::string::npos, "dfly SSE decode fail must end with [DONE]");
        CHECK(r.find("\"finish_reason\":\"length\"") == std::string::npos, "dfly SSE fail must not report finish_reason=length");
    }

    /* 3. DFly defensive zero-emitted guard */
    reset_server(st, w, true);
    w.reply_tokens = { tok_a };
    w.return_zero_emitted = true;
    {
        const std::string r = post_chat(st, req_json);
        CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "zero-emitted DFly must return HTTP 500");
    }

    return 0;
}

static int test_dfly_budget_and_prefix_reuse(hy41_tokenizer *tok, const std::vector<uint32_t> &tok_seq)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    const uint32_t limits[4] = { 1u, 2u, 4u, 16u };
    for (int mode = 0; mode < 4; ++mode) {
        const bool stream  = (mode == 1);
        const bool sampled = (mode >= 2);
        const char *temp_s = sampled ? "0.7" : "0";
        for (uint32_t lim : limits) {
            reset_server(st, w, true);
            w.reply_tokens = tok_seq;

            char req1[512];
            snprintf(req1, sizeof req1,
                     "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":%u,\"temperature\":%s,%s"
                     "\"reasoning_effort\":\"no_think\",\"stream\":%s,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"count\"}]}",
                     lim, temp_s, mode == 3 ? "" : "\"seed\":42,", stream ? "true" : "false");

            const std::string r1 = post_chat(st, req1);
            CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "turn 1 must succeed with 200 OK");
            if (stream) {
                CHECK(r1.find("data: [DONE]") != std::string::npos, "turn 1 SSE must end with [DONE]");
            }

            if (lim > 1u) {
                CHECK(w.skipped_tail == (mode == 3), "only unseeded sampling may skip trimmed RNG draws");
            }

            /* Decode the exact emitted reply prefix of length `lim` so Turn 2 matches what client saw. */
            char *reply_text = nullptr;
            size_t reply_len = 0u;
            CHECK(hy41_tokenizer_decode(tok, tok_seq.data(), lim, false, &reply_text, &reply_len), "decode reply");
            const std::string reply_str(reply_text, reply_len);
            free(reply_text);

            /* Verify draft budget was capped and slot NEVER over-cached past prompt + lim! */
            if (lim == 1u) {
                CHECK(w.spec_calls == 0u, "max_tokens=1 must not invoke spec_decode_step");
            } else {
                for (uint32_t md : w.seen_max_drafts) {
                    CHECK(md <= lim - 1u && md <= st.dfly_k, "max_draft must not exceed remaining budget");
                }
            }
            const size_t cached_after_t1 = st.slots[0].tokens.size();
            const uint32_t t1_prompt_len = w.last_prefill_new_tokens;
            const size_t expected_cache  = (lim == 1u) ? t1_prompt_len : (t1_prompt_len + lim);
            CHECK(cached_after_t1 == expected_cache, "slot cached length must equal exact reply budget");

            /* Turn 2: append assistant reply + new user prompt -> must reuse 100% of cached_after_t1! */
            w.reply_cursor = 0u;
            w.reply_tokens = { tok_seq[0], HY41_TOKEN_END };
            char req2[1024];
            snprintf(req2, sizeof req2,
                     "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":%s,\"seed\":42,"
                     "\"reasoning_effort\":\"no_think\",\"stream\":false,"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"count\"},"
                     "{\"role\":\"assistant\",\"content\":\"%s\"},"
                     "{\"role\":\"user\",\"content\":\"first?\"}]}",
                     temp_s, reply_str.c_str());

            const std::string r2 = post_chat(st, req2);
            CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "turn 2 must succeed with 200 OK");
            std::string body2;
            CHECK(extract_json_body(r2, body2), "extract turn 2 json");
            char want_cached[64];
            snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%zu", cached_after_t1);
            CHECK(body2.find(want_cached) != std::string::npos, "turn 2 must reuse 100% of Turn 1 KV cache");
        }
    }
    return 0;
}

static int test_eot_stop_and_prefix_reuse(hy41_tokenizer *tok, uint32_t tok_a, uint32_t tok_b)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    reset_server(st, w, true);
    /* Emit [tok_a, tok_b, HY41_TOKEN_EOT (120008), tok_a (junk after EOT)]. */
    w.reply_tokens = { tok_a, tok_b, HY41_TOKEN_EOT, tok_a };

    const std::string req1 =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"say ab\"}]}";
    const std::string r1 = post_chat(st, req1);
    CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "EOT turn 1 must return 200 OK");
    CHECK(r1.find("\"finish_reason\":\"stop\"") != std::string::npos, "EOT turn 1 must finish with stop");

    const size_t cached_after_t1 = st.slots[0].tokens.size();
    const uint32_t t1_prompt_len = w.last_prefill_new_tokens;
    CHECK(cached_after_t1 == t1_prompt_len + 2u, "EOT and post-EOT draft must not be committed into KV");

    const uint32_t ab[2] = { tok_a, tok_b };
    char *reply_text = nullptr;
    size_t reply_len = 0u;
    CHECK(hy41_tokenizer_decode(tok, ab, 2u, false, &reply_text, &reply_len), "decode ab");
    const std::string ab_str(reply_text, reply_len);
    free(reply_text);

    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    char req2[1024];
    snprintf(req2, sizeof req2,
             "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
             "\"reasoning_effort\":\"no_think\",\"stream\":false,"
             "\"messages\":[{\"role\":\"user\",\"content\":\"say ab\"},"
             "{\"role\":\"assistant\",\"content\":\"%s\"},"
             "{\"role\":\"user\",\"content\":\"next\"}]}",
             ab_str.c_str());
    const std::string r2 = post_chat(st, req2);
    CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "EOT turn 2 must return 200 OK");
    char want_cached[64];
    snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%zu", cached_after_t1);
    CHECK(r2.find(want_cached) != std::string::npos, "EOT turn 2 must reuse 100% of Turn 1 KV cache");
    return 0;
}

static int test_sampling_and_sse_faults(hy41_tokenizer *tok, uint32_t tok_a, uint32_t tok_b, uint32_t tok_c)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    const std::string req_samp_json =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0.7,\"seed\":1,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    const std::string req_samp_sse =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0.7,\"seed\":1,"
        "\"reasoning_effort\":\"no_think\",\"stream\":true,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";
    const std::string req_greedy_sse =
        "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":true,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}";

    /* 1. Initial sampling distribution failure (before SSE headers!) in base & DFly, JSON & SSE. */
    for (int eng = 0; eng < 2; ++eng) {
        const bool dfly = (eng == 1);
        for (int sm = 0; sm < 2; ++sm) {
            reset_server(st, w, dfly);
            w.reply_tokens = { tok_a, tok_b, tok_c, HY41_TOKEN_END };
            g_fail_dist_on = 1;
            const std::string r = post_chat(st, sm ? req_samp_sse : req_samp_json);
            CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u,
                  "initial sampling failure must return HTTP 500 before headers");
            CHECK(r.find("\"sample_failed\"") != std::string::npos, "must report sample_failed");
            CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "must reset worker & clear slot");
        }
    }

    /* 2. Second sampling distribution failure in base decode (JSON & SSE). */
    for (int sm = 0; sm < 2; ++sm) {
        reset_server(st, w, false);
        w.reply_tokens = { tok_a, tok_b, tok_c, HY41_TOKEN_END };
        g_fail_dist_on = 2;
        const std::string r = post_chat(st, sm ? req_samp_sse : req_samp_json);
        if (!sm) {
            CHECK(r.find("HTTP/1.1 500 Internal Server Error") == 0u, "2nd sample fail JSON must return HTTP 500");
            CHECK(r.find("\"sample_failed\"") != std::string::npos, "2nd sample fail JSON must report sample_failed");
        } else {
            CHECK(r.find("data: {\"error\":") != std::string::npos, "2nd sample fail SSE must emit error");
            CHECK(r.find("\"sample_failed\"") != std::string::npos, "2nd sample fail SSE must report sample_failed");
            CHECK(r.find("data: [DONE]") != std::string::npos, "2nd sample fail SSE must end with [DONE]");
            CHECK(r.find("\"finish_reason\":\"stop\"") == std::string::npos, "2nd sample fail SSE must suppress normal stop");
        }
        CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "2nd sample fail must clear slot & reset");
    }

    /* 3. SSE frame build failures: call #1 = role, call #3 = token B, call #5 = final finish frame. */
    const int sse_fail_points[3] = { 1, 3, 5 };
    for (int eng = 0; eng < 2; ++eng) {
        const bool dfly = (eng == 1);
        for (int fp : sse_fail_points) {
            reset_server(st, w, dfly);
            w.reply_tokens = { tok_a, tok_b, tok_c, HY41_TOKEN_END };
            g_fail_sse_on = fp;
            const std::string r = post_chat(st, req_greedy_sse);
            CHECK(r.find("data: {\"error\":") != std::string::npos, "SSE serialize fail must emit error event");
            CHECK(r.find("\"serialize_failed\"") != std::string::npos, "SSE serialize fail must report serialize_failed");
            CHECK(r.find("data: [DONE]") != std::string::npos, "SSE serialize fail must end with [DONE]");
            CHECK(r.find("\"finish_reason\":\"stop\"") == std::string::npos, "SSE serialize fail must suppress normal finish");
            CHECK(st.slots[0].tokens.empty() && w.reset_calls > 0u, "SSE serialize fail must clear slot & reset");
        }
    }
    return 0;
}

static int test_custom_stop_rewind(hy41_tokenizer *tok)
{
    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int4";
    st.fingerprint        = "hy41-test";
    st.max_context        = w.max_context;
    st.default_max_tokens = 64u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    /* Encode "1,2,3,4," into individual byte tokens with the synthetic test tokenizer. */
    ergo_token_buffer seq_tb = { nullptr, 0u, 0u };
    char err[256];
    const char *raw = "1,2,3,4,";
    CHECK(hy41_tokenizer_encode(tok, raw, strlen(raw), &seq_tb, err, sizeof err), err);
    CHECK(seq_tb.count == 8u, "expected 8 byte tokens for '1,2,3,4,'");
    std::vector<uint32_t> seq(seq_tb.ids, seq_tb.ids + seq_tb.count);
    ergo_token_buffer_free(&seq_tb);

    struct stop_case {
        bool        dfly;
        const char *stop_json;
        const char *want_visible;
        uint32_t    want_reply_toks;
    };
    const stop_case cases[4] = {
        { true,  "[\"3\"]",   "1,2,", 4u },
        { false, "[\"3\"]",   "1,2,", 4u },
        { true,  "[\",3,\"]", "1,2",  3u },
        { false, "[\",3,\"]", "1,2",  3u },
    };

    for (const auto &tc : cases) {
        reset_server(st, w, tc.dfly);
        w.reply_tokens = seq;
        char req1[512];
        snprintf(req1, sizeof req1,
                 "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
                 "\"reasoning_effort\":\"no_think\",\"stop\":%s,\"stream\":false,"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"}]}",
                 tc.stop_json);
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "stop turn 1 must return 200 OK");
        CHECK(r1.find("\"finish_reason\":\"stop\"") != std::string::npos, "stop turn 1 must finish with stop");

        const uint32_t p1 = w.last_prefill_new_tokens;
        const uint32_t want_pos = p1 + tc.want_reply_toks;
        CHECK(st.slots[0].tokens.size() == want_pos, "slot.tokens must rewind to exact pre-stop boundary");
        CHECK(w.slot_pos[0] == want_pos, "worker seq_pos must match rewound slot.tokens");

        w.reply_cursor = 0u;
        w.reply_tokens = { seq[0], HY41_TOKEN_END };
        char req2[512];
        snprintf(req2, sizeof req2,
                 "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
                 "\"reasoning_effort\":\"no_think\",\"stream\":false,"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"},"
                 "{\"role\":\"assistant\",\"content\":\"%s\"},"
                 "{\"role\":\"user\",\"content\":\"first?\"}]}",
                 tc.want_visible);
        const std::string r2 = post_chat(st, req2);
        CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "stop turn 2 must return 200 OK");
        char want_cached[64];
        snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%u", want_pos);
        CHECK(r2.find(want_cached) != std::string::npos, "stop turn 2 must reuse full pre-stop prefix");
    }

    /* Partial-token stop ("the" merged into token 301, stop=["he"]) must NOT rewind past split token. */
    {
        ergo_token_buffer the_tb = { nullptr, 0u, 0u };
        CHECK(hy41_tokenizer_encode(tok, "the", 3u, &the_tb, err, sizeof err), err);
        CHECK(the_tb.count == 1u && the_tb.ids[0] == 301u, "expected merged 'the' -> 301");
        const uint32_t tok_the = the_tb.ids[0];
        ergo_token_buffer_free(&the_tb);

        reset_server(st, w, true);
        w.reply_tokens = { seq[0], tok_the, seq[1], seq[2], HY41_TOKEN_END };
        const std::string req1 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stop\":[\"he\"],\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"split\"}]}";
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "split-token stop must succeed");
        CHECK(w.rewind_calls == 0u, "split-token stop must keep replay fallback and skip rewind");
        CHECK(st.slots[0].tokens.size() == w.slot_pos[0], "slot.tokens must stay synced with live worker pos");
    }

    /* Fail-closed rewind refusal must leave slot.tokens synced with live worker pos. */
    {
        reset_server(st, w, true);
        w.fail_rewind = true;
        w.reply_tokens = seq;
        const std::string req1 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stop\":[\"3\"],\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"refuse\"}]}";
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "refused rewind must still return 200 OK");
        CHECK(w.rewind_calls >= 1u, "rewind should be attempted");
        CHECK(st.slots[0].tokens.size() == w.slot_pos[0], "refused rewind must preserve slot.tokens == seq_pos");
    }

    /* Aligned 4-token group fallback: when unaligned target_pos is refused (overwritten tk_ring),
     * server falls back to target_pos & ~3u and preserves almost the entire cached prefix! */
    {
        reset_server(st, w, true);
        w.fail_unaligned_rewind = true;
        w.reply_tokens = seq;
        const std::string req1 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":16,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stop\":[\"3\"],\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"}]}";
        const std::string r1 = post_chat(st, req1);
        CHECK(r1.find("HTTP/1.1 200 OK") == 0u, "aligned fallback turn 1 must return 200 OK");
        const uint32_t p1 = w.last_prefill_new_tokens;
        const uint32_t unaligned = p1 + 4u; /* 58 + 4 = 62 (62 & 3 == 2) */
        const uint32_t aligned   = unaligned & ~3u; /* 60 */
        CHECK((unaligned & 3u) != 0u, "test prompt must produce unaligned target_pos");
        CHECK(w.rewind_calls == 2u, "must attempt exact rewind then 4-aligned fallback");
        CHECK(w.slot_pos[0] == aligned && st.slots[0].tokens.size() == aligned,
              "slot must fall back cleanly to complete 4-token group boundary");

        w.reply_cursor = 0u;
        w.reply_tokens = { seq[0], HY41_TOKEN_END };
        const std::string req2 =
            "{\"model\":\"hy4.1-flash-int4\",\"max_tokens\":8,\"temperature\":0,"
            "\"reasoning_effort\":\"no_think\",\"stream\":false,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"nums\"},"
            "{\"role\":\"assistant\",\"content\":\"1,2,\"},"
            "{\"role\":\"user\",\"content\":\"first?\"}]}";
        const std::string r2 = post_chat(st, req2);
        CHECK(r2.find("HTTP/1.1 200 OK") == 0u, "aligned fallback turn 2 must return 200 OK");
        char want_cached[64];
        snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%u", aligned);
        CHECK(r2.find(want_cached) != std::string::npos, "turn 2 must reuse 4-aligned prefix");
    }
    return 0;
}

static int test_tiered_kv_parking(hy41_tokenizer *tok, uint32_t tok_a, uint32_t tok_b)
{
    char tmpl[] = "/tmp/hy41-park-test-XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != nullptr, "mkdtemp for park test failed");
    const std::string park_dir(dir);

    hy41_worker w;
    server_state st;
    st.worker             = &w;
    st.vision             = nullptr;
    st.tok                = tok;
    st.model_id           = "hy4.1-flash-int8";
    st.fingerprint        = "moonshine-hy41-int8";
    st.max_context        = 4096u;
    st.default_max_tokens = 32u;
    st.logits_buf.resize(HY41_VOCAB_SIZE);

    reset_server(st, w, false);
    w.kv_slots = 1u;
    st.slots.resize(1u);
    st.kv_park_slots_max        = 3u;
    st.kv_park_dir              = park_dir;
    st.kv_park_ram_budget_bytes = UINT64_C(256) * 1024u * 1024u;
    st.kv_park_min_tokens       = 2048u;
    st.kv_park_max_disk_bytes   = UINT64_C(4) * 1024u * 1024u * 1024u;
    st.kv_park_max_write_bytes  = 0u;

    /* 1. RAM-first parking: 2 sessions share 1 GPU slot -> ZERO NVMe writes! */
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    const std::string req_a1 =
        "{\"model\":\"hy4.1-flash-int8\",\"max_tokens\":8,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"session alpha one\"}]}";
    CHECK(post_chat(st, req_a1).find("HTTP/1.1 200 OK") == 0u, "park RAM alpha turn 1");
    const uint32_t a1_pos = static_cast<uint32_t>(st.slots[0].tokens.size());
    CHECK(a1_pos > 10u, "alpha turn 1 committed tokens");

    w.reply_cursor = 0u;
    w.reply_tokens = { tok_b, HY41_TOKEN_END };
    const std::string req_b1 =
        "{\"model\":\"hy4.1-flash-int8\",\"max_tokens\":8,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"session beta one\"}]}";
    CHECK(post_chat(st, req_b1).find("HTTP/1.1 200 OK") == 0u, "park RAM beta turn 1");
    CHECK(st.kv_ram_parks == 1u && st.parked.size() == 1u && st.parked[0].ram_snap != nullptr,
          "alpha must park into RAM tier");
    CHECK(st.kv_disk_spills == 0u && st.kv_disk_bytes_written == 0u,
          "RAM-first parking must write 0 bytes to NVMe");

    /* Alpha turn 2 reloads from RAM (0 NVMe writes) and reuses exact prefix! */
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    const std::string req_a2 =
        "{\"model\":\"hy4.1-flash-int8\",\"max_tokens\":8,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"session alpha one\"},"
        "{\"role\":\"assistant\",\"content\":\"a\"},"
        "{\"role\":\"user\",\"content\":\"alpha follow up\"}]}";
    const std::string r_a2 = post_chat(st, req_a2);
    CHECK(r_a2.find("HTTP/1.1 200 OK") == 0u, "park RAM alpha turn 2");
    char want_cached[64];
    snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%u", a1_pos);
    CHECK(r_a2.find(want_cached) != std::string::npos, "alpha turn 2 must reuse RAM-parked prefix");
    CHECK(st.kv_ram_reloads == 1u && st.kv_disk_spills == 0u && st.kv_disk_bytes_written == 0u,
          "RAM reload must incur 0 NVMe writes");

    /* 2. min_tokens NVMe wear protection: RAM budget=0 + min_tokens=2048 skips short chats! */
    reset_server(st, w, false);
    w.kv_slots = 1u;
    st.slots.resize(1u);
    st.kv_park_slots_max        = 3u;
    st.kv_park_dir              = park_dir;
    st.kv_park_ram_budget_bytes = 0u;
    st.kv_park_min_tokens       = 2048u;
    st.kv_park_max_disk_bytes   = UINT64_C(4) * 1024u * 1024u * 1024u;
    st.kv_park_max_write_bytes  = 0u;

    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    CHECK(post_chat(st, req_a1).find("HTTP/1.1 200 OK") == 0u, "short skip alpha");
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_b, HY41_TOKEN_END };
    CHECK(post_chat(st, req_b1).find("HTTP/1.1 200 OK") == 0u, "short skip beta");
    CHECK(st.kv_disk_skips_short == 1u && st.kv_disk_spills == 0u && st.kv_disk_bytes_written == 0u,
          "short slot below min_tokens must never spill to NVMe");

    /* 3. Delta-append NVMe spill + reload + savings + write cap + fail-closed corrupt restore! */
    reset_server(st, w, false);
    w.kv_slots = 1u;
    st.slots.resize(1u);
    st.kv_park_slots_max        = 3u;
    st.kv_park_dir              = park_dir;
    st.kv_park_ram_budget_bytes = 0u;
    st.kv_park_min_tokens       = 10u;
    st.kv_park_max_disk_bytes   = UINT64_C(4) * 1024u * 1024u * 1024u;
    st.kv_park_max_write_bytes  = 0u;
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    CHECK(post_chat(st, req_a1).find("HTTP/1.1 200 OK") == 0u, "disk spill alpha turn 1");
    const uint32_t d_a1_pos = static_cast<uint32_t>(st.slots[0].tokens.size());

    w.reply_cursor = 0u;
    w.reply_tokens = { tok_b, HY41_TOKEN_END };
    CHECK(post_chat(st, req_b1).find("HTTP/1.1 200 OK") == 0u, "disk spill beta evicts alpha");
    CHECK(st.kv_disk_spills == 1u && st.kv_disk_bytes_written > 0u, "alpha must spill to NVMe");

    /* Reload alpha from NVMe and advance it -> delta-append on next eviction must save bytes! */
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    const std::string r_da2 = post_chat(st, req_a2);
    CHECK(r_da2.find("HTTP/1.1 200 OK") == 0u, "disk reload alpha turn 2");
    snprintf(want_cached, sizeof want_cached, "\"cached_tokens\":%u", d_a1_pos);
    CHECK(r_da2.find(want_cached) != std::string::npos, "alpha turn 2 must reuse NVMe-parked prefix");
    CHECK(st.kv_disk_reloads == 1u, "expected 1 NVMe reload");

    const uint64_t written_before_delta = st.kv_disk_bytes_written;
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_b, HY41_TOKEN_END };
    CHECK(post_chat(st, req_b1).find("HTTP/1.1 200 OK") == 0u, "beta evicts grown alpha with delta-append");
    CHECK(st.kv_disk_bytes_saved > 0u, "delta-append must report nonzero NVMe bytes saved");
    CHECK(st.kv_disk_bytes_written > written_before_delta, "delta-append writes incremental frame");

    /* Lifetime write circuit breaker stops further NVMe writes gracefully! */
    st.kv_park_max_write_bytes = st.kv_disk_bytes_written;
    const uint64_t capped_written = st.kv_disk_bytes_written;
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    const std::string req_c1 =
        "{\"model\":\"hy4.1-flash-int8\",\"max_tokens\":8,\"temperature\":0,"
        "\"reasoning_effort\":\"no_think\",\"stream\":false,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"session gamma triggers write cap\"}]}";
    CHECK(post_chat(st, req_c1).find("HTTP/1.1 200 OK") == 0u, "write-capped eviction still returns 200 OK");
    CHECK(st.kv_disk_write_capped && st.kv_disk_bytes_written == capped_written,
          "lifetime write cap must halt further NVMe writes cleanly");

    /* Fail-closed disk restore falls back cleanly to cold prefill without crashing! */
    w.fail_disk_restore = true;
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    const std::string r_fail = post_chat(st, req_a2);
    CHECK(r_fail.find("HTTP/1.1 200 OK") == 0u, "failed disk restore must still serve 200 OK via cold prefill");
    CHECK(r_fail.find("\"cached_tokens\":0") != std::string::npos, "failed disk restore must fall back to cached_tokens=0");
    w.fail_disk_restore = false;

    /* 4. Redundant hot-GPU disk backing must be detached before evicting unique disk-only parked sessions! */
    reset_server(st, w, false);
    w.kv_slots = 2u;
    st.slots.resize(2u);
    st.kv_park_slots_max        = 4u;
    st.kv_park_dir              = park_dir;
    st.kv_park_ram_budget_bytes = 0u;
    st.kv_park_min_tokens       = 10u;
    st.kv_park_max_write_bytes  = 0u;
    /* Set tight disk cap fitting ~2.5 slots so a 3rd spill must free a redundant hot GPU backup first. */
    const uint64_t one_slot_est = hy41_kv_snapshot_estimate_bytes(72u, false);
    st.kv_park_max_disk_bytes   = (one_slot_est * 5u) / 2u;
    st.slots[0].tokens.assign(72u, tok_a);
    st.slots[0].last_used  = 1u;
    st.slots[0].disk_base  = park_dir + "/hy41_park_hot_redundant";
    st.slots[0].disk_state.total_bytes = one_slot_est;
    CHECK(mock_write_file(st.slots[0].disk_base + ".kv", 72u, false), "create hot redundant kv");
    parked_slot_entry unique_disk;
    unique_disk.tokens.assign(72u, tok_b);
    unique_disk.last_used = 1u;
    unique_disk.disk_base = park_dir + "/hy41_park_unique_disk";
    unique_disk.disk_state.total_bytes = one_slot_est;
    CHECK(mock_write_file(unique_disk.disk_base + ".kv", 72u, false), "create unique disk kv");
    st.parked.push_back(std::move(unique_disk));
    CHECK(ensure_disk_space_for_spill(st, one_slot_est, ""), "ensure_disk_space_for_spill must succeed");
    CHECK(st.slots[0].disk_base.empty(), "redundant hot-GPU disk copy must be detached first");
    CHECK(st.parked.size() == 1u && !st.parked[0].disk_base.empty(),
          "unique disk-only parked session must be preserved when redundant hot copy suffices");

    /* 5. In-flight RAM swap accounting keeps overlapping snapshots within kv_park_ram_budget_bytes! */
    reset_server(st, w, false);
    w.kv_slots = 1u;
    st.slots.resize(1u);
    st.kv_park_slots_max        = 2u;
    st.kv_park_dir              = park_dir;
    st.kv_park_min_tokens       = 10u;
    st.kv_park_max_disk_bytes   = UINT64_C(4) * 1024u * 1024u * 1024u;
    st.kv_park_max_write_bytes  = 0u;
    /* Budget fits 1.5 slots (NOT 2 simultaneous snapshots during swap!). */
    st.kv_park_ram_budget_bytes = (one_slot_est * 3u) / 2u;
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    CHECK(post_chat(st, req_a1).find("HTTP/1.1 200 OK") == 0u, "ram swap alpha 1");
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_b, HY41_TOKEN_END };
    CHECK(post_chat(st, req_b1).find("HTTP/1.1 200 OK") == 0u, "ram swap beta 1 parks alpha in RAM");
    CHECK(st.kv_ram_parks == 1u && st.kv_disk_spills == 0u, "alpha parked in RAM");
    /* Now reload alpha from RAM while beta is live: inflight_ram_bytes forces beta to spill to disk
     * rather than exceeding 1.5x RAM budget! */
    w.reply_cursor = 0u;
    w.reply_tokens = { tok_a, HY41_TOKEN_END };
    CHECK(post_chat(st, req_a2).find("HTTP/1.1 200 OK") == 0u, "ram swap alpha 2");
    CHECK(st.kv_ram_reloads == 1u && st.kv_disk_spills == 1u,
          "inflight RAM charge must spill outgoing slot instead of exceeding RAM budget");
    CHECK(st.inflight_ram_bytes == 0u && st.inflight_disk_bytes == 0u, "inflight counters must reset");

    /* 6. Impossible RAM or disk admission must NOT evict unrelated parked sessions! */
    reset_server(st, w, false);
    w.kv_slots = 1u;
    st.slots.resize(1u);
    st.kv_park_slots_max        = 4u;
    st.kv_park_dir              = park_dir;
    st.kv_park_min_tokens       = 10u;
    st.kv_park_max_disk_bytes   = (one_slot_est * 3u) / 2u; /* < 2x one_slot_est */
    st.kv_park_max_write_bytes  = 0u;
    st.kv_park_ram_budget_bytes = (one_slot_est * 3u) / 2u;
    /* Place an unrelated short RAM entry + unrelated disk entry in st.parked, then attempt an
     * impossible disk reservation (fixed + add > max_disk_bytes): unrelated entries must survive! */
    parked_slot_entry unrelated_disk;
    unrelated_disk.tokens.assign(32u, tok_b);
    unrelated_disk.last_used = 1u;
    unrelated_disk.disk_base = park_dir + "/hy41_park_keep_disk";
    unrelated_disk.disk_state.total_bytes = one_slot_est / 4u;
    CHECK(mock_write_file(unrelated_disk.disk_base + ".kv", 32u, false), "create keep_disk kv");
    st.parked.push_back(std::move(unrelated_disk));
    st.inflight_disk_bytes = one_slot_est;
    CHECK(!ensure_disk_space_for_spill(st, one_slot_est, ""),
          "impossible disk reservation must fail without evicting unrelated parked sessions");
    CHECK(st.parked.size() == 1u && !st.parked[0].disk_base.empty(),
          "unrelated disk-parked session must survive rejected reservation");
    st.inflight_disk_bytes = 0u;

    /* Clean shutdown unlinks all parked files; orphan sweep cleans stale files. */
    cleanup_all_parked_files(st);
    CHECK(compute_park_disk_bytes(st) == 0u && compute_park_ram_bytes(st) == 0u, "cleanup must zero RAM & disk bytes");
    const std::string stale_kv = park_dir + "/hy41_park_999999_1.kv";
    const std::string stale_mt = park_dir + "/hy41_park_999999_1.meta";
    CHECK(mock_write_file(stale_kv, 1u, false) && mock_write_file(stale_mt, 1u, false), "create stale orphan files");
    char err[128] = "";
    CHECK(sweep_orphan_park_files(park_dir, err, sizeof err), "orphan sweep must succeed");
    struct stat ost;
    CHECK(stat(stale_kv.c_str(), &ost) != 0 && stat(stale_mt.c_str(), &ost) != 0, "orphan files must be deleted");
    (void)rmdir(park_dir.c_str());
    return 0;
}

static int test_secondary_context()
{
    hy41_worker w;
    server_state st;
    st.worker = &w;
    st.max_context = w.max_context;
    st.secondary_context = 8u;
    reset_server(st, w, false);
    const uint32_t prompt[] = { 11u, 12u, 13u, 14u, 15u };
    uint32_t cached = 0u;

    st.slots[0].tokens.assign(12u, 99u);
    st.slots[1].tokens.assign(prompt, prompt + 4);
    CHECK(select_kv_slot(st, prompt, 5u, 3u, false, &cached) == 1u && cached == 4u,
          "exact fit must reuse the secondary slot");
    w.slot_pos[1] = 4u;
    CHECK(select_kv_slot(st, prompt, 5u, 4u, false, &cached) == 0u && cached == 4u &&
          w.slot_pos[0] == 4u && w.slot_pos[1] == 0u && st.slots[1].tokens.empty(),
          "a growing conversation must carry its secondary prefix to slot zero");
    st.slots[0].tokens.clear();
    st.slots[1].tokens.assign(prompt, prompt + 4);
    w.fail_promotion = true;
    CHECK(select_kv_slot(st, prompt, 5u, 4u, false, &cached) == 0u && cached == 0u &&
          st.slots[1].tokens.size() == 4u && w.slot_pos[0] == 0u,
          "failed promotion must preserve the source and prefill in the primary");
    w.fail_promotion = false;
    CHECK(select_kv_slot(st, prompt, 5u, 4u, true, &cached) == 0u && cached == 0u,
          "a multimodal miss must also fit its reply");
    for (uint32_t i = 0; i < 4; ++i) {
        st.slots[i].tokens.assign(i ? 4u : 12u, 99u);
        st.slots[i].last_used = i;
    }
    CHECK(pick_victim_gpu_slot(st, 8u) == 1u, "short misses should preserve a long primary history");
    CHECK(pick_victim_gpu_slot(st, 9u) == 0u, "large requests must use the primary");
    st.slots[0].tokens.resize(4u);
    CHECK(pick_victim_gpu_slot(st, 8u) == 0u, "all four slots participate in LRU for short histories");

    /* A parked prefix may fit a secondary while the new request does not. */
    w.slot_pos[1] = 4u;
    st.slots[1].tokens.assign(prompt, prompt + 4);
    st.kv_park_slots_max = 1u;
    st.kv_park_ram_budget_bytes = 1024u * 1024u;
    CHECK(hy41_worker_select_slot(&w, 1u), "select secondary for parking");
    park_active_gpu_slot(st, 1u);
    reset_gpu_slot(st, 1u);
    CHECK(st.parked.size() == 1u, "parked one secondary prefix");
    CHECK(select_kv_slot(st, prompt, 5u, 4u, false, &cached) == 0u && cached == 4u,
          "restore to the primary when only it fits the entire request");
    cleanup_all_parked_files(st);
    return 0;
}

int main(void)
{
    char err[256];
    hy41_tokenizer *tok = nullptr;
    CHECK(hy41_tokenizer_create_test(&tok, err, sizeof err), err);

    /* Encode deterministic ASCII letters via the test tokenizer so multi-turn roundtrip is exact. */
    ergo_token_buffer tb = { nullptr, 0u, 0u };
    const char *letters = "abcdefghijklmnopqr";
    CHECK(hy41_tokenizer_encode(tok, letters, strlen(letters), &tb, err, sizeof err), err);
    CHECK(tb.count >= 18u, "expected >= 18 byte tokens from test tokenizer");
    std::vector<uint32_t> tok_seq(tb.ids, tb.ids + tb.count);
    ergo_token_buffer_free(&tb);

    if (test_secondary_context() != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_decode_failure_paths(tok, tok_seq[0]) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_dfly_budget_and_prefix_reuse(tok, tok_seq) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_eot_stop_and_prefix_reuse(tok, tok_seq[0], tok_seq[1]) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_sampling_and_sse_faults(tok, tok_seq[0], tok_seq[1], tok_seq[2]) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_custom_stop_rewind(tok) != 0) { hy41_tokenizer_destroy(tok); return 1; }
    if (test_tiered_kv_parking(tok, tok_seq[0], tok_seq[1]) != 0) { hy41_tokenizer_destroy(tok); return 1; }

    hy41_tokenizer_destroy(tok);
    printf("test_hy41_server: OK\n");
    return 0;
}

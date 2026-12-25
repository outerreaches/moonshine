#define main nc5f_server_main_unused
#include "tools/nc5f_server.cu"
#undef main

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
    uint32_t release_calls = 0u;
    uint32_t release_keep_parked_false = 0u;
    uint32_t release_keep_parked_true = 0u;
    uint32_t slot_seq_pos[64]{};
    uint32_t active_slot = 0u;
    std::vector<uint32_t> scripted_gen;
    size_t   scripted_pos = 0u;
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

bool nc5f_chat_render_mm(const nc5f_tokenizer *, const ergo_chat_message *, size_t,
                         const nc5f_chat_options *, ergo_token_buffer *out,
                         const uint16_t ***, char *, size_t)
{
    out->ids = (uint32_t *)malloc(8u * sizeof(uint32_t));
    if (!out->ids) return false;
    for (uint32_t i = 0u; i < 8u; ++i) out->ids[i] = 2010u;
    out->count = 8u;
    out->capacity = 8u;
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
bool nc5f_vision_encode_memory(nc5f_vision *, const uint8_t *, size_t, nc5f_vision_output *, char *, size_t) { return false; }
void nc5f_vision_output_free(nc5f_vision_output *) {}

bool nc5f_worker_create(nc5f_worker **, const nc5f_worker_config *, char *, size_t) { return false; }
void nc5f_worker_destroy(nc5f_worker *) {}
uint32_t nc5f_worker_max_context(const nc5f_worker *) { return g_mock.max_context; }
uint32_t nc5f_worker_seq_pos(const nc5f_worker *) { return g_mock.slot_seq_pos[g_mock.active_slot]; }
uint32_t nc5f_worker_slot_seq_pos(const nc5f_worker *, uint32_t sid) { return g_mock.slot_seq_pos[sid % 64u]; }
uint32_t nc5f_worker_max_batch(const nc5f_worker *) { return g_mock.max_batch; }
bool nc5f_worker_is_static_q8(const nc5f_worker *) { return true; }
bool nc5f_worker_using_mzg2(const nc5f_worker *) { return true; }
bool nc5f_worker_has_mtp(const nc5f_worker *) { return false; }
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
    if (out_slots) *out_slots = 8u;
    if (out_pages) *out_pages = 64u;
}

bool nc5f_worker_acquire_slot_for_prompt(nc5f_worker *, const uint32_t *, size_t, bool,
                                         nc5f_select_status *out_status, uint32_t *out_slot_id,
                                         uint32_t *out_reused_len, char *, size_t)
{
    *out_status = NC5F_SELECT_OK;
    *out_slot_id = g_mock.next_slot++ % 8u;
    *out_reused_len = 0u;
    g_mock.slot_seq_pos[*out_slot_id] = 0u;
    g_mock.active_slot = *out_slot_id;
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
    if (!keep_parked) g_mock.slot_seq_pos[sid % 64u] = 0u;
    return true;
}

bool nc5f_worker_prefill_chunk_step(nc5f_worker *, const uint32_t *, const uint16_t *const *,
                                    uint32_t n_tokens, bool is_last, uint32_t *out_next_id,
                                    float *out_next_logit, nc5f_step_stats *st,
                                    char *error, size_t error_size)
{
    if (st) memset(st, 0, sizeof *st);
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
bool nc5f_worker_sample_last_logits(nc5f_worker *, nc5f_sample_params *, uint32_t *out, char *, size_t)
{
    if (out) *out = NC5F_TOKEN_EOS;
    return true;
}
bool nc5f_worker_sample_logits_row(nc5f_worker *, uint32_t, nc5f_sample_params *, uint32_t *out, char *, size_t)
{
    if (out) *out = NC5F_TOKEN_EOS;
    return true;
}

bool nc5f_worker_step_token(nc5f_worker *, uint32_t, bool, float *, nc5f_step_stats *st, char *, size_t)
{
    if (st) {
        memset(st, 0, sizeof *st);
        st->next_token_id = NC5F_TOKEN_EOS;
    }
    g_mock.slot_seq_pos[g_mock.active_slot]++;
    return true;
}

bool nc5f_worker_step_multislot(nc5f_worker *, const uint32_t *sids, const uint32_t *, uint32_t B,
                                uint32_t *out_next_ids, float *out_next_logits, float *,
                                nc5f_step_stats *st, char *, size_t)
{
    if (st) memset(st, 0, sizeof *st);
    for (uint32_t b = 0u; b < B; ++b) {
        g_mock.slot_seq_pos[sids[b] % 64u]++;
        if (out_next_ids) out_next_ids[b] = NC5F_TOKEN_EOS;
        if (out_next_logits) out_next_logits[b] = 1.0f;
    }
    return true;
}

bool nc5f_worker_speculate_sample_step(nc5f_worker *, uint32_t, uint32_t, nc5f_sample_params *,
                                       nc5f_spec_stats *, char *, size_t)
{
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

int main()
{
    signal(SIGPIPE, SIG_IGN);
    if (test_intake_worker_handoff_no_drop() != 0) return 1;
    if (test_quarantine_drains_all_peers() != 0) return 1;
    if (test_unified_tool_parser_and_parity() != 0) return 1;
    if (test_socket_deadlines() != 0) return 1;
    printf("test_nc5f_server: OK\n");
    return 0;
}

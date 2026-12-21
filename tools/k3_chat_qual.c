#include "k3_chat.h"
#include "k3_engine.h"
#include "k3_tokenizer.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static long read_proc_kb(const char *key) {
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -1;
    char line[256];
    long val = -1;
    const size_t klen = strlen(key);
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, key, klen) == 0) {
            val = strtol(line + klen, NULL, 10);
            break;
        }
    }
    fclose(fp);
    return val;
}

static uint64_t fnv64_bytes(const void *data, size_t nbytes) {
    uint64_t h = UINT64_C(14695981039346656037);
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static const char *finish_reason_str(k3_chat_finish_reason fr) {
    switch (fr) {
        case K3_CHAT_FINISH_END_OF_MESSAGE: return "end_of_message";
        case K3_CHAT_FINISH_LENGTH:         return "length";
        case K3_CHAT_FINISH_TOOL_CALLS:     return "tool_calls";
        default:                            return "unknown";
    }
}

typedef struct {
    const char *name;
    const char *sys;
    const char *u1;
    bool        t1_thinking;
    const char *t1_effort;
    uint32_t    t1_max_tokens;
    const char *u2;
    bool        t2_thinking;
    const char *t2_effort;
    uint32_t    t2_max_tokens;
    bool        expect_t1_length_limit;
} chat_scenario;

static const chat_scenario kScenarios[3] = {
    {
        .name = "no_think_short",
        .sys = "You are a concise, precise systems engineer.",
        .u1 = "In at most 4 short bullet points, list the main differences between TCP BBR and CUBIC congestion control.",
        .t1_thinking = false,
        .t1_effort = NULL,
        .t1_max_tokens = 256u,
        .u2 = "In 2 short sentences, explain why packet pacing matters for BBR over high-BDP paths.",
        .t2_thinking = false,
        .t2_effort = NULL,
        .t2_max_tokens = 256u,
        .expect_t1_length_limit = false,
    },
    {
        .name = "think_natural",
        .sys = "You are a concise technical expert. Keep your reasoning very brief and give a short, direct final answer.",
        .u1 = "In two short sentences, explain why Linux io_uring registered fixed buffers reduce per-I/O page pinning overhead.",
        .t1_thinking = true,
        .t1_effort = "low",
        .t1_max_tokens = 1536u,
        .u2 = "In one sentence, name the main correctness bug if an application overwrites a registered buffer before reaping its CQE.",
        .t2_thinking = true,
        .t2_effort = "low",
        .t2_max_tokens = 1536u,
        .expect_t1_length_limit = false,
    },
    {
        .name = "think_length_limit",
        .sys = "You are a principal distributed systems architect.",
        .u1 = "Design a complete crash-recovery protocol for a two-tier NVMe expert cache with dual-link TCP replication, detailing every fencing epoch, state-machine transition, partial-write rollback path, and verification matrix.",
        .t1_thinking = true,
        .t1_effort = "low",
        .t1_max_tokens = 96u,
        .u2 = "Stop planning and give a direct 2-sentence summary of the single most critical fencing invariant.",
        .t2_thinking = true,
        .t2_effort = "low",
        .t2_max_tokens = 1536u,
        .expect_t1_length_limit = true,
    },
};

typedef struct {
    k3_engine *engine;
    double     turn_t0;
    bool       seen_visible;
    double     first_visible_abs;
    bool       seen_resp_start;
    double     resp_start_abs;
    uint32_t   visible_chunks;
    size_t     visible_bytes;
} turn_cb_ctx;

static void on_lifecycle(k3_chat_lifecycle_event event,
                         const k3_chat_turn_result *result,
                         void *user_data) {
    (void)result;
    turn_cb_ctx *ctx = (turn_cb_ctx *)user_data;
    if (!ctx) return;
    if (event == K3_CHAT_LIFECYCLE_PREFILL_COMPLETE) {
        /* Reset R-Lens & follower delta counters right after prefill finishes
         * and before decode_start clock begins so decode byte accounting is pure. */
        k3_engine_rlens_reset_stats(ctx->engine);
    } else if (event == K3_CHAT_LIFECYCLE_RESPONSE_START) {
        if (!ctx->seen_resp_start) {
            ctx->seen_resp_start = true;
            ctx->resp_start_abs = now_s();
        }
    }
}

static void on_visible_text(const char *bytes, size_t size, void *user_data) {
    (void)bytes;
    turn_cb_ctx *ctx = (turn_cb_ctx *)user_data;
    if (!ctx || size == 0u) return;
    if (!ctx->seen_visible) {
        ctx->seen_visible = true;
        ctx->first_visible_abs = now_s();
    }
    ctx->visible_chunks++;
    ctx->visible_bytes += size;
}

typedef struct {
    char                   arm_name[64];
    bool                   is_split;
    uint32_t               turn;
    bool                   thinking;
    const char            *effort;
    uint32_t               max_tokens;
    k3_chat_finish_reason  finish_reason;
    uint32_t               forced_trailer_tokens;
    uint32_t               prompt_tokens;
    uint32_t               prompt_evaluated_tokens;
    uint32_t               prompt_reused_tokens;
    uint32_t               prompt_reuse_retained;
    uint32_t               prompt_reuse_matched;
    bool                   prompt_reuse_declined;
    bool                   canonical_prefix_ok;
    uint32_t               generated_tokens;
    size_t                 reasoning_bytes;
    size_t                 response_bytes;
    bool                   response_empty;
    uint32_t               visible_chunks;
    size_t                 retained_count;
    uint32_t              *retained_copy;
    uint64_t               retained_fnv64;
    uint64_t               reasoning_fnv64;
    uint64_t               response_fnv64;
    char                  *reasoning_str;
    char                  *response_str;
    double                 prompt_s;
    double                 decode_s;
    double                 total_s;
    double                 ttfv_s;
    double                 response_phase_s;
    double                 decode_tps;
    double                 response_chunk_tps;
    k3_rlens_stats         stats;
    bool                   digest_valid;
    k3_engine_state_digest digest;
    long                   vmswap_kb;
} turn_record;

static void turn_record_free(turn_record *r) {
    if (!r) return;
    free(r->retained_copy);
    free(r->reasoning_str);
    free(r->response_str);
    memset(r, 0, sizeof(*r));
}

static uint64_t total_phys_bytes(const k3_rlens_stats *s, uint64_t *out_r0, uint64_t *out_r1) {
    const uint64_t r0_dem = (s->demand_read_bytes >= s->r1_demand_read_bytes)
                                ? (s->demand_read_bytes - s->r1_demand_read_bytes) : 0u;
    const uint64_t r0_tot = r0_dem + s->r0_pf_false_bytes;
    const uint64_t r1_tot = s->r1_stats_available
                                ? (s->r1_flw_demand_bytes + s->r1_flw_pf_read_bytes)
                                : (s->r1_demand_read_bytes + s->r1_pf_false_bytes);
    if (out_r0) *out_r0 = r0_tot;
    if (out_r1) *out_r1 = r1_tot;
    return r0_tot + r1_tot;
}

static bool verify_canonical_retained_transcript(
        const k3_tokenizer *tok,
        const k3_chat_message *msgs_with_assistant,
        size_t n_msgs,
        bool thinking,
        const char *effort,
        const uint32_t *retained,
        size_t retained_count,
        k3_chat_finish_reason fr,
        uint32_t forced_trailer_tokens,
        char *err,
        size_t err_sz) {
    k3_chat_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.add_generation_prompt = false;
    opt.thinking = thinking;
    opt.thinking_effort = effort;
    k3_token_buffer canon = {0};
    if (!k3_tokenizer_encode_chat((k3_tokenizer *)tok, msgs_with_assistant, n_msgs,
                                  &opt, &canon, err, err_sz)) {
        return false;
    }
    bool exact_canon = (canon.count == retained_count &&
                        memcmp(canon.data, retained, retained_count * sizeof(uint32_t)) == 0);
    /* Also check that a length-limited turn ends with the official trailer + END_OF_MSG. */
    bool trailer_ok = (retained_count > 0u && retained[retained_count - 1u] == K3_TOKEN_END_OF_MSG);
    if (fr == K3_CHAT_FINISH_LENGTH) {
        trailer_ok = trailer_ok && (forced_trailer_tokens > 0u);
    }
    k3_token_buffer_free(&canon);
    return exact_canon && trailer_ok;
}

static bool run_chat_turn(k3_chat_session *session,
                          const char *arm_name,
                          bool is_split,
                          uint32_t turn_idx,
                          const k3_chat_message *msgs,
                          size_t n_msgs,
                          bool reuse_prefix,
                          bool thinking,
                          const char *effort,
                          uint32_t max_tokens,
                          bool capture_digest,
                          turn_record *rec,
                          char *err,
                          size_t err_sz) {
    memset(rec, 0, sizeof(*rec));
    snprintf(rec->arm_name, sizeof(rec->arm_name), "%s", arm_name);
    rec->is_split = is_split;
    rec->turn = turn_idx;
    rec->thinking = thinking;
    rec->effort = effort ? effort : "";
    rec->max_tokens = max_tokens;

    k3_engine *engine = k3_chat_session_engine(session);
    turn_cb_ctx cb;
    memset(&cb, 0, sizeof(cb));
    cb.engine = engine;
    cb.turn_t0 = now_s();

    k3_chat_completion_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.reuse_prefix = reuse_prefix;
    opt.clear_expert_cache = false;
    opt.thinking = thinking;
    opt.thinking_effort = effort;
    opt.lifecycle_callback = on_lifecycle;
    opt.lifecycle_data = &cb;

    k3_chat_turn_result tr;
    memset(&tr, 0, sizeof(tr));
    if (!k3_chat_session_complete_messages_with_options(
            session, msgs, n_msgs, max_tokens, &opt,
            on_visible_text, &cb, &tr, err, err_sz)) {
        k3_chat_turn_result_free(&tr);
        return false;
    }
    const double t_end = now_s();

    if (!k3_engine_rlens_sync_ep_stats(engine, err, err_sz)) {
        k3_chat_turn_result_free(&tr);
        return false;
    }
    k3_engine_rlens_get_stats(engine, &rec->stats);

    rec->finish_reason = tr.finish_reason;
    rec->forced_trailer_tokens = tr.forced_trailer_tokens;
    rec->prompt_tokens = tr.prompt_tokens;
    rec->prompt_evaluated_tokens = tr.prompt_evaluated_tokens;
    rec->prompt_reused_tokens = tr.prompt_reused_tokens;
    rec->prompt_reuse_retained = tr.prompt_reuse_retained_tokens;
    rec->prompt_reuse_matched = tr.prompt_reuse_matched_tokens;
    rec->prompt_reuse_declined = tr.prompt_reuse_declined;
    rec->generated_tokens = tr.generated_tokens;
    rec->reasoning_bytes = tr.reasoning_content.size;
    rec->response_bytes = tr.response.size;
    rec->response_empty = (tr.response.size == 0u);
    rec->visible_chunks = cb.visible_chunks;
    rec->prompt_s = tr.prompt_seconds;
    rec->decode_s = tr.decode_seconds;
    rec->total_s = t_end - cb.turn_t0;
    rec->ttfv_s = cb.seen_visible ? (cb.first_visible_abs - cb.turn_t0) : -1.0;
    rec->response_phase_s = cb.seen_visible ? (t_end - cb.first_visible_abs) : 0.0;
    rec->decode_tps = (tr.decode_seconds > 0.0)
                          ? ((double)(tr.generated_tokens + tr.forced_trailer_tokens) / tr.decode_seconds)
                          : 0.0;
    rec->response_chunk_tps = (cb.seen_visible && rec->response_phase_s > 0.0)
                                  ? ((double)cb.visible_chunks / rec->response_phase_s) : 0.0;
    rec->vmswap_kb = read_proc_kb("VmSwap:");

    rec->reasoning_str = strdup(tr.reasoning_content.data ? tr.reasoning_content.data : "");
    rec->response_str = strdup(tr.response.data ? tr.response.data : "");
    rec->reasoning_fnv64 = fnv64_bytes(rec->reasoning_str, rec->reasoning_bytes);
    rec->response_fnv64 = fnv64_bytes(rec->response_str, rec->response_bytes);

    size_t ret_cnt = 0u;
    const uint32_t *ret_ptr = k3_chat_session_retained_tokens(session, &ret_cnt);
    rec->retained_count = ret_cnt;
    if (ret_cnt > 0u && ret_ptr) {
        rec->retained_copy = (uint32_t *)malloc(ret_cnt * sizeof(uint32_t));
        if (rec->retained_copy) {
            memcpy(rec->retained_copy, ret_ptr, ret_cnt * sizeof(uint32_t));
        }
        rec->retained_fnv64 = fnv64_bytes(ret_ptr, ret_cnt * sizeof(uint32_t));
    }

    if (capture_digest) {
        rec->digest_valid = tr.state_digest_valid;
        rec->digest = tr.state_digest;
    }

    /* Verify canonical transcript retention against retained_tokens (including forced trailer). */
    k3_chat_message full_msgs[8];
    if (n_msgs + 1u <= 8u) {
        memcpy(full_msgs, msgs, n_msgs * sizeof(k3_chat_message));
        memset(&full_msgs[n_msgs], 0, sizeof(k3_chat_message));
        full_msgs[n_msgs].role = K3_CHAT_ROLE_ASSISTANT;
        full_msgs[n_msgs].reasoning_content = rec->reasoning_str;
        full_msgs[n_msgs].content = rec->response_str;
        char cerr[256] = {0};
        rec->canonical_prefix_ok = verify_canonical_retained_transcript(
            k3_chat_session_tokenizer(session),
            full_msgs, n_msgs + 1u, thinking, effort,
            ret_ptr, ret_cnt, tr.finish_reason, tr.forced_trailer_tokens,
            cerr, sizeof(cerr));
    }

    k3_chat_turn_result_free(&tr);
    return true;
}

typedef struct {
    bool   parity_ok;
    bool   telemetry_ok;
    bool   budget_ok;
    bool   state5_ok;
    bool   r_id_ok;
    bool   w_ok;
    bool   l_ok;
    int64_t r1_drift;
    double amp_self;
    double amp_vs_off;
    double r0_amp;
    double r1_amp;
} eval_out;

static void evaluate_pair(const turn_record *ref,
                          const turn_record *cand,
                          bool check_parity_hashes,
                          double budget_cap,
                          eval_out *out) {
    memset(out, 0, sizeof(*out));
    const char *ep_env = getenv("MOONSHINE_EP_PEER0");
    const bool ep_mode = (ep_env && ep_env[0] != '\0' && strcmp(ep_env, "off") != 0);

    const bool tok_eq = (ref->retained_count == cand->retained_count &&
                         ref->retained_fnv64 == cand->retained_fnv64 &&
                         ref->finish_reason == cand->finish_reason &&
                         ref->forced_trailer_tokens == cand->forced_trailer_tokens &&
                         ref->reasoning_bytes == cand->reasoning_bytes &&
                         ref->response_bytes == cand->response_bytes &&
                         ref->reasoning_fnv64 == cand->reasoning_fnv64 &&
                         ref->response_fnv64 == cand->response_fnv64);
    out->state5_ok = !check_parity_hashes || (
        ref->digest_valid && cand->digest_valid &&
        ref->digest.kda_state_hash == cand->digest.kda_state_hash &&
        ref->digest.kda_conv_hash == cand->digest.kda_conv_hash &&
        ref->digest.mla_cache_hash == cand->digest.mla_cache_hash &&
        ref->digest.dsa_index_cache_hash == cand->digest.dsa_index_cache_hash &&
        ref->digest.attn_res_hash == cand->digest.attn_res_hash);
    out->r_id_ok = !check_parity_hashes ||
                   (ref->stats.route_ids_fnv64 == cand->stats.route_ids_fnv64);
    out->w_ok = !check_parity_hashes ||
                (ref->stats.weight_fnv64 == cand->stats.weight_fnv64);
    const uint32_t expected_steps = cand->generated_tokens + cand->forced_trailer_tokens;
    out->l_ok = !check_parity_hashes || (
        ref->stats.logit_hash_count == expected_steps &&
        cand->stats.logit_hash_count == expected_steps &&
        ref->stats.logit_fnv64 == cand->stats.logit_fnv64);
    out->parity_ok = tok_eq && out->state5_ok && out->r_id_ok && out->w_ok && out->l_ok;

    const k3_rlens_stats *cs = &cand->stats;
    const uint64_t r1_est = cs->r1_demand_read_bytes + cs->r1_pf_false_bytes;
    const uint64_t r1_flw = cs->r1_flw_demand_bytes + cs->r1_flw_pf_read_bytes;
    out->r1_drift = (int64_t)r1_est - (int64_t)r1_flw;
    bool telem = true;
    if (ep_mode) {
        if (cs->r1_stats_available != 1u ||
            r1_est != r1_flw ||
            cs->r1_flw_pf_read_bytes != cs->r1_flw_pf_matched_bytes + cs->r1_flw_pf_false_bytes) {
            telem = false;
        }
        if (cand->is_split && expected_steps >= 8u) {
            if (cs->r1_pf_negotiated != 1u ||
                cs->r1_pf_submitted == 0u ||
                cs->r1_flw_pf_submitted != cs->r1_pf_submitted) {
                telem = false;
            }
        }
    }
    out->telemetry_ok = telem;

    uint64_t ref_r0 = 0u, ref_r1 = 0u, cand_r0 = 0u, cand_r1 = 0u;
    const uint64_t ref_tot = total_phys_bytes(&ref->stats, &ref_r0, &ref_r1);
    const uint64_t cand_tot = total_phys_bytes(&cand->stats, &cand_r0, &cand_r1);
    out->amp_self = cs->demand_read_bytes
                        ? (double)cand_tot / (double)cs->demand_read_bytes : 1.0;
    out->amp_vs_off = ref_tot ? (double)cand_tot / (double)ref_tot : 1.0;
    out->r0_amp = ref_r0 ? (double)cand_r0 / (double)ref_r0 : 1.0;
    out->r1_amp = ref_r1 ? (double)cand_r1 / (double)ref_r1 : 1.0;
    out->budget_ok = (cand == ref) || (out->amp_vs_off <= budget_cap + 1e-7);
}

static void write_csv_header(FILE *fp) {
    if (!fp) return;
    fprintf(fp,
        "mode,build_tag,scenario,turn,arm,order_idx,thinking,effort,max_tokens,"
        "finish_reason,forced_trailer_tokens,prompt_tokens,prompt_eval_tokens,"
        "prompt_reused_tokens,prompt_reuse_retained,prompt_reuse_matched,prompt_reuse_declined,"
        "canonical_prefix_ok,generated_tokens,reasoning_bytes,response_bytes,response_empty,"
        "visible_chunks,retained_tokens,retained_fnv64,reasoning_fnv64,response_fnv64,"
        "prompt_s,decode_s,total_s,ttfv_s,response_phase_s,decode_tps,response_chunk_tps,"
        "parity_ok,telemetry_ok,budget_ok,r1_drift_bytes,state5_ok,r_id_ok,w_ok,l_ok,l_cnt,"
        "kda_state_hash,kda_conv_hash,mla_cache_hash,dsa_index_cache_hash,attn_res_hash,"
        "route_ids_fnv64,weight_fnv64,logit_fnv64,"
        "r0_dem_bytes,r0_pf_false_bytes,r0_tot_bytes,"
        "r1_dem_bytes,r1_pf_false_bytes,r1_tot_est_bytes,"
        "r1_stats_avail,r1_flw_dem_bytes,r1_flw_pf_read_bytes,r1_flw_pf_mat_bytes,r1_flw_pf_false_bytes,r1_flw_tot_bytes,"
        "amp_self,amp_vs_off,r0_amp_vs_off,r1_amp_vs_off,r0_r1_skew,"
        "r0_pf_sub,r0_pf_mat,r0_pf_rdy_first,r0_pf_wait_cnt,"
        "r1_pf_neg,r1_pf_sub,r1_pf_mat,r1_flw_pf_sub,r1_flw_pf_mat,r1_flw_pf_rdy_first,r1_flw_pf_wait_cnt,"
        "r1_flw_pf_wait_s,peer_wait_s,cache_admits,cache_evicts,vmswap_kb\n");
    fflush(fp);
}

static void write_csv_row(FILE *fp,
                          const char *mode_str,
                          const char *build_tag,
                          const char *scenario,
                          int order_idx,
                          const turn_record *r,
                          const eval_out *ev) {
    if (!fp) return;
    const k3_rlens_stats *s = &r->stats;
    uint64_t r0_t = 0u, r1_t = 0u;
    (void)total_phys_bytes(s, &r0_t, &r1_t);
    const uint64_t r0_dem = (s->demand_read_bytes >= s->r1_demand_read_bytes)
                                ? (s->demand_read_bytes - s->r1_demand_read_bytes) : 0u;
    const uint64_t r1_est = s->r1_demand_read_bytes + s->r1_pf_false_bytes;
    const uint64_t r1_flw = s->r1_flw_demand_bytes + s->r1_flw_pf_read_bytes;
    const double skew = r1_t ? (double)r0_t / (double)r1_t : 0.0;
    fprintf(fp,
        "%s,%s,%s,%u,%s,%d,%d,%s,%u,"
        "%s,%u,%u,%u,"
        "%u,%u,%u,%d,"
        "%d,%u,%zu,%zu,%d,"
        "%u,%zu,%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ","
        "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
        "%d,%d,%d,%" PRId64 ",%d,%d,%d,%d,%llu,"
        "%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ","
        "%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ","
        "%llu,%llu,%llu,"
        "%llu,%llu,%llu,"
        "%u,%llu,%llu,%llu,%llu,%llu,"
        "%.6f,%.6f,%.6f,%.6f,%.4f,"
        "%llu,%llu,%llu,%llu,"
        "%u,%llu,%llu,%llu,%llu,%llu,%llu,"
        "%.6f,%.6f,%llu,%llu,%ld\n",
        mode_str, build_tag, scenario, r->turn, r->arm_name, order_idx,
        (int)r->thinking, r->effort, r->max_tokens,
        finish_reason_str(r->finish_reason), r->forced_trailer_tokens,
        r->prompt_tokens, r->prompt_evaluated_tokens,
        r->prompt_reused_tokens, r->prompt_reuse_retained, r->prompt_reuse_matched,
        (int)r->prompt_reuse_declined,
        (int)r->canonical_prefix_ok, r->generated_tokens, r->reasoning_bytes,
        r->response_bytes, (int)r->response_empty,
        r->visible_chunks, r->retained_count, r->retained_fnv64,
        r->reasoning_fnv64, r->response_fnv64,
        r->prompt_s, r->decode_s, r->total_s, r->ttfv_s, r->response_phase_s,
        r->decode_tps, r->response_chunk_tps,
        (int)ev->parity_ok, (int)ev->telemetry_ok, (int)ev->budget_ok, ev->r1_drift,
        (int)ev->state5_ok, (int)ev->r_id_ok, (int)ev->w_ok, (int)ev->l_ok,
        (unsigned long long)s->logit_hash_count,
        r->digest.kda_state_hash, r->digest.kda_conv_hash, r->digest.mla_cache_hash,
        r->digest.dsa_index_cache_hash, r->digest.attn_res_hash,
        s->route_ids_fnv64, s->weight_fnv64, s->logit_fnv64,
        (unsigned long long)r0_dem, (unsigned long long)s->r0_pf_false_bytes, (unsigned long long)r0_t,
        (unsigned long long)s->r1_demand_read_bytes, (unsigned long long)s->r1_pf_false_bytes, (unsigned long long)r1_est,
        s->r1_stats_available, (unsigned long long)s->r1_flw_demand_bytes,
        (unsigned long long)s->r1_flw_pf_read_bytes, (unsigned long long)s->r1_flw_pf_matched_bytes,
        (unsigned long long)s->r1_flw_pf_false_bytes, (unsigned long long)r1_flw,
        ev->amp_self, ev->amp_vs_off, ev->r0_amp, ev->r1_amp, skew,
        (unsigned long long)s->r0_pf_submitted, (unsigned long long)s->r0_pf_matched,
        (unsigned long long)s->r0_pf_ready_at_first_check, (unsigned long long)s->r0_pf_wait_count,
        s->r1_pf_negotiated, (unsigned long long)s->r1_pf_submitted, (unsigned long long)s->r1_pf_matched,
        (unsigned long long)s->r1_flw_pf_submitted, (unsigned long long)s->r1_flw_pf_matched,
        (unsigned long long)s->r1_flw_pf_ready_at_first_check, (unsigned long long)s->r1_flw_pf_wait_count,
        s->r1_flw_pf_wait_s, s->ep_peer_wait_s,
        (unsigned long long)s->cache_admissions, (unsigned long long)s->cache_evictions,
        r->vmswap_kb);
    fflush(fp);
}

static bool configure_arm(k3_engine *engine, bool is_split, bool parity_hash,
                          char *err, size_t err_sz) {
    k3_rlens_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.skip_attnres_boundary = true;
    cfg.d05_boundary_tau = 100.0f;
    cfg.fire_at_inflight = 1u;
    cfg.parity_hash = parity_hash;
    if (!is_split) {
        cfg.mode = K3_RLENS_OFF;
        cfg.qd = 1u;
        cfg.r1_qd = 0u;
    } else {
        cfg.mode = K3_RLENS_R0_D1;
        cfg.qd = 1u;
        cfg.r1_qd = 1u;
        cfg.tau_kda = 0.03f;
        cfg.tau_dsa = 0.03f;
    }
    return k3_engine_rlens_configure(engine, &cfg, err, err_sz);
}

int main(int argc, char **argv) {
    const char *model_root = getenv("MOONSHINE_MODEL");
    const char *calib_path = NULL;
    const char *mode_str = "parity"; /* parity | timing | cap_loss */
    const char *summary_csv = NULL;
    const char *build_tag = "local";
    uint16_t slots = 64u;
    uint32_t context = 10240u;
    double budget_cap = 1.02;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_root = argv[++i];
        else if (strcmp(argv[i], "--calib") == 0 && i + 1 < argc) calib_path = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode_str = argv[++i];
        else if (strcmp(argv[i], "--summary-csv") == 0 && i + 1 < argc) summary_csv = argv[++i];
        else if (strcmp(argv[i], "--build-tag") == 0 && i + 1 < argc) build_tag = argv[++i];
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) context = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--budget-cap") == 0 && i + 1 < argc) budget_cap = strtod(argv[++i], NULL);
        else {
            fprintf(stderr, "Usage: %s --model DIR [--calib BIN] [--mode parity|timing|cap_loss] "
                            "[--slots N] [--context N] [--budget-cap 1.02] [--summary-csv OUT] [--build-tag SHA]\n",
                    argv[0]);
            return 2;
        }
    }
    if (!model_root || !model_root[0]) {
        fprintf(stderr, "Error: pass --model DIR\n");
        return 2;
    }
    const bool is_parity = (strcmp(mode_str, "parity") == 0);
    const bool is_timing = (strcmp(mode_str, "timing") == 0);
    const bool is_cap_loss = (strcmp(mode_str, "cap_loss") == 0);
    if (!is_parity && !is_timing && !is_cap_loss) {
        fprintf(stderr, "Unknown --mode '%s' (expected parity|timing|cap_loss)\n", mode_str);
        return 2;
    }

    char err[512] = {0};
    k3_chat_session_config scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.model_root = model_root;
    scfg.context = context;
    scfg.experts_per_layer = slots;
    scfg.staging_slots = 16u;
    scfg.q8_projections = true;
    scfg.capture_state_digest = (is_parity || is_cap_loss);

    k3_chat_session *session = NULL;
    k3_engine_stats estats;
    if (!k3_chat_session_create(&session, &scfg, &estats, err, sizeof(err))) {
        fprintf(stderr, "k3_chat_session_create failed: %s\n", err);
        return 1;
    }
    k3_engine *engine = k3_chat_session_engine(session);
    printf("[CHAT-QUAL %s] ready in %.2fs | ctx=%u slots=%u/L | r1_pf_neg=%d r1_stats_neg=%d | swap=%ldkB\n",
           mode_str, estats.startup_seconds, context, slots,
           (int)k3_engine_ep_r1_has_prefetch(engine),
           (int)k3_engine_ep_r1_has_stats(engine),
           read_proc_kb("VmSwap:"));
    fflush(stdout);

    if (!is_cap_loss) {
        if (!calib_path || !calib_path[0]) {
            fprintf(stderr, "Error: --calib <BIN> required for mode=%s\n", mode_str);
            k3_chat_session_destroy(session);
            return 2;
        }
        if (!k3_engine_rlens_load_calib(engine, calib_path, err, sizeof(err))) {
            fprintf(stderr, "load calib failed: %s\n", err);
            k3_chat_session_destroy(session);
            return 1;
        }
    }

    FILE *sf = NULL;
    if (summary_csv) {
        sf = fopen(summary_csv, "w");
        write_csv_header(sf);
    }

    bool all_ok = true;
    bool all_budget_ok = true;

    if (is_cap_loss) {
        /* Capability-loss reconnect test:
         *  - Session starts under env MOONSHINE_RLENS_PREFETCH=r0_d1 on capable follower (r1_pf=1).
         *  - Turn 1 verifies 1+1 tau=0.03 is active and issuing R1 prefetches.
         *  - Force link desync + k3_chat_session_reset -> reconnects to session 2 where
         *    follower dropped K3_TP_CAP_R1_PREFETCH (--drop-r1-prefetch-after 1).
         *  - Verify engine automatically downgraded to OFF (r1_pf_neg=0, mode=OFF, r1_qd=0).
         *  - Re-run Turn 1 on downgraded peer and verify 0 R0/R1 prefetches + bit-exact match! */
        k3_rlens_config c1;
        k3_engine_rlens_get_config(engine, &c1);
        const bool pre_ok = k3_engine_ep_r1_has_prefetch(engine) &&
                            c1.mode == K3_RLENS_R0_D1 && c1.qd == 1u && c1.r1_qd == 1u &&
                            fabsf(c1.tau_kda - 0.03f) < 1e-5f;
        printf("[CAP-LOSS STEP 1] initial peer: r1_pf_neg=%d mode=%d qd=%u r1_qd=%u tau=%.3f -> %s\n",
               (int)k3_engine_ep_r1_has_prefetch(engine), (int)c1.mode, c1.qd, c1.r1_qd, c1.tau_kda,
               pre_ok ? "PASS" : "FAIL");
        if (!pre_ok) all_ok = false;

        const chat_scenario *sc = &kScenarios[0];
        k3_chat_message msgs1[2];
        memset(msgs1, 0, sizeof(msgs1));
        msgs1[0].role = K3_CHAT_ROLE_SYSTEM; msgs1[0].content = sc->sys;
        msgs1[1].role = K3_CHAT_ROLE_USER;   msgs1[1].content = sc->u1;

        turn_record rec_cap, rec_deg;
        if (!k3_chat_session_reset(session, true, err, sizeof(err)) ||
            !run_chat_turn(session, "env_capable_1+1", true, 1u, msgs1, 2u, false,
                           sc->t1_thinking, sc->t1_effort, 128u, true, &rec_cap, err, sizeof(err))) {
            fprintf(stderr, "cap_loss Turn 1 failed: %s\n", err);
            k3_chat_session_destroy(session);
            return 1;
        }
        const bool step1_pf_ok = (rec_cap.stats.r1_pf_negotiated == 1u &&
                                  rec_cap.stats.r0_pf_submitted > 0u &&
                                  rec_cap.stats.r1_pf_submitted > 0u &&
                                  rec_cap.stats.r1_flw_pf_submitted == rec_cap.stats.r1_pf_submitted);
        printf("[CAP-LOSS STEP 2] capable turn: finish=%s gen=%u r0pf=%llu/%llu r1pf=%llu/%llu[flw=%llu/%llu] swap=%ldkB -> %s\n",
               finish_reason_str(rec_cap.finish_reason), rec_cap.generated_tokens,
               (unsigned long long)rec_cap.stats.r0_pf_matched, (unsigned long long)rec_cap.stats.r0_pf_submitted,
               (unsigned long long)rec_cap.stats.r1_pf_matched, (unsigned long long)rec_cap.stats.r1_pf_submitted,
               (unsigned long long)rec_cap.stats.r1_flw_pf_matched, (unsigned long long)rec_cap.stats.r1_flw_pf_submitted,
               rec_cap.vmswap_kb, step1_pf_ok ? "PASS" : "FAIL");
        if (!step1_pf_ok) all_ok = false;

        /* Trigger link desync & reconnect to degraded follower (session 2 drops R1_PREFETCH). */
        k3_engine_ep_force_desync_for_test(engine);
        if (!k3_chat_session_reset(session, true, err, sizeof(err))) {
            fprintf(stderr, "cap_loss reconnect reset failed: %s\n", err);
            turn_record_free(&rec_cap);
            k3_chat_session_destroy(session);
            return 1;
        }
        k3_rlens_config c2;
        k3_engine_rlens_get_config(engine, &c2);
        const bool deg_cfg_ok = !k3_engine_ep_r1_has_prefetch(engine) &&
                                c2.mode == K3_RLENS_OFF && c2.r1_qd == 0u;
        printf("[CAP-LOSS STEP 3] after reconnect: r1_pf_neg=%d mode=%d qd=%u r1_qd=%u -> %s\n",
               (int)k3_engine_ep_r1_has_prefetch(engine), (int)c2.mode, c2.qd, c2.r1_qd,
               deg_cfg_ok ? "PASS" : "FAIL");
        if (!deg_cfg_ok) all_ok = false;

        if (!run_chat_turn(session, "env_downgraded_OFF", false, 1u, msgs1, 2u, false,
                           sc->t1_thinking, sc->t1_effort, 128u, true, &rec_deg, err, sizeof(err))) {
            fprintf(stderr, "cap_loss downgraded turn failed: %s\n", err);
            turn_record_free(&rec_cap);
            k3_chat_session_destroy(session);
            return 1;
        }
        const bool deg_zero_pf = (rec_deg.stats.r1_pf_negotiated == 0u &&
                                  rec_deg.stats.r0_pf_submitted == 0u &&
                                  rec_deg.stats.r1_pf_submitted == 0u &&
                                  rec_deg.stats.r1_flw_pf_submitted == 0u);
        eval_out ev_deg, ev_cap;
        evaluate_pair(&rec_deg, &rec_deg, false, budget_cap, &ev_deg);
        evaluate_pair(&rec_deg, &rec_cap, false, budget_cap, &ev_cap);
        /* Verify exact state5 + retained token + text match across capability loss! */
        const bool exact_s5 = rec_cap.digest_valid && rec_deg.digest_valid &&
                              rec_cap.digest.kda_state_hash == rec_deg.digest.kda_state_hash &&
                              rec_cap.digest.kda_conv_hash == rec_deg.digest.kda_conv_hash &&
                              rec_cap.digest.mla_cache_hash == rec_deg.digest.mla_cache_hash &&
                              rec_cap.digest.dsa_index_cache_hash == rec_deg.digest.dsa_index_cache_hash &&
                              rec_cap.digest.attn_res_hash == rec_deg.digest.attn_res_hash;
        const bool step4_ok = deg_zero_pf && ev_cap.parity_ok && exact_s5 &&
                              ev_deg.telemetry_ok && ev_cap.telemetry_ok &&
                              rec_deg.vmswap_kb == 0 && rec_cap.vmswap_kb == 0;
        printf("[CAP-LOSS STEP 4] downgraded turn: finish=%s gen=%u r0pf=%llu r1pf=%llu parity=%s state5=%s telem=%s amp_cap_vs_deg=%.4fx swap=%ldkB -> %s\n",
               finish_reason_str(rec_deg.finish_reason), rec_deg.generated_tokens,
               (unsigned long long)rec_deg.stats.r0_pf_submitted,
               (unsigned long long)rec_deg.stats.r1_pf_submitted,
               ev_cap.parity_ok ? "OK" : "DIFF", exact_s5 ? "OK" : "DIFF",
               (ev_deg.telemetry_ok && ev_cap.telemetry_ok) ? "OK" : "FAIL",
               ev_cap.amp_vs_off, rec_deg.vmswap_kb, step4_ok ? "PASS" : "FAIL");
        if (!step4_ok) all_ok = false;
        write_csv_row(sf, mode_str, build_tag, "cap_loss_reconnect", 0, &rec_cap, &ev_cap);
        write_csv_row(sf, mode_str, build_tag, "cap_loss_reconnect", 1, &rec_deg, &ev_deg);
        turn_record_free(&rec_cap);
        turn_record_free(&rec_deg);
    } else {
        /* Paired 3-scenario x 2-turn chat qualification (alternating arm order per scenario). */
        for (int si = 0; si < 3; si++) {
            const chat_scenario *sc = &kScenarios[si];
            const int order[2] = { (si % 2 == 0) ? 0 : 1, (si % 2 == 0) ? 1 : 0 };
            printf("\n==================== CHAT SCENARIO [%d/3: %s] (mode=%s, ord=[%s -> %s]) ====================\n",
                   si + 1, sc->name, mode_str,
                   order[0] == 0 ? "OFF" : "1+1_tau0.03",
                   order[1] == 0 ? "OFF" : "1+1_tau0.03");
            fflush(stdout);

            turn_record t1[2], t2[2];
            int arm_ord[2] = {0, 0};
            memset(t1, 0, sizeof(t1));
            memset(t2, 0, sizeof(t2));

            for (int oi = 0; oi < 2; oi++) {
                const int ai = order[oi];
                arm_ord[ai] = oi;
                const bool is_split = (ai == 1);
                const char *aname = is_split ? "1+1_tau0.03" : "OFF";

                if (!k3_chat_session_reset(session, true, err, sizeof(err)) ||
                    !configure_arm(engine, is_split, is_parity, err, sizeof(err))) {
                    fprintf(stderr, "arm %s setup failed: %s\n", aname, err);
                    return 1;
                }

                k3_chat_message m1[2];
                memset(m1, 0, sizeof(m1));
                m1[0].role = K3_CHAT_ROLE_SYSTEM; m1[0].content = sc->sys;
                m1[1].role = K3_CHAT_ROLE_USER;   m1[1].content = sc->u1;

                if (!run_chat_turn(session, aname, is_split, 1u, m1, 2u, false,
                                   sc->t1_thinking, sc->t1_effort, sc->t1_max_tokens,
                                   is_parity, &t1[ai], err, sizeof(err))) {
                    fprintf(stderr, "%s T1 failed: %s\n", aname, err);
                    return 1;
                }
                printf("  [T1] %-12s (ord=%d) | fin=%-14s trail=%u gen=%4u ret=%4zu canon=%d | "
                       "reas=%4zuB resp=%4zuB(empty=%d) | ttft=%5.2fs ttfv=%6.2fs dec=%6.2fs tot=%6.2fs (%.3f t/s) | swap=%ldkB\n",
                       aname, oi, finish_reason_str(t1[ai].finish_reason), t1[ai].forced_trailer_tokens,
                       t1[ai].generated_tokens, t1[ai].retained_count, (int)t1[ai].canonical_prefix_ok,
                       t1[ai].reasoning_bytes, t1[ai].response_bytes, (int)t1[ai].response_empty,
                       t1[ai].prompt_s, t1[ai].ttfv_s, t1[ai].decode_s, t1[ai].total_s,
                       t1[ai].decode_tps, t1[ai].vmswap_kb);
                fflush(stdout);

                /* Turn 2 via real k3_chat_session API with reuse_prefix=true! */
                k3_chat_message m2[4];
                memset(m2, 0, sizeof(m2));
                m2[0].role = K3_CHAT_ROLE_SYSTEM;    m2[0].content = sc->sys;
                m2[1].role = K3_CHAT_ROLE_USER;      m2[1].content = sc->u1;
                m2[2].role = K3_CHAT_ROLE_ASSISTANT; m2[2].reasoning_content = t1[ai].reasoning_str;
                                                     m2[2].content = t1[ai].response_str;
                m2[3].role = K3_CHAT_ROLE_USER;      m2[3].content = sc->u2;

                if (!run_chat_turn(session, aname, is_split, 2u, m2, 4u, true,
                                   sc->t2_thinking, sc->t2_effort, sc->t2_max_tokens,
                                   is_parity, &t2[ai], err, sizeof(err))) {
                    fprintf(stderr, "%s T2 failed: %s\n", aname, err);
                    return 1;
                }
                printf("  [T2] %-12s (ord=%d) | fin=%-14s trail=%u gen=%4u reused=%u/%u(decl=%d) canon=%d | "
                       "reas=%4zuB resp=%4zuB(empty=%d) | ttft=%5.2fs ttfv=%6.2fs dec=%6.2fs tot=%6.2fs (%.3f t/s) | swap=%ldkB\n",
                       aname, oi, finish_reason_str(t2[ai].finish_reason), t2[ai].forced_trailer_tokens,
                       t2[ai].generated_tokens, t2[ai].prompt_reused_tokens, t2[ai].prompt_reuse_retained,
                       (int)t2[ai].prompt_reuse_declined, (int)t2[ai].canonical_prefix_ok,
                       t2[ai].reasoning_bytes, t2[ai].response_bytes, (int)t2[ai].response_empty,
                       t2[ai].prompt_s, t2[ai].ttfv_s, t2[ai].decode_s, t2[ai].total_s,
                       t2[ai].decode_tps, t2[ai].vmswap_kb);
                fflush(stdout);
            }

            /* Evaluate Turn 1 & Turn 2 */
            for (int ti = 0; ti < 2; ti++) {
                const turn_record *ref = (ti == 0) ? &t1[0] : &t2[0];
                const turn_record *spl = (ti == 0) ? &t1[1] : &t2[1];
                eval_out ev_ref, ev_spl;
                evaluate_pair(ref, ref, is_parity, budget_cap, &ev_ref);
                evaluate_pair(ref, spl, is_parity, budget_cap, &ev_spl);
                const bool t_ok = ev_ref.telemetry_ok && ev_spl.parity_ok && ev_spl.telemetry_ok &&
                                  ref->canonical_prefix_ok && spl->canonical_prefix_ok &&
                                  ref->vmswap_kb == 0 && spl->vmswap_kb == 0;
                if (!t_ok) all_ok = false;
                if (!ev_spl.budget_ok) all_budget_ok = false;
                const double dec_gain = spl->decode_s > 0.0 ? ((ref->decode_s / spl->decode_s) - 1.0) * 100.0 : 0.0;
                const double tot_gain = spl->total_s > 0.0 ? ((ref->total_s / spl->total_s) - 1.0) * 100.0 : 0.0;
                printf("  -> [COMPARE %s T%d] parity=%s telem=%s budget=%s(%.4fx r0=%.4fx r1=%.4fx) | "
                       "dec_gain=%+6.2f%% (%+.2fs) tot_gain=%+6.2f%% (%+.2fs) ttfv_delta=%+.2fs | r1_drift=%" PRId64 "B\n",
                       sc->name, ti + 1,
                       ev_spl.parity_ok ? "OK" : "FAIL",
                       (ev_ref.telemetry_ok && ev_spl.telemetry_ok) ? "OK" : "FAIL",
                       ev_spl.budget_ok ? "OK" : "OVER",
                       ev_spl.amp_vs_off, ev_spl.r0_amp, ev_spl.r1_amp,
                       dec_gain, ref->decode_s - spl->decode_s,
                       tot_gain, ref->total_s - spl->total_s,
                       (ref->ttfv_s >= 0.0 && spl->ttfv_s >= 0.0) ? (spl->ttfv_s - ref->ttfv_s) : 0.0,
                       ev_spl.r1_drift);
                fflush(stdout);
                write_csv_row(sf, mode_str, build_tag, sc->name, arm_ord[0], ref, &ev_ref);
                write_csv_row(sf, mode_str, build_tag, sc->name, arm_ord[1], spl, &ev_spl);
            }
            for (int ai = 0; ai < 2; ai++) {
                turn_record_free(&t1[ai]);
                turn_record_free(&t2[ai]);
            }
        }
    }

    if (sf) {
        fclose(sf);
        printf("[SUMMARY CSV] wrote %s\n", summary_csv);
    }
    printf("\n==================== CHAT-QUAL [%s]: parity_telem=%s budget=%s ====================\n",
           mode_str, all_ok ? "ALL PASS" : "FAIL", all_budget_ok ? "ALL <=CAP" : "OVER CAP");
    k3_chat_session_destroy(session);
    if (!all_ok) return 3;
    if (!all_budget_ok) return 4;
    return 0;
}

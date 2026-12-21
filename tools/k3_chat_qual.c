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

static const char *rlens_mode_str(k3_rlens_mode mode) {
    switch (mode) {
        case K3_RLENS_OFF:      return "off";
        case K3_RLENS_CALIB_R0: return "calib_r0";
        case K3_RLENS_B1A_D05:  return "b1a_d05";
        case K3_RLENS_R0_D05:   return "r0_d05";
        case K3_RLENS_R0_D1:    return "r0_d1";
        case K3_RLENS_B1B_D1:   return "b1b_d1";
        default:                return "unknown";
    }
}

typedef enum {
    ARM_OFF        = 0,
    ARM_1P1_R0     = 1,
    ARM_1P1_R1     = 2,
} qual_arm_kind;

static const char *arm_kind_name(qual_arm_kind k) {
    switch (k) {
        case ARM_OFF:    return "OFF";
        case ARM_1P1_R0: return "1+1_tau0.03_r0first";
        case ARM_1P1_R1: return "1+1_tau0.03_r1first";
        default:         return "unknown";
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
    bool        expect_t2_length_limit;
} chat_scenario;

static const chat_scenario kShortScenarios[3] = {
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
        .expect_t2_length_limit = false,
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
        .expect_t2_length_limit = false,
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
        .expect_t2_length_limit = false,
    },
};

typedef struct {
    const char *name;
    const char *doc_file;
    uint32_t    target_prompt_tokens;
    bool        thinking;
    const char *effort;
    uint32_t    t1_max_tokens;
    uint32_t    t2_max_tokens;
    int         order[3]; /* All 6 permutations of {0=OFF, 1=R0first, 2=R1first} */
} long_chat_spec;

static const long_chat_spec kLongSpecs[6] = {
    { "s0_4k_nothink_arch",    "doc0_4k_arch.txt",    4096u, false, NULL,  384u,  384u, { 0, 1, 2 } },
    { "s1_4k_think_ergo",      "doc1_4k_ergo.txt",    4096u, true,  "low", 1536u, 1536u, { 1, 2, 0 } },
    { "s2_4k_nothink_flash",   "doc2_4k_flash.txt",   4096u, false, NULL,  384u,  384u, { 2, 0, 1 } },
    { "s3_8k_nothink_mimo",    "doc3_8k_mimo.txt",    8192u, false, NULL,  384u,  384u, { 0, 2, 1 } },
    { "s4_8k_think_readme",    "doc4_8k_readme.txt",  8192u, true,  "low", 1536u, 1536u, { 2, 1, 0 } },
    { "s5_8k_think_qualdocs",  "doc5_8k_qual.txt",    8192u, true,  "low", 1536u, 1536u, { 1, 0, 2 } },
};

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

/* Binary-search UTF-8 document slice length so rendered chat prompt hits target_tokens. */
static char *fit_doc_prompt(const k3_tokenizer *tok,
                            const char *sys,
                            const char *doc_text,
                            size_t doc_len,
                            const char *tail_prompt,
                            bool thinking,
                            const char *effort,
                            uint32_t target_tokens,
                            uint32_t *out_actual_tokens,
                            char *err,
                            size_t err_sz) {
    const size_t tail_len = strlen(tail_prompt);
    char *buf = (char *)malloc(doc_len + tail_len + 64u);
    if (!buf) { snprintf(err, err_sz, "OOM"); return NULL; }

    k3_chat_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.add_generation_prompt = true;
    opt.thinking = thinking;
    opt.thinking_effort = effort;

    size_t lo = 0u, hi = doc_len;
    size_t best_len = 0u;
    uint32_t best_cnt = 0u;
    for (int it = 0; it < 22 && lo <= hi; ++it) {
        size_t mid = lo + (hi - lo) / 2u;
        while (mid > lo && ((unsigned char)doc_text[mid] & 0xc0u) == 0x80u) {
            mid--;
        }
        memcpy(buf, doc_text, mid);
        memcpy(buf + mid, "\n\n", 2u);
        memcpy(buf + mid + 2u, tail_prompt, tail_len + 1u);

        k3_chat_message msgs[2];
        memset(msgs, 0, sizeof(msgs));
        msgs[0].role = K3_CHAT_ROLE_SYSTEM; msgs[0].content = sys;
        msgs[1].role = K3_CHAT_ROLE_USER;   msgs[1].content = buf;

        k3_token_buffer tmp = {0};
        if (!k3_tokenizer_encode_chat((k3_tokenizer *)tok, msgs, 2u, &opt, &tmp, err, err_sz)) {
            free(buf);
            return NULL;
        }
        const uint32_t cnt = (uint32_t)tmp.count;
        k3_token_buffer_free(&tmp);
        if (cnt <= target_tokens) {
            best_len = mid;
            best_cnt = cnt;
            if (cnt == target_tokens) break;
            lo = mid + 1u;
        } else {
            if (mid == 0u) break;
            hi = mid - 1u;
        }
    }
    memcpy(buf, doc_text, best_len);
    memcpy(buf + best_len, "\n\n", 2u);
    memcpy(buf + best_len + 2u, tail_prompt, tail_len + 1u);
    if (out_actual_tokens) *out_actual_tokens = best_cnt;
    return buf;
}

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
    qual_arm_kind          arm_kind;
    uint32_t               turn;
    bool                   thinking;
    const char            *effort;
    uint32_t               max_tokens;
    bool                   expect_length_limit;
    size_t                 expected_reuse_tokens; /* T1 retained_count for T2, 0 for T1 */
    k3_rlens_config        eff_cfg;
    char                   env_mode_saved[32];
    k3_chat_finish_reason  finish_reason;
    uint32_t               forced_trailer_tokens;
    uint32_t               prompt_tokens;
    uint32_t               prompt_evaluated_tokens;
    uint32_t               prompt_reused_tokens;
    uint32_t               prompt_reuse_retained;
    uint32_t               prompt_reuse_matched;
    bool                   prompt_reuse_declined;
    bool                   canonical_prefix_ok;
    bool                   behavior_ok;
    bool                   reuse_ok;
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
    const bool exact_canon = (canon.count == retained_count &&
                              memcmp(canon.data, retained, retained_count * sizeof(uint32_t)) == 0);
    bool trailer_ok = (retained_count > 0u && retained[retained_count - 1u] == K3_TOKEN_END_OF_MSG);
    if (fr == K3_CHAT_FINISH_LENGTH) {
        trailer_ok = trailer_ok && (forced_trailer_tokens > 0u);
    }
    k3_token_buffer_free(&canon);
    return exact_canon && trailer_ok;
}

static bool run_chat_turn(k3_chat_session *session,
                          const char *arm_name,
                          qual_arm_kind arm_kind,
                          uint32_t turn_idx,
                          const k3_chat_message *msgs,
                          size_t n_msgs,
                          bool reuse_prefix,
                          size_t expected_reuse_tokens,
                          bool thinking,
                          const char *effort,
                          uint32_t max_tokens,
                          bool expect_length_limit,
                          bool capture_digest,
                          turn_record *rec,
                          char *err,
                          size_t err_sz) {
    memset(rec, 0, sizeof(*rec));
    snprintf(rec->arm_name, sizeof(rec->arm_name), "%s", arm_name);
    rec->arm_kind = arm_kind;
    rec->turn = turn_idx;
    rec->thinking = thinking;
    rec->effort = effort ? effort : "";
    rec->max_tokens = max_tokens;
    rec->expect_length_limit = expect_length_limit;
    rec->expected_reuse_tokens = expected_reuse_tokens;

    k3_engine *engine = k3_chat_session_engine(session);
    k3_engine_rlens_get_config(engine, &rec->eff_cfg);
    snprintf(rec->env_mode_saved, sizeof(rec->env_mode_saved), "%s",
             k3_engine_rlens_get_env_mode(engine));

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

    /* Enforce requested turn behavior (natural stop + visible text vs deliberate truncation). */
    if (expect_length_limit) {
        rec->behavior_ok = (tr.finish_reason == K3_CHAT_FINISH_LENGTH &&
                            tr.forced_trailer_tokens > 0u);
    } else {
        rec->behavior_ok = (tr.finish_reason == K3_CHAT_FINISH_END_OF_MESSAGE &&
                            tr.forced_trailer_tokens == 0u &&
                            tr.response.size > 0u &&
                            cb.seen_visible &&
                            rec->ttfv_s >= 0.0);
    }

    /* Enforce exact prefix reuse on Turn 2 (and accounting invariant on all turns). */
    if (reuse_prefix && expected_reuse_tokens > 0u) {
        rec->reuse_ok = (!tr.prompt_reuse_declined &&
                         (size_t)tr.prompt_reused_tokens == expected_reuse_tokens &&
                         tr.prompt_evaluated_tokens + tr.prompt_reused_tokens == tr.prompt_tokens);
    } else {
        rec->reuse_ok = (tr.prompt_evaluated_tokens + tr.prompt_reused_tokens == tr.prompt_tokens);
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
    bool    parity_ok;
    bool    telemetry_ok;
    bool    budget_ok;
    bool    state5_checked;
    bool    step_hash_checked;
    int     state5_ok;  /* 1=pass, 0=fail, -1=skipped */
    int     r_id_ok;    /* 1=pass, 0=fail, -1=skipped */
    int     w_ok;       /* 1=pass, 0=fail, -1=skipped */
    int     l_ok;       /* 1=pass, 0=fail, -1=skipped */
    int64_t r1_drift;
    double  amp_self;
    double  amp_vs_off;
    double  r0_amp;
    double  r1_amp;
} eval_out;

static void evaluate_pair(const turn_record *ref,
                          const turn_record *cand,
                          bool check_state5,
                          bool check_step_hashes,
                          double budget_cap,
                          eval_out *out) {
    memset(out, 0, sizeof(*out));
    out->state5_checked = check_state5;
    out->step_hash_checked = check_step_hashes;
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
    if (check_state5) {
        out->state5_ok = (ref->digest_valid && cand->digest_valid &&
                          ref->digest.kda_state_hash == cand->digest.kda_state_hash &&
                          ref->digest.kda_conv_hash == cand->digest.kda_conv_hash &&
                          ref->digest.mla_cache_hash == cand->digest.mla_cache_hash &&
                          ref->digest.dsa_index_cache_hash == cand->digest.dsa_index_cache_hash &&
                          ref->digest.attn_res_hash == cand->digest.attn_res_hash) ? 1 : 0;
    } else {
        out->state5_ok = -1;
    }
    const uint32_t expected_steps = cand->generated_tokens + cand->forced_trailer_tokens;
    if (check_step_hashes) {
        out->r_id_ok = (ref->stats.route_ids_fnv64 == cand->stats.route_ids_fnv64) ? 1 : 0;
        out->w_ok = (ref->stats.weight_fnv64 == cand->stats.weight_fnv64) ? 1 : 0;
        out->l_ok = (ref->stats.logit_hash_count == expected_steps &&
                     cand->stats.logit_hash_count == expected_steps &&
                     ref->stats.logit_fnv64 == cand->stats.logit_fnv64) ? 1 : 0;
    } else {
        out->r_id_ok = -1;
        out->w_ok = -1;
        out->l_ok = -1;
    }
    out->parity_ok = tok_eq &&
                     (!check_state5 || out->state5_ok == 1) &&
                     (!check_step_hashes || (out->r_id_ok == 1 && out->w_ok == 1 && out->l_ok == 1));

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
        if (cand->arm_kind == ARM_OFF) {
            if (cs->r0_pf_submitted != 0u || cs->r1_pf_submitted != 0u ||
                cs->r1_flw_pf_submitted != 0u) {
                telem = false;
            }
        } else if (expected_steps >= 8u) {
            /* Split arms MUST show live prefetch activity on BOTH Rank 0 and Rank 1. */
            if (cs->r1_pf_negotiated != 1u ||
                cs->r0_pf_submitted == 0u ||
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
        "eff_mode,eff_qd,eff_r1_qd,eff_tau_kda,eff_tau_dsa,eff_r1_first,env_mode_saved,"
        "finish_reason,forced_trailer_tokens,prompt_tokens,prompt_eval_tokens,"
        "prompt_reused_tokens,expected_reuse_tokens,prompt_reuse_declined,"
        "behavior_ok,reuse_ok,canonical_prefix_ok,generated_tokens,reasoning_bytes,response_bytes,response_empty,"
        "visible_chunks,retained_tokens,retained_fnv64,reasoning_fnv64,response_fnv64,"
        "prompt_s,decode_s,total_s,ttfv_s,response_phase_s,decode_tps,response_chunk_tps,"
        "parity_ok,telemetry_ok,budget_ok,r1_drift_bytes,state5_checked,step_hash_checked,"
        "state5_ok,r_id_ok,w_ok,l_ok,l_cnt,"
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
        "%s,%u,%u,%.3f,%.3f,%d,%s,"
        "%s,%u,%u,%u,"
        "%u,%zu,%d,"
        "%d,%d,%d,%u,%zu,%zu,%d,"
        "%u,%zu,%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ","
        "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
        "%d,%d,%d,%" PRId64 ",%d,%d,"
        "%d,%d,%d,%d,%llu,"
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
        rlens_mode_str(r->eff_cfg.mode), r->eff_cfg.qd, r->eff_cfg.r1_qd,
        r->eff_cfg.tau_kda, r->eff_cfg.tau_dsa, (int)r->eff_cfg.r1_first, r->env_mode_saved,
        finish_reason_str(r->finish_reason), r->forced_trailer_tokens,
        r->prompt_tokens, r->prompt_evaluated_tokens,
        r->prompt_reused_tokens, r->expected_reuse_tokens, (int)r->prompt_reuse_declined,
        (int)r->behavior_ok, (int)r->reuse_ok, (int)r->canonical_prefix_ok,
        r->generated_tokens, r->reasoning_bytes, r->response_bytes, (int)r->response_empty,
        r->visible_chunks, r->retained_count, r->retained_fnv64,
        r->reasoning_fnv64, r->response_fnv64,
        r->prompt_s, r->decode_s, r->total_s, r->ttfv_s, r->response_phase_s,
        r->decode_tps, r->response_chunk_tps,
        (int)ev->parity_ok, (int)ev->telemetry_ok, (int)ev->budget_ok, ev->r1_drift,
        (int)ev->state5_checked, (int)ev->step_hash_checked,
        ev->state5_ok, ev->r_id_ok, ev->w_ok, ev->l_ok,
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

static bool configure_arm(k3_engine *engine, qual_arm_kind kind, bool parity_hash,
                          char *err, size_t err_sz) {
    k3_rlens_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.skip_attnres_boundary = true;
    cfg.d05_boundary_tau = 100.0f;
    cfg.fire_at_inflight = 1u;
    cfg.parity_hash = parity_hash;
    if (kind == ARM_OFF) {
        cfg.mode = K3_RLENS_OFF;
        cfg.qd = 1u;
        cfg.r1_qd = 0u;
    } else {
        cfg.mode = K3_RLENS_R0_D1;
        cfg.qd = 1u;
        cfg.r1_qd = 1u;
        cfg.tau_kda = 0.03f;
        cfg.tau_dsa = 0.03f;
        cfg.r1_first = (kind == ARM_1P1_R1);
    }
    return k3_engine_rlens_configure(engine, &cfg, err, err_sz);
}

int main(int argc, char **argv) {
    const char *model_root = getenv("MOONSHINE_MODEL");
    const char *calib_path = NULL;
    const char *mode_str = "parity"; /* parity | timing | cap_loss | long_chat */
    const char *doc_dir = NULL;
    const char *sessions_arg = NULL;
    const char *summary_csv = NULL;
    const char *build_tag = "local";
    uint16_t slots = 64u;
    uint32_t context = 10240u;
    double budget_cap = 1.02;
    bool no_parity_hash = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_root = argv[++i];
        else if (strcmp(argv[i], "--calib") == 0 && i + 1 < argc) calib_path = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode_str = argv[++i];
        else if (strcmp(argv[i], "--doc-dir") == 0 && i + 1 < argc) doc_dir = argv[++i];
        else if (strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) sessions_arg = argv[++i];
        else if (strcmp(argv[i], "--summary-csv") == 0 && i + 1 < argc) summary_csv = argv[++i];
        else if (strcmp(argv[i], "--build-tag") == 0 && i + 1 < argc) build_tag = argv[++i];
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) context = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--budget-cap") == 0 && i + 1 < argc) budget_cap = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--no-parity-hash") == 0) no_parity_hash = true;
        else {
            fprintf(stderr, "Usage: %s --model DIR [--calib BIN] [--mode parity|timing|cap_loss|long_chat] "
                            "[--doc-dir DIR] [--sessions 0,1,...] [--no-parity-hash] "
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
    const bool is_long_chat = (strcmp(mode_str, "long_chat") == 0);
    if (!is_parity && !is_timing && !is_cap_loss && !is_long_chat) {
        fprintf(stderr, "Unknown --mode '%s'\n", mode_str);
        return 2;
    }

    const bool check_state5 = is_parity || is_cap_loss || (is_long_chat && !no_parity_hash);
    const bool check_step_hashes = is_parity || (is_long_chat && !no_parity_hash);

    char err[512] = {0};
    k3_chat_session_config scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.model_root = model_root;
    scfg.context = context;
    scfg.experts_per_layer = slots;
    scfg.staging_slots = 16u;
    scfg.q8_projections = true;
    scfg.capture_state_digest = check_state5;

    k3_chat_session *session = NULL;
    k3_engine_stats estats;
    if (!k3_chat_session_create(&session, &scfg, &estats, err, sizeof(err))) {
        fprintf(stderr, "k3_chat_session_create failed: %s\n", err);
        return 1;
    }
    k3_engine *engine = k3_chat_session_engine(session);
    printf("[CHAT-QUAL %s] ready in %.2fs | ctx=%u slots=%u/L | r1_pf_neg=%d r1_stats_neg=%d | env_mode='%s' | swap=%ldkB\n",
           mode_str, estats.startup_seconds, context, slots,
           (int)k3_engine_ep_r1_has_prefetch(engine),
           (int)k3_engine_ep_r1_has_stats(engine),
           k3_engine_rlens_get_env_mode(engine),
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
        /* 4-phase live reconnect cycle: capable -> incapable -> capable -> incapable
         * (follower started with --r1-prefetch-pattern 1010).
         * Unset MOONSHINE_RLENS_PREFETCH right after startup so restoration on
         * phase 2 cryptographically proves env_mode_str survived self-copy fix! */
        unsetenv("MOONSHINE_RLENS_PREFETCH");
        const chat_scenario *sc = &kShortScenarios[0];
        k3_chat_message msgs1[2];
        memset(msgs1, 0, sizeof(msgs1));
        msgs1[0].role = K3_CHAT_ROLE_SYSTEM; msgs1[0].content = sc->sys;
        msgs1[1].role = K3_CHAT_ROLE_USER;   msgs1[1].content = sc->u1;

        const bool expect_cap[4] = { true, false, true, false };
        const char *phase_names[4] = {
            "p0_capable_1+1", "p1_incapable_OFF", "p2_restored_1+1", "p3_incapable_OFF"
        };
        turn_record recs[4];
        memset(recs, 0, sizeof(recs));

        for (int ph = 0; ph < 4; ph++) {
            if (ph > 0) {
                k3_engine_ep_force_desync_for_test(engine);
            }
            if (!k3_chat_session_reset(session, true, err, sizeof(err))) {
                fprintf(stderr, "cap_loss phase %d reset failed: %s\n", ph, err);
                for (int k = 0; k < ph; k++) turn_record_free(&recs[k]);
                k3_chat_session_destroy(session);
                return 1;
            }
            k3_rlens_config c;
            k3_engine_rlens_get_config(engine, &c);
            const char *saved = k3_engine_rlens_get_env_mode(engine);
            const bool neg = k3_engine_ep_r1_has_prefetch(engine);
            const bool saved_ok = (strcmp(saved, "r0_d1") == 0);
            const bool cfg_ok = expect_cap[ph]
                ? (neg && c.mode == K3_RLENS_R0_D1 && c.qd == 1u && c.r1_qd == 1u &&
                   fabsf(c.tau_kda - 0.03f) < 1e-5f)
                : (!neg && c.mode == K3_RLENS_OFF && c.r1_qd == 0u);
            printf("[CAP-LOSS PHASE %d/4: %s] neg=%d saved='%s' mode=%s qd=%u r1_qd=%u tau=%.3f -> %s\n",
                   ph + 1, phase_names[ph], (int)neg, saved, rlens_mode_str(c.mode),
                   c.qd, c.r1_qd, c.tau_kda, (saved_ok && cfg_ok) ? "PASS" : "FAIL");
            fflush(stdout);
            if (!saved_ok || !cfg_ok) all_ok = false;

            if (!run_chat_turn(session, phase_names[ph],
                               expect_cap[ph] ? ARM_1P1_R0 : ARM_OFF,
                               (uint32_t)(ph + 1), msgs1, 2u, false, 0u,
                               sc->t1_thinking, sc->t1_effort, 256u, false, true,
                               &recs[ph], err, sizeof(err))) {
                fprintf(stderr, "cap_loss phase %d turn failed: %s\n", ph, err);
                for (int k = 0; k <= ph; k++) turn_record_free(&recs[k]);
                k3_chat_session_destroy(session);
                return 1;
            }
            printf("  -> fin=%s gen=%u resp=%zuB canon=%d beh=%d r0pf=%llu/%llu r1pf=%llu/%llu[flw=%llu/%llu] swap=%ldkB\n",
                   finish_reason_str(recs[ph].finish_reason), recs[ph].generated_tokens,
                   recs[ph].response_bytes, (int)recs[ph].canonical_prefix_ok, (int)recs[ph].behavior_ok,
                   (unsigned long long)recs[ph].stats.r0_pf_matched,
                   (unsigned long long)recs[ph].stats.r0_pf_submitted,
                   (unsigned long long)recs[ph].stats.r1_pf_matched,
                   (unsigned long long)recs[ph].stats.r1_pf_submitted,
                   (unsigned long long)recs[ph].stats.r1_flw_pf_matched,
                   (unsigned long long)recs[ph].stats.r1_flw_pf_submitted,
                   recs[ph].vmswap_kb);
            fflush(stdout);
        }

        /* Compare all 4 phases against phase 1 (incapable OFF reference). */
        const turn_record *ref = &recs[1];
        for (int ph = 0; ph < 4; ph++) {
            eval_out ev;
            evaluate_pair(ref, &recs[ph], true, false, budget_cap, &ev);
            const bool ph_ok = ev.parity_ok && ev.telemetry_ok &&
                               recs[ph].behavior_ok && recs[ph].reuse_ok &&
                               recs[ph].canonical_prefix_ok && recs[ph].vmswap_kb == 0;
            if (!ph_ok) all_ok = false;
            if (!ev.budget_ok) all_budget_ok = false;
            printf("  [VERIFY %s vs %s] parity=%s state5=%d telem=%s budget=%s(%.4fx) beh=%d canon=%d drift=%" PRId64 "B\n",
                   phase_names[ph], phase_names[1],
                   ev.parity_ok ? "OK" : "FAIL", ev.state5_ok,
                   ev.telemetry_ok ? "OK" : "FAIL",
                   ev.budget_ok ? "OK" : "OVER", ev.amp_vs_off,
                   (int)recs[ph].behavior_ok, (int)recs[ph].canonical_prefix_ok, ev.r1_drift);
            write_csv_row(sf, mode_str, build_tag, "cap_loss_4phase", ph, &recs[ph], &ev);
        }
        for (int ph = 0; ph < 4; ph++) turn_record_free(&recs[ph]);
    } else if (is_long_chat) {
        if (!doc_dir || !doc_dir[0]) {
            fprintf(stderr, "Error: --mode long_chat requires --doc-dir <DIR>\n");
            k3_chat_session_destroy(session);
            return 2;
        }
        bool run_sess[6] = { true, true, true, true, true, true };
        if (sessions_arg && sessions_arg[0]) {
            for (int i = 0; i < 6; i++) run_sess[i] = false;
            char *sc = strdup(sessions_arg);
            char *sp = NULL;
            for (char *p = strtok_r(sc, ",", &sp); p; p = strtok_r(NULL, ",", &sp)) {
                int idx = atoi(p);
                if (idx >= 0 && idx < 6) run_sess[idx] = true;
            }
            free(sc);
        }

        static const char *kLongSys =
            "You are a concise principal systems engineer. Keep any reasoning very brief and give short, direct final answers.";
        static const char *kLongT1Tail =
            "Read the technical documentation above carefully. In at most 4 concise bullet points, "
            "summarize its main architecture, hard constraints, and key trade-offs.";
        static const char *kLongT2User =
            "In two concise sentences, identify the single highest-risk operational failure mode "
            "described or implied in the document and its primary mitigation.";

        for (int si = 0; si < 6; si++) {
            if (!run_sess[si]) continue;
            const long_chat_spec *sp = &kLongSpecs[si];
            char dpath[512];
            snprintf(dpath, sizeof(dpath), "%s/%s", doc_dir, sp->doc_file);
            size_t dlen = 0u;
            char *dtext = read_text_file(dpath, &dlen);
            if (!dtext) {
                fprintf(stderr, "cannot read %s\n", dpath);
                k3_chat_session_destroy(session);
                return 1;
            }
            uint32_t actual_pp = 0u;
            char *u1_fitted = fit_doc_prompt(k3_chat_session_tokenizer(session),
                                             kLongSys, dtext, dlen, kLongT1Tail,
                                             sp->thinking, sp->effort,
                                             sp->target_prompt_tokens, &actual_pp,
                                             err, sizeof(err));
            free(dtext);
            if (!u1_fitted) {
                fprintf(stderr, "fit_doc_prompt %s failed: %s\n", sp->name, err);
                k3_chat_session_destroy(session);
                return 1;
            }

            printf("\n==================== LONG-CHAT SESSION [%d/6: %s] (pp=%u/%u, think=%d, ord=[%s -> %s -> %s]) ====================\n",
                   si + 1, sp->name, actual_pp, sp->target_prompt_tokens, (int)sp->thinking,
                   arm_kind_name((qual_arm_kind)sp->order[0]),
                   arm_kind_name((qual_arm_kind)sp->order[1]),
                   arm_kind_name((qual_arm_kind)sp->order[2]));
            fflush(stdout);

            turn_record t1[3], t2[3];
            int arm_ord[3] = { 0, 0, 0 };
            memset(t1, 0, sizeof(t1));
            memset(t2, 0, sizeof(t2));

            for (int oi = 0; oi < 3; oi++) {
                const qual_arm_kind ak = (qual_arm_kind)sp->order[oi];
                arm_ord[ak] = oi;
                const char *aname = arm_kind_name(ak);
                if (!k3_chat_session_reset(session, true, err, sizeof(err)) ||
                    !configure_arm(engine, ak, check_step_hashes, err, sizeof(err))) {
                    fprintf(stderr, "%s arm %s setup failed: %s\n", sp->name, aname, err);
                    free(u1_fitted);
                    return 1;
                }

                k3_chat_message m1[2];
                memset(m1, 0, sizeof(m1));
                m1[0].role = K3_CHAT_ROLE_SYSTEM; m1[0].content = kLongSys;
                m1[1].role = K3_CHAT_ROLE_USER;   m1[1].content = u1_fitted;

                if (!run_chat_turn(session, aname, ak, 1u, m1, 2u, false, 0u,
                                   sp->thinking, sp->effort, sp->t1_max_tokens,
                                   false, check_state5, &t1[ak], err, sizeof(err))) {
                    fprintf(stderr, "%s %s T1 failed: %s\n", sp->name, aname, err);
                    free(u1_fitted);
                    return 1;
                }
                printf("  [T1] %-20s (ord=%d) | fin=%-14s trail=%u gen=%4u ret=%4zu canon=%d beh=%d | "
                       "reas=%4zuB resp=%4zuB | ttft=%6.2fs ttfv=%6.2fs dec=%6.2fs tot=%6.2fs (%.3f t/s) | swap=%ldkB\n",
                       aname, oi, finish_reason_str(t1[ak].finish_reason), t1[ak].forced_trailer_tokens,
                       t1[ak].generated_tokens, t1[ak].retained_count,
                       (int)t1[ak].canonical_prefix_ok, (int)t1[ak].behavior_ok,
                       t1[ak].reasoning_bytes, t1[ak].response_bytes,
                       t1[ak].prompt_s, t1[ak].ttfv_s, t1[ak].decode_s, t1[ak].total_s,
                       t1[ak].decode_tps, t1[ak].vmswap_kb);
                fflush(stdout);

                k3_chat_message m2[4];
                memset(m2, 0, sizeof(m2));
                m2[0].role = K3_CHAT_ROLE_SYSTEM;    m2[0].content = kLongSys;
                m2[1].role = K3_CHAT_ROLE_USER;      m2[1].content = u1_fitted;
                m2[2].role = K3_CHAT_ROLE_ASSISTANT; m2[2].reasoning_content = t1[ak].reasoning_str;
                                                     m2[2].content = t1[ak].response_str;
                m2[3].role = K3_CHAT_ROLE_USER;      m2[3].content = kLongT2User;

                if (!run_chat_turn(session, aname, ak, 2u, m2, 4u, true, t1[ak].retained_count,
                                   sp->thinking, sp->effort, sp->t2_max_tokens,
                                   false, check_state5, &t2[ak], err, sizeof(err))) {
                    fprintf(stderr, "%s %s T2 failed: %s\n", sp->name, aname, err);
                    free(u1_fitted);
                    return 1;
                }
                printf("  [T2] %-20s (ord=%d) | fin=%-14s trail=%u gen=%4u reused=%u/%zu(ok=%d) canon=%d beh=%d | "
                       "reas=%4zuB resp=%4zuB | ttft=%6.2fs ttfv=%6.2fs dec=%6.2fs tot=%6.2fs (%.3f t/s) | swap=%ldkB\n",
                       aname, oi, finish_reason_str(t2[ak].finish_reason), t2[ak].forced_trailer_tokens,
                       t2[ak].generated_tokens, t2[ak].prompt_reused_tokens, t1[ak].retained_count,
                       (int)t2[ak].reuse_ok, (int)t2[ak].canonical_prefix_ok, (int)t2[ak].behavior_ok,
                       t2[ak].reasoning_bytes, t2[ak].response_bytes,
                       t2[ak].prompt_s, t2[ak].ttfv_s, t2[ak].decode_s, t2[ak].total_s,
                       t2[ak].decode_tps, t2[ak].vmswap_kb);
                fflush(stdout);
            }

            for (int ti = 0; ti < 2; ti++) {
                const turn_record *ref = (ti == 0) ? &t1[ARM_OFF] : &t2[ARM_OFF];
                eval_out evs[3];
                for (int ak = 0; ak < 3; ak++) {
                    const turn_record *cand = (ti == 0) ? &t1[ak] : &t2[ak];
                    evaluate_pair(ref, cand, check_state5, check_step_hashes, budget_cap, &evs[ak]);
                    const bool ok = evs[ak].parity_ok && evs[ak].telemetry_ok &&
                                    cand->behavior_ok && cand->reuse_ok &&
                                    cand->canonical_prefix_ok && cand->vmswap_kb == 0;
                    if (!ok) all_ok = false;
                    if (!evs[ak].budget_ok) all_budget_ok = false;
                    if (ak != ARM_OFF) {
                        const double dec_gain = cand->decode_s > 0.0 ? ((ref->decode_s / cand->decode_s) - 1.0) * 100.0 : 0.0;
                        const double tot_red = ref->total_s > 0.0 ? (1.0 - cand->total_s / ref->total_s) * 100.0 : 0.0;
                        printf("  -> [%s T%d %-20s] parity=%s telem=%s budget=%s(%.4fx r0=%.4fx r1=%.4fx) | "
                               "dec=%+6.2f%% (%+.2fs) tot_red=%+5.2f%% (%+.2fs) dTTFV=%+.2fs | beh=%d reuse=%d canon=%d drift=%" PRId64 "B\n",
                               sp->name, ti + 1, cand->arm_name,
                               evs[ak].parity_ok ? "OK" : "FAIL",
                               evs[ak].telemetry_ok ? "OK" : "FAIL",
                               evs[ak].budget_ok ? "OK" : "OVER",
                               evs[ak].amp_vs_off, evs[ak].r0_amp, evs[ak].r1_amp,
                               dec_gain, ref->decode_s - cand->decode_s,
                               tot_red, ref->total_s - cand->total_s,
                               (ref->ttfv_s >= 0.0 && cand->ttfv_s >= 0.0) ? (cand->ttfv_s - ref->ttfv_s) : 0.0,
                               (int)cand->behavior_ok, (int)cand->reuse_ok,
                               (int)cand->canonical_prefix_ok, evs[ak].r1_drift);
                        fflush(stdout);
                    }
                    write_csv_row(sf, mode_str, build_tag, sp->name, arm_ord[ak], cand, &evs[ak]);
                }
            }
            for (int ak = 0; ak < 3; ak++) {
                turn_record_free(&t1[ak]);
                turn_record_free(&t2[ak]);
            }
            free(u1_fitted);
        }
    } else {
        /* Short 3-scenario x 2-turn chat qualification (parity or timing, 3 arms). */
        const int short_orders[3][3] = { { 0, 1, 2 }, { 1, 2, 0 }, { 2, 0, 1 } };
        for (int si = 0; si < 3; si++) {
            const chat_scenario *sc = &kShortScenarios[si];
            printf("\n==================== CHAT SCENARIO [%d/3: %s] (mode=%s, ord=[%s -> %s -> %s]) ====================\n",
                   si + 1, sc->name, mode_str,
                   arm_kind_name((qual_arm_kind)short_orders[si][0]),
                   arm_kind_name((qual_arm_kind)short_orders[si][1]),
                   arm_kind_name((qual_arm_kind)short_orders[si][2]));
            fflush(stdout);

            turn_record t1[3], t2[3];
            int arm_ord[3] = { 0, 0, 0 };
            memset(t1, 0, sizeof(t1));
            memset(t2, 0, sizeof(t2));

            for (int oi = 0; oi < 3; oi++) {
                const qual_arm_kind ak = (qual_arm_kind)short_orders[si][oi];
                arm_ord[ak] = oi;
                const char *aname = arm_kind_name(ak);
                if (!k3_chat_session_reset(session, true, err, sizeof(err)) ||
                    !configure_arm(engine, ak, check_step_hashes, err, sizeof(err))) {
                    fprintf(stderr, "arm %s setup failed: %s\n", aname, err);
                    return 1;
                }

                k3_chat_message m1[2];
                memset(m1, 0, sizeof(m1));
                m1[0].role = K3_CHAT_ROLE_SYSTEM; m1[0].content = sc->sys;
                m1[1].role = K3_CHAT_ROLE_USER;   m1[1].content = sc->u1;

                if (!run_chat_turn(session, aname, ak, 1u, m1, 2u, false, 0u,
                                   sc->t1_thinking, sc->t1_effort, sc->t1_max_tokens,
                                   sc->expect_t1_length_limit, check_state5, &t1[ak], err, sizeof(err))) {
                    fprintf(stderr, "%s T1 failed: %s\n", aname, err);
                    return 1;
                }
                k3_chat_message m2[4];
                memset(m2, 0, sizeof(m2));
                m2[0].role = K3_CHAT_ROLE_SYSTEM;    m2[0].content = sc->sys;
                m2[1].role = K3_CHAT_ROLE_USER;      m2[1].content = sc->u1;
                m2[2].role = K3_CHAT_ROLE_ASSISTANT; m2[2].reasoning_content = t1[ak].reasoning_str;
                                                     m2[2].content = t1[ak].response_str;
                m2[3].role = K3_CHAT_ROLE_USER;      m2[3].content = sc->u2;

                if (!run_chat_turn(session, aname, ak, 2u, m2, 4u, true, t1[ak].retained_count,
                                   sc->t2_thinking, sc->t2_effort, sc->t2_max_tokens,
                                   sc->expect_t2_length_limit, check_state5, &t2[ak], err, sizeof(err))) {
                    fprintf(stderr, "%s T2 failed: %s\n", aname, err);
                    return 1;
                }
                printf("  [T1] %-20s | fin=%-14s trail=%u gen=%3u ret=%3zu canon=%d beh=%d | dec=%6.2fs tot=%6.2fs ttfv=%6.2fs\n",
                       aname, finish_reason_str(t1[ak].finish_reason), t1[ak].forced_trailer_tokens,
                       t1[ak].generated_tokens, t1[ak].retained_count,
                       (int)t1[ak].canonical_prefix_ok, (int)t1[ak].behavior_ok,
                       t1[ak].decode_s, t1[ak].total_s, t1[ak].ttfv_s);
                printf("  [T2] %-20s | fin=%-14s trail=%u gen=%3u reused=%u/%zu(ok=%d) canon=%d beh=%d | dec=%6.2fs tot=%6.2fs ttfv=%6.2fs\n",
                       aname, finish_reason_str(t2[ak].finish_reason), t2[ak].forced_trailer_tokens,
                       t2[ak].generated_tokens, t2[ak].prompt_reused_tokens, t1[ak].retained_count,
                       (int)t2[ak].reuse_ok, (int)t2[ak].canonical_prefix_ok, (int)t2[ak].behavior_ok,
                       t2[ak].decode_s, t2[ak].total_s, t2[ak].ttfv_s);
                fflush(stdout);
            }

            for (int ti = 0; ti < 2; ti++) {
                const turn_record *ref = (ti == 0) ? &t1[ARM_OFF] : &t2[ARM_OFF];
                for (int ak = 0; ak < 3; ak++) {
                    const turn_record *cand = (ti == 0) ? &t1[ak] : &t2[ak];
                    eval_out ev;
                    evaluate_pair(ref, cand, check_state5, check_step_hashes, budget_cap, &ev);
                    const bool ok = ev.parity_ok && ev.telemetry_ok &&
                                    cand->behavior_ok && cand->reuse_ok &&
                                    cand->canonical_prefix_ok && cand->vmswap_kb == 0;
                    if (!ok) all_ok = false;
                    if (!ev.budget_ok) all_budget_ok = false;
                    write_csv_row(sf, mode_str, build_tag, sc->name, arm_ord[ak], cand, &ev);
                }
            }
            for (int ak = 0; ak < 3; ak++) {
                turn_record_free(&t1[ak]);
                turn_record_free(&t2[ak]);
            }
        }
    }

    if (sf) {
        fclose(sf);
        printf("[SUMMARY CSV] wrote %s\n", summary_csv);
    }
    printf("\n==================== CHAT-QUAL [%s]: parity_telem_beh=%s budget=%s ====================\n",
           mode_str, all_ok ? "ALL PASS" : "FAIL", all_budget_ok ? "ALL <=CAP" : "OVER CAP");
    k3_chat_session_destroy(session);
    if (!all_ok) return 3;
    if (!all_budget_ok) return 4;
    return 0;
}

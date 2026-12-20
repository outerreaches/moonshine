#include "k3_engine.h"
#include "k3_rlens_math.h"
#include "k3_tokenizer.h"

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

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double percentile_sorted(const double *sorted, uint32_t n, double q) {
    if (n == 0u) return 0.0;
    double idx = q * (double)(n - 1u);
    uint32_t lo = (uint32_t)floor(idx);
    uint32_t hi = (uint32_t)ceil(idx);
    if (hi >= n) hi = n - 1u;
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static bool encode_prompt(k3_tokenizer *tok, const char *sys, const char *user,
                          bool thinking, const char *effort,
                          k3_token_buffer *out, char *err, size_t err_sz) {
    k3_chat_message msgs[2];
    size_t nmsg = 0u;
    if (sys && sys[0]) {
        memset(&msgs[nmsg], 0, sizeof(msgs[nmsg]));
        msgs[nmsg].role = K3_CHAT_ROLE_SYSTEM;
        msgs[nmsg].content = sys;
        nmsg++;
    }
    memset(&msgs[nmsg], 0, sizeof(msgs[nmsg]));
    msgs[nmsg].role = K3_CHAT_ROLE_USER;
    msgs[nmsg].content = user;
    nmsg++;

    k3_chat_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.add_generation_prompt = true;
    opt.thinking = thinking;
    opt.thinking_effort = effort;
    return k3_tokenizer_encode_chat(tok, msgs, nmsg, &opt, out, err, err_sz);
}

static void build_eval_prompt(int prompt_id, const char **out_name,
                              const char **out_sys, char *user_buf, size_t buf_sz) {
    static const char *kSysEng =
        "You are a principal systems engineer providing rigorous, concrete technical designs.";
    static const char *kSysHist =
        "You are an aerospace systems historian writing precise technical explanations.";
    static const char *kSysJson =
        "You are a backend platform architect. Output clean OpenAI tool schemas and JSON specifications.";

    if (prompt_id == 0) {
        *out_name = "dev_rust_btree";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Design and implement in Rust a cache-conscious B+ tree map with optimistic lock coupling "
            "(OLC), version counters, node split/merge protocols, prefix compression, and range iterators. "
            "Explain memory layout, ABA prevention, Epoch-based reclamation, and exact invariants for "
            "concurrent readers and writers.");
    } else if (prompt_id == 1) {
        *out_name = "confirm_code_go_wal";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Write a complete Go engineering specification for a crash-safe write-ahead log (WAL) and "
            "replicated state machine using Raft with segmented log compaction, CRC32C record framing, "
            "group commit batching, torn-write detection on recovery, leader-lease linearizable reads, "
            "and joint-consensus membership changes. Include concrete Go struct definitions and recovery state transitions.");
    } else if (prompt_id == 2) {
        *out_name = "confirm_prose_apollo";
        *out_sys = kSysHist;
        snprintf(user_buf, buf_sz,
            "Write a detailed technical analysis of the Apollo 11 Lunar Module Guidance Computer (AGC) "
            "1202 and 1201 program alarms during powered descent. Explain the rendezvous radar cycle-stealing "
            "hardware fault, the Executive fixed-priority job scheduler, Waitlist timers, core-set exhaustion, "
            "restart-protected BAILOUT recovery, and how mission control verified descent safety in real time.");
    } else if (prompt_id == 3) {
        *out_name = "confirm_tools_json";
        *out_sys = kSysJson;
        snprintf(user_buf, buf_sz,
            "Define a strict JSON Schema and OpenAI function-calling tool catalog for a multi-node GPU "
            "inference scheduler supporting admission control, KV-cache prefix affinity routing, health probes, "
            "graceful draining, and deterministic rollback. Provide three concrete tool definitions with "
            "exact JSON Schema constraints, error taxonomy codes, and two example multi-step tool-call transcripts.");
    } else {
        *out_name = "confirm_dsa_2200";
        *out_sys = kSysEng;
        /* Build a rich ~2,200-token realistic technical RFC context crossing the 2,048 DSA threshold. */
        size_t pos = 0u;
        pos += (size_t)snprintf(user_buf + pos, buf_sz - pos,
            "Below is an architectural RFC for a multi-region NVMe-oF erasure-coded object store. "
            "Read all sections carefully, then produce a structured failure-mode audit covering quorum "
            "consistency, rebuild bandwidth amplification, tail-latency hedging, and metadata fencing.\n\n");
        static const char *kSections[10] = {
            "Section %d — Placement Ring & Failure Domains: Objects are sliced into 16 MiB stripes with "
            "Reed-Solomon RS(10,4) coding across 14 distinct racks in three availability zones. Each placement "
            "group tracks an epoch monotonic counter, acting set, and up set inside a Raft-replicated cluster "
            "map. Clients hash (bucket_id, object_key, stripe_index) via xxHash64 into a deterministic Crush "
            "weight table so zero central metadata lookup is needed on the read hot path. When a rack power "
            "domain drops, degraded reads reconstruct missing chunks from any 10 surviving shards while "
            "throttling background recovery IOPS to preserve p99 foreground tail latency below 12 milliseconds.\n\n",

            "Section %d — NVMe-oF Transport & Zero-Copy Framing: Storage nodes expose block extents over "
            "NVMe/TCP and RoCEv2 with 4 KiB sector alignment, end-to-end T10-PI CRC64-NVMe guard tags, and "
            "per-connection io_uring registered fixed buffers. Write requests acquire a stripe-level lease "
            "from the primary OSD, fan out parallel sub-writes to all 13 secondary shards, and commit once "
            "all 14 append records flush past volatile drive caches or battery-backed NVDIMM journals. "
            "Partial-stripe overwrites are forbidden; updates write immutable log-structured generations "
            "indexed by a B-epsilon tree whose compaction queue runs on isolated core sets.\n\n",

            "Section %d — Fencing Tokens & Split-Brain Prevention: Every primary election increments a "
            "64-bit fencing epoch stored in each participating NVMe namespace reservation key. Stale primaries "
            "partitioned by asymmetric NIC drops receive EACCES on subsequent disk writes before any "
            "in-flight DMA can overwrite a committed stripe. Heartbeat leases expire in 1,800 ms while "
            "fencing transitions enforce a 2,400 ms safety guard window checked against monotonic TSC "
            "clocks bounded by Chrony PTP drift telemetry across all cluster nodes.\n\n",

            "Section %d — Tail-Latency Hedging & Speculative Reads: For latency-sensitive GET paths, "
            "coordinators issue k=10 primary chunk reads immediately and arm an adaptive 1.8 ms timer "
            "derived from an exponentially weighted p95 latency estimator per drive serial number. If any "
            "shard lags past the threshold due to internal SSD garbage collection or SLC cache exhaustion, "
            "the coordinator fires one parity chunk read to an idle rack and cancels or drains the slow "
            "request upon Reed-Solomon decode completion, capping amplification below 1.03x.\n\n",

            "Section %d — Scrubbing, Bit-Rot & Silent Corruption Audits: Background deep scrubbers verify "
            "Merkle-tree shard digests every 14 days at a strict 80 MiB/s ceiling per drive. Detected "
            "checksum mismatches trigger automatic quarantine of the suspect LBA range, online reconstruction "
            "from parity shards, atomic rewrite to a fresh extent, and SMART media-error alerting. Operator "
            "playbooks prohibit disabling end-to-end checksums even during emergency drain operations.\n\n",

            "Section %d — Multi-Tenant QoS & Admission Control: Incoming RPC streams enter a two-level "
            "deficit round-robin (DRR) scheduler separating interactive API traffic, analytical scans, "
            "and internal compaction/rebalance flows. Each tenant receives guaranteed IOPS and bandwidth "
            "floors plus burst tokens refilled every 10 ms. Queue depths per NVMe namespace are capped at "
            "QD=32 to avoid drive-internal command starvation and predictable completion latency.\n\n",

            "Section %d — Garbage Collection & Extent Compaction: Deleted object versions transition "
            "through a 24-hour tombstone grace period before extent sweepers reclaim contiguous 256 MiB "
            "segments. Live stripes with utilization below 45 percent are evacuated via copy-on-write "
            "atomic pointer swaps in the manifest log, maintaining sequential write patterns on TLC flash "
            "and keeping drive write amplification factor (WAF) under 1.35x across mixed workloads.\n\n",

            "Section %d — Encryption, Key Rotation & Envelope Integrity: Data-at-rest uses AES-256-GCM "
            "with unique 96-bit nonces derived from (extent_id, chunk_index, generation) and per-bucket "
            "data encryption keys wrapped by an external HSM-backed KMS. Key rotation re-wraps envelope "
            "headers atomically without rewriting petabytes of ciphertext; authentication tags cover both "
            "payload bytes and immutable object-coordinate associated data (AAD).\n\n",

            "Section %d — Observability, Tracing & Deterministic Replay: Every RPC carries a 128-bit "
            "trace ID logged at ingress, placement lookup, io_uring submission, CQE completion, and RS "
            "decode stages. Ring-buffered flight recorders retain the last 500,000 events in locked RAM "
            "and dump structured snapshots on watchdog timeout or assertion failure for offline discrete-"
            "event replay.\n\n",

            "Section %d — Upgrade Protocol & Rolling Canary Gates: Rolling upgrades proceed one failure "
            "domain at a time with explicit wire-protocol feature bitmasks and dual-format manifest "
            "parsers. Automated canary checks verify zero checksum errors, <5% p99 latency delta, and "
            "zero swap usage before advancing to the next rack.\n\n"
        };
        for (int s = 0; s < 22 && pos + 800u < buf_sz; s++) {
            pos += (size_t)snprintf(user_buf + pos, buf_sz - pos, kSections[s % 10], s + 1);
        }
        snprintf(user_buf + pos, buf_sz - pos,
            "Now synthesize the top five coupled failure modes across Sections 1 through 22, ranked by "
            "blast radius, with concrete mitigation invariants and quantitative telemetry thresholds.");
    }
}

typedef struct {
    char            name[96];
    k3_rlens_config cfg;
    float           dlfu_hl;
} bench_arm;

static bool parse_arm(const char *spec, bench_arm *out) {
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", spec);
    out->cfg.mode = K3_RLENS_OFF;
    out->cfg.qd = 2u;
    out->cfg.tau_kda = 0.02f;
    out->cfg.tau_dsa = 0.02f;
    out->cfg.skip_attnres_boundary = true;
    out->cfg.d05_layer1_fallback = false;
    out->cfg.d05_boundary_tau = 100.0f;
    out->cfg.fire_at_inflight = 1u;
    out->cfg.skip_layer1 = false;
    out->cfg.parity_hash = true;
    out->dlfu_hl = 0.0f;

    if (strcmp(spec, "OFF") == 0) return true;

    char copy[160];
    snprintf(copy, sizeof(copy), "%s", spec);
    char *save_inner = NULL;
    char *tok = strtok_r(copy, ":", &save_inner);
    if (!tok) return false;
    if (strcmp(tok, "OFF") == 0) { out->cfg.mode = K3_RLENS_OFF; }
    else if (strcmp(tok, "B1A_D05") == 0) { out->cfg.mode = K3_RLENS_B1A_D05; out->cfg.qd = 1u; }
    else if (strcmp(tok, "B1B_D1") == 0) { out->cfg.mode = K3_RLENS_B1B_D1; out->cfg.qd = 2u; }
    else if (strcmp(tok, "R0_D05") == 0) { out->cfg.mode = K3_RLENS_R0_D05; out->cfg.qd = 1u; }
    else if (strcmp(tok, "R0_D1") == 0) { out->cfg.mode = K3_RLENS_R0_D1; out->cfg.qd = 2u; }
    else return false;

    bool set_taud = false;
    while ((tok = strtok_r(NULL, ":", &save_inner)) != NULL) {
        if (strncmp(tok, "qd=", 3) == 0) out->cfg.qd = (uint32_t)strtoul(tok + 3, NULL, 10);
        else if (strncmp(tok, "tau=", 4) == 0) {
            out->cfg.tau_kda = strtof(tok + 4, NULL);
            if (!set_taud) out->cfg.tau_dsa = out->cfg.tau_kda;
        }
        else if (strncmp(tok, "taud=", 5) == 0) { out->cfg.tau_dsa = strtof(tok + 5, NULL); set_taud = true; }
        else if (strncmp(tok, "fire=", 5) == 0) out->cfg.fire_at_inflight = (uint32_t)strtoul(tok + 5, NULL, 10);
        else if (strncmp(tok, "l1=", 3) == 0) out->cfg.d05_layer1_fallback = (atoi(tok + 3) != 0);
        else if (strncmp(tok, "btau=", 5) == 0) out->cfg.d05_boundary_tau = strtof(tok + 5, NULL);
        else if (strncmp(tok, "skip=", 5) == 0) out->cfg.skip_attnres_boundary = (atoi(tok + 5) != 0);
        else if (strncmp(tok, "skip1=", 6) == 0) out->cfg.skip_layer1 = (atoi(tok + 6) != 0);
        else if (strncmp(tok, "dlfu=", 5) == 0) out->dlfu_hl = strtof(tok + 5, NULL);
        else return false;
    }
    return true;
}

typedef struct {
    char                   name[96];
    k3_rlens_mode          mode;
    float                  dlfu_hl;
    uint32_t               n_tokens;
    uint32_t              *tokens;
    double                *tok_ms;
    double                 wall_s;
    double                 p50_ms;
    double                 p95_ms;
    double                 max_ms;
    k3_rlens_stats         stats;
    k3_engine_state_digest digest;
    long                   vmswap_kb;
} arm_result;

static bool run_arm(k3_engine *engine, const char *state_path, uint32_t first_tok,
                    const bench_arm *arm, uint32_t warmup_tokens, uint32_t max_tokens,
                    arm_result *res, char *err, size_t err_sz) {
    memset(res, 0, sizeof(*res));
    memcpy(res->name, arm->name, sizeof(res->name) - 1u);
    res->name[sizeof(res->name) - 1u] = '\0';
    res->mode = arm->cfg.mode;
    res->dlfu_hl = arm->dlfu_hl;
    res->tokens = (uint32_t *)calloc(max_tokens ? max_tokens : 1u, sizeof(uint32_t));
    res->tok_ms = (double *)calloc(max_tokens ? max_tokens : 1u, sizeof(double));
    if (!res->tokens || !res->tok_ms) {
        snprintf(err, err_sz, "OOM");
        return false;
    }

    if (!k3_engine_set_cache_dlfu(engine, arm->dlfu_hl)) {
        snprintf(err, err_sz, "set_cache_dlfu failed");
        return false;
    }
    if (!k3_engine_reset_state(engine, true, err, err_sz)) return false;
    k3_engine_state_file_info finfo;
    if (!k3_engine_import_state(engine, state_path, &finfo, err, err_sz)) return false;

    uint32_t cur = first_tok;
    if (warmup_tokens > 0u) {
        k3_rlens_config wcfg;
        memset(&wcfg, 0, sizeof(wcfg));
        wcfg.mode = K3_RLENS_OFF;
        wcfg.qd = 1u;
        wcfg.d05_boundary_tau = 100.0f;
        wcfg.parity_hash = false;
        if (!k3_engine_rlens_configure(engine, &wcfg, err, err_sz)) return false;
        for (uint32_t w = 0u; w < warmup_tokens; w++) {
            uint32_t nxt = 0u;
            float val = 0.0f;
            if (!k3_engine_forward_token(engine, cur, &nxt, &val, err, err_sz)) return false;
            cur = nxt;
            if (nxt == K3_TOKEN_EOS || nxt == K3_TOKEN_END_OF_MSG) break;
        }
    }

    if (!k3_engine_rlens_configure(engine, &arm->cfg, err, err_sz)) return false;
    k3_engine_rlens_reset_stats(engine);

    const double t0 = now_s();
    for (uint32_t i = 0u; i < max_tokens; i++) {
        uint32_t nxt = 0u;
        float val = 0.0f;
        const double ts0 = now_s();
        if (!k3_engine_forward_token(engine, cur, &nxt, &val, err, err_sz)) return false;
        res->tok_ms[res->n_tokens] = (now_s() - ts0) * 1e3;
        res->tokens[res->n_tokens++] = nxt;
        cur = nxt;
        if (nxt == K3_TOKEN_EOS || nxt == K3_TOKEN_END_OF_MSG) break;
    }
    res->wall_s = now_s() - t0;

    if (res->n_tokens > 0u) {
        double *sorted = (double *)malloc(res->n_tokens * sizeof(double));
        if (sorted) {
            memcpy(sorted, res->tok_ms, res->n_tokens * sizeof(double));
            qsort(sorted, res->n_tokens, sizeof(double), cmp_double);
            res->p50_ms = percentile_sorted(sorted, res->n_tokens, 0.50);
            res->p95_ms = percentile_sorted(sorted, res->n_tokens, 0.95);
            res->max_ms = sorted[res->n_tokens - 1u];
            free(sorted);
        }
    }

    k3_engine_rlens_get_stats(engine, &res->stats);
    if (!k3_engine_get_state_digest(engine, &res->digest, err, err_sz)) return false;
    res->vmswap_kb = read_proc_kb("VmSwap:");

    const k3_rlens_stats *s = &res->stats;
    const double tps = res->n_tokens / (res->wall_s > 0.0 ? res->wall_s : 1.0);
    const double ms_tok = (res->wall_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double hit_pct = s->demand_accesses ? 100.0 * (double)s->demand_hits / (double)s->demand_accesses : 0.0;
    const double pf_p = s->pf_submitted ? 100.0 * (double)s->pf_matched / (double)s->pf_submitted : 0.0;
    const double pf_pk = s->pf_kda_submitted ? 100.0 * (double)s->pf_kda_matched / (double)s->pf_kda_submitted : 0.0;
    const double pf_pd = s->pf_dsa_submitted ? 100.0 * (double)s->pf_dsa_matched / (double)s->pf_dsa_submitted : 0.0;
    const uint64_t total_phys = s->demand_read_bytes + s->pf_false_bytes;
    const double amp = s->demand_read_bytes ? (double)total_phys / (double)s->demand_read_bytes : 1.0;
    const double lead_ms = s->pf_lead_count ? (s->pf_lead_s * 1e3) / (double)s->pf_lead_count : 0.0;
    const double io_dem = (s->io_wait_demand_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double io_pf = (s->pf_wait_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double drain_ms = (s->pf_unmatched_drain_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double sub_ms = (s->pf_submit_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);

    printf("  %-38s | %.4f t/s | mean=%6.1f p50=%6.1f p95=%6.1f max=%6.1f ms | hit=%5.2f%% | "
           "pf=%5llu/%5llu (P=%4.1f%% K=%4.1f%% D=%4.1f%% d=%llu j=%llu) | "
           "r0=%llu/%llu(d%llu/j%llu) r1=%llu/%llu(d%llu/j%llu) | "
           "amp=%.4fx (dem=%.1fM false=%.1fM) | lead=%.2fms io=%.1f+%.1f dr=%.1f sub=%.1f | swap=%ldkB\n",
           res->name, tps, ms_tok, res->p50_ms, res->p95_ms, res->max_ms, hit_pct,
           (unsigned long long)s->pf_matched, (unsigned long long)s->pf_submitted,
           pf_p, pf_pk, pf_pd,
           (unsigned long long)s->pf_done_before_demand, (unsigned long long)s->pf_joined,
           (unsigned long long)s->pf_rank_matched[0], (unsigned long long)s->pf_rank_submitted[0],
           (unsigned long long)s->pf_rank_done[0], (unsigned long long)s->pf_rank_joined[0],
           (unsigned long long)s->pf_rank_matched[1], (unsigned long long)s->pf_rank_submitted[1],
           (unsigned long long)s->pf_rank_done[1], (unsigned long long)s->pf_rank_joined[1],
           amp, (double)s->demand_read_bytes / (1024.0 * 1024.0),
           (double)s->pf_false_bytes / (1024.0 * 1024.0),
           lead_ms, io_dem, io_pf, drain_ms, sub_ms, res->vmswap_kb);
    fflush(stdout);
    return true;
}

static bool check_exact(const arm_result *ref, const arm_result *cand) {
    uint32_t mm = 0u;
    const uint32_t n = ref->n_tokens < cand->n_tokens ? ref->n_tokens : cand->n_tokens;
    for (uint32_t i = 0u; i < n; i++) {
        if (ref->tokens[i] != cand->tokens[i]) mm++;
    }
    if (ref->n_tokens != cand->n_tokens) mm += 1000u;
    const bool h_state =
        ref->digest.kda_state_hash == cand->digest.kda_state_hash &&
        ref->digest.kda_conv_hash == cand->digest.kda_conv_hash &&
        ref->digest.mla_cache_hash == cand->digest.mla_cache_hash &&
        ref->digest.dsa_index_cache_hash == cand->digest.dsa_index_cache_hash &&
        ref->digest.attn_res_hash == cand->digest.attn_res_hash;
    const char *ep_env = getenv("MOONSHINE_EP_PEER0");
    const bool ep_mode = (ep_env && ep_env[0] != '\0' && strcmp(ep_env, "off") != 0);
    const bool same_policy = !ep_mode && (fabsf(ref->dlfu_hl - cand->dlfu_hl) < 1e-6f);
    const bool h_step = same_policy
        ? (ref->stats.route_fnv64 == cand->stats.route_fnv64 &&
           ref->stats.weight_fnv64 == cand->stats.weight_fnv64 &&
           ref->stats.cache_fnv64 == cand->stats.cache_fnv64 &&
           ref->stats.logit_fnv64 == cand->stats.logit_fnv64)
        : (ref->stats.weight_fnv64 == cand->stats.weight_fnv64 &&
           ref->stats.logit_fnv64 == cand->stats.logit_fnv64);
    const bool m_ok = same_policy
        ? ((ref->stats.demand_misses == cand->stats.demand_misses) &&
           (ref->stats.demand_read_bytes == cand->stats.demand_read_bytes))
        : true;
    const double gain_pct = ((ref->wall_s / cand->wall_s) - 1.0) * 100.0;
    const double saved_ms = (ref->wall_s - cand->wall_s) * 1e3 / (double)(n ? n : 1u);
    const double p95_delta = cand->p95_ms - ref->p95_ms;
    const bool ok = (mm == 0u && h_state && h_step && m_ok);
    printf("    -> %-34s | %s | gain=%+6.2f%% (%+6.1f ms/tok) | dp95=%+6.1fms | "
           "tok=%u/%u state5=%s step4=%s (r=%s w=%s c=%s l=%s) misses=%llu/%llu\n",
           cand->name, ok ? "EXACT PASS" : "EXACT FAIL", gain_pct, saved_ms, p95_delta,
           mm, ref->n_tokens, h_state ? "OK" : "DIFF", h_step ? "OK" : "DIFF",
           ref->stats.route_fnv64 == cand->stats.route_fnv64 ? "OK" : "DIFF",
           ref->stats.weight_fnv64 == cand->stats.weight_fnv64 ? "OK" : "DIFF",
           ref->stats.cache_fnv64 == cand->stats.cache_fnv64 ? "OK" : "DIFF",
           ref->stats.logit_fnv64 == cand->stats.logit_fnv64 ? "OK" : "DIFF",
           (unsigned long long)cand->stats.demand_misses,
           (unsigned long long)ref->stats.demand_misses);
    fflush(stdout);
    return ok;
}

int main(int argc, char **argv) {
    const char *model_root = getenv("MOONSHINE_MODEL");
    const char *calib_out = NULL;
    const char *calib_in = NULL;
    const char *state_path = "/tmp/k3_rlens_audit_state.bin";
    const char *arms_arg = NULL;
    const char *csv_path = NULL;
    uint16_t slots = 54u;
    uint32_t context = 4096u;
    uint32_t tokens = 64u;
    uint32_t warmup = 0u;
    int prompt_id = 1;
    bool reuse_state = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_root = argv[++i];
        else if (strcmp(argv[i], "--calibrate") == 0 && i + 1 < argc) calib_out = argv[++i];
        else if (strcmp(argv[i], "--calib") == 0 && i + 1 < argc) calib_in = argv[++i];
        else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) state_path = argv[++i];
        else if (strcmp(argv[i], "--arms") == 0 && i + 1 < argc) arms_arg = argv[++i];
        else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) context = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--reuse-state") == 0) reuse_state = true;
        else {
            fprintf(stderr, "Usage: k3_rlens_bench [--model DIR] [--calibrate OUT] [--calib IN] "
                            "[--arms LIST] [--slots N] [--context N] [--tokens N] [--warmup N] "
                            "[--prompt 0..4] [--state PATH] [--reuse-state] [--csv OUT]\n");
            return 2;
        }
    }

    if (!model_root || !model_root[0]) {
        fprintf(stderr, "Error: pass --model <K3.1-bundle-dir> or set MOONSHINE_MODEL\n");
        return 2;
    }
    char err[512] = {0};
    k3_tokenizer *tok = NULL;
    if (!k3_tokenizer_create(&tok, model_root, err, sizeof(err))) {
        fprintf(stderr, "tokenizer failed: %s\n", err);
        return 1;
    }
    k3_engine *engine = NULL;
    k3_engine_stats estats;
    if (!k3_engine_create(&engine, model_root, context, slots, 16u, true, &estats, err, sizeof(err))) {
        fprintf(stderr, "k3_engine_create failed: %s\n", err);
        return 1;
    }
    printf("[INIT] K3.1 ready in %.2fs | ctx=%u | slots=%u/L (%.2f GiB) | mzg2=%d | swap=%ldkB\n",
           estats.startup_seconds, context, slots,
           (double)estats.cache_bytes / (1024.0 * 1024.0 * 1024.0),
           (int)estats.mzg2_store, read_proc_kb("VmSwap:"));
    fflush(stdout);

    if (calib_out) {
        static const char *kCalSys = "You are a concise, precise technical expert.";
        static const char *kCalPrompts[3] = {
            "Write a lock-free C++17 single-producer single-consumer ring buffer with explicit memory_order_acquire and memory_order_release semantics, cache-line padding to prevent false sharing, and a brief proof of progress.",
            "Explain the unified-memory roofline tradeoffs of running 400B-to-1.5T Mixture-of-Experts models from local NVMe SSDs on a 192 GB APU versus discrete GPUs, covering PCIe bandwidth, LPDDR5X saturation, and expert cache hit rates.",
            "Prove rigorously that there are infinitely many prime numbers congruent to 3 modulo 4, explain why the naive Euclidean product fails for 1 modulo 4, and show how quadratic reciprocity resolves the 1 modulo 4 case."
        };
        k3_rlens_config ccfg;
        memset(&ccfg, 0, sizeof(ccfg));
        ccfg.mode = K3_RLENS_CALIB_R0;
        ccfg.qd = 1u;
        ccfg.d05_boundary_tau = 100.0f;
        if (!k3_engine_rlens_configure(engine, &ccfg, err, sizeof(err))) {
            fprintf(stderr, "calib configure failed: %s\n", err);
            return 1;
        }
        const double t0 = now_s();
        for (int p = 0; p < 3; p++) {
            k3_token_buffer tb = {0};
            if (!encode_prompt(tok, kCalSys, kCalPrompts[p], true, "high", &tb, err, sizeof(err))) {
                fprintf(stderr, "calib encode %d failed: %s\n", p, err);
                return 1;
            }
            if (!k3_engine_reset_state(engine, true, err, sizeof(err))) {
                fprintf(stderr, "calib reset %d failed: %s\n", p, err);
                return 1;
            }
            uint32_t cur = 0u;
            float val = 0.0f;
            k3_engine_prefill_stats ps;
            if (!k3_engine_forward_range(engine, tb.data, (uint32_t)tb.count, &cur, &val, &ps, err, sizeof(err))) {
                fprintf(stderr, "calib prefill %d failed: %s\n", p, err);
                return 1;
            }
            printf("[CALIB %d/3] prefilled %zu tok -> decoding %u tok...\n", p + 1, tb.count, tokens);
            fflush(stdout);
            for (uint32_t t = 0u; t < tokens; t++) {
                uint32_t nxt = 0u;
                if (!k3_engine_forward_token(engine, cur, &nxt, &val, err, sizeof(err))) {
                    fprintf(stderr, "calib decode failed: %s\n", err);
                    return 1;
                }
                cur = nxt;
                if (nxt == K3_TOKEN_EOS || nxt == K3_TOKEN_END_OF_MSG) break;
            }
            k3_token_buffer_free(&tb);
        }
        if (!k3_engine_rlens_save_calib(engine, calib_out, err, sizeof(err))) {
            fprintf(stderr, "save calib failed: %s\n", err);
            return 1;
        }
        printf("[CALIB DONE] %.2fs | saved %s | swap=%ldkB\n", now_s() - t0, calib_out, read_proc_kb("VmSwap:"));
        if (!arms_arg) {
            k3_engine_destroy(engine);
            k3_tokenizer_destroy(tok);
            return 0;
        }
        calib_in = calib_out;
    }

    if (calib_in) {
        if (!k3_engine_rlens_load_calib(engine, calib_in, err, sizeof(err))) {
            fprintf(stderr, "load calib failed: %s\n", err);
            return 1;
        }
    }

    const char *pname = NULL;
    const char *psys = NULL;
    char *puser = (char *)malloc(32768u);
    if (!puser) { fprintf(stderr, "OOM\n"); return 1; }
    build_eval_prompt(prompt_id, &pname, &psys, puser, 32768u);

    uint32_t first_tok = 0u;
    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s.tok", state_path);
    bool loaded_tok = false;
    if (reuse_state) {
        FILE *fp = fopen(tok_path, "rb");
        if (fp) {
            loaded_tok = (fread(&first_tok, sizeof(uint32_t), 1u, fp) == 1u);
            fclose(fp);
        }
    }
    if (!loaded_tok) {
        k3_token_buffer tb = {0};
        if (!encode_prompt(tok, psys, puser, true, "high", &tb, err, sizeof(err)) ||
            !k3_engine_reset_state(engine, true, err, sizeof(err))) {
            fprintf(stderr, "prompt prep failed: %s\n", err);
            return 1;
        }
        k3_rlens_config off_cfg;
        memset(&off_cfg, 0, sizeof(off_cfg));
        off_cfg.mode = K3_RLENS_OFF;
        off_cfg.qd = 1u;
        off_cfg.d05_boundary_tau = 100.0f;
        (void)k3_engine_rlens_configure(engine, &off_cfg, err, sizeof(err));
        float val = 0.0f;
        k3_engine_prefill_stats ps;
        const double t0 = now_s();
        if (!k3_engine_forward_range(engine, tb.data, (uint32_t)tb.count, &first_tok, &val, &ps, err, sizeof(err))) {
            fprintf(stderr, "prefill failed: %s\n", err);
            return 1;
        }
        k3_engine_state_file_info finfo;
        if (!k3_engine_export_state(engine, state_path, &finfo, err, sizeof(err))) {
            fprintf(stderr, "export failed: %s\n", err);
            return 1;
        }
        FILE *fp = fopen(tok_path, "wb");
        if (fp) { fwrite(&first_tok, sizeof(uint32_t), 1u, fp); fclose(fp); }
        printf("[PREFILL %s] %zu tok in %.2fs (%.2f t/s) -> first_tok=%u | state=%s\n",
               pname, tb.count, now_s() - t0, (double)tb.count / (now_s() - t0), first_tok, state_path);
        k3_token_buffer_free(&tb);
    }
    free(puser);

    const char *astr = arms_arg ? arms_arg : "OFF,R0_D1:qd=2:tau=0.02:fire=1,R0_D1:qd=2:tau=0.00:fire=1";
    bench_arm arms[24];
    int n_arms = 0;
    char *acopy = strdup(astr);
    char *save_outer = NULL;
    for (char *p = strtok_r(acopy, ",", &save_outer); p && n_arms < 24; p = strtok_r(NULL, ",", &save_outer)) {
        if (!parse_arm(p, &arms[n_arms])) {
            fprintf(stderr, "bad arm spec: %s\n", p);
            return 2;
        }
        n_arms++;
    }
    free(acopy);

    arm_result results[24];
    int ref_idx = 0;
    for (int i = 0; i < n_arms; i++) {
        if (arms[i].cfg.mode == K3_RLENS_OFF) { ref_idx = i; break; }
    }

    printf("\n==================== K3.1 R-LENS BENCH [%s] (%u tok, warmup=%u, slots=%u/L) ====================\n",
           pname, tokens, warmup, slots);
    for (int i = 0; i < n_arms; i++) {
        if (!run_arm(engine, state_path, first_tok, &arms[i], warmup, tokens, &results[i], err, sizeof(err))) {
            fprintf(stderr, "arm %s failed: %s\n", arms[i].name, err);
            return 1;
        }
    }

    bool all_ok = true;
    printf("  --- PARITY & PAIRED DELTA vs %s (ref arm #%d) ---\n", results[ref_idx].name, ref_idx);
    for (int i = 0; i < n_arms; i++) {
        if (i == ref_idx) continue;
        if (!check_exact(&results[ref_idx], &results[i])) all_ok = false;
    }

    if (csv_path) {
        FILE *cf = fopen(csv_path, "w");
        if (cf) {
            fprintf(cf, "prompt,warmup,arm,order_idx,tok_idx,tok_id,tok_ms\n");
            for (int i = 0; i < n_arms; i++) {
                for (uint32_t t = 0u; t < results[i].n_tokens; t++) {
                    fprintf(cf, "%s,%u,%s,%d,%u,%u,%.4f\n",
                            pname, warmup, results[i].name, i, t,
                            results[i].tokens[t], results[i].tok_ms[t]);
                }
            }
            fclose(cf);
            printf("[CSV] wrote %s\n", csv_path);
        }
    }

    for (int i = 0; i < n_arms; i++) {
        free(results[i].tokens);
        free(results[i].tok_ms);
    }
    k3_engine_destroy(engine);
    k3_tokenizer_destroy(tok);
    return all_ok ? 0 : 3;
}

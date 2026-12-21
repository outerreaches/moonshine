#include "k3_engine.h"
#include "k3_rlens_math.h"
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
    } else if (prompt_id == 4) {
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
    } else if (prompt_id == 5) {
        *out_name = "req_cpp_slab_alloc";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Design a lock-free thread-caching slab allocator in C++20 for fixed-size 64B to 4KiB "
            "objects on NUMA Linux servers. Detail per-thread magazine refill/drain watermarks, "
            "remote-free intrusive MPSC transfer lists using tagged pointers, hugepage span metadata "
            "lookup without global mutexes, and memory-order proofs preventing use-after-reclaim races.");
    } else if (prompt_id == 6) {
        *out_name = "req_sql_mvcc_vacuum";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Analyze multi-version concurrency control (MVCC) storage architectures comparing PostgreSQL "
            "append-only heap tuples with MySQL InnoDB undo-log rollback segments. Explain snapshot "
            "isolation visibility rules, write-skew anomalies, Serializable Snapshot Isolation (SSI) "
            "SIREAD lock tracking, transaction ID wraparound freezing, and autovacuum bloat mitigation "
            "under heavy hot-key updates.");
    } else if (prompt_id == 7) {
        *out_name = "req_tls13_handshake";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Walk through the complete TLS 1.3 (RFC 8446) 1-RTT and 0-RTT PSK handshake state machines "
            "and HKDF-Expand-Label key schedule. Derive exact transcript hash inputs for Early Secret, "
            "Handshake Secret, and Master Secret, explain why 0-RTT early data lacks forward secrecy and "
            "is vulnerable to replay attacks, and specify concrete server-side anti-replay defenses.");
    } else if (prompt_id == 8) {
        *out_name = "req_llvm_regalloc";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Explain modern SSA-based register allocation comparing Chaitin-Briggs graph coloring, "
            "linear scan with live-interval splitting, and LLVM's greedy priority-queue allocator. "
            "Detail live-range splitting around hot loops, rematerialization of cheap constants, "
            "register coalescing tradeoffs, and how ABI callee-saved spill placement minimizes prolog overhead.");
    } else if (prompt_id == 9) {
        *out_name = "req_linux_iouring";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Write a deep systems architecture guide for building a zero-copy NVMe storage engine on "
            "Linux io_uring with O_DIRECT, registered fixed buffers, fixed files, SQPOLL kernel threads, "
            "and NVMe passthrough commands. Analyze submission-queue memory barriers, CQE batch draining, "
            "I/O queue-depth saturation curves, and failure handling for partial short reads at EOF.");
    } else if (prompt_id == 10) {
        *out_name = "req_gpu_wmma_sched";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Design a high-utilization RDNA 3.5 / gfx1151 Wave32 BF16/MXFP4 matrix-multiplication kernel "
            "using WMMA 16x16x16 instructions, LDS double-buffering with XOR bank-conflict swizzling, "
            "and micro-scaled E8M0 block dequantization in registers. Analyze VGPR occupancy limits, "
            "unified LPDDR5X memory bandwidth balance, and small-M GEMV versus GEMM dispatch thresholds.");
    } else if (prompt_id == 11) {
        *out_name = "req_net_quic_cc";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Compare CUBIC, BBRv2, and BBRv3 congestion control inside QUIC (RFC 9000 / RFC 9002) over "
            "high-BDP paths with intermittent tail loss and bufferbloat. Explain packet-number spaces, "
            "ACK-eliciting Probe Timeout (PTO) recovery, ECN-CE proportional rate reduction, pacing "
            "burst budgets, and stream head-of-line isolation during connection migration.");
    } else if (prompt_id == 12) {
        *out_name = "req_k8s_scheduler_json";
        *out_sys = kSysJson;
        snprintf(user_buf, buf_sz,
            "Specify a deterministic distributed job-placement API using strict JSON Schema for "
            "heterogeneous APU/GPU clusters with USB4 RDMA/TCP links, NVMe weight-residency locality "
            "constraints, and zero-swap memory admission guards. Include schema definitions for "
            "PlacementRequest, NodeCapacitySnapshot, and PreemptionDecision plus two worked examples.");
    } else if (prompt_id == 13) {
        *out_name = "fresh_py_async_dag";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Implement in Python 3.12 (using asyncio.TaskGroup and typing.Protocol) a deterministic "
            "directed-acyclic-graph (DAG) workflow executor supporting bounded concurrency semaphores, "
            "cooperative cancellation scopes, exponential backoff retries with jitter, idempotency "
            "checkpoints, and OpenTelemetry span propagation across fan-out/fan-in edges.");
    } else if (prompt_id == 14) {
        *out_name = "fresh_ts_ledger_tools";
        *out_sys = kSysJson;
        snprintf(user_buf, buf_sz,
            "Design a TypeScript double-entry financial ledger reconciliation service and its OpenAI "
            "tool-calling catalog. Provide strict JSON Schema tool definitions for post_journal_entry, "
            "reconcile_settlement_batch, and issue_compensating_reversal, including idempotency-key "
            "invariants, currency minor-unit validation, error codes, and two multi-tool call traces.");
    } else if (prompt_id == 15) {
        *out_name = "fresh_rust_ebpf_xdp";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Architect a Linux XDP/eBPF packet-filtering pipeline written in Rust (Aya) to mitigate "
            "volumetric TCP SYN floods at 40 Gbps line rate. Detail stateless SYN-cookie generation "
            "with SipHash-2-4, per-CPU BPF hash maps for rate-limit token buckets, BPF verifier "
            "bounds-checking constraints, ring-buffer drop telemetry, and zero-downtime program swaps.");
    } else if (prompt_id == 16) {
        *out_name = "fresh_prose_venice_arsenale";
        *out_sys = kSysHist;
        snprintf(user_buf, buf_sz,
            "Write a detailed historical and institutional analysis of the 15th-century Venetian "
            "Arsenale and the state-operated Muda galley convoy system. Examine standardized "
            "hull-component stockpiling, moving-line outfitting along the canal, guild labor "
            "organization, the incanto auction of merchant galleys, commenda equity partnerships, "
            "and how maritime risk-sharing underpinned Venice's Mediterranean trade dominance.");
    } else if (prompt_id == 17) {
        *out_name = "fresh_math_cheeger_spectral";
        *out_sys = "You are a research mathematician writing rigorous, self-contained proofs.";
        snprintf(user_buf, buf_sz,
            "State and prove both sides of Cheeger's inequality relating the edge expansion "
            "(conductance) h(G) of a finite d-regular graph to the second smallest eigenvalue "
            "lambda_2 of its normalized Laplacian. Include the Rayleigh-quotient sweep-cut "
            "construction, verify tightness on the n-cycle C_n, and explain the connection to "
            "rapid mixing of lazy random walks on Ramanujan expander families.");
    } else if (prompt_id == 18) {
        *out_name = "fresh_multilang_zk_proofs";
        *out_sys = "You are a multilingual cryptography educator fluent in French, German, and Japanese.";
        snprintf(user_buf, buf_sz,
            "Explain the core intuition of succinct non-interactive zero-knowledge proofs (zk-SNARKs), "
            "arithmetic circuits (R1CS vs PLONKish gates), polynomial commitments (KZG vs FRI), and "
            "trusted-setup ceremonies in three separate sections: first in French, second in German, "
            "and third in Japanese, preserving technical precision across all three languages.");
    } else if (prompt_id == 19) {
        *out_name = "fresh_sql_olap_parquet";
        *out_sys = kSysEng;
        snprintf(user_buf, buf_sz,
            "Compare vectorized columnar execution engines (DuckDB and ClickHouse) scanning Apache "
            "Parquet row groups on local NVMe arrays. Detail dictionary/RLE/delta-bitpack decoding, "
            "zone-map min/max pruning, late materialization with selection vectors, SIMD bloom-filter "
            "pushdown from hash joins, and external grace-hash spill-to-disk when memory pressure spikes.");
    } else if (prompt_id == 20) {
        *out_name = "fresh_bio_prime_editing";
        *out_sys = "You are a molecular genetics specialist writing rigorous technical reviews.";
        snprintf(user_buf, buf_sz,
            "Provide a mechanistic comparison of CRISPR-Cas9 homology-directed repair (HDR), cytosine "
            "and adenine base editors (CBE/ABE), and prime editing (PE2 through PE5max). Explain "
            "pegRNA primer-binding-site and reverse-transcriptase template design, 3'-flap resolution, "
            "DNA mismatch-repair (MMR) inhibition via dominant-negative MLH1dn, and genome-wide "
            "off-target profiling methods such as CIRCLE-seq and nDigenome-seq.");
    } else if (prompt_id == 21) {
        *out_name = "fresh_tools_sre_incident";
        *out_sys = kSysJson;
        snprintf(user_buf, buf_sz,
            "Build a complete OpenAI function-calling tool specification in strict JSON Schema for "
            "an autonomous SRE incident-triage copilot. Define four tools (query_promql_range, "
            "correlate_trace_anomalies, shift_canary_traffic, and open_postmortem_draft) with tight "
            "enum/pattern constraints, blast-radius guardrails, and a realistic 4-step tool transcript "
            "resolving a regional DNS resolver cache-poisoning spike.");
    } else {
        *out_name = "fresh_long_geo_sql_rfc";
        *out_sys = kSysEng;
        size_t pos = 0u;
        pos += (size_t)snprintf(user_buf + pos, buf_sz - pos,
            "Review the following multi-region distributed SQL engine design RFC across all sections, "
            "then synthesize the top four correctness hazards and propose concrete protocol fixes "
            "with invariants and quantitative latency budgets.\n\n");
        static const char *kGeoSections[8] = {
            "Section %d — Range Partitioning & Multi-Raft Consensus: Every SQL table is ordered by "
            "primary key and split into 64 MiB contiguous ranges replicated across five availability "
            "zones using Multi-Raft. Each range elects a leaseholder co-located with the Raft leader "
            "so local point reads avoid quorum round-trips when the lease epoch remains valid within "
            "the 250 ms bounded clock-uncertainty interval.\n\n",

            "Section %d — Hybrid Logical Clocks & Commit Wait: Nodes maintain Hybrid Logical Clocks "
            "(HLC) combining physical wall time synchronized via Chrony PTP with a 16-bit logical "
            "counter. Strict serializability under clock skew is enforced via bounded uncertainty "
            "restarts on reads encountering timestamps within [read_ts, read_ts + max_offset] and "
            "optional commit-wait before acknowledging externally visible writes across regions.\n\n",

            "Section %d — Parallel Commits & Transaction Record Pipelining: To cut multi-range "
            "distributed transaction latency from two consensus RTTs to one, coordinators write "
            "staging transaction records containing all intent keys concurrently with write intents. "
            "Once every intent replicates and the staging record reaches quorum, the transaction is "
            "implicitly committed and returns to the client while asynchronous resolution flips the "
            "status bit and cleans up intent pointers.\n\n",

            "Section %d — Follower Reads & Closed Timestamps: Analytical queries tolerant of "
            "bounded staleness read from the nearest regional follower at timestamp (now - 3s). "
            "Leaseholders periodically advance closed timestamps after confirming no future write "
            "can be assigned an earlier HLC, broadcasting side-transport updates every 200 ms so "
            "followers serve snapshot reads locally without contacting cross-continental leaders.\n\n",

            "Section %d — Lock-Free Schema Changes & Online Backfills: DDL operations progress "
            "through four leased states (ABSENT, DELETE_ONLY, WRITE_ONLY, PUBLIC) guaranteeing that "
            "at most two adjacent schema versions coexist in the cluster at any instant. Index "
            "backfills scan historical MVCC snapshots in bounded 8 MiB batches throttled by replica "
            "admission control to keep OLTP p99 latency under 15 ms.\n\n",

            "Section %d — Pebble LSM Compaction & Write-Stall Guardrails: Each storage node persists "
            "MVCC keys inside a Pebble LSM tree with bloom filters per 64 KiB SSTable block and "
            "L0 sublevel compaction. When L0 file counts exceed 24 or pending compaction debt passes "
            "4 GiB, foreground writes enter smooth token-bucket pacing rather than abrupt stalls, "
            "preventing cascading Raft election timeouts.\n\n",

            "Section %d — Distributed Cost-Based Optimizer & Vectorized Flows: The SQL planner uses "
            "HyperLogLog distinct-count sketches and equi-depth histograms refreshed automatically "
            "after 20 percent table mutation. Execution compiles physical plans into columnar "
            "1024-row batch operators streamed over gRPC with adaptive spill-to-disk hash joins "
            "and memory-account budgets enforced per session.\n\n",

            "Section %d — Disaster Recovery, Incremental Backups & PITR: Cluster-wide backups "
            "export consistent MVCC revision ranges directly from SSTable iterators to S3-compatible "
            "object stores with SHA-256 manifest verification. Point-in-time recovery replays "
            "changefeed-archived intent deltas to any microsecond boundary inside the 7-day GC TTL "
            "window while validating foreign-key integrity post-restore.\n\n"
        };
        for (int s = 0; s < 18 && pos + 700u < buf_sz; s++) {
            pos += (size_t)snprintf(user_buf + pos, buf_sz - pos, kGeoSections[s % 8], s + 1);
        }
        snprintf(user_buf + pos, buf_sz - pos,
            "Identify the top four coupled correctness hazards across Sections 1-18 (focusing on "
            "parallel-commit recovery, HLC skew, closed timestamps, and schema transitions) and "
            "give exact invariants and quantitative bounds.");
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
        else if (strncmp(tok, "r1qd=", 5) == 0) out->cfg.r1_qd = (uint32_t)strtoul(tok + 5, NULL, 10);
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
        else if (strncmp(tok, "r1first=", 8) == 0) out->cfg.r1_first = (atoi(tok + 8) != 0);
        else if (strncmp(tok, "dlfu=", 5) == 0) out->dlfu_hl = strtof(tok + 5, NULL);
        else return false;
    }
    return true;
}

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

/* Build a genuine chat-templated natural-text prompt of exact target length
 * target_tokens (within [target_tokens-2, target_tokens]) by binary-searching
 * UTF-8 character span length inside corpus_text starting at byte_offset. */
static bool build_corpus_chat_prompt(k3_tokenizer *tok,
                                     const char *corpus_text,
                                     size_t corpus_len,
                                     size_t byte_offset,
                                     uint32_t target_tokens,
                                     k3_token_buffer *out,
                                     char *err,
                                     size_t err_sz) {
    static const char *kSys =
        "You are a principal systems engineer providing thorough, concrete architectural reviews.";
    static const char *kLead =
        "Read the following technical text carefully, then write a comprehensive multi-section "
        "engineering analysis covering core mechanisms, scaling bottlenecks, correctness invariants, "
        "and concrete failure modes.\n\n";
    if (!corpus_text || corpus_len == 0u) {
        snprintf(err, err_sz, "empty corpus");
        return false;
    }
    if (byte_offset >= corpus_len) byte_offset %= corpus_len;
    while (byte_offset < corpus_len && ((unsigned char)corpus_text[byte_offset] & 0xc0u) == 0x80u) {
        byte_offset++;
    }
    const size_t avail = corpus_len - byte_offset;
    const size_t lead_len = strlen(kLead);
    char *buf = (char *)malloc(lead_len + avail + 64u);
    if (!buf) { snprintf(err, err_sz, "OOM"); return false; }

    size_t lo = 0u, hi = avail;
    if (hi > (size_t)target_tokens * 8u) hi = (size_t)target_tokens * 8u;
    size_t best_len = 0u;
    k3_token_buffer best_tb = {0};
    for (int it = 0; it < 20 && lo <= hi; ++it) {
        size_t mid = lo + (hi - lo) / 2u;
        while (mid > lo && ((unsigned char)corpus_text[byte_offset + mid] & 0xc0u) == 0x80u) {
            mid--;
        }
        memcpy(buf, kLead, lead_len);
        memcpy(buf + lead_len, corpus_text + byte_offset, mid);
        buf[lead_len + mid] = '\0';
        k3_token_buffer tmp = {0};
        if (!encode_prompt(tok, kSys, buf, true, "high", &tmp, err, err_sz)) {
            k3_token_buffer_free(&best_tb);
            free(buf);
            return false;
        }
        if (tmp.count <= target_tokens) {
            k3_token_buffer_free(&best_tb);
            best_tb = tmp;
            best_len = mid;
            if (tmp.count == target_tokens) break;
            lo = mid + 1u;
        } else {
            k3_token_buffer_free(&tmp);
            if (mid == 0u) break;
            hi = mid - 1u;
        }
    }
    (void)best_len;
    free(buf);
    if (best_tb.count == 0u) {
        snprintf(err, err_sz, "failed to fit corpus prompt to %u tokens", target_tokens);
        return false;
    }
    *out = best_tb;
    return true;
}

typedef struct {
    char                   name[96];
    k3_rlens_mode          mode;
    uint32_t               r1_qd_req;
    float                  dlfu_hl;
    uint32_t               turn;
    uint32_t               prompt_tokens;
    uint32_t               start_pos;
    uint32_t               end_pos;
    uint32_t               first_tok;
    double                 ttft_s;
    k3_engine_prefill_stats prefill_stats;
    uint32_t               n_tokens;
    uint32_t              *tokens;
    double                *tok_ms;
    double                 wall_s;
    double                 total_s;
    double                 p50_ms;
    double                 p95_ms;
    double                 max_ms;
    k3_rlens_stats         stats;
    k3_engine_state_digest digest;
    long                   vmswap_kb;
} arm_result;

typedef struct {
    FILE       *fp;
    const char *build_tag;
    const char *cache_mode;
    const char *prompt_name;
    int         prompt_id;
    int         order_idx;
    uint32_t    every_n;
} delta_ctx;

static void write_delta_row(const delta_ctx *dc,
                            const arm_result *res,
                            uint32_t step_n,
                            double elapsed_s,
                            const k3_rlens_stats *s) {
    if (!dc || !dc->fp) return;
    const uint64_t r0_dem = (s->demand_read_bytes >= s->r1_demand_read_bytes)
                                ? (s->demand_read_bytes - s->r1_demand_read_bytes) : 0u;
    const uint64_t r0_tot = r0_dem + s->r0_pf_false_bytes;
    const uint64_t r1_flw = s->r1_stats_available
                                ? (s->r1_flw_demand_bytes + s->r1_flw_pf_read_bytes)
                                : (s->r1_demand_read_bytes + s->r1_pf_false_bytes);
    const char *turn_type = (res->turn == 1u) ? "initial" : "linked_followup";
    fprintf(dc->fp,
            "%s,%s,%s,%s,%d,%u,%s,%d,%u,%u,%.6f,"
            "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
            "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.6f,%.6f,%.6f\n",
            dc->build_tag, dc->cache_mode, turn_type, dc->prompt_name, dc->prompt_id,
            res->turn, res->name, dc->order_idx, step_n, res->start_pos + step_n, elapsed_s,
            (unsigned long long)r0_dem, (unsigned long long)s->r0_pf_false_bytes, (unsigned long long)r0_tot,
            (unsigned long long)s->r1_demand_read_bytes, (unsigned long long)s->r1_flw_demand_bytes,
            (unsigned long long)s->r1_flw_pf_read_bytes, (unsigned long long)s->r1_flw_pf_matched_bytes,
            (unsigned long long)s->r1_flw_pf_false_bytes, (unsigned long long)r1_flw,
            (unsigned long long)s->cache_admissions, (unsigned long long)s->cache_evictions,
            (unsigned long long)s->r0_pf_submitted, (unsigned long long)s->r0_pf_matched,
            (unsigned long long)s->r0_pf_wait_count,
            (unsigned long long)s->r1_flw_pf_submitted, (unsigned long long)s->r1_flw_pf_matched,
            (unsigned long long)s->r1_flw_pf_wait_count,
            s->pf_wait_s, s->r1_flw_pf_wait_s, s->ep_peer_wait_s);
    fflush(dc->fp);
}

static bool run_decode_turn(k3_engine *engine,
                            const bench_arm *arm,
                            uint32_t turn,
                            uint32_t prompt_tokens,
                            uint32_t start_pos,
                            double ttft_s,
                            uint32_t first_tok,
                            uint32_t max_tokens,
                            const delta_ctx *dctx,
                            arm_result *res,
                            uint32_t *out_last_tok,
                            char *err,
                            size_t err_sz) {
    memset(res, 0, sizeof(*res));
    memcpy(res->name, arm->name, sizeof(res->name) - 1u);
    res->name[sizeof(res->name) - 1u] = '\0';
    res->mode = arm->cfg.mode;
    res->r1_qd_req = (arm->cfg.mode == K3_RLENS_OFF) ? 0u : arm->cfg.r1_qd;
    res->dlfu_hl = arm->dlfu_hl;
    res->turn = turn;
    res->prompt_tokens = prompt_tokens;
    res->start_pos = start_pos;
    res->ttft_s = ttft_s;
    res->first_tok = first_tok;
    res->tokens = (uint32_t *)calloc(max_tokens ? max_tokens : 1u, sizeof(uint32_t));
    res->tok_ms = (double *)calloc(max_tokens ? max_tokens : 1u, sizeof(double));
    if (!res->tokens || !res->tok_ms) {
        snprintf(err, err_sz, "OOM");
        return false;
    }

    if (!k3_engine_rlens_configure(engine, &arm->cfg, err, err_sz)) return false;
    k3_engine_rlens_reset_stats(engine);

    uint32_t cur = first_tok;
    double ckpt_overhead_s = 0.0;
    const double t0 = now_s();
    for (uint32_t i = 0u; i < max_tokens; i++) {
        uint32_t nxt = 0u;
        float val = 0.0f;
        const double ts0 = now_s();
        if (!k3_engine_forward_token(engine, cur, &nxt, &val, err, err_sz)) return false;
        res->tok_ms[res->n_tokens] = (now_s() - ts0) * 1e3;
        res->tokens[res->n_tokens++] = nxt;
        cur = nxt;
        if (dctx && dctx->fp && dctx->every_n > 0u &&
            (res->n_tokens % dctx->every_n) == 0u &&
            res->n_tokens < max_tokens &&
            nxt != K3_TOKEN_EOS && nxt != K3_TOKEN_END_OF_MSG) {
            const double tc0 = now_s();
            if (!k3_engine_rlens_sync_ep_stats(engine, err, err_sz)) return false;
            k3_rlens_stats snap;
            k3_engine_rlens_get_stats(engine, &snap);
            write_delta_row(dctx, res, res->n_tokens, (tc0 - t0) - ckpt_overhead_s, &snap);
            ckpt_overhead_s += (now_s() - tc0);
        }
        if (nxt == K3_TOKEN_EOS || nxt == K3_TOKEN_END_OF_MSG) break;
    }
    res->wall_s = (now_s() - t0) - ckpt_overhead_s;
    res->total_s = res->ttft_s + res->wall_s;
    if (out_last_tok) *out_last_tok = cur;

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

    if (!k3_engine_rlens_sync_ep_stats(engine, err, err_sz)) return false;
    k3_engine_rlens_get_stats(engine, &res->stats);
    if (dctx && dctx->fp && dctx->every_n > 0u) {
        write_delta_row(dctx, res, res->n_tokens, res->wall_s, &res->stats);
    }
    if (!k3_engine_get_state_digest(engine, &res->digest, err, err_sz)) return false;
    res->end_pos = res->digest.token_position;
    res->vmswap_kb = read_proc_kb("VmSwap:");

    const k3_rlens_stats *s = &res->stats;
    const double tps = res->n_tokens / (res->wall_s > 0.0 ? res->wall_s : 1.0);
    const double ms_tok = (res->wall_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double hit_pct = s->demand_accesses ? 100.0 * (double)s->demand_hits / (double)s->demand_accesses : 0.0;
    const uint64_t r0_dem = (s->demand_read_bytes >= s->r1_demand_read_bytes)
                                ? (s->demand_read_bytes - s->r1_demand_read_bytes) : 0u;
    const uint64_t r0_tot = r0_dem + s->r0_pf_false_bytes;
    const uint64_t r1_tot_est = s->r1_demand_read_bytes + s->r1_pf_false_bytes;
    const uint64_t r1_flw_tot = s->r1_stats_available
                                    ? (s->r1_flw_demand_bytes + s->r1_flw_pf_read_bytes)
                                    : r1_tot_est;
    const uint64_t total_phys = r0_tot + r1_flw_tot;
    const double amp_self = s->demand_read_bytes ? (double)total_phys / (double)s->demand_read_bytes : 1.0;
    const double skew_r0_r1 = r1_flw_tot ? (double)r0_tot / (double)r1_flw_tot : 0.0;
    const double io_dem = (s->io_wait_demand_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double io_pf = (s->pf_wait_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double peer_ms = (s->ep_peer_wait_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);
    const double flw_w_ms = (s->r1_flw_pf_wait_s * 1e3) / (res->n_tokens ? res->n_tokens : 1u);

    printf("  [T%u %u..%u] %-26s | ttft=%5.2fs tot=%6.2fs | %.4f t/s | mean=%6.1f p50=%6.1f p95=%6.1f max=%6.1f ms | "
           "hit=%5.2f%% | r0pf=%llu/%llu(rdy1=%llu w=%llu) r1pf=%llu/%llu[flw=%llu/%llu rdy1=%llu w=%llu(%.2fms) neg=%u] | "
           "amp_self=%.4fx (r0=%.1fM[f=%.1fM] r1=%.1fM[flw=%.1fM f=%.1fM] skew=%.2fx) | "
           "io=%.1f+%.1f peer=%.1f | c(a=%llu e=%llu f=%llu pe=%llu pf=%llu) | swap=%ldkB\n",
           turn, res->start_pos, res->end_pos,
           res->name, res->ttft_s, res->total_s, tps, ms_tok, res->p50_ms, res->p95_ms, res->max_ms, hit_pct,
           (unsigned long long)s->r0_pf_matched, (unsigned long long)s->r0_pf_submitted,
           (unsigned long long)s->r0_pf_ready_at_first_check, (unsigned long long)s->r0_pf_wait_count,
           (unsigned long long)s->r1_pf_matched, (unsigned long long)s->r1_pf_submitted,
           (unsigned long long)s->r1_flw_pf_matched, (unsigned long long)s->r1_flw_pf_submitted,
           (unsigned long long)s->r1_flw_pf_ready_at_first_check, (unsigned long long)s->r1_flw_pf_wait_count,
           flw_w_ms, s->r1_pf_negotiated,
           amp_self,
           (double)r0_tot / (1024.0 * 1024.0), (double)s->r0_pf_false_bytes / (1024.0 * 1024.0),
           (double)r1_tot_est / (1024.0 * 1024.0), (double)r1_flw_tot / (1024.0 * 1024.0),
           (double)(s->r1_stats_available ? s->r1_flw_pf_false_bytes : s->r1_pf_false_bytes) / (1024.0 * 1024.0),
           skew_r0_r1,
           io_dem, io_pf, peer_ms,
           (unsigned long long)s->cache_admissions, (unsigned long long)s->cache_evictions,
           (unsigned long long)s->cache_filtered_misses,
           (unsigned long long)s->cache_evictions_prefill_victim,
           (unsigned long long)s->cache_filtered_prefill_victim,
           res->vmswap_kb);
    fflush(stdout);
    return true;
}

static bool run_arm(k3_engine *engine, const char *state_path,
                    const k3_token_buffer *real_prompt,
                    const k3_token_buffer *primer_prompt,
                    const k3_token_buffer *followup_prompt,
                    uint32_t first_tok,
                    const bench_arm *arm, uint32_t warmup_tokens, uint32_t max_tokens,
                    const delta_ctx *dctx,
                    arm_result *res_t1, arm_result *res_t2,
                    char *err, size_t err_sz) {
    if (!k3_engine_set_cache_dlfu(engine, arm->dlfu_hl)) {
        snprintf(err, err_sz, "set_cache_dlfu failed");
        return false;
    }
    if (!k3_engine_reset_state(engine, true, err, err_sz)) return false;

    if (primer_prompt != NULL) {
        k3_rlens_config off_cfg;
        memset(&off_cfg, 0, sizeof(off_cfg));
        off_cfg.mode = K3_RLENS_OFF;
        off_cfg.qd = 1u;
        off_cfg.d05_boundary_tau = 100.0f;
        off_cfg.parity_hash = false;
        if (!k3_engine_rlens_configure(engine, &off_cfg, err, err_sz)) return false;
        uint32_t p_tok = 0u;
        float p_val = 0.0f;
        k3_engine_prefill_stats p_ps;
        if (!k3_engine_forward_range(engine, primer_prompt->data, (uint32_t)primer_prompt->count,
                                     &p_tok, &p_val, &p_ps, err, err_sz)) {
            return false;
        }
        if (!k3_engine_reset_state(engine, false, err, err_sz)) return false;
    }

    uint32_t cur = first_tok;
    uint32_t prompt_tokens = 0u;
    double ttft_s = 0.0;
    uint32_t start_pos = 0u;
    if (real_prompt != NULL) {
        k3_rlens_config off_cfg;
        memset(&off_cfg, 0, sizeof(off_cfg));
        off_cfg.mode = K3_RLENS_OFF;
        off_cfg.qd = 1u;
        off_cfg.d05_boundary_tau = 100.0f;
        off_cfg.parity_hash = false;
        if (!k3_engine_rlens_configure(engine, &off_cfg, err, err_sz)) return false;
        float pval = 0.0f;
        k3_engine_prefill_stats ps;
        prompt_tokens = (uint32_t)real_prompt->count;
        const double tp0 = now_s();
        if (!k3_engine_forward_range(engine, real_prompt->data, (uint32_t)real_prompt->count,
                                     &cur, &pval, &ps, err, err_sz)) {
            return false;
        }
        ttft_s = now_s() - tp0;
        start_pos = prompt_tokens;
    } else {
        k3_engine_state_file_info finfo;
        if (!k3_engine_import_state(engine, state_path, &finfo, err, err_sz)) return false;
        start_pos = finfo.token_position;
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
                start_pos++;
                if (nxt == K3_TOKEN_EOS || nxt == K3_TOKEN_END_OF_MSG) break;
            }
        }
    }

    uint32_t last_t1 = cur;
    if (!run_decode_turn(engine, arm, 1u, prompt_tokens, start_pos, ttft_s, cur, max_tokens,
                         dctx, res_t1, &last_t1, err, err_sz)) {
        return false;
    }

    if (followup_prompt != NULL && res_t2 != NULL) {
        /* Linked conversational follow-up: NO causal reset and NO cache reset!
         * Feed the last assistant token + follow-up turn prompt in place. */
        k3_rlens_config off_cfg;
        memset(&off_cfg, 0, sizeof(off_cfg));
        off_cfg.mode = K3_RLENS_OFF;
        off_cfg.qd = 1u;
        off_cfg.d05_boundary_tau = 100.0f;
        off_cfg.parity_hash = false;
        if (!k3_engine_rlens_configure(engine, &off_cfg, err, err_sz)) return false;

        uint32_t *ftoks = (uint32_t *)malloc((followup_prompt->count + 1u) * sizeof(uint32_t));
        if (!ftoks) { snprintf(err, err_sz, "OOM"); return false; }
        const size_t skip_eom = (last_t1 == K3_TOKEN_END_OF_MSG &&
                                 followup_prompt->count > 0u &&
                                 followup_prompt->data[0] == K3_TOKEN_END_OF_MSG) ? 1u : 0u;
        ftoks[0] = last_t1;
        memcpy(ftoks + 1u, followup_prompt->data + skip_eom,
               (followup_prompt->count - skip_eom) * sizeof(uint32_t));
        const uint32_t flen = (uint32_t)(followup_prompt->count - skip_eom) + 1u;
        uint32_t fcur = 0u;
        float fval = 0.0f;
        k3_engine_prefill_stats fps;
        const double tf0 = now_s();
        const bool fok = k3_engine_forward_range(engine, ftoks, flen, &fcur, &fval, &fps, err, err_sz);
        const double f_ttft = now_s() - tf0;
        free(ftoks);
        if (!fok) return false;

        const uint32_t t2_start = res_t1->end_pos + flen;
        uint32_t last_t2 = fcur;
        if (!run_decode_turn(engine, arm, 2u, flen, t2_start, f_ttft, fcur, max_tokens,
                             dctx, res_t2, &last_t2, err, err_sz)) {
            return false;
        }
    }
    return true;
}

static uint64_t arm_total_phys_bytes(const k3_rlens_stats *s, uint64_t *out_r0, uint64_t *out_r1) {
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

static double student_t_95_two_sided(int df) {
    static const double kT95[31] = {
        0.0, 12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
        2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
        2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423
    };
    if (df <= 0) return 0.0;
    if (df <= 30) return kT95[df];
    return 1.96;
}

typedef struct {
    bool     ok;
    bool     parity_ok;
    bool     telemetry_ok;
    bool     budget_ok;
    uint32_t tok_mm;
    bool     state5_ok;
    bool     r_id_ok;
    bool     w_ok;
    bool     l_ok;
    double   amp_self;
    double   amp_vs_off;
    double   r0_amp_vs_off;
    double   r1_amp_vs_off;
} parity_check_out;

static bool check_exact_detail(const arm_result *ref, const arm_result *cand,
                               double budget_cap, parity_check_out *out) {
    uint32_t mm = 0u;
    if (ref->first_tok != cand->first_tok) mm += 10000u;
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
    const bool r_id_ok = (ref->stats.route_ids_fnv64 == cand->stats.route_ids_fnv64);
    const bool w_ok = (ref->stats.weight_fnv64 == cand->stats.weight_fnv64);
    const bool l_cnt_ok = (ref->stats.logit_hash_count == ref->n_tokens &&
                           cand->stats.logit_hash_count == cand->n_tokens);
    const bool l_ok = l_cnt_ok && (ref->stats.logit_fnv64 == cand->stats.logit_fnv64);
    const bool h_step = same_policy
        ? (r_id_ok &&
           ref->stats.route_fnv64 == cand->stats.route_fnv64 &&
           w_ok &&
           ref->stats.cache_fnv64 == cand->stats.cache_fnv64 &&
           l_ok)
        : (r_id_ok && w_ok && l_ok);
    const bool m_ok = same_policy
        ? ((ref->stats.demand_misses == cand->stats.demand_misses) &&
           (ref->stats.demand_read_bytes == cand->stats.demand_read_bytes))
        : true;
    /* Guard against silent fallback or telemetry drift in EP=2 mode. */
    bool telemetry_ok = true;
    if (ep_mode) {
        const k3_rlens_stats *cs = &cand->stats;
        const uint64_t r1_est = cs->r1_demand_read_bytes + cs->r1_pf_false_bytes;
        const uint64_t r1_flw = cs->r1_flw_demand_bytes + cs->r1_flw_pf_read_bytes;
        if (cs->r1_stats_available != 1u ||
            r1_est != r1_flw ||
            cs->r1_flw_pf_read_bytes != cs->r1_flw_pf_matched_bytes + cs->r1_flw_pf_false_bytes) {
            telemetry_ok = false;
        }
        if (cand->r1_qd_req > 0u) {
            if (cs->r1_pf_negotiated != 1u ||
                cs->r1_pf_submitted == 0u ||
                cs->r1_flw_pf_submitted != cs->r1_pf_submitted) {
                telemetry_ok = false;
            }
        }
    }
    uint64_t ref_r0 = 0u, ref_r1 = 0u, cand_r0 = 0u, cand_r1 = 0u;
    const uint64_t ref_tot = arm_total_phys_bytes(&ref->stats, &ref_r0, &ref_r1);
    const uint64_t cand_tot = arm_total_phys_bytes(&cand->stats, &cand_r0, &cand_r1);
    const double amp_self = cand->stats.demand_read_bytes
                                ? (double)cand_tot / (double)cand->stats.demand_read_bytes : 1.0;
    const double amp_vs_off = ref_tot ? (double)cand_tot / (double)ref_tot : 1.0;
    const double r0_amp = ref_r0 ? (double)cand_r0 / (double)ref_r0 : 1.0;
    const double r1_amp = ref_r1 ? (double)cand_r1 / (double)ref_r1 : 1.0;
    const double gain_pct = ((ref->wall_s / cand->wall_s) - 1.0) * 100.0;
    const double saved_s = ref->wall_s - cand->wall_s;
    const double saved_ms = saved_s * 1e3 / (double)(n ? n : 1u);
    const double p95_delta = cand->p95_ms - ref->p95_ms;
    const bool parity_ok = (mm == 0u && h_state && h_step && m_ok);
    const bool budget_ok = (cand == ref) || (amp_vs_off <= budget_cap + 1e-7);
    const bool ok = (parity_ok && telemetry_ok);
    if (out) {
        out->ok = ok;
        out->parity_ok = parity_ok;
        out->telemetry_ok = telemetry_ok;
        out->budget_ok = budget_ok;
        out->tok_mm = mm;
        out->state5_ok = h_state;
        out->r_id_ok = r_id_ok;
        out->w_ok = w_ok;
        out->l_ok = l_ok;
        out->amp_self = amp_self;
        out->amp_vs_off = amp_vs_off;
        out->r0_amp_vs_off = r0_amp;
        out->r1_amp_vs_off = r1_amp;
    }
    if (cand != ref || !telemetry_ok) {
        printf("    -> [T%u] %-26s | %s | gain=%+6.2f%% (%+6.2fs / %+6.1f ms/tok) | dp95=%+6.1fms | "
               "amp(self=%.4fx vs_off=%.4fx r0=%.4fx r1=%.4fx) | "
               "tok=%u/%u state5=%s r_id=%s w=%s l=%s[%llu/%u] telem=%s budget=%s\n",
               cand->turn, cand->name, ok ? "EXACT PASS" : "EXACT FAIL", gain_pct, saved_s, saved_ms, p95_delta,
               amp_self, amp_vs_off, r0_amp, r1_amp,
               mm, ref->n_tokens, h_state ? "OK" : "DIFF",
               r_id_ok ? "OK" : "DIFF", w_ok ? "OK" : "DIFF", l_ok ? "OK" : "DIFF",
               (unsigned long long)cand->stats.logit_hash_count, cand->n_tokens,
               telemetry_ok ? "OK" : "FAIL!",
               budget_ok ? "OK" : "OVER!");
        fflush(stdout);
    }
    return ok;
}

static void write_summary_row(FILE *sf,
                              const char *build_tag,
                              const char *cache_mode_str,
                              const char *turn_type_str,
                              const char *pname,
                              int pid,
                              int order_idx,
                              const arm_result *r,
                              const parity_check_out *pco) {
    if (!sf) return;
    const k3_rlens_stats *s = &r->stats;
    uint64_t r0_t = 0u, r1_t = 0u;
    (void)arm_total_phys_bytes(s, &r0_t, &r1_t);
    const uint64_t r0_dem = (s->demand_read_bytes >= s->r1_demand_read_bytes)
                                ? (s->demand_read_bytes - s->r1_demand_read_bytes) : 0u;
    const uint64_t r1_est = s->r1_demand_read_bytes + s->r1_pf_false_bytes;
    const uint64_t r1_flw = s->r1_flw_demand_bytes + s->r1_flw_pf_read_bytes;
    const double tps = r->wall_s > 0.0 ? (double)r->n_tokens / r->wall_s : 0.0;
    const double mean_ms = r->n_tokens ? (r->wall_s * 1e3 / (double)r->n_tokens) : 0.0;
    const double hit_pct = s->demand_accesses ? 100.0 * (double)s->demand_hits / (double)s->demand_accesses : 0.0;
    const double skew = r1_t ? (double)r0_t / (double)r1_t : 0.0;
    fprintf(sf,
        "%s,%s,%s,%s,%d,%u,%u,%u,%u,%s,%d,%u,"
        "%.4f,%.4f,%.4f,%u,%.6f,%.3f,%.3f,%.3f,%.3f,%.4f,"
        "%d,%d,%d,%u,%d,%d,%d,%d,%llu,"
        "%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ","
        "%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ","
        "%llu,%llu,%llu,"
        "%llu,%llu,%llu,"
        "%u,%llu,%llu,%llu,"
        "%llu,%llu,%llu,%llu,"
        "%.6f,%.6f,"
        "%llu,%llu,%llu,%llu,"
        "%.6f,%.6f,%.6f,%.6f,%.4f,"
        "%llu,%llu,%llu,%llu,%.6f,"
        "%u,%llu,%llu,%.6f,%.6f,"
        "%llu,%llu,%llu,%llu,%llu,%llu,"
        "%ld\n",
        build_tag, cache_mode_str, turn_type_str, pname, pid, r->turn, r->prompt_tokens, r->start_pos, r->end_pos,
        r->name, order_idx, r->first_tok,
        r->ttft_s, r->wall_s, r->total_s, r->n_tokens, tps, mean_ms, r->p50_ms, r->p95_ms, r->max_ms, hit_pct,
        (int)pco->parity_ok, (int)pco->telemetry_ok, (int)pco->budget_ok, pco->tok_mm, (int)pco->state5_ok,
        (int)pco->r_id_ok, (int)pco->w_ok, (int)pco->l_ok,
        (unsigned long long)s->logit_hash_count,
        r->digest.kda_state_hash, r->digest.kda_conv_hash, r->digest.mla_cache_hash,
        r->digest.dsa_index_cache_hash, r->digest.attn_res_hash,
        s->route_ids_fnv64, s->weight_fnv64, s->logit_fnv64,
        (unsigned long long)r0_dem, (unsigned long long)s->r0_pf_false_bytes, (unsigned long long)r0_t,
        (unsigned long long)s->r1_demand_read_bytes, (unsigned long long)s->r1_pf_false_bytes, (unsigned long long)r1_est,
        s->r1_stats_available, (unsigned long long)s->r1_flw_demand_reads,
        (unsigned long long)s->r1_flw_demand_bytes, (unsigned long long)s->r1_flw_l2_hits,
        (unsigned long long)s->r1_flw_pf_submitted, (unsigned long long)s->r1_flw_pf_matched,
        (unsigned long long)s->r1_flw_pf_ready_at_first_check, (unsigned long long)s->r1_flw_pf_wait_count,
        s->r1_flw_pf_wait_s, s->r1_flw_pf_drain_s,
        (unsigned long long)s->r1_flw_pf_read_bytes, (unsigned long long)s->r1_flw_pf_matched_bytes,
        (unsigned long long)s->r1_flw_pf_false_bytes, (unsigned long long)r1_flw,
        pco->amp_self, pco->amp_vs_off, pco->r0_amp_vs_off, pco->r1_amp_vs_off, skew,
        (unsigned long long)s->r0_pf_submitted, (unsigned long long)s->r0_pf_matched,
        (unsigned long long)s->r0_pf_ready_at_first_check, (unsigned long long)s->r0_pf_wait_count,
        s->pf_wait_s,
        s->r1_pf_negotiated, (unsigned long long)s->r1_pf_submitted, (unsigned long long)s->r1_pf_matched,
        s->io_wait_demand_s, s->ep_peer_wait_s,
        (unsigned long long)s->cache_admissions, (unsigned long long)s->cache_evictions,
        (unsigned long long)s->cache_filtered_misses,
        (unsigned long long)s->cache_evictions_prefill_victim,
        (unsigned long long)s->cache_filtered_prefill_victim,
        (unsigned long long)s->cache_filtered_victim_age_sum,
        r->vmswap_kb);
    fflush(sf);
}

int main(int argc, char **argv) {
    const char *model_root = getenv("MOONSHINE_MODEL");
    const char *calib_out = NULL;
    const char *calib_in = NULL;
    const char *state_path = "/tmp/k3_rlens_audit_state.bin";
    const char *arms_arg = NULL;
    const char *prompts_arg = NULL;
    const char *csv_path = NULL;
    const char *summary_csv_path = NULL;
    const char *delta_csv_path = NULL;
    const char *build_tag = "local";
    const char *order_mode = "cyclic";
    const char *corpus_path = NULL;
    const char *corpus_slices_arg = NULL;
    uint64_t order_seed = UINT64_C(20261220);
    int primer_prompt_id = -1;
    uint32_t primer_corpus_len = 0u;
    size_t primer_corpus_offset = 0u;
    bool linked_followup = false;
    uint32_t checkpoint_every = 0u;
    double budget_cap = 1.02;
    bool strict_budget = false;
    uint16_t slots = 54u;
    uint32_t context = 4096u;
    uint32_t tokens = 64u;
    uint32_t warmup = 0u;
    int prompt_id = 1;
    bool reuse_state = false;
    bool real_prefill = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_root = argv[++i];
        else if (strcmp(argv[i], "--calibrate") == 0 && i + 1 < argc) calib_out = argv[++i];
        else if (strcmp(argv[i], "--calib") == 0 && i + 1 < argc) calib_in = argv[++i];
        else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) state_path = argv[++i];
        else if (strcmp(argv[i], "--arms") == 0 && i + 1 < argc) arms_arg = argv[++i];
        else if (strcmp(argv[i], "--prompts") == 0 && i + 1 < argc) prompts_arg = argv[++i];
        else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_path = argv[++i];
        else if (strcmp(argv[i], "--corpus-slices") == 0 && i + 1 < argc) corpus_slices_arg = argv[++i];
        else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
        else if (strcmp(argv[i], "--summary-csv") == 0 && i + 1 < argc) summary_csv_path = argv[++i];
        else if (strcmp(argv[i], "--delta-csv") == 0 && i + 1 < argc) delta_csv_path = argv[++i];
        else if (strcmp(argv[i], "--checkpoint-every") == 0 && i + 1 < argc) checkpoint_every = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--budget-cap") == 0 && i + 1 < argc) budget_cap = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--strict-budget") == 0) strict_budget = true;
        else if (strcmp(argv[i], "--build-tag") == 0 && i + 1 < argc) build_tag = argv[++i];
        else if (strcmp(argv[i], "--order-mode") == 0 && i + 1 < argc) order_mode = argv[++i];
        else if (strcmp(argv[i], "--order-seed") == 0 && i + 1 < argc) order_seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--primer-prompt") == 0 && i + 1 < argc) primer_prompt_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--primer-corpus-len") == 0 && i + 1 < argc) primer_corpus_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--primer-corpus-offset") == 0 && i + 1 < argc) primer_corpus_offset = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--linked-followup") == 0) linked_followup = true;
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) context = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--reuse-state") == 0) reuse_state = true;
        else if (strcmp(argv[i], "--real-prefill") == 0) real_prefill = true;
        else {
            fprintf(stderr, "Usage: k3_rlens_bench [--model DIR] [--calibrate OUT] [--calib IN] "
                            "[--arms LIST] [--slots N] [--context N] [--tokens N] [--warmup N] "
                            "[--prompt 0..22] [--prompts ID1,ID2,...] [--corpus FILE --corpus-slices L@O,...] "
                            "[--real-prefill] [--linked-followup] [--primer-prompt ID] "
                            "[--primer-corpus-len N --primer-corpus-offset O] "
                            "[--order-mode cyclic|balanced] [--order-seed N] "
                            "[--state PATH] [--reuse-state] [--csv OUT] [--summary-csv OUT] [--build-tag SHA]\n");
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

    int ref_idx = -1;
    for (int i = 0; i < n_arms; i++) {
        if (arms[i].cfg.mode == K3_RLENS_OFF) { ref_idx = i; break; }
    }
    if (ref_idx < 0) {
        if (n_arms > 1 || strict_budget) {
            fprintf(stderr, "Error: an explicit OFF arm is required for parity/budget comparison (none found in --arms)\n");
            k3_engine_destroy(engine);
            k3_tokenizer_destroy(tok);
            return 2;
        }
        ref_idx = 0;
    }

    int prompt_ids[24];
    uint32_t corpus_lens[24] = {0};
    size_t corpus_offs[24] = {0};
    char corpus_names[24][64];
    int n_prompts = 0;
    char *corpus_text = NULL;
    size_t corpus_text_len = 0u;
    if (corpus_path) {
        corpus_text = read_text_file(corpus_path, &corpus_text_len);
        if (!corpus_text) {
            fprintf(stderr, "cannot read corpus %s\n", corpus_path);
            return 1;
        }
    }
    if (corpus_slices_arg) {
        if (!corpus_text) {
            fprintf(stderr, "--corpus-slices requires --corpus <FILE>\n");
            return 2;
        }
        real_prefill = true;
        char *scopy = strdup(corpus_slices_arg);
        char *save_s = NULL;
        for (char *p = strtok_r(scopy, ",", &save_s); p && n_prompts < 24; p = strtok_r(NULL, ",", &save_s)) {
            unsigned long len_v = 0ul;
            unsigned long long off_v = 0ull;
            if (sscanf(p, "%lu@%llu", &len_v, &off_v) < 1 || len_v < 16ul) {
                fprintf(stderr, "bad corpus slice spec '%s' (expected LEN@BYTE_OFFSET)\n", p);
                return 2;
            }
            prompt_ids[n_prompts] = 100 + n_prompts;
            corpus_lens[n_prompts] = (uint32_t)len_v;
            corpus_offs[n_prompts] = (size_t)off_v;
            snprintf(corpus_names[n_prompts], sizeof(corpus_names[n_prompts]),
                     "nat_%lu_off%llu", len_v, off_v);
            n_prompts++;
        }
        free(scopy);
    } else if (prompts_arg) {
        char *pcopy = strdup(prompts_arg);
        char *save_p = NULL;
        for (char *p = strtok_r(pcopy, ",", &save_p); p && n_prompts < 24; p = strtok_r(NULL, ",", &save_p)) {
            prompt_ids[n_prompts++] = atoi(p);
        }
        free(pcopy);
    } else {
        prompt_ids[n_prompts++] = prompt_id;
    }

    FILE *cf = NULL;
    if (csv_path) {
        cf = fopen(csv_path, "w");
        if (cf) {
            fprintf(cf, "prompt,prompt_id,turn,turn_type,prompt_tokens,start_pos,cache_mode,arm,order_idx,ttft_s,tok_idx,pos,tok_id,tok_ms\n");
        }
    }
    FILE *sf = NULL;
    if (summary_csv_path) {
        sf = fopen(summary_csv_path, "w");
        if (sf) {
            fprintf(sf,
                "build_tag,cache_mode,turn_type,prompt,prompt_id,turn,prompt_tokens,start_pos,end_pos,arm,order_idx,first_tok,"
                "ttft_s,decode_s,total_s,n_tokens,tps,mean_ms,p50_ms,p95_ms,max_ms,hit_pct,"
                "parity_ok,telemetry_ok,budget_ok,tok_mm,state5_ok,r_id_ok,w_ok,l_ok,l_cnt,"
                "kda_state_hash,kda_conv_hash,mla_cache_hash,dsa_index_cache_hash,attn_res_hash,"
                "route_ids_fnv64,weight_fnv64,logit_fnv64,"
                "r0_dem_bytes,r0_pf_false_bytes,r0_tot_bytes,"
                "r1_dem_bytes,r1_pf_false_bytes,r1_tot_est_bytes,"
                "r1_stats_avail,r1_flw_dem_reads,r1_flw_dem_bytes,r1_flw_l2_hits,"
                "r1_flw_pf_sub,r1_flw_pf_mat,r1_flw_pf_rdy_first,r1_flw_pf_wait_cnt,"
                "r1_flw_pf_wait_s,r1_flw_pf_drain_s,"
                "r1_flw_pf_read_bytes,r1_flw_pf_mat_bytes,r1_flw_pf_false_bytes,r1_flw_tot_bytes,"
                "amp_self,amp_vs_off,r0_amp_vs_off,r1_amp_vs_off,r0_r1_skew,"
                "r0_pf_sub,r0_pf_mat,r0_pf_rdy_first,r0_pf_wait_cnt,r0_pf_wait_s,"
                "r1_pf_neg,r1_pf_sub,r1_pf_mat,io_dem_s,peer_wait_s,"
                "cache_admits,cache_evicts,cache_filtered,cache_evict_prefill,cache_filt_prefill,cache_filt_age_sum,"
                "vmswap_kb\n");
        }
    }
    FILE *df = NULL;
    if (delta_csv_path) {
        if (checkpoint_every == 0u) checkpoint_every = 128u;
        df = fopen(delta_csv_path, "w");
        if (df) {
            fprintf(df,
                "build_tag,cache_mode,turn_type,prompt,prompt_id,turn,arm,order_idx,step_n,pos,elapsed_s,"
                "r0_dem_bytes,r0_pf_false_bytes,r0_tot_bytes,"
                "r1_dem_bytes,r1_flw_dem_bytes,r1_flw_pf_read_bytes,r1_flw_pf_mat_bytes,"
                "r1_flw_pf_false_bytes,r1_flw_tot_bytes,"
                "cache_admits,cache_evicts,r0_pf_sub,r0_pf_mat,r0_pf_wait_cnt,"
                "r1_flw_pf_sub,r1_flw_pf_mat,r1_flw_pf_wait_cnt,"
                "r0_pf_wait_s,r1_flw_pf_wait_s,peer_wait_s\n");
        }
    }

    /* Build deterministic balanced execution orders: cyclic + reverse cyclic, Fisher-Yates shuffled. */
    int req_order[24][24];
    for (int r = 0; r < n_prompts; r++) {
        for (int o = 0; o < n_arms; o++) {
            req_order[r][o] = (n_prompts > 1) ? ((r + o) % n_arms) : o;
        }
    }
    if (strcmp(order_mode, "balanced") == 0 && n_prompts > 1 && n_arms > 1) {
        int perms[48][24];
        const int n_pool = 2 * n_arms;
        for (int k = 0; k < n_arms; k++) {
            for (int o = 0; o < n_arms; o++) {
                perms[k][o] = (k + o) % n_arms;
                perms[n_arms + k][o] = (k + (n_arms - 1 - o)) % n_arms;
            }
        }
        int idx[48];
        for (int i = 0; i < n_pool; i++) idx[i] = i;
        uint64_t rng = order_seed ? order_seed : UINT64_C(20261220);
        for (int i = n_pool - 1; i > 0; i--) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t v = rng * UINT64_C(2685821657736338717);
            int j = (int)(v % (uint64_t)(i + 1));
            int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
        }
        for (int r = 0; r < n_prompts; r++) {
            int p = idx[r % n_pool];
            for (int o = 0; o < n_arms; o++) req_order[r][o] = perms[p][o];
        }
    }

    char *puser = (char *)malloc(32768u);
    if (!puser) { fprintf(stderr, "OOM\n"); return 1; }
    k3_token_buffer primer_tb = {0};
    k3_token_buffer followup_tb = {0};
    const char *cache_mode_str = "cold";
    char cache_mode_buf[64];
    if (primer_corpus_len > 0u) {
        if (!corpus_text) {
            fprintf(stderr, "--primer-corpus-len requires --corpus <FILE>\n");
            return 2;
        }
        if (!build_corpus_chat_prompt(tok, corpus_text, corpus_text_len, primer_corpus_offset,
                                      primer_corpus_len, &primer_tb, err, sizeof(err))) {
            fprintf(stderr, "primer corpus encode failed: %s\n", err);
            return 1;
        }
        snprintf(cache_mode_buf, sizeof(cache_mode_buf), "primer_nat%u_off%zu",
                 primer_corpus_len, primer_corpus_offset);
        cache_mode_str = cache_mode_buf;
        printf("[CACHE MODE] unrelated primer via natural corpus (%zu tok @ off=%zu)\n",
               primer_tb.count, primer_corpus_offset);
    } else if (primer_prompt_id >= 0) {
        const char *pr_name = NULL, *pr_sys = NULL;
        build_eval_prompt(primer_prompt_id, &pr_name, &pr_sys, puser, 32768u);
        if (!encode_prompt(tok, pr_sys, puser, true, "high", &primer_tb, err, sizeof(err))) {
            fprintf(stderr, "primer prompt %d encode failed: %s\n", primer_prompt_id, err);
            return 1;
        }
        snprintf(cache_mode_buf, sizeof(cache_mode_buf), "retained_p%d", primer_prompt_id);
        cache_mode_str = cache_mode_buf;
        printf("[CACHE MODE] retained-cache via primer %d (%s, %zu tok)\n",
               primer_prompt_id, pr_name, primer_tb.count);
    }
    if (linked_followup) {
        static const char *kFollowupUser =
            "Now extend your analysis with a concrete operational runbook, a failure-injection "
            "verification matrix, quantitative latency/memory guardrails, and exact step-by-step "
            "recovery invariants for every hazard you identified above.";
        k3_token_buffer raw_fu = {0};
        if (!encode_prompt(tok, NULL, kFollowupUser, true, NULL, &raw_fu, err, sizeof(err))) {
            fprintf(stderr, "followup encode failed: %s\n", err);
            return 1;
        }
        followup_tb.data = (uint32_t *)malloc((raw_fu.count + 1u) * sizeof(uint32_t));
        if (!followup_tb.data) { fprintf(stderr, "OOM\n"); return 1; }
        followup_tb.data[0] = K3_TOKEN_END_OF_MSG;
        memcpy(followup_tb.data + 1u, raw_fu.data, raw_fu.count * sizeof(uint32_t));
        followup_tb.count = raw_fu.count + 1u;
        followup_tb.capacity = raw_fu.count + 1u;
        k3_token_buffer_free(&raw_fu);
        printf("[FOLLOWUP MODE] linked Turn 2 enabled (%zu delta tokens appended in-place)\n",
               followup_tb.count);
    }

    /* Pooled request-level accumulators across multi-prompt runs. */
    double pool_ttft_s[24] = {0};
    double pool_decode_s[24] = {0};
    double pool_total_s[24] = {0};
    uint64_t pool_tokens[24] = {0};
    uint64_t pool_dem_bytes[24] = {0};
    uint64_t pool_r0_tot_bytes[24] = {0};
    uint64_t pool_r1_tot_bytes[24] = {0};
    uint64_t pool_r0_false_bytes[24] = {0};
    uint64_t pool_r1_false_bytes[24] = {0};
    uint64_t pool_r0_pf_sub[24] = {0}, pool_r0_pf_mat[24] = {0};
    uint64_t pool_r0_pf_rdy[24] = {0}, pool_r0_pf_wait[24] = {0};
    uint64_t pool_r1_flw_sub[24] = {0}, pool_r1_flw_mat[24] = {0};
    uint64_t pool_r1_flw_rdy[24] = {0}, pool_r1_flw_wait[24] = {0};
    double pool_r1_flw_wait_s[24] = {0}, pool_peer_wait_s[24] = {0};
    uint64_t pool_accesses[24] = {0}, pool_hits[24] = {0};
    uint64_t pool_cache_adm[24] = {0}, pool_cache_ev[24] = {0}, pool_cache_filt[24] = {0};
    double req_decode_s[24][24];
    double req_amp_off[24][24];
    double req_r0_amp_off[24][24];
    double req_r1_amp_off[24][24];
    memset(req_decode_s, 0, sizeof(req_decode_s));
    memset(req_amp_off, 0, sizeof(req_amp_off));
    memset(req_r0_amp_off, 0, sizeof(req_r0_amp_off));
    memset(req_r1_amp_off, 0, sizeof(req_r1_amp_off));

    bool all_ok = true;
    bool all_budget_ok = true;

    for (int pi = 0; pi < n_prompts; pi++) {
        const int pid = prompt_ids[pi];
        const char *pname = NULL;
        const char *psys = NULL;
        k3_token_buffer tb = {0};
        uint32_t first_tok = 0u;
        if (corpus_slices_arg) {
            pname = corpus_names[pi];
            if (!build_corpus_chat_prompt(tok, corpus_text, corpus_text_len, corpus_offs[pi],
                                          corpus_lens[pi], &tb, err, sizeof(err))) {
                fprintf(stderr, "corpus slice %s failed: %s\n", pname, err);
                return 1;
            }
            printf("\n==================== K3.1 REAL-PREFILL REQ [%d/%d: %s] (pp=%zu tok, dec=%u tok%s, slots=%u/L, cache=%s, ord=[",
                   pi + 1, n_prompts, pname, tb.count, tokens,
                   linked_followup ? "+followup" : "", slots, cache_mode_str);
            for (int o = 0; o < n_arms; o++) printf("%s%d", o ? "," : "", req_order[pi][o]);
            printf("]) ====================\n");
        } else {
            build_eval_prompt(pid, &pname, &psys, puser, 32768u);
            if (real_prefill) {
                if (!encode_prompt(tok, psys, puser, true, "high", &tb, err, sizeof(err))) {
                    fprintf(stderr, "prompt %d encode failed: %s\n", pid, err);
                    return 1;
                }
                printf("\n==================== K3.1 REAL-PREFILL REQ [%d/%d: %s] (pp=%zu tok, dec=%u tok%s, slots=%u/L, cache=%s, ord=[",
                       pi + 1, n_prompts, pname, tb.count, tokens,
                       linked_followup ? "+followup" : "", slots, cache_mode_str);
                for (int o = 0; o < n_arms; o++) printf("%s%d", o ? "," : "", req_order[pi][o]);
                printf("]) ====================\n");
            } else {
                char tok_path[512];
                snprintf(tok_path, sizeof(tok_path), "%s.tok", state_path);
                bool loaded_tok = false;
                if (reuse_state && n_prompts == 1) {
                    FILE *fp = fopen(tok_path, "rb");
                    if (fp) {
                        loaded_tok = (fread(&first_tok, sizeof(uint32_t), 1u, fp) == 1u);
                        fclose(fp);
                    }
                }
                if (!loaded_tok) {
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
                printf("\n==================== K3.1 R-LENS BENCH [%s] (%u tok, warmup=%u, slots=%u/L) ====================\n",
                       pname, tokens, warmup, slots);
            }
        }

        arm_result results[24];
        arm_result results_t2[24];
        int arm_ord_pos[24];
        memset(results, 0, sizeof(results));
        memset(results_t2, 0, sizeof(results_t2));
        memset(arm_ord_pos, 0, sizeof(arm_ord_pos));
        for (int ord = 0; ord < n_arms; ord++) {
            const int ai = req_order[pi][ord];
            arm_ord_pos[ai] = ord;
            delta_ctx dctx;
            dctx.fp = df;
            dctx.build_tag = build_tag;
            dctx.cache_mode = cache_mode_str;
            dctx.prompt_name = pname;
            dctx.prompt_id = pid;
            dctx.order_idx = ord;
            dctx.every_n = checkpoint_every;
            if (!run_arm(engine, state_path, real_prefill ? &tb : NULL,
                         primer_tb.count > 0u ? &primer_tb : NULL,
                         linked_followup ? &followup_tb : NULL,
                         first_tok, &arms[ai], warmup, tokens, &dctx,
                         &results[ai], linked_followup ? &results_t2[ai] : NULL,
                         err, sizeof(err))) {
                fprintf(stderr, "arm %s failed: %s\n", arms[ai].name, err);
                return 1;
            }
            uint64_t r0_t = 0u, r1_t = 0u;
            (void)arm_total_phys_bytes(&results[ai].stats, &r0_t, &r1_t);
            pool_ttft_s[ai] += results[ai].ttft_s;
            pool_decode_s[ai] += results[ai].wall_s;
            pool_total_s[ai] += results[ai].total_s;
            pool_tokens[ai] += results[ai].n_tokens;
            pool_dem_bytes[ai] += results[ai].stats.demand_read_bytes;
            pool_r0_tot_bytes[ai] += r0_t;
            pool_r1_tot_bytes[ai] += r1_t;
            pool_r0_false_bytes[ai] += results[ai].stats.r0_pf_false_bytes;
            pool_r1_false_bytes[ai] += results[ai].stats.r1_stats_available
                                           ? results[ai].stats.r1_flw_pf_false_bytes
                                           : results[ai].stats.r1_pf_false_bytes;
            pool_r0_pf_sub[ai] += results[ai].stats.r0_pf_submitted;
            pool_r0_pf_mat[ai] += results[ai].stats.r0_pf_matched;
            pool_r0_pf_rdy[ai] += results[ai].stats.r0_pf_ready_at_first_check;
            pool_r0_pf_wait[ai] += results[ai].stats.r0_pf_wait_count;
            pool_r1_flw_sub[ai] += results[ai].stats.r1_flw_pf_submitted;
            pool_r1_flw_mat[ai] += results[ai].stats.r1_flw_pf_matched;
            pool_r1_flw_rdy[ai] += results[ai].stats.r1_flw_pf_ready_at_first_check;
            pool_r1_flw_wait[ai] += results[ai].stats.r1_flw_pf_wait_count;
            pool_r1_flw_wait_s[ai] += results[ai].stats.r1_flw_pf_wait_s;
            pool_peer_wait_s[ai] += results[ai].stats.ep_peer_wait_s;
            pool_accesses[ai] += results[ai].stats.demand_accesses;
            pool_hits[ai] += results[ai].stats.demand_hits;
            pool_cache_adm[ai] += results[ai].stats.cache_admissions;
            pool_cache_ev[ai] += results[ai].stats.cache_evictions;
            pool_cache_filt[ai] += results[ai].stats.cache_filtered_misses;
            req_decode_s[pi][ai] = results[ai].wall_s;
            if (cf) {
                for (uint32_t t = 0u; t < results[ai].n_tokens; t++) {
                    fprintf(cf, "%s,%d,1,initial,%u,%u,%s,%s,%d,%.4f,%u,%u,%u,%.4f\n",
                            pname, pid, results[ai].prompt_tokens, results[ai].start_pos, cache_mode_str,
                            results[ai].name, ord, results[ai].ttft_s,
                            t, results[ai].start_pos + t, results[ai].tokens[t], results[ai].tok_ms[t]);
                }
                if (linked_followup) {
                    for (uint32_t t = 0u; t < results_t2[ai].n_tokens; t++) {
                        fprintf(cf, "%s,%d,2,linked_followup,%u,%u,%s,%s,%d,%.4f,%u,%u,%u,%.4f\n",
                                pname, pid, results_t2[ai].prompt_tokens, results_t2[ai].start_pos, cache_mode_str,
                                results_t2[ai].name, ord, results_t2[ai].ttft_s,
                                t, results_t2[ai].start_pos + t, results_t2[ai].tokens[t], results_t2[ai].tok_ms[t]);
                    }
                }
                fflush(cf);
            }
        }

        printf("  --- PARITY & PAIRED DELTA vs %s (ref arm #%d, cap=%.4fx) ---\n",
               results[ref_idx].name, ref_idx, budget_cap);
        for (int i = 0; i < n_arms; i++) {
            parity_check_out pco;
            memset(&pco, 0, sizeof(pco));
            if (!check_exact_detail(&results[ref_idx], &results[i], budget_cap, &pco)) all_ok = false;
            if (!pco.budget_ok) all_budget_ok = false;
            req_amp_off[pi][i] = pco.amp_vs_off;
            req_r0_amp_off[pi][i] = pco.r0_amp_vs_off;
            req_r1_amp_off[pi][i] = pco.r1_amp_vs_off;
            write_summary_row(sf, build_tag, cache_mode_str, "initial", pname, pid, arm_ord_pos[i], &results[i], &pco);
        }
        if (linked_followup) {
            printf("  --- LINKED FOLLOW-UP TURN 2 PARITY & PAIRED DELTA vs %s ---\n", results_t2[ref_idx].name);
            for (int i = 0; i < n_arms; i++) {
                parity_check_out pco2;
                memset(&pco2, 0, sizeof(pco2));
                if (!check_exact_detail(&results_t2[ref_idx], &results_t2[i], budget_cap, &pco2)) all_ok = false;
                if (!pco2.budget_ok) all_budget_ok = false;
                write_summary_row(sf, build_tag, cache_mode_str, "linked_followup", pname, pid, arm_ord_pos[i], &results_t2[i], &pco2);
            }
        }
        for (int i = 0; i < n_arms; i++) {
            free(results[i].tokens);
            free(results[i].tok_ms);
            free(results_t2[i].tokens);
            free(results_t2[i].tok_ms);
        }
        if (real_prefill) k3_token_buffer_free(&tb);
    }

    if (n_prompts > 1) {
        const uint64_t ref_tot_bytes = pool_r0_tot_bytes[ref_idx] + pool_r1_tot_bytes[ref_idx];
        const double ref_tps = pool_decode_s[ref_idx] > 0.0
                                   ? (double)pool_tokens[ref_idx] / pool_decode_s[ref_idx] : 0.0;
        const double tcrit = student_t_95_two_sided(n_prompts - 1);
        printf("\n==================== POOLED SUMMARY (%d REQUESTS, CACHE=%s, PARITY=%s) ====================\n",
               n_prompts, cache_mode_str, all_ok ? "ALL EXACT PASS" : "FAIL");
        for (int i = 0; i < n_arms; i++) {
            const double tps = pool_decode_s[i] > 0.0 ? (double)pool_tokens[i] / pool_decode_s[i] : 0.0;
            const double gain = ref_tps > 0.0 ? ((tps / ref_tps) - 1.0) * 100.0 : 0.0;
            const double saved_ms = pool_tokens[i]
                ? ((pool_decode_s[ref_idx] - pool_decode_s[i]) * 1e3 / (double)pool_tokens[i]) : 0.0;
            const uint64_t tot_b = pool_r0_tot_bytes[i] + pool_r1_tot_bytes[i];
            const double amp_self = pool_dem_bytes[i] ? (double)tot_b / (double)pool_dem_bytes[i] : 1.0;
            const double amp_off = ref_tot_bytes ? (double)tot_b / (double)ref_tot_bytes : 1.0;
            const double skew = pool_r1_tot_bytes[i] ? (double)pool_r0_tot_bytes[i] / (double)pool_r1_tot_bytes[i] : 0.0;
            const double hit_pct = pool_accesses[i]
                                       ? 100.0 * (double)pool_hits[i] / (double)pool_accesses[i] : 0.0;
            double max_amp = 0.0, max_r0_amp = 0.0, max_r1_amp = 0.0;
            int under_cap = 0;
            double dsum = 0.0;
            for (int r = 0; r < n_prompts; r++) {
                if (req_amp_off[r][i] > max_amp) max_amp = req_amp_off[r][i];
                if (req_r0_amp_off[r][i] > max_r0_amp) max_r0_amp = req_r0_amp_off[r][i];
                if (req_r1_amp_off[r][i] > max_r1_amp) max_r1_amp = req_r1_amp_off[r][i];
                if (req_amp_off[r][i] <= 1.0200001) under_cap++;
                dsum += (req_decode_s[r][ref_idx] - req_decode_s[r][i]);
            }
            const double dmean = dsum / (double)n_prompts;
            double dvar = 0.0;
            for (int r = 0; r < n_prompts; r++) {
                double diff = (req_decode_s[r][ref_idx] - req_decode_s[r][i]) - dmean;
                dvar += diff * diff;
            }
            const double dse = (n_prompts > 1) ? sqrt(dvar / (double)(n_prompts - 1) / (double)n_prompts) : 0.0;
            const double dlo = dmean - tcrit * dse, dhi = dmean + tcrit * dse;
            printf("  %-26s | ttft=%5.2fs req=%6.2fs | %.4f t/s (%+6.2f%%, %+6.1f ms/tok, saved=%+.2fs [%+.2f,%+.2f]) | "
                   "hit=%5.2f%% | r0pf=%llu/%llu(r1=%llu w=%llu) flw_r1pf=%llu/%llu(r1=%llu w=%llu %.2fs) | "
                   "amp(self=%.4fx off=%.4fx max=%.4fx <=1.02:%d/%d) [r0=%.2fG r1=%.2fG skew=%.2fx] | peer=%.2fs adm=%llu ev=%llu\n",
                   arms[i].name,
                   pool_ttft_s[i] / (double)n_prompts,
                   pool_total_s[i] / (double)n_prompts,
                   tps, gain, saved_ms, dmean, dlo, dhi, hit_pct,
                   (unsigned long long)pool_r0_pf_mat[i], (unsigned long long)pool_r0_pf_sub[i],
                   (unsigned long long)pool_r0_pf_rdy[i], (unsigned long long)pool_r0_pf_wait[i],
                   (unsigned long long)pool_r1_flw_mat[i], (unsigned long long)pool_r1_flw_sub[i],
                   (unsigned long long)pool_r1_flw_rdy[i], (unsigned long long)pool_r1_flw_wait[i],
                   pool_r1_flw_wait_s[i],
                   amp_self, amp_off, max_amp, under_cap, n_prompts,
                   (double)pool_r0_tot_bytes[i] / 1073741824.0,
                   (double)pool_r1_tot_bytes[i] / 1073741824.0,
                   skew, pool_peer_wait_s[i],
                   (unsigned long long)pool_cache_adm[i], (unsigned long long)pool_cache_ev[i]);
        }
        /* Pairwise paired 95% Student-t CIs between every non-ref pair (A vs B: positive = B faster than A). */
        printf("  --- PAIRWISE REQUEST-LEVEL TIME SAVED (s / req, 95%% t-CI, df=%d) ---\n", n_prompts - 1);
        for (int a = 0; a < n_arms; a++) {
            for (int b = a + 1; b < n_arms; b++) {
                double sum = 0.0;
                int pos = 0;
                for (int r = 0; r < n_prompts; r++) {
                    double d = req_decode_s[r][a] - req_decode_s[r][b];
                    sum += d;
                    if (d > 0.0) pos++;
                }
                double m = sum / (double)n_prompts;
                double v = 0.0;
                for (int r = 0; r < n_prompts; r++) {
                    double d = (req_decode_s[r][a] - req_decode_s[r][b]) - m;
                    v += d * d;
                }
                double se = sqrt(v / (double)(n_prompts - 1) / (double)n_prompts);
                printf("    %-26s -> %-26s | saved=%+6.3fs 95%%CI=[%+6.3f, %+6.3f] (%d/%d pos)\n",
                       arms[a].name, arms[b].name, m, m - tcrit * se, m + tcrit * se, pos, n_prompts);
            }
        }
        fflush(stdout);
    }

    if (primer_tb.count > 0u) k3_token_buffer_free(&primer_tb);
    if (followup_tb.count > 0u) k3_token_buffer_free(&followup_tb);
    free(corpus_text);
    if (cf) {
        fclose(cf);
        printf("[CSV] wrote %s\n", csv_path);
    }
    if (sf) {
        fclose(sf);
        printf("[SUMMARY CSV] wrote %s\n", summary_csv_path);
    }
    if (df) {
        fclose(df);
        printf("[DELTA CSV] wrote %s\n", delta_csv_path);
    }
    free(puser);
    k3_engine_destroy(engine);
    k3_tokenizer_destroy(tok);
    if (!all_ok) return 3;
    if (strict_budget && !all_budget_ok) return 4;
    return 0;
}

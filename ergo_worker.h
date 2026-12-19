#ifndef ERGO_WORKER_H
#define ERGO_WORKER_H

#include "ergo_architecture.h"
#include "ergo_config.h"
#include "ergo_expert_cache.h"
#include "ergo_kv.h"
#include "ergo_manifest.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ergo_worker ergo_worker;
typedef struct ergo_mzg2_store ergo_mzg2_store;

typedef struct {
    const char *model_root;
    const char *index_path;           /* optional override for model.safetensors.index.json */
    const char *config_path;          /* optional override for config.json */
    const char *mzg2_store_path;      /* optional MZG2 sidecar file or directory */
    const char *mzg2_manifest_sha256; /* 64 lowercase hex required with mzg2_store_path */
    const char *mzg2_mirror_path;     /* optional 2nd NVMe MZG2 mirror for per-expert dual-drive striping */
    uint32_t    mzg2_split_pct;       /* Drive-0 share % in [10, 90] (0 -> default 62) */
    const char *route_trace_path;     /* optional CSV trace file for offline replay */
    uint32_t    partial_shards;       /* 0 = full 65 shards; >0 = partial bring-up prefix */
    uint32_t    max_layers;           /* 0 = all available layers; >0 = cap for testing */
    uint64_t    max_context;          /* 0 -> default 65536 */
    uint32_t    chunk_tokens;         /* 0 -> default 512 */
    uint16_t    cache_slots;          /* routed expert cache slots/layer; 0 -> default 55 */
    uint16_t    io_qd;                /* io_uring queue depth; 0 -> default 2 */
    ergo_cache_policy cache_policy;   /* cache replacement policy (default GLOBAL_DLFU) */
    double      cache_half_life;      /* DLFU decay half-life in tokens (default 16.0) */
    bool        prefill_warm_cache;   /* warm decode cache during prefill (default true) */
    uint32_t    min_headroom_gib;     /* startup headroom guard GiB (when check_headroom=true) */
    bool        check_headroom;       /* fail-closed if MemAvailable < footprint + min_headroom */
    bool        verify_bundle_sha256; /* verify model-static.safetensors SHA-256 on bundle open */
    bool        pre_touch;            /* touch KV + cache allocations at startup */
    bool        exact_mxfp4_prefill;  /* true = gemv_rows (bit-exact to decode), false = tiled-16 */
    bool        use_blas_prefill;     /* false = exact k3_rocm_bf16_gemm, true = rocBLAS */
    bool        static_q8;            /* quantize static projections (wqkv/wo/shared/dense) to Q8_128 */
    bool        skip_lm_head;         /* skip loading 4 GiB output.weight (layer-only tests) */
    const char *tp_peer0;             /* optional Rank-1 activation RPC endpoint (enables TP=2+EP=2) */
    const char *tp_peer1;             /* optional Rank-1 async Tier-2 fill endpoint (link1) */
} ergo_worker_config;

typedef struct {
    uint64_t mem_available_bytes;
    uint64_t vm_rss_bytes;
    uint64_t vm_swap_bytes;
    uint64_t estimated_footprint_bytes;
} ergo_memory_stats;

typedef struct {
    float    temperature; /* <= 0.0 => exact greedy argmax */
    float    top_p;       /* (0, 1.0], 1.0 disables nucleus clipping */
    uint32_t top_k;       /* 0 disables top-k clipping */
    uint64_t rng_state;   /* updated in-place for deterministic sampling */
} ergo_sample_params;

typedef struct {
    uint64_t decode_steps;
    uint64_t prefill_tokens;
    uint64_t prefill_chunks;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t cache_admissions;
    uint64_t cache_evictions;
    uint64_t ssd_bytes_read;
    uint64_t mzg2_blocks_decoded;
    uint64_t raw_experts_read;
    double   last_step_seconds;
    double   last_io_seconds;
    double   last_compute_seconds;
    uint64_t tp_r1_hits;
    uint64_t tp_r1_fills_sent;
    uint64_t tp_r1_fills_acked;
    uint64_t tp_r1_fills_dropped;
    double   tp_wire_seconds;
} ergo_worker_stats;

typedef struct {
    uint32_t next_token;
    float    next_logit;
    bool     has_next_token;
} ergo_step_result;

void ergo_worker_config_init(ergo_worker_config *cfg);

bool ergo_worker_create(ergo_worker             **out,
                        const ergo_worker_config *cfg,
                        char                     *error,
                        size_t                    error_size);

void ergo_worker_destroy(ergo_worker *worker);

/* Attach/detach an externally opened MZG2 store (or configure via mzg2_store_path). */
bool ergo_worker_attach_mzg2(ergo_worker     *worker,
                             ergo_mzg2_store *store,
                             bool             take_ownership,
                             char            *error,
                             size_t           error_size);

/* Reset conversation KV state to position 0 (keeps loaded weights + expert cache). */
void ergo_worker_reset_state(ergo_worker *worker);

/* Reset routed expert cache (useful for cold-cache benchmarks / ABBA runs). */
bool ergo_worker_reset_expert_cache(ergo_worker *worker,
                                    char        *error,
                                    size_t       error_size);

/* Run one token at current committed_len (atomic KV + cache transaction). */
bool ergo_worker_decode_token(ergo_worker      *worker,
                              uint32_t          token_id,
                              bool              compute_logits,
                              ergo_step_result *result,
                              char             *error,
                              size_t            error_size);

/* Run `num_tokens` tokens in layer-major chunks (atomic KV transaction per chunk).
 * If compute_logits is true, computes logits + argmax for the final token. */
bool ergo_worker_prefill_tokens(ergo_worker      *worker,
                                const uint32_t   *token_ids,
                                uint32_t          num_tokens,
                                bool              compute_logits,
                                ergo_step_result *result,
                                char             *error,
                                size_t            error_size);

/* Speculatively verify `tokens[0..num_tokens-1]` (tokens[0] = anchor token,
 * tokens[1..num_tokens-1] = draft tokens, 2 <= num_tokens <= ERGO_SPEC_MAX_BATCH)
 * in ONE batched forward pass with exact lossless greedy/rejection verification
 * and exact SWA partial-commit rollback on both Rank 0 and Rank 1.
 * Writes `1..num_tokens` emitted tokens to `out_tokens` (length in `*out_count`,
 * accepted draft count in `*out_accepted`). */
bool ergo_worker_verify_draft(ergo_worker        *worker,
                              const uint32_t     *tokens,
                              uint32_t            num_tokens,
                              ergo_sample_params *sample,
                              uint32_t           *out_tokens,
                              uint32_t           *out_count,
                              uint32_t           *out_accepted,
                              char               *error,
                              size_t              error_size);

/* Exact prefix truncation (fail-closed past SWA-512 ring wrap). */
bool ergo_worker_can_truncate(const ergo_worker *worker, uint64_t target_len);
bool ergo_worker_truncate(ergo_worker *worker,
                          uint64_t     target_len,
                          char        *error,
                          size_t       error_size);

/* Double-CRC64 KV checkpoint export/import. */
bool ergo_worker_export_kv(const ergo_worker *worker,
                           const char        *path,
                           char              *error,
                           size_t             error_size);
bool ergo_worker_import_kv(ergo_worker *worker,
                           const char  *path,
                           char        *error,
                           size_t       error_size);

/* Inspect state for parity, testing, and telemetry. */
uint32_t ergo_worker_active_layers(const ergo_worker *worker);
uint64_t ergo_worker_committed_len(const ergo_worker *worker);
uint64_t ergo_worker_max_context(const ergo_worker *worker);
uint64_t ergo_worker_kv_fingerprint(const ergo_worker *worker);
bool     ergo_worker_using_mzg2(const ergo_worker *worker);
bool     ergo_worker_using_bundle(const ergo_worker *worker);
void     ergo_worker_get_stats(const ergo_worker *worker, ergo_worker_stats *stats);
bool     ergo_worker_get_memory_stats(const ergo_worker *worker,
                                      ergo_memory_stats *stats);

/* Sample next token from last computed logits (greedy when temperature <= 0). */
bool ergo_worker_sample_last_logits(ergo_worker        *worker,
                                    ergo_sample_params *params,
                                    uint32_t           *out_token,
                                    float              *out_logit,
                                    char               *error,
                                    size_t              error_size);

/* Open/close a route-trace CSV file (step,phase,layer,pos,e0..e7,hit_mask). */
bool ergo_worker_open_route_trace(ergo_worker *worker,
                                  const char  *path,
                                  char        *error,
                                  size_t       error_size);
void ergo_worker_close_route_trace(ergo_worker *worker);

/* Copy the last token's post-layer FP32 hidden state [ERGO_HIDDEN_SIZE] to host. */
bool ergo_worker_copy_last_hidden(const ergo_worker *worker,
                                  float             *out_hidden_f32,
                                  char              *error,
                                  size_t             error_size);

/* Copy the last computed F32 logits [count <= ERGO_VOCAB_SIZE] to host. */
bool ergo_worker_copy_logits(const ergo_worker *worker,
                             float             *out_logits_f32,
                             uint32_t           count,
                             char              *error,
                             size_t             error_size);

typedef struct {
    uint64_t tokens;
    uint64_t zero_miss_layers;
    uint64_t total_misses;
    uint64_t total_hits;
    double   wall_ms;
    double   l0_plus_l1_wait_ms;     /* embed + L0 dense + L1 attn + L1 router */
    double   attn_router_wait_ms;    /* L2..63: prev combine + attn + router + route_ready sync */
    double   io_uring_loop_ms;       /* cache plan + io_uring submit/wait + hit/miss launches */
    double   mzg2_launch_cpu_ms;     /* subset of io_uring_loop_ms: CPU time in ergo_mzg2_store_launch */
    double   expert_tail_sync_ms;    /* hipStreamSynchronize(expert_stream) after last launch */
    double   expert_tail_0miss_ms;   /* subset of expert_tail_sync_ms on 0-miss layers */
    double   combine_enqueue_ms;     /* CPU enqueue of reduce_and_add_shared + post_norm_blend */
    double   lm_head_ms;             /* L63 combine + final norm + lm_head + argmax + main_stream sync */
} ergo_decode_profile;

void ergo_worker_reset_profile(ergo_worker *worker);
void ergo_worker_get_profile(const ergo_worker *worker, ergo_decode_profile *out);

typedef struct {
    uint64_t chunks;
    uint64_t tokens;
    double   wall_ms;
    double   attn_static_ms; /* QKV + attn + WO + dense L0 + pre/post norms + attn wire */
    double   moe_io_ms;      /* MoE router + shared + NVMe + MZG2 decode + MXFP4 GEMM */
    double   moe_wire_ms;    /* TP recv shared + remote experts + hidden sync */
    double   moe_combine_ms; /* combine + residual blend */
    double   lm_head_ms;
} ergo_prefill_profile;

void ergo_worker_reset_prefill_profile(ergo_worker *worker);
void ergo_worker_get_prefill_profile(const ergo_worker *worker, ergo_prefill_profile *out);

/* Deterministic active I/O fault injection for transactional rollback testing.
 * Triggers a simulated I/O error on `layer` once `after_reads` misses complete. */
void ergo_worker_set_fault_injection(ergo_worker *worker,
                                     bool         enabled,
                                     uint32_t     layer,
                                     uint32_t     after_reads);

typedef enum {
    ERGO_RLENS_OFF        = 0,
    ERGO_RLENS_SHADOW_D1  = 1,
    ERGO_RLENS_B1B_D1     = 2,
    ERGO_RLENS_R32_D1     = 3,
    ERGO_RLENS_DUMP_CALIB = 4,
} ergo_rlens_mode;

typedef struct {
    ergo_rlens_mode mode;
    float           tau;
    float           prefix_frac; /* 0.40, 0.50, 0.60, or 1.00 (used when prefix_bytes_* == 0) */
    bool            parity_hash;
    const char     *dump_path;   /* for ERGO_RLENS_DUMP_CALIB */
    uint32_t        prefix_bytes_miss;  /* optional byte cap when prev_miss>=1 (0=use prefix_frac) */
    uint32_t        prefix_bytes_0miss; /* optional byte cap when prev_0miss (0=use prefix_frac) */
    uint8_t         fire_at_inflight;   /* 0=at idle, 1=backfill when last demand miss in flight */
} ergo_rlens_config;

typedef struct {
    uint64_t layers_decoded;
    uint64_t demand_misses;
    uint64_t demand_read_bytes;
    uint64_t pf_submitted;
    uint64_t pf_submitted_0miss_prev;
    uint64_t pf_matched;
    uint64_t pf_done_before_demand;
    uint64_t pf_joined;
    uint64_t pf_false_count;
    uint64_t pf_prefix_bytes;
    uint64_t pf_suffix_bytes;
    uint64_t pf_false_bytes;
    double   hint_wait_s;
    double   pf_submit_s;
    double   pf_lead_s;
    uint64_t pf_lead_count;
    double   pf_prefix_wait_s;
    double   pf_handoff_s;
    double   pf_suffix_wait_s;
    double   pf_unmatched_drain_s;
    double   demand_io_clean_s;
    uint64_t demand_io_clean_n;
    double   demand_io_false_s;
    uint64_t demand_io_false_n;
    double   shadow_miss_sum_ms;
    uint64_t shadow_miss_n;
    double   shadow_miss_p10_ms;
    double   shadow_miss_p50_ms;
    double   shadow_miss_p90_ms;
    double   shadow_0miss_sum_ms;
    uint64_t shadow_0miss_n;
    double   shadow_0miss_p10_ms;
    double   shadow_0miss_p50_ms;
    double   shadow_0miss_p90_ms;
    uint64_t route_fnv64;
    uint64_t weight_fnv64;
    uint64_t cache_fnv64;
} ergo_rlens_stats;

bool ergo_worker_rlens_load_r32(ergo_worker *w, const char *path, char *error, size_t error_size);
bool ergo_worker_rlens_configure(ergo_worker *w, const ergo_rlens_config *cfg, char *error, size_t error_size);
void ergo_worker_rlens_reset_stats(ergo_worker *w);
void ergo_worker_rlens_get_stats(const ergo_worker *w, ergo_rlens_stats *out);

#ifdef __cplusplus
}
#endif

#endif

#ifndef K3_ENGINE_H
#define K3_ENGINE_H

#include "k3_prefill.h"
#include "k3_static_store.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct k3_engine k3_engine;

typedef struct {
    k3_static_store_stats static_store;
    uint64_t cache_bytes;
    uint64_t state_bytes;
    uint64_t index_cache_bytes;
    uint64_t dsa_workspace_bytes;
    uint64_t staging_bytes;
    uint32_t cache_slots;
    uint32_t staging_slots;
    bool     mzg_expert_store;
    bool     mzg2_store;
    bool     standalone_bundle;
    double   startup_seconds;
    double   mla_pack_seconds;
} k3_engine_stats;

typedef struct {
    uint64_t batches;
    uint64_t accesses;
    uint64_t hits;
    uint64_t misses;
    uint64_t admissions;
    uint64_t evictions;
} k3_engine_cache_stats;

enum {
    K3_ENGINE_DECODE_LAYER_COUNT = 92,
    K3_ENGINE_DECODE_TOP_K = 16,
};

typedef struct {
    uint64_t steps;
    uint64_t accesses;
    uint64_t hits;
    uint64_t misses;
    uint64_t read_requests;
    uint64_t logical_expert_bytes;
    uint64_t physical_read_bytes;
    uint64_t wait_calls;
    uint64_t completions;
    uint32_t max_inflight;
    double   pre_moe_seconds;
    double   io_wait_seconds;
    double   expert_pipeline_seconds;
    double   expert_sync_seconds;
    double   shared_sync_seconds;
    double   host_interval_seconds;
} k3_engine_decode_layer_stats;

typedef struct {
    uint64_t capture;
    uint64_t steps;
    uint64_t trace_rows;
    uint64_t dsa_indexer_calls;
    uint64_t dsa_topk_calls;
    uint64_t dsa_selected_rows;
    double   wall_seconds;
    k3_engine_decode_layer_stats layer[K3_ENGINE_DECODE_LAYER_COUNT];
} k3_engine_decode_stats;

typedef struct {
    uint64_t routed_physical_read_bytes;
    uint64_t embedding_physical_read_bytes;
    uint64_t warm_cache_workspace_bytes;
    uint32_t routed_layer_sweeps;
    uint32_t expert_read_requests;
    uint32_t ep_l1_hit_experts;
    uint32_t ep_l2_hit_experts;
    uint32_t ep_r1_read_requests;
    uint64_t ep_r1_physical_read_bytes;
    uint32_t ep_wave_count;
    uint32_t ep_prefill_sync_fallbacks;
    uint64_t selected_expert_routes;
    uint64_t unique_experts_across_layers;
    uint32_t min_unique_experts_per_layer;
    uint32_t max_unique_experts_per_layer;
    uint64_t dsa_indexer_calls;
    uint64_t dsa_topk_calls;
    uint64_t dsa_selected_rows;
    double   layer0_seconds;
    double   attention_seconds;
    double   kda_attention_seconds;
    double   mla_attention_seconds;
    double   kda_projection_seconds;
    double   kda_convolution_seconds;
    double   kda_recurrent_seconds;
    double   kda_gate_norm_seconds;
    double   kda_output_projection_seconds;
    double   kda_dequantize_seconds;
    double   kda_blas_seconds;
    double   router_seconds;
    double   routed_stream_seconds;
    double   routed_read_wait_seconds;
    double   routed_submit_seconds;
    double   routed_index_seconds;
    double   routed_expert_pipeline_seconds;
    double   moe_tail_seconds;
    double   output_seconds;
    double   wall_seconds;
} k3_engine_prefill_stats;

typedef struct {
    uint64_t kda_state_hash;
    uint64_t kda_conv_hash;
    uint64_t mla_cache_hash;
    uint64_t dsa_index_cache_hash;
    uint64_t attn_res_hash;
    uint32_t token_position;
} k3_engine_state_digest;

typedef struct {
    uint32_t format_version;
    uint32_t context;
    uint32_t token_position;
    uint64_t model_layout_crc64;
    uint64_t payload_bytes;
    uint64_t file_bytes;
    uint64_t payload_crc64;
    bool     q8_projections;
    double   wall_seconds;
} k3_engine_state_file_info;

typedef enum {
    K3_PREFILL_PROJECTION_DEFAULT = 0,
    K3_PREFILL_PROJECTION_KDA_DEQUANT_BLAS_EXPERIMENT = 1,
} k3_prefill_projection_backend;

/*
 * Create the single-node K3 decode residency. The model advertises up to
 * 1,048,576 positions; MLA cache and attention workspace scale with context:
 * approximately 27.6 KiB and 576 bytes per configured token, respectively.
 * The accepted Q8/32 host is configured-capacity qualified through 131,072
 * positions; filled-context latency and quality are separate qualifications.
 *   - source-precision or streamed/Q8 permanent static weights;
 *   - device-resident per-layer expert cache;
 *   - mapped fixed-registered O_DIRECT output staging slots;
 *   - optional separate MZG input slots and six-worker CPU decode;
 *   - KDA recurrence/conv state and MLA cache/packed-key state.
 *
 * Before payload allocation, Linux hosts must pass a CMA-aware load/runtime
 * residency check. Unvalidated BF16 residency carries an additional guard.
 */
bool k3_engine_create(k3_engine       **out,
                      const char       *model_root,
                      uint32_t          context,
                      uint16_t          experts_per_layer,
                      uint16_t          staging_slots,
                      bool              q8_projections,
                      k3_engine_stats  *stats,
                      char             *error,
                      size_t            error_size);

const k3_static_weight *k3_engine_find_weight(
    const k3_engine *engine,
    const char      *name);

void *k3_engine_cache_slot(k3_engine *engine, uint32_t global_slot);
void *k3_engine_staging_host(k3_engine *engine, uint16_t slot);
void *k3_engine_staging_device(k3_engine *engine, uint16_t slot);

/*
 * Execute the exact layer-0 residual schedule from a device BF16 hidden vector:
 * save AttnRes block 0, input RMSNorm, KDA, MLP AttnRes, post RMSNorm, dense
 * SiTU MLP, and the final residual add.
 */
bool k3_engine_decode_layer0(k3_engine  *engine,
                             const void *input,
                             void       *output,
                             char       *error,
                             size_t      error_size);

/*
 * Execute the first routed layer. This composes pre-attention AttnRes,
 * persistent KDA state, QD2 fixed-buffer MXFP4 expert reads, per-layer device
 * cache admission, the latent/shared MoE tails, and the final residual add.
 * Layer 0 must have completed first.
 */
bool k3_engine_decode_layer1(k3_engine  *engine,
                             const void *input,
                             void       *output,
                             char       *error,
                             size_t      error_size);

/*
 * Execute the next routed layer selected by engine state. After layer 1 this
 * advances in order through layers 2..92, dispatching KDA or MLA attention and
 * applying 12-layer AttnRes block saves at the exact checkpoint boundaries.
 */
bool k3_engine_decode_next_layer(k3_engine  *engine,
                                 const void *input,
                                 void       *output,
                                 char       *error,
                                 size_t      error_size);

/* Stream one BF16 embedding row into a caller-owned device hidden vector. */
bool k3_engine_load_embedding(k3_engine *engine,
                              uint32_t   token_id,
                              void      *output,
                              char      *error,
                              size_t     error_size);

/*
 * Apply final output AttnRes and RMSNorm, execute the resident BF16 language
 * head, and return mapped-host greedy argmax. This completes one token and
 * resets the depth cursor while preserving KDA/MLA and expert-cache state.
 */
bool k3_engine_decode_greedy(k3_engine  *engine,
                             const void *input,
                             uint32_t   *token_id,
                             float      *token_value,
                             char       *error,
                             size_t      error_size);

void k3_engine_get_cache_stats(
    const k3_engine       *engine,
    k3_engine_cache_stats *stats);

/*
 * Diagnostic capture is opt-in. PREFIX creates private (0600)
 * PREFIX.cache.csv, PREFIX.ledger.csv, and PREFIX.routes.csv files. Route rows
 * contain positions, layer/rank expert IDs, and observed hit masks. They omit
 * token IDs, gate weights, and text but remain sensitive workload fingerprints.
 * An aborted capture is rolled back to its pre-request file offsets.
 */
bool k3_engine_configure_decode_diagnostics(
    k3_engine *engine,
    const char *prefix,
    char *error,
    size_t error_size);

/*
 * Opt-in content-free routed-prefill instrumentation. PREFIX creates one
 * private (0600) PREFIX.prefill.csv file with at most one row per routed layer
 * and range capture. Rows contain timing, I/O occupancy, and command counts,
 * never routes, token IDs, weights, or text. Failed captures roll back.
 */
bool k3_engine_configure_prefill_diagnostics(
    k3_engine *engine,
    const char *prefix,
    char *error,
    size_t error_size);

/*
 * Optional content-free companion capture for decode diagnostics: appends
 * the raw 896 router logits (float32) of every routed layer at every decode
 * step to PREFIX.router_logits.f32, step-major and layer-minor. Requires
 * k3_engine_configure_decode_diagnostics with the same PREFIX. Scores only;
 * no token IDs, text, or weights. Aborted captures roll back identically.
 */
bool k3_engine_configure_router_logits_tap(
    k3_engine *engine,
    const char *prefix,
    char *error,
    size_t error_size);

bool k3_engine_begin_decode_diagnostics(
    k3_engine *engine,
    char *error,
    size_t error_size);

/* wall_seconds is the caller's decode interval and excludes state hashing. */
bool k3_engine_end_decode_diagnostics(
    k3_engine *engine,
    double wall_seconds,
    k3_engine_decode_stats *stats,
    char *error,
    size_t error_size);

void k3_engine_abort_decode_diagnostics(k3_engine *engine);

/*
 * Complete one autoregressive token step from an input token ID. The engine
 * streams its embedding, traverses all 93 layers in order, applies the output
 * head, returns greedy next-token ID/value, and retains recurrent/cache state.
 */
bool k3_engine_forward_token(k3_engine *engine,
                             uint32_t   input_token,
                             uint32_t  *next_token,
                             float     *token_value,
                             char      *error,
                             size_t     error_size);

/*
 * Derive the exact payload-free plan at the engine's current context
 * position. Selecting the cold-workspace lease does not mutate cache ownership;
 * the caller still has to prove the cache is cold before execution.
 */
bool k3_engine_plan_prefill(
        const k3_engine       *engine,
        uint32_t               token_count,
        k3_prefill_cache_lease lease,
        k3_prefill_plan       *plan,
        char                  *error,
        size_t                 error_size);

/*
 * Diagnostic-only projection backend selection. The dequantize/BLAS
 * experiment applies only to routed KDA projections and requires Q8 static
 * residency; layer 0, MLA, and decode retain the release path.
 */
bool k3_engine_plan_prefill_with_projection_backend(
        const k3_engine              *engine,
        uint32_t                      token_count,
        k3_prefill_cache_lease        lease,
        k3_prefill_projection_backend backend,
        k3_prefill_plan              *plan,
        char                         *error,
        size_t                        error_size);

/*
 * Prove that a position-zero range prefill can use cache-backed workspace
 * before the caller destroys the current causal state. Clearing the expert
 * cache plans an exact cold loan; retaining it plans a slot-aligned warm tail.
 * This is payload-free, does not mutate the engine, and never relies on a
 * later separate allocation passing the host-memory guard.
 */
bool k3_engine_plan_reset_prefill(
        const k3_engine              *engine,
        uint32_t                      token_count,
        bool                          clear_expert_cache,
        k3_prefill_projection_backend backend,
        k3_prefill_plan              *plan,
        char                         *error,
        size_t                        error_size);

/*
 * Consume a causal token range in layer-major order, returning the greedy
 * next token for the last input row. The initial implementation retains the
 * complete decode cache and streams every routed layer once in physical
 * expert order. k3_engine_forward_token remains the decode regression path.
 */
bool k3_engine_forward_range(
        k3_engine               *engine,
        const uint32_t          *input_tokens,
        uint32_t                 token_count,
        uint32_t                *next_token,
        float                   *token_value,
        k3_engine_prefill_stats *stats,
        char                    *error,
        size_t                   error_size);

/*
 * Called after each completed layer during layer-major prefill. The callback
 * runs on the inference thread and must return quickly. Return false to stop
 * before the next layer; the current layer has completed and all of its
 * I/O/GPU work has been reaped.
 */
typedef bool (*k3_engine_prefill_progress_callback)(
        uint32_t completed_layers,
        uint32_t total_layers,
        void    *user_data);

bool k3_engine_forward_range_with_progress(
        k3_engine                          *engine,
        const uint32_t                     *input_tokens,
        uint32_t                            token_count,
        uint32_t                           *next_token,
        float                              *token_value,
        k3_engine_prefill_stats            *stats,
        k3_engine_prefill_progress_callback callback,
        void                               *callback_data,
        char                               *error,
        size_t                              error_size);

bool k3_engine_forward_range_with_projection_backend(
        k3_engine                      *engine,
        const uint32_t                 *input_tokens,
        uint32_t                        token_count,
        k3_prefill_projection_backend   backend,
        uint32_t                       *next_token,
        float                          *token_value,
        k3_engine_prefill_stats        *stats,
        char                           *error,
        size_t                          error_size);

bool k3_engine_forward_range_with_projection_backend_and_progress(
        k3_engine                          *engine,
        const uint32_t                     *input_tokens,
        uint32_t                            token_count,
        k3_prefill_projection_backend       backend,
        uint32_t                           *next_token,
        float                              *token_value,
        k3_engine_prefill_stats            *stats,
        k3_engine_prefill_progress_callback progress_callback,
        void                               *progress_data,
        char                               *error,
        size_t                              error_size);

/*
 * Return semantic continuation state to the zero-position model state without
 * reloading static weights. When clear_expert_cache is true, forget all routed
 * cache mappings and telemetry while retaining the allocated slot storage.
 * This can recover an engine invalidated by a failed post-mutation import.
 */
bool k3_engine_reset_state(
        k3_engine *engine,
        bool       clear_expert_cache,
        char      *error,
        size_t     error_size);

/*
 * Diagnostic non-cryptographic causal-state comparison fingerprints. Equality
 * is a deterministic qualification signal, not a collision-free proof.
 */
bool k3_engine_get_state_digest(
        const k3_engine         *engine,
        k3_engine_state_digest  *digest,
        char                    *error,
        size_t                   error_size);

bool k3_engine_get_state_identity(
        const k3_engine          *engine,
        k3_engine_state_file_info *info,
        char                     *error,
        size_t                    error_size);

/* Header/file/identity inspection only; never mutates device state. */
bool k3_engine_inspect_state_file(
        const k3_engine          *engine,
        const char               *path,
        k3_engine_state_file_info *info,
        char                     *error,
        size_t                    error_size);

typedef enum {
    K3_STATE_IMPORT_OK = 0,
    K3_STATE_IMPORT_REJECTED_UNCHANGED = 1,
    K3_STATE_IMPORT_FAILED_INVALID_STATE = 2,
} k3_engine_state_import_result;

/* Classify whether a failed import left the destination unchanged or invalid. */
k3_engine_state_import_result k3_engine_import_state_checked(
        k3_engine                *engine,
        const char               *path,
        k3_engine_state_file_info *info,
        char                     *error,
        size_t                    error_size);

/*
 * Atomically export only semantic continuation state: KDA recurrence and
 * convolution, occupied MLA and DSA index-key rows, AttnRes blocks, and token
 * position. Derived MLA packed keys, top-k indices and routed-expert cache/LRU
 * state are excluded.
 */
bool k3_engine_export_state(
        const k3_engine          *engine,
        const char               *path,
        k3_engine_state_file_info *info,
        char                     *error,
        size_t                    error_size);

/*
 * Validate format, header CRC, model/static identity, exact file length, and
 * the complete payload CRC before changing device state. A failure after
 * device mutation invalidates the engine until a later import succeeds.
 */
bool k3_engine_import_state(
        k3_engine                *engine,
        const char               *path,
        k3_engine_state_file_info *info,
        char                     *error,
        size_t                    error_size);


typedef enum {
    K3_RLENS_OFF      = 0,
    K3_RLENS_CALIB_R0 = 1,
    K3_RLENS_B1A_D05  = 2,
    K3_RLENS_R0_D05   = 3,
    K3_RLENS_R0_D1    = 4,
    K3_RLENS_B1B_D1   = 5,
} k3_rlens_mode;

typedef struct {
    k3_rlens_mode mode;
    uint32_t      qd;                    /* 0..3 Rank-0 speculative slots per layer */
    uint32_t      r1_qd;                 /* 0..2 Rank-1 speculative slots per layer (EP=2) */
    float         tau_kda;               /* logit margin threshold on KDA layers */
    float         tau_dsa;               /* logit margin threshold on DSA layers */
    bool          skip_attnres_boundary; /* abstain on l % 12 == 0 (recommended true) */
    bool          d05_layer1_fallback;   /* Delta=0.5 QD=1 on layer 1 when mode == R0_D1 */
    float         d05_boundary_tau;      /* >=10.0 disables Delta=0.5 on l % 12 == 0 */
    uint32_t      fire_at_inflight;      /* submit L+1 prefetch when <= N demand misses remain (0..3) */
    bool          skip_layer1;           /* abstain on layer 1 (common L2..L92 mask for D05 vs D1 comparisons) */
    bool          parity_hash;           /* step-level ordered route/weight/cache/logit FNV64 hashing (bench only) */
    bool          r1_first;              /* assign first eligible EP=2 candidate to Rank 1 before Rank 0 */
} k3_rlens_config;

typedef struct {
    uint64_t layers_decoded;
    uint64_t demand_accesses;
    uint64_t demand_hits;
    uint64_t demand_misses;
    uint64_t demand_read_bytes;
    uint64_t r1_demand_read_bytes;
    uint64_t pf_submitted;
    uint64_t pf_matched;
    uint64_t pf_ready_at_route;
    uint64_t pf_done_before_demand;
    uint64_t pf_joined;
    uint64_t pf_false_bytes;
    uint64_t pf_total_bytes;
    uint64_t r1_pf_submitted;
    uint64_t r1_pf_matched;
    uint64_t r1_pf_false_bytes;
    uint64_t r1_pf_total_bytes;
    /* Rank-0 scoped prefetch counters (never mixed with Rank 1). */
    uint64_t r0_pf_submitted;
    uint64_t r0_pf_matched;
    uint64_t r0_pf_ready_at_first_check; /* Completed on initial k3_striped_io_peek */
    uint64_t r0_pf_wait_count;           /* Matched Rank-0 prefetches needing io_wait after peek */
    uint64_t r0_pf_false_bytes;
    uint64_t r0_pf_total_bytes;
    /* Rank-0 blocking wait on Rank-1 EP=2 peer replies during decode. */
    double   ep_peer_wait_s;
    /* Negotiated capabilities & exact follower delta counters (via K3_TP_CMD_STATS). */
    uint32_t r1_pf_negotiated;
    uint32_t r1_stats_available;
    uint64_t r1_flw_demand_reads;
    uint64_t r1_flw_demand_bytes;
    uint64_t r1_flw_l2_hits;
    uint64_t r1_flw_pf_submitted;
    uint64_t r1_flw_pf_matched;
    uint64_t r1_flw_pf_ready_at_first_check;
    uint64_t r1_flw_pf_wait_count;
    double   r1_flw_pf_wait_s;
    double   r1_flw_pf_drain_s;
    uint64_t r1_flw_pf_read_bytes;
    uint64_t r1_flw_pf_matched_bytes;
    uint64_t r1_flw_pf_false_bytes;
    /* Expert cache admission / eviction / victim-origin deltas over the measured window. */
    uint64_t cache_admissions;
    uint64_t cache_evictions;
    uint64_t cache_filtered_misses;
    uint64_t cache_evictions_prefill_victim;
    uint64_t cache_filtered_prefill_victim;
    uint64_t cache_filtered_victim_age_sum;
    uint64_t pf_kda_submitted;
    uint64_t pf_kda_matched;
    uint64_t pf_dsa_submitted;
    uint64_t pf_dsa_matched;
    double   kda_pre_moe_s;
    uint64_t kda_layers;
    double   dsa_pre_moe_s;
    uint64_t dsa_layers;
    double   expert_sync_s;
    double   io_wait_demand_s;
    double   pf_wait_s;
    double   pf_submit_s;
    double   pf_lead_s;
    uint64_t pf_lead_count;
    uint64_t pf_rank_submitted[3];
    uint64_t pf_rank_matched[3];
    uint64_t pf_rank_done[3];
    uint64_t pf_rank_joined[3];
    double   pf_unmatched_drain_s;
    uint64_t route_ids_fnv64;
    uint64_t route_fnv64;
    uint64_t weight_fnv64;
    uint64_t cache_fnv64;
    uint64_t logit_fnv64;
    uint64_t logit_hash_count;
} k3_rlens_stats;

/*
 * Opt-in strictly bit-exact Residual R-Lens speculative NVMe prefetcher
 * ("Software Shortcut-MoE"). May also be enabled via MOONSHINE_RLENS_PREFETCH
 * and MOONSHINE_RLENS_CALIB environment variables.
 */
bool k3_engine_set_cache_dlfu(k3_engine *engine, float half_life);

bool k3_engine_rlens_configure(k3_engine             *engine,
                               const k3_rlens_config *cfg,
                               char                  *error,
                               size_t                 error_size);

bool k3_engine_rlens_load_calib(k3_engine  *engine,
                                const char *path,
                                char       *error,
                                size_t      error_size);

bool k3_engine_rlens_save_calib(k3_engine  *engine,
                                const char *path,
                                char       *error,
                                size_t      error_size);

void k3_engine_rlens_reset_stats(k3_engine *engine);
bool k3_engine_rlens_sync_ep_stats(k3_engine *engine, char *error, size_t error_size);
void k3_engine_rlens_get_stats(const k3_engine *engine, k3_rlens_stats *stats);
void k3_engine_rlens_get_config(const k3_engine *engine, k3_rlens_config *out);
const char *k3_engine_rlens_get_env_mode(const k3_engine *engine);
bool k3_engine_ep_r1_has_prefetch(const k3_engine *engine);
bool k3_engine_ep_r1_has_stats(const k3_engine *engine);
void k3_engine_ep_force_desync_for_test(k3_engine *engine);

void k3_engine_destroy(k3_engine *engine);

#ifdef __cplusplus
}
#endif

#endif

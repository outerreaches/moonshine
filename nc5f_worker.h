#ifndef NC5F_WORKER_H
#define NC5F_WORKER_H

#include "ergo_expert_cache.h"
#include "nc5f_architecture.h"
#include "nc5f_batch_ops.h"
#include "nc5f_kv_pool.h"
#include "nc5f_prefill_ops.h"
#include "nc5f_scheduler.h"
#include "nc5f_spec_sample.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nc5f_worker nc5f_worker;

typedef struct {
    const char        *model_dir;          /* Required: 6-shard Flash GGUF directory */
    const char        *mzg2_dir;           /* Optional: partial or full MZG2 directory */
    const char        *mzg2_dir2;          /* Optional: second MZG2 dir (mirror or split) */
    const char        *mtp_gguf_path;      /* Optional: mtp-NemoChonk-Flash-*-BF16.gguf */
    bool               mzg2_dir2_is_mirror;/* true = dual-NVMe mirror, false = split layers */
    uint32_t           drive0_pct;         /* Mirror split % (10..90, default 50) */
    uint32_t           max_context;        /* DSA KV cache capacity (e.g. 8192..65536) */
    uint32_t           slots_per_layer;    /* Expert cache slots per MoE layer (e.g. 200..400) */
    ergo_cache_policy  cache_policy;       /* Default: ERGO_CACHE_POLICY_GLOBAL_DLFU */
    double             dlfu_half_life;     /* Default: 32.0 */
    bool               static_q8;          /* Quantize BF16 static matmuls to Q8_128 */
    bool               disk_embed;         /* Stream token_embd rows via pread (saves 1.5-2.75 GiB RAM) */
    bool               mtp_draft_q4;       /* Draft-only Q4_32 shadow of output.weight for MTP (100% quality-neutral) */
    bool               shortcut_prefetch;  /* true = early-router io_uring prefetch before attn */
    bool               force_raw_gguf;     /* Ignore mzg2_dir even if provided (for A/B) */
    bool               enable_rollback;    /* Allocate 3 GDP rollback snapshots even without MTP */
    uint32_t           prefill_chunk_size; /* 0 -> default 64 (max NC5F_MAX_PREFILL_CHUNK) */
    uint32_t           kv_slots;           /* Max concurrent session slots (0 -> 1, max NC5F_SCHED_MAX_SLOTS) */
    uint32_t           max_batch;          /* Max continuous-batch decode lanes (0 -> 1, max NC5F_MAX_VERIFY_BATCH=4) */
    bool               gdp_host_park;      /* Park inactive slot GDP state & checkpoints in host RAM (0 B GTT) */
    uint32_t           protect_min_tokens; /* Size-aware LRU shield threshold (0 -> 2048) */
} nc5f_worker_config;

typedef struct {
    uint32_t kv_slots_total;
    uint32_t kv_slots_active;
    uint32_t kv_slots_parked;
    uint32_t kv_pages_used;
    uint32_t kv_pages_total;
    uint32_t kv_pages_shared;
    uint64_t kv_radix_dedup_hits;
    uint64_t kv_cow_detaches;
    uint64_t slot_evictions;
} nc5f_kv_stats;

typedef struct {
    double   total_ms;
    double   router_sync_ms;
    double   io_wait_ms;      /* Exposed CPU wall time waiting on io_uring CQEs */
    uint32_t cache_hits;
    uint32_t cache_misses;
    uint32_t mzg2_misses;
    uint32_t raw_misses;
    uint32_t unique_experts;  /* Sum of unique routed experts across 36 MoE layers */
    uint32_t next_token_id;
    float    next_token_logit;
} nc5f_step_stats;

typedef struct {
    double   total_ms;
    double   draft_ms;
    double   verify_ms;
    double   verify_io_wait_ms;
    double   verify_router_ms;
    double   rollback_ms;
    double   mtp_catchup_ms;
    uint32_t k_drafted;
    uint32_t accepted_drafts; /* 0..K */
    uint32_t emitted_tokens;  /* accepted_drafts + 1 */
    uint32_t cache_hits;
    uint32_t cache_misses;
    uint32_t mzg2_misses;
    uint32_t raw_misses;
    uint32_t unique_experts;
    uint32_t draft_ids[NC5F_MAX_VERIFY_BATCH];
    uint32_t emitted_ids[NC5F_MAX_VERIFY_BATCH];
    float    emitted_logits[NC5F_MAX_VERIFY_BATCH];
} nc5f_spec_stats;

bool nc5f_worker_create(nc5f_worker             **out,
                        const nc5f_worker_config *cfg,
                        char                     *error,
                        size_t                    error_size);

void nc5f_worker_destroy(nc5f_worker *w);

bool nc5f_worker_has_mtp(const nc5f_worker *w);

/* Runtime A/B toggles (no model reload needed!). */
void nc5f_worker_set_shortcut_prefetch(nc5f_worker *w, bool enabled);
void nc5f_worker_set_force_raw(nc5f_worker *w, bool force_raw);

/* Reset KV + GDP + MTP state for a fresh prompt (optionally reset expert cache too). */
bool nc5f_worker_reset_state(nc5f_worker *w, bool reset_cache, char *error, size_t error_size);

/*
 * Run one token through all 52 layers at current sequence position (and advance pos++).
 * If compute_logits is true, runs output_norm + lm_head + argmax and fills stats->next_token_id.
 * If out_logits_f32_opt != NULL and compute_logits is true, copies full 262,144 F32 logits to host.
 */
bool nc5f_worker_step_token(nc5f_worker     *w,
                            uint32_t         token_id,
                            bool             compute_logits,
                            float           *out_logits_f32_opt,
                            nc5f_step_stats *stats,
                            char            *error,
                            size_t           error_size);

/*
 * Run B in [1..4] consecutive tokens through all 52 layers with weight-reuse static GEMMs
 * and grouped MXFP4 routed expert execution. Advances seq_pos by B.
 * If save_snapshots is true (requires MTP or enable_rollback), saves post-token GDP state
 * snapshots for keep_count in [1..B-1] so nc5f_worker_rollback() can restore cleanly.
 */
bool nc5f_worker_step_batch(nc5f_worker     *w,
                            const uint32_t  *token_ids,
                            uint32_t         B,
                            bool             compute_logits,
                            bool             save_snapshots,
                            uint32_t        *out_next_ids,
                            float           *out_next_logits,
                            float           *out_last_logits_f32_opt,
                            nc5f_step_stats *stats,
                            char            *error,
                            size_t           error_size);

/*
 * Roll back the most recent save_snapshots=true batch step to keep only `keep_count`
 * tokens (1 <= keep_count < last_batch_B). Restores GDP state and rewinds seq_pos.
 */
bool nc5f_worker_rollback(nc5f_worker *w,
                          uint32_t     keep_count,
                          char        *error,
                          size_t       error_size);

/*
 * Batched prefill (B <= 4) over prompt_ids[0..n_prompt-1] plus exact MTP KV catch-up
 * when MTP is loaded. Produces the first generated token and leaves MTP ready to draft.
 */
bool nc5f_worker_prefill(nc5f_worker     *w,
                         const uint32_t  *prompt_ids,
                         size_t           n_prompt,
                         bool             use_batch,
                         uint32_t        *out_first_token,
                         float           *out_first_logit,
                         nc5f_step_stats *stats,
                         char            *error,
                         size_t           error_size);

/* Same as nc5f_worker_prefill, invoking on_chunk(done, total, ud) after each chunk.
 * Returning false from on_chunk cancels prefill early (sets *cancelled_out = true). */
typedef bool (*nc5f_prefill_progress_fn)(size_t done, size_t total, void *ud);

bool nc5f_worker_prefill_ex(nc5f_worker             *w,
                            const uint32_t          *prompt_ids,
                            size_t                   n_prompt,
                            bool                     use_batch,
                            nc5f_prefill_progress_fn on_chunk,
                            void                    *on_chunk_ud,
                            bool                    *cancelled_out,
                            uint32_t                *out_first_token,
                            float                   *out_first_logit,
                            nc5f_step_stats         *stats,
                            char                    *error,
                            size_t                   error_size);

/*
 * Execute ONE continuous-batched decode step across B in [1..max_batch] distinct active session slots
 * in a single trunk forward pass (reading static weights once across all B sessions) + batched MTP KV
 * catch-up so single-user MTP K>=1 re-engages instantaneously when B drops back to 1.
 * Advances each slot's seq_pos and mtp_kv_pos by 1, and populates w->logits_f32[0..B-1] for
 * nc5f_worker_sample_logits_row().
 */
bool nc5f_worker_step_multislot(nc5f_worker     *w,
                                const uint32_t  *slot_ids,
                                const uint32_t  *token_ids,
                                uint32_t         B,
                                uint32_t        *out_next_ids,
                                float           *out_next_logits,
                                float           *out_all_logits_f32_opt,
                                nc5f_step_stats *stats,
                                char            *error,
                                size_t           error_size);

/* Fast GPU-threshold-compacted sampling from row_idx in [0..B-1] of the most recent batch logits. */
bool nc5f_worker_sample_logits_row(nc5f_worker        *w,
                                   uint32_t            row_idx,
                                   nc5f_sample_params *params,
                                   uint32_t           *out_token_id,
                                   char               *error,
                                   size_t              error_size);

uint32_t nc5f_worker_max_context(const nc5f_worker *w);
uint32_t nc5f_worker_seq_pos(const nc5f_worker *w);
uint32_t nc5f_worker_slot_seq_pos(const nc5f_worker *w, uint32_t slot_id);
uint32_t nc5f_worker_max_batch(const nc5f_worker *w);
bool     nc5f_worker_using_mzg2(const nc5f_worker *w);
bool     nc5f_worker_is_static_q8(const nc5f_worker *w);

/*
 * One native MTP speculative step: drafts K in [1..3] tokens using resident blk.52 +
 * shared trunk output_head, verifies [last_token, draft_0..draft_{K-1}] in a single B=K+1
 * trunk pass, greedily accepts a in [0..K] drafts + 1 bonus token, rolls back GDP/DSA if a < K,
 * and catches up MTP KV for accepted tokens.
 */
bool nc5f_worker_speculate_step(nc5f_worker     *w,
                                uint32_t         last_token,
                                uint32_t         K,
                                nc5f_spec_stats *stats,
                                char            *error,
                                size_t           error_size);

/* Copy the most recent single-token/last-token F32 logits [262144] to host (for sampling). */
bool nc5f_worker_copy_last_logits_f32(const nc5f_worker *w, float *out_logits_f32, char *error, size_t error_size);

/* Fast GPU-threshold-compacted sampling from the most recent logits row. */
bool nc5f_worker_sample_last_logits(nc5f_worker        *w,
                                    nc5f_sample_params *params,
                                    uint32_t           *out_token_id,
                                    char               *error,
                                    size_t              error_size);

/*
 * Lossless speculative rejection sampling (Leviathan/Chen) for temperature > 0.
 * Delegates directly to nc5f_worker_speculate_step() when temperature <= 1e-6f.
 * Preserves the exact target distribution (temperature, top_k, top_p) while
 * verifying K drafts in a single weight-reuse B=K+1 trunk pass.
 */
bool nc5f_worker_speculate_sample_step(nc5f_worker        *w,
                                       uint32_t            last_token,
                                       uint32_t            K,
                                       nc5f_sample_params *params,
                                       nc5f_spec_stats    *stats,
                                       char               *error,
                                       size_t              error_size);

/*
 * Multi-turn turn-boundary GDP + DSA KV prefix reuse (~62.9 MiB VRAM checkpoint).
 * Compares prompt_ids[0..n_prompt-1] against live end-of-turn state (0 copy) and
 * the saved prompt-boundary snapshot (~0.3 ms D2D GDP restore + O(1) KV truncate).
 * Restores the longest strict prefix (< n_prompt) into live state (or resets to 0)
 * and returns the reused prefix token count in *out_reused_len.
 */
bool nc5f_worker_prepare_prefix(nc5f_worker    *w,
                                const uint32_t *prompt_ids,
                                size_t          n_prompt,
                                uint32_t       *out_reused_len,
                                char           *error,
                                size_t          error_size);

/* Save current post-prefill state as the prompt-boundary prefix checkpoint. */
bool nc5f_worker_save_prefix_checkpoint(nc5f_worker *w,
                                        char        *error,
                                        size_t       error_size);

void nc5f_worker_invalidate_prefix(nc5f_worker *w);

/*
 * Prefill with optional per-position BF16 [NC5F_HIDDEN_SIZE] embedding overrides
 * (NULL entries use trunk token_embd[prompt_ids[i]]; non-NULL entries inject
 * multimodal embeddings such as Pixtral vision patches + [IMG_BREAK]).
 */
bool nc5f_worker_prefill_embd_ex(nc5f_worker              *w,
                                 const uint32_t           *prompt_ids,
                                 const uint16_t *const    *embd_overrides_opt,
                                 size_t                    n_prompt,
                                 bool                      use_batch,
                                 nc5f_prefill_progress_fn  on_chunk,
                                 void                     *on_chunk_ud,
                                 bool                     *cancelled_out,
                                 uint32_t                 *out_first_token,
                                 float                    *out_first_logit,
                                 nc5f_step_stats          *stats,
                                 char                     *error,
                                 size_t                    error_size);

/*
 * Execute ONE prefill chunk (chunk_len <= prefill_chunk_size) on the currently active slot,
 * advancing seq_pos and MTP KV catch-up. Used by both nc5f_worker_prefill_embd_ex and
 * chunk-boundary-preemptive multi-slot server scheduling.
 */
bool nc5f_worker_prefill_chunk_step(nc5f_worker           *w,
                                    const uint32_t        *chunk_ids,
                                    const uint16_t *const *chunk_embd_overrides_opt,
                                    uint32_t               chunk_len,
                                    bool                   is_last_chunk,
                                    uint32_t              *out_first_token,
                                    float                 *out_first_logit,
                                    nc5f_step_stats       *stats,
                                    char                  *error,
                                    size_t                 error_size);

/*
 * Multi-slot paged KV session isolation API:
 * - acquire_slot_for_prompt: finds best prefix match across PARKED slots (or empty/victim),
 *   reclaims pages if needed, activates the slot, restores prefix state, and reserves pages
 *   for n_prompt. Returns NC5F_SELECT_DEFER_* cleanly when active slots hold needed resources.
 * - activate_slot: swaps live GPU GDP working set to slot_id (parking outgoing slot to host/GPU).
 * - release_slot: transitions ACTIVE slot to PARKED (if keep_parked && non-vision) or EMPTY.
 */
bool nc5f_worker_acquire_slot_for_prompt(nc5f_worker        *w,
                                         const uint32_t     *prompt_ids,
                                         size_t              n_prompt,
                                         bool                allow_prefix_reuse,
                                         nc5f_select_status *out_status,
                                         uint32_t           *out_slot_id,
                                         uint32_t           *out_reused_len,
                                         char               *error,
                                         size_t              error_size);

/*
 * Multimodal-aware + Active-Slot CoW-forking slot acquisition:
 * - Matches PARKED slots on exact (prompt_ids + vision_spans sha256/pos/len) prefix.
 * - Also checks ACTIVE slots' immutable prompt-boundary checkpoints for CoW KV page fork
 *   (0 duplicate full 256-token KV pages + GDP snapshot restore).
 */
bool nc5f_worker_acquire_slot_for_prompt_mm(nc5f_worker            *w,
                                            const uint32_t         *prompt_ids,
                                            size_t                  n_prompt,
                                            const nc5f_vision_span *vision_spans_opt,
                                            size_t                  n_vision_spans,
                                            bool                    allow_prefix_reuse,
                                            nc5f_select_status     *out_status,
                                            uint32_t               *out_slot_id,
                                            uint32_t               *out_reused_len,
                                            char                   *error,
                                            size_t                  error_size);

/*
 * Read-only admission estimator matching nc5f_worker_acquire_slot_for_prompt_mm():
 * Evaluates active-slot CoW fork (text + image identity, usable GDP checkpoint, partial-page
 * copy) and parked-slot prefix reuse + refsim eviction without mutating worker or KV pool state.
 * Sets *out_est_pages to the net new physical pages required when feasible (NC5F_SELECT_OK),
 * or to the unshared prompt page cost when deferred.
 */
nc5f_select_status nc5f_worker_estimate_admission_mm(const nc5f_worker      *w,
                                                     const uint32_t         *prompt_ids,
                                                     size_t                  n_prompt,
                                                     const nc5f_vision_span *vision_spans_opt,
                                                     size_t                  n_vision_spans,
                                                     bool                    allow_prefix_reuse,
                                                     uint32_t               *out_est_pages,
                                                     uint32_t               *out_est_reused_len);

/*
 * Pure read-only capacity preflight: returns true iff `slot_id` can grow by `extra_tokens`
 * (including any required CoW detaches and reclaimable PARKED evictions via nc5f_kv_refsim)
 * within max_context and the KV page pool, with zero mutation to worker or pool state.
 */
bool nc5f_worker_slot_can_grow_tokens(const nc5f_worker *w,
                                      uint32_t           slot_id,
                                      uint32_t           extra_tokens);

/*
 * Typed status accessor: returns true iff the immediately preceding failed worker step/prefill
 * call failed strictly due to KV page pool exhaustion (not a GPU/IO/argument fault).
 */
bool nc5f_worker_last_error_kv_exhausted(const nc5f_worker *w);

/*
 * Register the cryptographic image_sha256 spans for the currently active slot before
 * multimodal prefill chunks so vision turns can save prefix checkpoints, park cleanly,
 * and participate in content-addressed Radix CoW KV page deduplication.
 */
bool nc5f_worker_register_slot_vision_spans(nc5f_worker            *w,
                                            const nc5f_vision_span *vision_spans_opt,
                                            size_t                  n_vision_spans,
                                            char                   *error,
                                            size_t                  error_size);

bool nc5f_worker_activate_slot(nc5f_worker *w,
                               uint32_t     slot_id,
                               char        *error,
                               size_t       error_size);

bool nc5f_worker_release_slot(nc5f_worker *w,
                              uint32_t     slot_id,
                              bool         keep_parked,
                              char        *error,
                              size_t       error_size);

void nc5f_worker_get_kv_stats(const nc5f_worker *w, nc5f_kv_stats *out);
void nc5f_worker_get_reclaimable(const nc5f_worker *w, uint32_t *out_slots, uint32_t *out_pages);
uint32_t nc5f_worker_active_slot(const nc5f_worker *w);

/* Reset all slots and deterministically shuffle the KV page free stack (for fragmented-page tests). */
bool nc5f_worker_shuffle_kv_pool(nc5f_worker *w, uint64_t seed, char *error, size_t error_size);

uint64_t nc5f_worker_vm_swap_kib(void);
uint64_t nc5f_worker_vm_rss_kib(void);
void     nc5f_worker_cache_stats(const nc5f_worker *w, ergo_expert_cache_stats *out);

/* Benchmark-only helper: tile existing real prefilled DSA KV/idx rows [0..seq_pos) up to target_pos. */
bool nc5f_worker_tile_kv_to_pos(nc5f_worker *w, uint32_t target_pos, char *error, size_t error_size);

/* Optional diagnostic callback invoked right after each sparse DSA indexer top-K selection
 * (zero overhead when NULL; phase: 0 = decode/verify, 1 = prefill, 2 = MTP). */
typedef void (*nc5f_dsa_trace_cb)(void          *user,
                                  uint32_t       phase,
                                  uint32_t       dsa_layer_idx,
                                  uint32_t       pos0,
                                  uint32_t       batch,
                                  const int32_t *topk_ids_BxK,
                                  uint32_t       k);

void nc5f_worker_set_dsa_trace_cb(nc5f_worker *w, nc5f_dsa_trace_cb cb, void *user);

/* Optional lightweight CPU callback invoked once per trunk layer during chunked prefill
 * on the calling thread (e.g., to emit SSE keepalives during multi-second chunks). */
typedef void (*nc5f_layer_tick_fn)(void *user);
void nc5f_worker_set_layer_tick_cb(nc5f_worker *w, nc5f_layer_tick_fn cb, void *user);

/* Copy `n_rows` logical BF16 K and V rows [0..n_rows) for DSA layer `dsa_idx` to host buffers. */
bool nc5f_worker_copy_dsa_kv_rows(const nc5f_worker *w,
                                  uint32_t           dsa_idx,
                                  uint32_t           n_rows,
                                  uint16_t          *out_k_bf16,
                                  uint16_t          *out_v_bf16,
                                  char              *error,
                                  size_t             error_size);

#ifdef __cplusplus
}
#endif

#endif

#ifndef DS41_WORKER_H
#define DS41_WORKER_H

#include "ds41_architecture.h"
#include "ergo_expert_cache.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds41_worker ds41_worker;

typedef enum {
    DS41_RLENS_OFF         = 0, /* No speculative expert prefetch */
    DS41_RLENS_SCREEN      = 1, /* Diagnostic screening: measure Delta=0.5 & Delta=1.0 recall/precision (no extra I/O) */
    DS41_RLENS_SAME_LAYER  = 2, /* Strictly bit-exact pre-attention R-Lens prefetch (Delta=0.5) */
    DS41_RLENS_CROSS_LAYER = 3, /* Strictly bit-exact cross-layer + same-layer R-Lens prefetch (Delta=1.0+sh -> Delta=0.5) */
} ds41_rlens_mode;

#define DS41_MAX_PREFILL_CHUNK 1920u /* leaves 128-row SWA window inside 2048-row raw ring */
#ifndef DS41_MAX_VERIFY_TOKENS
#define DS41_MAX_VERIFY_TOKENS 8u
#endif

typedef struct {
    const char       *static_gguf_path;    /* Static-only GGUF (9.56 GiB) or Shard 1 GGUF (279 GiB) */
    const char       *engram_gguf_path;    /* Shard 2 GGUF (engram-shard2.gguf, 195 GiB) */
    const char       *mzg2_dir;            /* MZG2-DS41 layer directory (40 layers, ~243 GiB) */
    const char       *mzg2_dir2;           /* Optional second MZG2 mirror directory */
    uint32_t          drive0_pct;          /* Mirror split % [10..90] (0 -> default 50) */
    uint32_t          max_context;         /* KV capacity in tokens (0 -> default 131072) */
    uint32_t          slots_per_layer;     /* Expert cache slots/layer (0 -> default 224) */
    uint32_t          prefill_chunk_size;  /* Prefill chunk cap (0 -> default 512, max 1920) */
    uint32_t          yoco_tail_chunk_size;/* Optional YOCO tail chunk cap (0 -> use prefill_chunk_size, max 1920) */
    ergo_cache_policy cache_policy;        /* Default: ERGO_CACHE_POLICY_GLOBAL_DLFU */
    double            dlfu_half_life;      /* Default: 32.0 */
    bool              compact_kv;          /* true = NVFP4 latent + MXFP4 idx_k (890 B/tok), false = FP16 */
    bool              enable_yoco_tail_skip;/* true = skip L20..39 MoE for prompt tokens < n_prompt - 2560 */
    bool              enable_yoco_append_skip;  /* true (default) = skip L20..39 on long text appends (start_pos > 0) */
    bool              enable_yoco_tail_staircase;/* true (default) = causal-cone early stop inside YOCO tail chunks */
    bool              force_raw_gguf;      /* Ignore mzg2_dir (requires Shard 1 GGUF as static_gguf_path) */
    bool              disable_engram;      /* Diagnostic only: skip Engram lookup (default false) */
    ds41_rlens_mode   rlens_mode;          /* R-Lens Shortcut-MoE prefetch mode (default OFF) */
    uint32_t          rlens_top_k;         /* Predicted experts/token to consider [1..12] (0 -> default 6) */
    uint32_t          rlens_min_layer;     /* First layer to enable R-Lens prefetch (default 0) */
    bool              rlens_adaptive;      /* Auto-pause speculative R-Lens on hot cache, resume on misses (default true) */
} ds41_worker_config;

typedef struct {
    uint64_t hits[DS41_LAYER_COUNT];
    uint64_t misses[DS41_LAYER_COUNT];
    uint64_t unique_experts[DS41_LAYER_COUNT];
    uint64_t io_bytes[DS41_LAYER_COUNT];       /* Total MZG2 bytes read (demand + R-Lens prefetch) attributed to target layer */
    uint64_t rlens_io_bytes[DS41_LAYER_COUNT]; /* Subset of io_bytes from async R-Lens prefetch completions */
    uint64_t layer_visits[DS41_LAYER_COUNT];
} ds41_layer_stats;

typedef struct {
    double   total_ms;
    double   engram_wait_ms;
    double   router_sync_ms;
    double   io_wait_ms;
    uint32_t cache_hits;
    uint32_t cache_misses;
    uint32_t mzg2_misses;
    uint32_t raw_misses;
    uint32_t unique_experts;
    uint32_t rlens_submitted;
    uint32_t rlens_hits;
    uint32_t rlens_ready_hits;
    uint64_t io_bytes_read;
    uint32_t next_token_id;
    float    next_token_logit;
} ds41_step_stats;

typedef struct {
    uint64_t mem_available_bytes;
    uint64_t vm_rss_bytes;
    uint64_t vm_swap_bytes;
} ds41_memory_stats;

void ds41_worker_config_init(ds41_worker_config *cfg);

bool ds41_worker_create(ds41_worker             **out,
                        const ds41_worker_config *cfg,
                        char                     *error,
                        size_t                    error_size);

void ds41_worker_destroy(ds41_worker *w);

/* Reset sequence KV/carry/history state to position 0 (optionally reset expert cache). */
bool ds41_worker_reset_state(ds41_worker *w, bool reset_cache, char *error, size_t error_size);

/* Single-token decode at current seq_pos (advances seq_pos by 1). */
bool ds41_worker_step_token(ds41_worker     *w,
                            uint32_t         token_id,
                            bool             compute_logits,
                            float           *out_logits_f32_opt,
                            ds41_step_stats *stats,
                            char            *error,
                            size_t           error_size);

/* Multi-token exact F32 speculative verify (1 <= B <= 8) at current seq_pos (advances seq_pos by B).
 * Uses bit-exact weight-reusing F32 GEMVs + MXFP4 verify kernels, outputs all B argmax tokens
 * (and optional [B, 129280] F32 logits), and snapshots ratio-2 carry state so ds41_worker_rollback()
 * can rewind cleanly to any accepted position in [pos0 .. pos0 + B]. */
bool ds41_worker_verify_tokens(ds41_worker     *w,
                               const uint32_t  *token_ids,
                               uint32_t         B,
                               uint32_t        *out_next_ids,
                               float           *out_next_logits_opt,
                               float           *out_all_logits_f32_opt,
                               ds41_step_stats *stats,
                               char            *error,
                               size_t           error_size);

/* Roll back sequence position, token history, and ratio-2 carry state to `new_seq_pos`
 * within the most recent verify window [verify_pos0 .. verify_pos0 + verify_B].
 * Single-finalization contract: the first call commits accepted DSpark features for
 * [verify_pos0 .. new_seq_pos) and closes the verify window. Repeating the call at the
 * already-finalized seq_pos is an idempotent no-op returning true; any subsequent call
 * with a different target returns false without mutating worker state. */
bool ds41_worker_rollback(ds41_worker *w,
                          uint32_t     new_seq_pos,
                          char        *error,
                          size_t       error_size);

/* Enable/disable capturing L37/L38/L39 hc_mean target features on device for DSpark injection. */
bool ds41_worker_set_dspark_capture(ds41_worker *w,
                                    bool         enable,
                                    char        *error,
                                    size_t       error_size);

/* Return true if committed exact L37/38/39 DSpark features cover [pos0 .. pos0 + count - 1]. */
bool            ds41_worker_has_dspark_history(const ds41_worker *w,
                                               uint32_t           pos0,
                                               uint32_t           count);
/* Same, checking only the live device ring (ignoring boundary_ckpt). */
bool            ds41_worker_has_dspark_history_live(const ds41_worker *w,
                                                    uint32_t           pos0,
                                                    uint32_t           count);
/* Return true if any device-mutating HIP copy, sync, or I/O drain fault has poisoned this worker. */
bool            ds41_worker_is_device_faulted(const ds41_worker *w);
/* Return device pointer to captured [count, 15360] F32 L37/38/39 features starting at *out_pos0. */
const float    *ds41_worker_get_dspark_features(const ds41_worker *w,
                                                uint32_t          *out_pos0,
                                                uint32_t          *out_count);
const uint16_t *ds41_worker_get_token_embd_bf16(const ds41_worker *w);
void           *ds41_worker_get_stream(const ds41_worker *w);

/* Prompt prefill over prompt_ids[0..n_prompt-1] with automatic chunking and optional YOCO tail-skip.
 * Computes logits + greedy next token for the final prompt token if out_first_token != NULL. */
bool ds41_worker_prefill(ds41_worker     *w,
                         const uint32_t  *prompt_ids,
                         size_t           n_prompt,
                         uint32_t        *out_first_token,
                         float           *out_first_logit,
                         float           *out_last_logits_f32_opt,
                         ds41_step_stats *stats,
                         char            *error,
                         size_t           error_size);

/* Prefill one chunk [1..chunk_cap] and extract F32 logits [T, 129280] for every token
 * in the chunk (used for KLD / perplexity evaluation against llama-perplexity references). */
bool ds41_worker_prefill_chunk_logits(ds41_worker     *w,
                                      const uint32_t  *token_ids,
                                      uint32_t         T,
                                      float           *out_all_logits_f32,
                                      ds41_step_stats *stats,
                                      char            *error,
                                      size_t           error_size);

/* Mixed text + image prefill span:
 *   - Text span:  token_ids != NULL, embd_f32 == NULL (uses token_embd_bf16, Engram, exp_probs_b)
 *   - Image span: embd_f32 != NULL, token_ids == NULL (injects [n_tokens, 5120] F32, skips Engram, uses exp_probs_b_vl) */
typedef struct {
    const uint32_t *token_ids;
    const float    *embd_f32;
    size_t          n_tokens;
} ds41_prefill_span;

bool ds41_worker_prefill_spans(ds41_worker             *w,
                               const ds41_prefill_span *spans,
                               size_t                   n_spans,
                               uint32_t                *out_first_token,
                               float                   *out_first_logit,
                               float                   *out_last_logits_f32_opt,
                               ds41_step_stats         *stats,
                               char                    *error,
                               size_t                   error_size);

/* Chunk-interruptible prefill API for cooperative chunk-boundary preemption.
 * Builds the exact same ChunkPlan (YOCO skip, split tail cap, staircase, DSpark feature capture)
 * as ds41_worker_prefill_spans(). Caller keeps span token_ids / embd_f32 buffers alive until
 * ds41_prefill_cursor_destroy(). */
typedef struct ds41_prefill_cursor ds41_prefill_cursor;

bool     ds41_worker_prefill_begin(ds41_worker             *w,
                                   const ds41_prefill_span *spans,
                                   size_t                   n_spans,
                                   bool                     want_last_logits,
                                   ds41_prefill_cursor    **out_cursor,
                                   char                    *error,
                                   size_t                   error_size);
bool     ds41_worker_prefill_step_chunk(ds41_worker         *w,
                                        ds41_prefill_cursor *cur,
                                        bool                 allow_engram_lookahead,
                                        uint32_t            *out_first_token,
                                        float               *out_first_logit,
                                        float               *out_last_logits_f32_opt,
                                        bool                *out_done,
                                        bool                *out_safe_to_preempt,
                                        ds41_step_stats     *stats,
                                        char                *error,
                                        size_t               error_size);
void     ds41_worker_prefill_yield(ds41_worker *w);
uint32_t ds41_prefill_cursor_total_chunks(const ds41_prefill_cursor *cur);
uint32_t ds41_prefill_cursor_done_chunks(const ds41_prefill_cursor *cur);
size_t   ds41_prefill_cursor_remaining_tokens(const ds41_prefill_cursor *cur);
void     ds41_prefill_cursor_destroy(ds41_prefill_cursor *cur);

/* Exact multi-turn prefix reuse: checks whether KV/SWA/ratio-2 carry state can be
 * truncated bit-identically to `new_seq_pos` (must be even, within raw SWA ring window,
 * and past any YOCO-skipped prefix). Returns true if truncated; false if caller should
 * reset_state() and prefill from 0. */
bool ds41_worker_can_truncate(const ds41_worker *w, uint32_t new_seq_pos);
/* Same, checking only the live 2048-row raw SWA ring (ignoring boundary_ckpt). */
bool ds41_worker_can_truncate_live(const ds41_worker *w, uint32_t new_seq_pos);
bool ds41_worker_truncate(ds41_worker *w, uint32_t new_seq_pos, char *error, size_t error_size);

/* Lightweight host-RAM prompt-boundary checkpoint (~13-25 MiB, 0 B GPU/GTT).
 * Captures trailing raw SWA ring rows [pos - raw_rows .. pos) across 40 layers plus trailing
 * committed DSpark history right before autoregressive decode. Because compressed KV and indexer
 * prefixes [0..pos) are strictly append-only past an even `pos`, ds41_worker_can_truncate() and
 * ds41_worker_truncate() transparently recover the exact boundary even after a >1,920-token reply
 * (including rolled-back speculative verification writes) wraps the 2,048-row raw SWA ring. */
typedef struct ds41_boundary_checkpoint ds41_boundary_checkpoint;

bool ds41_worker_save_boundary_checkpoint(ds41_worker *w,
                                          uint32_t     pos,
                                          uint32_t     max_raw_rows,
                                          char        *error,
                                          size_t       error_size);
void ds41_worker_clear_boundary_checkpoint(ds41_worker *w);
bool ds41_worker_has_boundary_checkpoint(const ds41_worker *w, uint32_t *out_pos);
bool ds41_worker_detach_boundary_checkpoint(ds41_worker               *w,
                                            ds41_boundary_checkpoint **out);
void ds41_worker_attach_boundary_checkpoint(ds41_worker              *w,
                                            ds41_boundary_checkpoint *ckpt);
void ds41_boundary_checkpoint_destroy(ds41_boundary_checkpoint *ckpt);
ds41_boundary_checkpoint *ds41_boundary_checkpoint_clone(const ds41_boundary_checkpoint *ckpt);
size_t ds41_boundary_checkpoint_bytes(const ds41_boundary_checkpoint *ckpt);

/* Host-RAM / NVMe-tiered session parking snapshots (0 bytes GPU/GTT allocated; dynamically sized
 * to seq_pos). Captures exact compressed KV, indexer keys, trailing raw SWA ring rows, ratio-2
 * carry state, committed DSpark L37/38/39 feature history, and token history so side requests
 * never evict a long coding session's warm prefix. */
typedef struct ds41_session_snapshot ds41_session_snapshot;

/* Lightweight (~200 B) metadata mirror allowing prefix scoring of disk-parked slots with 0 disk I/O. */
typedef struct {
    bool     compact_kv;
    uint32_t seq_pos;
    uint32_t wmma_prefix_valid_to;
    uint32_t yoco_valid_from;
    uint32_t raw_from;
    uint32_t raw_count;
    uint32_t raw_valid_from[DS41_LAYER_COUNT];
    uint32_t dspark_hist_valid_from;
    uint32_t dspark_hist_valid_to;
    bool     has_dspark_hist;
    size_t   total_bytes;
} ds41_snapshot_meta;

static inline bool ds41_snapshot_meta_can_truncate(const ds41_snapshot_meta *m, uint32_t new_seq_pos)
{
    if (!m) return false;
    if (new_seq_pos == 0u || new_seq_pos > m->seq_pos) return false;
    if ((new_seq_pos & 1u) != 0u) return false;
    const uint32_t swa_first_needed =
        (new_seq_pos > DS41_ATTN_SWA_WINDOW) ? (new_seq_pos - DS41_ATTN_SWA_WINDOW) : 0u;
    const uint32_t ring_floor = m->raw_from;
    if (ring_floor > 0u && swa_first_needed < ring_floor) return false;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        const uint32_t layer_floor = (m->raw_valid_from[l] > ring_floor) ? m->raw_valid_from[l] : ring_floor;
        if (layer_floor > 0u && swa_first_needed < layer_floor) return false;
    }
    return true;
}

static inline bool ds41_snapshot_meta_has_dspark_history(const ds41_snapshot_meta *m,
                                                         uint32_t                  pos0,
                                                         uint32_t                  count)
{
    if (!m) return false;
    if (count == 0u) return true;
    if (!m->has_dspark_hist) return false;
    return (pos0 >= m->dspark_hist_valid_from) && (pos0 + count <= m->dspark_hist_valid_to);
}

bool     ds41_worker_save_snapshot(const ds41_worker      *w,
                                   uint32_t                max_raw_rows,
                                   ds41_session_snapshot **out,
                                   char                   *error,
                                   size_t                  error_size);
bool     ds41_worker_restore_snapshot(ds41_worker                 *w,
                                      const ds41_session_snapshot *snap,
                                      char                        *error,
                                      size_t                       error_size);
void     ds41_session_snapshot_destroy(ds41_session_snapshot *snap);
size_t   ds41_session_snapshot_bytes(const ds41_session_snapshot *snap);
uint32_t ds41_session_snapshot_seq_pos(const ds41_session_snapshot *snap);
bool     ds41_session_snapshot_is_compact_kv(const ds41_session_snapshot *snap);
void     ds41_session_snapshot_get_meta(const ds41_session_snapshot *snap, ds41_snapshot_meta *out);
bool     ds41_session_snapshot_can_truncate(const ds41_session_snapshot *snap, uint32_t new_seq_pos);
bool     ds41_session_snapshot_has_dspark_history(const ds41_session_snapshot *snap,
                                                  uint32_t                     pos0,
                                                  uint32_t                     count);
uint32_t ds41_session_snapshot_wmma_prefix_len(const ds41_session_snapshot *snap);
uint32_t ds41_session_snapshot_yoco_valid_from(const ds41_session_snapshot *snap);
bool     ds41_session_snapshot_save_file(const ds41_session_snapshot *snap,
                                         const char                  *path,
                                         char                        *error,
                                         size_t                       error_size);
bool     ds41_session_snapshot_load_file(const char                  *path,
                                         ds41_session_snapshot      **out,
                                         char                        *error,
                                         size_t                       error_size);

/* Optional diagnostic hook: capture the last token's post-layer inpL [4, 5120] F32 after layer `layer`
 * (pass layer < 0 to disable). `out_buf_20480` must stay valid during step/prefill. */
void ds41_worker_set_layer_dump(ds41_worker *w, int32_t layer, float *out_buf_20480);

/* Reset / print R-Lens screening report when configured with DS41_RLENS_SCREEN. */
void ds41_worker_reset_rlens_screen(ds41_worker *w);
void ds41_worker_print_rlens_screen(const ds41_worker *w);

uint32_t ds41_worker_seq_pos(const ds41_worker *w);
uint32_t ds41_worker_wmma_prefix_len(const ds41_worker *w);
uint32_t ds41_worker_yoco_valid_from(const ds41_worker *w);
uint32_t ds41_worker_max_context(const ds41_worker *w);
uint32_t ds41_worker_prefill_chunk_cap(const ds41_worker *w);
uint32_t ds41_worker_yoco_tail_chunk_cap(const ds41_worker *w);
bool     ds41_worker_yoco_enabled(const ds41_worker *w);
bool     ds41_worker_yoco_append_skip_enabled(const ds41_worker *w);
bool     ds41_worker_yoco_tail_staircase_enabled(const ds41_worker *w);
bool     ds41_worker_is_compact_kv(const ds41_worker *w);
bool     ds41_worker_is_rlens_adaptive(const ds41_worker *w);
bool     ds41_worker_is_rlens_paused(const ds41_worker *w);
void     ds41_worker_get_yoco_residency(const ds41_worker *w,
                                        uint32_t          *out_lower_res,
                                        uint32_t          *out_upper_res);
bool     ds41_worker_get_memory_stats(ds41_memory_stats *out);

/* Runtime A/B controls (within allocated scratch_cap) + per-layer telemetry. */
bool     ds41_worker_set_prefill_caps(ds41_worker *w, uint32_t prefix_cap, uint32_t tail_cap);
void     ds41_worker_set_yoco_modes(ds41_worker *w, bool tail_skip, bool append_skip, bool tail_staircase);
void     ds41_worker_reset_layer_stats(ds41_worker *w);
void     ds41_worker_get_layer_stats(const ds41_worker *w, ds41_layer_stats *out);

/* Diagnostic depth benchmark helper: cyclically tile an even populated prefix [0..seq_pos)
 * up to even target_pos <= max_context in O(log(target/src)) D2D copies so 128K..1M filled
 * depth decode/indexer latency and memory headroom can be measured cleanly without hour-long
 * cold prefills. */
bool     ds41_worker_tile_kv_to_pos(ds41_worker *w,
                                    uint32_t     target_pos,
                                    char        *error,
                                    size_t       error_size);

/* Minimum chunk size that runs full prefill WMMA across ALL 40 layers, including
 * sparse attention (T > 16), dense/shared GEMMs (T > 8), and ratio-2 indexer_attn_k
 * (n_emit = floor(T/2) > 8 at even pos0 -> T >= 18). */
#define DS41_MIN_FULL_WMMA_CHUNK 18u

/* Compute the even relative YOCO skip length `skip_len` in [0 .. n_append - DS41_YOCO_TAIL_CONE]
 * when appending `n_append` tokens onto an existing valid prefix at `start_pos` (even, or 0 for fresh).
 * Ensures BOTH the skipped span [start_pos .. start_pos + skip_len) (mod prefix_cap) and the
 * full-depth tail [start_pos + skip_len .. start_pos + n_append) (mod tail_cap) contain zero
 * short (< 18-row) chunks when caps >= 36. */
static inline size_t ds41_yoco_compute_append_skip_len(size_t   start_pos,
                                                       size_t   n_append,
                                                       uint32_t prefix_cap,
                                                       uint32_t tail_cap,
                                                       bool     yoco_on)
{
    if (!yoco_on || (start_pos & 1u) != 0u || n_append <= DS41_YOCO_TAIL_CONE) return 0u;
    if (prefix_cap == 0u || tail_cap == 0u) return 0u;
    size_t skip_len = (n_append - DS41_YOCO_TAIL_CONE) & ~(size_t)1u;
    if (prefix_cap >= (2u * DS41_MIN_FULL_WMMA_CHUNK) &&
        tail_cap   >= (2u * DS41_MIN_FULL_WMMA_CHUNK)) {
        while (skip_len >= DS41_MIN_FULL_WMMA_CHUNK) {
            const size_t s_rem = skip_len % prefix_cap;
            const size_t t_rem = (n_append - skip_len) % tail_cap;
            const bool s_bad = (s_rem >= 1u && s_rem < DS41_MIN_FULL_WMMA_CHUNK);
            const bool t_bad = (t_rem >= 1u && t_rem < DS41_MIN_FULL_WMMA_CHUNK);
            if (!s_bad && !t_bad) return skip_len;
            skip_len = (skip_len >= 2u) ? (skip_len - 2u) : 0u;
        }
        return 0u;
    }
    return (skip_len >= DS41_MIN_FULL_WMMA_CHUNK) ? skip_len : 0u;
}

/* Compute the even YOCO tail-skip boundary for a fresh prefill from pos 0 with independent
 * prefix_cap (skipped span) and tail_cap (non-skipped tail). */
static inline size_t ds41_yoco_compute_skip_end_ex(size_t   n_prompt,
                                                   uint32_t prefix_cap,
                                                   uint32_t tail_cap,
                                                   bool     yoco_on)
{
    return ds41_yoco_compute_append_skip_len(0u, n_prompt, prefix_cap, tail_cap, yoco_on);
}

static inline size_t ds41_yoco_compute_skip_end(size_t   n_prompt,
                                                uint32_t chunk_cap,
                                                bool     yoco_on)
{
    return ds41_yoco_compute_skip_end_ex(n_prompt, chunk_cap, chunk_cap, yoco_on);
}

/* For a YOCO tail chunk covering relative positions [rel_start .. rel_end) within a tail
 * of length `total_tail >= DS41_YOCO_TAIL_CONE` (measured from yoco_valid_from): returns the
 * layer S in [21..40] at which this chunk may stop immediately after writing raw_kv_ring[S]
 * (S == 40 means run all 40 layers completely). Preserves the exact 2,414-row logit and
 * 2,419-row DSpark causal light cones identically to full 40-layer tail execution. */
static inline uint32_t ds41_yoco_staircase_stop_layer(size_t rel_end, size_t total_tail)
{
    if (total_tail < DS41_YOCO_TAIL_CONE || rel_end >= total_tail) return DS41_LAYER_COUNT;
    const size_t step = DS41_ATTN_SWA_WINDOW - 1u; /* 127 */
    const size_t hops = (rel_end + step - 1u) / step;
    const size_t stop = (size_t)DS41_YOCO_TAIL_FIRST + hops;
    return (stop < (size_t)DS41_LAYER_COUNT) ? (uint32_t)stop : DS41_LAYER_COUNT;
}

/* Align prefix reuse keep length (even, <= max_keep) so reused prefill matches fresh
 * prefill's final-chunk arithmetic regime bit-for-bit:
 *   - If fresh prefill ends on a short chunk (1..17 rows), preserve the EXACT fresh
 *     final chunk boundary (suffix ends with `fresh_last_T` rows) or fall back to 0.
 *   - If fresh prefill ends in full WMMA (>= 18 rows), keep every suffix chunk >= 18 rows. */
static inline uint32_t ds41_align_prefix_keep_ex(size_t   n_prompt,
                                                 uint32_t max_keep,
                                                 uint32_t prefix_cap,
                                                 uint32_t tail_cap,
                                                 bool     yoco_on)
{
    if (n_prompt == 0u || max_keep == 0u || prefix_cap == 0u || tail_cap == 0u) return 0u;
    const size_t skip_end = ds41_yoco_compute_skip_end_ex(n_prompt, prefix_cap, tail_cap, yoco_on);
    const size_t fresh_tail = n_prompt - skip_end;
    const uint32_t fresh_cap = (skip_end > 0u) ? tail_cap : prefix_cap;
    const uint32_t fresh_last_T = (uint32_t)(((fresh_tail - 1u) % fresh_cap) + 1u);

    if (fresh_last_T < DS41_MIN_FULL_WMMA_CHUNK) {
        const uint32_t max_boundary = (uint32_t)(n_prompt - fresh_last_T);
        if (max_boundary == 0u) return 0u;
        const uint32_t lim = (max_keep < max_boundary) ? max_keep : max_boundary;
        const uint32_t back_chunks = (max_boundary - lim + prefix_cap - 1u) / prefix_cap;
        if ((uint64_t)back_chunks * prefix_cap >= max_boundary) return 0u;
        uint32_t k = max_boundary - back_chunks * prefix_cap;
        if ((k & 1u) != 0u) {
            if ((prefix_cap & 1u) != 0u && k > prefix_cap) k -= prefix_cap;
            else return 0u;
        }
        return k;
    }

    if (n_prompt <= DS41_MIN_FULL_WMMA_CHUNK) return 0u;
    const uint32_t lim = (uint32_t)(n_prompt - DS41_MIN_FULL_WMMA_CHUNK);
    uint32_t k = (max_keep < lim) ? max_keep : lim;
    k &= ~1u;
    if (k > 0u) {
        const uint32_t pf = (uint32_t)n_prompt - k;
        const uint32_t rem = pf % prefix_cap;
        if (rem > 0u && rem < DS41_MIN_FULL_WMMA_CHUNK) {
            const uint32_t bump = ((DS41_MIN_FULL_WMMA_CHUNK - rem + 1u) & ~1u);
            k = (k >= bump) ? (k - bump) : 0u;
            if (k > 0u) {
                const uint32_t rem2 = ((uint32_t)n_prompt - k) % prefix_cap;
                if (rem2 > 0u && rem2 < DS41_MIN_FULL_WMMA_CHUNK) k = 0u;
            }
        }
    }
    return k;
}

static inline uint32_t ds41_align_prefix_keep(size_t   n_prompt,
                                              uint32_t max_keep,
                                              uint32_t chunk_cap,
                                              bool     yoco_on)
{
    return ds41_align_prefix_keep_ex(n_prompt, max_keep, chunk_cap, chunk_cap, yoco_on);
}

/* Exact upper-YOCO SWA causal reach (L20 computes raw_kv/comp_kv/idx_k for all 0..N-1 even
 * during tail_skip, so L20 output / L21 input is exact for all p >= yoco_valid_from):
 *   - Final logits (L39 output at p = n_prompt - 1): crosses 19 upper SWA layers (L21..39),
 *     reach = 19 * 127 = 2413 -> exact iff yoco_valid_from <= n_prompt - 2414.
 *   - DSpark target features (L37/38/39 layer INPUTS = L36/37/38 outputs at p = n_prompt - 133):
 *     worst case is L39 input = L38 output, crossing 18 upper SWA layers (L21..38),
 *     reach = 18 * 127 = 2286 -> exact iff yoco_valid_from <= n_prompt - 2419.
 * Checking both bounds strictly keeps 10,772 -> 10,678 / 10,677 warm and bit-exact (0.000000
 * across all 129,280 logits and all 133 DSpark rows) while rejecting out-of-cone rewinds
 * such as 10,772 -> 10,440. */
#ifndef DS41_DSPARK_INJECT_KEEP
#define DS41_DSPARK_INJECT_KEEP 133u /* SWA 128 + block_size 5 */
#endif
#define DS41_YOCO_UPPER_SWA_REACH \
    ((DS41_LAYER_COUNT - (DS41_YOCO_TAIL_FIRST + 1u)) * (DS41_ATTN_SWA_WINDOW - 1u))
#define DS41_YOCO_DSPARK_SWA_REACH \
    ((DS41_LAYER_COUNT - 1u - (DS41_YOCO_TAIL_FIRST + 1u)) * (DS41_ATTN_SWA_WINDOW - 1u))

static inline bool ds41_yoco_rewind_safe_ex(uint32_t yoco_valid_from,
                                            size_t   n_prompt,
                                            uint32_t prefix_cap,
                                            uint32_t tail_cap,
                                            bool     yoco_on,
                                            bool     has_dspark)
{
    if (yoco_valid_from == 0u || n_prompt == 0u) return true;
    const size_t fresh_skip = ds41_yoco_compute_skip_end_ex(n_prompt, prefix_cap, tail_cap, yoco_on);
    if ((size_t)yoco_valid_from <= fresh_skip) return true;
    const size_t logit_req = 1u + (size_t)DS41_YOCO_UPPER_SWA_REACH; /* 2414 */
    if (n_prompt < logit_req || (size_t)yoco_valid_from > (n_prompt - logit_req)) return false;
    if (has_dspark) {
        const size_t dspark_req = (size_t)DS41_DSPARK_INJECT_KEEP + (size_t)DS41_YOCO_DSPARK_SWA_REACH; /* 2419 */
        if (n_prompt < dspark_req || (size_t)yoco_valid_from > (n_prompt - dspark_req)) return false;
    }
    return true;
}

static inline bool ds41_yoco_rewind_safe(uint32_t yoco_valid_from,
                                         size_t   n_prompt,
                                         uint32_t chunk_cap,
                                         bool     yoco_on,
                                         bool     has_dspark)
{
    return ds41_yoco_rewind_safe_ex(yoco_valid_from, n_prompt, chunk_cap, chunk_cap, yoco_on, has_dspark);
}

/* Decline weak prefix hits when restarting from 0 with YOCO tail-skip saves strictly > 20%
 * relative to reuse layer-token work: (reuse - restart) / reuse > 0.20 <=> 4 * reuse > 5 * restart. */
static inline bool ds41_should_yoco_restart(size_t n_prompt, uint32_t keep_len, bool yoco_on)
{
    if (!yoco_on || n_prompt <= DS41_YOCO_TAIL_CONE || keep_len == 0u) return false;
    const uint64_t reuse_work   = 40ull * (uint64_t)(n_prompt - keep_len);
    const uint64_t restart_work = 21ull * (uint64_t)n_prompt +
                                  19ull * (uint64_t)DS41_YOCO_TAIL_CONE;
    return (reuse_work * 4ull) > (restart_work * 5ull);
}

#ifdef __cplusplus
}
#endif

#endif

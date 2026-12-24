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

typedef struct {
    const char       *static_gguf_path;    /* Static-only GGUF (9.56 GiB) or Shard 1 GGUF (279 GiB) */
    const char       *engram_gguf_path;    /* Shard 2 GGUF (engram-shard2.gguf, 195 GiB) */
    const char       *mzg2_dir;            /* MZG2-DS41 layer directory (40 layers, ~243 GiB) */
    const char       *mzg2_dir2;           /* Optional second MZG2 mirror directory */
    uint32_t          drive0_pct;          /* Mirror split % [10..90] (0 -> default 50) */
    uint32_t          max_context;         /* KV capacity in tokens (0 -> default 131072) */
    uint32_t          slots_per_layer;     /* Expert cache slots/layer (0 -> default 224) */
    uint32_t          prefill_chunk_size;  /* Prefill chunk cap (0 -> default 512, max 1024) */
    ergo_cache_policy cache_policy;        /* Default: ERGO_CACHE_POLICY_GLOBAL_DLFU */
    double            dlfu_half_life;      /* Default: 32.0 */
    bool              compact_kv;          /* true = NVFP4 latent + MXFP4 idx_k (890 B/tok), false = FP16 */
    bool              enable_yoco_tail_skip;/* true = skip L20..39 MoE for prompt tokens < n_prompt - 2560 */
    bool              force_raw_gguf;      /* Ignore mzg2_dir (requires Shard 1 GGUF as static_gguf_path) */
    bool              disable_engram;      /* Diagnostic only: skip Engram lookup (default false) */
    ds41_rlens_mode   rlens_mode;          /* R-Lens Shortcut-MoE prefetch mode (default OFF) */
    uint32_t          rlens_top_k;         /* Predicted experts/token to consider [1..12] (0 -> default 6) */
    uint32_t          rlens_min_layer;     /* First layer to enable R-Lens prefetch (default 0) */
    bool              rlens_adaptive;      /* Auto-pause speculative R-Lens on hot cache, resume on misses (default true) */
} ds41_worker_config;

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
 * within the most recent verify window [verify_pos0 .. verify_pos0 + verify_B]. */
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

/* Exact multi-turn prefix reuse: checks whether KV/SWA/ratio-2 carry state can be
 * truncated bit-identically to `new_seq_pos` (must be even, within raw SWA ring window,
 * and past any YOCO-skipped prefix). Returns true if truncated; false if caller should
 * reset_state() and prefill from 0. */
bool ds41_worker_can_truncate(const ds41_worker *w, uint32_t new_seq_pos);
bool ds41_worker_truncate(ds41_worker *w, uint32_t new_seq_pos, char *error, size_t error_size);

/* Optional diagnostic hook: capture the last token's post-layer inpL [4, 5120] F32 after layer `layer`
 * (pass layer < 0 to disable). `out_buf_20480` must stay valid during step/prefill. */
void ds41_worker_set_layer_dump(ds41_worker *w, int32_t layer, float *out_buf_20480);

/* Reset / print R-Lens screening report when configured with DS41_RLENS_SCREEN. */
void ds41_worker_reset_rlens_screen(ds41_worker *w);
void ds41_worker_print_rlens_screen(const ds41_worker *w);

uint32_t ds41_worker_seq_pos(const ds41_worker *w);
uint32_t ds41_worker_max_context(const ds41_worker *w);
uint32_t ds41_worker_prefill_chunk_cap(const ds41_worker *w);
bool     ds41_worker_yoco_enabled(const ds41_worker *w);
bool     ds41_worker_is_compact_kv(const ds41_worker *w);
bool     ds41_worker_get_memory_stats(ds41_memory_stats *out);

#ifdef __cplusplus
}
#endif

#endif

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

/* Optional diagnostic hook: capture the last token's post-layer inpL [4, 5120] F32 after layer `layer`
 * (pass layer < 0 to disable). `out_buf_20480` must stay valid during step/prefill. */
void ds41_worker_set_layer_dump(ds41_worker *w, int32_t layer, float *out_buf_20480);

uint32_t ds41_worker_seq_pos(const ds41_worker *w);
uint32_t ds41_worker_max_context(const ds41_worker *w);
bool     ds41_worker_is_compact_kv(const ds41_worker *w);
bool     ds41_worker_get_memory_stats(ds41_memory_stats *out);

#ifdef __cplusplus
}
#endif

#endif

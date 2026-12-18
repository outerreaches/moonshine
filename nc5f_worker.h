#ifndef NC5F_WORKER_H
#define NC5F_WORKER_H

#include "ergo_expert_cache.h"
#include "nc5f_architecture.h"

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
    bool               mzg2_dir2_is_mirror;/* true = dual-NVMe mirror, false = split layers */
    uint32_t           drive0_pct;         /* Mirror split % (10..90, default 50) */
    uint32_t           max_context;        /* DSA KV cache capacity (e.g. 8192..65536) */
    uint32_t           slots_per_layer;    /* Expert cache slots per MoE layer (e.g. 200..400) */
    ergo_cache_policy  cache_policy;       /* Default: ERGO_CACHE_POLICY_GLOBAL_DLFU */
    double             dlfu_half_life;     /* Default: 32.0 */
    bool               static_q8;          /* Quantize BF16 static matmuls to Q8_128 */
    bool               shortcut_prefetch;  /* true = early-router io_uring prefetch before attn */
    bool               force_raw_gguf;     /* Ignore mzg2_dir even if provided (for A/B) */
} nc5f_worker_config;

typedef struct {
    double   total_ms;
    double   router_sync_ms;
    double   io_wait_ms;      /* Exposed CPU wall time waiting on io_uring CQEs */
    uint32_t cache_hits;
    uint32_t cache_misses;
    uint32_t mzg2_misses;
    uint32_t raw_misses;
    uint32_t next_token_id;
    float    next_token_logit;
} nc5f_step_stats;

bool nc5f_worker_create(nc5f_worker             **out,
                        const nc5f_worker_config *cfg,
                        char                     *error,
                        size_t                    error_size);

void nc5f_worker_destroy(nc5f_worker *w);

/* Runtime A/B toggle for Shortcut-MoE prefetch (no model reload needed!). */
void nc5f_worker_set_shortcut_prefetch(nc5f_worker *w, bool enabled);
void nc5f_worker_set_force_raw(nc5f_worker *w, bool force_raw);

/* Reset KV + GDP recurrent state for a fresh prompt (optionally reset expert cache too). */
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

uint64_t nc5f_worker_vm_swap_kib(void);
uint64_t nc5f_worker_vm_rss_kib(void);
void     nc5f_worker_cache_stats(const nc5f_worker *w, ergo_expert_cache_stats *out);

#ifdef __cplusplus
}
#endif

#endif

#ifndef HY41_WORKER_H
#define HY41_WORKER_H

#include "hy41_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hy41_worker hy41_worker;

typedef struct {
    const char *bundle_dir;         /* Directory containing manifest.json + *.hy41 packs */
    const char *engram_path_override; /* Optional explicit path to engram.hy41, or NULL */
    uint32_t    max_context;        /* Maximum sequence length (default 32768, up to 1048576) */
    uint32_t    chunk_size;         /* Max prefill chunk tokens (default 64) */
    bool        disable_engram;     /* Skip 4-layer SSD Engram (for bring-up / ablation) */
    bool        engram_direct_io;   /* Prefer O_DIRECT + io_uring for SSD Engram (default true) */
    bool        engram_bf16_eps;    /* false = FLT_EPSILON (llama.cpp), true = bf16_eps (SGLang eager) */
    bool        verbose;            /* Print load/memory diagnostics to stderr */
} hy41_worker_config;

typedef struct {
    uint32_t tokens_processed;
    double   total_ms;
    double   engram_io_ms;
    uint64_t engram_rows_read;
} hy41_forward_stats;

typedef struct {
    hy41_variant variant;
    bool         engram_enabled;
    bool         engram_q8_0;
    bool         engram_using_direct_io;
    uint32_t     max_context;
    uint32_t     chunk_size;
    uint32_t     seq_pos;
    uint64_t     static_gpu_bytes;
    uint64_t     experts_gpu_bytes;
    uint64_t     kv_gpu_bytes;
    uint64_t     scratch_gpu_bytes;
} hy41_worker_info;

void hy41_worker_config_init(hy41_worker_config *cfg);

/* Create a full 42-layer Hy4.1-flash worker from a packed Moonshine HY41 bundle directory. */
bool hy41_worker_create(hy41_worker             **out,
                        const hy41_worker_config *cfg,
                        char                     *error,
                        size_t                    error_size);

/* Create a lightweight synthetic 42-layer Hy4.1-flash worker directly in GPU memory
 * (full 42-layer geometry, 12 DSA IndexPool + 30 SWA-512 + 4 Engram + L0 dense +
 * L1..41 INT4 LatentMoE, with shared compact expert/engram backing so it fits in
 * < 600 MiB GPU RAM for end-to-end weight-free verification on Gorgon). */
bool hy41_worker_create_synthetic(hy41_worker **out,
                                  uint32_t      max_context,
                                  uint32_t      chunk_size,
                                  char         *error,
                                  size_t        error_size);

void hy41_worker_destroy(hy41_worker *w);

/* Reset sequence position, KV/IndexPool carry state, and Engram n-gram history to 0. */
void hy41_worker_reset(hy41_worker *w);

void hy41_worker_get_info(const hy41_worker *w, hy41_worker_info *info);

/* Run forward pass over `token_count` contiguous tokens starting at current `seq_pos`:
 *   - Updates KV caches (12 DSA + 30 SWA), IndexPool caches (12 DSA), Engram history, and `seq_pos`.
 *   - If `out_logits_last_opt` != NULL: copies final-token FP32 logits [120,832] to host buffer.
 *   - If `out_argmax_id_opt` != NULL: returns exact lower-ID tie-break greedy argmax token ID.
 *   - If `out_argmax_val_opt` != NULL: returns greedy argmax logit value. */
bool hy41_worker_forward(hy41_worker        *w,
                         const uint32_t     *tokens,
                         uint32_t            token_count,
                         float              *out_logits_last_opt,
                         uint32_t           *out_argmax_id_opt,
                         float              *out_argmax_val_opt,
                         hy41_forward_stats *stats_opt,
                         char               *error,
                         size_t              error_size);

#ifdef __cplusplus
}
#endif

#endif

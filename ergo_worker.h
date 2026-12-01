#ifndef ERGO_WORKER_H
#define ERGO_WORKER_H

#include "ergo_architecture.h"
#include "ergo_config.h"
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
    uint32_t    partial_shards;       /* 0 = full 65 shards; >0 = partial bring-up prefix */
    uint32_t    max_layers;           /* 0 = all available layers; >0 = cap for testing */
    uint64_t    max_context;          /* 0 -> default 65536 */
    uint32_t    chunk_tokens;         /* 0 -> default 128 */
    uint16_t    cache_slots;          /* routed expert cache slots/layer; 0 -> default 55 */
    uint16_t    io_qd;                /* io_uring queue depth; 0 -> default 2 */
    bool        pre_touch;            /* touch KV + cache allocations at startup */
    bool        exact_mxfp4_prefill;  /* true = gemv_rows (bit-exact to decode), false = tiled-16 */
    bool        use_blas_prefill;     /* false = exact k3_rocm_bf16_gemm, true = rocBLAS */
    bool        skip_lm_head;         /* skip loading 4 GiB output.weight (layer-only tests) */
} ergo_worker_config;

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
uint64_t ergo_worker_kv_fingerprint(const ergo_worker *worker);
void     ergo_worker_get_stats(const ergo_worker *worker, ergo_worker_stats *stats);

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

/* Deterministic active I/O fault injection for transactional rollback testing.
 * Triggers a simulated I/O error on `layer` once `after_reads` misses complete. */
void ergo_worker_set_fault_injection(ergo_worker *worker,
                                     bool         enabled,
                                     uint32_t     layer,
                                     uint32_t     after_reads);

#ifdef __cplusplus
}
#endif

#endif

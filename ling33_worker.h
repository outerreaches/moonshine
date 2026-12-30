#ifndef LING33_WORKER_H
#define LING33_WORKER_H

#include "ling33_architecture.h"
#include "nc5f_spec_sample.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ling33_worker ling33_worker;

typedef struct {
    const char *bundle_dir;       /* Directory containing static.ling33 & experts/layer-NNN.ling33 */
    const char *dspark_pack_path; /* Optional path to dspark.ling33 (NULL = disabled) */
    float       dspark_p_min;     /* Confidence cutoff (0.0 = always draft full B=5) */
    uint32_t    max_context;      /* KV + CSA capacity (default 131072, up to 1048576) */
    uint32_t    slots_per_layer;  /* Routed expert cache slots per MoE layer (default 80) */
    uint32_t    prefill_chunk;    /* Max tokens per prefill chunk (default 512, max 1024) */
    uint32_t    cache_half_life;  /* Global-DLFU decay half-life (default 32) */
    uint32_t    cache_prefill_pow;/* Prefill recency exponent ((t+1)/T)^pow (default 1; 3 = cubic) */
    uint32_t    max_layers;       /* 0 = all 72 layers; 1..72 for partial-layer parity bring-up */
    bool        disk_embed;       /* Keep word_embeddings.weight file-backed via pread() (-1.20 GiB GTT) */
    bool        use_direct_io;    /* Use O_DIRECT + io_uring for routed expert misses (default true) */
} ling33_worker_config;

typedef struct {
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t prefill_hits;
    uint64_t prefill_misses;
    uint64_t decode_hits;
    uint64_t decode_misses;
    double   expert_io_ms;        /* Request lifetime: wave submit -> reap completion (includes GPU overlap) */
    double   expert_reap_wait_ms; /* Pure host blocking wait inside reap_wave / pread_exact */
    uint64_t expert_io_bytes;     /* Exact requested miss bytes (misses * layer expert stride) */
    uint64_t expert_io_waves;
    bool     using_io_uring;      /* Active runtime miss I/O backend (true = io_uring O_DIRECT, false = pread) */
    double   total_ms;
    uint32_t seq_pos;
    uint32_t slots_per_layer;
    uint32_t loaded_moe_layers;
    uint32_t fp8_moe_layers;
    uint32_t mxfp4_moe_layers;
    bool     dspark_enabled;
    bool     dspark_is_mxfp4;
    bool     needs_recovery;
    uint32_t dspark_injected_pos;
    uint64_t dspark_rounds;
    uint64_t dspark_drafted;
    uint64_t dspark_accepted;
    double   dspark_draft_ms;
} ling33_worker_stats;

void ling33_worker_config_defaults(ling33_worker_config *cfg);

bool ling33_worker_create(ling33_worker             **out,
                          const ling33_worker_config *cfg,
                          char                       *error,
                          size_t                      error_size);

void ling33_worker_destroy(ling33_worker *w);

/* Reset KDA recurrent + conv1d states, CSA tail buffers, and seq_pos to 0. */
bool ling33_worker_reset_state(ling33_worker *w, char *error, size_t error_size);

/* Forward T tokens starting at current seq_pos; advances seq_pos by T.
 * If out_logits_opt != NULL, writes the final token's [157184] F32 logits to host memory.
 * If out_hidden_opt != NULL, writes the final token's post-trunk [4096] F32 hidden state (before norm/lm_head). */
bool ling33_worker_forward(ling33_worker  *w,
                           const uint32_t *token_ids,
                           uint32_t        T,
                           bool            is_prefill,
                           float          *out_logits_opt,
                           float          *out_hidden_opt,
                           char           *error,
                           size_t          error_size);

/* Snapshot & restore full sequence state (63x KDA state + conv1d + 9x CSA tails + seq_pos
 * + optional DSpark SWA-2048 KV ring & injected_pos). */
bool ling33_worker_snapshot_state(ling33_worker *w, char *error, size_t error_size);
bool ling33_worker_restore_state(ling33_worker *w, char *error, size_t error_size);

/* Run one greedy DSpark B=5 speculative decoding round anchored at `anchor_tok` (which must be
 * the latest emitted token not yet fed to target, sitting at seq_pos).
 * Emits 1..6 bit-exact greedy tokens into `out_emitted_tokens` (ending with the next anchor token),
 * commits only the accepted prefix to KDA/CSA/KV/DSpark with zero target recomputation. */
bool ling33_worker_spec_step(ling33_worker *w,
                             uint32_t       anchor_tok,
                             uint32_t       max_new_tokens,
                             uint32_t      *out_emitted_tokens,
                             uint32_t      *out_n_emitted,
                             uint32_t      *out_n_drafted,
                             uint32_t      *out_n_accepted,
                             char          *error,
                             size_t         error_size);

typedef struct {
    float     temperature; /* <= 0.0f => exact greedy */
    float     top_p;       /* (0, 1] */
    uint32_t  top_k;       /* 0 = disabled */
    uint64_t *rng_state;   /* required when temperature > 0.0f */
} ling33_spec_sample_params;

/* Greedy or mathematically lossless Leviathan et al. sampled DSpark speculative round. */
bool ling33_worker_spec_step_ex(ling33_worker                   *w,
                                uint32_t                         anchor_tok,
                                uint32_t                         max_new_tokens,
                                const ling33_spec_sample_params *sample_opt,
                                uint32_t                        *out_emitted_tokens,
                                uint32_t                        *out_n_emitted,
                                uint32_t                        *out_n_drafted,
                                uint32_t                        *out_n_accepted,
                                char                            *error,
                                size_t                           error_size);

/* Exact-length host-RAM session snapshot (KDA + conv1d + MLA KV[0..seq_pos) + CSA keys/tails + DSpark).
 * Enables multi-session prefix reuse in ling33_server with zero extra GPU VRAM and zero NVMe writes. */
typedef struct ling33_session_snapshot ling33_session_snapshot;

size_t   ling33_worker_estimate_session_bytes(uint32_t seq_pos, bool with_dspark);
size_t   ling33_session_snapshot_bytes(const ling33_session_snapshot *snap);
uint32_t ling33_session_snapshot_seq_pos(const ling33_session_snapshot *snap);

bool ling33_worker_export_session(const ling33_worker      *w,
                                  ling33_session_snapshot **out,
                                  char                     *error,
                                  size_t                    error_size);

bool ling33_worker_import_session(ling33_worker                 *w,
                                  const ling33_session_snapshot *snap,
                                  char                          *error,
                                  size_t                         error_size);

void ling33_session_snapshot_destroy(ling33_session_snapshot *snap);

void ling33_worker_get_stats(const ling33_worker *w, ling33_worker_stats *out);
void ling33_worker_reset_stats(ling33_worker *w);

#ifdef __cplusplus
}
#endif

#endif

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
    const char *bundle_dir;           /* Directory containing manifest.json + *.hy41 packs */
    const char *engram_path_override; /* Optional explicit path to engram.hy41, or NULL */
    uint32_t    max_context;          /* Maximum sequence length (default 32768, up to 1048576) */
    uint32_t    chunk_size;           /* Max prefill chunk tokens (default 512) */
    uint32_t    kv_slots;             /* Independent GPU KV cache slots (1..8, default 1) */
    uint32_t    expert_cache_gib;     /* BF16 expert GPU cache budget in GiB (0 = auto from MemAvailable) */
    bool        disable_engram;       /* Skip 4-layer SSD Engram (for bring-up / ablation) */
    bool        disable_dfly;         /* Skip DFly2.1 speculative drafter (even if dfly.hy41 exists) */
    bool        engram_direct_io;     /* Prefer O_DIRECT + io_uring for SSD Engram (default true) */
    bool        engram_bf16_eps;      /* false = FLT_EPSILON (llama.cpp), true = bf16_eps (SGLang eager) */
    bool        fast_prefill_attn;    /* true = FP16-WMMA FlashMLA prefill attention (default), false = exact F32 */
    bool        verbose;              /* Print load/memory diagnostics to stderr */
    uint32_t    secondary_context;    /* Context for slots 1..N-1 (0 = same as slot 0) */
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
    bool         dfly_enabled;
    bool         fast_prefill_attn;
    uint32_t     max_context;
    uint32_t     chunk_size;
    uint32_t     kv_slots;
    uint32_t     active_slot;
    uint32_t     seq_pos;
    int32_t      mrope_delta;
    uint64_t     static_gpu_bytes;
    uint64_t     experts_gpu_bytes;
    uint64_t     dfly_gpu_bytes;
    uint64_t     kv_gpu_bytes;
    uint64_t     scratch_gpu_bytes;
    uint32_t     expert_cache_slots_per_layer; /* 512 if 100% resident, else DLFU slots/layer */
    uint64_t     expert_cache_hits;
    uint64_t     expert_cache_misses;
    double       expert_io_ms;
    /* Multi-token input and the first token of a fresh slot count as prefill.
     * Single-token continuation and speculative verification count as decode. */
    uint64_t     expert_prefill_hits;
    uint64_t     expert_prefill_misses;
    double       expert_prefill_io_ms;
    uint64_t     expert_decode_hits;
    uint64_t     expert_decode_misses;
    double       expert_decode_io_ms;
    uint64_t     expert_admitted_copies;
    double       expert_stage_wait_ms;
} hy41_worker_info;

typedef struct {
    uint32_t  max_draft;    /* 1..7 draft tokens per step (0 = default 7) */
    float     conf_thresh;  /* Early trim threshold on DFly confidence_head (0.0 = disabled) */
    float     temperature;  /* <= 0.0 for exact greedy; > 0.0 for lossless rejection sampling */
    float     top_p;        /* Nucleus threshold (used when temperature > 0) */
    uint32_t  top_k;        /* Top-K cutoff (0 = disabled; used when temperature > 0) */
    uint64_t *rng_state;    /* Caller RNG state (required when temperature > 0) */
    bool      skip_trimmed_sampling; /* Skip unused RNG draws after confidence cutoff (default false) */
} hy41_spec_params;

typedef struct {
    uint32_t out_tokens[HY41_DFLY_BLOCK_SIZE]; /* 1 + accepted newly generated tokens */
    uint32_t emitted_count;                    /* 1..8 (accepted drafts + bonus/replacement) */
    uint32_t drafted_count;                    /* 0..7 drafts submitted to target verify */
    uint32_t accepted_count;                   /* 0..drafted_count drafts accepted */
    double   draft_ms;
    double   verify_ms;
    double   engram_io_ms;
    uint64_t engram_rows_read;
} hy41_spec_step_result;

void hy41_worker_config_init(hy41_worker_config *cfg);
void hy41_spec_params_init(hy41_spec_params *p);

/* Create a full 42-layer Hy4.1-flash worker from a packed Moonshine HY41 bundle directory. */
bool hy41_worker_create(hy41_worker             **out,
                        const hy41_worker_config *cfg,
                        char                     *error,
                        size_t                    error_size);

/* Create a lightweight synthetic 42-layer Hy4.1-flash worker directly in GPU memory. */
bool hy41_worker_create_synthetic(hy41_worker **out,
                                  uint32_t      max_context,
                                  uint32_t      chunk_size,
                                  char         *error,
                                  size_t        error_size);

/* Create a synthetic worker with explicit prefill attention mode (fast FP16-WMMA vs exact F32). */
bool hy41_worker_create_synthetic_ex(hy41_worker **out,
                                     uint32_t      max_context,
                                     uint32_t      chunk_size,
                                     bool          fast_prefill_attn,
                                     char         *error,
                                     size_t        error_size);

void hy41_worker_destroy(hy41_worker *w);

/* Switch active GPU KV slot (0 .. kv_slots-1) in O(1) with zero data copy. */
bool hy41_worker_select_slot(hy41_worker *w, uint32_t slot);

/* Move a resident secondary history to slot zero, replacing its contents. Slot zero must
 * be active. On copy failure the source remains valid and the destination is reset. */
bool hy41_worker_promote_slot(hy41_worker *w, uint32_t source, char *error, size_t error_size);

/* Reset active slot's sequence position, KV/IndexPool carry, MRoPE delta, Engram & DFly state. */
void hy41_worker_reset(hy41_worker *w);

/* Safely rewind the active text-only slot from its current seq_pos back to `new_seq_pos`.
 * Fails closed (returning false without mutating worker state) if `new_seq_pos > seq_pos`, if
 * the slot holds multimodal MRoPE state, or if any ring entry needed for DSA IndexPool carry or
 * SWA attention at `new_seq_pos` has been overwritten past the slot's high-water mark.
 * `prev_engram_tokens_opt` provides `[tok[new_seq_pos-2], tok[new_seq_pos-1]]` (with `[0]`
 * ignored when `new_seq_pos == 1`, and pointer optional when `new_seq_pos == 0`). */
bool hy41_worker_rewind(hy41_worker    *w,
                        uint32_t        new_seq_pos,
                        const uint32_t  prev_engram_tokens_opt[2],
                        char           *error,
                        size_t          error_size);

void hy41_worker_get_info(const hy41_worker *w, hy41_worker_info *info);

/* Run forward pass over `token_count` contiguous text tokens starting at active slot's `seq_pos`. */
bool hy41_worker_forward(hy41_worker        *w,
                         const uint32_t     *tokens,
                         uint32_t            token_count,
                         float              *out_logits_last_opt,
                         uint32_t           *out_argmax_id_opt,
                         float              *out_argmax_val_opt,
                         hy41_forward_stats *stats_opt,
                         char               *error,
                         size_t              error_size);

/* Run multimodal forward pass with optional visual embeddings and 3D MRoPE positions:
 *   - `vis_embeds_host_opt`: contiguous [vis_embed_count, 3072] F32 visual embeddings spliced
 *     in-order wherever `tokens[i] == HY41_TOKEN_IMAGE_PAD` or `HY41_TOKEN_VIDEO_PAD`.
 *   - `pos_xyz_host_opt`: optional [token_count, 3] int32 MRoPE [t, h, w] positions.
 *   - `set_mrope_delta`: if true, updates active slot's mrope_delta to `mrope_delta_after`. */
bool hy41_worker_forward_multimodal(hy41_worker        *w,
                                    const uint32_t     *tokens,
                                    uint32_t            token_count,
                                    const float        *vis_embeds_host_opt,
                                    uint32_t            vis_embed_count,
                                    const int32_t      *pos_xyz_host_opt,
                                    bool                set_mrope_delta,
                                    int32_t             mrope_delta_after,
                                    float              *out_logits_last_opt,
                                    uint32_t           *out_argmax_id_opt,
                                    float              *out_argmax_val_opt,
                                    hy41_forward_stats *stats_opt,
                                    char               *error,
                                    size_t              error_size);

/* Execute one DFly2.1 speculative decode step starting from uncommitted `bonus_token`:
 *   - Proposes up to `params->max_draft` tokens using DFly2.1 (sharing target KV & top-k).
 *   - Verifies `[bonus_token, draft_0..K-1]` in one batched target forward pass.
 *   - Commits `1 + accepted` tokens to KV/IndexPool/Engram/DFly state with exact rewind.
 *   - Returns `1 + accepted` newly generated tokens in `res->out_tokens[0..emitted_count-1]`
 *     (the last of which becomes the next step's `bonus_token`).
 *   - Falls back cleanly to a 1-token target forward if DFly is disabled or near max_context. */
bool hy41_worker_spec_decode_step(hy41_worker            *w,
                                  uint32_t                bonus_token,
                                  const hy41_spec_params *params,
                                  hy41_spec_step_result  *res,
                                  char                   *error,
                                  size_t                  error_size);

/* ---------------- Tiered RAM & Delta-Append NVMe KV Slot Parking ---------------- */

typedef struct hy41_kv_snapshot hy41_kv_snapshot;

/* Tracks append-only delta-frame NVMe backing (<base>.kv + <base>.meta) for a slot. */
typedef struct {
    uint32_t synced_pos;    /* Monotonic DSA KV tokens durably written in <base>.kv */
    uint32_t frame_count;   /* Number of committed delta frames in <base>.kv */
    uint64_t kv_file_bytes; /* Valid byte prefix length of <base>.kv */
    uint64_t frames_crc64;  /* Chained CRC64 over all committed frames in <base>.kv */
    uint64_t total_bytes;   /* Total disk footprint across <base>.kv + <base>.meta */
    bool     meta_synced;   /* True if <base>.meta already matches current slot state */
} hy41_kv_disk_state;

/* Exact host-RAM payload bytes required to park a slot at `seq_pos` tokens. */
static inline uint64_t hy41_kv_snapshot_estimate_bytes(uint32_t seq_pos, bool with_dfly)
{
    if (seq_pos == 0u) return 0u;
    const uint64_t n_groups   = (uint64_t)(seq_pos >> 2u);
    const uint64_t swa_count  = (seq_pos < HY41_SWA_WINDOW) ? (uint64_t)seq_pos : (uint64_t)HY41_SWA_WINDOW;
    const uint64_t dsa_kv     = (uint64_t)HY41_DSA_LAYER_COUNT * seq_pos * HY41_KV_CACHE_DIM * 2u;
    const uint64_t dsa_idx    = (uint64_t)HY41_DSA_LAYER_COUNT * n_groups * HY41_INDEX_HEAD_DIM * 2u;
    const uint64_t carry      = (uint64_t)HY41_DSA_LAYER_COUNT * 4u * HY41_INDEX_HEAD_DIM * 4u;
    const uint64_t tk_ring    = (uint64_t)HY41_DSA_LAYER_COUNT * 16u * HY41_INDEX_HEAD_DIM * 4u;
    const uint64_t swa_kv     = (uint64_t)HY41_SWA_LAYER_COUNT * swa_count * HY41_KV_CACHE_DIM * 2u;
    const uint64_t dfly_state = with_dfly
        ? ((uint64_t)HY41_HIDDEN_SIZE * 4u + (uint64_t)HY41_DFLY_LAYER_COUNT * HY41_INDEX_TOP_K * 4u)
        : 0u;
    return dsa_kv + dsa_idx + carry + tk_ring + swa_kv + dfly_state;
}

void     hy41_kv_snapshot_free(hy41_kv_snapshot *snap);
uint64_t hy41_kv_snapshot_bytes(const hy41_kv_snapshot *snap);

/* Export active GPU KV slot into an exact-length host-RAM snapshot (zero NVMe writes). */
bool hy41_worker_export_slot_ram(hy41_worker       *w,
                                 hy41_kv_snapshot **out_snap,
                                 char              *error,
                                 size_t             error_size);

/* Import an exact-length host-RAM snapshot into the active GPU KV slot (bit-exact). */
bool hy41_worker_import_slot_ram(hy41_worker            *w,
                                 const hy41_kv_snapshot *snap,
                                 char                   *error,
                                 size_t                  error_size);

/* Park active GPU KV slot directly to NVMe (<base_path>.kv + <base_path>.meta) using <= 16 MiB
 * chunked streaming + POSIX_FADV_DONTNEED. Uses clean-skip when already synced and append-only
 * delta frames when advancing past io_disk->synced_pos. */
bool hy41_worker_park_slot_disk(hy41_worker        *w,
                                const char         *base_path,
                                hy41_kv_disk_state *io_disk,
                                uint64_t           *out_written_bytes,
                                uint64_t           *out_saved_bytes,
                                char               *error,
                                size_t              error_size);

/* Spill an existing in-RAM KV snapshot to NVMe (<base_path>.kv + <base_path>.meta) using
 * clean-skip / delta-append (no GPU sync required). */
bool hy41_kv_snapshot_spill_disk(const hy41_kv_snapshot *snap,
                                 const char             *base_path,
                                 hy41_kv_disk_state     *io_disk,
                                 uint64_t               *out_written_bytes,
                                 uint64_t               *out_saved_bytes,
                                 char                   *error,
                                 size_t                  error_size);

/* Restore active GPU KV slot from NVMe (<base_path>.kv + <base_path>.meta) using <= 16 MiB
 * chunked streaming + POSIX_FADV_DONTNEED and strict CRC64 verification. Fails closed (resets
 * active slot) on any integrity or I/O error. */
bool hy41_worker_restore_slot_disk(hy41_worker        *w,
                                   const char         *base_path,
                                   hy41_kv_disk_state *out_disk,
                                   char               *error,
                                   size_t              error_size);

#ifdef __cplusplus
}
#endif

#endif

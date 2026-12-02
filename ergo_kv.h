#ifndef ERGO_KV_H
#define ERGO_KV_H

#include "ergo_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Transactional hybrid KV cache for Amazon-FMR/Ergo:
 *   - 48 local SWA-512 layers: fixed 512-token ring buffers (96 MiB total).
 *   - 16 global NoPE layers: linear buffers up to max_context (64 KiB/token).
 *
 * All K/V elements are stored in BF16 with layout [slot][kv_head=8][head_dim=128].
 * One token on one layer occupies ERGO_KV_TOKEN_ELEMS (1024) BF16 elements
 * for K and 1024 BF16 elements for V (4,096 bytes combined).
 */

#define ERGO_KV_TOKEN_ELEMS (ERGO_KV_HEADS * ERGO_HEAD_DIM)
#define ERGO_KV_TOKEN_BYTES (ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t) * 2u)
#define ERGO_KV_CHECKPOINT_VERSION 1u
/* Numerics/layout identity tag bound into every checkpoint header. */
#define ERGO_KV_LAYOUT_CRC64 UINT64_C(0x4552474F5F4B5631)

typedef struct {
    uint64_t  committed_len;
    uint64_t  max_context;
    uint32_t  token_elems; /* BF16 elements per token per K or V (1024 single-rank, 512 TP=2) */
    uint16_t *k[ERGO_LAYER_COUNT];
    uint16_t *v[ERGO_LAYER_COUNT];
    uint32_t  capacity[ERGO_LAYER_COUNT]; /* 512 for SWA, max_context for global */
    bool      owns_buffers;

    /* Active transaction rollback journal (for multi-token chunk prefill). */
    bool      tx_active;
    uint64_t  tx_saved_len;
    uint64_t  tx_chunk_len;
    uint16_t *tx_saved_swa_k; /* 48 * min(chunk,512) * token_elems BF16 */
    uint16_t *tx_saved_swa_v;
    size_t    tx_saved_swa_cap_tokens;
} ergo_kv_cache;

/* Allocate hybrid KV cache. When pre_touch is true, zeroes/touches every page
 * upfront so memory footprint is realized before serving requests. */
bool ergo_kv_create(ergo_kv_cache **out,
                    uint64_t        max_context,
                    bool            pre_touch,
                    char           *error,
                    size_t          error_size);

/* Wrap caller-owned host-visible K/V buffers (e.g. hipHostMallocMapped).
 * Caller retains ownership of k_ptrs/v_ptrs and must keep them valid until
 * ergo_kv_destroy(). */
bool ergo_kv_create_external(ergo_kv_cache **out,
                             uint64_t        max_context,
                             uint16_t       *k_ptrs[ERGO_LAYER_COUNT],
                             uint16_t       *v_ptrs[ERGO_LAYER_COUNT],
                             char           *error,
                             size_t          error_size);

/* Same as ergo_kv_create_external with custom per-token BF16 stride (e.g. 512 for TP=2). */
bool ergo_kv_create_external_strided(ergo_kv_cache **out,
                                     uint64_t        max_context,
                                     uint32_t        token_elems,
                                     uint16_t       *k_ptrs[ERGO_LAYER_COUNT],
                                     uint16_t       *v_ptrs[ERGO_LAYER_COUNT],
                                     char           *error,
                                     size_t          error_size);

void ergo_kv_destroy(ergo_kv_cache *kv);
void ergo_kv_reset(ergo_kv_cache *kv);

/* Physical slot index for absolute position `pos` on `layer`. */
static inline uint64_t ergo_kv_slot(const ergo_kv_cache *kv,
                                    uint32_t             layer,
                                    uint64_t             pos)
{
    return ergo_layer_is_global(layer) ? pos : (pos % (uint64_t)kv->capacity[layer]);
}

static inline uint16_t *ergo_kv_k_ptr(const ergo_kv_cache *kv,
                                      uint32_t             layer,
                                      uint64_t             pos)
{
    return kv->k[layer] + ergo_kv_slot(kv, layer, pos) * (uint64_t)kv->token_elems;
}

static inline uint16_t *ergo_kv_v_ptr(const ergo_kv_cache *kv,
                                      uint32_t             layer,
                                      uint64_t             pos)
{
    return kv->v[layer] + ergo_kv_slot(kv, layer, pos) * (uint64_t)kv->token_elems;
}

/* Begin an atomic transaction appending `append_tokens` starting at committed_len.
 * Snapshots any SWA ring slots that would be overwritten so rollback is byte-exact. */
bool ergo_kv_tx_begin(ergo_kv_cache *kv,
                      uint64_t       append_tokens,
                      char          *error,
                      size_t         error_size);

/* Write one token's K and V (token_elems BF16 each) for `layer` at `pos` inside an active tx. */
bool ergo_kv_tx_write(ergo_kv_cache  *kv,
                      uint32_t        layer,
                      uint64_t        pos,
                      const uint16_t *k_token,
                      const uint16_t *v_token);

/* Publish committed_len += tx_chunk_len and close the transaction. */
bool ergo_kv_tx_commit(ergo_kv_cache *kv);

/* Commit only the first `keep_tokens` (<= tx_chunk_len) of an active transaction
 * and byte-identically restore any overwritten SWA ring slots for the rejected tail. */
bool ergo_kv_tx_commit_partial(ergo_kv_cache *kv, uint64_t keep_tokens);

/* Restore every overwritten SWA ring slot and restore committed_len byte-identically. */
void ergo_kv_tx_rollback(ergo_kv_cache *kv);

/*
 * Check whether truncating from committed_len back to target_len is exact:
 * true iff target_len <= committed_len AND no SWA ring slot required by
 * [max(0, target_len - 512), target_len) was overwritten by positions >= target_len.
 */
bool ergo_kv_can_truncate(const ergo_kv_cache *kv, uint64_t target_len);
bool ergo_kv_truncate(ergo_kv_cache *kv, uint64_t target_len);

/* Deterministic table-driven CRC64-ECMA over bytes and over live KV state. */
uint64_t ergo_crc64_ecma(uint64_t crc, const void *data, size_t len);
uint64_t ergo_kv_fingerprint(const ergo_kv_cache *kv);

/* Export live KV state to a versioned, double-CRC64 binary file (atomic write). */
bool ergo_kv_export_file(const ergo_kv_cache *kv,
                         const char          *path,
                         char                *error,
                         size_t               error_size);

/* Validate header + payload CRC64 before mutating live state, then import. */
bool ergo_kv_import_file(ergo_kv_cache *kv,
                         const char    *path,
                         char          *error,
                         size_t         error_size);

/* Paired TP=2 canonical ERGOKV1 checkpoint callbacks (Rank 1 supplies/receives
 * the upper 4 KV heads = ERGO_KV_TOKEN_ELEMS/2 BF16 elements per token). */
typedef bool (*ergo_kv_peer_read_fn)(void     *ctx,
                                     uint32_t  layer,
                                     uint64_t  first_pos,
                                     uint64_t  num_tokens,
                                     uint16_t *k_r1_out,
                                     uint16_t *v_r1_out,
                                     char     *error,
                                     size_t    error_size);

typedef bool (*ergo_kv_peer_write_fn)(void           *ctx,
                                      uint32_t        layer,
                                      uint64_t        first_pos,
                                      uint64_t        num_tokens,
                                      const uint16_t *k_r1_in,
                                      const uint16_t *v_r1_in,
                                      char           *error,
                                      size_t          error_size);

typedef bool (*ergo_kv_peer_ctrl_fn)(void    *ctx,
                                     uint64_t committed_len,
                                     char    *error,
                                     size_t   error_size);

/* Export TP=2 strided Rank-0 KV + streamed Rank-1 KV into one canonical atomic ERGOKV1 file. */
bool ergo_kv_export_file_tp2(const ergo_kv_cache  *kv,
                             const char           *path,
                             ergo_kv_peer_read_fn  peer_read,
                             void                 *peer_ctx,
                             char                 *error,
                             size_t                error_size);

/* Verify canonical ERGOKV1 header + payload CRC64 before mutating either rank,
 * then populate Rank-0 KV and stream Rank-1's 4 KV heads via peer callbacks. */
bool ergo_kv_import_file_tp2(ergo_kv_cache        *kv,
                             const char           *path,
                             ergo_kv_peer_ctrl_fn  peer_begin,
                             ergo_kv_peer_write_fn peer_write,
                             ergo_kv_peer_ctrl_fn  peer_finish,
                             void                 *peer_ctx,
                             char                 *error,
                             size_t                error_size);

#ifdef __cplusplus
}
#endif

#endif

#ifndef DS41_SNAPSHOT_H
#define DS41_SNAPSHOT_H

#include "ds41_architecture.h"
#include "ds41_worker.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Portable C11 representation of a host-parked DS4.1 session snapshot (0 B GPU/GTT).
 * Shared between ds41_worker.cu (HIP D2H/H2D), ds41_snapshot.c (disk spill/reload +
 * xxHash64 integrity verification), and portable CPU unit tests. */
struct ds41_session_snapshot {
    bool      compact_kv;
    uint32_t  seq_pos;
    uint32_t  wmma_prefix_valid_to;
    uint32_t  yoco_valid_from;
    uint32_t  raw_from;
    uint32_t  raw_count;
    uint32_t  raw_valid_from[DS41_LAYER_COUNT];
    uint32_t  dspark_hist_valid_from;
    uint32_t  dspark_hist_valid_to;

    uint32_t *token_history;                       /* [seq_pos] */
    uint8_t  *comp_kv[DS41_KV_SOURCE_COUNT];       /* [n_rows(k) * kv_row_bytes] */
    size_t    comp_kv_bytes[DS41_KV_SOURCE_COUNT];
    uint8_t  *idx_k[DS41_KV_SOURCE_COUNT];         /* [n_rows(k) * ik_row_bytes] */
    size_t    idx_k_bytes[DS41_KV_SOURCE_COUNT];
    uint16_t *raw_kv_layers;                       /* [DS41_LAYER_COUNT * raw_count * 512] FP16 */
    size_t    raw_kv_elems;
    float     carry_kv[3][DS41_ATTN_HEAD_DIM];
    float     carry_score[3][DS41_ATTN_HEAD_DIM];
    float    *dspark_hist;                         /* [dh_cnt * 15360] F32 (NULL if dh_cnt == 0) */
    size_t    dspark_hist_elems;
    size_t    total_bytes;
};

/* Allocate a zero-initialized ds41_session_snapshot with exact buffer sizes for the given
 * sequence geometry. Returns NULL on invalid geometry or OOM. */
ds41_session_snapshot *ds41_session_snapshot_alloc(bool     compact_kv,
                                                   uint32_t seq_pos,
                                                   uint32_t raw_from,
                                                   uint32_t raw_count,
                                                   uint32_t dh_from,
                                                   uint32_t dh_to,
                                                   char    *error,
                                                   size_t   error_size);

#ifdef __cplusplus
}
#endif

#endif

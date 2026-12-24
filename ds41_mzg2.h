#ifndef DS41_MZG2_H
#define DS41_MZG2_H

#include "ds41_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * MZG2-DS41: 6-model wave32 rANS GPU-decoded routed-expert container for
 * DeepSeek-V4.1-Flash-1214 (40 MoE layers, 384 experts/layer, 18,800,640 B = 17.930 MiB/expert).
 *
 * Canonical decoded expert slot byte layout (1,149 tiles, 0 B padding,
 * standard OCP MXFP4 adjacent-pair nibble packing):
 *   Plane 0 (model 0, GATE_PACKED): offset          0, bytes 5,898,240 (360 x 16 KiB, 45 blocks)
 *   Plane 1 (model 1, GATE_SCALE):  offset  5,898,240, bytes   368,640 ( 22 x 16 KiB + 1 x 8 KiB, 3 blocks)
 *   Plane 2 (model 2, UP_PACKED):   offset  6,266,880, bytes 5,898,240 (360 x 16 KiB, 45 blocks)
 *   Plane 3 (model 3, UP_SCALE):    offset 12,165,120, bytes   368,640 ( 22 x 16 KiB + 1 x 8 KiB, 3 blocks)
 *   Plane 4 (model 4, DOWN_PACKED): offset 12,533,760, bytes 5,898,240 (360 x 16 KiB, 45 blocks)
 *   Plane 5 (model 5, DOWN_SCALE):  offset 18,432,000, bytes   368,640 ( 22 x 16 KiB + 1 x 8 KiB, 3 blocks)
 *
 * Total: 1,149 tiles, 144 plane-aligned HIP workgroups (each loading ONE 16 KiB LDS fast_lut[4096]).
 */

enum {
    DS41_MZG2_VERSION = 1u,
    DS41_MZG2_FILE_HEADER_BYTES = 4096u,
    DS41_MZG2_ALIGNMENT = 4096u,
    DS41_MZG2_TILE_BYTES = 16384u,
    DS41_MZG2_EXPERT_BYTES = (uint32_t)DS41_EXPERT_TOTAL_BYTES,
    DS41_MZG2_TILE_COUNT = 1149u, /* (360 + 23) * 3 */
    DS41_MZG2_GRID_BLOCKS = 144u, /* (45 + 3) * 3 plane-aligned workgroups */
    DS41_MZG2_MODEL_TOTAL = 4096u,
    DS41_MZG2_MAX_SYMBOLS = 256u,
    DS41_MZG2_MODEL_COUNT = 6u,

    DS41_MZG2_MODEL_GATE_PACKED = 0u,
    DS41_MZG2_MODEL_GATE_SCALE  = 1u,
    DS41_MZG2_MODEL_UP_PACKED   = 2u,
    DS41_MZG2_MODEL_UP_SCALE    = 3u,
    DS41_MZG2_MODEL_DOWN_PACKED = 4u,
    DS41_MZG2_MODEL_DOWN_SCALE  = 5u,

    DS41_MZG2_MODEL_MASK = 0xffu,
    DS41_MZG2_TILE_RAW   = 0x80000000u,
    DS41_MZG2_TILE_ZERO  = 0x40000000u,

    DS41_MZG2_ERROR_BOUNDS   = 1u,
    DS41_MZG2_ERROR_STATE    = 2u,
    DS41_MZG2_ERROR_CHECKSUM = 4u,
    DS41_MZG2_ERROR_TERMINAL = 8u,
};

#pragma pack(push, 1)
typedef struct {
    char     magic[8]; /* "D4MZG2\0\0" */
    uint32_t version;
    uint32_t header_bytes;
    uint32_t alignment;
    uint32_t layer;        /* 0..39 */
    uint32_t expert_count; /* 1..384 */
    uint32_t index_entry_bytes;
    uint32_t model_entry_bytes;
    uint32_t tile_bytes;
    uint32_t flags;
    uint64_t index_offset;
    uint64_t index_bytes;
    uint64_t data_offset;
    uint64_t max_block_bytes;
    uint8_t  source_manifest_sha256[32];
} ds41_mzg2_file_header;

typedef struct {
    uint16_t layer;
    uint16_t expert;
    uint32_t block_bytes;
    uint64_t block_offset;
} ds41_mzg2_index_entry;

typedef struct {
    char     magic[8]; /* "D4M2BLK\0" */
    uint32_t version;
    uint32_t header_bytes;
    uint32_t layer;
    uint32_t expert;
    uint32_t tile_bytes;
    uint32_t tile_count;
    uint32_t output_bytes;
    uint32_t model_offset;
    uint32_t model_bytes;
    uint32_t descriptor_offset;
    uint32_t descriptor_bytes;
    uint32_t payload_offset;
    uint32_t block_bytes;
    uint32_t flags;
} ds41_mzg2_block_header;

typedef struct {
    uint32_t payload_offset;
    uint32_t payload_bytes;
    uint32_t output_offset;
    uint32_t output_bytes;
    uint32_t kind;     /* model index (0..5) | optional TILE_RAW / TILE_ZERO */
    uint32_t reserved; /* must be 0 */
    uint64_t checksum; /* low 32 bits: XOR-rotated dword checksum */
} ds41_mzg2_tile_descriptor;
#pragma pack(pop)

/* Per-plane rANS probability table (5,384 B, 4-byte aligned). */
typedef struct {
    uint8_t  decode[DS41_MZG2_MODEL_TOTAL];
    uint8_t  values[DS41_MZG2_MAX_SYMBOLS];
    uint16_t frequency[DS41_MZG2_MAX_SYMBOLS];
    uint16_t cumulative[DS41_MZG2_MAX_SYMBOLS];
    uint16_t symbol_count; /* 1..256 (1..15 for packed planes) */
    uint8_t  is_packed;    /* 1 = nibble-packed, 0 = byte-scale */
    uint8_t  padding[5];
} ds41_mzg2_model;

typedef struct {
    ds41_mzg2_model model[DS41_MZG2_MODEL_COUNT];
} ds41_mzg2_model_entry;

typedef struct ds41_mzg2_store ds41_mzg2_store;

typedef struct {
    int      direct_fd;
    int      mirror_fd;   /* -1 if single-drive */
    uint64_t offset;
    uint32_t bytes;
    uint32_t split_bytes; /* 0 if single-drive */
} ds41_mzg2_span;

bool ds41_mzg2_store_open_path(ds41_mzg2_store **out,
                               const char       *path,
                               const char       *source_manifest_sha256,
                               bool              require_complete,
                               char             *error,
                               size_t            error_size);

bool ds41_mzg2_store_add_dir(ds41_mzg2_store *store,
                             const char      *dir,
                             const char      *source_manifest_sha256,
                             char            *error,
                             size_t           error_size);

bool ds41_mzg2_store_attach_mirror(ds41_mzg2_store *store,
                                   const char      *dir2,
                                   uint32_t         drive0_pct,
                                   char            *error,
                                   size_t           error_size);

bool     ds41_mzg2_store_has_mirror(const ds41_mzg2_store *store);
void     ds41_mzg2_store_destroy(ds41_mzg2_store *store);
uint32_t ds41_mzg2_store_max_block_bytes(const ds41_mzg2_store *store);
uint64_t ds41_mzg2_store_expert_count(const ds41_mzg2_store *store);

bool ds41_mzg2_store_span(const ds41_mzg2_store *store,
                          uint32_t               layer,
                          uint32_t               expert,
                          ds41_mzg2_span        *span);

bool ds41_mzg2_decode_block_launch(uint32_t    layer,
                                   uint32_t    expert,
                                   const void *block_host,
                                   const void *block_device,
                                   uint32_t    block_bytes,
                                   void       *destination,
                                   uint32_t   *error_device,
                                   void       *stream,
                                   char       *error,
                                   size_t      error_size);

bool ds41_mzg2_store_launch(ds41_mzg2_store *store,
                            uint32_t         layer,
                            uint32_t         expert,
                            const void      *block_host,
                            const void      *block_device,
                            uint32_t         block_bytes,
                            void            *destination,
                            uint32_t        *error_device,
                            void            *stream,
                            char            *error,
                            size_t           error_size);

#define DS41_MZG2_MAX_BATCH 16u

typedef struct {
    uint32_t    layer;
    uint32_t    expert;
    const void *block_host;
    const void *block_device;
    uint32_t    block_bytes;
    void       *destination;
    uint32_t   *error_device; /* caller must zero before launch */
} ds41_mzg2_batch_item;

bool ds41_mzg2_store_launch_batch(ds41_mzg2_store            *store,
                                  const ds41_mzg2_batch_item *items,
                                  uint32_t                    count,
                                  void                       *stream,
                                  char                       *error,
                                  size_t                      error_size);

#ifdef __cplusplus
}
#endif

#endif

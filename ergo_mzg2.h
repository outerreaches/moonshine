#ifndef ERGO_MZG2_H
#define ERGO_MZG2_H

#include "ergo_architecture.h"
#include "ergo_manifest.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * MZG2-Ergo: 4-model wave32 rANS GPU-decoded routed-expert container for
 * Amazon-FMR/Ergo (layers 1..63, 256 experts/layer, 35,651,584 B = 34 MiB/expert).
 *
 * Canonical decoded expert slot byte layout (2,176 exact 16 KiB tiles):
 *   Plane 0 (model 0, UP_PACKED):   offset          0, bytes 16,777,216 (1,024 tiles)
 *   Plane 1 (model 1, UP_SCALE):    offset 16,777,216, bytes  1,048,576 (   64 tiles)
 *   Plane 2 (model 2, DOWN_PACKED): offset 17,825,792, bytes 16,777,216 (1,024 tiles)
 *   Plane 3 (model 3, DOWN_SCALE):  offset 34,603,008, bytes  1,048,576 (   64 tiles)
 *
 * Unlike K3 MZG2 (which capped scales at 15 symbols), Ergo's up_proj_scale has
 * 21-24 unique UE8M0 scales per expert. Each model supports up to 256 symbols
 * with uint16_t frequency/cumulative tables (total=4096). Every plane's tile
 * count is a multiple of 8 (waves per block), so each HIP workgroup loads only
 * ONE model into shared memory (5.6 KiB LDS/block) for maximum CU occupancy.
 */

enum {
    ERGO_MZG2_VERSION = 1u,
    ERGO_MZG2_FILE_HEADER_BYTES = 4096u,
    ERGO_MZG2_ALIGNMENT = 4096u,
    ERGO_MZG2_TILE_BYTES = 16384u,
    ERGO_MZG2_EXPERT_BYTES = 35651584u,
    ERGO_MZG2_TILE_COUNT = 2176u, /* 35,651,584 / 16,384 */
    ERGO_MZG2_MODEL_TOTAL = 4096u,
    ERGO_MZG2_MAX_SYMBOLS = 256u,
    ERGO_MZG2_MODEL_COUNT = 4u,

    ERGO_MZG2_MODEL_UP_PACKED = 0u,
    ERGO_MZG2_MODEL_UP_SCALE = 1u,
    ERGO_MZG2_MODEL_DOWN_PACKED = 2u,
    ERGO_MZG2_MODEL_DOWN_SCALE = 3u,

    ERGO_MZG2_MODEL_MASK = 0xffu,
    ERGO_MZG2_TILE_RAW = 0x80000000u,
    ERGO_MZG2_TILE_ZERO = 0x40000000u,

    ERGO_MZG2_ERROR_BOUNDS = 1u,
    ERGO_MZG2_ERROR_STATE = 2u,
    ERGO_MZG2_ERROR_CHECKSUM = 4u,
    ERGO_MZG2_ERROR_TERMINAL = 8u,
};

#pragma pack(push, 1)
typedef struct {
    char     magic[8]; /* "ERMZG2\0\0" */
    uint32_t version;
    uint32_t header_bytes;
    uint32_t alignment;
    uint32_t layer;        /* 1..63 */
    uint32_t expert_count; /* 1..256 */
    uint32_t index_entry_bytes;
    uint32_t model_entry_bytes;
    uint32_t tile_bytes;
    uint32_t flags;
    uint64_t index_offset;
    uint64_t index_bytes;
    uint64_t data_offset;
    uint64_t max_block_bytes;
    uint8_t  source_manifest_sha256[32];
} ergo_mzg2_file_header;

typedef struct {
    uint16_t layer;
    uint16_t expert;
    uint32_t block_bytes;
    uint64_t block_offset;
} ergo_mzg2_index_entry;

typedef struct {
    char     magic[8]; /* "EM2BLOCK" */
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
} ergo_mzg2_block_header;

typedef struct {
    uint32_t payload_offset;
    uint32_t payload_bytes;
    uint32_t output_offset;
    uint32_t output_bytes;
    uint32_t kind;     /* model index (0..3) | optional TILE_RAW / TILE_ZERO */
    uint32_t reserved; /* must be 0 */
    uint64_t checksum; /* low 32 bits: XOR-rotated dword checksum */
} ergo_mzg2_tile_descriptor;
#pragma pack(pop)

/* Per-plane rANS probability table (5,384 B, 4-byte aligned). */
typedef struct {
    uint8_t  decode[ERGO_MZG2_MODEL_TOTAL];
    uint8_t  values[ERGO_MZG2_MAX_SYMBOLS];
    uint16_t frequency[ERGO_MZG2_MAX_SYMBOLS];
    uint16_t cumulative[ERGO_MZG2_MAX_SYMBOLS];
    uint16_t symbol_count; /* 1..256 (1..15 for packed planes) */
    uint8_t  is_packed;    /* 1 = nibble-packed, 0 = byte-scale */
    uint8_t  padding[5];
} ergo_mzg2_model;

typedef struct {
    ergo_mzg2_model model[ERGO_MZG2_MODEL_COUNT];
} ergo_mzg2_model_entry;

typedef struct ergo_mzg2_store ergo_mzg2_store;

typedef struct {
    int      direct_fd;
    int      mirror_fd;   /* -1 if single-drive, else Drive-2 O_DIRECT fd */
    uint64_t offset;
    uint32_t bytes;
    uint32_t split_bytes; /* 0 if single-drive, else 4 KiB-aligned Drive-0 byte count */
} ergo_mzg2_span;

/*
 * Open one sidecar file (layer-NNN.mzg2) or a directory containing sidecars.
 * When `require_complete` is true, all 63 MoE layers x 256 experts must be
 * present; when false, partial layer sets are allowed (for 2-layer contention
 * testing where uncovered layers fall back to raw SafeTensors).
 */
bool ergo_mzg2_store_open_path(ergo_mzg2_store **out,
                               const char       *path,
                               const char       *source_manifest_sha256,
                               bool              require_complete,
                               char             *error,
                               size_t            error_size);

/* Attach an identical second-NVMe mirror directory for per-expert dual-drive striping.
 * drive0_pct in [10, 90] sets the fraction of each expert read from Drive 0 (e.g. 59 for 990+MAP1608). */
bool ergo_mzg2_store_attach_mirror(ergo_mzg2_store *store,
                                   const char      *dir2,
                                   uint32_t         drive0_pct,
                                   char            *error,
                                   size_t           error_size);

bool ergo_mzg2_store_has_mirror(const ergo_mzg2_store *store);

void ergo_mzg2_store_destroy(ergo_mzg2_store *store);

uint32_t ergo_mzg2_store_max_block_bytes(const ergo_mzg2_store *store);
uint64_t ergo_mzg2_store_expert_count(const ergo_mzg2_store *store);

bool ergo_mzg2_store_span(const ergo_mzg2_store *store,
                          uint32_t               layer,
                          uint32_t               expert,
                          ergo_mzg2_span        *span);

/*
 * Validate host-visible block header & 4 rANS models, clear *error_device, and
 * launch the bounded wave32 GPU decode directly into `destination` (34 MiB).
 */
bool ergo_mzg2_store_launch(ergo_mzg2_store *store,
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

/* Standalone block decode without an open on-disk store (for Rank-1 remote fill). */
bool ergo_mzg2_decode_block_launch(uint32_t    layer,
                                   uint32_t    expert,
                                   const void *block_host,
                                   const void *block_device,
                                   uint32_t    block_bytes,
                                   void       *destination,
                                   uint32_t   *error_device,
                                   void       *stream,
                                   char       *error,
                                   size_t      error_size);

#ifdef __cplusplus
}
#endif

#endif

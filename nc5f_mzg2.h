#ifndef NC5F_MZG2_H
#define NC5F_MZG2_H

#include "nc5f_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * MZG2-NC5F: 4-model wave32 rANS GPU-decoded routed-expert container for
 * Mistral 5 Flash (36 MoE layers, 512 experts/layer, 11,698,176 B = 11.156 MiB/expert).
 *
 * Canonical decoded expert slot byte layout (714 exact 16 KiB tiles, 0 B padding,
 * standard OCP MXFP4 adjacent-pair nibble packing matching ergo_rocm_ops):
 *   Plane 0 (model 0, UP_PACKED):   offset          0, bytes 5,505,024 (336 tiles, 42 blocks)
 *   Plane 1 (model 1, UP_SCALE):    offset  5,505,024, bytes   344,064 ( 21 tiles,  3 blocks)
 *   Plane 2 (model 2, DOWN_PACKED): offset  5,849,088, bytes 5,505,024 (336 tiles, 42 blocks)
 *   Plane 3 (model 3, DOWN_SCALE):  offset 11,354,112, bytes   344,064 ( 21 tiles,  3 blocks)
 *
 * Each model supports up to 256 symbols (uint16_t frequency/cumulative, total=4096)
 * because 33/36 Flash up_exps layers have 17-61 distinct E8M0 scale values.
 * Every HIP workgroup (90 blocks total) covers a single plane/model using 16 KiB LDS
 * fast_lut[4096] (1 LDS load per symbol + __umul24).
 */

enum {
    NC5F_MZG2_VERSION = 1u,
    NC5F_MZG2_FILE_HEADER_BYTES = 4096u,
    NC5F_MZG2_ALIGNMENT = 4096u,
    NC5F_MZG2_TILE_BYTES = 16384u,
    NC5F_MZG2_EXPERT_BYTES = (uint32_t)NC5F_EXPERT_TOTAL_BYTES,
    NC5F_MZG2_TILE_COUNT = (uint32_t)(NC5F_EXPERT_TOTAL_BYTES / 16384u), /* 714 Flash / 204 Nano */
#ifdef NC5F_VARIANT_NANO
    NC5F_MZG2_GRID_BLOCKS = 26u, /* 12 + 1 + 12 + 1 plane-aligned workgroups */
#else
    NC5F_MZG2_GRID_BLOCKS = 90u, /* 42 + 3 + 42 + 3 plane-aligned workgroups */
#endif
    NC5F_MZG2_MODEL_TOTAL = 4096u,
    NC5F_MZG2_MAX_SYMBOLS = 256u,
    NC5F_MZG2_MODEL_COUNT = 4u,

    NC5F_MZG2_MODEL_UP_PACKED = 0u,
    NC5F_MZG2_MODEL_UP_SCALE = 1u,
    NC5F_MZG2_MODEL_DOWN_PACKED = 2u,
    NC5F_MZG2_MODEL_DOWN_SCALE = 3u,

    NC5F_MZG2_MODEL_MASK = 0xffu,
    NC5F_MZG2_TILE_RAW = 0x80000000u,
    NC5F_MZG2_TILE_ZERO = 0x40000000u,

    NC5F_MZG2_ERROR_BOUNDS = 1u,
    NC5F_MZG2_ERROR_STATE = 2u,
    NC5F_MZG2_ERROR_CHECKSUM = 4u,
    NC5F_MZG2_ERROR_TERMINAL = 8u,
};

#pragma pack(push, 1)
typedef struct {
    char     magic[8]; /* "N5MZG2\0\0" */
    uint32_t version;
    uint32_t header_bytes;
    uint32_t alignment;
    uint32_t layer;        /* Flash trunk layer index in 36-layer MoE set (3..49) */
    uint32_t expert_count; /* 1..512 */
    uint32_t index_entry_bytes;
    uint32_t model_entry_bytes;
    uint32_t tile_bytes;
    uint32_t flags;
    uint64_t index_offset;
    uint64_t index_bytes;
    uint64_t data_offset;
    uint64_t max_block_bytes;
    uint8_t  source_manifest_sha256[32];
} nc5f_mzg2_file_header;

typedef struct {
    uint16_t layer;
    uint16_t expert;
    uint32_t block_bytes;
    uint64_t block_offset;
} nc5f_mzg2_index_entry;

typedef struct {
    char     magic[8]; /* "N5M2BLK\0" */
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
} nc5f_mzg2_block_header;

typedef struct {
    uint32_t payload_offset;
    uint32_t payload_bytes;
    uint32_t output_offset;
    uint32_t output_bytes;
    uint32_t kind;     /* model index (0..3) | optional TILE_RAW / TILE_ZERO */
    uint32_t reserved; /* must be 0 */
    uint64_t checksum; /* low 32 bits: XOR-rotated dword checksum */
} nc5f_mzg2_tile_descriptor;
#pragma pack(pop)

/* Per-plane rANS probability table (5,384 B, 4-byte aligned). */
typedef struct {
    uint8_t  decode[NC5F_MZG2_MODEL_TOTAL];
    uint8_t  values[NC5F_MZG2_MAX_SYMBOLS];
    uint16_t frequency[NC5F_MZG2_MAX_SYMBOLS];
    uint16_t cumulative[NC5F_MZG2_MAX_SYMBOLS];
    uint16_t symbol_count; /* 1..256 (1..15 for packed planes) */
    uint8_t  is_packed;    /* 1 = nibble-packed, 0 = byte-scale */
    uint8_t  padding[5];
} nc5f_mzg2_model;

typedef struct {
    nc5f_mzg2_model model[NC5F_MZG2_MODEL_COUNT];
} nc5f_mzg2_model_entry;

typedef struct nc5f_mzg2_store nc5f_mzg2_store;

typedef struct {
    int      direct_fd;
    int      mirror_fd;   /* -1 if single-drive, else Drive-2 O_DIRECT fd */
    uint64_t offset;
    uint32_t bytes;
    uint32_t split_bytes; /* 0 if single-drive, else 4 KiB-aligned Drive-0 byte count */
} nc5f_mzg2_span;

/*
 * Open one sidecar file (layer-NNN.mzg2) or a directory containing sidecars.
 * When require_complete is false, partial layer sets are allowed (uncovered layers
 * fall back to raw GGUF streaming).
 */
bool nc5f_mzg2_store_open_path(nc5f_mzg2_store **out,
                               const char       *path,
                               const char       *source_manifest_sha256,
                               bool              require_complete,
                               char             *error,
                               size_t            error_size);

/* Add additional layer sidecars from a second directory (split-volume support). */
bool nc5f_mzg2_store_add_dir(nc5f_mzg2_store *store,
                             const char      *dir,
                             const char      *source_manifest_sha256,
                             char            *error,
                             size_t           error_size);

/* Attach an identical second-NVMe mirror directory for per-expert dual-drive striping. */
bool nc5f_mzg2_store_attach_mirror(nc5f_mzg2_store *store,
                                   const char      *dir2,
                                   uint32_t         drive0_pct,
                                   char            *error,
                                   size_t           error_size);

bool     nc5f_mzg2_store_has_mirror(const nc5f_mzg2_store *store);
void     nc5f_mzg2_store_destroy(nc5f_mzg2_store *store);
uint32_t nc5f_mzg2_store_max_block_bytes(const nc5f_mzg2_store *store);
uint64_t nc5f_mzg2_store_expert_count(const nc5f_mzg2_store *store);

bool nc5f_mzg2_store_span(const nc5f_mzg2_store *store,
                          uint32_t               layer,
                          uint32_t               expert,
                          nc5f_mzg2_span        *span);

bool nc5f_mzg2_decode_block_launch(uint32_t    layer,
                                   uint32_t    expert,
                                   const void *block_host,
                                   const void *block_device,
                                   uint32_t    block_bytes,
                                   void       *destination,
                                   uint32_t   *error_device,
                                   void       *stream,
                                   char       *error,
                                   size_t      error_size);

bool nc5f_mzg2_store_launch(nc5f_mzg2_store *store,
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

#define NC5F_MZG2_MAX_BATCH 16u

typedef struct {
    uint32_t    layer;
    uint32_t    expert;
    const void *block_host;
    const void *block_device;
    uint32_t    block_bytes;
    void       *destination;
    uint32_t   *error_device; /* caller must zero before launch */
} nc5f_mzg2_batch_item;

/* Launch up to NC5F_MZG2_MAX_BATCH MZG2 decodes in ONE 2D grid (eliminates 26-block tail on 12 CUs). */
bool nc5f_mzg2_store_launch_batch(nc5f_mzg2_store            *store,
                                  const nc5f_mzg2_batch_item *items,
                                  uint32_t                    count,
                                  void                       *stream,
                                  char                       *error,
                                  size_t                      error_size);

#ifdef __cplusplus
}
#endif

#endif

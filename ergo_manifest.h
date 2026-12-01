#ifndef ERGO_MANIFEST_H
#define ERGO_MANIFEST_H

#include "ergo_architecture.h"
#include "k3_safetensors.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Observed exactly in revision 5700ec7df58ec686f71aff5705e640c03aa530f9. */
#define ERGO_INDEX_FILE_NAME "model.safetensors.index.json"
#define ERGO_SHARD_COUNT 65u
#define ERGO_INDEX_TENSOR_COUNT ERGO_TOTAL_TENSOR_COUNT
#define ERGO_INDEX_TOTAL_BYTES UINT64_C(625993710592)

/*
 * One routed expert has two MXFP4 projections (no gate projection; ReLU^2):
 *   up_proj:         4096 x (8192/2)  = 16,777,216 B (16 MiB)
 *   up_proj_scale:   4096 x (8192/32) =  1,048,576 B ( 1 MiB)
 *   down_proj:       8192 x (4096/2)  = 16,777,216 B (16 MiB)
 *   down_proj_scale: 8192 x (4096/32) =  1,048,576 B ( 1 MiB)
 * Total = 35,651,584 B (34 MiB = 2,176 exact 16 KiB MZG2 tiles).
 */
#define ERGO_EXPERT_UP_PACKED_BYTES   UINT64_C(16777216)
#define ERGO_EXPERT_UP_SCALE_BYTES    UINT64_C(1048576)
#define ERGO_EXPERT_DOWN_PACKED_BYTES UINT64_C(16777216)
#define ERGO_EXPERT_DOWN_SCALE_BYTES  UINT64_C(1048576)
#define ERGO_EXPERT_TOTAL_BYTES       UINT64_C(35651584)

typedef struct {
    char    *name;
    uint16_t shard; /* index into ergo_manifest.shard_names */
} ergo_index_entry;

typedef struct {
    char             **shard_names; /* deterministic sorted order */
    size_t             shard_count;
    ergo_index_entry  *entries;     /* sorted by tensor name */
    size_t             entry_count;
    uint64_t           total_size;
} ergo_manifest;

typedef struct {
    uint16_t shard;
    uint64_t up_packed_offset;
    uint64_t up_packed_bytes;
    uint64_t up_scale_offset;
    uint64_t up_scale_bytes;
    uint64_t down_packed_offset;
    uint64_t down_packed_bytes;
    uint64_t down_scale_offset;
    uint64_t down_scale_bytes;
} ergo_expert_spans;

/* Parse and strictly validate model.safetensors.index.json. */
bool ergo_manifest_parse(ergo_manifest *manifest,
                         const char    *index_json,
                         size_t         index_size,
                         char          *error,
                         size_t         error_size);

bool ergo_manifest_load(ergo_manifest *manifest,
                        const char    *root,
                        char          *error,
                        size_t         error_size);

bool ergo_manifest_load_file(ergo_manifest *manifest,
                             const char    *index_path,
                             char          *error,
                             size_t         error_size);

void ergo_manifest_free(ergo_manifest *manifest);

int32_t ergo_manifest_shard_of(const ergo_manifest *manifest,
                               const char          *tensor_name);

/* Open all 65 shards listed in the manifest. */
bool ergo_manifest_open_model(const ergo_manifest *manifest,
                              const char          *root,
                              k3_st_model         *model,
                              char                *error,
                              size_t               error_size);

/* Open only the first `prefix_shards` shards (for partial bring-up / testing). */
bool ergo_manifest_open_shard_prefix(const ergo_manifest *manifest,
                                     const char          *root,
                                     size_t               prefix_shards,
                                     k3_st_model         *model,
                                     char                *error,
                                     size_t               error_size);

/* Reconcile full index metadata against all 65 SafeTensors headers. */
bool ergo_manifest_reconcile(const ergo_manifest *manifest,
                             const k3_st_model   *model,
                             char                *error,
                             size_t               error_size);

/* Reconcile a partial shard prefix against the corresponding subset of the index. */
bool ergo_manifest_reconcile_partial(const ergo_manifest *manifest,
                                     const k3_st_model   *model,
                                     size_t               prefix_shards,
                                     char                *error,
                                     size_t               error_size);

/*
 * Resolve exact on-disk physical offsets of one routed expert inside its
 * layer's four stacked [256, ...] MXFP4 tensors. All four tensors live in the
 * same shard (model-(layer+2)-of-00065.safetensors), though separated by up to
 * ~4.3 GB in raw SafeTensors layout.
 */
bool ergo_resolve_expert_spans(const k3_st_model *model,
                               uint32_t           layer,
                               uint32_t           expert,
                               ergo_expert_spans *spans,
                               char              *error,
                               size_t             error_size);

#ifdef __cplusplus
}
#endif

#endif

#ifndef K3_SAFETENSORS_H
#define K3_SAFETENSORS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define K3_ST_MAX_DIMS 8

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    K3_ST_DTYPE_UNKNOWN = 0,
    K3_ST_DTYPE_BF16,
    K3_ST_DTYPE_F32,
    K3_ST_DTYPE_U8,
    K3_ST_DTYPE_F8_E4M3,
} k3_st_dtype;

typedef struct {
    char        *name;
    uint64_t     physical_offset;
    uint64_t     byte_length;
    uint64_t     shape[K3_ST_MAX_DIMS];
    uint16_t     shard;
    uint8_t      ndim;
    k3_st_dtype  dtype;
} k3_st_tensor;

typedef struct {
    char     *path;
    int       fd;
    int       direct_fd;
    int       mirror_direct_fd;
    uint64_t  file_bytes;
    uint64_t  data_offset;
} k3_st_shard;
typedef bool (*k3_st_routed_span_fn)(
        const void *context,
        uint32_t layer,
        uint32_t expert,
        uint16_t *shard,
        uint64_t *start,
        uint64_t *end,
        uint64_t *file_bytes);

typedef struct {
    k3_st_shard  *shards;
    size_t        shard_count;
    k3_st_tensor *tensors;
    size_t        tensor_count;
    size_t        tensor_capacity;
    k3_st_routed_span_fn routed_span;
    const void          *routed_span_context;
    bool                 has_mirror;
    uint32_t             mirror_drive0_pct;
} k3_st_model;

typedef struct {
    void    *allocation;
    uint8_t *data;
    uint64_t allocation_bytes;
    uint64_t data_bytes;
    uint64_t physical_offset;
    bool     used_direct_io;
} k3_st_read;

typedef struct {
    uint8_t *data;
    uint64_t allocation_bytes;
    uint64_t data_bytes;
    uint64_t physical_offset;
    bool     used_direct_io;
} k3_st_read_view;

/*
 * Open model-NNNNN-of-NNNNN.safetensors shards, parse their headers, and
 * build a sorted tensor directory. The model retains read-only file
 * descriptors until k3_st_model_close().
 */
bool k3_st_model_open(k3_st_model *model,
                      const char  *root,
                      size_t       shard_count,
                      char        *error,
                      size_t       error_size);

/*
 * Open the same numbered shard family with a five-digit total field:
 * model-NNNNN-of-NNNNN.safetensors. The existing API intentionally retains
 * K3's six-digit total field.
 */
bool k3_st_model_open_5digit_total(k3_st_model *model,
                                    const char  *root,
                                    size_t       shard_count,
                                    char        *error,
                                    size_t       error_size);

/*
 * Open one deterministic SafeTensors file as a one-shard model. This is the
 * source-precision static tier used by standalone MZG2 bundles.
 */
bool k3_st_model_open_file(k3_st_model *model,
                           const char  *path,
                           char        *error,
                           size_t       error_size);

/*
 * Parse one SafeTensors file from an already verified descriptor. Ownership of
 * fd transfers to the model on every call, including failure.
 */
bool k3_st_model_open_file_fd(k3_st_model *model,
                              const char  *path,
                              int          fd,
                              char        *error,
                              size_t       error_size);

/*
 * Open an explicit, caller-ordered list of shard paths as one model. Needed by
 * checkpoints whose shard filenames do not follow the numbered
 * model-NNNNN-of-NNNNN family, so that the shard set has to come from the
 * index instead. Shard indices in the resulting directory match the order of
 * the paths argument.
 */
bool k3_st_model_open_paths(k3_st_model       *model,
                            const char *const *paths,
                            size_t             path_count,
                            char              *error,
                            size_t             error_size);

void k3_st_model_close(k3_st_model *model);

/*
 * Attach a mirrored SafeTensors directory (on a second NVMe drive) for
 * dual-drive single-ring io_uring striping. For each shard, opens
 * <mirror_root>/<basename(shard->path)> with O_DIRECT (falling back to
 * buffered fd if O_DIRECT is unsupported) and verifies exact file size and
 * SafeTensors header length + first 64 header bytes. Fails closed on any
 * mismatch.
 */
bool k3_st_model_attach_mirror(k3_st_model *model,
                               const char  *mirror_root,
                               uint32_t     drive0_pct,
                               char        *error,
                               size_t       error_size);

bool k3_st_model_has_mirror(const k3_st_model *model);
uint32_t k3_st_model_mirror_split_pct(const k3_st_model *model);

const k3_st_tensor *k3_st_find(const k3_st_model *model, const char *name);

/*
 * Read an arbitrary byte span. The underlying request is expanded to the
 * requested power-of-two alignment and uses O_DIRECT when the filesystem
 * permits it. read->data points at the exact requested first byte.
 */
bool k3_st_read_span(const k3_st_model *model,
                     uint16_t           shard,
                     uint64_t           physical_offset,
                     uint64_t           byte_length,
                     uint64_t           alignment,
                     k3_st_read        *read,
                     char              *error,
                     size_t             error_size);

/*
 * Read the same aligned span into caller-owned storage. This is the streaming
 * path for page-aligned, GPU-visible fixed buffers; the caller retains
 * ownership and must keep the storage alive while the returned view is used.
 */
bool k3_st_read_span_into(const k3_st_model *model,
                          uint16_t           shard,
                          uint64_t           physical_offset,
                          uint64_t           byte_length,
                          uint64_t           alignment,
                          void              *allocation,
                          uint64_t           allocation_capacity,
                          k3_st_read_view   *view,
                          char              *error,
                          size_t             error_size);

void k3_st_read_release(k3_st_read *read);

#ifdef __cplusplus
}
#endif

#endif

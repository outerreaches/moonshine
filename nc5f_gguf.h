#ifndef NC5F_GGUF_H
#define NC5F_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standard GGML tensor types present in Mistral 5 Flash / DS4.1 / DSpark GGUF files. */
enum {
    NC5F_GGML_TYPE_F32   = 0u,
    NC5F_GGML_TYPE_F16   = 1u,
    NC5F_GGML_TYPE_Q8_0  = 8u,
    NC5F_GGML_TYPE_Q2_K  = 10u,
    NC5F_GGML_TYPE_Q4_K  = 12u,
    NC5F_GGML_TYPE_I64   = 27u,
    NC5F_GGML_TYPE_BF16  = 30u,
    NC5F_GGML_TYPE_MXFP4 = 39u,
};

typedef struct {
    char    *path;
    int      fd;        /* O_RDONLY */
    int      direct_fd; /* O_RDONLY | O_DIRECT (or -1 if unavailable) */
    uint64_t file_bytes;
    uint64_t data_offset;
    uint32_t alignment;
    uint64_t tensor_count;
} nc5f_gguf_shard;

typedef struct {
    char     *name;
    uint32_t  shard;
    uint32_t  ggml_type;
    uint32_t  n_dims;
    uint64_t  ne[4];
    uint64_t  byte_offset; /* absolute offset from shard start */
    uint64_t  byte_length;
} nc5f_gguf_tensor;

typedef struct {
    nc5f_gguf_shard  *shards;
    size_t            shard_count;
    nc5f_gguf_tensor *tensors;      /* sorted lexicographically by name */
    size_t            tensor_count;
    uint64_t          total_tensor_bytes;
    char              manifest_sha256[65];
    bool              static_only;
} nc5f_gguf_model;

/* Exact encoded byte length for a GGML tensor shape + type; 0 if unsupported/overflow. */
uint64_t nc5f_gguf_tensor_bytes(uint32_t ggml_type, uint32_t n_dims, const uint64_t ne[4]);

const char *nc5f_gguf_type_name(uint32_t ggml_type);

bool nc5f_gguf_open_files(nc5f_gguf_model *model,
                          const char *const *paths,
                          size_t            path_count,
                          char             *error,
                          size_t            error_size);

bool nc5f_gguf_open_path(nc5f_gguf_model *model,
                         const char      *path,
                         char            *error,
                         size_t           error_size);

void nc5f_gguf_close(nc5f_gguf_model *model);

const nc5f_gguf_tensor *nc5f_gguf_find_tensor(const nc5f_gguf_model *model,
                                              const char            *name);

bool nc5f_gguf_read_tensor(const nc5f_gguf_model  *model,
                           const nc5f_gguf_tensor *tensor,
                           void                   *dst,
                           size_t                  dst_bytes,
                           char                   *error,
                           size_t                  error_size);

bool nc5f_gguf_pread_shard(const nc5f_gguf_model *model,
                           uint32_t               shard,
                           uint64_t               offset,
                           void                  *dst,
                           size_t                 bytes,
                           char                  *error,
                           size_t                 error_size);

#ifdef __cplusplus
}
#endif

#endif

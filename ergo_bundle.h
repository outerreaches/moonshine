#ifndef ERGO_BUNDLE_H
#define ERGO_BUNDLE_H

#include "ergo_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_BUNDLE_MANIFEST_NAME "moonshine-bundle.json"
#define ERGO_BUNDLE_SCHEMA        "moonshine-ergo-mzg2-bundle-v1"
#define ERGO_BUNDLE_STATIC_TENSORS \
    (ERGO_GLOBAL_TENSOR_COUNT + ERGO_LAYER_STATIC_TENSOR_COUNT) /* 1,023 */

typedef struct {
    char     root[PATH_MAX];
    char     static_path[PATH_MAX];
    char     static_sha256[65];
    char     mzg2_path[PATH_MAX];
    char     source_manifest_sha256[65];
    uint32_t layers;            /* 63 MoE layers */
    uint32_t experts_per_layer; /* 256 */
    uint32_t static_tensor_count;
    uint64_t static_file_bytes;
} ergo_bundle;

/* Check whether `root/moonshine-bundle.json` exists. */
bool ergo_bundle_detect(const char *root,
                        bool       *present,
                        char       *error,
                        size_t      error_size);

/* Strictly parse and validate `root/moonshine-bundle.json` (traversal-safe). */
bool ergo_bundle_load(ergo_bundle *bundle,
                      const char  *root,
                      char        *error,
                      size_t       error_size);

/* Verify `model-static.safetensors` size & SHA-256 (when verify_sha256=true)
 * and open it as a single-file k3_st_model. */
bool ergo_bundle_open_static(const ergo_bundle *bundle,
                             bool               verify_sha256,
                             k3_st_model       *model,
                             char              *error,
                             size_t             error_size);

#ifdef __cplusplus
}
#endif

#endif

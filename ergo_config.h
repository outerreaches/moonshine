#ifndef ERGO_CONFIG_H
#define ERGO_CONFIG_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_CONFIG_FILE_NAME "config.json"
#define ERGO_GENERATION_CONFIG_FILE_NAME "generation_config.json"

/*
 * Check the checkpoint's config.json against the compiled-in Ergo contract.
 *
 * Every field the graph depends on must be present with the exact value this
 * engine implements: layer counts, hybrid SWA/global schedule, GQA geometry,
 * non-gated ReLU^2 dense/MoE dimensions, DeepSeek-style sigmoid top-k routing,
 * per-expert output RMSNorm, MXFP4 quantization, and explicit null for
 * global_attention_scale. A config.json that disagrees is refused rather than
 * adapted.
 */
bool ergo_config_validate(const char *config_json,
                          size_t      config_size,
                          char       *error,
                          size_t      error_size);

bool ergo_config_validate_file(const char *root,
                               char       *error,
                               size_t      error_size);

/* Validate generation_config.json token IDs and output limit. */
bool ergo_generation_config_validate(const char *gen_json,
                                     size_t      gen_size,
                                     char       *error,
                                     size_t      error_size);

bool ergo_generation_config_validate_file(const char *root,
                                          char       *error,
                                          size_t      error_size);

#ifdef __cplusplus
}
#endif

#endif

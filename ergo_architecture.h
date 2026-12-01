#ifndef ERGO_ARCHITECTURE_H
#define ERGO_ARCHITECTURE_H

#include "k3_safetensors.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Amazon Ergo (Amazon-FMR/Ergo, official MXFP4 checkpoint).
 * Observed exactly in revision 5700ec7df58ec686f71aff5705e640c03aa530f9.
 * Tensor names are the checkpoint's own serving names, not the HuggingFace
 * Transformers remapped names.
 */
#define ERGO_LAYER_COUNT 64u
#define ERGO_DENSE_LAYER_COUNT 1u
#define ERGO_MOE_LAYER_COUNT 63u
#define ERGO_ROUTED_EXPERTS_PER_LAYER 256u
#define ERGO_EXPERTS_PER_TOKEN 8u
#define ERGO_SHARED_EXPERTS_PER_LAYER 1u

#define ERGO_HIDDEN_SIZE 8192u
#define ERGO_DENSE_INTERMEDIATE_SIZE 32768u
#define ERGO_MOE_INTERMEDIATE_SIZE 4096u
#define ERGO_SHARED_INTERMEDIATE_SIZE 8192u
#define ERGO_VOCAB_SIZE 262144u
#define ERGO_MAX_POSITION_EMBEDDINGS 1048576u
#define ERGO_MAX_NEW_TOKENS 131072u

#define ERGO_ATTENTION_HEADS 64u
#define ERGO_KV_HEADS 8u
#define ERGO_KV_GROUPS 8u
#define ERGO_HEAD_DIM 128u
#define ERGO_QKV_WIDTH ((ERGO_ATTENTION_HEADS + 2u * ERGO_KV_HEADS) * ERGO_HEAD_DIM)
#define ERGO_LOCAL_WINDOW 512u
#define ERGO_GLOBAL_EVERY_N 4u

#define ERGO_MXFP4_GROUP_SIZE 32u
#define ERGO_RMS_NORM_EPS 1e-12
#define ERGO_ROPE_THETA 1000000.0
/* sqrt(8.0) as serialized in config.json */
#define ERGO_ROUTED_SCALING_FACTOR 2.8284271247461903

#define ERGO_BOS_TOKEN_ID 2u
#define ERGO_EOS_TOKEN_ID 1u
#define ERGO_TURN_EOS_TOKEN_ID 248u
#define ERGO_PAD_TOKEN_ID 0u

/* Exact checkpoint tensor counts: 3 global + 12 dense L0 + 63 * 20 MoE. */
#define ERGO_GLOBAL_TENSOR_COUNT 3u
#define ERGO_DENSE_LAYER_TENSOR_COUNT 12u
#define ERGO_MOE_STATIC_TENSOR_COUNT 16u
#define ERGO_MOE_ROUTED_TENSOR_COUNT 4u
#define ERGO_LAYER_STATIC_TENSOR_COUNT \
    (ERGO_DENSE_LAYER_TENSOR_COUNT + ERGO_MOE_LAYER_COUNT * ERGO_MOE_STATIC_TENSOR_COUNT)
#define ERGO_EXPERT_STACK_TENSOR_COUNT \
    (ERGO_MOE_LAYER_COUNT * ERGO_MOE_ROUTED_TENSOR_COUNT)
#define ERGO_TOTAL_TENSOR_COUNT \
    (ERGO_GLOBAL_TENSOR_COUNT + ERGO_LAYER_STATIC_TENSOR_COUNT + ERGO_EXPERT_STACK_TENSOR_COUNT)

typedef struct {
    size_t global_count;       /* tok_embeddings, output, norm */
    size_t layer_static_count; /* per-layer static tensors (attn, norms, dense/shared/router) */
    size_t expert_stack_count; /* stacked [256, ...] MXFP4 routed weight & scale tensors */
    size_t dense_layers;       /* layers carrying dense MLP (expected 1) */
    size_t moe_layers;         /* layers carrying MoE stacks (expected 63) */
    size_t local_swa_layers;   /* SWA-512 + GPT-J RoPE layers (expected 48) */
    size_t global_nope_layers; /* full-causal NoPE layers (expected 16) */
} ergo_architecture_report;

/* Layer 0 only: dense ReLU^2 MLP, no router or experts. */
bool ergo_layer_is_dense(uint32_t layer);

/* Layers 1..63: 256 MXFP4 routed experts (top-8) + 1 BF16 shared expert. */
bool ergo_layer_is_moe(uint32_t layer);

/* True on every 4th layer (3, 7, 11, ..., 63): global causal attention, NoPE. */
bool ergo_layer_is_global(uint32_t layer);

/* True on the other 48 layers: 512-token sliding window + GPT-J RoPE. */
bool ergo_layer_uses_rope(uint32_t layer);

/* 512 for sliding-window layers, 0 for global layers or out-of-range. */
uint32_t ergo_layer_window(uint32_t layer);

/* Validate one tensor against its exact name, dtype, shape, and byte_length. */
bool ergo_architecture_validate_tensor(const k3_st_tensor *tensor);

/* Validate a complete 65-shard, 1,275-tensor checkpoint model. */
bool ergo_architecture_validate(const k3_st_model        *model,
                                ergo_architecture_report *report,
                                char                     *error,
                                size_t                    error_size);

/*
 * Validate a partial subset of shards (e.g., shards 1..5 during bring-up).
 * Every present tensor must strictly satisfy the contract and names must be
 * unique, but total layer counts are reported rather than required to be 64.
 */
bool ergo_architecture_validate_partial(const k3_st_model        *model,
                                        ergo_architecture_report *report,
                                        char                     *error,
                                        size_t                    error_size);

#ifdef __cplusplus
}
#endif

#endif

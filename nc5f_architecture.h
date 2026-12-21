#ifndef NC5F_ARCHITECTURE_H
#define NC5F_ARCHITECTURE_H

#include "nc5f_gguf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef NC5F_VARIANT_NANO
/*
 * Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, native BF16 + MXFP4 GGUF).
 * Audited directly across both shards (1,048 tensors, 58,005,482,044 B).
 */
#define NC5F_VARIANT_NAME              "Mistral-5-Nano"
#define NC5F_FINGERPRINT_PREFIX        "moonshine-nc5n"
#define NC5F_DEFAULT_SLOTS             160u

#define NC5F_LAYER_COUNT               40u
#define NC5F_GDP_LAYER_COUNT           32u
#define NC5F_DSA_LAYER_COUNT            8u
#define NC5F_DENSE_FFN_LAYER_COUNT      4u
#define NC5F_NO_FFN_LAYER_COUNT         8u
#define NC5F_MOE_LAYER_COUNT           28u

#define NC5F_HIDDEN_SIZE             3072u
#define NC5F_VOCAB_SIZE            262144u
#define NC5F_MAX_CONTEXT          1048576u
#define NC5F_HC_STREAMS                 3u

/* Dense ReLU^2 FFN (layers 0, 1, 38, 39). */
#define NC5F_DENSE_INTERMEDIATE_SIZE 12288u

/* GDP (Gated Delta Product, r=3 Householder, 32 recurrent layers). */
#define NC5F_GDP_HEAD_COUNT            24u
#define NC5F_GDP_STATE_SIZE           128u
#define NC5F_GDP_INNER_SIZE          1536u /* 24 * 64 */
#define NC5F_GDP_V_HEAD_DIM            64u
#define NC5F_GDP_HOUSEHOLDER_R          3u
#define NC5F_GDP_CONV_KERNEL            4u
#define NC5F_GDP_Q_DIM               3072u /* 24 * 128 */
#define NC5F_GDP_K_DIM               9216u /* 24 * 128 * 3 */
#define NC5F_GDP_V_DIM               4608u /* 24 * 64 * 3 */
#define NC5F_GDP_CONV_CHANNELS      16896u /* Q + K + V */
#define NC5F_GDP_DECAY_MIN           0.0f  /* Nano has no ssm.decay_min clamp */

/* DSA (NoPE MQA 16Q/1KV + 4-head Lightning Indexer, 8 attention layers). */
#define NC5F_DSA_Q_HEADS               16u
#define NC5F_DSA_KV_HEADS               1u
#define NC5F_DSA_HEAD_DIM             256u
#define NC5F_DSA_Q_DIM               4096u /* 16 * 256 */
#define NC5F_DSA_INDEXER_HEADS          4u
#define NC5F_DSA_INDEXER_HEAD_DIM     128u
#define NC5F_DSA_INDEXER_TOP_K       2048u

/* Shortcut Latent ReLU^2 MoE (28 MoE layers: 8 DSA+MoE + 20 GDP+MoE). */
#define NC5F_ROUTED_EXPERTS_PER_LAYER  512u
#define NC5F_EXPERTS_PER_TOKEN          10u
#define NC5F_SHARED_EXPERTS_PER_LAYER    1u
#define NC5F_MOE_LATENT_SIZE           768u
#define NC5F_MOE_INTERMEDIATE_SIZE    4096u
#define NC5F_SHARED_INTERMEDIATE_SIZE 4096u
#define NC5F_ROUTER_BIAS_ON_LOGITS       0  /* Nano: router_bias_space = "score" */
#define NC5F_RELU_CLAMP              16.0f
#define NC5F_EXPERT_WEIGHTS_SCALE     3.16f
#define NC5F_RMS_NORM_EPS             1e-5f
#define NC5F_LAYER_NORM_EPS           1e-6f
#define NC5F_MXFP4_GROUP_SIZE           32u

/*
 * Exact canonical per-expert byte sizes for Nano (de-interleaved 4-plane MXFP4 layout):
 *   up_exps:   768 x 4096 = 3,145,728 elems -> 1,572,864 B nibbles + 98,304 B E8M0 scales
 *   down_exps: 4096 x 768 = 3,145,728 elems -> 1,572,864 B nibbles + 98,304 B E8M0 scales
 *   Total canonical expert slot = 3,342,336 B (3.1875 MiB = 204 exact 16 KiB tiles, 0 padding)
 */
#define NC5F_EXPERT_UP_RAW_BYTES      UINT64_C(1671168)
#define NC5F_EXPERT_DOWN_RAW_BYTES    UINT64_C(1671168)
#define NC5F_EXPERT_UP_PACKED_BYTES   UINT64_C(1572864) /* 96 * 16384 */
#define NC5F_EXPERT_UP_SCALE_BYTES    UINT64_C(98304)   /*  6 * 16384 */
#define NC5F_EXPERT_DOWN_PACKED_BYTES UINT64_C(1572864) /* 96 * 16384 */
#define NC5F_EXPERT_DOWN_SCALE_BYTES  UINT64_C(98304)   /*  6 * 16384 */
#define NC5F_EXPERT_TOTAL_BYTES       UINT64_C(3342336)

/* Exact checkpoint inventory counts (Mistral 5 Nano). */
#define NC5F_GLOBAL_TENSOR_COUNT            4u
#define NC5F_DENSE_LAYER_TENSOR_COUNT      21u
#define NC5F_NO_FFN_LAYER_TENSOR_COUNT     15u
#define NC5F_MOE_STATIC_TENSOR_COUNT       28u
#define NC5F_MOE_ROUTED_TENSOR_COUNT        2u
#define NC5F_TOTAL_TENSOR_COUNT          1048u
#define NC5F_TOTAL_TENSOR_BYTES   UINT64_C(58005482044)
#define NC5F_ROUTED_TENSOR_BYTES  UINT64_C(47915728896)
#define NC5F_STATIC_TENSOR_BYTES  UINT64_C(10089753148)

#else
/*
 * Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview, native BF16 + MXFP4 GGUF).
 * Audited directly across all 6 shards (1,348 tensors, 248,561,258,828 B).
 */
#define NC5F_VARIANT_NAME              "Mistral-5-Flash"
#define NC5F_FINGERPRINT_PREFIX        "moonshine-nc5f"
#define NC5F_DEFAULT_SLOTS             360u

#define NC5F_LAYER_COUNT               52u
#define NC5F_GDP_LAYER_COUNT           40u
#define NC5F_DSA_LAYER_COUNT           12u
#define NC5F_DENSE_FFN_LAYER_COUNT      4u
#define NC5F_NO_FFN_LAYER_COUNT        12u
#define NC5F_MOE_LAYER_COUNT           36u

#define NC5F_HIDDEN_SIZE             5632u
#define NC5F_VOCAB_SIZE            262144u
#define NC5F_MAX_CONTEXT          1048576u
#define NC5F_HC_STREAMS                 3u

/* Dense ReLU^2 FFN (layers 0, 1, 50, 51). */
#define NC5F_DENSE_INTERMEDIATE_SIZE 22528u

/* GDP (Gated Delta Product, r=3 Householder, 40 recurrent layers). */
#define NC5F_GDP_HEAD_COUNT            40u
#define NC5F_GDP_STATE_SIZE           128u
#define NC5F_GDP_INNER_SIZE          2560u /* 40 * 64 */
#define NC5F_GDP_V_HEAD_DIM            64u
#define NC5F_GDP_HOUSEHOLDER_R          3u
#define NC5F_GDP_CONV_KERNEL            4u
#define NC5F_GDP_Q_DIM               5120u /* 40 * 128 */
#define NC5F_GDP_K_DIM              15360u /* 40 * 128 * 3 */
#define NC5F_GDP_V_DIM               7680u /* 40 * 64 * 3 */
#define NC5F_GDP_CONV_CHANNELS      28160u /* Q + K + V */
#define NC5F_GDP_DECAY_MIN          (-20.0f)

/* DSA (NoPE MQA 32Q/1KV + 8-head Lightning Indexer, 12 attention layers). */
#define NC5F_DSA_Q_HEADS               32u
#define NC5F_DSA_KV_HEADS               1u
#define NC5F_DSA_HEAD_DIM             256u
#define NC5F_DSA_Q_DIM               8192u /* 32 * 256 */
#define NC5F_DSA_INDEXER_HEADS          8u
#define NC5F_DSA_INDEXER_HEAD_DIM     128u
#define NC5F_DSA_INDEXER_TOP_K       2048u

/* Shortcut Latent ReLU^2 MoE (36 MoE layers: 12 DSA+MoE + 24 GDP+MoE). */
#define NC5F_ROUTED_EXPERTS_PER_LAYER  512u
#define NC5F_EXPERTS_PER_TOKEN          10u
#define NC5F_SHARED_EXPERTS_PER_LAYER    1u
#define NC5F_MOE_LATENT_SIZE          1536u
#define NC5F_MOE_INTERMEDIATE_SIZE    7168u
#define NC5F_SHARED_INTERMEDIATE_SIZE 7168u
#define NC5F_ROUTER_BIAS_ON_LOGITS       1  /* Flash: router_bias_space = "logit" */
#define NC5F_RELU_CLAMP              16.0f
#define NC5F_EXPERT_WEIGHTS_SCALE     3.16f
#define NC5F_RMS_NORM_EPS             1e-5f
#define NC5F_LAYER_NORM_EPS           1e-6f
#define NC5F_MXFP4_GROUP_SIZE           32u

/*
 * Exact canonical per-expert byte sizes (de-interleaved 4-plane MXFP4 layout):
 *   up_exps:   1536 x 7168 = 11,010,048 elems -> 5,505,024 B nibbles + 344,064 B E8M0 scales
 *   down_exps: 7168 x 1536 = 11,010,048 elems -> 5,505,024 B nibbles + 344,064 B E8M0 scales
 *   GGUF raw per-expert tensor slice = 5,849,088 B each (interleaved 17 B / 32 elems)
 *   Total canonical expert slot      = 11,698,176 B (11.156 MiB = 714 exact 16 KiB tiles, 0 padding)
 */
#define NC5F_EXPERT_UP_RAW_BYTES      UINT64_C(5849088)
#define NC5F_EXPERT_DOWN_RAW_BYTES    UINT64_C(5849088)
#define NC5F_EXPERT_UP_PACKED_BYTES   UINT64_C(5505024) /* 336 * 16384 */
#define NC5F_EXPERT_UP_SCALE_BYTES    UINT64_C(344064)  /*  21 * 16384 */
#define NC5F_EXPERT_DOWN_PACKED_BYTES UINT64_C(5505024) /* 336 * 16384 */
#define NC5F_EXPERT_DOWN_SCALE_BYTES  UINT64_C(344064)  /*  21 * 16384 */
#define NC5F_EXPERT_TOTAL_BYTES       UINT64_C(11698176)

/* Exact checkpoint inventory counts. */
#define NC5F_GLOBAL_TENSOR_COUNT            4u
#define NC5F_DENSE_LAYER_TENSOR_COUNT      21u
#define NC5F_NO_FFN_LAYER_TENSOR_COUNT     15u
#define NC5F_MOE_STATIC_TENSOR_COUNT       28u
#define NC5F_MOE_ROUTED_TENSOR_COUNT        2u
#define NC5F_TOTAL_TENSOR_COUNT          1348u
#define NC5F_TOTAL_TENSOR_BYTES   UINT64_C(248561258828)
#define NC5F_ROUTED_TENSOR_BYTES  UINT64_C(215620780032)
#define NC5F_STATIC_TENSOR_BYTES  UINT64_C(32940478796)
#endif

typedef enum {
    NC5F_LAYER_INVALID = 0,
    NC5F_LAYER_GDP_DENSE,   /* 4 layers:  0, 1, 50, 51 */
    NC5F_LAYER_GDP_ONLY,    /* 12 layers: 2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47 */
    NC5F_LAYER_DSA_MOE,     /* 12 layers: 3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48 */
    NC5F_LAYER_GDP_MOE,     /* 24 layers: remaining MoE layers */
} nc5f_layer_kind;

typedef struct {
    size_t   global_count;
    size_t   static_layer_count;
    size_t   routed_stack_count;
    size_t   gdp_layers;
    size_t   dsa_layers;
    size_t   dense_ffn_layers;
    size_t   no_ffn_layers;
    size_t   moe_layers;
    uint64_t static_bytes;
    uint64_t routed_bytes;
    uint64_t total_bytes;
} nc5f_architecture_report;

typedef struct {
    uint32_t up_shard;
    uint32_t down_shard;
    int      up_fd;
    int      up_direct_fd;
    int      down_fd;
    int      down_direct_fd;
    uint64_t up_offset;
    uint64_t up_bytes;
    uint64_t down_offset;
    uint64_t down_bytes;
} nc5f_expert_spans;

nc5f_layer_kind nc5f_layer_classify(uint32_t layer);
bool            nc5f_layer_is_gdp(uint32_t layer);
bool            nc5f_layer_is_dsa(uint32_t layer);
bool            nc5f_layer_is_dense_ffn(uint32_t layer);
bool            nc5f_layer_is_no_ffn(uint32_t layer);
bool            nc5f_layer_is_moe(uint32_t layer);

/* Dense 0..35 MoE index for MoE layers, or -1 if layer has no MoE. */
int32_t         nc5f_layer_moe_index(uint32_t layer);
/* Inverse mapping: moe_index in [0..35] -> layer in [3..49], or UINT32_MAX. */
uint32_t        nc5f_moe_index_to_layer(uint32_t moe_index);
/* Dense 0..11 DSA index for DSA layers, or -1 if GDP layer. */
int32_t         nc5f_layer_dsa_index(uint32_t layer);
/* Dense 0..39 GDP index for GDP layers, or -1 if DSA layer. */
int32_t         nc5f_layer_gdp_index(uint32_t layer);

bool nc5f_architecture_validate_tensor(const nc5f_gguf_tensor *tensor);

bool nc5f_architecture_validate(const nc5f_gguf_model    *model,
                                nc5f_architecture_report *report,
                                char                     *error,
                                size_t                    error_size);

/* Resolve exact raw GGUF file spans for one routed expert (layer in MoE set, expert in 0..511). */
bool nc5f_resolve_expert_spans(const nc5f_gguf_model *model,
                               uint32_t               layer,
                               uint32_t               expert,
                               nc5f_expert_spans     *spans,
                               char                  *error,
                               size_t                 error_size);

/*
 * De-interleave raw GGUF MXFP4 expert buffers (up + down, 5,849,088 B each) into
 * canonical 4-plane layout (11,698,176 B) with zero-gauge canonicalization (-0.0 = 0x8 -> 0x0).
 * Optionally reports count of -0.0 nibbles canonicalized.
 */
void nc5f_deinterleave_mxfp4_matrix(const uint8_t *gguf_mxfp4,
                                    uint64_t       n_blocks,
                                    uint8_t       *out_packed,
                                    uint8_t       *out_scales,
                                    uint64_t      *out_negzero_fixed);

#ifdef __cplusplus
}
#endif

#endif

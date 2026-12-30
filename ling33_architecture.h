#ifndef LING33_ARCHITECTURE_H
#define LING33_ARCHITECTURE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * inclusionAI/Ling-3.3-flash (BailingMoeV3VLForConditionalGeneration):
 *   - 72 layers, H=4096, V=157,184, max_ctx=1,048,576, rms_norm_eps=1e-6.
 *   - 7:1 Hybrid Attention:
 *       * 63 KDA layers (L % 8 != 7): H=64, d=128, conv=4 (SiLU, no bias),
 *         no_kda_lora=true (full 4096->8192 f_proj & g_proj), kda_safe_gate=true,
 *         kda_lower_bound=-5.0 (g = -5 * sigmoid(exp(A_log) * (f + dt_bias))),
 *         FusedRMSNormGated(head_dim=128, eps=1e-6, activation='sigmoid').
 *         Constant recurrent state = 63 * 64 * 128 * 128 * 4 B = 252 MiB F32.
 *       * 9 MLA + CSA Lightning Indexer layers {7, 15, 23, 31, 39, 47, 55, 63, 71}:
 *         64 Q heads, q_lora_rank=1536, kv_lora_rank=512, qk_nope=128, qk_rope=64
 *         (interleaved mRoPE [8, 12, 12], theta=2e7), v_head_dim=128, absorbed
 *         w_kc [64, 128, 512] & w_vc [64, 512, 128], head-wise sigmoid g_proj [64, 4096].
 *         CSA Indexer: 32 heads x 128 (leading 64 interleaved RoPE), ratio=4,
 *         budget=512 blocks (2048 tokens), weighted pooling (wk_gate + wk_gate_ape)
 *         + LayerNorm (weight + bias).
 *   - Dense MLP L0..3 (intermediate=10240, unclamped) + Routed MoE L4..71 (68 layers):
 *       * 512 routed experts (top-8, group-limited n_group=8 topk_group=4,
 *         sigmoid + F32 expert_bias, norm_topk_prob=true, routed_scaling_factor=2.5,
 *         moe_intermediate_size=1280) + 1 shared expert (1280).
 *       * SwiGLU clamp limit=10.0 on layers 64..71 (both routed & shared experts):
 *         gate = min(silu(gate), 10.0), up = clamp(up, -10.0, 10.0).
 *   - Native checkpoint: 53 SafeTensors shards, 211,321 tensors (527.79 GiB):
 *       * 2,092 static tensors (17.04 GiB; 15.84 GiB with --disk-embed)
 *       * 333 vision tensors (0.83 GiB: 27-layer Qwen3-VL ViT + 2-layer projector)
 *       * 208,896 routed expert tensors (68 x 512 x 6, 510.12 GiB native OCP FP8
 *         E4M3FN block-128x128 + F32 weight_scale_inv).
 *   - Companion drafter: inclusionAI/Ling-3.3-flash-dspark (3 MoE MLA SWA-2048 layers,
 *     target_layer_ids={55, 63, 71}, 4-of-128 experts, block_size=5, mask_token_id=156894,
 *     markov_rank=256, confidence head; 11.97 GiB BF16).
 */

#define LING33_MODEL_NAME               "Ling-3.3-flash"
#define LING33_PINNED_REVISION          "dc830a57e4d00d675978946b7a48f33115a6af6c"
#define LING33_DSPARK_REVISION          "75169994ab632375fed7c84011b090390ab04abc"
#define LING33_BUNDLE_MANIFEST_MAGIC    "moonshine-ling33-bundle-v1"

#define LING33_LAYER_COUNT              72u
#define LING33_DENSE_LAYER_COUNT         4u
#define LING33_MOE_LAYER_COUNT          68u
#define LING33_MOE_FIRST_LAYER           4u
#define LING33_KDA_LAYER_COUNT          63u
#define LING33_MLA_LAYER_COUNT           9u
#define LING33_SWIGLU_CLAMP_FIRST_LAYER 64u

#define LING33_HIDDEN_SIZE            4096u
#define LING33_DENSE_INTERMEDIATE    10240u
#define LING33_MOE_INTERMEDIATE       1280u
#define LING33_SHARED_INTERMEDIATE    1280u
#define LING33_VOCAB_SIZE           157184u
#define LING33_MAX_CONTEXT         1048576u
#define LING33_RMS_NORM_EPS           1e-6f

/* 63x KDA geometry. */
#define LING33_KDA_HEADS                64u
#define LING33_KDA_HEAD_DIM            128u
#define LING33_KDA_PROJ_DIM           8192u /* 64 * 128 */
#define LING33_KDA_CONV_KERNEL           4u
#define LING33_KDA_LOWER_BOUND        -5.0f
#define LING33_KDA_STATE_FLOATS_PER_LAYER \
    ((uint64_t)LING33_KDA_HEADS * LING33_KDA_HEAD_DIM * LING33_KDA_HEAD_DIM) /* 1,048,576 */
#define LING33_KDA_STATE_BYTES_PER_LAYER \
    (LING33_KDA_STATE_FLOATS_PER_LAYER * 4u) /* 4 MiB */
#define LING33_KDA_TOTAL_STATE_BYTES \
    ((uint64_t)LING33_KDA_LAYER_COUNT * LING33_KDA_STATE_BYTES_PER_LAYER) /* 252 MiB */

/* 9x MLA + CSA Lightning Indexer geometry. */
#define LING33_MLA_HEADS                64u
#define LING33_Q_LORA_RANK            1536u
#define LING33_KV_LORA_RANK            512u
#define LING33_QK_NOPE_HEAD_DIM        128u
#define LING33_QK_ROPE_HEAD_DIM         64u
#define LING33_QK_HEAD_DIM             192u
#define LING33_V_HEAD_DIM              128u
#define LING33_KV_CACHE_DIM            576u /* kv_lora_rank + qk_rope_head_dim */
#define LING33_ROPE_THETA       20000000.0f
#define LING33_MROPE_SEC_T               8u
#define LING33_MROPE_SEC_H              12u
#define LING33_MROPE_SEC_W              12u /* 8 + 12 + 12 = 32 = 64 / 2 */

#define LING33_CSA_HEADS                32u
#define LING33_CSA_HEAD_DIM            128u
#define LING33_CSA_ROPE_DIM             64u
#define LING33_CSA_COMPRESS_RATIO        4u
#define LING33_CSA_TOPK_TOKENS        2048u
#define LING33_CSA_TOPK_BLOCKS         512u /* 2048 / 4 */
#define LING33_CSA_MIN_SPARSE_TOKENS  2052u /* (512 + 1) * 4 */

/* Routed MoE geometry (L4..71). */
#define LING33_ROUTED_EXPERTS          512u
#define LING33_TOTAL_ROUTED_EXPERTS  34816u /* 68 * 512 */
#define LING33_EXPERTS_PER_TOK           8u
#define LING33_ROUTER_N_GROUP            8u
#define LING33_ROUTER_TOPK_GROUP         4u
#define LING33_ROUTER_EXPERTS_PER_GROUP 64u /* 512 / 8 */
#define LING33_ROUTED_SCALING_FACTOR   2.5f
#define LING33_SWIGLU_LIMIT           10.0f

/* Exact Hugging Face SafeTensors checkpoint tensor counts. */
#define LING33_HF_STATIC_TENSORS      2092u
#define LING33_HF_VISION_TENSORS       333u
#define LING33_HF_ROUTED_TENSORS    208896u
#define LING33_HF_TOTAL_TENSORS     211321u
#define LING33_HF_SHARD_COUNT           53u

/* Special token IDs (pinned from tokenizer.json & config.json). */
#define LING33_TOKEN_BOS            156891u /* <|startoftext|> */
#define LING33_TOKEN_PAD            156892u /* <|endoftext|> */
#define LING33_TOKEN_CLS            156893u /* [CLS] */
#define LING33_TOKEN_MASK           156894u /* [gMASK] (DSpark mask token) */
#define LING33_TOKEN_EOS            156895u /* <|role_end|> */
#define LING33_TOKEN_TOOLCALL_OPEN  156896u /* <tool_call> */
#define LING33_TOKEN_TOOLCALL_CLOSE 156897u /* </tool_call> */
#define LING33_TOKEN_TOOLRESP_OPEN  156898u /* <tool_response> */
#define LING33_TOKEN_TOOLRESP_CLOSE 156899u /* </tool_response> */
#define LING33_TOKEN_THINK_OPEN     156903u /* <think> */
#define LING33_TOKEN_THINK_CLOSE    156904u /* </think> */
#define LING33_TOKEN_ARGKEY_OPEN    156905u /* <arg_key> */
#define LING33_TOKEN_ARGKEY_CLOSE   156906u /* </arg_key> */
#define LING33_TOKEN_ARGVAL_OPEN    156907u /* <arg_value> */
#define LING33_TOKEN_ARGVAL_CLOSE   156908u /* </arg_value> */
#define LING33_TOKEN_VIDEO_PAD      156909u /* <|video_pad|> */
#define LING33_TOKEN_ROLE_OPEN      157151u /* <role> */
#define LING33_TOKEN_ROLE_CLOSE     157152u /* </role> */
#define LING33_TOKEN_IMAGE_PAD      157157u /* <|image_pad|> */
#define LING33_TOKEN_VISION_START   157158u /* <|vision_start|> */
#define LING33_TOKEN_VISION_END     157159u /* <|vision_end|> */
#define LING33_TOKEN_VIDEO_START    157160u /* <|video_start|> */
#define LING33_TOKEN_VIDEO_END      157161u /* <|video_end|> */

static inline bool ling33_token_is_stop(uint32_t id)
{
    return id == LING33_TOKEN_EOS || id == LING33_TOKEN_PAD;
}

/* Vision encoder (27-layer Qwen3-VL ViT + 2-layer projector). */
#define LING33_VIT_DEPTH                27u
#define LING33_VIT_HIDDEN_SIZE        1152u
#define LING33_VIT_INTERMEDIATE_SIZE  4304u
#define LING33_VIT_HEADS                16u
#define LING33_VIT_PATCH_SIZE           16u
#define LING33_VIT_SPATIAL_MERGE         2u
#define LING33_VIT_TEMPORAL_PATCH        2u
#define LING33_VIT_NUM_POS_EMBEDS     2304u
#define LING33_VIT_OUT_HIDDEN_SIZE    4608u

/* Companion DSpark drafter (LingV3ForCausalLMDSparkMLA). */
#define LING33_DSPARK_LAYER_COUNT        3u
#define LING33_DSPARK_BLOCK_SIZE         5u
#define LING33_DSPARK_SWA_WINDOW      2048u
#define LING33_DSPARK_ROUTED_EXPERTS   128u
#define LING33_DSPARK_EXPERTS_PER_TOK    4u
#define LING33_DSPARK_MARKOV_RANK      256u

/* ---------------- Routed Expert Record Layouts (4096-B O_DIRECT aligned) ---------------- */

#define LING33_FP8_BLOCK_SIZE          128u
#define LING33_FP8_PROJ_WEIGHT_BYTES   UINT64_C(5242880)    /* 1280 * 4096 * 1 B */
#define LING33_FP8_PROJ_SCALE_BYTES    UINT64_C(1280)       /* 10 * 32 * 4 B (F32) */

/* Single FP8 routed expert record (15,732,736 B = 3,841 * 4096 B, 256 B zero tail):
 *   [0 .. 5242880)            gate_proj.weight  F8_E4M3 [1280, 4096] (4096-B aligned)
 *   [5242880 .. 10485760)     up_proj.weight    F8_E4M3 [1280, 4096] (4096-B aligned)
 *   [10485760 .. 15728640)    down_proj.weight  F8_E4M3 [4096, 1280] (4096-B aligned)
 *   [15728640 .. 15729920)    gate_proj.scale   F32     [10, 32]     (4096-B aligned)
 *   [15729920 .. 15731200)    up_proj.scale     F32     [10, 32]     (256-B aligned)
 *   [15731200 .. 15732480)    down_proj.scale   F32     [32, 10]     (256-B aligned)
 *   [15732480 .. 15732736)    zero padding      (256 B) */
#define LING33_FP8_EXPERT_GATE_W_OFF   UINT64_C(0)
#define LING33_FP8_EXPERT_UP_W_OFF     UINT64_C(5242880)
#define LING33_FP8_EXPERT_DOWN_W_OFF   UINT64_C(10485760)
#define LING33_FP8_EXPERT_GATE_S_OFF   UINT64_C(15728640)
#define LING33_FP8_EXPERT_UP_S_OFF     UINT64_C(15729920)
#define LING33_FP8_EXPERT_DOWN_S_OFF   UINT64_C(15731200)
#define LING33_FP8_EXPERT_USED_BYTES   UINT64_C(15732480)
#define LING33_FP8_EXPERT_SLOT_BYTES   UINT64_C(15732736)   /* 3,841 * 4096 = 15.0039 MiB */
#define LING33_FP8_LAYER_BYTES         UINT64_C(8055160832) /* 512 * 15,732,736 = 7.502 GiB */
#define LING33_FP8_ALL_EXPERTS_BYTES   UINT64_C(547750936576) /* 68 * layer = 510.13 GiB */

/* Single MXFP4 routed expert record (8,355,840 B = 2,040 * 4096 B = 510 * 16 KiB, 0 B pad):
 *   [0 .. 2785280)            gate_proj  MXFP4 [1280, 4096] (1280 * 128 * 17 B, 4096-B aligned)
 *   [2785280 .. 5570560)      up_proj    MXFP4 [1280, 4096] (1280 * 128 * 17 B, 4096-B aligned)
 *   [5570560 .. 8355840)      down_proj  MXFP4 [4096, 1280] (4096 * 40 * 17 B,  4096-B aligned) */
#define LING33_MXFP4_PROJ_BYTES        UINT64_C(2785280)    /* 680 * 4096 */
#define LING33_MXFP4_EXPERT_GATE_OFF   UINT64_C(0)
#define LING33_MXFP4_EXPERT_UP_OFF     UINT64_C(2785280)
#define LING33_MXFP4_EXPERT_DOWN_OFF   UINT64_C(5570560)
#define LING33_MXFP4_EXPERT_SLOT_BYTES UINT64_C(8355840)    /* 2,040 * 4096 = 7.96875 MiB */
#define LING33_MXFP4_LAYER_BYTES       UINT64_C(4278190080) /* 512 * 8,355,840 = 3.984 GiB */
#define LING33_MXFP4_ALL_EXPERTS_BYTES UINT64_C(290916925440) /* 68 * layer = 270.94 GiB */

/* ---------------- LING33PACK Binary Container Format ---------------- */

#define LING33_PACK_MAGIC              "LNG33PK1"
#define LING33_PACK_VERSION            1u
#define LING33_PACK_ALIGN              4096u
#define LING33_PACK_NAME_MAX           96u

typedef enum {
    LING33_PACK_ROLE_STATIC       = 0u,
    LING33_PACK_ROLE_EXPERT_LAYER = 1u,
    LING33_PACK_ROLE_VISION       = 2u,
    LING33_PACK_ROLE_DSPARK       = 3u
} ling33_pack_role;

typedef enum {
    LING33_DTYPE_F32     = 0u,
    LING33_DTYPE_BF16    = 1u,
    LING33_DTYPE_F16     = 2u,
    LING33_DTYPE_F8_E4M3 = 3u,
    LING33_DTYPE_MXFP4   = 4u,
    LING33_DTYPE_U8      = 5u,
    LING33_DTYPE_I32     = 6u
} ling33_dtype;

typedef enum {
    LING33_EXPERT_FMT_FP8   = 0u,
    LING33_EXPERT_FMT_MXFP4 = 1u
} ling33_expert_format;

enum {
    LING33_PACK_FLAG_EXPERTS_FP8   = 1u << 0,
    LING33_PACK_FLAG_EXPERTS_MXFP4 = 1u << 1,
    LING33_PACK_FLAG_STATIC_FP8    = 1u << 2,
    LING33_PACK_FLAG_EXPERTS_BF16  = 1u << 3
};

typedef struct {
    char     magic[8];       /* "LNG33PK1" */
    uint32_t version;        /* 1 */
    uint32_t role;           /* ling33_pack_role */
    uint32_t tensor_count;   /* directory entries (for EXPERT_LAYER: 1 slab tensor) */
    uint32_t flags;          /* LING33_PACK_FLAG_* */
    uint64_t data_offset;    /* 4096-B aligned start of tensor payloads */
    uint64_t total_bytes;    /* exact file size in bytes */
    uint32_t layer_index;    /* layer 4..71 for EXPERT_LAYER, 0 otherwise */
    uint32_t expert_format;  /* ling33_expert_format for EXPERT_LAYER, 0 otherwise */
    uint64_t expert_stride;  /* 15,732,736 (FP8) or 8,355,840 (MXFP4) for EXPERT_LAYER */
    uint8_t  reserved[8];
} ling33_pack_header;

typedef struct {
    char     name[LING33_PACK_NAME_MAX];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t offset;         /* absolute file offset, 4096-B aligned */
    uint64_t nbytes;
    uint64_t reserved;
} ling33_pack_tensor;

typedef struct {
    int                 fd;
    int                 direct_fd;
    void               *map_base;
    size_t              map_size;
    ling33_pack_header  header;
    ling33_pack_tensor *tensors;
} ling33_pack_file;

typedef struct {
    uint64_t static_bytes;
    uint64_t kv_cache_bytes;
    uint64_t csa_cache_bytes;
    uint64_t kda_state_bytes;
    uint64_t dspark_bytes;
    uint64_t scratch_bytes;
    uint64_t expert_cache_bytes;
    uint64_t total_gtt_bytes;
    uint32_t slots_per_layer;
    uint32_t total_cached_experts;
    bool     fits_target_gtt;
} ling33_memory_budget;

/* ---- O(1) Layer Topology Queries ---- */

bool     ling33_layer_is_kda(uint32_t layer);
bool     ling33_layer_is_mla(uint32_t layer);
bool     ling33_layer_is_dense(uint32_t layer);
bool     ling33_layer_is_moe(uint32_t layer);
float    ling33_layer_swiglu_limit(uint32_t layer); /* 10.0f for L64..71, 0.0f else */
int32_t  ling33_layer_kda_slot(uint32_t layer);     /* 0..62 for KDA, -1 for MLA */
int32_t  ling33_layer_mla_slot(uint32_t layer);     /* 0..8 for MLA, -1 for KDA */
int32_t  ling33_layer_moe_slot(uint32_t layer);     /* 0..67 for L4..71, -1 for dense */
int32_t  ling33_dspark_target_layer(uint32_t idx);  /* {55, 63, 71} for 0..2, -1 else */
uint64_t ling33_expert_slot_bytes(ling33_expert_format fmt);

/* ---- Dtype & Memory Budget Helpers ---- */

uint64_t    ling33_dtype_nbytes(uint32_t dtype, uint32_t ndim, const uint64_t shape[4]);
const char *ling33_dtype_name(uint32_t dtype);

void ling33_estimate_memory_budget(ling33_memory_budget *out,
                                   uint32_t              max_ctx,
                                   uint32_t              kv_slots,
                                   uint32_t              slots_per_layer,
                                   ling33_expert_format  expert_fmt,
                                   bool                  disk_embed,
                                   bool                  enable_dspark,
                                   uint64_t              dspark_bytes_override,
                                   uint64_t              target_gtt_bytes);

/* ---- LING33PACK Container API ---- */

bool ling33_pack_open(ling33_pack_file *pack,
                      const char       *path,
                      bool              do_mmap,
                      bool              open_direct,
                      char             *error,
                      size_t            error_size);

void ling33_pack_close(ling33_pack_file *pack);

const ling33_pack_tensor *ling33_pack_find(const ling33_pack_file *pack, const char *name);

/* Fail-closed verification of a static.ling33 container (exact 2,092 tensors, dtypes, shapes). */
bool ling33_validate_static_pack(const ling33_pack_file *pack,
                                 char                   *error,
                                 size_t                  error_size);

/* Fail-closed verification of an experts/layer-NNN.ling33 container. */
bool ling33_validate_expert_layer_pack(const ling33_pack_file *pack,
                                       uint32_t                expected_layer,
                                       char                   *error,
                                       size_t                  error_size);

#ifdef __cplusplus
}
#endif

#endif

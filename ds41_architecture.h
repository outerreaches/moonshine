#ifndef DS41_ARCHITECTURE_H
#define DS41_ARCHITECTURE_H

#include "nc5f_gguf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * DeepSeek-V4.1-Flash-1214 (native MXFP4 routed experts + Q8_0/BF16/F32 static spine
 * + Q8_0 Engram shard 2).
 * Audited directly against native-1214 GGUF Shard 1 (1,044 tensors, 299,046,175,168 B)
 * and Shard 2 (2 Engram tables, 208,902,215,200 B).
 */
#define DS41_VARIANT_NAME              "DeepSeek-V4.1-Flash-1214"
#define DS41_FINGERPRINT_PREFIX        "moonshine-ds41"
#define DS41_DEFAULT_SLOTS             224u

#define DS41_LAYER_COUNT                40u
#define DS41_HIDDEN_SIZE              5120u
#define DS41_VOCAB_SIZE             129280u
#define DS41_MAX_CONTEXT           1048576u

/* 4-stream lagged Sinkhorn HyperConnections. */
#define DS41_HC_MULT                     4u
#define DS41_HC_DIM                  20480u /* 4 * 5120 */
#define DS41_HC_MIX_DIM                 24u /* (2 + 4) * 4 */
#define DS41_HC_SINKHORN_ITERS          20u
#define DS41_HC_EPS                   1e-6f
#define DS41_RMS_NORM_EPS            1e-20f

/* CSA2 + SWA + Two-level Hierarchical Lightning Indexer. */
#define DS41_ATTN_Q_HEADS               64u
#define DS41_ATTN_KV_HEADS               1u
#define DS41_ATTN_HEAD_DIM             512u
#define DS41_ATTN_Q_DIM              32768u /* 64 * 512 */
#define DS41_ATTN_ROPE_DIM              64u
#define DS41_ATTN_NOPE_DIM             448u /* 512 - 64 */
#define DS41_ATTN_Q_LORA_RANK         1280u
#define DS41_ATTN_O_GROUPS               8u
#define DS41_ATTN_O_LORA_RANK         1024u
#define DS41_ATTN_O_GROUP_DIM         4096u /* (64 / 8) * 512 */
#define DS41_ATTN_O_PROJ_DIM          8192u /* 8 * 1024 */
#define DS41_ATTN_SWA_WINDOW           128u

#define DS41_ROPE_FREQ_BASE        10000.0f
#define DS41_COMPRESS_ROPE_BASE   160000.0f
#define DS41_ROPE_YARN_FACTOR         16.0f
#define DS41_ROPE_YARN_ORIG_CTX      65536u
#define DS41_ROPE_YARN_BETA_FAST      32.0f
#define DS41_ROPE_YARN_BETA_SLOW       1.0f

#define DS41_KV_SOURCE_COUNT             4u /* layers 2, 8, 14 (ratio 2), 20 (ratio 1) */
#define DS41_INDEX_SOURCE_COUNT          8u /* layers 2, 8, 14, 20, 24, 28, 32, 36 */
#define DS41_INDEX_HEADS                32u
#define DS41_INDEX_HEAD_DIM            128u
#define DS41_INDEX_Q_DIM              4096u /* 32 * 128 */
#define DS41_INDEX_TOP_K               512u
#define DS41_CANDIDATE_LAYER            20u
#define DS41_CANDIDATE_TOP_K_BLOCKS   2048u
#define DS41_CANDIDATE_BLOCK_SIZE        8u
#define DS41_YOCO_TAIL_FIRST            20u
#define DS41_YOCO_TAIL_CONE           2560u /* (40 - 20) * 128 */

/* Compressed KV cache row sizes (FP16 vs compact NVFP4 latent + MXFP4 indexer keys). */
#define DS41_NVFP4_ROW_BYTES           288u /* 512 / 64 * 36 B */
#define DS41_MXFP4_IK_BYTES             68u /* 128 / 32 * 17 B */
#define DS41_FP16_ROW_BYTES           1024u /* 512 * 2 B */
#define DS41_FP16_IK_BYTES             256u /* 128 * 2 B */

/* Clamped SwiGLU MoE (all 40 layers). */
#define DS41_ROUTED_EXPERTS_PER_LAYER  384u
#define DS41_EXPERTS_PER_TOKEN           6u
#define DS41_SHARED_EXPERTS_PER_LAYER    1u
#define DS41_MOE_INTERMEDIATE_SIZE    2304u
#define DS41_EXPERT_WEIGHTS_SCALE      1.5f
#define DS41_SWIGLU_CLAMP             10.0f
#define DS41_MXFP4_GROUP_SIZE           32u

/* Engram conditional memory (layers 1 and 14). */
#define DS41_ENGRAM_LAYER_COUNT          2u
#define DS41_ENGRAM_HEADS                8u
#define DS41_ENGRAM_MAX_NGRAM            4u
#define DS41_ENGRAM_COLS_PER_LAYER      24u /* (4 - 1) * 8 */
#define DS41_ENGRAM_KEY_LEN            256u
#define DS41_ENGRAM_FLAT_DIM          6144u /* 24 * 256 */
#define DS41_ENGRAM_WKV_OUT_DIM      25600u /* 5120 * (4 + 1) */
#define DS41_ENGRAM_ROW_BYTES          272u /* Q8_0: 256 / 32 * 34 */
#define DS41_ENGRAM_L1_ROWS      384006168u
#define DS41_ENGRAM_L14_ROWS     384016682u
#define DS41_ENGRAM_L1_BYTES  UINT64_C(104449677696)
#define DS41_ENGRAM_L14_BYTES UINT64_C(104452537504)

/*
 * Exact canonical per-expert byte sizes (de-interleaved 6-plane MXFP4 layout):
 *   gate/up/down each: 5120 x 2304 = 11,796,480 elems
 *     packed nibbles: 5,898,240 B = 360 * 16,384 B (exact)
 *     E8M0 scales:      368,640 B =  22 * 16,384 B + 8,192 B (exact 45 * 8 KiB)
 *   raw GGUF per-expert matrix slice = 6,266,880 B (interleaved 17 B / 32 elems)
 *   Total canonical expert slot      = 18,800,640 B (17.9296875 MiB, 0 padding)
 */
#define DS41_EXPERT_MAT_RAW_BYTES     UINT64_C(6266880)
#define DS41_EXPERT_MAT_PACKED_BYTES  UINT64_C(5898240)
#define DS41_EXPERT_MAT_SCALE_BYTES   UINT64_C(368640)
#define DS41_EXPERT_TOTAL_BYTES       UINT64_C(18800640)

#define DS41_EXPERT_GATE_PACKED_OFF   UINT64_C(0)
#define DS41_EXPERT_GATE_SCALE_OFF    UINT64_C(5898240)
#define DS41_EXPERT_UP_PACKED_OFF     UINT64_C(6266880)
#define DS41_EXPERT_UP_SCALE_OFF      UINT64_C(12165120)
#define DS41_EXPERT_DOWN_PACKED_OFF   UINT64_C(12533760)
#define DS41_EXPERT_DOWN_SCALE_OFF    UINT64_C(18432000)

/* Exact Shard 1 inventory counts (DeepSeek-V4.1-Flash-1214 native MXFP4+Q8_0). */
#define DS41_GLOBAL_TENSOR_COUNT           3u
#define DS41_ROUTED_TENSOR_COUNT         120u /* 40 layers * 3 */
#define DS41_STATIC_TENSOR_COUNT         924u
#define DS41_TOTAL_TENSOR_COUNT         1044u
#define DS41_STATIC_TENSOR_BYTES  UINT64_C(10268344768)
#define DS41_ROUTED_TENSOR_BYTES  UINT64_C(288777830400)
#define DS41_TOTAL_TENSOR_BYTES   UINT64_C(299046175168)

typedef struct {
    size_t   global_count;
    size_t   static_layer_count;
    size_t   routed_stack_count;
    uint64_t static_bytes;
    uint64_t routed_bytes;
    uint64_t total_bytes;
} ds41_architecture_report;

typedef struct {
    uint32_t gate_shard;
    uint32_t up_shard;
    uint32_t down_shard;
    int      gate_fd;
    int      gate_direct_fd;
    int      up_fd;
    int      up_direct_fd;
    int      down_fd;
    int      down_direct_fd;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t mat_bytes;
} ds41_expert_spans;

typedef struct {
    uint32_t pad_id;
    uint32_t layer_ids[DS41_ENGRAM_LAYER_COUNT];
    uint64_t multipliers[DS41_ENGRAM_LAYER_COUNT * DS41_ENGRAM_MAX_NGRAM];
    uint64_t primes[DS41_ENGRAM_LAYER_COUNT * DS41_ENGRAM_COLS_PER_LAYER];
    uint64_t offsets[DS41_ENGRAM_LAYER_COUNT * DS41_ENGRAM_COLS_PER_LAYER];
    int32_t  token_map[DS41_VOCAB_SIZE];
} ds41_engram_meta;

/* Layer topology queries (all O(1)). */
uint32_t ds41_layer_compress_ratio(uint32_t layer);  /* 0 (L0..1), 2 (L2..19), 1 (L20..39) */
int32_t  ds41_layer_kv_source(uint32_t layer);       /* -1, 2, 8, 14, or 20 */
int32_t  ds41_layer_kv_source_slot(uint32_t layer);  /* 0..3 for KV source, -1 otherwise */
bool     ds41_layer_is_kv_source(uint32_t layer);    /* true for {2, 8, 14, 20} */
bool     ds41_layer_has_comp_gate(uint32_t layer);   /* true for {2, 8, 14} */
bool     ds41_layer_is_index_source(uint32_t layer); /* true for {2, 8, 14, 20, 24, 28, 32, 36} */
int32_t  ds41_layer_topk_source(uint32_t layer);     /* -1 or last index source <= layer */
int32_t  ds41_layer_engram_index(uint32_t layer);    /* 0 for L1, 1 for L14, -1 otherwise */

bool ds41_architecture_validate_tensor(const nc5f_gguf_tensor *tensor);

bool ds41_architecture_validate(const nc5f_gguf_model    *model,
                                ds41_architecture_report *report,
                                char                     *error,
                                size_t                    error_size);

bool ds41_architecture_validate_engram_shard(const nc5f_gguf_model *engram_model,
                                             char                  *error,
                                             size_t                 error_size);

/* Parse deepseek41.engram.* KV metadata from Shard 1 or static-only GGUF file. */
bool ds41_load_engram_meta_from_gguf(const char       *gguf_path,
                                     ds41_engram_meta *out,
                                     char             *error,
                                     size_t            error_size);

bool ds41_resolve_expert_spans(const nc5f_gguf_model *model,
                               uint32_t               layer,
                               uint32_t               expert,
                               ds41_expert_spans     *spans,
                               char                  *error,
                               size_t                 error_size);

/*
 * De-interleave raw GGUF MXFP4 matrix (n_blocks * 17 B) into canonical OCP adjacent-pair
 * packed nibbles (n_blocks * 16 B) + E8M0 scales (n_blocks B) with -0.0 -> +0.0 canonicalization.
 */
void ds41_deinterleave_mxfp4_matrix(const uint8_t *gguf_mxfp4,
                                    uint64_t       n_blocks,
                                    uint8_t       *out_packed,
                                    uint8_t       *out_scales,
                                    uint64_t      *out_negzero_fixed);

#ifdef __cplusplus
}
#endif

#endif

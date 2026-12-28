#ifndef HY41_ARCHITECTURE_H
#define HY41_ARCHITECTURE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Tencent Hy4.1-flash (HYV4FlashForConditionalGeneration):
 *   - 42 layers, H=3072, V=120,832, max_ctx=1,048,576.
 *   - 4-stream Identity Hyper-Connections (iHC: comb = I, hc_mult=4,
 *     hc_magnitude=2.0, hc_eps=1e-6, rms_norm_eps=1e-5).
 *   - Hybrid Gated MLA + learnable sinks + elementwise linear_gate + post_proj_norm:
 *       * 12 Sparse DSA layers {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}:
 *         32 Q heads, rope_theta=1e7, coarse-only IndexPool (ratio=4, 16 heads x 128,
 *         group_topk=512 -> 2048 tokens).
 *       * 30 SWA-512 layers: 64 Q heads, window=512 ([511, 0]), rope_theta=1e4.
 *       * Shared MLA geometry: q_lora=1024, kv_lora=512, qk_nope=192, qk_rope=64
 *         (interleaved MRoPE sections [12, 10, 10]), v_head_dim=256.
 *   - Layer 0 dense FFN (13,824, unclamped) + Layers 1..41 LatentMoE:
 *       * 512 routed experts (top-16, sigmoid + bias, norm_topk_prob=true,
 *         routed_scaling_factor=3.998, latent=1536, inter=1536, swiglu_limit=10.0)
 *       * 1 shared expert at full H=3072 (inter=1536, unclamped)
 *       * Sandwich RMSNorm (post_fc2_norm / combine_output_norm).
 *   - 4-layer SSD Engram (0-based layers {1, 11, 21, 31}, 1-based {2, 12, 22, 32}):
 *       * 660,006,416 total rows x 96 dim (118.018 GiB BF16 or 62.697 GiB Q8_0).
 *       * Engram lookup & value RMSNorm use FLT_EPSILON (1.1920929e-07f).
 *   - Built-in DFly2.1 speculative drafter (5 layers, dense 9216, target_kv_layers
 *     {25, 29, 33, 37, 41}, block_size=8, mask_token_id=120009, fuse012 + logit_correction)
 *     and 27-layer SigLIP2 ViT (hidden=1152, inter=4304, merge=2, out=3072).
 *
 * Supports BOTH tencent/Hy4.1-flash-INT4 (2,213 tensors: symmetric group-128 INT4
 * routed experts = 71.35 GiB + block-128x128 FP8 attn/dfly + BF16 spine = 13.85 GiB,
 * 100% RAM-resident on 128 GiB Strix Halo & 192 GiB Gorgon once Engram is on SSD)
 * and tencent/Hy4.1-flash (1,968 BF16 tensors, packable as BF16 / FP8 / Q8_0 / INT4).
 */

#define HY41_VARIANT_INT4_NAME          "Hy4.1-flash-INT4"
#define HY41_VARIANT_BF16_NAME          "Hy4.1-flash"
#define HY41_FINGERPRINT_PREFIX         "moonshine-hy41"
#define HY41_BUNDLE_MANIFEST_MAGIC      "moonshine-hy41-bundle-v1"

#define HY41_LAYER_COUNT                42u
#define HY41_DENSE_LAYER_COUNT           1u
#define HY41_MOE_LAYER_COUNT            41u
#define HY41_HIDDEN_SIZE              3072u
#define HY41_VOCAB_SIZE             120832u
#define HY41_MAX_CONTEXT           1048576u

/* 4-stream Identity Hyper-Connections (iHC). */
#define HY41_HC_MULT                     4u
#define HY41_HC_DIM                  12288u /* 4 * 3072 */
#define HY41_HC_MIX_DIM                  8u /* 2 * 4 (pre[4], post[4]; comb = I) */
#define HY41_HC_MAGNITUDE             2.0f
#define HY41_HC_EPS                   1e-6f
#define HY41_RMS_NORM_EPS             1e-5f
#define HY41_ENGRAM_EPS       1.1920929e-7f /* FLT_EPSILON */
#define HY41_ENGRAM_BF16_EPS     0.0078125f /* 2^-7 (bf16 machine eps, SGLang eager) */

/* Hybrid Gated MLA + IndexPool. */
#define HY41_DSA_LAYER_COUNT            12u
#define HY41_SWA_LAYER_COUNT            30u
#define HY41_DSA_HEADS                  32u
#define HY41_SWA_HEADS                  64u
#define HY41_SWA_WINDOW                512u
#define HY41_DEFAULT_PREFILL_CHUNK     512u
#define HY41_MAX_PREFILL_CHUNK        1024u
#define HY41_SWA_RING_MIN_MARGIN        16u
#define HY41_Q_LORA_RANK              1024u
#define HY41_KV_LORA_RANK              512u
#define HY41_QK_NOPE_HEAD_DIM          192u
#define HY41_QK_ROPE_HEAD_DIM           64u
#define HY41_QK_HEAD_DIM               256u
#define HY41_V_HEAD_DIM                256u
#define HY41_KV_CACHE_DIM              576u /* kv_lora_rank + qk_rope_head_dim */
#define HY41_DSA_ROPE_THETA     10000000.0f
#define HY41_SWA_ROPE_THETA        10000.0f
#define HY41_MROPE_SEC_T                12u
#define HY41_MROPE_SEC_H                10u
#define HY41_MROPE_SEC_W                10u /* 12 + 10 + 10 = 32 = 64 / 2 */

#define HY41_INDEX_HEADS                16u
#define HY41_INDEX_HEAD_DIM            128u /* front 64 nope, back 64 interleaved RoPE */
#define HY41_INDEX_NOPE_DIM             64u
#define HY41_INDEX_ROPE_DIM             64u
#define HY41_INDEX_Q_DIM              2048u /* 16 * 128 */
#define HY41_INDEX_COMPRESS_RATIO        4u
#define HY41_INDEX_GROUP_TOPK          512u
#define HY41_INDEX_TOP_K              2048u /* 512 * 4 */

/* Dense L0 + LatentMoE L1..41. */
#define HY41_DENSE_INTERMEDIATE_SIZE 13824u
#define HY41_ROUTED_EXPERTS            512u
#define HY41_EXPERTS_PER_TOK            16u
#define HY41_SHARED_EXPERTS              1u
#define HY41_ROUTED_LATENT_SIZE       1536u
#define HY41_MOE_INTERMEDIATE_SIZE    1536u
#define HY41_MOE_GATE_UP_ROWS         3072u /* 2 * 1536 (first 1536 = gate, second 1536 = up) */
#define HY41_ROUTED_SCALING_FACTOR   3.998f
#define HY41_SWIGLU_LIMIT             10.0f

/* Compressed-tensors symmetric group-128 INT4 expert layout (native Hy4.1-flash-INT4). */
#define HY41_INT4_GROUP_SIZE           128u
#define HY41_INT4_PACK_FACTOR            8u /* 8 x 4-bit nibbles per uint32 */
#define HY41_INT4_PACKED_COLS          192u /* 1536 / 8 */
#define HY41_INT4_SCALE_COLS            12u /* 1536 / 128 */
#define HY41_FP8_BLOCK_SIZE            128u

#define HY41_INT4_EXPERT_GATE_UP_PACKED_BYTES UINT64_C(2359296)  /* 3072 * 192 * 4 */
#define HY41_INT4_EXPERT_GATE_UP_SCALE_BYTES  UINT64_C(73728)    /* 3072 * 12 * 2 */
#define HY41_INT4_EXPERT_DOWN_PACKED_BYTES    UINT64_C(1179648)  /* 1536 * 192 * 4 */
#define HY41_INT4_EXPERT_DOWN_SCALE_BYTES     UINT64_C(36864)    /* 1536 * 12 * 2 */
#define HY41_INT4_EXPERT_TOTAL_BYTES          UINT64_C(3649536)  /* 3.48046875 MiB */
#define HY41_INT4_LAYER_EXPERTS_BYTES         UINT64_C(1868562432) /* 512 * 3,649,536 */
#define HY41_INT4_ALL_EXPERTS_BYTES           UINT64_C(76611059712) /* 41 layers = 71.3496 GiB */

/* Symmetric group-128 INT8 expert layout (repacked from lossless BF16: 43.7 dB SQNR, 16-B aligned!). */
#define HY41_INT8_GROUP_SIZE                  128u
#define HY41_INT8_SCALE_COLS                   12u /* 1536 / 128 */
#define HY41_INT8_EXPERT_GATE_UP_BYTES        UINT64_C(4718592)      /* 3072 * 1536 * 1 = 4.5 MiB */
#define HY41_INT8_EXPERT_GATE_UP_SCALE_BYTES  UINT64_C(73728)        /* 3072 * 12 * 2   = 72 KiB */
#define HY41_INT8_EXPERT_DOWN_BYTES           UINT64_C(2359296)      /* 1536 * 1536 * 1 = 2.25 MiB */
#define HY41_INT8_EXPERT_DOWN_SCALE_BYTES     UINT64_C(36864)        /* 1536 * 12 * 2   = 36 KiB */
#define HY41_INT8_EXPERT_TOTAL_BYTES          UINT64_C(7188480)      /* 6.85546875 MiB */
#define HY41_INT8_LAYER_EXPERTS_BYTES         UINT64_C(3680501760)   /* 512 * 7,188,480 = 3.4277 GiB */
#define HY41_INT8_ALL_EXPERTS_BYTES           UINT64_C(150900572160) /* 41 layers = 140.537 GiB */

/* Lossless BF16 expert layout (native Hy4.1-flash; every tensor & expert is 4096-B aligned!). */
#define HY41_BF16_EXPERT_GATE_UP_BYTES        UINT64_C(9437184)      /* 3072 * 1536 * 2 = 9.0 MiB */
#define HY41_BF16_EXPERT_DOWN_BYTES           UINT64_C(4718592)      /* 1536 * 1536 * 2 = 4.5 MiB */
#define HY41_BF16_EXPERT_TOTAL_BYTES          UINT64_C(14155776)     /* 13.5 MiB */
#define HY41_BF16_LAYER_EXPERTS_BYTES         UINT64_C(7247757312)   /* 512 * 13.5 MiB = 6.75 GiB */
#define HY41_BF16_ALL_EXPERTS_BYTES           UINT64_C(297158049792) /* 41 layers = 276.75 GiB */

/* 4-layer SSD Engram (0-based {1, 11, 21, 31}; 1-based {2, 12, 22, 32}). */
#define HY41_ENGRAM_LAYER_COUNT          4u
#define HY41_ENGRAM_MAX_NGRAM            3u
#define HY41_ENGRAM_HEADS_PER_NGRAM      8u
#define HY41_ENGRAM_COLS_PER_LAYER      16u /* (3 - 1) * 8 */
#define HY41_ENGRAM_HEAD_DIM            96u
#define HY41_ENGRAM_FLAT_DIM          1536u /* 16 * 96 */
#define HY41_ENGRAM_KV_OUT_DIM       15360u /* (4 + 1) * 3072 */
#define HY41_ENGRAM_PAD_ID          120002u
#define HY41_ENGRAM_SEED                 0u
#define HY41_ENGRAM_SEED_STRIDE      10007u
#define HY41_ENGRAM_BF16_ROW_BYTES     192u /* 96 * 2 B */
#define HY41_ENGRAM_Q8_0_ROW_BYTES     102u /* (96 / 32) * 34 B */

#define HY41_ENGRAM_L1_ROWS      UINT64_C(164994380)
#define HY41_ENGRAM_L11_ROWS     UINT64_C(164999008)
#define HY41_ENGRAM_L21_ROWS     UINT64_C(165004086)
#define HY41_ENGRAM_L31_ROWS     UINT64_C(165008942)
#define HY41_ENGRAM_TOTAL_ROWS   UINT64_C(660006416)
#define HY41_ENGRAM_TOTAL_BF16_BYTES UINT64_C(126721231872) /* 118.0183 GiB */
#define HY41_ENGRAM_TOTAL_Q8_0_BYTES UINT64_C(67320654432)  /* 62.6972 GiB */

/* Built-in DFly2.1 speculative drafter. */
#define HY41_DFLY_LAYER_COUNT            5u
#define HY41_DFLY_HEADS                 32u
#define HY41_DFLY_INTERMEDIATE_SIZE   9216u
#define HY41_DFLY_BLOCK_SIZE             8u
#define HY41_DFLY_MASK_TOKEN_ID     120009u
#define HY41_DFLY_LC_RANK              128u
#define HY41_DFLY_LC_INTERMEDIATE     3072u
#define HY41_DFLY_LC_NUM_SLOTS           7u
#define HY41_DFLY_CONF_DIM            3200u /* 3072 + 128 */

/* Vision encoder (SigLIP2-style 27-layer ViT). */
#define HY41_VIT_LAYER_COUNT            27u
#define HY41_VIT_HIDDEN_SIZE          1152u
#define HY41_VIT_INTERMEDIATE_SIZE    4304u
#define HY41_VIT_HEADS                  16u
#define HY41_VIT_PATCH_SIZE             16u
#define HY41_VIT_SPATIAL_MERGE           2u
#define HY41_VIT_OUT_HIDDEN_SIZE      3072u
#define HY41_TOKEN_IMAGE_START      120118u
#define HY41_TOKEN_IMAGE_END        120119u
#define HY41_TOKEN_IMAGE_PAD        120120u
#define HY41_TOKEN_IMAGE_NEWLINE    120121u
#define HY41_TOKEN_VIDEO_START      120122u
#define HY41_TOKEN_VIDEO_END        120123u
#define HY41_TOKEN_VIDEO_PAD        120124u

/* Exact Hugging Face SafeTensors checkpoint tensor counts. */
#define HY41_HF_INT4_TENSOR_COUNT     2213u
#define HY41_HF_BF16_TENSOR_COUNT     1968u
#define HY41_HF_DFLY_INT4_TENSORS      131u
#define HY41_HF_DFLY_BF16_TENSORS       91u
#define HY41_HF_VIT_TENSORS            441u

/* ---------------- HY41PACK binary container format ---------------- */

#define HY41_PACK_MAGIC              "HY41PACK"
#define HY41_PACK_VERSION            1u
#define HY41_PACK_ALIGN              4096u
#define HY41_PACK_NAME_MAX           96u

typedef enum {
    HY41_PACK_ROLE_STATIC  = 0u,
    HY41_PACK_ROLE_EXPERTS = 1u,
    HY41_PACK_ROLE_ENGRAM  = 2u,
    HY41_PACK_ROLE_DFLY    = 3u,
    HY41_PACK_ROLE_VISION  = 4u
} hy41_pack_role;

typedef enum {
    HY41_DTYPE_F32     = 0u,
    HY41_DTYPE_BF16    = 1u,
    HY41_DTYPE_F16     = 2u,
    HY41_DTYPE_F8_E4M3 = 3u,
    HY41_DTYPE_I32     = 4u,
    HY41_DTYPE_I64     = 5u,
    HY41_DTYPE_Q8_0    = 6u,
    HY41_DTYPE_U8      = 7u,
    HY41_DTYPE_I8      = 8u
} hy41_dtype;

enum {
    HY41_PACK_FLAG_INT4_EXPERTS = 1u << 0,
    HY41_PACK_FLAG_FP8_ATTN     = 1u << 1,
    HY41_PACK_FLAG_ENGRAM_Q8_0  = 1u << 2,
    HY41_PACK_FLAG_FP8_EXPERTS  = 1u << 3,
    HY41_PACK_FLAG_Q8_EXPERTS   = 1u << 4,
    HY41_PACK_FLAG_INT8_EXPERTS = 1u << 5
};

typedef enum {
    HY41_VARIANT_INT4_NATIVE = 0u, /* native Hy4.1-flash-INT4 (INT4 MoE + FP8 attn/dfly) */
    HY41_VARIANT_BF16_NATIVE = 1u, /* lossless BF16 */
    HY41_VARIANT_FP8_PACKED  = 2u, /* BF16 repacked with FP8 block-128 experts + attn */
    HY41_VARIANT_Q8_PACKED   = 3u, /* BF16 repacked with Q8_0 experts */
    HY41_VARIANT_INT8_G128   = 4u  /* BF16 static/dfly + symmetric group-128 INT8 experts (140.54 GiB) */
} hy41_variant;

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t role;
    uint32_t tensor_count;
    uint32_t flags;
    uint64_t data_offset;
    uint64_t total_bytes;
    uint8_t  reserved[24];
} hy41_pack_header;

typedef struct {
    char     name[HY41_PACK_NAME_MAX];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
    uint64_t reserved;
} hy41_pack_tensor;

typedef struct {
    int               fd;
    int               direct_fd;
    void             *map_base;
    size_t            map_size;
    hy41_pack_header  header;
    hy41_pack_tensor *tensors; /* heap copy of directory (always available even without mmap) */
} hy41_pack_file;

typedef struct {
    uint32_t pad_id;
    uint32_t compressed_pad_id;
    uint32_t compressed_vocab_size;
    uint32_t layer_ids_0based[HY41_ENGRAM_LAYER_COUNT];
    uint32_t layer_ids_1based[HY41_ENGRAM_LAYER_COUNT];
    uint64_t multipliers[HY41_ENGRAM_LAYER_COUNT][HY41_ENGRAM_MAX_NGRAM];
    uint64_t primes[HY41_ENGRAM_LAYER_COUNT][HY41_ENGRAM_COLS_PER_LAYER];
    uint64_t offsets[HY41_ENGRAM_LAYER_COUNT][HY41_ENGRAM_COLS_PER_LAYER];
    uint64_t layer_rows[HY41_ENGRAM_LAYER_COUNT];
    int32_t  token_map[HY41_VOCAB_SIZE];
} hy41_engram_meta;

typedef struct {
    uint64_t static_bytes;
    uint64_t experts_bytes;
    uint64_t dfly_bytes;
    uint64_t vision_bytes;
    uint64_t engram_ssd_bytes;
    uint64_t kv_cache_bytes;
    uint64_t indexpool_cache_bytes;
    uint64_t swa_cache_bytes;
    uint64_t scratch_overhead_bytes;
    uint64_t total_ram_bytes;
    bool     fits_target_ram;
} hy41_memory_budget;

/* ---- O(1) Layer Topology Queries ---- */

bool     hy41_layer_is_swa(uint32_t layer);
bool     hy41_layer_is_dsa(uint32_t layer);
bool     hy41_layer_is_dense(uint32_t layer);
uint32_t hy41_layer_num_heads(uint32_t layer);          /* 32 for DSA, 64 for SWA */
float    hy41_layer_rope_theta(uint32_t layer);         /* 1e7 for DSA, 1e4 for SWA */
int32_t  hy41_layer_dsa_slot(uint32_t layer);           /* 0..11 for DSA, -1 for SWA */
int32_t  hy41_layer_swa_slot(uint32_t layer);           /* 0..29 for SWA, -1 for DSA */
int32_t  hy41_layer_engram_slot(uint32_t layer);        /* 0..3 for {1,11,21,31}, -1 else */
int32_t  hy41_dfly_target_kv_layer(uint32_t dfly_layer);/* {25,29,33,37,41} for 0..4, -1 else */
bool     hy41_token_is_engram_dead(uint32_t token_id);  /* pad / image_pad / video_pad / OOV */
/* Normalize a requested prefill chunk size identically for worker allocation and memory estimation:
 * returns HY41_DEFAULT_PREFILL_CHUNK (512) when 0 or > HY41_MAX_PREFILL_CHUNK (1024), else raw. */
uint32_t hy41_normalize_prefill_chunk(uint32_t max_chunk_tokens);

/* The attention output and IndexPool scores are live at disjoint points on
 * the same stream. Even a one-token chunk needs one full row of scores. */
static inline size_t hy41_attn_workspace_floats(uint32_t chunk, uint32_t max_groups)
{
    const size_t latent = (size_t)chunk * HY41_SWA_HEADS * HY41_KV_LORA_RANK;
    return latent > max_groups ? latent : max_groups;
}

/* Minimum safe SWA ring buffer capacity (rows per SWA layer per slot) so writing a chunk of
 * `hy41_normalize_prefill_chunk(max_chunk_tokens)` tokens never overwrites rows still needed by
 * the first query in that chunk: max(HY41_SWA_WINDOW + 16, (HY41_SWA_WINDOW - 1) + max(chunk, 8)). */
uint32_t hy41_swa_ring_capacity(uint32_t max_chunk_tokens);

/* Exact byte size of a tensor payload for a given hy41_dtype + shape. Returns 0 on error. */
uint64_t    hy41_dtype_nbytes(uint32_t dtype, uint32_t ndim, const uint64_t shape[4]);
const char *hy41_dtype_name(uint32_t dtype);

/* ---- Engram Metadata & Exact Hash Engine ---- */

/* Populate the pinned primes, offsets, layer IDs, and layer_rows into `meta`.
 * Sets identity token_map and default multipliers until loaded from checkpoint/manifest. */
void hy41_engram_meta_init_defaults(hy41_engram_meta *meta);

/* Compute exact Hy4.1-flash Engram row IDs matching FlashEngramHasher.forward:
 *   - `tokens[T]`: input token IDs for this batch
 *   - `positions[T]`: 0-based logical token positions (or NULL to use pos0 + t)
 *   - `prev_tokens[2]`: [t-2, t-1] oldest-first token history before batch start
 *                       (used when t < 2 and position >= shift); may be NULL if pos0 == 0
 *   - `out_row_ids`: [T, 4, 16] int64 row indices into each layer's embedding table,
 *                    or -1 for dead tokens (pad, image_pad, video_pad, OOV).
 *   - `out_next_prev_opt`: optional [2] output updated oldest-first history after batch. */
void hy41_engram_hash_batch(const hy41_engram_meta *meta,
                            const uint32_t         *tokens,
                            const uint32_t         *positions_opt,
                            uint32_t                pos0,
                            uint32_t                T,
                            const uint32_t          prev_tokens_opt[2],
                            int64_t                *out_row_ids,
                            uint32_t                out_next_prev_opt[2]);

/* ---- HY41PACK Container API ---- */

/* Open a HY41PACK file. If `do_mmap` is true, maps the full file read-only.
 * If `open_direct` is true, also opens an O_DIRECT fd (useful for engram.hy41). */
bool hy41_pack_open(hy41_pack_file *pack,
                    const char     *path,
                    bool            do_mmap,
                    bool            open_direct,
                    char           *error,
                    size_t          error_size);

void hy41_pack_close(hy41_pack_file *pack);

const hy41_pack_tensor *hy41_pack_find(const hy41_pack_file *pack, const char *name);

/* Fail-closed contract validators for each pack role. */
bool hy41_pack_validate_static(const hy41_pack_file *pack,
                               bool                  expect_fp8_attn,
                               char                 *error,
                               size_t                error_size);

bool hy41_pack_validate_experts(const hy41_pack_file *pack,
                                hy41_variant          variant,
                                char                 *error,
                                size_t                error_size);

bool hy41_pack_validate_engram(const hy41_pack_file *pack,
                               bool                  expect_q8_0,
                               char                 *error,
                               size_t                error_size);

bool hy41_pack_validate_dfly(const hy41_pack_file *pack,
                             bool                  expect_quantized,
                             char                 *error,
                             size_t                error_size);

bool hy41_pack_validate_vision(const hy41_pack_file *pack,
                               char                 *error,
                               size_t                error_size);

/* Count worker device and mapped scratch requests for a given variant, context, chunk size,
 * assuming streamed BF16 when applicable (includes 16 mapped staging slots),
 * excluding weights, KV, allocator overhead and cold-load bounce buffers.
 * with_dfly includes DFly scratch. A zero chunk uses HY41_DEFAULT_PREFILL_CHUNK. */
uint64_t hy41_estimate_scratch_bytes(hy41_variant variant,
                                     uint32_t     max_context,
                                     uint32_t     max_chunk_tokens,
                                     bool         with_dfly);

/* Compute exact memory footprint for deployment planning (128 GiB / 192 GiB boxes).
 * `max_chunk_tokens == 0` uses HY41_DEFAULT_PREFILL_CHUNK (512). */
bool hy41_estimate_memory_budget(hy41_variant        variant,
                                 bool                engram_q8_0,
                                 uint32_t            max_context,
                                 uint32_t            n_slots,
                                 uint32_t            max_chunk_tokens,
                                 bool                with_dfly,
                                 bool                with_vision_resident,
                                 uint64_t            target_ram_bytes,
                                 hy41_memory_budget *out);

#ifdef __cplusplus
}
#endif

#endif

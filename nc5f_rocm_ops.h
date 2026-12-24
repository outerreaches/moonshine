#ifndef NC5F_ROCM_OPS_H
#define NC5F_ROCM_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ROCm/HIP kernels specific to Mistral 5 Flash (NemoChonk-Flash-422B-A24B) on gfx1151.
 * Standard BF16/Q8 GEMV/GEMM reuse k3_rocm_ops.h unmodified.
 * Standard MXFP4 GEMM/WMMA reuse ergo_rocm_ops.h unmodified.
 *
 * Hyper-Connections layout: `streams` is F32 [3, 5632] (3 contiguous rows of hidden_size).
 */

/* Initialize 3 F32 HC streams from one BF16 embedding row: streams[s][d] = embd[token_id][d]. */
bool nc5f_rocm_embed_init_hc(float          *streams_f32,
                             const uint16_t *token_embd_bf16,
                             uint32_t        token_id,
                             uint32_t        hidden_size,
                             void           *stream);

/* Compute sum[d] = sum_s w[s]*streams[s][d], then RMSNorm(sum, norm_w, eps=1e-5) -> BF16 & optional F32. */
bool nc5f_rocm_hc_read_rmsnorm(uint16_t    *out_bf16,
                               float       *out_f32_opt,
                               const float *streams_f32,
                               const float *hc_read_f32,
                               const float *norm_w_f32,
                               uint32_t     hidden_size,
                               float        eps,
                               void        *stream);

/* In-place HC update: new[so][d] = sum_si mix[so*3 + si] * old[si][d] + write[so] * update_bf16[d]. */
bool nc5f_rocm_hc_write_bf16(float          *streams_f32,
                             const float    *hc_mix_f32,
                             const float    *hc_write_f32,
                             const uint16_t *update_bf16,
                             uint32_t        hidden_size,
                             void           *stream);

/* In-place soft-clamped ReLU^2: x = relu(16 * tanh(x / 16))^2 on BF16 vector. */
bool nc5f_rocm_relu2_clamp16_bf16(uint16_t *data_bf16,
                                  uint32_t  count,
                                  float     limit,
                                  void     *stream);

/* In-place F32 RMSNorm -> BF16 (used for ffn_routed_norm over d_lat=1536). */
bool nc5f_rocm_rmsnorm_f32_to_bf16(uint16_t    *out_bf16,
                                   const float *x_f32,
                                   const float *weight_f32,
                                   uint32_t     dim,
                                   float        eps,
                                   void        *stream);

/* Elementwise out_bf16[i] = a_bf16[i] + b_bf16[i]. */
bool nc5f_rocm_add_bf16(uint16_t       *out_bf16,
                        const uint16_t *a_bf16,
                        const uint16_t *b_bf16,
                        uint32_t        count,
                        void           *stream);

/* F32 weight matrix [rows, cols] x BF16 input [cols] -> F32 output [rows] (router & indexer.proj). */
bool nc5f_rocm_f32_gemv_bf16_in(float          *out_f32,
                                const float    *weights_f32,
                                const uint16_t *input_bf16,
                                uint32_t        rows,
                                uint32_t        cols,
                                void           *stream);

/*
 * Exact Flash top-10 router:
 *   selection = logits + exp_probs_b   (router_bias_space = "logit")
 *   top-10 chosen by selection
 *   weights = sigmoid(logits[top10])   (unbiased!)
 *   weights = weights * (scale / sum(weights))
 * Writes top-10 IDs (uint16_t[10]) and F32 weights (float[10]) directly to mapped/device output.
 */
bool nc5f_rocm_router_top10_f32(uint16_t    *out_ids,
                                float       *out_weights,
                                const float *logits_f32,
                                const float *exp_probs_b_f32,
                                uint32_t     n_experts,
                                uint32_t     top_k,
                                float        weight_scale,
                                void        *stream);

/*
 * Fast gfx1151 OCP MXFP4 GEMV with optional fused soft-clamped ReLU^2 (limit=16.0).
 * Matches Moonshine ergo_rocm_mxfp4_gemv_bf16_opt layout (adjacent low/high nibbles, E8M0 scales).
 */
bool nc5f_rocm_mxfp4_gemv_bf16(uint16_t       *out_bf16,
                               const uint8_t  *packed,
                               const uint8_t  *scales,
                               const uint16_t *input_bf16,
                               uint32_t        rows,
                               uint32_t        cols,
                               bool            fuse_relu2_clamp16,
                               void           *stream);

/*
 * Weighted accumulate MXFP4 GEMV into F32 accumulator:
 *   accum_f32[r] += weight * dot(W_mxfp4[r], input_bf16)
 * Used for routed expert down_exps (rows=1536, cols=7168).
 */
bool nc5f_rocm_mxfp4_gemv_accum_f32(float          *accum_f32,
                                    const uint8_t  *packed,
                                    const uint8_t  *scales,
                                    const uint16_t *input_bf16,
                                    uint32_t        rows,
                                    uint32_t        cols,
                                    float           weight,
                                    void           *stream);

/*
 * Unpack raw GGUF MXFP4 (interleaved 17B/32-elem, split-half nibbles) into canonical
 * OCP 4-plane slot [UP_PACKED, UP_SCALE, DOWN_PACKED, DOWN_SCALE] on GPU (for layers
 * without .mzg2 sidecars yet).
 */
bool nc5f_rocm_gguf_mxfp4_unpack_ocp(uint8_t       *dst_slot,
                                     const uint8_t *raw_up_gguf,
                                     const uint8_t *raw_down_gguf,
                                     void          *stream);

/*
 * GDP fused causal Conv1d (K=4) + SiLU over 28,160 channels.
 * conv_state is F32 [3, 28160] (rows 0,1,2 = t-3, t-2, t-1).
 * conv_w is F32 [28160, 4] (GGUF shape ne0=4, ne1=28160: 4 contiguous taps per channel).
 * Reads q_bf16[5120], k_bf16[15360], v_bf16[7680], updates conv_state in place, writes conv_out_f32[28160].
 */
bool nc5f_rocm_gdp_conv1d_silu_f32(float          *conv_out_f32,
                                   float          *conv_state_f32,
                                   const uint16_t *q_bf16,
                                   const uint16_t *k_bf16,
                                   const uint16_t *v_bf16,
                                   const float    *conv_w_f32,
                                   void           *stream);

/*
 * GDP fused r=3 Householder Delta-Net step + SiLU gate + per-head RMSNorm + ssm_norm -> BF16[2560].
 * state_f32 has shape [40, 64, 128] (head h, v_col 0..63, d_row 0..127 contiguous).
 */
bool nc5f_rocm_gdp_delta_step_bf16(uint16_t       *out_bf16,
                                   float          *state_f32,
                                   const float    *conv_out_f32,
                                   const uint16_t *alpha_bf16,
                                   const uint16_t *beta_bf16,
                                   const uint16_t *gate_bf16,
                                   const float    *ssm_a_f32,
                                   const float    *ssm_dt_bias_f32,
                                   const float    *ssm_norm_f32,
                                   float           decay_min,
                                   float           rms_eps,
                                   void           *stream);

/* Standard LayerNorm with weight + bias (eps=1e-6) for DSA indexer q_norm and k_norm. */
bool nc5f_rocm_layernorm_bf16_to_bf16(uint16_t       *out_bf16,
                                      const uint16_t *x_bf16,
                                      const float    *weight_f32,
                                      const float    *bias_f32,
                                      uint32_t        dim,
                                      float           eps,
                                      void           *stream);

/* Append BF16 K[256], V[256], and LayerNorm'd indexer K[128] at slot `pos` in DSA caches. */
bool nc5f_rocm_dsa_kv_append_paged(uint16_t       *k_cache_bf16,
                                   uint16_t       *v_cache_bf16,
                                   uint16_t       *idx_k_cache_bf16,
                                   const uint16_t *k_bf16,
                                   const uint16_t *v_bf16,
                                   const uint16_t *idx_k_raw_bf16,
                                   const float    *idx_k_norm_w_f32,
                                   const float    *idx_k_norm_b_f32,
                                   uint32_t        pos,
                                   float           ln_eps,
                                   const int32_t  *block_table_or_null,
                                   void           *stream);

bool nc5f_rocm_dsa_kv_append(uint16_t       *k_cache_bf16,
                             uint16_t       *v_cache_bf16,
                             uint16_t       *idx_k_cache_bf16,
                             const uint16_t *k_bf16,
                             const uint16_t *v_bf16,
                             const uint16_t *idx_k_raw_bf16,
                             const float    *idx_k_norm_w_f32,
                             const float    *idx_k_norm_b_f32,
                             uint32_t        pos,
                             float           ln_eps,
                             void           *stream);

/*
 * DSA Lightning Indexer score computation (4/8 heads x 128 dim, ReLU(q . k) weighted by proj/sqrt(H*128))
 * followed by exact 4-pass 8-bit radix top-K selection (top_k=2048) when n_kv > top_k.
 */
bool nc5f_rocm_dsa_indexer_top_k_paged(int32_t        *out_indices,
                                       float          *scratch_scores_f32,
                                       const uint16_t *q_idx_bf16,
                                       const uint16_t *k_idx_cache_bf16,
                                       const float    *w_idx_f32,
                                       uint32_t        n_kv,
                                       uint32_t        top_k,
                                       const int32_t  *block_table_or_null,
                                       void           *stream);

bool nc5f_rocm_dsa_indexer_top_k(int32_t        *out_indices,
                                 float          *scratch_scores_f32,
                                 const uint16_t *q_idx_bf16,
                                 const uint16_t *k_idx_cache_bf16,
                                 const float    *w_idx_f32,
                                 uint32_t        n_kv,
                                 uint32_t        top_k,
                                 void           *stream);

/*
 * Batched DSA Lightning Indexer + parallel radix top-K across T tokens [pos0 .. pos0+T-1].
 * Reads k_idx_cache ONCE per tile (up to 16 tokens on Nano / 8 on Flash) and runs top-K
 * in parallel across all CUs. Tokens with (pos0 + t + 1) <= top_k are skipped (dense path).
 */
bool nc5f_rocm_dsa_indexer_top_k_batch_paged(int32_t        *out_indices_TxTopK,
                                             float          *scratch_scores_BxCtx,
                                             uint32_t        score_stride,
                                             uint32_t        score_batch_cap,
                                             const uint16_t *q_idx_TxHx128,
                                             const uint16_t *k_idx_cache_bf16,
                                             const float    *w_idx_TxH,
                                             uint32_t        pos0,
                                             uint32_t        T,
                                             uint32_t        top_k,
                                             const int32_t  *block_table_or_null,
                                             void           *stream);

bool nc5f_rocm_dsa_indexer_top_k_batch(int32_t        *out_indices_TxTopK,
                                       float          *scratch_scores_BxCtx,
                                       uint32_t        score_stride,
                                       uint32_t        score_batch_cap,
                                       const uint16_t *q_idx_TxHx128,
                                       const uint16_t *k_idx_cache_bf16,
                                       const float    *w_idx_TxH,
                                       uint32_t        pos0,
                                       uint32_t        T,
                                       uint32_t        top_k,
                                       void           *stream);

/*
 * DSA NoPE MQA decode (16/32 Q heads, 1 KV head, D=256, scale=1/16).
 * If indices_or_null == NULL, attends densely over [0, n_kv).
 * Otherwise attends over `n_active` positions listed in indices_or_null[0..n_active-1].
 */
bool nc5f_rocm_dsa_mqa_decode_paged_bf16(uint16_t       *out_bf16,
                                         const uint16_t *q_bf16,
                                         const uint16_t *k_cache_bf16,
                                         const uint16_t *v_cache_bf16,
                                         const int32_t  *indices_or_null,
                                         uint32_t        n_active,
                                         const int32_t  *block_table_or_null,
                                         void           *stream);

bool nc5f_rocm_dsa_mqa_decode_bf16(uint16_t       *out_bf16,
                                   const uint16_t *q_bf16,
                                   const uint16_t *k_cache_bf16,
                                   const uint16_t *v_cache_bf16,
                                   const int32_t  *indices_or_null,
                                   uint32_t        n_active,
                                   void           *stream);

/*
 * 16-head-grouped Split-K DSA NoPE MQA decode for B=1..4 tokens (16x less KV DRAM traffic!).
 * splitk_scratch needs at least B * 8 * NC5F_DSA_Q_HEADS * 258 floats (~516 KiB Nano / ~1 MiB Flash).
 * indices_TxTopK_or_null may be NULL (dense), or point to [B, top_k] where per-token b uses
 * indices + b * top_k whenever (pos0 + b + 1) > top_k.
 */
bool nc5f_rocm_dsa_mqa_decode_batch_paged_bf16(uint16_t       *out_BxQdim,
                                               float          *splitk_scratch_f32,
                                               const uint16_t *q_BxQdim,
                                               const uint16_t *k_cache_bf16,
                                               const uint16_t *v_cache_bf16,
                                               const int32_t  *indices_BxTopK_or_null,
                                               uint32_t        pos0,
                                               uint32_t        B,
                                               uint32_t        top_k_limit,
                                               const int32_t  *block_table_or_null,
                                               void           *stream);

bool nc5f_rocm_dsa_mqa_decode_batch_bf16(uint16_t       *out_BxQdim,
                                         float          *splitk_scratch_f32,
                                         const uint16_t *q_BxQdim,
                                         const uint16_t *k_cache_bf16,
                                         const uint16_t *v_cache_bf16,
                                         const int32_t  *indices_BxTopK_or_null,
                                         uint32_t        pos0,
                                         uint32_t        B,
                                         uint32_t        top_k_limit,
                                         void           *stream);

/*
 * Multi-slot continuous batched DSA kernels (B = 1..4 independent sequences, each with its
 * own paged block_table and independent logical pos[b]). Bit-exact with B = 1 across mixed
 * short/long and dense/sparse contexts!
 */
#define NC5F_DSA_MULTISLOT_MAX_B 4u

typedef struct {
    const int32_t *block_table[NC5F_DSA_MULTISLOT_MAX_B]; /* per-seq device page table (or NULL) */
    uint32_t       pos[NC5F_DSA_MULTISLOT_MAX_B];         /* per-seq current logical token position */
    uint32_t       B;                                     /* 1..NC5F_DSA_MULTISLOT_MAX_B */
} nc5f_multislot_dsa_desc;

bool nc5f_rocm_dsa_kv_append_multislot(uint16_t                      *k_cache_bf16,
                                       uint16_t                      *v_cache_bf16,
                                       uint16_t                      *idx_k_cache_bf16,
                                       const uint16_t                *k_Bx256,
                                       const uint16_t                *v_Bx256,
                                       const uint16_t                *idx_k_raw_Bx128,
                                       const float                   *idx_k_norm_w_f32,
                                       const float                   *idx_k_norm_b_f32,
                                       float                          ln_eps,
                                       const nc5f_multislot_dsa_desc *desc,
                                       void                          *stream);

bool nc5f_rocm_dsa_indexer_top_k_multislot(int32_t                       *out_indices_BxTopK,
                                           float                         *scratch_scores_BxCtx,
                                           uint32_t                       score_stride,
                                           const uint16_t                *q_idx_BxHx128,
                                           const uint16_t                *k_idx_cache_bf16,
                                           const float                   *w_idx_BxH,
                                           uint32_t                       top_k,
                                           const nc5f_multislot_dsa_desc *desc,
                                           void                          *stream);

bool nc5f_rocm_dsa_mqa_decode_multislot_bf16(uint16_t                      *out_BxQdim,
                                             float                         *splitk_scratch_f32,
                                             const uint16_t                *q_BxQdim,
                                             const uint16_t                *k_cache_bf16,
                                             const uint16_t                *v_cache_bf16,
                                             const int32_t                 *indices_BxTopK_or_null,
                                             uint32_t                       top_k_limit,
                                             const nc5f_multislot_dsa_desc *desc,
                                             void                          *stream);

#ifdef __cplusplus
}
#endif

/* Append Q8_128 -> F32 GEMV (for --static-q8 lm_head) and GPU argmax. */
#ifdef __cplusplus
extern "C" {
#endif
bool nc5f_rocm_q8_128_gemv_f32(float          *out_f32,
                               const int8_t   *quantized,
                               const float    *scales,
                               const uint16_t *input_bf16,
                               uint32_t        rows,
                               uint32_t        cols,
                               void           *stream);

bool nc5f_rocm_argmax_f32(uint32_t    *out_index,
                          float       *out_value,
                          const float *logits_f32,
                          uint32_t     count,
                          void        *stream);
#ifdef __cplusplus
}
#endif


#ifdef __cplusplus
extern "C" {
#endif
bool nc5f_rocm_fast_q8_128_gemv_bf16(uint16_t *out_bf16, const int8_t *q8, const float *scales, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, void *stream);
bool nc5f_rocm_fast_q8_128_gemv_f32(float *out_f32, const int8_t *q8, const float *scales, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, void *stream);
bool nc5f_rocm_fast_bf16_gemv_bf16(uint16_t *out_bf16, const uint16_t *weights, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, void *stream);
bool nc5f_rocm_fast_bf16_gemv_f32(float *out_f32, const uint16_t *weights, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, void *stream);
bool nc5f_rocm_fast_mxfp4_gemv_bf16(uint16_t *out_bf16, const uint8_t *packed, const uint8_t *scales, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, bool fuse_relu2_clamp16, void *stream);
bool nc5f_rocm_fast_mxfp4_gemv_accum_f32(float *accum_f32, const uint8_t *packed, const uint8_t *scales, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, float weight, void *stream);
bool nc5f_rocm_q8_128_to_q4_32(uint8_t *out_packed, uint16_t *out_scales_bf16, const int8_t *q8, const float *q8_scales, uint32_t rows, uint32_t cols, void *stream);
bool nc5f_rocm_bf16_to_q4_32(uint8_t *out_packed, uint16_t *out_scales_bf16, const uint16_t *bf16, uint32_t rows, uint32_t cols, void *stream);
bool nc5f_rocm_fast_q4_32_gemv_f32(float *out_f32, const uint8_t *packed, const uint16_t *scales_bf16, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, void *stream);
#ifdef __cplusplus
}
#endif


#ifdef __cplusplus
extern "C" {
#endif
bool nc5f_rocm_fast_mxfp4_gemv_write_f32(float *dst_f32, const uint8_t *packed, const uint8_t *scales, const uint16_t *input_bf16, uint32_t rows, uint32_t cols, float weight, void *stream);
bool nc5f_rocm_sum10_rmsnorm_f32_to_bf16(uint16_t *out_bf16, const float *slots_10xD_f32, const float *weight_f32, uint32_t dim, uint32_t n_slots, float eps, void *stream);
bool nc5f_rocm_compact_top_logits(void        *out_cands_dev,
                                  uint32_t    *out_count_dev,
                                  const float *logits_f32,
                                  uint32_t     vocab_size,
                                  float        threshold,
                                  uint32_t     max_out,
                                  void        *stream);
#ifdef __cplusplus
}
#endif

#endif

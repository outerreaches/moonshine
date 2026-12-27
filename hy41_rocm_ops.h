#ifndef HY41_ROCM_OPS_H
#define HY41_ROCM_OPS_H

#include "hy41_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ROCm/HIP kernels for Tencent Hy4.1-flash on gfx1151 (RDNA 3.5) and generic HIP GPUs:
 *   - Compressed-tensors symmetric group-128 INT4 packed GEMV & WMMA prefill
 *     (I32 [out, K/8] + BF16 [out, K/128], LSB-first unsigned nibbles minus 8)
 *   - Block-128x128 FP8 E4M3FN + BF16 weight_scale GEMV & WMMA prefill
 *   - BF16 GEMV & WMMA prefill + exact F32 router / RMSNorm / argmax
 *   - 4-stream Identity Hyper-Connections (iHC: comb = I, magnitude = 2.0, eps = 1e-6)
 *   - Engram lookup RMSNorm (FLT_EPSILON) + signed-sqrt gate + additive per-HC scales
 *   - Interleaved GPT-J / MRoPE ([12, 10, 10]), gated IndexPool (ratio=4) & top-K
 *   - Gated MLA with learnable attention sinks (32-head Sparse DSA & 64-head SWA-512)
 *   - LatentMoE top-16 sigmoid+bias router (scale=3.998) + clamped SwiGLU (limit=10.0).
 */

/* ---- Basic Ops: RMSNorm, Elementwise Gate, Argmax ---- */

bool hy41_rocm_rmsnorm_f32(float          *out_f32,
                           const float    *x_f32,
                           const uint16_t *weight_bf16_opt,
                           uint32_t        rows,
                           uint32_t        dim,
                           float           eps,
                           void           *stream);

/* Elementwise gated attention output: out[i] = attn[i] * sigmoid(gate[i]). */
bool hy41_rocm_sigmoid_mul_f32(float       *out_f32,
                               const float *attn_f32,
                               const float *gate_f32,
                               uint64_t     count,
                               void        *stream);

/* Unclamped SwiGLU (for L0 dense FFN, shared experts, DFly2.1 dense FFN):
 * out[i] = silu(gate[i]) * up[i]. */
bool hy41_rocm_swiglu_f32(float       *out_f32,
                          const float *gate_f32,
                          const float *up_f32,
                          uint64_t     count,
                          void        *stream);

/* In-place vector addition: dst[i] += src[i]. */
bool hy41_rocm_add_inplace_f32(float       *dst_f32,
                               const float *src_f32,
                               uint64_t     count,
                               void        *stream);

/* Exact lower-ID tie-break greedy argmax over F32 logits[T, count]. */
bool hy41_rocm_argmax_batch_f32(uint32_t    *out_ids,
                                float       *out_vals,
                                const float *logits_TxV,
                                uint32_t     T,
                                uint32_t     count,
                                void        *stream);

/* ---- Quantized & BF16 Linear Kernels ---- */

/* BF16 [rows, cols] x F32 [T, cols] (+ optional BF16 bias[rows]) -> F32 [T, rows]. */
bool hy41_rocm_bf16_matmul_f32(float          *out_TxR,
                               const uint16_t *w_bf16,
                               const uint16_t *bias_bf16_opt,
                               const float    *in_TxC,
                               uint32_t        T,
                               uint32_t        rows,
                               uint32_t        cols,
                               bool            force_exact_f32,
                               void           *stream);

/* BF16 projection with temporary storage for T * cols BF16 values.
 * Scratch must be 16-byte aligned and must not alias the inputs or output. */
bool hy41_rocm_bf16_project_f32(float          *out,
                                const uint16_t *weight,
                                const float    *in,
                                uint32_t        T,
                                uint32_t        rows,
                                uint32_t        cols,
                                uint16_t       *scratch,
                                void           *stream);

/* Fused unclamped BF16 gate+up+SwiGLU:
 *   out[T, rows] = silu(in @ w_gate^T) * (in @ w_up^T).
 * On decode (T <= 4) reads `in` ONCE per warp; on prefill uses WMMA + scratch_up_opt. */
bool hy41_rocm_bf16_swiglu_matmul_f32(float          *out_TxR,
                                      float          *scratch_up_TxR,
                                      const uint16_t *w_gate_bf16,
                                      const uint16_t *w_up_bf16,
                                      const float    *in_TxC,
                                      uint32_t        T,
                                      uint32_t        rows,
                                      uint32_t        cols,
                                      void           *stream);

/* Block-128x128 FP8 E4M3FN [rows, cols] + BF16 weight_scale[ceil(rows/128), ceil(cols/128)]
 * x F32 [T, cols] -> F32 [T, rows]. Exact F32 GEMV for T <= 4, BF16 WMMA for T >= 5. */
bool hy41_rocm_fp8_block128_matmul_f32(float          *out_TxR,
                                       const uint8_t  *w_fp8_e4m3,
                                       const uint16_t *scale_bf16,
                                       const float    *in_TxC,
                                       uint32_t        T,
                                       uint32_t        rows,
                                       uint32_t        cols,
                                       void           *stream);

/* Returns true when hy41_rocm_fp8_block128_matmul_sigmoid_mul_f32 is supported on the current
 * GPU for the given (T, cols) dimensions (T >= 9, cols % 32 == 0, gfx11 WMMA available). */
bool hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(uint32_t T, uint32_t cols);

/* Fused in-place FP8 matmul + sigmoid gate multiply:
 *   inout_TxR[i] = inout_TxR[i] * sigmoid((in_TxC @ w_fp8^T)[i]).
 * Eliminates writing/reading the intermediate gate tensor during prefill (T >= 9). */
bool hy41_rocm_fp8_block128_matmul_sigmoid_mul_f32(float          *inout_TxR,
                                                   const uint8_t  *w_fp8_e4m3,
                                                   const uint16_t *scale_bf16,
                                                   const float    *in_TxC,
                                                   uint32_t        T,
                                                   uint32_t        rows,
                                                   uint32_t        cols,
                                                   void           *stream);

/* Compressed-tensors symmetric group-128 INT4:
 *   w_packed: uint32_t [rows, cols / 8] (8 LSB-first nibbles, signed = nibble - 8)
 *   w_scale:  uint16_t BF16 [rows, cols / 128]
 *   in:       F32 [T, cols] -> out: F32 [T, rows].
 * Requires cols % 128 == 0. Exact F32 GEMV for T <= 4, BF16 WMMA for T >= 5. */
bool hy41_rocm_int4_g128_matmul_f32(float          *out_TxR,
                                    const uint32_t *w_packed,
                                    const uint16_t *w_scale_bf16,
                                    const float    *in_TxC,
                                    uint32_t        T,
                                    uint32_t        rows,
                                    uint32_t        cols,
                                    void           *stream);

/* ---- 4-Stream Identity Hyper-Connections (iHC: comb = I) ---- */

/* Broadcast token embeddings [T, H] (from BF16 table) across 4 streams -> inpL[T, 4, H] F32. */
bool hy41_rocm_ihc_init_embed_f32(float          *inpL_Tx4xH,
                                  const uint16_t *embed_table_bf16,
                                  const uint32_t *token_ids_dev,
                                  uint32_t        T,
                                  uint32_t        hidden_size,
                                  void           *stream);

/* Compute iHC pre-reduce + post gates:
 *   flat_norm = rms_norm(inpL[t, 0..4H-1], rms_eps)
 *   mixes[8]  = hc_fn[8, 4H] @ flat_norm
 *   pre[i]    = sigmoid(mixes[i] * scale[0] + base[i]) + hc_eps
 *   post[i]   = hc_magnitude * sigmoid(mixes[4+i] * scale[1] + base[4+i]) + hc_eps
 *   cur[t, d] = sum_i pre[i] * inpL[t, i, d]
 * If `layer_norm_bf16_opt` != NULL, applies RMSNorm(cur, layer_norm, rms_eps) into `cur_TxH`. */
bool hy41_rocm_ihc_pre_f32(float          *cur_TxH,
                           float          *post_Tx4,
                           const float    *inpL_Tx4xH,
                           const float    *hc_fn_8x4H_f32,
                           const float    *hc_scale_2_f32,
                           const float    *hc_base_8_f32,
                           const uint16_t *layer_norm_bf16_opt,
                           uint32_t        T,
                           uint32_t        hidden_size,
                           float           rms_eps,
                           float           hc_magnitude,
                           float           hc_eps,
                           void           *stream);

/* Apply iHC post update (comb = I, safe for dst_Tx4xH == res_Tx4xH):
 *   dst[t, i, d] = res[t, i, d] + post[t, i] * block_out[t, d]. */
bool hy41_rocm_ihc_post_f32(float       *dst_Tx4xH,
                            const float *res_Tx4xH,
                            const float *block_out_TxH,
                            const float *post_Tx4,
                            uint32_t     T,
                            uint32_t     hidden_size,
                            void        *stream);

/* Final iHC head reduction + optional final RMSNorm:
 *   mixes[4] = hc_head_fn[4, 4H] @ rms_norm(inpL[t], rms_eps)
 *   pre[i]   = sigmoid(mixes[i] * hc_head_scale[0] + hc_head_base[i]) + hc_eps
 *   out[t]   = (final_norm_bf16_opt ? RMSNorm : id)(sum_i pre[i] * inpL[t, i]). */
bool hy41_rocm_ihc_head_f32(float          *out_TxH,
                            const float    *inpL_Tx4xH,
                            const float    *hc_head_fn_4x4H_f32,
                            const float    *hc_head_scale_1_f32,
                            const float    *hc_head_base_4_f32,
                            const uint16_t *final_norm_bf16_opt,
                            uint32_t        T,
                            uint32_t        hidden_size,
                            float           rms_eps,
                            float           hc_eps,
                            void           *stream);

/* ---- Engram Conditional Memory ---- */

/* Per-head RMSNorm (eps = FLT_EPSILON = 1.1920929e-7f) + lookup_gamma + valid mask:
 *   raw_rows: [T, 16, 96] BF16 (if is_q8_0=false) or [T, 16, 102 B] Q8_0 (if is_q8_0=true)
 *   valid:    [T, 16] uint8_t (1 = valid hash, 0 = dead/invalid)
 *   out:      [T, 1536] F32. */
bool hy41_rocm_engram_lookup_norm_f32(float          *out_Tx1536,
                                      const void     *raw_rows,
                                      const uint8_t  *valid_Tx16,
                                      const uint16_t *lookup_gamma_16x96_bf16,
                                      uint32_t        T,
                                      bool            is_q8_0,
                                      float           rms_eps,
                                      void           *stream);

/* Fused Engram signed-sqrt gating + additive per-HC scale residual update (in-place):
 *   inpL[T, 4, H] += token_valid[t] * rms(value[t], val_eps) * pre_gamma
 *                    * (sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)) + per_hc_scales[hc]). */
bool hy41_rocm_engram_combine_inplace_f32(float          *inpL_Tx4xH,
                                          const float    *kv_Tx5xH,
                                          const uint8_t  *token_valid_T,
                                          const uint16_t *norm_key_4xH_bf16,
                                          const uint16_t *norm_query_4xH_bf16,
                                          const uint16_t *unified_pre_gamma_H_bf16,
                                          const uint16_t *unified_per_hc_scales_4xH_bf16,
                                          uint32_t        T,
                                          uint32_t        hidden_size,
                                          float           kq_rms_eps,
                                          float           val_rms_eps,
                                          void           *stream);

/* ---- Interleaved RoPE / MRoPE, IndexPool, and Gated MLA ---- */

/* In-place interleaved GPT-J / MRoPE on trailing `rot_dim` dims (offset = head_dim - rot_dim)
 * of x[T, n_heads, head_dim] F32.
 *   - If `pos_xyz_dev` != NULL: [T, 3] int32 MRoPE positions with sections [12, 10, 10] interleaved.
 *   - Else if `pos_1d_dev` != NULL: [T] int32 1D positions.
 *   - Else: contiguous pos0 + t. */
bool hy41_rocm_rope_interleaved_inplace_f32(float         *x_TxHxD,
                                            const int32_t *pos_1d_dev,
                                            const int32_t *pos_xyz_dev,
                                            int32_t        pos0,
                                            uint32_t       T,
                                            uint32_t       n_heads,
                                            uint32_t       head_dim,
                                            uint32_t       rot_dim,
                                            float          rope_theta,
                                            void          *stream);

/* Gated 4-token IndexPool key pooling:
 *   normed_keys: [n_groups, 4, 128] F32 (output of token_key_projection -> token_key_norm)
 *   key_val_w, key_gate_w: [128, 128] F32
 *   intra_group_ape: [4, 128] F32
 *   key_norm: [128] F32
 *   first_pos_dev: [n_groups] int32 (first token position of each group)
 *   out_pooled_f16: [n_groups, 128] FP16 (normed + interleaved RoPE on trailing 64 dims). */
bool hy41_rocm_indexpool_pool_groups_f32(uint16_t      *out_pooled_f16,
                                         const float   *normed_keys_Gx4x128,
                                         const float   *key_val_w_f32,
                                         const float   *key_gate_w_f32,
                                         const float   *intra_group_ape_4x128_f32,
                                         const float   *key_norm_128_f32,
                                         const int32_t *first_pos_dev,
                                         uint32_t       n_groups,
                                         float          rms_eps,
                                         float          rope_theta,
                                         void          *stream);

/* Same as hy41_rocm_indexpool_pool_groups_f32 with optional [n_groups, 3] MRoPE positions. */
bool hy41_rocm_indexpool_pool_groups_mrope_f32(uint16_t      *out_pooled_f16,
                                               const float   *normed_keys_Gx4x128,
                                               const float   *key_val_w_f32,
                                               const float   *key_gate_w_f32,
                                               const float   *intra_group_ape_4x128_f32,
                                               const float   *key_norm_128_f32,
                                               const int32_t *first_pos_dev,
                                               const int32_t *first_pos_xyz_dev_opt,
                                               uint32_t       n_groups,
                                               float          rms_eps,
                                               float          rope_theta,
                                               void          *stream);

/* IndexPool ReLU lightning score + top-K group selection + expansion to token indices:
 *   iq: [T, 16, 128] F32 (already rotated on trailing 64 dims)
 *   head_weights: [T, 16] F32 (unscaled output of head_weight_projection; scaled internally
 *                             by 1/sqrt(128*16) = 1/sqrt(2048))
 *   pooled_k_f16: [total_groups, 128] FP16
 *   query_pos_dev: [T] int32 logical token positions
 *   out_topk_tokens: [T, topk_tokens] int32 (-1 padded; includes query's own group!).
 *   scratch_scores: [T, total_groups] F32 (caller-provided workspace, may be NULL if total_groups == 0). */
bool hy41_rocm_indexpool_select_f32(int32_t        *out_topk_tokens,
                                    float          *scratch_scores,
                                    const float    *iq_Tx16x128,
                                    const float    *head_weights_Tx16,
                                    const uint16_t *pooled_k_f16,
                                    const int32_t  *query_pos_dev,
                                    uint32_t        T,
                                    uint32_t        total_groups,
                                    uint32_t        topk_tokens,
                                    void           *stream);

/* Exact dense IndexPool fast-path fill when every query satisfies 0 <= qpos < topk_tokens
 * (i.e., pos0 + T <= HY41_INDEX_TOP_K = 2048): writes dst[t, i] = (i <= qpos) ? i : -1. */
bool hy41_rocm_indexpool_fill_dense_topk_i32(int32_t       *out_topk_tokens,
                                             const int32_t *query_pos_dev,
                                             uint32_t       T,
                                             uint32_t       topk_tokens,
                                             void          *stream);

/* Fused MLA KV cache write:
 *   kv_raw[T, 576] = [kv_cmpr_raw(512), k_pe_raw(64)]
 *   1) RMSNorm(kv_cmpr_raw, kv_a_norm_bf16, rms_eps) -> [0..511]
 *   2) Interleaved RoPE / MRoPE(k_pe_raw, rope_theta) -> [512..575]
 *   3) Convert to FP16 and write into kv_cache_f16[slot] (slot = is_ring ? pos % kv_cap : pos). */
bool hy41_rocm_mla_write_kv_f16(uint16_t       *kv_cache_f16,
                                const float    *kv_raw_Tx576,
                                const uint16_t *kv_a_norm_512_bf16,
                                const int32_t  *pos_1d_dev,
                                const int32_t  *pos_xyz_dev,
                                int32_t         pos0,
                                uint32_t        T,
                                uint32_t        kv_cap,
                                bool            is_ring,
                                float           rms_eps,
                                float           rope_theta,
                                void           *stream);

/* Absorbed Q projection:
 *   q_TxHx256: [T, n_heads, 256] (first 192 = q_nope, last 64 = rotated q_pe)
 *   kv_b_bf16: [n_heads, 448, 512] (first 192 rows per head = W_kc[192, 512])
 *   out_q_absorbed: [T, n_heads, 576] = [q_nope @ W_kc, q_pe]. */
bool hy41_rocm_mla_absorb_q_f32(float          *out_q_absorbed_TxHx576,
                                const float    *q_TxHx256,
                                const uint16_t *kv_b_bf16,
                                uint32_t        T,
                                uint32_t        n_heads,
                                void           *stream);

/* Unabsorbed V projection:
 *   attn_latent: [T, n_heads, 512]
 *   kv_b_bf16:   [n_heads, 448, 512] (rows 192..447 per head = W_vc[256, 512])
 *   out_v:       [T, n_heads, 256] = attn_latent @ W_vc^T. */
bool hy41_rocm_mla_unabsorb_v_f32(float          *out_v_TxHx256,
                                  const float    *attn_latent_TxHx512,
                                  const uint16_t *kv_b_bf16,
                                  uint32_t        T,
                                  uint32_t        n_heads,
                                  void           *stream);

/* Assemble completed 4-token IndexPool groups from carry_4x128 + normed_keys_Tx128:
 *   pos0: starting logical token position of this contiguous batch of T tokens.
 *   n_emit = ((pos0 + T) / 4) - (pos0 / 4).
 *   Writes out_groups[n_emit, 4, 128] and out_first_pos[n_emit], and updates carry_4x128
 *   with the 0..3 open tail tokens for the next step. */
bool hy41_rocm_indexpool_assemble_groups_f32(float       *out_groups_Gx4x128,
                                             int32_t     *out_first_pos_G,
                                             float       *carry_4x128,
                                             const float *normed_keys_Tx128,
                                             uint32_t     pos0,
                                             uint32_t     T,
                                             void        *stream);

/* Absorbed MLA attention with learnable attention sinks (exact F32 default):
 *   q_absorbed: [T, n_heads, 576] F32 (first 512 = q_nope @ wk_b, last 64 = q_pe)
 *   kv_cache_f16: [kv_cap, 576] FP16 (first 512 = kv_cmpr, last 64 = k_pe)
 *   sinks_f32: [n_heads] F32 (learnable_sink_param)
 *   query_pos_dev: [T] int32
 *   topk_tokens_opt: [T, topk_len] int32 for Sparse DSA, or NULL for SWA-512 ring buffer!
 *   swa_window: 0 for Sparse DSA, 512 for SWA-512 (indexed modulo kv_cap when ring=true).
 *   out_latent: [T, n_heads, 512] F32 (weighted sum of kv_cmpr, ready for wv_b projection!). */
bool hy41_rocm_mla_attn_latent_f32(float          *out_latent_TxHx512,
                                   const float    *q_absorbed_TxHx576,
                                   const uint16_t *kv_cache_f16,
                                   const float    *sinks_f32,
                                   const int32_t  *query_pos_dev,
                                   const int32_t  *topk_tokens_opt,
                                   uint32_t        T,
                                   uint32_t        n_heads,
                                   uint32_t        kv_cap,
                                   uint32_t        topk_len,
                                   uint32_t        swa_window,
                                   bool            swa_is_ring,
                                   float           kq_scale,
                                   void           *stream);

/* Extended absorbed MLA attention with opt-in FP16-WMMA FlashMLA prefill (`allow_fp16_wmma`):
 *   - allow_fp16_wmma == false: exact F32 attention (`split4` for T <= 4, `wave` for T >= 5).
 *   - allow_fp16_wmma == true:  dispatches FP16-WMMA FlashMLA when T >= 9, n_heads % 32 == 0,
 *     and gfx11 WMMA is available; falls back to exact F32 otherwise. */
bool hy41_rocm_mla_attn_latent_ex_f32(float          *out_latent_TxHx512,
                                      const float    *q_absorbed_TxHx576,
                                      const uint16_t *kv_cache_f16,
                                      const float    *sinks_f32,
                                      const int32_t  *query_pos_dev,
                                      const int32_t  *topk_tokens_opt,
                                      uint32_t        T,
                                      uint32_t        n_heads,
                                      uint32_t        kv_cap,
                                      uint32_t        topk_len,
                                      uint32_t        swa_window,
                                      bool            swa_is_ring,
                                      float           kq_scale,
                                      bool            allow_fp16_wmma,
                                      void           *stream);

/* ---- LatentMoE Top-16 Sigmoid Router & Stacked INT4 Experts ---- */

/* Exact Hy4.1 top-16 sigmoid + e_score_correction_bias router:
 *   logits: [T, 512] F32, bias: [512] F32
 *   out_ids: [T, 16] int32, out_weights: [T, 16] F32 (normalized * routed_scaling_factor). */
bool hy41_rocm_moe_topk_router_f32(int32_t     *out_ids_TxK,
                                   float       *out_weights_TxK,
                                   const float *logits_TxE,
                                   const float *bias_E_f32,
                                   uint32_t     T,
                                   uint32_t     n_experts,
                                   uint32_t     top_k,
                                   float        routed_scaling_factor,
                                   void        *stream);

/* Tile selection for grouped INT4 WMMA. The caller checks hardware and scratch. */
static inline bool hy41_rocm_moe_use_wide_tile(uint32_t T,
                                               uint32_t n_experts,
                                               uint32_t top_k,
                                               uint32_t latent_dim,
                                               uint32_t inter_dim)
{
    const bool model_shape = (n_experts == HY41_ROUTED_EXPERTS) &&
                             (top_k == HY41_EXPERTS_PER_TOK) &&
                             (latent_dim == HY41_ROUTED_LATENT_SIZE) &&
                             (inter_dim == HY41_MOE_INTERMEDIATE_SIZE);
    return (T >= 64u) || (T >= 9u && model_shape);
}

/* Scratch bytes required by hy41_rocm_int4_latent_moe_grouped_f32 for up to max_T tokens. */
size_t hy41_rocm_int4_moe_grouped_scratch_bytes(uint32_t max_T,
                                                uint32_t top_k,
                                                uint32_t latent_dim,
                                                uint32_t inter_dim);

/* Stacked symmetric group-128 INT4 routed expert forward (gate_up + clamped SwiGLU + down + weighted sum):
 *   gate_up_packed: [512, 3072, 192] uint32 (first 1536 rows = gate, second 1536 = up)
 *   gate_up_scale:  [512, 3072, 12]  BF16
 *   down_packed:    [512, 1536, 192] uint32
 *   down_scale:     [512, 1536, 12]  BF16
 *   routed_in:      [T, 1536] F32
 *   topk_ids:       [T, top_k] int32
 *   topk_weights:   [T, top_k] F32
 *   scratch_inter:  [T, top_k, 1536] F32 (used for T == 1 decode or non-WMMA fallback)
 *   grouped_scratch_opt: optional GPU buffer of size >= hy41_rocm_int4_moe_grouped_scratch_bytes(...)
 *                        enabling GPU-sorted grouped INT4 WMMA for T >= 2!
 *   out_latent:     [T, 1536] F32. */
bool hy41_rocm_int4_latent_moe_ex_f32(float          *out_latent_Tx1536,
                                      float          *scratch_inter_TxKx1536,
                                      void           *grouped_scratch_opt,
                                      size_t          grouped_scratch_bytes,
                                      const uint32_t *gate_up_packed,
                                      const uint16_t *gate_up_scale_bf16,
                                      const uint32_t *down_packed,
                                      const uint16_t *down_scale_bf16,
                                      const float    *routed_in_Tx1536,
                                      const int32_t  *topk_ids_TxK,
                                      const float    *topk_weights_TxK,
                                      uint32_t        T,
                                      uint32_t        n_experts,
                                      uint32_t        top_k,
                                      uint32_t        latent_dim,
                                      uint32_t        inter_dim,
                                      float           swiglu_limit,
                                      void           *stream);

bool hy41_rocm_int4_latent_moe_f32(float          *out_latent_Tx1536,
                                   float          *scratch_inter_TxKx1536,
                                   const uint32_t *gate_up_packed,
                                   const uint16_t *gate_up_scale_bf16,
                                   const uint32_t *down_packed,
                                   const uint16_t *down_scale_bf16,
                                   const float    *routed_in_Tx1536,
                                   const int32_t  *topk_ids_TxK,
                                   const float    *topk_weights_TxK,
                                   uint32_t        T,
                                   uint32_t        top_k,
                                   uint32_t        latent_dim,
                                   uint32_t        inter_dim,
                                   float           swiglu_limit,
                                   void           *stream);

/* Stacked symmetric group-128 INT8 routed expert forward (gate_up + clamped SwiGLU + down + weighted sum):
 *   gate_up_i8:     [n_experts, 2*inter_dim, latent_dim] int8 (16-byte aligned rows; first inter_dim = gate, second = up)
 *   gate_up_scale:  [n_experts, 2*inter_dim, latent_dim / 128] BF16
 *   down_i8:        [n_experts, latent_dim, inter_dim] int8 (16-byte aligned rows)
 *   down_scale:     [n_experts, latent_dim, inter_dim / 128] BF16
 *   grouped_scratch_opt: GPU buffer of size >= hy41_rocm_int4_moe_grouped_scratch_bytes(...)
 *                        enabling exact-F32 grouped GEMV (T=2..8) and 64x128 BF16 WMMA (T>=9). */
bool hy41_rocm_int8_g128_latent_moe_ex_f32(float          *out_latent_Tx1536,
                                           float          *scratch_inter_TxKx1536,
                                           void           *grouped_scratch_opt,
                                           size_t          grouped_scratch_bytes,
                                           const int8_t   *gate_up_i8,
                                           const uint16_t *gate_up_scale_bf16,
                                           const int8_t   *down_i8,
                                           const uint16_t *down_scale_bf16,
                                           const float    *routed_in_Tx1536,
                                           const int32_t  *topk_ids_TxK,
                                           const float    *topk_weights_TxK,
                                           uint32_t        T,
                                           uint32_t        n_experts,
                                           uint32_t        top_k,
                                           uint32_t        latent_dim,
                                           uint32_t        inter_dim,
                                           float           swiglu_limit,
                                           void           *stream);

/* Pointer-indexed lossless BF16 routed expert wave ops (supports per-layer GPU slabs,
 * 100%-resident pools, and zero-copy mapped NVMe staging pointers; each `tile_w_ptr[mt]` points
 * to a contiguous expert buffer: gate_up[2*inter_dim, latent_dim] followed by down[latent_dim, inter_dim]).
 *
 * Usage:
 *   - For WMMA wave (T >= 9 on gfx11): call hy41_rocm_bf16_moe_gather_in_bf16() once, then
 *     hy41_rocm_bf16_moe_wave_f32(..., use_wmma=true) per hit/miss wave, then
 *     hy41_rocm_moe_weighted_reduce_f32() once.
 *   - For exact F32 decode/verify wave (T <= 8 or non-WMMA): call
 *     hy41_rocm_bf16_moe_wave_f32(..., use_wmma=false, max_tile_len <= 8) per wave, then
 *     hy41_rocm_moe_weighted_reduce_f32() once. */
bool hy41_rocm_bf16_moe_gather_in_bf16(uint16_t       *sorted_in_bf16,
                                       const float    *routed_in_TxD,
                                       const uint32_t *sorted_pair_idx,
                                       uint32_t        M,
                                       uint32_t        top_k,
                                       uint32_t        latent_dim,
                                       void           *stream);

bool hy41_rocm_bf16_moe_wave_f32(float                  *sorted_out_f32,
                                 void                   *sorted_inter_buf, /* uint16_t* if use_wmma, float* if !use_wmma */
                                 const uint16_t         *sorted_in_bf16_opt, /* required if use_wmma */
                                 const float            *routed_in_TxD_opt,  /* required if !use_wmma */
                                 const uint32_t         *sorted_pair_idx_opt,/* required if !use_wmma */
                                 const uint16_t *const  *tile_w_ptr,
                                 const uint32_t         *tile_start,
                                 const uint32_t         *tile_len,
                                 uint32_t                num_tiles,
                                 uint32_t                max_tile_len,
                                 uint32_t                top_k,
                                 uint32_t                latent_dim,
                                 uint32_t                inter_dim,
                                 float                   swiglu_limit,
                                 bool                    use_wmma,
                                 void                   *stream);

bool hy41_rocm_moe_weighted_reduce_f32(float          *out_latent_TxD,
                                       const float    *sorted_out_f32,
                                       const uint32_t *inv_pair_pos,
                                       const float    *topk_weights_TxK,
                                       uint32_t        T,
                                       uint32_t        top_k,
                                       uint32_t        latent_dim,
                                       void           *stream);

/* ---- DFly2.1 Speculative Drafter & Multimodal / Rewind Helpers ---- */

/* Plain BF16 embedding lookup: out[T, H] = embed_table[token_ids[t]]. */
bool hy41_rocm_embed_lookup_f32(float          *out_TxH,
                                const uint16_t *embed_table_bf16,
                                const uint32_t *token_ids_dev,
                                uint32_t        T,
                                uint32_t        hidden_size,
                                void           *stream);

/* Broadcast pre-computed F32 embeddings [T, H] across 4 iHC streams -> inpL[T, 4, H]. */
bool hy41_rocm_ihc_init_from_embeds_f32(float       *inpL_Tx4xH,
                                        const float *embeds_TxH,
                                        uint32_t     T,
                                        uint32_t     hidden_size,
                                        void        *stream);

/* Save normed IndexPool token keys into a 16-slot ring (indexed by (pos0+t) & 15) for exact rewind. */
bool hy41_rocm_indexpool_save_tk_ring_f32(float       *tk_ring_16x128,
                                          const float *normed_keys_Tx128,
                                          uint32_t     pos0,
                                          uint32_t     T,
                                          void        *stream);

/* Restore IndexPool 4-slot carry buffer from 16-slot ring after speculative rewind to new_seq_pos. */
bool hy41_rocm_indexpool_restore_carry_f32(float       *carry_4x128,
                                           const float *tk_ring_16x128,
                                           uint32_t     new_seq_pos,
                                           void        *stream);

/* DFly2.1 fuse012 residual injection:
 *   hidden[0] += gate * fused; hidden[1] += gate1 * fused; hidden[2] += gate2 * fused. */
bool hy41_rocm_dfly_fuse012_apply_f32(float          *hidden_WxH,
                                      const float    *fused_H,
                                      const uint16_t *gate_bf16,
                                      const uint16_t *gate1_bf16,
                                      const uint16_t *gate2_bf16,
                                      uint32_t        width,
                                      uint32_t        hidden_size,
                                      void           *stream);

/* Build DFly2.1 causal draft top-k rows [5, width, out_stride] from captured target top-k [5, target_topk]:
 *   row(l, j) = [valid entries of target_topk[l], anchor, anchor+1, ..., anchor+j, -1, ...]. */
bool hy41_rocm_dfly_build_draft_topk_i32(int32_t       *out_5xWxS,
                                         const int32_t *target_topk_5xK,
                                         int32_t        anchor,
                                         uint32_t       width,
                                         uint32_t       target_topk,
                                         uint32_t       out_stride,
                                         void          *stream);

/* DFly2.1 logit_correction slot_scale + confidence_head:
 *   low[0..rank-1] *= bf16_to_f32(slot_scale[slot_idx]);
 *   *out_conf_dev = sigmoid(dot(conf_w, [hidden_H, low_rank]) + conf_b). */
bool hy41_rocm_dfly_lc_scale_and_conf_f32(float          *low_rank,
                                          float          *out_conf_dev_opt,
                                          const float    *hidden_H,
                                          const uint16_t *slot_scale_bf16,
                                          uint32_t        slot_idx,
                                          const uint16_t *conf_w_bf16_opt,
                                          const uint16_t *conf_b_bf16_opt,
                                          uint32_t        hidden_size,
                                          uint32_t        rank,
                                          void           *stream);

#ifdef __cplusplus
}
#endif

#endif

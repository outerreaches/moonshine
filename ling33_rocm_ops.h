#ifndef LING33_ROCM_OPS_H
#define LING33_ROCM_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native ROCm gfx1151 kernel suite for inclusionAI/Ling-3.3-flash:
 *   - OCP FP8 E4M3FN block-128x128 GEMV (T=1), multi-token GEMV (T=2..8),
 *     and RDNA3.5 128x128 WMMA GEMM (T>=9) with exact F32 weight_scale_inv.
 *   - BF16 GEMV / multi-token GEMV / WMMA GEMM.
 *   - MXFP4 GEMV (for Phase 2 routed-expert KLD gate).
 *   - RMSNorm (eps=1e-6), LayerNorm (eps=1e-6, weight+bias), SwiGLU + optional clamp.
 *   - 63x KDA: causal depthwise conv1d(k=4)+SiLU, lower-bound (-5.0) sigmoid-gated
 *     delta recurrence on F32 [64, 128, 128] state, and FusedRMSNormGated(sigmoid).
 *   - 9x Absorbed MLA + CSA Lightning Indexer: interleaved RoPE (theta=2e7),
 *     w_kc query absorption, 4-token weighted CSA block pooling + LayerNorm + RoPE,
 *     CSA block scoring + deterministic top-512 selection, dense/sparse absorbed
 *     attention, and w_vc output projection + head-wise sigmoid gate.
 *   - Group-limited (n_group=8, topk_group=4) top-8 sigmoid+bias MoE router.
 */

bool ling33_rocm_fp8_matmul_f32(float         *out_TxR,
                                const uint8_t *w_fp8_e4m3,
                                const float   *scale_f32,
                                const float   *in_TxC,
                                uint32_t       T,
                                uint32_t       rows,
                                uint32_t       cols,
                                void          *stream);

bool ling33_rocm_bf16_matmul_f32(float          *out_TxR,
                                 const uint16_t *w_bf16,
                                 const float    *in_TxC,
                                 uint32_t        T,
                                 uint32_t        rows,
                                 uint32_t        cols,
                                 void           *stream);

bool ling33_rocm_mxfp4_matmul_f32(float         *out_TxR,
                                  const uint8_t *w_mxfp4,
                                  const float   *in_TxC,
                                  uint32_t       T,
                                  uint32_t       rows,
                                  uint32_t       cols,
                                  void          *stream);

bool ling33_rocm_rmsnorm_f32(float          *out_TxD,
                             const float    *in_TxD,
                             const uint16_t *weight_bf16,
                             uint32_t        T,
                             uint32_t        D,
                             float           eps,
                             void           *stream);

bool ling33_rocm_layernorm_f32(float          *out_TxD,
                               const float    *in_TxD,
                               const uint16_t *weight_bf16,
                               const uint16_t *bias_bf16,
                               uint32_t        T,
                               uint32_t        D,
                               float           eps,
                               void           *stream);

/* out[t, i] = min(silu(gate[t, i]), limit) * clamp(up[t, i], -limit, +limit) when limit > 0,
 * else silu(gate[t, i]) * up[t, i]. */
bool ling33_rocm_swiglu_f32(float       *out_TxI,
                            const float *gate_TxI,
                            const float *up_TxI,
                            uint32_t     T,
                            uint32_t     I,
                            float        limit,
                            void        *stream);

/* Residual add: dst[i] += alpha * src[i]. */
bool ling33_rocm_add_scaled_f32(float       *dst,
                                const float *src,
                                float        alpha,
                                uint64_t     n,
                                void        *stream);

/* Convert F32 -> BF16 (round-to-nearest-even) or BF16 -> F32. */
bool ling33_rocm_f32_to_bf16(uint16_t *dst_bf16, const float *src_f32, uint64_t n, void *stream);
bool ling33_rocm_bf16_to_f32(float *dst_f32, const uint16_t *src_bf16, uint64_t n, void *stream);

/* Split contiguous [T, 576] kv_a output -> [T, 512] latent + [T, 64] k_rot in one launch. */
bool ling33_rocm_mla_split_kv_f32(float       *latent_Tx512,
                                  float       *k_rot_Tx64,
                                  const float *kv_a_Tx576,
                                  uint32_t     T,
                                  void        *stream);

/* Gather N rows from src[tok_idx[i], 0..D-1] -> dst[i, 0..D-1] in one launch. */
bool ling33_rocm_gather_rows_f32(float          *dst_NxD,
                                 const float    *src_TxD,
                                 const uint32_t *tok_idx_N,
                                 uint32_t        N,
                                 uint32_t        D,
                                 void           *stream);

/* Scatter-add N rows: dst[tok_idx[i], d] += wt[i] * src[i, d] (tok_idx must be unique per expert). */
bool ling33_rocm_scatter_add_rows_f32(float          *dst_TxD,
                                      const float    *src_NxD,
                                      const uint32_t *tok_idx_N,
                                      const float    *wt_N,
                                      uint32_t        N,
                                      uint32_t        D,
                                      void           *stream);

/* Cache-order-invariant scatter-store N rows:
 *   dst_slots[slot_idx[i], d] = src[i, d]
 *   dst_wt[slot_idx[i]]       = wt[i]. */
bool ling33_rocm_scatter_store_rows_wt_f32(float          *dst_slots_SxD,
                                           float          *dst_wt_S,
                                           const float    *src_NxD,
                                           const uint32_t *slot_idx_N,
                                           const float    *wt_N,
                                           uint32_t        N,
                                           uint32_t        D,
                                           void           *stream);

/* Reduce 8 ascending-ID expert slots with exact FMA order:
 *   for k=0..7: accum[t, d] = fmaf(slot_wt[t*8+k], slots[t*8+k, d], accum[t, d]). */
bool ling33_rocm_moe_reduce8_fma_f32(float       *accum_TxD,
                                     const float *slots_Tx8xD,
                                     const float *slot_wt_Tx8,
                                     uint32_t     T,
                                     uint32_t     D,
                                     void        *stream);

/* ---------------- 63x KDA Kernels ---------------- */

/* Causal depthwise conv1d (kernel=4, no bias) + SiLU.
 * conv_state holds the 3 preceding raw inputs: [3, C] F32 (oldest at row 0, newest at row 2).
 * Updates conv_state in place to the last 3 inputs after processing T tokens. */
bool ling33_rocm_kda_conv1d_silu_f32(float          *out_TxC,
                                     float          *conv_state_3xC,
                                     const float    *in_TxC,
                                     const uint16_t *weight_Cx4_bf16,
                                     uint32_t        T,
                                     uint32_t        C,
                                     void           *stream);

/* Same as ling33_rocm_kda_conv1d_silu_f32, additionally emitting post-token conv states
 * for steps t=0..T-2 into snap_base + t * snap_step_stride (each [3, C] F32) directly from registers. */
bool ling33_rocm_kda_conv1d_silu_snaps_f32(float          *out_TxC,
                                           float          *conv_state_3xC,
                                           float          *snap_base,
                                           size_t          snap_step_stride_floats,
                                           const float    *in_TxC,
                                           const uint16_t *weight_Cx4_bf16,
                                           uint32_t        T,
                                           uint32_t        C,
                                           void           *stream);

/* Exact KDA delta recurrence with lower_bound=-5.0 sigmoid gate & Q/K L2 norm + 1/sqrt(128).
 * state_HxDxD is V-first: state[((h * D + v_idx) * D) + k_idx] in F32.
 * raw_beta_TxH is pre-sigmoid linear output of b_proj; kernel applies sigmoid(raw_beta). */
bool ling33_rocm_kda_recurrent_f32(float       *out_TxHxD,
                                   float       *state_HxDxD,
                                   const float *q_TxHxD,
                                   const float *k_TxHxD,
                                   const float *v_TxHxD,
                                   const float *f_TxHxD,
                                   const float *raw_beta_TxH,
                                   const float *A_log_H,
                                   const float *dt_bias_HxD,
                                   uint32_t     T,
                                   uint32_t     H,
                                   uint32_t     D,
                                   float        lower_bound,
                                   void        *stream);

/* Same as ling33_rocm_kda_recurrent_f32, additionally writing post-token states for steps
 * t=0..T-2 into snap_base + t * snap_step_stride_floats directly from registers (zero extra DRAM reads). */
bool ling33_rocm_kda_recurrent_snaps_f32(float       *out_TxHxD,
                                         float       *state_HxDxD,
                                         float       *snap_base,
                                         size_t       snap_step_stride_floats,
                                         const float *q_TxHxD,
                                         const float *k_TxHxD,
                                         const float *v_TxHxD,
                                         const float *f_TxHxD,
                                         const float *raw_beta_TxH,
                                         const float *A_log_H,
                                         const float *dt_bias_HxD,
                                         uint32_t     T,
                                         uint32_t     H,
                                         uint32_t     D,
                                         float        lower_bound,
                                         void        *stream);

/* Exact FusedRMSNormGated(head_dim=D, eps=1e-6, activation='sigmoid'):
 * out[t, h, d] = (in[t, h, d] * rsqrt(mean(in[t,h]^2) + eps) * w[d]) * sigmoid(g[t, h, d]). */
bool ling33_rocm_kda_o_norm_sigmoid_f32(float          *out_TxHxD,
                                        const float    *in_TxHxD,
                                        const float    *g_TxHxD,
                                        const uint16_t *weight_D_bf16,
                                        uint32_t        T,
                                        uint32_t        H,
                                        uint32_t        D,
                                        float           eps,
                                        void           *stream);

/* ---------------- 9x Absorbed MLA + CSA Lightning Indexer Kernels ---------------- */

/* Interleaved adjacent-pair RoPE on leading rotary_dim (64) channels of each [T, H, head_dim] vector.
 * Token t uses 1D position (pos0 + t) with theta=2e7. */
bool ling33_rocm_rope_interleave_1d_f32(float    *inout_TxHxD,
                                        uint32_t  T,
                                        uint32_t  H,
                                        uint32_t  head_dim,
                                        uint32_t  rotary_dim,
                                        uint32_t  pos0,
                                        float     theta,
                                        void     *stream);

/* Absorb Q nope into KV latent space:
 *   q_abs[t, h, r] = sum_{d=0..127} q_pass[t, h, d] * w_kc[h, d, r]
 * where q_all is [T, H=64, 192] (first 128 = q_pass, last 64 = q_rot),
 * and out_q_full is [T, H=64, 576] (first 512 = q_abs, last 64 = rotated q_rot). */
bool ling33_rocm_mla_absorb_q_f32(float          *out_q_TxHx576,
                                  const float    *q_raw_TxHx192,
                                  const uint16_t *w_kc_Hx128x512_bf16,
                                  uint32_t        T,
                                  uint32_t        pos0,
                                  float           theta,
                                  void           *stream);

/* Pack [latent(512), rotated k_rot(64)] into BF16 KV cache at rows [pos0 .. pos0 + T - 1]. */
bool ling33_rocm_mla_write_kv_cache(uint16_t    *kv_cache_bf16,
                                    const float *latent_Tx512,
                                    const float *k_rot_Tx64,
                                    uint32_t     T,
                                    uint32_t     pos0,
                                    float        theta,
                                    void        *stream);

/* Pool one or more complete 4-token CSA blocks from raw [4*n_blocks, 128] wk & wk_gate:
 *   gate_logits = wk_gate[b*4+j, d] + wk_gate_ape[j, d]
 *   pooled[b, d] = sum_{j=0..3} softmax_j(gate_logits)[j, d] * wk[b*4+j, d]
 *   key[b, :] = rope_interleave(LayerNorm(pooled[b, :]), pos = first_tok_pos + b*4)
 * Writes BF16 compressed keys to csa_k_cache[first_block .. first_block + n_blocks - 1]. */
bool ling33_rocm_csa_pool_blocks(uint16_t       *csa_k_cache_bf16,
                                 const float    *raw_wk_4Bx128,
                                 const float    *raw_wkg_4Bx128,
                                 const uint16_t *wk_gate_ape_4x128_bf16,
                                 const uint16_t *k_norm_w_128_bf16,
                                 const uint16_t *k_norm_b_128_bf16,
                                 uint32_t        n_blocks,
                                 uint32_t        first_block_idx,
                                 float           eps,
                                 float           theta,
                                 void           *stream);

/* Score all complete visible 4-token blocks for each query token t in [0..T-1]
 * (token position p = pos0 + t; complete blocks = (p + 1) / 4; selects top-512 when > 512).
 * out_top_blocks: [T, 512] int32 selected block indices (sorted ascending or -1 if dense).
 * out_top_counts: [T] uint32 count of selected blocks (0 means dense causal up to p). */
bool ling33_rocm_csa_select_blocks(int32_t        *out_top_blocks_Tx512,
                                   uint32_t       *out_top_counts_T,
                                   const float    *q_idx_Tx32x128,
                                   const float    *weights_Tx32,
                                   const uint16_t *csa_k_cache_bf16,
                                   uint32_t        T,
                                   uint32_t        pos0,
                                   void           *stream);

/* Scratch size (bytes) required by ling33_rocm_csa_select_blocks_fast for up to max_blocks CSA blocks. */
size_t ling33_rocm_csa_fast_scratch_bytes(uint32_t max_blocks);

/* Parallel rocPRIM CSA block selector for decode, verification and bounded sparse prefill.
 * Bit-identical top-512 block IDs (including tie-breaks) to ling33_rocm_csa_select_blocks,
 * falls back automatically for T > 1024, T > 8 with fewer than 8192 visible tokens,
 * or missing/undersized scratch. */
bool ling33_rocm_csa_select_blocks_fast(int32_t        *out_top_blocks_Tx512,
                                        uint32_t       *out_top_counts_T,
                                        const float    *q_idx_Tx32x128,
                                        const float    *weights_Tx32,
                                        const uint16_t *csa_k_cache_bf16,
                                        uint32_t        T,
                                        uint32_t        pos0,
                                        void           *scratch_dev,
                                        size_t          scratch_bytes,
                                        uint32_t        max_blocks,
                                        void           *stream);

/* Absorbed MLA attention (supports both dense when out_top_counts[t] == 0 and CSA-sparse
 * over selected 4-token blocks + trailing incomplete block tokens [complete*4 .. pos0+t]).
 * Produces context [T, H=64, 512] F32. */
bool ling33_rocm_mla_attend_f32(float          *out_ctx_TxHx512,
                                const float    *q_full_TxHx576,
                                const uint16_t *kv_cache_bf16,
                                const int32_t  *top_blocks_Tx512,
                                const uint32_t *top_counts_T,
                                uint32_t        T,
                                uint32_t        pos0,
                                float           scale,
                                void           *stream);

/* Project MLA context through w_vc and apply head-wise sigmoid gate:
 *   y[t, h, d] = (sum_{r=0..511} ctx[t, h, r] * w_vc[h, r, d]) * sigmoid(g_raw[t, h]). */
bool ling33_rocm_mla_project_v_gate_f32(float          *out_TxHx128,
                                        const float    *ctx_TxHx512,
                                        const uint16_t *w_vc_Hx512x128_bf16,
                                        const float    *g_raw_TxH,
                                        uint32_t        T,
                                        void           *stream);

/* ---------------- Group-Limited Top-8 MoE Router ---------------- */

/* Exact BailingMoeV3Gate:
 *   logits = in @ gate_w^T (F32); scores = sigmoid(logits);
 *   biased = scores + expert_bias;
 *   n_group=8 (64/group), group_score = sum of top-2 biased per group, keep topk_group=4 groups;
 *   top-8 experts from surviving 256; weights = scores[idx] / (sum + 1e-20) * 2.5. */
bool ling33_rocm_moe_route_f32(uint32_t    *out_topk_idx_Tx8,
                               float       *out_topk_wt_Tx8,
                               const float *logits_Tx512,
                               const float *expert_bias_512,
                               uint32_t     T,
                               float        routed_scaling,
                               void        *stream);

#ifdef __cplusplus
}
#endif

#endif

#ifndef DS41_ROCM_OPS_H
#define DS41_ROCM_OPS_H

#include "ds41_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ROCm/HIP kernels for DeepSeek-V4.1-Flash-1214 on gfx1151 (RDNA 3.5).
 *
 * Static spine runs in FP32 activations with native GGUF Q8_0 / BF16 / F32 weights
 * (exact F32 GEMV for T <= 4, overflow-safe BF16 WMMA for Q8_0/BF16 when T >= 5,
 * exact F32 router matmul matching GGML_PREC_F32).
 *
 * Compressed KV & Indexer Key caches support both:
 *   - compact_kv = false: FP16 rows (1,024 B/row latent, 256 B/row idx_k)
 *   - compact_kv = true:  NVFP4 latent (288 B/row, 4x UE4M3/64) + MXFP4 idx_k (68 B/row, E8M0/32),
 *                         exact reference grid (ggml-dsv4-round.h) with v_perm_b32 decode.
 */

#ifndef DS41_NVFP4_ROW_BYTES
#define DS41_NVFP4_ROW_BYTES  288u /* 512 / 64 * 36 B */
#define DS41_MXFP4_IK_BYTES    68u /* 128 / 32 * 17 B */
#define DS41_FP16_ROW_BYTES  1024u /* 512 * 2 B */
#define DS41_FP16_IK_BYTES    256u /* 128 * 2 B */
#endif

#define DS41_WMMA_MOE_MAX_BATCH   32u
#define DS41_MAX_VERIFY_TOKENS     8u
#define DS41_DSPARK_TARGET_LAYERS  3u
#define DS41_DSPARK_FEAT_DIM      (DS41_DSPARK_TARGET_LAYERS * DS41_HIDDEN_SIZE)
#ifndef DS41_DSPARK_INJECT_KEEP
#define DS41_DSPARK_INJECT_KEEP   133u /* SWA 128 + block_size 5 */
#endif

typedef struct {
    uint32_t slot;        /* resident or scratch slot index in expert_pool */
    uint32_t count;       /* m = tokens routed to this expert (>= 1) */
    uint32_t assign_off;  /* offset in tok_idx_dev / dst_slot_dev / wt_dev */
    uint32_t inter_off;   /* row offset in inter_bf16 scratch */
} ds41_wmma_moe_item;

/* ---- Embeddings, Norms, Conversions, Argmax ---- */

/* Initialize inpL[T, 4, 5120] F32 from token_embd_bf16[token_ids[t]] repeated 4x,
 * and pre_mix[T, 4] F32 = {1, 0, 0, 0}. */
bool ds41_rocm_embed_init_hc(float          *inpL_Tx4xH,
                             float          *pre_mix_Tx4,
                             const uint16_t *token_embd_bf16,
                             const uint32_t *token_ids_dev,
                             uint32_t        T,
                             uint32_t        hidden_size,
                             void           *stream);

/* Initialize inpL[T, 4, 5120] F32 from host-uploaded F32 embeddings[T, 5120] (vision spans)
 * repeated 4x, and pre_mix[T, 4] F32 = {1, 0, 0, 0}. */
bool ds41_rocm_embed_init_hc_f32(float       *inpL_Tx4xH,
                                 float       *pre_mix_Tx4,
                                 const float *embd_TxH_f32,
                                 uint32_t     T,
                                 uint32_t     hidden_size,
                                 void        *stream);

/* RMSNorm over `rows` contiguous vectors of length `dim`.
 * `weight_f32` may be NULL (unweighted RMSNorm, e.g. HC flat_norm over 20,480). */
bool ds41_rocm_rmsnorm_f32(float       *out_f32,
                           const float *x_f32,
                           const float *weight_f32,
                           uint32_t     rows,
                           uint32_t     dim,
                           float        eps,
                           void        *stream);

/* Convert F32 -> BF16 (round-to-nearest-even). */
bool ds41_rocm_f32_to_bf16(uint16_t    *out_bf16,
                           const float *in_f32,
                           uint64_t     count,
                           void        *stream);

/* Exact lower-ID tie-break greedy argmax over F32 logits[count]. */
bool ds41_rocm_argmax_f32(uint32_t    *out_id,
                          float       *out_val,
                          const float *logits_f32,
                          uint32_t     count,
                          void        *stream);

/* Batched exact lower-ID tie-break greedy argmax over F32 logits[T, count]. */
bool ds41_rocm_argmax_batch_f32(uint32_t    *out_ids,
                                float       *out_vals,
                                const float *logits_TxV,
                                uint32_t     T,
                                uint32_t     count,
                                void        *stream);

/* Extract mean over 4 HC streams (dsv41_hc_mean) for n_tok tokens starting at
 * src_tok_start in inpL_Tx4xH -> dst_feat_Nx3xH[dst_row_start + i, feat_slot, 0..H-1]. */
bool ds41_rocm_hc_mean_extract_f32(float       *dst_feat_Nx3xH,
                                   const float *inpL_Tx4xH,
                                   uint32_t     src_tok_start,
                                   uint32_t     dst_row_start,
                                   uint32_t     n_tok,
                                   uint32_t     feat_slot,
                                   uint32_t     hidden_size,
                                   void        *stream);

/* ---- 4-Stream Lagged Sinkhorn HyperConnections (exact dsv4-hc.cu match) ---- */

/* Compute flat_norm(inpL[T, 20480]) -> mixes[T, 24] = flat_norm @ hc_fn^T ->
 * (pre[T, 4], post[T, 4], comb[T, 4, 4]) with 20-iter Sinkhorn (eps = 1e-6). */
bool ds41_rocm_hc_mix(float       *pre_Tx4,
                      float       *post_Tx4,
                      float       *comb_Tx16,
                      float       *scratch_norm_Tx20480,
                      float       *scratch_mixes_Tx24,
                      const float *inpL_Tx4xH,
                      const float *hc_fn_24x20480_f32,
                      const float *hc_scale_3_f32,
                      const float *hc_base_24_f32,
                      uint32_t     T,
                      uint32_t     hidden_size,
                      float        rms_eps,
                      float        hc_eps,
                      uint32_t     sinkhorn_iters,
                      void        *stream);

/* Same as ds41_rocm_hc_mix, but with Q8_0 hc_fn [24, 20480] (used by DSpark 1214). */
bool ds41_rocm_hc_mix_q8_0(float       *pre_Tx4,
                           float       *post_Tx4,
                           float       *comb_Tx16,
                           float       *scratch_norm_Tx20480,
                           float       *scratch_mixes_Tx24,
                           const float *inpL_Tx4xH,
                           const void  *hc_fn_24x20480_q8_0,
                           const float *hc_scale_3_f32,
                           const float *hc_base_24_f32,
                           uint32_t     T,
                           uint32_t     hidden_size,
                           float        rms_eps,
                           float        hc_eps,
                           uint32_t     sinkhorn_iters,
                           void        *stream);

/* Collapse 4 HC streams with incoming pre_mix[T, 4] -> cur[T, H]. */
bool ds41_rocm_hc_pre(float       *cur_TxH,
                      const float *inpL_Tx4xH,
                      const float *pre_mix_Tx4,
                      uint32_t     T,
                      uint32_t     hidden_size,
                      void        *stream);

/* Update 4 HC streams: dst[t, idst, d] = (x ? x[t, d]*post[t, idst] : 0) + sum_isrc res[t, isrc, d]*comb[t, isrc, idst].
 * `dst_Tx4xH` must not alias `res_Tx4xH`. `x_TxH` may be NULL for pure HC comb propagation (R-Lens). */
bool ds41_rocm_hc_post(float       *dst_Tx4xH,
                       const float *x_TxH,
                       const float *res_Tx4xH,
                       const float *post_Tx4,
                       const float *comb_Tx16,
                       uint32_t     T,
                       uint32_t     hidden_size,
                       void        *stream);

/* Fused R-Lens Shortcut-MoE pre-attention residual collapse + RMSNorm:
 *   eff[t, isrc] = sum_{idst=0..3} attn_pre[t, idst] * comb[t, idst + 4*isrc]
 *   out[t, d]    = RMSNorm(sum_{isrc=0..3} inpL[t, isrc, d] * eff[t, isrc]) * ffn_norm[d] */
bool ds41_rocm_hc_rlens_pre_rmsnorm_f32(float       *out_TxH,
                                        const float *inpL_Tx4xH,
                                        const float *attn_pre_Tx4,
                                        const float *comb_Tx16,
                                        const float *ffn_norm_H,
                                        uint32_t     T,
                                        uint32_t     hidden_size,
                                        float        eps,
                                        void        *stream);

/* ---- Native GGUF Q8_0 / BF16 / F32 Matrix Operations ---- */

/* Q8_0 matrix [rows, cols] (34 B per 32 elems) x F32 [T, cols] -> F32 [T, rows].
 * Uses exact F32 GEMV for T <= 4, RDNA3.5 BF16 WMMA GEMM for T >= 5. */
bool ds41_rocm_q8_0_matmul_f32(float       *out_TxR,
                               const void  *w_q8_0,
                               const float *in_TxC,
                               uint32_t     T,
                               uint32_t     rows,
                               uint32_t     cols,
                               void        *stream);

/* 8-group block-diagonal Q8_0 matmul for attn_output_a:
 * w_q8_0: [8 groups, 1024 rows, 4096 cols] contiguous Q8_0.
 * in_Tx32768: [T, 8, 4096] F32; out_Tx8192: [T, 8, 1024] F32. */
bool ds41_rocm_q8_0_grouped_matmul_f32(float       *out_TxGxR,
                                       const void  *w_q8_0,
                                       const float *in_TxGxC,
                                       uint32_t     T,
                                       uint32_t     groups,
                                       uint32_t     rows_per_group,
                                       uint32_t     cols_per_group,
                                       void        *stream);

/* BF16 matrix [rows, cols] x F32 [T, cols] -> F32 [T, rows].
 * If `force_exact_f32` is true (router ffn_gate_inp, indexer.proj), always accumulates
 * in pure FP32 without BF16 input truncation (matching GGML_PREC_F32). */
bool ds41_rocm_bf16_matmul_f32(float          *out_TxR,
                               const uint16_t *w_bf16,
                               const float    *in_TxC,
                               uint32_t        T,
                               uint32_t        rows,
                               uint32_t        cols,
                               bool            force_exact_f32,
                               void           *stream);

/* ---- Engram Conditional Memory (layers 1 & 14) ---- */

/* Dequantize gathered Q8_0 engram rows [T, 24, 272 B] -> F32 [T, 6144]. */
bool ds41_rocm_dequant_q8_0_f32(float      *out_f32,
                                const void *in_q8_0,
                                uint64_t    n_blocks_32,
                                void       *stream);

/* Fused Engram grouped RMSNorm + signed-sqrt sigmoid gate + additive update into inpL[T, 4, 5120] in-place.
 * kv_Tx25600: first 20,480 elems = keys[4, 5120], last 5,120 elems = shared value[5120].
 * engram_k_bf16 / engram_q_bf16: [4, 5120] BF16 norm weights. */
bool ds41_rocm_engram_gate_add_inplace(float          *inpL_Tx4xH,
                                       const float    *kv_Tx25600,
                                       const uint16_t *engram_k_4xH_bf16,
                                       const uint16_t *engram_q_4xH_bf16,
                                       uint32_t        T,
                                       uint32_t        hidden_size,
                                       float           rms_eps,
                                       void           *stream);

/* ---- RoPE, KV Compression, Indexer & Sparse Attention ---- */

/* In-place NORM RoPE (consecutive pairs 2k, 2k+1) on [T, n_heads, head_dim] F32.
 * Rotates dims [n_offs .. n_offs + n_dims - 1] (last 64 dims: n_offs = head_dim - 64).
 * pos_dev == NULL uses contiguous positions [pos0, pos0 + 1, ..., pos0 + T - 1].
 * is_yarn=false: base=10000, freq_scale=1, ext=0 (layers 0..1).
 * is_yarn=true:  base=160000, freq_scale=1/16, ext=1, orig_ctx=65536, beta_fast=32, beta_slow=1, mscale=1.0. */
bool ds41_rocm_rope_norm_inplace(float          *x_TxHxD,
                                 const int32_t  *pos_dev,
                                 int32_t         pos0,
                                 uint32_t        T,
                                 uint32_t        n_heads,
                                 uint32_t        head_dim,
                                 uint32_t        n_offs,
                                 uint32_t        n_dims,
                                 bool            forward,
                                 bool            is_yarn,
                                 void           *stream);

/* Write [T, 512] F32 rotated raw KV into per-layer FP16 SWA ring buffer [ring_cap, 512]. */
bool ds41_rocm_write_raw_kv_f16(uint16_t    *raw_kv_ring_f16,
                                const float *kv_Tx512_f32,
                                uint32_t     pos0,
                                uint32_t     T,
                                uint32_t     ring_cap,
                                void        *stream);

/* Ratio-2 KV Compressor (layers 2, 8, 14):
 * Pairs even/odd tokens across carry_kv/carry_score and [pos0 .. pos0+T-1], computes
 * per-dim 2-way softmax pooling + RMSNorm(comp_norm) -> latent_pre[n_emit, 512] F32,
 * applies forward YaRN RoPE at source_start = 2*row -> writes compressed row `row` into
 * comp_kv_cache (FP16 or NVFP4 depending on `compact_kv`).
 * Updates carry_kv/carry_score when (pos0 + T) is odd.
 * `n_emit = ((pos0 + T) / 2) - (pos0 / 2)`; writes emit_pos_dev[i] = 2 * (pos0/2 + i). */
bool ds41_rocm_compress_ratio2(void        *comp_kv_cache,
                               float       *latent_pre_out,
                               int32_t     *emit_pos_dev,
                               float       *carry_kv_512,
                               float       *carry_score_512,
                               const float *state_kv_Tx512,
                               const float *state_score_Tx512,
                               const float *comp_norm_512,
                               uint32_t     pos0,
                               uint32_t     T,
                               float        rms_eps,
                               bool         compact_kv,
                               void        *stream);

/* Ratio-1 KV Compressor (layer 20):
 * RMSNorm(state_kv, comp_norm) -> latent_pre[T, 512] F32, applies forward YaRN RoPE
 * at pos = pos0 + t -> writes row (pos0 + t) into comp_kv_cache (FP16 or NVFP4). */
bool ds41_rocm_compress_ratio1(void        *comp_kv_cache,
                               float       *latent_pre_out,
                               const float *state_kv_Tx512,
                               const float *comp_norm_512,
                               uint32_t     pos0,
                               uint32_t     T,
                               float        rms_eps,
                               bool         compact_kv,
                               void        *stream);

/* Normalize (RMSNorm k_norm) + forward YaRN RoPE(n_offs=64, n_dims=64) + write
 * `n_emit` indexer key rows starting at `first_row` (at positions `pos_dev` or `pos0 + i`)
 * into idx_k_cache (FP16 256 B/row or MXFP4 68 B/row). */
bool ds41_rocm_write_idx_k(void          *idx_k_cache,
                           const float   *idx_k_raw_Nx128,
                           const float   *k_norm_128,
                           const int32_t *pos_dev,
                           int32_t        pos0,
                           uint32_t       first_row,
                           uint32_t       n_emit,
                           float          rms_eps,
                           bool           compact_kv,
                           void          *stream);

/* Dense Lightning Indexer scoring:
 * Computes score[t, j] = sum_{h=0..31} w[t, h] * relu(dot(q[t, h], k[j])) for j < n_vis(t),
 * else -INFINITY, where n_vis(t) = (pos0 + t + 1) / ratio.
 * Supports FP16 (256 B/row) and MXFP4 (68 B/row) keys. */
bool ds41_rocm_indexer_score_dense(float       *scores_TxNcomp,
                                   const float *q_Tx32x128,
                                   const void  *k_cache,
                                   const float *w_Tx32,
                                   uint32_t     pos0,
                                   uint32_t     T,
                                   uint32_t     n_comp,
                                   uint32_t     ratio,
                                   bool         compact_kv,
                                   void        *stream);

/* Deterministic wave32 radix top-K over [T, ncols] F32 scores (value desc, col asc).
 * Writes top `k_out` column indices into `out_idx_TxK` (in strictly ascending column order).
 * The `_ex` variant uses caller-supplied staging scratch for 100% bit-exact 2-stage
 * block-parallel execution when T is small and ncols is large (128K..1M contexts). */
bool ds41_rocm_topk_rows_f32(int32_t     *out_idx_TxK,
                             const float *scores_TxN,
                             uint32_t     T,
                             uint32_t     ncols,
                             uint32_t     k_out,
                             void        *stream);

bool ds41_rocm_topk_rows_f32_ex(int32_t     *out_idx_TxK,
                                const float *scores_TxN,
                                float       *stage_scores_opt,
                                int32_t     *stage_cols_opt,
                                size_t       stage_cap_elems,
                                uint32_t     T,
                                uint32_t     ncols,
                                uint32_t     k_out,
                                void        *stream);

/* Layer 20 candidate block selection:
 * Max-pools scores[T, n_comp] in blocks of B=8 (tail padded -inf), pins the newest
 * visible block with +1e30f, selects top `n_keep = min(2048, n_blk)` blocks via radix top-K,
 * and sorts kept block IDs ascending per row into `cand_blocks_TxNkeep` (padded with -1). */
bool ds41_rocm_select_cand_blocks(int32_t     *cand_blocks_TxNkeep,
                                  float       *scratch_blk_scores_TxNblk,
                                  const float *scores_TxNcomp,
                                  uint32_t     pos0,
                                  uint32_t     T,
                                  uint32_t     n_comp,
                                  uint32_t     n_keep,
                                  void        *stream);

bool ds41_rocm_select_cand_blocks_ex(int32_t     *cand_blocks_TxNkeep,
                                     float       *scratch_blk_scores_TxNblk,
                                     float       *stage_scores_opt,
                                     int32_t     *stage_cols_opt,
                                     size_t       stage_cap_elems,
                                     const float *scores_TxNcomp,
                                     uint32_t     pos0,
                                     uint32_t     T,
                                     uint32_t     n_comp,
                                     uint32_t     n_keep,
                                     void        *stream);

/* Candidate-filtered Lightning Indexer for layers 24, 28, 32, 36 when n_blk > 2048:
 * Scores ONLY the `n_keep * 8` candidate positions in `cand_blocks_TxNkeep`, runs radix top-K,
 * and maps local indices back to global compressed row positions. */
bool ds41_rocm_indexer_cand_topk(int32_t       *out_idx_TxK,
                                 float         *scratch_cand_scores_TxNcand,
                                 int32_t       *scratch_local_idx_TxK,
                                 const float   *q_Tx32x128,
                                 const void    *k_cache,
                                 const float   *w_Tx32,
                                 const int32_t *cand_blocks_TxNkeep,
                                 uint32_t       pos0,
                                 uint32_t       T,
                                 uint32_t       n_comp,
                                 uint32_t       n_keep,
                                 uint32_t       k_out,
                                 bool           compact_kv,
                                 void          *stream);

/* CSA2 + SWA Sparse Attention (64 Q heads, 1 KV head, head_dim = 512, attn_sinks[64]):
 * Attends jointly in one softmax over:
 *   1. Raw SWA window: positions [max(0, pos - 127), pos] read from raw_kv_ring_f16[p % raw_ring_cap]
 *   2. Compressed rows (when ratio > 0): up to `k_sel` picks from `topk_idx_TxK` (or dense [0..n_vis)
 *      if topk_idx_TxK == NULL), read from comp_kv_cache (FP16 or NVFP4), masked to < n_vis(pos)
 *   3. Attention sinks: `sinks_64[h]` (logit with zero value row).
 * Uses split-K F32 kernel for T <= 16 and RDNA3.5 WMMA F16 kernel for T > 16.
 * `splitk_scratch`: at least T * 64 * 16 * 514 floats (~8.5 MiB at T=1, ~136 MiB at T=16; unused for T > 16). */
bool ds41_rocm_sparse_attn(float          *out_Tx64x512,
                           float          *splitk_scratch,
                           const float    *q_Tx64x512,
                           const uint16_t *raw_kv_ring_f16,
                           uint32_t        raw_ring_cap,
                           uint32_t        raw_valid_from,
                           const void     *comp_kv_cache_or_null,
                           const int32_t  *topk_idx_TxK_or_null,
                           uint32_t        k_sel,
                           const float    *sinks_64,
                           uint32_t        pos0,
                           uint32_t        T,
                           uint32_t        ratio,
                           bool            compact_kv,
                           void           *stream);

/* ---- MoE Router, Clamped SwiGLU & MXFP4 Routed Experts ---- */

/* Exact DS4.1 sqrt(softplus(x)) + exp_probs_b top-6 router with unbiased weight norm * 1.5. */
bool ds41_rocm_router_sqrtsoftplus_topk(uint16_t    *out_ids_TxK,
                                        float       *out_weights_TxK,
                                        const float *logits_TxE,
                                        const float *exp_probs_b_E,
                                        uint32_t     T,
                                        uint32_t     n_experts,
                                        uint32_t     top_k,
                                        float        weight_scale,
                                        void        *stream);

/* Clamped SwiGLU (exact ggml_swiglu_clamp): silu(min(gate, limit)) * clamp(up, -limit, limit). */
bool ds41_rocm_swiglu_clamp_f32(float       *out_f32,
                                const float *gate_f32,
                                const float *up_f32,
                                uint64_t     count,
                                float        limit,
                                void        *stream);

/* Decode (T = 1) fused Q8_0 gate+up GEMV with clamped SwiGLU -> out_f32[rows]. */
bool ds41_rocm_q8_0_gate_up_swiglu_decode_f32(float       *out_f32,
                                              const void  *w_gate_q8_0,
                                              const void  *w_up_q8_0,
                                              const float *in_f32,
                                              uint32_t     rows,
                                              uint32_t     cols,
                                              float        clamp_limit,
                                              void        *stream);

/* Multi-token (1 <= T <= 8) weight-reusing exact F32 fused Q8_0 gate+up + clamped SwiGLU. */
bool ds41_rocm_q8_0_gate_up_swiglu_f32(float       *out_TxR,
                                       const void  *w_gate_q8_0,
                                       const void  *w_up_q8_0,
                                       const float *in_TxC,
                                       uint32_t     T,
                                       uint32_t     rows,
                                       uint32_t     cols,
                                       float        clamp_limit,
                                       void        *stream);

/* Decode (T = 1) fused MXFP4 gate+up GEMV with clamped SwiGLU -> inter_f32[2304]. */
bool ds41_rocm_mxfp4_gate_up_swiglu_decode_f32(float         *inter_f32,
                                               const uint8_t *gate_packed,
                                               const uint8_t *gate_scales,
                                               const uint8_t *up_packed,
                                               const uint8_t *up_scales,
                                               const float   *input_f32,
                                               uint32_t       inter_dim,
                                               uint32_t       hidden_dim,
                                               float          clamp_limit,
                                               void          *stream);

/* Decode (T = 1) MXFP4 down GEMV writing weight * dot(W, inter) -> dst_slot_f32[5120]. */
bool ds41_rocm_mxfp4_down_decode_f32(float         *dst_slot_f32,
                                     const uint8_t *down_packed,
                                     const uint8_t *down_scales,
                                     const float   *inter_f32,
                                     uint32_t       hidden_dim,
                                     uint32_t       inter_dim,
                                     float          weight,
                                     void          *stream);

/* Decode (T = 1) 2D-batched MXFP4 gate+up+clamped-SwiGLU + down for up to 6 hit experts in 2 launches! */
bool ds41_rocm_mxfp4_decode_batch_f32(float         *inter_KxI,
                                      float         *moe_slots_KxH,
                                      const uint8_t *expert_pool,
                                      const float   *input_f32,
                                      const uint32_t *pool_slots,
                                      const uint32_t *out_ranks,
                                      const float    *weights,
                                      uint32_t        n_experts,
                                      float           clamp_limit,
                                      void           *stream);

/* Multi-token verify (1 <= m <= 8 tokens per expert) bit-exact F32 MXFP4 gate+up+SwiGLU + down.
 * Reads each unique expert's MXFP4 weights ONCE across all m routed tokens; buckets by m so
 * accumulators stay in registers with zero spills and bit-identical results to T=1 decode. */
bool ds41_rocm_mxfp4_verify_f32_batch(float                    *inter_f32,
                                      float                    *dst_slots_f32,
                                      const uint8_t            *expert_pool,
                                      const float              *input_TxH_f32,
                                      const uint32_t           *tok_idx_dev,
                                      const uint32_t           *dst_slot_dev,
                                      const float              *wt_dev,
                                      const ds41_wmma_moe_item *items_host,
                                      uint32_t                  n_experts,
                                      float                     clamp_limit,
                                      void                     *stream);

/* 2D-batched pure-VALU zero-spill RDNA3.5 MXFP4 WMMA for prefill routed experts:
 *   Pass A (fused): gather input_bf16[tok_idx] -> GATE + UP MXFP4 WMMA -> clamped SwiGLU -> inter_bf16[m, 2304]
 *   Pass B:         inter_bf16[m, 2304] -> DOWN MXFP4 WMMA -> wt * out scattered into dst_slots_f32[dst_slot, 5120].
 * Supports up to DS41_WMMA_MOE_MAX_BATCH (32) experts per launch. */
bool ds41_rocm_mxfp4_swiglu_wmma_batch(uint16_t                 *inter_bf16,
                                       float                    *dst_slots_f32,
                                       const uint8_t            *expert_pool,
                                       const uint16_t           *input_TxH_bf16,
                                       const uint32_t           *tok_idx_dev,
                                       const uint32_t           *dst_slot_dev,
                                       const float              *wt_dev,
                                       const ds41_wmma_moe_item *items_host,
                                       uint32_t                  n_experts,
                                       uint32_t                  max_m,
                                       float                     clamp_limit,
                                       void                     *stream);

/* Deterministic MoE combine + add shared expert:
 * out[t, d] = shared[t, d] + sum_{k=0..top_k-1} moe_slots[t, k, d]. */
bool ds41_rocm_moe_reduce_add_shared_f32(float       *out_TxH,
                                         const float *moe_slots_TxKxH,
                                         const float *shared_TxH,
                                         uint32_t     T,
                                         uint32_t     top_k,
                                         uint32_t     hidden_dim,
                                         void        *stream);

/* Fallback GPU unpack of raw GGUF MXFP4 expert (3 interleaved matrices) -> canonical 6-plane OCP slot. */
bool ds41_rocm_gguf_mxfp4_unpack_ocp(uint8_t       *dst_slot,
                                     const uint8_t *raw_gate_gguf,
                                     const uint8_t *raw_up_gguf,
                                     const uint8_t *raw_down_gguf,
                                     void          *stream);

#ifdef __cplusplus
}
#endif

#endif

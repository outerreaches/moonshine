#ifndef ERGO_ROCM_OPS_H
#define ERGO_ROCM_OPS_H

#include "ergo_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ROCm/HIP kernels specific to Amazon-FMR/Ergo on gfx1151.
 * Standard MXFP4 and BF16 matrix operations reuse k3_rocm_ops.h unmodified:
 *   - k3_rocm_mxfp4_gemv_bf16 / k3_rocm_mxfp4_gemm_bf16 (routed experts)
 *   - k3_rocm_bf16_gemv_bf16  / k3_rocm_bf16_gemm_bf16  (wqkv, wo, L0, shared)
 *   - k3_rocm_bf16_gemv_f32                             (router, lm_head)
 *
 * All pointer arguments are device pointers; stream is an opaque hipStream_t.
 */

bool ergo_rocm_rmsnorm_f32(float       *out_f32,
                           const float *x_f32,
                           const float *weight_f32,
                           uint32_t     rows,
                           uint32_t     dim,
                           float        eps,
                           void        *stream);

bool ergo_rocm_rmsnorm_f32_to_bf16(uint16_t    *out_bf16,
                                   const float *x_f32,
                                   const float *weight_f32,
                                   uint32_t     rows,
                                   uint32_t     dim,
                                   float        eps,
                                   void        *stream);

/* Fused post-branch RMSNorm + variance-preserving FP32 residual blend:
 *   normed = rmsnorm_f32(branch_bf16, post_norm_w, eps)
 *   residual_f32 = branch_coeff * normed + residual_coeff * residual_f32 */
bool ergo_rocm_post_norm_residual_blend(float          *residual_f32,
                                        const uint16_t *branch_bf16,
                                        const float    *post_norm_w_f32,
                                        const float    *branch_coeff_f32,
                                        const float    *residual_coeff_f32,
                                        uint32_t        rows,
                                        uint32_t        dim,
                                        float           eps,
                                        void           *stream);

/* Fused QKV split + per-head F32 QK-RMSNorm + optional GPT-J interleaved RoPE.
 * qkv_in:  [num_tokens, 10240] BF16
 * q_out:   [num_tokens, 64, 128] BF16
 * k_out:   [num_tokens, 8, 128] BF16
 * v_out:   [num_tokens, 8, 128] BF16
 * cos_half / sin_half: [num_tokens, 64] F32 (ignored when apply_rope == false) */
bool ergo_rocm_qkv_norm_rope(uint16_t       *q_out,
                             uint16_t       *k_out,
                             uint16_t       *v_out,
                             const uint16_t *qkv_in,
                             const float    *q_norm_w,
                             const float    *k_norm_w,
                             const float    *cos_half,
                             const float    *sin_half,
                             bool            apply_rope,
                             uint32_t        num_tokens,
                             float           eps,
                             void           *stream);

/* TP-parameterized variants supporting arbitrary local (q_heads, kv_heads)
 * such as (32, 4) for TP=2 while keeping exact head_dim=128 and GQA 8:1. */
bool ergo_rocm_qkv_norm_rope_tp(uint16_t       *q_out,
                                uint16_t       *k_out,
                                uint16_t       *v_out,
                                const uint16_t *qkv_in,
                                const float    *q_norm_w,
                                const float    *k_norm_w,
                                const float    *cos_half,
                                const float    *sin_half,
                                bool            apply_rope,
                                uint32_t        num_tokens,
                                uint32_t        q_heads,
                                uint32_t        kv_heads,
                                float           eps,
                                void           *stream);

bool ergo_rocm_attention_decode_tp(uint16_t       *out_bf16,
                                   const uint16_t *q_bf16,
                                   const uint16_t *k_cache,
                                   const uint16_t *v_cache,
                                   const uint16_t *k_cur,
                                   const uint16_t *v_cur,
                                   float          *scratch_scores,
                                   uint32_t        kv_capacity,
                                   uint32_t        q_heads,
                                   uint32_t        kv_heads,
                                   bool            is_global,
                                   uint64_t        q_pos,
                                   void           *stream);

bool ergo_rocm_attention_prefill_tp(uint16_t       *out_bf16,
                                    const uint16_t *q_bf16,
                                    const uint16_t *k_cache,
                                    const uint16_t *v_cache,
                                    const uint16_t *k_chunk,
                                    const uint16_t *v_chunk,
                                    float          *scratch_scores,
                                    uint64_t        scratch_floats,
                                    uint32_t        kv_capacity,
                                    uint32_t        q_heads,
                                    uint32_t        kv_heads,
                                    bool            is_global,
                                    uint64_t        start_pos,
                                    uint32_t        num_tokens,
                                    void           *stream);

bool ergo_rocm_kv_write_chunk_tp(uint16_t       *k_cache,
                                 uint16_t       *v_cache,
                                 const uint16_t *k_chunk,
                                 const uint16_t *v_chunk,
                                 uint32_t        kv_capacity,
                                 uint32_t        kv_heads,
                                 bool            is_global,
                                 uint64_t        start_pos,
                                 uint32_t        num_tokens,
                                 void           *stream);

/* Exact GQA decode attention (64 Q / 8 KV / 128 dim, SWA-512 ring or global).
 * k_cache / v_cache: device pointers to this layer's KV buffer of `kv_capacity` slots
 *   (512 for local SWA ring, max_context for global).
 * k_cur / v_cur: uncommitted candidate K/V for position `q_pos`.
 * scratch_scores: device F32 scratch with at least 64 * active_span floats. */
bool ergo_rocm_attention_decode(uint16_t       *out_bf16,
                                const uint16_t *q_bf16,
                                const uint16_t *k_cache,
                                const uint16_t *v_cache,
                                const uint16_t *k_cur,
                                const uint16_t *v_cur,
                                float          *scratch_scores,
                                uint32_t        kv_capacity,
                                bool            is_global,
                                uint64_t        q_pos,
                                void           *stream);

/* Exact GQA prefill attention over `num_tokens` starting at `start_pos`.
 * Reads committed keys (< start_pos) from k_cache/v_cache and uncommitted
 * keys ([start_pos, start_pos + num_tokens)) from k_chunk/v_chunk, so SWA
 * ring slots are never clobbered before attention completes.
 * Dynamically sub-batches inside `scratch_floats` floats (minimum
 * 64 * max_span_of_final_token) so memory stays bounded even at 128K+.
 * Bit-identical to sequential ergo_rocm_attention_decode. */
bool ergo_rocm_attention_prefill(uint16_t       *out_bf16,
                                 const uint16_t *q_bf16,
                                 const uint16_t *k_cache,
                                 const uint16_t *v_cache,
                                 const uint16_t *k_chunk,
                                 const uint16_t *v_chunk,
                                 float          *scratch_scores,
                                 uint64_t        scratch_floats,
                                 uint32_t        kv_capacity,
                                 bool            is_global,
                                 uint64_t        start_pos,
                                 uint32_t        num_tokens,
                                 void           *stream);

/* Write [num_tokens, 8, 128] BF16 K/V chunk into KV cache at start_pos. */
bool ergo_rocm_kv_write_chunk(uint16_t       *k_cache,
                              uint16_t       *v_cache,
                              const uint16_t *k_chunk,
                              const uint16_t *v_chunk,
                              uint32_t        kv_capacity,
                              bool            is_global,
                              uint64_t        start_pos,
                              uint32_t        num_tokens,
                              void           *stream);

bool ergo_rocm_relu2_bf16(uint16_t       *out_bf16,
                          const uint16_t *x_bf16,
                          uint64_t        count,
                          void           *stream);

bool ergo_rocm_zero_f32(float    *dst,
                        uint64_t  count,
                        void     *stream);

/* Exact DeepSeek-style sigmoid top-k router (ascending ID output order). */
bool ergo_rocm_router_topk(uint32_t    *expert_ids,
                           float       *expert_weights,
                           const float *router_logits,
                           const float *router_bias,
                           uint32_t     num_tokens,
                           uint32_t     num_experts,
                           uint32_t     top_k,
                           float        scaling_factor,
                           bool         round_weights_bf16,
                           void        *stream);

/* Fused per-expert output RMSNorm -> BF16 round -> weighted F32 accumulate. */
bool ergo_rocm_expert_norm_accum_f32(float          *accum_f32,
                                     const uint16_t *expert_out_bf16,
                                     const float    *expert_norm_scale_f32,
                                     float           route_weight,
                                     uint32_t        dim,
                                     float           eps,
                                     void           *stream);

/* Shared expert RMSNorm -> BF16 round + routed_accum BF16 round -> sum BF16. */
bool ergo_rocm_shared_norm_add_bf16(uint16_t       *out_bf16,
                                    const float    *routed_accum_f32,
                                    const uint16_t *shared_out_bf16,
                                    const float    *shared_norm_scale_f32,
                                    uint32_t        rows,
                                    uint32_t        dim,
                                    float           eps,
                                    void           *stream);

/* Exact ordered BF16 GEMV -> F32 (matches CPU dot order for router logits). */
bool ergo_rocm_ordered_bf16_gemv_f32(float          *out_f32,
                                     const uint16_t *weights_bf16,
                                     const uint16_t *input_bf16,
                                     uint32_t        rows,
                                     uint32_t        cols,
                                     void           *stream);

/* Exact batched ordered BF16 GEMM -> F32 (bit-identical to ordered_bf16_gemv_f32). */
bool ergo_rocm_ordered_bf16_gemm_f32(float          *out_f32,
                                     const uint16_t *weights_bf16,
                                     const uint16_t *input_bf16,
                                     uint32_t        num_tokens,
                                     uint32_t        rows,
                                     uint32_t        cols,
                                     void           *stream);

/* Scatter [hit_count, dim] BF16 expert down_proj outputs into canonical
 * [num_tokens, top_k, dim] slot buffer at (tok_ids[h], rank_ids[h]). */
bool ergo_rocm_scatter_expert_slots_bf16(uint16_t       *dst_slots,
                                         const uint16_t *src_rows,
                                         const uint32_t *tok_ids,
                                         const uint32_t *rank_ids,
                                         uint32_t        hit_count,
                                         uint32_t        top_k,
                                         uint32_t        dim,
                                         void           *stream);

/* Fused canonical-order MoE combine + shared expert output norm + sum:
 * For each token t in 0..num_tokens-1:
 *   1. For rank k = 0..top_k-1 in exact ascending order:
 *        e = expert_ids[t, k], w = expert_weights[t, k]
 *        acc += bf16(rmsnorm(expert_slots[t, k], expert_norm_scales[e], eps)) * w
 *   2. out[t] = bf16(bf16(acc) + bf16(rmsnorm(shared_out[t], shared_norm_scale, eps)))
 * Replaces 10 kernel launches with 1 and guarantees order-independent bit-identity. */
bool ergo_rocm_experts_reduce_and_add_shared_bf16(
    uint16_t       *out_bf16,
    const uint16_t *expert_slots_bf16,
    const uint32_t *expert_ids,
    const float    *expert_weights,
    const float    *expert_norm_scales_f32,
    const uint16_t *shared_out_bf16,
    const float    *shared_norm_scale_f32,
    uint32_t        num_tokens,
    uint32_t        top_k,
    uint32_t        dim,
    float           eps,
    void           *stream);

/* Greedy F32 argmax with exact lower-ID tie break. */
bool ergo_rocm_argmax_f32(uint32_t    *out_id,
                          float       *out_val,
                          const float *logits,
                          uint32_t     count,
                          void        *stream);

/* RDNA 3.5 (gfx1151) WMMA 16x16x16 BF16->F32 prefill GEMMs (cols % 128 == 0 for Q8,
 * cols % 64 == 0 for MXFP4). Measured 6.0x faster on Q8_128 (cos=0.9999968) and
 * 1.4-1.6x faster on MXFP4 (cos=1.0000000) vs scalar VALU tiled GEMMs. */
bool ergo_rocm_q8_128_gemm_wmma_bf16(void       *out_bf16,
                                     const void *q8_weights,
                                     const void *q8_scales,
                                     const void *input_bf16,
                                     uint32_t    num_tokens,
                                     uint32_t    rows,
                                     uint32_t    cols,
                                     void       *stream);

bool ergo_rocm_mxfp4_gemm_wmma_bf16(void       *out_bf16,
                                    const void *packed,
                                    const void *scales,
                                    const void *input_bf16,
                                    uint32_t    num_tokens,
                                    uint32_t    rows,
                                    uint32_t    cols,
                                    void       *stream);

#define ERGO_WMMA_MOE_MAX_BATCH 32u

typedef struct {
    uint32_t slot;        /* expert_pool slot index */
    uint32_t count;       /* m = tokens routed to this expert (>= 1) */
    uint32_t assign_off;  /* offset in tok_idx_dev / dst_slot_dev / wt_dev */
    uint32_t inter_off;   /* row offset in inter_bf16 scratch */
} ergo_wmma_moe_item;

/* 2D-batched fused bit-exact MXFP4 WMMA MoE (gather + UP + BF16-rounded ReLU^2 clamp +
 * DOWN + BF16-rounded weighted scatter to F32 slots). Uses 16x64 w2 (max_m<=16),
 * 32x64 w4 (max_m<=32), or 64x128 w8 (max_m>32) across grid.z=n_experts. */
bool ergo_rocm_mxfp4_wmma_moe_batch(void                     *inter_bf16,
                                    float                    *latent_accum_f32,
                                    const void               *expert_pool,
                                    const void               *latent_in_bf16,
                                    const uint32_t           *tok_idx_dev,
                                    const uint32_t           *dst_slot_dev,
                                    const float              *wt_dev,
                                    const ergo_wmma_moe_item *items_host,
                                    uint32_t                  n_experts,
                                    uint32_t                  max_m,
                                    uint32_t                  latent_dim,
                                    uint32_t                  inter_dim,
                                    uint64_t                  expert_stride_bytes,
                                    uint64_t                  up_scale_off,
                                    uint64_t                  down_packed_off,
                                    uint64_t                  down_scale_off,
                                    float                     relu_clamp,
                                    void                     *stream);

/* Optimized gfx1151 wave32-shuffle MXFP4 decode GEMV (128 threads/row, factored
 * E8M0 scale, optional fused BF16-rounded ReLU^2). Bit-exact reduction tree. */
bool ergo_rocm_mxfp4_gemv_bf16_opt(void       *out_bf16,
                                   const void *packed,
                                   const void *scales,
                                   const void *input_bf16,
                                   uint32_t    rows,
                                   uint32_t    cols,
                                   bool        fuse_relu2,
                                   void       *stream);

/* Fused TP=2 BF16 all-reduce sum + post-norm + orthogonal residual blend:
 *   branch = bf16(f32(a) + f32(b)), then exact ergo_rocm_post_norm_residual_blend.
 * Bit-identical to k3_rocm_add_bf16 + ergo_rocm_post_norm_residual_blend. */
bool ergo_rocm_add_post_norm_residual_blend(float          *residual_f32,
                                            const uint16_t *a_bf16,
                                            const uint16_t *b_bf16,
                                            const float    *post_norm_w_f32,
                                            const float    *branch_coeff_f32,
                                            const float    *residual_coeff_f32,
                                            uint32_t        rows,
                                            uint32_t        dim,
                                            float           eps,
                                            void           *stream);

#ifdef __cplusplus
}
#endif

#endif

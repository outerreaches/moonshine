#ifndef ERGO_OPS_H
#define ERGO_OPS_H

#include "ergo_architecture.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * M1 numerical precision contract for Amazon-FMR/Ergo (CPU reference).
 * Compiled with -fno-fast-math so IEEE-754 RNE, subnormals, and 1e-12
 * RMSNorm epsilon behave identically to PyTorch / HuggingFace modeling_ergo.py.
 */

/* Exact IEEE-754 BF16 <-> F32 conversion (round-to-nearest-even). */
float    ergo_bf16_to_f32(uint16_t bits);
uint16_t ergo_f32_to_bf16_rne(float value);
uint16_t ergo_f64_to_bf16_rne(double value);

/* OCP MXFP4 (E2M1 low-nibble-first, UE8M0 bias-127, group-32) scalar helpers. */
float ergo_e8m0_to_f32(uint8_t exponent);
float ergo_e2m1_to_f32(uint8_t nibble);

/* Dequantize one row of `cols` MXFP4 weights (cols multiple of 32) to F32. */
void ergo_mxfp4_dequant_row(float         *out,
                            const uint8_t *packed_row,
                            const uint8_t *scale_row,
                            uint32_t       cols);

/* MXFP4 GEMV: y[rows] (BF16) = W_mxfp4[rows, cols] * x[cols] (BF16).
 * Accumulates in F32 (matching k3_rocm_mxfp4_gemv_bf16) and rounds RNE to BF16. */
void ergo_mxfp4_gemv_bf16(uint16_t       *y,
                          const uint8_t  *packed,
                          const uint8_t  *scales,
                          const uint16_t *x,
                          uint32_t        rows,
                          uint32_t        cols);

/* Exact float64 single-step RNE oracle for MXFP4 GEMV (zero double rounding). */
void ergo_mxfp4_gemv_bf16_f64_oracle(uint16_t       *y,
                                     const uint8_t  *packed,
                                     const uint8_t  *scales,
                                     const uint16_t *x,
                                     uint32_t        rows,
                                     uint32_t        cols);

/* BF16 GEMV: y[rows] = W[rows, cols] * x[cols], F32 accumulation. */
void ergo_bf16_gemv_bf16(uint16_t       *y,
                         const uint16_t *w,
                         const uint16_t *x,
                         uint32_t        rows,
                         uint32_t        cols);

void ergo_bf16_gemv_f32(float          *y,
                        const uint16_t *w,
                        const uint16_t *x,
                        uint32_t        rows,
                        uint32_t        cols);

/* RMSNorm computed in F32 with F32 weight and eps=1e-12. */
void ergo_rmsnorm_f32(float       *out,
                      const float *x,
                      const float *weight,
                      uint32_t     dim,
                      float        eps);

void ergo_rmsnorm_f32_to_bf16(uint16_t    *out,
                              const float *x,
                              const float *weight,
                              uint32_t     dim,
                              float        eps);

void ergo_rmsnorm_bf16_to_f32(float          *out,
                              const uint16_t *x,
                              const float    *weight,
                              uint32_t        dim,
                              float           eps);

void ergo_rmsnorm_bf16_to_bf16(uint16_t       *out,
                               const uint16_t *x,
                               const float    *weight,
                               uint32_t        dim,
                               float           eps);

/* Variance-preserving orthogonal residual gate (ErgoResidualGate):
 *   branch_coeff   = sigmoid(scale)
 *   residual_coeff = sqrt(1 + branch_coeff) * exp(-0.5 * softplus(scale))
 *                  = sqrt(1 - branch_coeff^2) stably across all scales. */
void ergo_residual_gate_prepare(float       *branch_coeff,
                                float       *residual_coeff,
                                const float *scale,
                                uint32_t     dim);

void ergo_residual_gate_apply(float       *out_residual,
                              const float *normed_branch,
                              const float *residual,
                              const float *branch_coeff,
                              const float *residual_coeff,
                              uint32_t     dim);

/* GPT-J interleaved RoPE with float64 phase computation (theta=1e6, head_dim=128). */
void ergo_rope_inv_freq(float inv_freq[ERGO_HEAD_DIM / 2u]);

void ergo_rope_cos_sin(float        cos_half[ERGO_HEAD_DIM / 2u],
                       float        sin_half[ERGO_HEAD_DIM / 2u],
                       const float  inv_freq[ERGO_HEAD_DIM / 2u],
                       uint64_t     position);

/* Apply GPT-J interleaved RoPE in F32 to `num_heads` contiguous BF16 heads. */
void ergo_rope_apply_gptj_bf16(uint16_t    *heads,
                               uint32_t     num_heads,
                               const float  cos_half[ERGO_HEAD_DIM / 2u],
                               const float  sin_half[ERGO_HEAD_DIM / 2u]);

/* Non-gated ReLU^2 activation in BF16 (via F32 square, RNE to BF16). */
void ergo_relu2_bf16(uint16_t       *out,
                     const uint16_t *x,
                     uint32_t        count);

/*
 * DeepSeek-style sigmoid top-k router matching modeling_ergo.py:
 *   scores  = sigmoid(logits)
 *   topk    = argtopk(scores + router_bias, k)
 *   weights = (scores[topk] / (sum + 1e-20)) * scaling_factor
 * When round_weights_bf16 is true, rounds weights through BF16 (matching
 * modeling_ergo.py:405 `topk_weights.to(hidden_states.dtype).float()`).
 * Returned expert_ids are sorted in ascending order (with paired weights) for
 * canonical accumulation.
 */
void ergo_router_topk(uint32_t    *expert_ids,
                      float       *expert_weights,
                      const float *router_logits,
                      const float *router_bias,
                      uint32_t     num_experts,
                      uint32_t     top_k,
                      float        scaling_factor,
                      bool         round_weights_bf16);

#ifdef __cplusplus
}
#endif

#endif

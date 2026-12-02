#include "ergo_ops.h"

#include <math.h>
#include <string.h>

float ergo_bf16_to_f32(uint16_t bits)
{
    const uint32_t u = (uint32_t)bits << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof f);
    return f;
}

uint16_t ergo_f32_to_bf16_rne(float value)
{
    uint32_t u = 0u;
    memcpy(&u, &value, sizeof u);
    const uint32_t exp = u & UINT32_C(0x7F800000);
    const uint32_t frac = u & UINT32_C(0x007FFFFF);
    if (exp == UINT32_C(0x7F800000)) {
        /* Preserve Inf; quiet NaN. */
        if (frac != 0u) {
            return (uint16_t)((u >> 16u) | 0x0040u);
        }
        return (uint16_t)(u >> 16u);
    }
    const uint32_t rounding_bias = UINT32_C(0x00007FFF) + ((u >> 16u) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16u);
}

/* Single-step double -> BF16 round-to-nearest-even (zero double rounding). */
uint16_t ergo_f64_to_bf16_rne(double value)
{
    uint64_t u = 0u;
    memcpy(&u, &value, sizeof u);
    const uint32_t sign = (uint32_t)(u >> 63u);
    const int32_t exp64 = (int32_t)((u >> 52u) & UINT64_C(0x7FF));
    const uint64_t frac64 = u & UINT64_C(0x000FFFFFFFFFFFFF);

    if (exp64 == 0x7FF) {
        if (frac64 != 0u) {
            return (uint16_t)((sign << 15u) | 0x7FC0u);
        }
        return (uint16_t)((sign << 15u) | 0x7F80u);
    }
    if (exp64 == 0 && frac64 == 0u) {
        return (uint16_t)(sign << 15u);
    }

    int32_t unbiased = exp64 - 1023;
    uint64_t sig = (UINT64_C(1) << 52u) | frac64;
    if (exp64 == 0) {
        /* Subnormal double -> far below BF16 min subnormal (2^-133). */
        return (uint16_t)(sign << 15u);
    }

    int32_t exp_bf16 = unbiased + 127;
    if (exp_bf16 >= 255) {
        return (uint16_t)((sign << 15u) | 0x7F80u); /* Inf */
    }
    if (exp_bf16 > 0) {
        /* Normal BF16: keep top 8 bits of 53-bit significand (shift right 45). */
        const uint64_t shifted = sig >> 45u;
        const uint64_t rem = sig & ((UINT64_C(1) << 45u) - 1u);
        const uint64_t half = UINT64_C(1) << 44u;
        uint64_t rounded = shifted;
        if (rem > half || (rem == half && (shifted & 1u))) {
            rounded++;
            if (rounded == 256u) {
                rounded = 128u;
                exp_bf16++;
                if (exp_bf16 >= 255) {
                    return (uint16_t)((sign << 15u) | 0x7F80u);
                }
            }
        }
        return (uint16_t)((sign << 15u) | ((uint32_t)exp_bf16 << 7u) |
                          ((uint32_t)rounded & 0x7Fu));
    }

    /* Subnormal or underflow BF16: shift right by 45 + (1 - exp_bf16). */
    const int32_t shift = 45 + (1 - exp_bf16);
    if (shift > 54) {
        return (uint16_t)(sign << 15u);
    }
    const uint64_t shifted = (shift == 54) ? 0u : (sig >> (unsigned)shift);
    const uint64_t half = UINT64_C(1) << (unsigned)(shift - 1);
    const uint64_t mask = (UINT64_C(1) << (unsigned)shift) - 1u;
    const uint64_t rem = (shift == 54) ? sig : (sig & mask);
    uint64_t rounded = shifted;
    if (rem > half || (rem == half && (shifted & 1u))) {
        rounded++;
    }
    if (rounded >= 128u) {
        return (uint16_t)((sign << 15u) | (1u << 7u));
    }
    return (uint16_t)((sign << 15u) | ((uint32_t)rounded & 0x7Fu));
}

float ergo_e8m0_to_f32(uint8_t exponent)
{
    const uint32_t bits = exponent == 0u ? UINT32_C(0x00400000)
                                         : ((uint32_t)exponent << 23u);
    float f = 0.0f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

float ergo_e2m1_to_f32(uint8_t nibble)
{
    static const float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return lut[nibble & 0x0Fu];
}

void ergo_mxfp4_dequant_row(float         *out,
                            const uint8_t *packed_row,
                            const uint8_t *scale_row,
                            uint32_t       cols)
{
    const uint32_t groups = cols / ERGO_MXFP4_GROUP_SIZE;
    for (uint32_t g = 0u; g < groups; g++) {
        const float s = ergo_e8m0_to_f32(scale_row[g]);
        const uint8_t *p = packed_row + (size_t)g * 16u;
        float *dst = out + (size_t)g * 32u;
        for (uint32_t b = 0u; b < 16u; b++) {
            const uint8_t byte = p[b];
            dst[2u * b]      = ergo_e2m1_to_f32(byte & 0x0Fu) * s;
            dst[2u * b + 1u] = ergo_e2m1_to_f32(byte >> 4u)   * s;
        }
    }
}

void ergo_mxfp4_gemv_bf16(uint16_t       *y,
                          const uint8_t  *packed,
                          const uint8_t  *scales,
                          const uint16_t *x,
                          uint32_t        rows,
                          uint32_t        cols)
{
    const uint32_t groups = cols / ERGO_MXFP4_GROUP_SIZE;
    const size_t packed_stride = cols / 2u;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *pr = packed + (size_t)r * packed_stride;
        const uint8_t *sr = scales + (size_t)r * groups;
        float acc = 0.0f;
        for (uint32_t g = 0u; g < groups; g++) {
            const float s = ergo_e8m0_to_f32(sr[g]);
            const uint8_t *p = pr + (size_t)g * 16u;
            const uint16_t *xg = x + (size_t)g * 32u;
            for (uint32_t b = 0u; b < 16u; b++) {
                const uint8_t byte = p[b];
                acc += ergo_e2m1_to_f32(byte & 0x0Fu) * s *
                       ergo_bf16_to_f32(xg[2u * b]);
                acc += ergo_e2m1_to_f32(byte >> 4u) * s *
                       ergo_bf16_to_f32(xg[2u * b + 1u]);
            }
        }
        y[r] = ergo_f32_to_bf16_rne(acc);
    }
}

void ergo_mxfp4_gemv_bf16_f64_oracle(uint16_t       *y,
                                     const uint8_t  *packed,
                                     const uint8_t  *scales,
                                     const uint16_t *x,
                                     uint32_t        rows,
                                     uint32_t        cols)
{
    const uint32_t groups = cols / ERGO_MXFP4_GROUP_SIZE;
    const size_t packed_stride = cols / 2u;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *pr = packed + (size_t)r * packed_stride;
        const uint8_t *sr = scales + (size_t)r * groups;
        double acc = 0.0;
        for (uint32_t g = 0u; g < groups; g++) {
            const double s = (double)ergo_e8m0_to_f32(sr[g]);
            const uint8_t *p = pr + (size_t)g * 16u;
            const uint16_t *xg = x + (size_t)g * 32u;
            for (uint32_t b = 0u; b < 16u; b++) {
                const uint8_t byte = p[b];
                acc += (double)ergo_e2m1_to_f32(byte & 0x0Fu) * s *
                       (double)ergo_bf16_to_f32(xg[2u * b]);
                acc += (double)ergo_e2m1_to_f32(byte >> 4u) * s *
                       (double)ergo_bf16_to_f32(xg[2u * b + 1u]);
            }
        }
        y[r] = ergo_f64_to_bf16_rne(acc);
    }
}

void ergo_bf16_gemv_f32(float          *y,
                        const uint16_t *w,
                        const uint16_t *x,
                        uint32_t        rows,
                        uint32_t        cols)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const uint16_t *wr = w + (size_t)r * cols;
        float acc = 0.0f;
        for (uint32_t c = 0u; c < cols; c++) {
            acc += ergo_bf16_to_f32(wr[c]) * ergo_bf16_to_f32(x[c]);
        }
        y[r] = acc;
    }
}

void ergo_bf16_gemv_bf16(uint16_t       *y,
                         const uint16_t *w,
                         const uint16_t *x,
                         uint32_t        rows,
                         uint32_t        cols)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const uint16_t *wr = w + (size_t)r * cols;
        float acc = 0.0f;
        for (uint32_t c = 0u; c < cols; c++) {
            acc += ergo_bf16_to_f32(wr[c]) * ergo_bf16_to_f32(x[c]);
        }
        y[r] = ergo_f32_to_bf16_rne(acc);
    }
}

void ergo_rmsnorm_f32(float       *out,
                      const float *x,
                      const float *weight,
                      uint32_t     dim,
                      float        eps)
{
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        const double v = (double)x[i];
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / sqrtf((float)(sum_sq / (double)dim) + eps);
    for (uint32_t i = 0u; i < dim; i++) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void ergo_rmsnorm_f32_to_bf16(uint16_t    *out,
                              const float *x,
                              const float *weight,
                              uint32_t     dim,
                              float        eps)
{
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        const double v = (double)x[i];
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / sqrtf((float)(sum_sq / (double)dim) + eps);
    for (uint32_t i = 0u; i < dim; i++) {
        out[i] = ergo_f32_to_bf16_rne(x[i] * inv_rms * weight[i]);
    }
}

void ergo_rmsnorm_bf16_to_f32(float          *out,
                              const uint16_t *x,
                              const float    *weight,
                              uint32_t        dim,
                              float           eps)
{
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        const double v = (double)ergo_bf16_to_f32(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / sqrtf((float)(sum_sq / (double)dim) + eps);
    for (uint32_t i = 0u; i < dim; i++) {
        out[i] = ergo_bf16_to_f32(x[i]) * inv_rms * weight[i];
    }
}

void ergo_rmsnorm_bf16_to_bf16(uint16_t       *out,
                               const uint16_t *x,
                               const float    *weight,
                               uint32_t        dim,
                               float           eps)
{
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        const double v = (double)ergo_bf16_to_f32(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / sqrtf((float)(sum_sq / (double)dim) + eps);
    for (uint32_t i = 0u; i < dim; i++) {
        out[i] = ergo_f32_to_bf16_rne(ergo_bf16_to_f32(x[i]) * inv_rms * weight[i]);
    }
}

void ergo_residual_gate_prepare(float       *branch_coeff,
                                float       *residual_coeff,
                                const float *scale,
                                uint32_t     dim)
{
    for (uint32_t i = 0u; i < dim; i++) {
        const double w = (double)scale[i];
        const double b = 1.0 / (1.0 + exp(-w));
        const double softplus = w > 0.0 ? (w + log1p(exp(-w))) : log1p(exp(w));
        const double r = sqrt(1.0 + b) * exp(-0.5 * softplus);
        branch_coeff[i] = (float)b;
        residual_coeff[i] = (float)r;
    }
}

void ergo_residual_gate_apply(float       *out_residual,
                              const float *normed_branch,
                              const float *residual,
                              const float *branch_coeff,
                              const float *residual_coeff,
                              uint32_t     dim)
{
    for (uint32_t i = 0u; i < dim; i++) {
        out_residual[i] = branch_coeff[i] * normed_branch[i] +
                          residual_coeff[i] * residual[i];
    }
}

void ergo_rope_inv_freq(float inv_freq[ERGO_HEAD_DIM / 2u])
{
    /* Match HF ErgoRotaryEmbedding.compute_default_rope_parameters:
     * computed in float32, then promoted to float64 at position multiply. */
    for (uint32_t k = 0u; k < ERGO_HEAD_DIM / 2u; k++) {
        const float exp_arg = (float)(2u * k) / (float)ERGO_HEAD_DIM;
        inv_freq[k] = 1.0f / powf((float)ERGO_ROPE_THETA, exp_arg);
    }
}

void ergo_rope_cos_sin(float        cos_half[ERGO_HEAD_DIM / 2u],
                       float        sin_half[ERGO_HEAD_DIM / 2u],
                       const float  inv_freq[ERGO_HEAD_DIM / 2u],
                       uint64_t     position)
{
    const double pos = (double)position;
    for (uint32_t k = 0u; k < ERGO_HEAD_DIM / 2u; k++) {
        const double theta = pos * (double)inv_freq[k];
        cos_half[k] = (float)cos(theta);
        sin_half[k] = (float)sin(theta);
    }
}

void ergo_rope_apply_gptj_bf16(uint16_t    *heads,
                               uint32_t     num_heads,
                               const float  cos_half[ERGO_HEAD_DIM / 2u],
                               const float  sin_half[ERGO_HEAD_DIM / 2u])
{
    for (uint32_t h = 0u; h < num_heads; h++) {
        uint16_t *v = heads + (size_t)h * ERGO_HEAD_DIM;
        for (uint32_t k = 0u; k < ERGO_HEAD_DIM / 2u; k++) {
            const float x0 = ergo_bf16_to_f32(v[2u * k]);
            const float x1 = ergo_bf16_to_f32(v[2u * k + 1u]);
            const float c = cos_half[k];
            const float s = sin_half[k];
            v[2u * k]      = ergo_f32_to_bf16_rne(x0 * c - x1 * s);
            v[2u * k + 1u] = ergo_f32_to_bf16_rne(x1 * c + x0 * s);
        }
    }
}

void ergo_relu2_bf16(uint16_t       *out,
                     const uint16_t *x,
                     uint32_t        count)
{
    for (uint32_t i = 0u; i < count; i++) {
        const float v = ergo_bf16_to_f32(x[i]);
        out[i] = ergo_f32_to_bf16_rne(v > 0.0f ? (v * v) : 0.0f);
    }
}

void ergo_router_topk(uint32_t    *expert_ids,
                      float       *expert_weights,
                      const float *router_logits,
                      const float *router_bias,
                      uint32_t     num_experts,
                      uint32_t     top_k,
                      float        scaling_factor,
                      bool         round_weights_bf16)
{
    /* Select top_k by (sigmoid(logit) + bias), deterministic tie-break by smaller id. */
    float scores[ERGO_ROUTED_EXPERTS_PER_LAYER];
    float biased[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint8_t chosen[ERGO_ROUTED_EXPERTS_PER_LAYER];
    memset(chosen, 0, sizeof chosen);

    for (uint32_t e = 0u; e < num_experts; e++) {
        const float s = 1.0f / (1.0f + expf(-router_logits[e]));
        scores[e] = s;
        biased[e] = s + router_bias[e];
    }

    uint32_t ids[ERGO_EXPERTS_PER_TOKEN];
    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t best = 0u;
        bool have = false;
        for (uint32_t e = 0u; e < num_experts; e++) {
            if (chosen[e]) {
                continue;
            }
            if (!have || biased[e] > biased[best]) {
                best = e;
                have = true;
            }
        }
        chosen[best] = 1u;
        ids[k] = best;
    }

    /* Sort selected IDs ascending for canonical expert accumulation order. */
    for (uint32_t i = 1u; i < top_k; i++) {
        const uint32_t key = ids[i];
        uint32_t j = i;
        while (j > 0u && ids[j - 1u] > key) {
            ids[j] = ids[j - 1u];
            j--;
        }
        ids[j] = key;
    }

    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; k++) {
        sum += scores[ids[k]];
    }
    const float denom = sum + 1e-20f;
    for (uint32_t k = 0u; k < top_k; k++) {
        expert_ids[k] = ids[k];
        float w = (scores[ids[k]] / denom) * scaling_factor;
        if (round_weights_bf16) {
            w = ergo_bf16_to_f32(ergo_f32_to_bf16_rne(w));
        }
        expert_weights[k] = w;
    }
}

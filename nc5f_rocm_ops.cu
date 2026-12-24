#include "nc5f_rocm_ops.h"
#include "nc5f_architecture.h"

#include <hip/hip_runtime.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t bits)
{
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float value)
{
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
    }
    const uint32_t rounding = ((bits >> 16u) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((bits + rounding) >> 16u);
}

__device__ __forceinline__ float relu2_clamp16(float x, float limit)
{
    if (x <= 0.0f) return 0.0f;
    float y = limit * tanhf(x / limit);
    return y * y;
}

__device__ __forceinline__ float silu_f32(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x)
{
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __constant__ float kNc5fFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float e8m0_to_f32(uint8_t e)
{
    const uint32_t bits = (e == 0u) ? UINT32_C(0x00400000) : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dot8_fp4_bf16(uint32_t pk, uint4 in4)
{
    float s = 0.0f;
    s += kNc5fFp4Lut[ pk        & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.x & 0xffffu));
    s += kNc5fFp4Lut[(pk >>  4) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.x >> 16u));
    s += kNc5fFp4Lut[(pk >>  8) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.y & 0xffffu));
    s += kNc5fFp4Lut[(pk >> 12) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.y >> 16u));
    s += kNc5fFp4Lut[(pk >> 16) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.z & 0xffffu));
    s += kNc5fFp4Lut[(pk >> 20) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.z >> 16u));
    s += kNc5fFp4Lut[(pk >> 24) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.w & 0xffffu));
    s += kNc5fFp4Lut[(pk >> 28) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.w >> 16u));
    return s;
}

__device__ __forceinline__ uint4 load_u4_safe(const uint8_t *src)
{
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        return *reinterpret_cast<const uint4 *>(src);
    }
    const uint64_t *h = reinterpret_cast<const uint64_t *>(src);
    const uint64_t lo = h[0], hi = h[1];
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32u),
                      static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32u));
}

__device__ __forceinline__ float warp_sum32(float v)
{
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

/* 1. Embedding -> 3 identical F32 HC streams. */
__global__ void embed_init_hc_kernel(float          *streams,
                                     const uint16_t *embd,
                                     uint32_t        token_id,
                                     uint32_t        hidden)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float v = bf16_to_f32(embd[static_cast<uint64_t>(token_id) * hidden + i]);
    streams[i] = v;
    streams[hidden + i] = v;
    streams[2u * hidden + i] = v;
}

/* 2. HC Read (3 streams) + RMSNorm -> BF16 (+ optional F32). */
__global__ void hc_read_rmsnorm_kernel(uint16_t    *out_bf16,
                                       float       *out_f32,
                                       const float *streams,
                                       const float *hc_read,
                                       const float *norm_w,
                                       uint32_t     hidden,
                                       float        eps)
{
    __shared__ double s_red[256];
    const uint32_t tid = threadIdx.x;
    const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
    const float *s0 = streams;
    const float *s1 = streams + hidden;
    const float *s2 = streams + 2u * hidden;

    double local = 0.0;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        const float x = w0 * s0[i] + w1 * s1[i] + w2 * s2[i];
        local += static_cast<double>(x) * static_cast<double>(x);
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t w = 128u; w > 0u; w >>= 1u) {
        if (tid < w) s_red[tid] += s_red[tid + w];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(hidden)) + eps);
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        const float x = (w0 * s0[i] + w1 * s1[i] + w2 * s2[i]) * inv_rms * norm_w[i];
        out_bf16[i] = f32_to_bf16_rne(x);
        if (out_f32) out_f32[i] = x;
    }
}

/* 3. HC Mix + Write in-place on 3 F32 streams. */
__global__ void hc_write_bf16_kernel(float          *streams,
                                     const float    *hc_mix,
                                     const float    *hc_write,
                                     const uint16_t *update_bf16,
                                     uint32_t        hidden)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float x0 = streams[i];
    const float x1 = streams[hidden + i];
    const float x2 = streams[2u * hidden + i];
    const float u  = bf16_to_f32(update_bf16[i]);
    const float y0 = hc_mix[0] * x0 + hc_mix[1] * x1 + hc_mix[2] * x2 + hc_write[0] * u;
    const float y1 = hc_mix[3] * x0 + hc_mix[4] * x1 + hc_mix[5] * x2 + hc_write[1] * u;
    const float y2 = hc_mix[6] * x0 + hc_mix[7] * x1 + hc_mix[8] * x2 + hc_write[2] * u;
    streams[i] = y0;
    streams[hidden + i] = y1;
    streams[2u * hidden + i] = y2;
}

/* 4. In-place soft-clamped ReLU^2 on BF16. */
__global__ void relu2_clamp16_bf16_kernel(uint16_t *data, uint32_t count, float limit)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = bf16_to_f32(data[i]);
    data[i] = f32_to_bf16_rne(relu2_clamp16(x, limit));
}

/* 5. F32 RMSNorm -> BF16. */
__global__ void rmsnorm_f32_to_bf16_kernel(uint16_t    *out,
                                           const float *x,
                                           const float *w,
                                           uint32_t     dim,
                                           float        eps)
{
    __shared__ double s_red[256];
    const uint32_t tid = threadIdx.x;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        local += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(dim)) + eps);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out[i] = f32_to_bf16_rne(x[i] * inv_rms * w[i]);
    }
}

/* 6. BF16 add. */
__global__ void add_bf16_kernel(uint16_t *out, const uint16_t *a, const uint16_t *b, uint32_t count)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = f32_to_bf16_rne(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
}

/* 7. F32 matrix x BF16 vector -> F32 output (router & indexer.proj). */
__global__ __launch_bounds__(128)
void f32_gemv_bf16_in_kernel(float          *out,
                             const float    *weights,
                             const uint16_t *input,
                             uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *wrow = weights + static_cast<uint64_t>(row) * cols;
    float acc = 0.0f;
    for (uint32_t c = tid * 4u; c + 3u < cols; c += blockDim.x * 4u) {
        const float4 w4 = *reinterpret_cast<const float4 *>(wrow + c);
        const uint2  i2 = *reinterpret_cast<const uint2 *>(input + c);
        acc += w4.x * bf16_to_f32(static_cast<uint16_t>(i2.x & 0xffffu));
        acc += w4.y * bf16_to_f32(static_cast<uint16_t>(i2.x >> 16u));
        acc += w4.z * bf16_to_f32(static_cast<uint16_t>(i2.y & 0xffffu));
        acc += w4.w * bf16_to_f32(static_cast<uint16_t>(i2.y >> 16u));
    }
    acc = warp_sum32(acc);
    __shared__ float s_w[4];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        out[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

/* 8. Exact Flash top-K router (parallel 256-thread register-resident argmax, bit-exact tiebreak). */
__global__ __launch_bounds__(256)
void router_top10_f32_kernel(uint16_t    *out_ids,
                             float       *out_weights,
                             const float *logits,
                             const float *bias,
                             uint32_t     n_experts,
                             uint32_t     top_k,
                             float        scale)
{
    __shared__ float    s_val[8];
    __shared__ uint32_t s_idx[8];
    __shared__ uint32_t s_pick;
    __shared__ float    s_log[512];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (n_experts <= 512u) {
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 256u;
        float v0 = -FLT_MAX;
        float v1 = -FLT_MAX;
        if (i0 < n_experts) {
            const float lg = logits[i0];
            const float pr = 1.0f / (1.0f + expf(-lg));
            s_log[i0] = pr;
#if NC5F_ROUTER_BIAS_ON_LOGITS
            v0 = bias ? (lg + bias[i0]) : lg;
#else
            v0 = bias ? (pr + bias[i0]) : pr;
#endif
        }
        if (i1 < n_experts) {
            const float lg = logits[i1];
            const float pr = 1.0f / (1.0f + expf(-lg));
            s_log[i1] = pr;
#if NC5F_ROUTER_BIAS_ON_LOGITS
            v1 = bias ? (lg + bias[i1]) : lg;
#else
            v1 = bias ? (pr + bias[i1]) : pr;
#endif
        }
        __syncthreads();

        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = v0;
            uint32_t bi = i0;
            if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_xor(bv, d, 32);
                const uint32_t oi_l = __shfl_xor(bi, d, 32);
                if (ov > bv || (ov == bv && oi_l < bi)) { bv = ov; bi = oi_l; }
            }
            if (lane == 0u) { s_val[wid] = bv; s_idx[wid] = bi; }
            __syncthreads();
            if (wid == 0u) {
                float wv = (lane < 8u) ? s_val[lane] : -FLT_MAX;
                uint32_t wi = (lane < 8u) ? s_idx[lane] : 0xffffffffu;
                for (int d = 4; d > 0; d >>= 1) {
                    const float ov = __shfl_xor(wv, d, 32);
                    const uint32_t oi_l = __shfl_xor(wi, d, 32);
                    if (ov > wv || (ov == wv && oi_l < wi)) { wv = ov; wi = oi_l; }
                }
                if (lane == 0u) {
                    s_pick = wi;
                    out_ids[k] = static_cast<uint16_t>(wi);
                    const float prob = s_log[wi];
                    out_weights[k] = prob;
                    wsum += prob;
                }
            }
            __syncthreads();
            const uint32_t picked = s_pick;
            if (i0 == picked) v0 = -FLT_MAX;
            if (i1 == picked) v1 = -FLT_MAX;
        }
        if (tid == 0u) {
            const float norm = (wsum > 0.0f) ? (scale / wsum) : 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) out_weights[k] *= norm;
        }
        return;
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t best_i = 0u;
            float best_v = -FLT_MAX;
            for (uint32_t e = 0u; e < n_experts; ++e) {
                bool used = false;
                for (uint32_t p = 0u; p < k; ++p) if (out_ids[p] == e) { used = true; break; }
                if (used) continue;
#if NC5F_ROUTER_BIAS_ON_LOGITS
                const float v = bias ? (logits[e] + bias[e]) : logits[e];
#else
                const float p_e = 1.0f / (1.0f + expf(-logits[e]));
                const float v = bias ? (p_e + bias[e]) : p_e;
#endif
                if (v > best_v) { best_v = v; best_i = e; }
            }
            out_ids[k] = static_cast<uint16_t>(best_i);
            const float prob = 1.0f / (1.0f + expf(-logits[best_i]));
            out_weights[k] = prob;
            wsum += prob;
        }
        const float norm = (wsum > 0.0f) ? (scale / wsum) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) out_weights[k] *= norm;
    }
}

/* 9. OCP MXFP4 GEMV with optional fused relu(16 * tanh(x/16))^2. */
template <bool FuseClamp16>
__global__ __launch_bounds__(128)
void nc5f_mxfp4_gemv_kernel(uint16_t       *out,
                            const uint8_t  *packed,
                            const uint8_t  *scales,
                            const uint16_t *input,
                            uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t groups = cols >> 5;
    const uint8_t *pk_row = packed + static_cast<uint64_t>(row) * (cols >> 1);
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;

    float acc = 0.0f;
    for (uint32_t g = tid; g < groups; g += blockDim.x) {
        const uint4 pk = load_u4_safe(pk_row + static_cast<uint64_t>(g) * 16u);
        const uint4 *in_p = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(g) * 32u);
        float gs = dot8_fp4_bf16(pk.x, in_p[0])
                 + dot8_fp4_bf16(pk.y, in_p[1])
                 + dot8_fp4_bf16(pk.z, in_p[2])
                 + dot8_fp4_bf16(pk.w, in_p[3]);
        acc += gs * e8m0_to_f32(sc_row[g]);
    }
    acc = warp_sum32(acc);
    __shared__ float s_w[4];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if constexpr (FuseClamp16) {
            tot = relu2_clamp16(tot, NC5F_RELU_CLAMP);
        }
        out[row] = f32_to_bf16_rne(tot);
    }
}

/* 10. OCP MXFP4 GEMV weighted accumulate into F32 vector (down_exps). */
__global__ __launch_bounds__(128)
void nc5f_mxfp4_gemv_accum_f32_kernel(float          *accum,
                                      const uint8_t  *packed,
                                      const uint8_t  *scales,
                                      const uint16_t *input,
                                      uint32_t        cols,
                                      float           weight)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t groups = cols >> 5;
    const uint8_t *pk_row = packed + static_cast<uint64_t>(row) * (cols >> 1);
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;

    float acc = 0.0f;
    for (uint32_t g = tid; g < groups; g += blockDim.x) {
        const uint4 pk = load_u4_safe(pk_row + static_cast<uint64_t>(g) * 16u);
        const uint4 *in_p = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(g) * 32u);
        float gs = dot8_fp4_bf16(pk.x, in_p[0])
                 + dot8_fp4_bf16(pk.y, in_p[1])
                 + dot8_fp4_bf16(pk.z, in_p[2])
                 + dot8_fp4_bf16(pk.w, in_p[3]);
        acc += gs * e8m0_to_f32(sc_row[g]);
    }
    acc = warp_sum32(acc);
    __shared__ float s_w[4];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        accum[row] += weight * (s_w[0] + s_w[1] + s_w[2] + s_w[3]);
    }
}

/* 11. GPU GGUF MXFP4 -> OCP 4-plane unpack (fallback for non-MZG2 layers). */
__global__ void gguf_mxfp4_unpack_ocp_kernel(uint8_t       *out_packed,
                                             uint8_t       *out_scales,
                                             const uint8_t *raw_gguf,
                                             uint32_t       n_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint8_t *blk = raw_gguf + static_cast<uint64_t>(b) * 17u;
    out_scales[b] = blk[0];
    const uint8_t *qs = blk + 1u;
    uint8_t *dst = out_packed + static_cast<uint64_t>(b) * 16u;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint8_t e0 = qs[2u * k]      & 0x0fu;
        uint8_t e1 = qs[2u * k + 1u] & 0x0fu;
        if (e0 == 0x08u) e0 = 0u;
        if (e1 == 0x08u) e1 = 0u;
        dst[k] = static_cast<uint8_t>(e0 | (e1 << 4u));

        uint8_t h0 = (qs[2u * k]      >> 4u) & 0x0fu;
        uint8_t h1 = (qs[2u * k + 1u] >> 4u) & 0x0fu;
        if (h0 == 0x08u) h0 = 0u;
        if (h1 == 0x08u) h1 = 0u;
        dst[8u + k] = static_cast<uint8_t>(h0 | (h1 << 4u));
    }
}

/* 12. GDP fused causal Conv1d (K=4) + SiLU over 28,160 channels. */
__global__ void gdp_conv1d_silu_kernel(float          *conv_out,
                                       float          *conv_state,
                                       const uint16_t *q_bf16,
                                       const uint16_t *k_bf16,
                                       const uint16_t *v_bf16,
                                       const float    *conv_w)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= NC5F_GDP_CONV_CHANNELS) return;
    float cur = 0.0f;
    if (c < NC5F_GDP_Q_DIM) {
        cur = bf16_to_f32(q_bf16[c]);
    } else if (c < NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM) {
        cur = bf16_to_f32(k_bf16[c - NC5F_GDP_Q_DIM]);
    } else {
        cur = bf16_to_f32(v_bf16[c - NC5F_GDP_Q_DIM - NC5F_GDP_K_DIM]);
    }
    const float h0 = conv_state[c];
    const float h1 = conv_state[NC5F_GDP_CONV_CHANNELS + c];
    const float h2 = conv_state[2u * NC5F_GDP_CONV_CHANNELS + c];
    conv_state[c] = h1;
    conv_state[NC5F_GDP_CONV_CHANNELS + c] = h2;
    conv_state[2u * NC5F_GDP_CONV_CHANNELS + c] = cur;

    const float *w = conv_w + static_cast<uint64_t>(c) * 4u;
    const float sum = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
    conv_out[c] = silu_f32(sum);
}

/*
 * 13. GDP fused r=3 Householder Delta-Net step + SiLU gate + per-head RMSNorm + ssm_norm.
 * Grid: 40 blocks (one per head h=0..39), 256 threads/block (8 warps).
 * Each warp handles 8 v-columns (64 v-cols total across 8 warps), 4 lanes per v-column?
 * Even cleaner: 256 threads = 64 v-columns x 4 threads/col (each thread holds 32 of 128 d_rows).
 * Wait: 4 threads per col is intra-warp (stride 1 within 4-lane subgroup of a 32-lane wave)!
 * 8 columns per wave32 x 8 waves = 64 columns = ENTIRE HEAD IN ONE BLOCK!
 * Shared memory caches L2-normalized q[128] and k[3][128] (~2 KiB LDS)!
 */
__global__ __launch_bounds__(256)
void gdp_delta_step_kernel(uint16_t       *out_bf16,
                           float          *state,
                           const float    *conv_out,
                           const uint16_t *alpha_bf16,
                           const uint16_t *beta_bf16,
                           const uint16_t *gate_bf16,
                           const float    *ssm_a,
                           const float    *ssm_dt_bias,
                           const float    *ssm_norm,
                           float           decay_min,
                           float           rms_eps)
{
    const uint32_t h = blockIdx.x; /* 0..39 */
    const uint32_t tid = threadIdx.x;
    const uint32_t col = tid >> 2;       /* 0..63 (v column) */
    const uint32_t sub = tid & 3u;       /* 0..3  (lane within 4-lane col group) */

    __shared__ float sq[128];
    __shared__ float sk[3][128];
    __shared__ float sv[3][64];
    __shared__ float s_g0;
    __shared__ float s_beta[3];
    __shared__ float s_out[64];

    /* Load q[128] and k[0..2][128] into shared memory and L2-normalize (eps = 1e-6). */
    const float *q_src = conv_out + h * 128u;
    const float *k0_src = conv_out + NC5F_GDP_Q_DIM + (0u * NC5F_GDP_HEAD_COUNT + h) * 128u;
    const float *k1_src = conv_out + NC5F_GDP_Q_DIM + (1u * NC5F_GDP_HEAD_COUNT + h) * 128u;
    const float *k2_src = conv_out + NC5F_GDP_Q_DIM + (2u * NC5F_GDP_HEAD_COUNT + h) * 128u;
    const float *v0_src = conv_out + NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (0u * NC5F_GDP_HEAD_COUNT + h) * 64u;
    const float *v1_src = conv_out + NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (1u * NC5F_GDP_HEAD_COUNT + h) * 64u;
    const float *v2_src = conv_out + NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (2u * NC5F_GDP_HEAD_COUNT + h) * 64u;

    /* 4 waves (0..3) each L2-normalize one 128-element vector (q, k0, k1, k2) in parallel! */
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (wid < 4u) {
        const float *src = (wid == 0u) ? q_src : (wid == 1u ? k0_src : (wid == 2u ? k1_src : k2_src));
        float *dst = (wid == 0u) ? sq : sk[wid - 1u];
        float v0 = src[lane], v1 = src[lane + 32u], v2 = src[lane + 64u], v3 = src[lane + 96u];
        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        ss = warp_sum32(ss);
        /* Match build_gdn_l2_norm(x, 1e-6f): rms_norm(x, eps/n) / sqrt(n) == x / sqrt(sum(x^2) + eps). */
        const float inv = rsqrtf(ss + 1e-6f);
        dst[lane]       = v0 * inv;
        dst[lane + 32u] = v1 * inv;
        dst[lane + 64u] = v2 * inv;
        dst[lane + 96u] = v3 * inv;
    }
    if (tid < 64u) {
        sv[0][tid] = v0_src[tid];
        sv[1][tid] = v1_src[tid];
        sv[2][tid] = v2_src[tid];
    }
    if (tid == 0u) {
        float g = softplus_f32(bf16_to_f32(alpha_bf16[h]) + ssm_dt_bias[h]) * ssm_a[h];
        if (decay_min < 0.0f) {
            if (g < decay_min) g = decay_min;
            if (g > 0.0f) g = 0.0f;
        }
        s_g0 = expf(g);
        s_beta[0] = 1.0f / (1.0f + expf(-bf16_to_f32(beta_bf16[0u * NC5F_GDP_HEAD_COUNT + h])));
        s_beta[1] = 1.0f / (1.0f + expf(-bf16_to_f32(beta_bf16[1u * NC5F_GDP_HEAD_COUNT + h])));
        s_beta[2] = 1.0f / (1.0f + expf(-bf16_to_f32(beta_bf16[2u * NC5F_GDP_HEAD_COUNT + h])));
    }
    __syncthreads();

    /* Load state column S[h][col][0..127] into 32 registers per thread. */
    float *scol = state + (static_cast<uint64_t>(h) * 64u + col) * 128u;
    float sr[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        sr[r] = scol[r * 4 + static_cast<int>(sub)];
    }

    auto reduce4 = [](float v) -> float {
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        return v;
    };

    /* Step 0: apply decay g0 then Householder update 0. */
    {
        const float g0 = s_g0;
        const float b0 = s_beta[0];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv += sr[r] * sk[0][r * 4 + static_cast<int>(sub)];
        kv = reduce4(kv);
        const float delta = (sv[0][col] - g0 * kv) * b0;
#pragma unroll
        for (int r = 0; r < 32; ++r) sr[r] = g0 * sr[r] + sk[0][r * 4 + static_cast<int>(sub)] * delta;
    }
    /* Step 1: g = 1.0, Householder update 1. */
    {
        const float b1 = s_beta[1];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv += sr[r] * sk[1][r * 4 + static_cast<int>(sub)];
        kv = reduce4(kv);
        const float delta = (sv[1][col] - kv) * b1;
#pragma unroll
        for (int r = 0; r < 32; ++r) sr[r] += sk[1][r * 4 + static_cast<int>(sub)] * delta;
    }
    /* Step 2: g = 1.0, Householder update 2 + read out = (S^T q) / sqrt(128). */
    float attn_out = 0.0f;
    {
        const float b2 = s_beta[2];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv += sr[r] * sk[2][r * 4 + static_cast<int>(sub)];
        kv = reduce4(kv);
        const float delta = (sv[2][col] - kv) * b2;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int idx = r * 4 + static_cast<int>(sub);
            sr[r] += sk[2][idx] * delta;
            scol[idx] = sr[r];
            attn_out += sr[r] * sq[idx];
        }
        attn_out = reduce4(attn_out) * 0.08838834764831845f; /* 1 / sqrt(128) */
    }

    if (sub == 0u) {
        const float g_silu = silu_f32(bf16_to_f32(gate_bf16[h * 64u + col]));
        s_out[col] = attn_out * g_silu;
    }
    __syncthreads();

    /* Per-head RMSNorm across 64 cols + multiply by ssm_norm[h*64 + col] -> BF16. */
    if (tid < 64u) {
        __shared__ float s_sum2[2];
        const float val = s_out[tid];
        float wsum = warp_sum32(val * val);
        if ((tid & 31u) == 0u) s_sum2[tid >> 5] = wsum;
        __syncthreads();
        const float inv_rms = rsqrtf((s_sum2[0] + s_sum2[1]) * (1.0f / 64.0f) + rms_eps);
        out_bf16[h * 64u + tid] = f32_to_bf16_rne(val * inv_rms * ssm_norm[h * 64u + tid]);
    }
}

/* 14. Standard LayerNorm (mean + var + weight + bias) BF16 -> BF16. */
__global__ void layernorm_bf16_kernel(uint16_t       *out,
                                      const uint16_t *x,
                                      const float    *w,
                                      const float    *b,
                                      uint32_t        dim,
                                      float           eps)
{
    __shared__ double s_sum[256];
    __shared__ double s_sq[256];
    const uint32_t tid = threadIdx.x;
    double lsum = 0.0, lsq = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const double v = static_cast<double>(bf16_to_f32(x[i]));
        lsum += v;
        lsq += v * v;
    }
    s_sum[tid] = lsum;
    s_sq[tid] = lsq;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { s_sum[tid] += s_sum[tid + s]; s_sq[tid] += s_sq[tid + s]; }
        __syncthreads();
    }
    const double mean = s_sum[0] / static_cast<double>(dim);
    double var = s_sq[0] / static_cast<double>(dim) - mean * mean;
    if (var < 0.0) var = 0.0;
    const float inv_std = rsqrtf(static_cast<float>(var) + eps);
    const float mean_f = static_cast<float>(mean);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float y = (bf16_to_f32(x[i]) - mean_f) * inv_std * w[i] + b[i];
        out[i] = f32_to_bf16_rne(y);
    }
}

static __device__ __forceinline__ uint32_t dsa_phys_pos(const int32_t *block_table, uint32_t pos)
{
    if (!block_table) return pos;
    return (static_cast<uint32_t>(block_table[pos >> 8u]) << 8u) | (pos & 255u);
}

/* 15. DSA KV + Indexer-K append at `pos` (optional 256-tok paged block_table). */
__global__ void dsa_kv_append_kernel(uint16_t       *k_cache,
                                     uint16_t       *v_cache,
                                     uint16_t       *idx_k_cache,
                                     const uint16_t *k_in,
                                     const uint16_t *v_in,
                                     const uint16_t *idx_k_raw,
                                     const float    *idx_k_w,
                                     const float    *idx_k_b,
                                     uint32_t        pos,
                                     float           ln_eps,
                                     const int32_t  *block_table)
{
    const uint32_t tid = threadIdx.x; /* 256 threads */
    const uint32_t phys = dsa_phys_pos(block_table, pos);
    k_cache[static_cast<uint64_t>(phys) * 256u + tid] = k_in[tid];
    v_cache[static_cast<uint64_t>(phys) * 256u + tid] = v_in[tid];

    /* Compute LayerNorm over 128-dim idx_k using first 128 threads. */
    __shared__ float s_sum[4];
    __shared__ float s_sq[4];
    if (tid < 128u) {
        const float v = bf16_to_f32(idx_k_raw[tid]);
        float ws = warp_sum32(v);
        float wq = warp_sum32(v * v);
        if ((tid & 31u) == 0u) { s_sum[tid >> 5] = ws; s_sq[tid >> 5] = wq; }
    }
    __syncthreads();
    if (tid < 128u) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f) - mean * mean;
        if (var < 0.0f) var = 0.0f;
        const float inv = rsqrtf(var + ln_eps);
        const float v = bf16_to_f32(idx_k_raw[tid]);
        const float y = (v - mean) * inv * idx_k_w[tid] + idx_k_b[tid];
        idx_k_cache[static_cast<uint64_t>(phys) * 128u + tid] = f32_to_bf16_rne(y);
    }
}

/* 15b. Multi-slot DSA KV + Indexer-K append across B=1..4 independent slots in 1 launch. */
__global__ __launch_bounds__(256)
void dsa_kv_append_multislot_kernel(uint16_t                *k_cache,
                                    uint16_t                *v_cache,
                                    uint16_t                *idx_k_cache,
                                    const uint16_t          *k_all,
                                    const uint16_t          *v_all,
                                    const uint16_t          *idx_k_raw_all,
                                    const float             *idx_k_w,
                                    const float             *idx_k_b,
                                    float                    ln_eps,
                                    nc5f_multislot_dsa_desc  desc)
{
    const uint32_t b = blockIdx.x;
    if (b >= desc.B) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t phys = dsa_phys_pos(desc.block_table[b], desc.pos[b]);
    const uint16_t *k_in = k_all + static_cast<uint64_t>(b) * 256u;
    const uint16_t *v_in = v_all + static_cast<uint64_t>(b) * 256u;
    const uint16_t *idx_k_raw = idx_k_raw_all + static_cast<uint64_t>(b) * 128u;

    k_cache[static_cast<uint64_t>(phys) * 256u + tid] = k_in[tid];
    v_cache[static_cast<uint64_t>(phys) * 256u + tid] = v_in[tid];

    __shared__ float s_sum[4];
    __shared__ float s_sq[4];
    if (tid < 128u) {
        const float v = bf16_to_f32(idx_k_raw[tid]);
        float ws = warp_sum32(v);
        float wq = warp_sum32(v * v);
        if ((tid & 31u) == 0u) { s_sum[tid >> 5] = ws; s_sq[tid >> 5] = wq; }
    }
    __syncthreads();
    if (tid < 128u) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f) - mean * mean;
        if (var < 0.0f) var = 0.0f;
        const float inv = rsqrtf(var + ln_eps);
        const float v = bf16_to_f32(idx_k_raw[tid]);
        const float y = (v - mean) * inv * idx_k_w[tid] + idx_k_b[tid];
        idx_k_cache[static_cast<uint64_t>(phys) * 128u + tid] = f32_to_bf16_rne(y);
    }
}

#if defined(__gfx1103__) || defined(__gfx1151__)
#define NC5F_OPS_USE_DOT2_BF16 1
__device__ __forceinline__ float ops_dot2_bf16(uint32_t a, uint32_t b, float acc)
{
    float res;
    asm("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(res) : "v"(a), "v"(b), "v"(acc));
    return res;
}
#else
#define NC5F_OPS_USE_DOT2_BF16 0
#endif

__device__ __forceinline__ float ops_dot8_bf16_u4(uint4 q, uint4 k, float acc)
{
#if NC5F_OPS_USE_DOT2_BF16
    acc = ops_dot2_bf16(q.x, k.x, acc);
    acc = ops_dot2_bf16(q.y, k.y, acc);
    acc = ops_dot2_bf16(q.z, k.z, acc);
    acc = ops_dot2_bf16(q.w, k.w, acc);
#else
    acc = fmaf(__uint_as_float((q.x & 0xffffu) << 16u), __uint_as_float((k.x & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float( q.x & 0xffff0000u),     __uint_as_float( k.x & 0xffff0000u),     acc);
    acc = fmaf(__uint_as_float((q.y & 0xffffu) << 16u), __uint_as_float((k.y & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float( q.y & 0xffff0000u),     __uint_as_float( k.y & 0xffff0000u),     acc);
    acc = fmaf(__uint_as_float((q.z & 0xffffu) << 16u), __uint_as_float((k.z & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float( q.z & 0xffff0000u),     __uint_as_float( k.z & 0xffff0000u),     acc);
    acc = fmaf(__uint_as_float((q.w & 0xffffu) << 16u), __uint_as_float((k.w & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float( q.w & 0xffff0000u),     __uint_as_float( k.w & 0xffff0000u),     acc);
#endif
    return acc;
}

/*
 * 16. Unified tiled DSA Lightning Indexer scores (tile = 1..16 Nano / 1..8 Flash):
 * Reads k_idx_cache ONCE per tile (4 lanes/KV pos = 64 KV pos/block, 100% coalesced uint4),
 * broadcasts tile queries from LDS (<= 16 KiB, zero bank conflicts), and uses exact identical
 * 4-lane reduction across B=1, B=2..4 decode, and chunk prefill -> 0.000000 bit-exact!
 */
static constexpr uint32_t kDsaIdxMaxTile = (NC5F_DSA_INDEXER_HEADS <= 4u) ? 16u : 8u;

__global__ __launch_bounds__(256)
void dsa_indexer_scores_tile_kernel(float          *scores_tile,
                                    uint32_t        score_stride,
                                    const uint16_t *q_idx_sub,
                                    const uint16_t *k_cache,
                                    const float    *w_idx_sub,
                                    uint32_t        n_kv_first,
                                    uint32_t        tile,
                                    const int32_t  *block_table)
{
    constexpr uint32_t kIdxH = NC5F_DSA_INDEXER_HEADS;
    constexpr uint32_t kIdxQElems = kIdxH * NC5F_DSA_INDEXER_HEAD_DIM;
    __shared__ __align__(16) uint32_t sq[kDsaIdxMaxTile][kIdxH][64];
    __shared__ float                  sw[kDsaIdxMaxTile][kIdxH];

    const uint32_t tid = threadIdx.x;
    const uint32_t total_u32 = tile * kIdxH * 64u;
    const uint32_t *q_u32 = reinterpret_cast<const uint32_t *>(q_idx_sub);
    uint32_t *sq_flat = &sq[0][0][0];
    for (uint32_t i = tid; i < total_u32; i += 256u) {
        sq_flat[i] = q_u32[i];
    }
    const float inv_sqrt_q = rsqrtf(static_cast<float>(kIdxQElems));
    const uint32_t total_w = tile * kIdxH;
    for (uint32_t i = tid; i < total_w; i += 256u) {
        (&sw[0][0])[i] = w_idx_sub[i] * inv_sqrt_q;
    }
    __syncthreads();

    const uint32_t lane4 = tid & 3u;
    const uint32_t kv_local = tid >> 2;
    const uint32_t kv_base = blockIdx.x * 64u;
    const uint32_t kv = kv_base + kv_local;
    const uint32_t n_kv_max = n_kv_first + tile - 1u;
    if (kv >= n_kv_max) return;

    /* 256-token page aligns with 64-KV threadblock: 1 uniform page lookup per block! */
    const uint32_t phys_base = block_table
        ? ((static_cast<uint32_t>(block_table[kv_base >> 8u]) << 8u) | (kv_base & 255u))
        : kv_base;
    const uint32_t phys_kv = phys_base + kv_local;
    const uint4 *kp4 = reinterpret_cast<const uint4 *>(k_cache + static_cast<uint64_t>(phys_kv) * 128u);
    const uint4 k0 = kp4[lane4 + 0u];
    const uint4 k1 = kp4[lane4 + 4u];
    const uint4 k2 = kp4[lane4 + 8u];
    const uint4 k3 = kp4[lane4 + 12u];

    for (uint32_t dt = 0u; dt < tile; ++dt) {
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < kIdxH; ++h) {
            const uint4 *qp4 = reinterpret_cast<const uint4 *>(sq[dt][h]);
            float d = 0.0f;
            d = ops_dot8_bf16_u4(qp4[lane4 + 0u],  k0, d);
            d = ops_dot8_bf16_u4(qp4[lane4 + 4u],  k1, d);
            d = ops_dot8_bf16_u4(qp4[lane4 + 8u],  k2, d);
            d = ops_dot8_bf16_u4(qp4[lane4 + 12u], k3, d);
            d += __shfl_xor(d, 1, 32);
            d += __shfl_xor(d, 2, 32);
            if (d > 0.0f) total += sw[dt][h] * d;
        }
        if (lane4 == 0u && kv < n_kv_first + dt) {
            scores_tile[static_cast<uint64_t>(dt) * score_stride + kv] = total;
        }
    }
}

/*
 * Exact 4-pass 8-bit LDS radix histogram top-K selection (6 passes total vs 34 passes binary search!)
 * Launches dim3(tile) blocks in parallel across all CUs, bit-exact threshold & tie-breaking.
 */
__global__ __launch_bounds__(256)
void dsa_topk_select_radix_batch_kernel(int32_t     *out_indices_sub,
                                        const float *scores_tile,
                                        uint32_t     score_stride,
                                        uint32_t     n_kv_first,
                                        uint32_t     top_k)
{
    const uint32_t dt = blockIdx.x;
    const uint32_t n_kv = n_kv_first + dt;
    const float *sc = scores_tile + static_cast<uint64_t>(dt) * score_stride;
    int32_t *out = out_indices_sub + static_cast<uint64_t>(dt) * top_k;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wave_sum[8];
    __shared__ uint32_t s_pick_byte;
    __shared__ uint32_t s_pick_excl;
    __shared__ uint32_t s_write_pos;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    auto float_to_key = [](float f) -> uint32_t {
        uint32_t u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    uint32_t prefix = 0u;
    uint32_t rem = top_k;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
        const uint32_t pmask = (pass == 0) ? 0u : (~0u << (32u - static_cast<uint32_t>(pass) * 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_kv; i += 256u) {
            const uint32_t key = float_to_key(sc[i]);
            if (pass == 0 || (key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        const uint32_t my_cnt = s_hist[255u - tid];
        uint32_t wval = my_cnt;
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t up = __shfl_up(wval, off, 32);
            if (lane >= off) wval += up;
        }
        if (lane == 31u) s_wave_sum[wid] = wval;
        __syncthreads();
        uint32_t wave_excl = 0u;
        for (uint32_t w = 0u; w < wid; ++w) wave_excl += s_wave_sum[w];
        const uint32_t inc = wave_excl + wval;
        const uint32_t excl = inc - my_cnt;
        if (excl < rem && inc >= rem) {
            s_pick_byte = 255u - tid;
            s_pick_excl = excl;
        }
        __syncthreads();
        prefix |= (s_pick_byte << shift);
        rem -= s_pick_excl;
    }

    const uint32_t thresh = prefix;
    /* Deterministic block-wide ballot compaction (>thresh ascending, then ==thresh ties ascending;
     * zero LDS atomicAdd contention). */
    uint32_t write_base = 0u;
    const uint64_t lane_lt_mask = (1ULL << lane) - 1ULL;
    auto compact_pass = [&](bool ties_pass) {
        for (uint32_t base = 0u; base < n_kv && write_base < top_k; base += 256u) {
            const uint32_t i = base + tid;
            const bool pred = (i < n_kv) && (ties_pass ? (float_to_key(sc[i]) == thresh)
                                                       : (float_to_key(sc[i]) > thresh));
            const uint64_t mask = __ballot(pred);
            const uint32_t wave_cnt = static_cast<uint32_t>(__popcll(mask));
            const uint32_t lane_rank = static_cast<uint32_t>(__popcll(mask & lane_lt_mask));
            if (lane == 0u) s_wave_sum[wid] = wave_cnt;
            __syncthreads();
            uint32_t wave_excl = 0u;
            for (uint32_t w = 0u; w < wid; ++w) wave_excl += s_wave_sum[w];
            uint32_t tile_tot = wave_excl;
            for (uint32_t w = wid; w < 8u; ++w) tile_tot += s_wave_sum[w];
            if (pred) {
                const uint32_t p = write_base + wave_excl + lane_rank;
                if (p < top_k) out[p] = static_cast<int32_t>(i);
            }
            write_base += tile_tot;
            __syncthreads();
        }
    };
    compact_pass(false);
    compact_pass(true);
    (void)s_write_pos;
}

struct MultislotTopkArgs {
    uint32_t row_idx[NC5F_DSA_MULTISLOT_MAX_B];
    uint32_t n_kv[NC5F_DSA_MULTISLOT_MAX_B];
};

__global__ __launch_bounds__(256)
void dsa_topk_select_radix_multislot_kernel(int32_t           *out_indices_all,
                                            const float       *scores_all,
                                            uint32_t           score_stride,
                                            uint32_t           top_k,
                                            MultislotTopkArgs  args)
{
    const uint32_t si = blockIdx.x;
    const uint32_t b = args.row_idx[si];
    const uint32_t n_kv = args.n_kv[si];
    const float *sc = scores_all + static_cast<uint64_t>(b) * score_stride;
    int32_t *out = out_indices_all + static_cast<uint64_t>(b) * top_k;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wave_sum[8];
    __shared__ uint32_t s_pick_byte;
    __shared__ uint32_t s_pick_excl;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    auto float_to_key = [](float f) -> uint32_t {
        uint32_t u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    uint32_t prefix = 0u;
    uint32_t rem = top_k;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
        const uint32_t pmask = (pass == 0) ? 0u : (~0u << (32u - static_cast<uint32_t>(pass) * 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_kv; i += 256u) {
            const uint32_t key = float_to_key(sc[i]);
            if (pass == 0 || (key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        const uint32_t my_cnt = s_hist[255u - tid];
        uint32_t wval = my_cnt;
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t up = __shfl_up(wval, off, 32);
            if (lane >= off) wval += up;
        }
        if (lane == 31u) s_wave_sum[wid] = wval;
        __syncthreads();
        uint32_t wave_excl = 0u;
        for (uint32_t w = 0u; w < wid; ++w) wave_excl += s_wave_sum[w];
        const uint32_t inc = wave_excl + wval;
        const uint32_t excl = inc - my_cnt;
        if (excl < rem && inc >= rem) {
            s_pick_byte = 255u - tid;
            s_pick_excl = excl;
        }
        __syncthreads();
        prefix |= (s_pick_byte << shift);
        rem -= s_pick_excl;
    }

    const uint32_t thresh = prefix;
    uint32_t write_base = 0u;
    const uint64_t lane_lt_mask = (1ULL << lane) - 1ULL;
    auto compact_pass = [&](bool ties_pass) {
        for (uint32_t base = 0u; base < n_kv && write_base < top_k; base += 256u) {
            const uint32_t i = base + tid;
            const bool pred = (i < n_kv) && (ties_pass ? (float_to_key(sc[i]) == thresh)
                                                       : (float_to_key(sc[i]) > thresh));
            const uint64_t mask = __ballot(pred);
            const uint32_t wave_cnt = static_cast<uint32_t>(__popcll(mask));
            const uint32_t lane_rank = static_cast<uint32_t>(__popcll(mask & lane_lt_mask));
            if (lane == 0u) s_wave_sum[wid] = wave_cnt;
            __syncthreads();
            uint32_t wave_excl = 0u;
            for (uint32_t w = 0u; w < wid; ++w) wave_excl += s_wave_sum[w];
            uint32_t tile_tot = wave_excl;
            for (uint32_t w = wid; w < 8u; ++w) tile_tot += s_wave_sum[w];
            if (pred) {
                const uint32_t p = write_base + wave_excl + lane_rank;
                if (p < top_k) out[p] = static_cast<int32_t>(i);
            }
            write_base += tile_tot;
            __syncthreads();
        }
    };
    compact_pass(false);
    compact_pass(true);
}

/*
 * 17b. 16-head-grouped Split-K DSA NoPE MQA decode (16x less KV DRAM traffic for B=1..4!).
 * SplitK = 8 blocks per token x (Q_HEADS / 16) head groups. Each block shares 8 KV rows in LDS
 * across all 16 Q heads (2 heads/wave), then merges 8 splits in 1 tiny launch.
 */
static constexpr uint32_t kDsaDecodeSplitK = 8u;

__global__ __launch_bounds__(256)
void dsa_mqa_decode_splitk_kernel(float          *splitk_buf,
                                  const uint16_t *q_all,
                                  const uint16_t *k_cache,
                                  const uint16_t *v_cache,
                                  const int32_t  *indices_all,
                                  uint32_t        pos0,
                                  uint32_t        top_k_limit,
                                  const int32_t  *block_table)
{
    constexpr uint32_t kHeadGroups = NC5F_DSA_Q_HEADS / 16u;
    const uint32_t sp = blockIdx.x;
    const uint32_t b = blockIdx.y / kHeadGroups;
    const uint32_t hg = blockIdx.y % kHeadGroups;
    const uint32_t h_base = hg * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    constexpr float kScale = 0.0625f;

    const uint32_t n_kv = pos0 + b + 1u;
    const bool use_idx = (indices_all != nullptr) && (n_kv > top_k_limit);
    const uint32_t n_active = use_idx ? top_k_limit : n_kv;
    const int32_t *indices = use_idx ? (indices_all + static_cast<uint64_t>(b) * top_k_limit) : nullptr;

    const uint32_t chunk = (n_active + kDsaDecodeSplitK - 1u) / kDsaDecodeSplitK;
    const uint32_t beg = sp * chunk;
    const uint32_t end = (beg + chunk < n_active) ? (beg + chunk) : n_active;

    const uint32_t h0 = h_base + wid;
    const uint32_t h1 = h0 + 8u;
    const uint32_t *qh0 = reinterpret_cast<const uint32_t *>(
        q_all + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h0) * 256u);
    const uint32_t *qh1 = reinterpret_cast<const uint32_t *>(
        q_all + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h1) * 256u);

    float q0_lo[4], q0_hi[4], q1_lo[4], q1_hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p0 = qh0[j * 32 + static_cast<int>(lane)];
        const uint32_t p1 = qh1[j * 32 + static_cast<int>(lane)];
        q0_lo[j] = __uint_as_float((p0 & 0xffffu) << 16u) * kScale;
        q0_hi[j] = __uint_as_float( p0 & 0xffff0000u)     * kScale;
        q1_lo[j] = __uint_as_float((p1 & 0xffffu) << 16u) * kScale;
        q1_hi[j] = __uint_as_float( p1 & 0xffff0000u)     * kScale;
    }

    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
    float o0_lo[4] = {0, 0, 0, 0}, o0_hi[4] = {0, 0, 0, 0};
    float o1_lo[4] = {0, 0, 0, 0}, o1_hi[4] = {0, 0, 0, 0};

    __shared__ uint32_t s_k[8][128];
    __shared__ uint32_t s_v[8][128];

    for (uint32_t base = beg; base < end; base += 8u) {
        const uint32_t cnt = (base + 8u <= end) ? 8u : (end - base);
        if (wid < cnt) {
            const uint32_t pos = indices ? static_cast<uint32_t>(indices[base + wid]) : (base + wid);
            const uint32_t phys = dsa_phys_pos(block_table, pos);
            const uint32_t *kp = reinterpret_cast<const uint32_t *>(k_cache + static_cast<uint64_t>(phys) * 256u);
            const uint32_t *vp = reinterpret_cast<const uint32_t *>(v_cache + static_cast<uint64_t>(phys) * 256u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t idx = static_cast<uint32_t>(j) * 32u + lane;
                s_k[wid][idx] = kp[idx];
                s_v[wid][idx] = vp[idx];
            }
        }
        __syncthreads();

        for (uint32_t s = 0u; s < cnt; ++s) {
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t kv = s_k[s][static_cast<uint32_t>(j) * 32u + lane];
                const float kl = __uint_as_float((kv & 0xffffu) << 16u);
                const float kh = __uint_as_float( kv & 0xffff0000u);
                d0 = fmaf(q0_lo[j], kl, fmaf(q0_hi[j], kh, d0));
                d1 = fmaf(q1_lo[j], kl, fmaf(q1_hi[j], kh, d1));
            }
            d0 = warp_sum32(d0);
            d1 = warp_sum32(d1);

            const float m0_new = fmaxf(m0, d0);
            const float a0 = (m0 == -FLT_MAX) ? 0.0f : expf(m0 - m0_new);
            const float p0 = expf(d0 - m0_new);
            l0 = l0 * a0 + p0;
            m0 = m0_new;

            const float m1_new = fmaxf(m1, d1);
            const float a1 = (m1 == -FLT_MAX) ? 0.0f : expf(m1 - m1_new);
            const float p1 = expf(d1 - m1_new);
            l1 = l1 * a1 + p1;
            m1 = m1_new;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t vv = s_v[s][static_cast<uint32_t>(j) * 32u + lane];
                const float vl = __uint_as_float((vv & 0xffffu) << 16u);
                const float vh = __uint_as_float( vv & 0xffff0000u);
                o0_lo[j] = fmaf(p0, vl, o0_lo[j] * a0);
                o0_hi[j] = fmaf(p0, vh, o0_hi[j] * a0);
                o1_lo[j] = fmaf(p1, vl, o1_lo[j] * a1);
                o1_hi[j] = fmaf(p1, vh, o1_hi[j] * a1);
            }
        }
        __syncthreads();
    }

    float *dst0 = splitk_buf + (static_cast<uint64_t>(b * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h0) * 258u;
    float *dst1 = splitk_buf + (static_cast<uint64_t>(b * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h1) * 258u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t idx = static_cast<uint32_t>(j) * 32u + lane;
        dst0[2u * idx]      = o0_lo[j];
        dst0[2u * idx + 1u] = o0_hi[j];
        dst1[2u * idx]      = o1_lo[j];
        dst1[2u * idx + 1u] = o1_hi[j];
    }
    if (lane == 0u) {
        dst0[256u] = m0; dst0[257u] = l0;
        dst1[256u] = m1; dst1[257u] = l1;
    }
}

__global__ __launch_bounds__(256)
void dsa_mqa_splitk_merge_kernel(uint16_t    *out_all,
                                 const float *splitk_buf)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    float m_tot = -FLT_MAX;
    float ms[kDsaDecodeSplitK], ls[kDsaDecodeSplitK];
#pragma unroll
    for (uint32_t sp = 0u; sp < kDsaDecodeSplitK; ++sp) {
        const float *src = splitk_buf + (static_cast<uint64_t>(b * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h) * 258u;
        ms[sp] = src[256u];
        ls[sp] = src[257u];
        if (ls[sp] > 0.0f) m_tot = fmaxf(m_tot, ms[sp]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (uint32_t sp = 0u; sp < kDsaDecodeSplitK; ++sp) {
        if (ls[sp] > 0.0f) {
            const float sc = expf(ms[sp] - m_tot);
            const float *src = splitk_buf + (static_cast<uint64_t>(b * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h) * 258u;
            l_tot += ls[sp] * sc;
            o_tot += src[tid] * sc;
        }
    }
    out_all[static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h) * 256u + tid] =
        f32_to_bf16_rne(l_tot > 0.0f ? (o_tot / l_tot) : 0.0f);
}

struct MultislotSplitkArgs {
    const int32_t *block_table[NC5F_DSA_MULTISLOT_MAX_B];
    uint32_t       pos[NC5F_DSA_MULTISLOT_MAX_B];
    uint32_t       row_idx[NC5F_DSA_MULTISLOT_MAX_B];
};

__global__ __launch_bounds__(256)
void dsa_mqa_decode_splitk_multislot_kernel(float               *splitk_buf,
                                            const uint16_t      *q_all,
                                            const uint16_t      *k_cache,
                                            const uint16_t      *v_cache,
                                            const int32_t       *indices_all,
                                            uint32_t             top_k_limit,
                                            MultislotSplitkArgs  args)
{
    constexpr uint32_t kHeadGroups = NC5F_DSA_Q_HEADS / 16u;
    const uint32_t sp = blockIdx.x;
    const uint32_t bi = blockIdx.y / kHeadGroups;
    const uint32_t hg = blockIdx.y % kHeadGroups;
    const uint32_t b = args.row_idx[bi];
    const uint32_t h_base = hg * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    constexpr float kScale = 0.0625f;

    const int32_t *block_table = args.block_table[bi];
    const uint32_t n_kv = args.pos[bi] + 1u;
    const bool use_idx = (indices_all != nullptr) && (n_kv > top_k_limit);
    const uint32_t n_active = use_idx ? top_k_limit : n_kv;
    const int32_t *indices = use_idx ? (indices_all + static_cast<uint64_t>(b) * top_k_limit) : nullptr;

    const uint32_t chunk = (n_active + kDsaDecodeSplitK - 1u) / kDsaDecodeSplitK;
    const uint32_t beg = sp * chunk;
    const uint32_t end = (beg + chunk < n_active) ? (beg + chunk) : n_active;

    const uint32_t h0 = h_base + wid;
    const uint32_t h1 = h0 + 8u;
    const uint32_t *qh0 = reinterpret_cast<const uint32_t *>(
        q_all + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h0) * 256u);
    const uint32_t *qh1 = reinterpret_cast<const uint32_t *>(
        q_all + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h1) * 256u);

    float q0_lo[4], q0_hi[4], q1_lo[4], q1_hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p0 = qh0[j * 32 + static_cast<int>(lane)];
        const uint32_t p1 = qh1[j * 32 + static_cast<int>(lane)];
        q0_lo[j] = __uint_as_float((p0 & 0xffffu) << 16u) * kScale;
        q0_hi[j] = __uint_as_float( p0 & 0xffff0000u)     * kScale;
        q1_lo[j] = __uint_as_float((p1 & 0xffffu) << 16u) * kScale;
        q1_hi[j] = __uint_as_float( p1 & 0xffff0000u)     * kScale;
    }

    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
    float o0_lo[4] = {0, 0, 0, 0}, o0_hi[4] = {0, 0, 0, 0};
    float o1_lo[4] = {0, 0, 0, 0}, o1_hi[4] = {0, 0, 0, 0};

    __shared__ uint32_t s_k[8][128];
    __shared__ uint32_t s_v[8][128];

    for (uint32_t base = beg; base < end; base += 8u) {
        const uint32_t cnt = (base + 8u <= end) ? 8u : (end - base);
        if (wid < cnt) {
            const uint32_t pos = indices ? static_cast<uint32_t>(indices[base + wid]) : (base + wid);
            const uint32_t phys = dsa_phys_pos(block_table, pos);
            const uint32_t *kp = reinterpret_cast<const uint32_t *>(k_cache + static_cast<uint64_t>(phys) * 256u);
            const uint32_t *vp = reinterpret_cast<const uint32_t *>(v_cache + static_cast<uint64_t>(phys) * 256u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t idx = static_cast<uint32_t>(j) * 32u + lane;
                s_k[wid][idx] = kp[idx];
                s_v[wid][idx] = vp[idx];
            }
        }
        __syncthreads();

        for (uint32_t s = 0u; s < cnt; ++s) {
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t kv = s_k[s][static_cast<uint32_t>(j) * 32u + lane];
                const float kl = __uint_as_float((kv & 0xffffu) << 16u);
                const float kh = __uint_as_float( kv & 0xffff0000u);
                d0 = fmaf(q0_lo[j], kl, fmaf(q0_hi[j], kh, d0));
                d1 = fmaf(q1_lo[j], kl, fmaf(q1_hi[j], kh, d1));
            }
            d0 = warp_sum32(d0);
            d1 = warp_sum32(d1);

            const float m0_new = fmaxf(m0, d0);
            const float a0 = (m0 == -FLT_MAX) ? 0.0f : expf(m0 - m0_new);
            const float p0 = expf(d0 - m0_new);
            l0 = l0 * a0 + p0;
            m0 = m0_new;

            const float m1_new = fmaxf(m1, d1);
            const float a1 = (m1 == -FLT_MAX) ? 0.0f : expf(m1 - m1_new);
            const float p1 = expf(d1 - m1_new);
            l1 = l1 * a1 + p1;
            m1 = m1_new;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t vv = s_v[s][static_cast<uint32_t>(j) * 32u + lane];
                const float vl = __uint_as_float((vv & 0xffffu) << 16u);
                const float vh = __uint_as_float( vv & 0xffff0000u);
                o0_lo[j] = fmaf(p0, vl, o0_lo[j] * a0);
                o0_hi[j] = fmaf(p0, vh, o0_hi[j] * a0);
                o1_lo[j] = fmaf(p1, vl, o1_lo[j] * a1);
                o1_hi[j] = fmaf(p1, vh, o1_hi[j] * a1);
            }
        }
        __syncthreads();
    }

    float *dst0 = splitk_buf + (static_cast<uint64_t>(bi * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h0) * 258u;
    float *dst1 = splitk_buf + (static_cast<uint64_t>(bi * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h1) * 258u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t idx = static_cast<uint32_t>(j) * 32u + lane;
        dst0[2u * idx]      = o0_lo[j];
        dst0[2u * idx + 1u] = o0_hi[j];
        dst1[2u * idx]      = o1_lo[j];
        dst1[2u * idx + 1u] = o1_hi[j];
    }
    if (lane == 0u) {
        dst0[256u] = m0; dst0[257u] = l0;
        dst1[256u] = m1; dst1[257u] = l1;
    }
}

__global__ __launch_bounds__(256)
void dsa_mqa_splitk_merge_multislot_kernel(uint16_t            *out_all,
                                           const float         *splitk_buf,
                                           MultislotSplitkArgs  args)
{
    const uint32_t h = blockIdx.x;
    const uint32_t bi = blockIdx.y;
    const uint32_t b = args.row_idx[bi];
    const uint32_t tid = threadIdx.x;

    float m_tot = -FLT_MAX;
    float ms[kDsaDecodeSplitK], ls[kDsaDecodeSplitK];
#pragma unroll
    for (uint32_t sp = 0u; sp < kDsaDecodeSplitK; ++sp) {
        const float *src = splitk_buf + (static_cast<uint64_t>(bi * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h) * 258u;
        ms[sp] = src[256u];
        ls[sp] = src[257u];
        if (ls[sp] > 0.0f) m_tot = fmaxf(m_tot, ms[sp]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (uint32_t sp = 0u; sp < kDsaDecodeSplitK; ++sp) {
        if (ls[sp] > 0.0f) {
            const float sc = expf(ms[sp] - m_tot);
            const float *src = splitk_buf + (static_cast<uint64_t>(bi * kDsaDecodeSplitK + sp) * NC5F_DSA_Q_HEADS + h) * 258u;
            l_tot += ls[sp] * sc;
            o_tot += src[tid] * sc;
        }
    }
    out_all[static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h) * 256u + tid] =
        f32_to_bf16_rne(l_tot > 0.0f ? (o_tot / l_tot) : 0.0f);
}

/*
 * 17. DSA NoPE MQA decode: 32 blocks (1 per Q head), 256 threads/block (8 waves).
 * Online softmax across `n_active` KV entries (dense 0..n_active-1 or indexed).
 * Head dim D=256: each thread holds 1 float of Q in register? Even better:
 * 8 waves split `n_active` tokens across waves, each wave handles 1 token at a time
 * (32 lanes x 8 dims = 256 dims!), accumulates wave-local (m, l, o[8]), then merges 8 waves!
 */
__global__ __launch_bounds__(256)
void dsa_mqa_decode_kernel(uint16_t       *out_bf16,
                           const uint16_t *q_bf16,
                           const uint16_t *k_cache,
                           const uint16_t *v_cache,
                           const int32_t  *indices,
                           uint32_t        n_active,
                           const int32_t  *block_table)
{
    const uint32_t h = blockIdx.x; /* 0..31 */
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;   /* 0..7 */
    const uint32_t lane = tid & 31u; /* 0..31 */
    constexpr float kScale = 0.0625f; /* 1 / sqrt(256) */

    const uint16_t *qh = q_bf16 + static_cast<uint64_t>(h) * 256u;
    float qr[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        qr[j] = bf16_to_f32(qh[j * 32 + static_cast<int>(lane)]) * kScale;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_w[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t step = wid; step < n_active; step += 8u) {
        const uint32_t pos = indices ? static_cast<uint32_t>(indices[step]) : step;
        const uint32_t phys = dsa_phys_pos(block_table, pos);
        const uint16_t *kp = k_cache + static_cast<uint64_t>(phys) * 256u;
        const uint16_t *vp = v_cache + static_cast<uint64_t>(phys) * 256u;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot += qr[j] * bf16_to_f32(kp[j * 32 + static_cast<int>(lane)]);
        }
        dot = warp_sum32(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_w[j] = o_w[j] * alpha + p * bf16_to_f32(vp[j * 32 + static_cast<int>(lane)]);
        }
        m_w = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][256];
    if (lane == 0u) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_o[wid][j * 32 + static_cast<int>(lane)] = o_w[j];
    }
    __syncthreads();

    /* Merge 8 waves: 256 threads directly compute the 256 output elements of head h! */
    float m_tot = -FLT_MAX;
    for (int w = 0; w < 8; ++w) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = expf(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][tid] * sc;
        }
    }
    out_bf16[static_cast<uint64_t>(h) * 256u + tid] =
        f32_to_bf16_rne(l_tot > 0.0f ? (o_tot / l_tot) : 0.0f);
}

} // namespace

extern "C" bool nc5f_rocm_embed_init_hc(float          *streams_f32,
                                        const uint16_t *token_embd_bf16,
                                        uint32_t        token_id,
                                        uint32_t        hidden_size,
                                        void           *stream)
{
    const uint32_t blocks = (hidden_size + 255u) / 256u;
    hipLaunchKernelGGL(embed_init_hc_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       streams_f32, token_embd_bf16, token_id, hidden_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_hc_read_rmsnorm(uint16_t    *out_bf16,
                                          float       *out_f32_opt,
                                          const float *streams_f32,
                                          const float *hc_read_f32,
                                          const float *norm_w_f32,
                                          uint32_t     hidden_size,
                                          float        eps,
                                          void        *stream)
{
    hipLaunchKernelGGL(hc_read_rmsnorm_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       out_bf16, out_f32_opt, streams_f32, hc_read_f32, norm_w_f32,
                       hidden_size, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_hc_write_bf16(float          *streams_f32,
                                        const float    *hc_mix_f32,
                                        const float    *hc_write_f32,
                                        const uint16_t *update_bf16,
                                        uint32_t        hidden_size,
                                        void           *stream)
{
    const uint32_t blocks = (hidden_size + 255u) / 256u;
    hipLaunchKernelGGL(hc_write_bf16_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       streams_f32, hc_mix_f32, hc_write_f32, update_bf16, hidden_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_relu2_clamp16_bf16(uint16_t *data_bf16,
                                             uint32_t  count,
                                             float     limit,
                                             void     *stream)
{
    const uint32_t blocks = (count + 255u) / 256u;
    hipLaunchKernelGGL(relu2_clamp16_bf16_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), data_bf16, count, limit);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_rmsnorm_f32_to_bf16(uint16_t    *out_bf16,
                                              const float *x_f32,
                                              const float *weight_f32,
                                              uint32_t     dim,
                                              float        eps,
                                              void        *stream)
{
    hipLaunchKernelGGL(rmsnorm_f32_to_bf16_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, x_f32, weight_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_add_bf16(uint16_t       *out_bf16,
                                   const uint16_t *a_bf16,
                                   const uint16_t *b_bf16,
                                   uint32_t        count,
                                   void           *stream)
{
    const uint32_t blocks = (count + 255u) / 256u;
    hipLaunchKernelGGL(add_bf16_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, a_bf16, b_bf16, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_f32_gemv_bf16_in(float          *out_f32,
                                           const float    *weights_f32,
                                           const uint16_t *input_bf16,
                                           uint32_t        rows,
                                           uint32_t        cols,
                                           void           *stream)
{
    hipLaunchKernelGGL(f32_gemv_bf16_in_kernel, dim3(rows), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), out_f32, weights_f32, input_bf16, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_router_top10_f32(uint16_t    *out_ids,
                                           float       *out_weights,
                                           const float *logits_f32,
                                           const float *exp_probs_b_f32,
                                           uint32_t     n_experts,
                                           uint32_t     top_k,
                                           float        weight_scale,
                                           void        *stream)
{
    hipLaunchKernelGGL(router_top10_f32_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       out_ids, out_weights, logits_f32, exp_probs_b_f32,
                       n_experts, top_k, weight_scale);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_mxfp4_gemv_bf16(uint16_t       *out_bf16,
                                          const uint8_t  *packed,
                                          const uint8_t  *scales,
                                          const uint16_t *input_bf16,
                                          uint32_t        rows,
                                          uint32_t        cols,
                                          bool            fuse_relu2_clamp16,
                                          void           *stream)
{
    if (fuse_relu2_clamp16) {
        hipLaunchKernelGGL(nc5f_mxfp4_gemv_kernel<true>, dim3(rows), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_bf16, packed, scales, input_bf16, cols);
    } else {
        hipLaunchKernelGGL(nc5f_mxfp4_gemv_kernel<false>, dim3(rows), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_bf16, packed, scales, input_bf16, cols);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_mxfp4_gemv_accum_f32(float          *accum_f32,
                                               const uint8_t  *packed,
                                               const uint8_t  *scales,
                                               const uint16_t *input_bf16,
                                               uint32_t        rows,
                                               uint32_t        cols,
                                               float           weight,
                                               void           *stream)
{
    hipLaunchKernelGGL(nc5f_mxfp4_gemv_accum_f32_kernel, dim3(rows), dim3(128u), 0,
                       static_cast<hipStream_t>(stream),
                       accum_f32, packed, scales, input_bf16, cols, weight);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gguf_mxfp4_unpack_ocp(uint8_t       *dst_slot,
                                                const uint8_t *raw_up_gguf,
                                                const uint8_t *raw_down_gguf,
                                                void          *stream)
{
    const uint32_t n_blocks = static_cast<uint32_t>(NC5F_EXPERT_UP_SCALE_BYTES);
    const uint32_t blocks = (n_blocks + 255u) / 256u;
    hipLaunchKernelGGL(gguf_mxfp4_unpack_ocp_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       dst_slot,
                       dst_slot + NC5F_EXPERT_UP_PACKED_BYTES,
                       raw_up_gguf, n_blocks);
    hipLaunchKernelGGL(gguf_mxfp4_unpack_ocp_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       dst_slot + NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES,
                       dst_slot + NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES + NC5F_EXPERT_DOWN_PACKED_BYTES,
                       raw_down_gguf, n_blocks);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gdp_conv1d_silu_f32(float          *conv_out_f32,
                                              float          *conv_state_f32,
                                              const uint16_t *q_bf16,
                                              const uint16_t *k_bf16,
                                              const uint16_t *v_bf16,
                                              const float    *conv_w_f32,
                                              void           *stream)
{
    const uint32_t blocks = (NC5F_GDP_CONV_CHANNELS + 255u) / 256u;
    hipLaunchKernelGGL(gdp_conv1d_silu_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       conv_out_f32, conv_state_f32, q_bf16, k_bf16, v_bf16, conv_w_f32);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gdp_delta_step_bf16(uint16_t       *out_bf16,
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
                                              void           *stream)
{
    hipLaunchKernelGGL(gdp_delta_step_kernel, dim3(NC5F_GDP_HEAD_COUNT), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       out_bf16, state_f32, conv_out_f32, alpha_bf16, beta_bf16, gate_bf16,
                       ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32, decay_min, rms_eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_layernorm_bf16_to_bf16(uint16_t       *out_bf16,
                                                 const uint16_t *x_bf16,
                                                 const float    *weight_f32,
                                                 const float    *bias_f32,
                                                 uint32_t        dim,
                                                 float           eps,
                                                 void           *stream)
{
    hipLaunchKernelGGL(layernorm_bf16_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       out_bf16, x_bf16, weight_f32, bias_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_kv_append_paged(uint16_t       *k_cache_bf16,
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
                                              void           *stream)
{
    hipLaunchKernelGGL(dsa_kv_append_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       k_cache_bf16, v_cache_bf16, idx_k_cache_bf16,
                       k_bf16, v_bf16, idx_k_raw_bf16, idx_k_norm_w_f32, idx_k_norm_b_f32,
                       pos, ln_eps, block_table_or_null);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_kv_append(uint16_t       *k_cache_bf16,
                                        uint16_t       *v_cache_bf16,
                                        uint16_t       *idx_k_cache_bf16,
                                        const uint16_t *k_bf16,
                                        const uint16_t *v_bf16,
                                        const uint16_t *idx_k_raw_bf16,
                                        const float    *idx_k_norm_w_f32,
                                        const float    *idx_k_norm_b_f32,
                                        uint32_t        pos,
                                        float           ln_eps,
                                        void           *stream)
{
    return nc5f_rocm_dsa_kv_append_paged(k_cache_bf16, v_cache_bf16, idx_k_cache_bf16,
                                         k_bf16, v_bf16, idx_k_raw_bf16,
                                         idx_k_norm_w_f32, idx_k_norm_b_f32,
                                         pos, ln_eps, nullptr, stream);
}

extern "C" bool nc5f_rocm_dsa_indexer_top_k_paged(int32_t        *out_indices,
                                                  float          *scratch_scores_f32,
                                                  const uint16_t *q_idx_bf16,
                                                  const uint16_t *k_idx_cache_bf16,
                                                  const float    *w_idx_f32,
                                                  uint32_t        n_kv,
                                                  uint32_t        top_k,
                                                  const int32_t  *block_table_or_null,
                                                  void           *stream)
{
    const uint32_t blocks = (n_kv + 63u) / 64u;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(dsa_indexer_scores_tile_kernel, dim3(blocks), dim3(256u), 0, s,
                       scratch_scores_f32, n_kv, q_idx_bf16, k_idx_cache_bf16, w_idx_f32, n_kv, 1u,
                       block_table_or_null);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(dsa_topk_select_radix_batch_kernel, dim3(1u), dim3(256u), 0, s,
                       out_indices, scratch_scores_f32, n_kv, n_kv, top_k);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_indexer_top_k(int32_t        *out_indices,
                                            float          *scratch_scores_f32,
                                            const uint16_t *q_idx_bf16,
                                            const uint16_t *k_idx_cache_bf16,
                                            const float    *w_idx_f32,
                                            uint32_t        n_kv,
                                            uint32_t        top_k,
                                            void           *stream)
{
    return nc5f_rocm_dsa_indexer_top_k_paged(out_indices, scratch_scores_f32, q_idx_bf16,
                                             k_idx_cache_bf16, w_idx_f32, n_kv, top_k, nullptr, stream);
}

extern "C" bool nc5f_rocm_dsa_indexer_top_k_batch_paged(int32_t        *out_indices_TxTopK,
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
                                                        void           *stream)
{
    if (T == 0u || score_batch_cap == 0u) return true;
    hipStream_t s = static_cast<hipStream_t>(stream);

    /* Skip leading tokens whose causal length <= top_k (dense attention). */
    uint32_t t0 = 0u;
    while (t0 < T && (pos0 + t0 + 1u) <= top_k) t0++;
    if (t0 >= T) return true;

    const uint32_t max_tile = (score_batch_cap < kDsaIdxMaxTile) ? score_batch_cap : kDsaIdxMaxTile;
    constexpr uint32_t kIdxQStride = NC5F_DSA_INDEXER_HEADS * NC5F_DSA_INDEXER_HEAD_DIM;

    for (uint32_t t = t0; t < T; t += max_tile) {
        const uint32_t tile = (T - t < max_tile) ? (T - t) : max_tile;
        const uint32_t n_kv_first = pos0 + t + 1u;
        const uint32_t n_kv_max = n_kv_first + tile - 1u;
        const uint32_t blocks = (n_kv_max + 63u) / 64u;
        hipLaunchKernelGGL(dsa_indexer_scores_tile_kernel, dim3(blocks), dim3(256u), 0, s,
                           scratch_scores_BxCtx, score_stride,
                           q_idx_TxHx128 + static_cast<uint64_t>(t) * kIdxQStride,
                           k_idx_cache_bf16,
                           w_idx_TxH + static_cast<uint64_t>(t) * NC5F_DSA_INDEXER_HEADS,
                           n_kv_first, tile, block_table_or_null);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL(dsa_topk_select_radix_batch_kernel, dim3(tile), dim3(256u), 0, s,
                           out_indices_TxTopK + static_cast<uint64_t>(t) * top_k,
                           scratch_scores_BxCtx, score_stride, n_kv_first, top_k);
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

extern "C" bool nc5f_rocm_dsa_indexer_top_k_batch(int32_t        *out_indices_TxTopK,
                                                  float          *scratch_scores_BxCtx,
                                                  uint32_t        score_stride,
                                                  uint32_t        score_batch_cap,
                                                  const uint16_t *q_idx_TxHx128,
                                                  const uint16_t *k_idx_cache_bf16,
                                                  const float    *w_idx_TxH,
                                                  uint32_t        pos0,
                                                  uint32_t        T,
                                                  uint32_t        top_k,
                                                  void           *stream)
{
    return nc5f_rocm_dsa_indexer_top_k_batch_paged(
        out_indices_TxTopK, scratch_scores_BxCtx, score_stride, score_batch_cap,
        q_idx_TxHx128, k_idx_cache_bf16, w_idx_TxH, pos0, T, top_k, nullptr, stream);
}

extern "C" bool nc5f_rocm_dsa_mqa_decode_paged_bf16(uint16_t       *out_bf16,
                                                    const uint16_t *q_bf16,
                                                    const uint16_t *k_cache_bf16,
                                                    const uint16_t *v_cache_bf16,
                                                    const int32_t  *indices_or_null,
                                                    uint32_t        n_active,
                                                    const int32_t  *block_table_or_null,
                                                    void           *stream)
{
    hipLaunchKernelGGL(dsa_mqa_decode_kernel, dim3(NC5F_DSA_Q_HEADS), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       out_bf16, q_bf16, k_cache_bf16, v_cache_bf16, indices_or_null, n_active,
                       block_table_or_null);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_mqa_decode_bf16(uint16_t       *out_bf16,
                                              const uint16_t *q_bf16,
                                              const uint16_t *k_cache_bf16,
                                              const uint16_t *v_cache_bf16,
                                              const int32_t  *indices_or_null,
                                              uint32_t        n_active,
                                              void           *stream)
{
    return nc5f_rocm_dsa_mqa_decode_paged_bf16(out_bf16, q_bf16, k_cache_bf16, v_cache_bf16,
                                               indices_or_null, n_active, nullptr, stream);
}

extern "C" bool nc5f_rocm_dsa_mqa_decode_batch_paged_bf16(uint16_t       *out_BxQdim,
                                                          float          *splitk_scratch_f32,
                                                          const uint16_t *q_BxQdim,
                                                          const uint16_t *k_cache_bf16,
                                                          const uint16_t *v_cache_bf16,
                                                          const int32_t  *indices_BxTopK_or_null,
                                                          uint32_t        pos0,
                                                          uint32_t        B,
                                                          uint32_t        top_k_limit,
                                                          const int32_t  *block_table_or_null,
                                                          void           *stream)
{
    if (B == 0u) return true;
    if (B <= NC5F_DSA_MULTISLOT_MAX_B) {
        /* Per-token n_kv <= 128u split guarantees 0.000000 bit-exact parity across B=1 (K=0),
         * MTP K=1..3 verify, and B_req=2..4 continuous batching even when crossing n_kv=128! */
        nc5f_multislot_dsa_desc desc{};
        desc.B = B;
        for (uint32_t b = 0u; b < B; ++b) {
            desc.block_table[b] = block_table_or_null;
            desc.pos[b] = pos0 + b;
        }
        return nc5f_rocm_dsa_mqa_decode_multislot_bf16(out_BxQdim, splitk_scratch_f32, q_BxQdim,
                                                       k_cache_bf16, v_cache_bf16,
                                                       indices_BxTopK_or_null, top_k_limit, &desc, stream);
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (!splitk_scratch_f32 || (pos0 + B) <= 128u) {
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t n_kv = pos0 + b + 1u;
            const bool use_idx = (indices_BxTopK_or_null != nullptr) && (n_kv > top_k_limit);
            const int32_t *idx_ptr = use_idx ? (indices_BxTopK_or_null + static_cast<uint64_t>(b) * top_k_limit) : nullptr;
            const uint32_t n_active = use_idx ? top_k_limit : n_kv;
            hipLaunchKernelGGL(dsa_mqa_decode_kernel, dim3(NC5F_DSA_Q_HEADS), dim3(256u), 0, s,
                               out_BxQdim + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM,
                               q_BxQdim + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM,
                               k_cache_bf16, v_cache_bf16, idx_ptr, n_active, block_table_or_null);
            if (hipGetLastError() != hipSuccess) return false;
        }
        return true;
    }
    const uint32_t h_groups = NC5F_DSA_Q_HEADS / 16u;
    hipLaunchKernelGGL(dsa_mqa_decode_splitk_kernel, dim3(kDsaDecodeSplitK, B * h_groups), dim3(256u), 0, s,
                       splitk_scratch_f32, q_BxQdim, k_cache_bf16, v_cache_bf16,
                       indices_BxTopK_or_null, pos0, top_k_limit, block_table_or_null);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(dsa_mqa_splitk_merge_kernel, dim3(NC5F_DSA_Q_HEADS, B), dim3(256u), 0, s,
                       out_BxQdim, splitk_scratch_f32);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_mqa_decode_batch_bf16(uint16_t       *out_BxQdim,
                                                    float          *splitk_scratch_f32,
                                                    const uint16_t *q_BxQdim,
                                                    const uint16_t *k_cache_bf16,
                                                    const uint16_t *v_cache_bf16,
                                                    const int32_t  *indices_BxTopK_or_null,
                                                    uint32_t        pos0,
                                                    uint32_t        B,
                                                    uint32_t        top_k_limit,
                                                    void           *stream)
{
    return nc5f_rocm_dsa_mqa_decode_batch_paged_bf16(
        out_BxQdim, splitk_scratch_f32, q_BxQdim, k_cache_bf16, v_cache_bf16,
        indices_BxTopK_or_null, pos0, B, top_k_limit, nullptr, stream);
}

extern "C" bool nc5f_rocm_dsa_kv_append_multislot(uint16_t                      *k_cache_bf16,
                                                  uint16_t                      *v_cache_bf16,
                                                  uint16_t                      *idx_k_cache_bf16,
                                                  const uint16_t                *k_Bx256,
                                                  const uint16_t                *v_Bx256,
                                                  const uint16_t                *idx_k_raw_Bx128,
                                                  const float                   *idx_k_norm_w_f32,
                                                  const float                   *idx_k_norm_b_f32,
                                                  float                          ln_eps,
                                                  const nc5f_multislot_dsa_desc *desc,
                                                  void                          *stream)
{
    if (!desc || desc->B == 0u || desc->B > NC5F_DSA_MULTISLOT_MAX_B) return false;
    hipLaunchKernelGGL(dsa_kv_append_multislot_kernel, dim3(desc->B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       k_cache_bf16, v_cache_bf16, idx_k_cache_bf16,
                       k_Bx256, v_Bx256, idx_k_raw_Bx128,
                       idx_k_norm_w_f32, idx_k_norm_b_f32, ln_eps, *desc);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_indexer_top_k_multislot(int32_t                       *out_indices_BxTopK,
                                                      float                         *scratch_scores_BxCtx,
                                                      uint32_t                       score_stride,
                                                      const uint16_t                *q_idx_BxHx128,
                                                      const uint16_t                *k_idx_cache_bf16,
                                                      const float                   *w_idx_BxH,
                                                      uint32_t                       top_k,
                                                      const nc5f_multislot_dsa_desc *desc,
                                                      void                          *stream)
{
    if (!desc || desc->B == 0u || desc->B > NC5F_DSA_MULTISLOT_MAX_B) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    constexpr uint32_t kIdxQStride = NC5F_DSA_INDEXER_HEADS * NC5F_DSA_INDEXER_HEAD_DIM;
    MultislotTopkArgs targs{};
    uint32_t n_sparse = 0u;
    for (uint32_t b = 0u; b < desc->B; ++b) {
        const uint32_t n_kv = desc->pos[b] + 1u;
        if (n_kv <= top_k) continue;
        const uint32_t blocks = (n_kv + 63u) / 64u;
        hipLaunchKernelGGL(dsa_indexer_scores_tile_kernel, dim3(blocks), dim3(256u), 0, s,
                           scratch_scores_BxCtx + static_cast<uint64_t>(b) * score_stride,
                           score_stride,
                           q_idx_BxHx128 + static_cast<uint64_t>(b) * kIdxQStride,
                           k_idx_cache_bf16,
                           w_idx_BxH + static_cast<uint64_t>(b) * NC5F_DSA_INDEXER_HEADS,
                           n_kv, 1u, desc->block_table[b]);
        if (hipGetLastError() != hipSuccess) return false;
        targs.row_idx[n_sparse] = b;
        targs.n_kv[n_sparse] = n_kv;
        n_sparse++;
    }
    if (n_sparse > 0u) {
        hipLaunchKernelGGL(dsa_topk_select_radix_multislot_kernel, dim3(n_sparse), dim3(256u), 0, s,
                           out_indices_BxTopK, scratch_scores_BxCtx, score_stride, top_k, targs);
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

extern "C" bool nc5f_rocm_dsa_mqa_decode_multislot_bf16(uint16_t                      *out_BxQdim,
                                                        float                         *splitk_scratch_f32,
                                                        const uint16_t                *q_BxQdim,
                                                        const uint16_t                *k_cache_bf16,
                                                        const uint16_t                *v_cache_bf16,
                                                        const int32_t                 *indices_BxTopK_or_null,
                                                        uint32_t                       top_k_limit,
                                                        const nc5f_multislot_dsa_desc *desc,
                                                        void                          *stream)
{
    if (!desc || desc->B == 0u || desc->B > NC5F_DSA_MULTISLOT_MAX_B) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);

    MultislotSplitkArgs sk{};
    uint32_t n_sk = 0u;
    for (uint32_t b = 0u; b < desc->B; ++b) {
        const uint32_t n_kv = desc->pos[b] + 1u;
        if (!splitk_scratch_f32 || n_kv <= 128u) {
            const bool use_idx = (indices_BxTopK_or_null != nullptr) && (n_kv > top_k_limit);
            const int32_t *idx_ptr = use_idx ? (indices_BxTopK_or_null + static_cast<uint64_t>(b) * top_k_limit) : nullptr;
            const uint32_t n_active = use_idx ? top_k_limit : n_kv;
            hipLaunchKernelGGL(dsa_mqa_decode_kernel, dim3(NC5F_DSA_Q_HEADS), dim3(256u), 0, s,
                               out_BxQdim + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM,
                               q_BxQdim + static_cast<uint64_t>(b) * NC5F_DSA_Q_DIM,
                               k_cache_bf16, v_cache_bf16, idx_ptr, n_active, desc->block_table[b]);
            if (hipGetLastError() != hipSuccess) return false;
        } else {
            sk.block_table[n_sk] = desc->block_table[b];
            sk.pos[n_sk] = desc->pos[b];
            sk.row_idx[n_sk] = b;
            n_sk++;
        }
    }
    if (n_sk > 0u) {
        const uint32_t h_groups = NC5F_DSA_Q_HEADS / 16u;
        hipLaunchKernelGGL(dsa_mqa_decode_splitk_multislot_kernel, dim3(kDsaDecodeSplitK, n_sk * h_groups),
                           dim3(256u), 0, s,
                           splitk_scratch_f32, q_BxQdim, k_cache_bf16, v_cache_bf16,
                           indices_BxTopK_or_null, top_k_limit, sk);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL(dsa_mqa_splitk_merge_multislot_kernel, dim3(NC5F_DSA_Q_HEADS, n_sk),
                           dim3(256u), 0, s,
                           out_BxQdim, splitk_scratch_f32, sk);
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

namespace {

__global__ __launch_bounds__(128)
void nc5f_q8_128_gemv_f32_kernel(float          *out,
                                 const int8_t   *q8,
                                 const float    *scales,
                                 const uint16_t *input,
                                 uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t blocks = cols >> 7;
    const int8_t *qrow = q8 + static_cast<uint64_t>(row) * cols;
    const float  *srow = scales + static_cast<uint64_t>(row) * blocks;

    float acc = 0.0f;
    for (uint32_t b = tid; b < blocks; b += blockDim.x) {
        const uint32_t base = b << 7;
        const int8_t *qb = qrow + base;
        const uint16_t *ib = input + base;
        float bsum = 0.0f;
#pragma unroll 4
        for (uint32_t k = 0u; k < 128u; k += 4u) {
            const uint2 in2 = *reinterpret_cast<const uint2 *>(ib + k);
            const char4 q4  = *reinterpret_cast<const char4 *>(qb + k);
            bsum += static_cast<float>(q4.x) * bf16_to_f32(static_cast<uint16_t>(in2.x & 0xffffu));
            bsum += static_cast<float>(q4.y) * bf16_to_f32(static_cast<uint16_t>(in2.x >> 16u));
            bsum += static_cast<float>(q4.z) * bf16_to_f32(static_cast<uint16_t>(in2.y & 0xffffu));
            bsum += static_cast<float>(q4.w) * bf16_to_f32(static_cast<uint16_t>(in2.y >> 16u));
        }
        acc += bsum * srow[b];
    }
    acc = warp_sum32(acc);
    __shared__ float s_w[4];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        out[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

__global__ __launch_bounds__(1024)
void nc5f_argmax_f32_kernel(uint32_t    *out_idx,
                            float       *out_val,
                            const float *logits,
                            uint32_t     count)
{
    __shared__ float    s_val[32];
    __shared__ uint32_t s_idx[32];
    const uint32_t tid = threadIdx.x;
    const uint32_t quads = count >> 2;
    const float4 *lb4 = reinterpret_cast<const float4 *>(logits);
    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    for (uint32_t q = tid; q < quads; q += 1024u) {
        const float4 v4 = lb4[q];
        const uint32_t base = q << 2;
        if (v4.x > best_v || (v4.x == best_v && base      < best_i)) { best_v = v4.x; best_i = base; }
        if (v4.y > best_v || (v4.y == best_v && base + 1u < best_i)) { best_v = v4.y; best_i = base + 1u; }
        if (v4.z > best_v || (v4.z == best_v && base + 2u < best_i)) { best_v = v4.z; best_i = base + 2u; }
        if (v4.w > best_v || (v4.w == best_v && base + 3u < best_i)) { best_v = v4.w; best_i = base + 3u; }
    }
    for (uint32_t i = (quads << 2) + tid; i < count; i += 1024u) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor(best_v, d, 32);
        const uint32_t oi = __shfl_xor(best_i, d, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid < 32u) {
        best_v = s_val[tid];
        best_i = s_idx[tid];
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor(best_v, d, 32);
            const uint32_t oi = __shfl_xor(best_i, d, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (tid == 0u) {
            *out_idx = best_i;
            if (out_val) *out_val = best_v;
        }
    }
}

} // namespace

extern "C" bool nc5f_rocm_q8_128_gemv_f32(float          *out_f32,
                                          const int8_t   *quantized,
                                          const float    *scales,
                                          const uint16_t *input_bf16,
                                          uint32_t        rows,
                                          uint32_t        cols,
                                          void           *stream)
{
    hipLaunchKernelGGL(nc5f_q8_128_gemv_f32_kernel, dim3(rows), dim3(128u), 0,
                       static_cast<hipStream_t>(stream),
                       out_f32, quantized, scales, input_bf16, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_argmax_f32(uint32_t    *out_index,
                                     float       *out_value,
                                     const float *logits_f32,
                                     uint32_t     count,
                                     void        *stream)
{
    hipLaunchKernelGGL(nc5f_argmax_f32_kernel, dim3(1u), dim3(1024u), 0,
                       static_cast<hipStream_t>(stream),
                       out_index, out_value, logits_f32, count);
    return hipGetLastError() == hipSuccess;
}

struct Nc5fLogitCandDev {
    float    val;
    uint32_t id;
};

__global__ void compact_top_logits_kernel(Nc5fLogitCandDev *out_cands,
                                          uint32_t         *out_count,
                                          const float      *logits,
                                          uint32_t          vocab,
                                          float             threshold,
                                          uint32_t          max_out)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = idx; i < vocab; i += stride) {
        const float v = logits[i];
        if (v >= threshold) {
            const uint32_t slot = atomicAdd(out_count, 1u);
            if (slot < max_out) {
                out_cands[slot].val = v;
                out_cands[slot].id  = i;
            }
        }
    }
}

extern "C" bool nc5f_rocm_compact_top_logits(void        *out_cands_dev,
                                             uint32_t    *out_count_dev,
                                             const float *logits_f32,
                                             uint32_t     vocab_size,
                                             float        threshold,
                                             uint32_t     max_out,
                                             void        *stream)
{
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (hipMemsetAsync(out_count_dev, 0, sizeof(uint32_t), s) != hipSuccess) return false;
    compact_top_logits_kernel<<<256, 256, 0, s>>>(
        reinterpret_cast<Nc5fLogitCandDev *>(out_cands_dev),
        out_count_dev, logits_f32, vocab_size, threshold, max_out);
    return hipGetLastError() == hipSuccess;
}

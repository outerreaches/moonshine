#include "nc5f_batch_ops.h"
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

__device__ __forceinline__ float warp_sum32(float v)
{
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

__device__ __forceinline__ float relu2_clamp16(float x)
{
    if (x <= 0.0f) return 0.0f;
    float y = NC5F_RELU_CLAMP * tanhf(x * (1.0f / NC5F_RELU_CLAMP));
    return y * y;
}

__device__ __constant__ float kBatchFp4Lut[16] = {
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
    s += kBatchFp4Lut[ pk        & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.x & 0xffffu));
    s += kBatchFp4Lut[(pk >>  4) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.x >> 16u));
    s += kBatchFp4Lut[(pk >>  8) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.y & 0xffffu));
    s += kBatchFp4Lut[(pk >> 12) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.y >> 16u));
    s += kBatchFp4Lut[(pk >> 16) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.z & 0xffffu));
    s += kBatchFp4Lut[(pk >> 20) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.z >> 16u));
    s += kBatchFp4Lut[(pk >> 24) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.w & 0xffffu));
    s += kBatchFp4Lut[(pk >> 28) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.w >> 16u));
    return s;
}

/* Weight-reuse Q8_128 small-batch GEMM (B = 1..4): reads Q8 weight & scale ONCE across all B tokens! */
template <uint32_t B, bool OutF32>
__global__ __launch_bounds__(256)
void q8_128_gemm_small_kernel(void           *out,
                              const int8_t   *q8,
                              const float    *scales,
                              const uint16_t *input,
                              uint32_t        rows,
                              uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t octets = cols >> 3;
    const uint32_t blocks = cols >> 7;
    const uint64_t *w_oct = reinterpret_cast<const uint64_t *>(q8 + static_cast<uint64_t>(row) * cols);
    const float    *s_row = scales + static_cast<uint64_t>(row) * blocks;

    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t o = tid; o < octets; o += 256u) {
        const uint64_t pw = w_oct[o];
        const float sc = s_row[o >> 4];
        float wf[8];
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            wf[i] = static_cast<float>(static_cast<int8_t>(pw >> (i * 8u))) * sc;
        }
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 x4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols)[o];
            acc[b] += wf[0] * bf16_to_f32(static_cast<uint16_t>(x4.x & 0xffffu));
            acc[b] += wf[1] * bf16_to_f32(static_cast<uint16_t>(x4.x >> 16u));
            acc[b] += wf[2] * bf16_to_f32(static_cast<uint16_t>(x4.y & 0xffffu));
            acc[b] += wf[3] * bf16_to_f32(static_cast<uint16_t>(x4.y >> 16u));
            acc[b] += wf[4] * bf16_to_f32(static_cast<uint16_t>(x4.z & 0xffffu));
            acc[b] += wf[5] * bf16_to_f32(static_cast<uint16_t>(x4.z >> 16u));
            acc[b] += wf[6] * bf16_to_f32(static_cast<uint16_t>(x4.w & 0xffffu));
            acc[b] += wf[7] * bf16_to_f32(static_cast<uint16_t>(x4.w >> 16u));
        }
    }

    __shared__ float s_w[B][8];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        float ws = warp_sum32(acc[b]);
        if (lane == 0u) s_w[b][wid] = ws;
    }
    __syncthreads();
    if (tid < B) {
        float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                  + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
        if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(tid) * rows + row] = tot;
        else static_cast<uint16_t *>(out)[static_cast<uint64_t>(tid) * rows + row] = f32_to_bf16_rne(tot);
    }
}

/* Weight-reuse BF16 small-batch GEMM (B = 1..4). */
template <uint32_t B, bool OutF32>
__global__ __launch_bounds__(256)
void bf16_gemm_small_kernel(void           *out,
                            const uint16_t *weights,
                            const uint16_t *input,
                            uint32_t        rows,
                            uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t octets = cols >> 3;
    const uint4 *w_oct = reinterpret_cast<const uint4 *>(weights + static_cast<uint64_t>(row) * cols);

    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t o = tid; o < octets; o += 256u) {
        const uint4 w4 = w_oct[o];
        const float w0 = bf16_to_f32(static_cast<uint16_t>(w4.x & 0xffffu));
        const float w1 = bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u));
        const float w2 = bf16_to_f32(static_cast<uint16_t>(w4.y & 0xffffu));
        const float w3 = bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u));
        const float w4f = bf16_to_f32(static_cast<uint16_t>(w4.z & 0xffffu));
        const float w5 = bf16_to_f32(static_cast<uint16_t>(w4.z >> 16u));
        const float w6 = bf16_to_f32(static_cast<uint16_t>(w4.w & 0xffffu));
        const float w7 = bf16_to_f32(static_cast<uint16_t>(w4.w >> 16u));
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 x4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols)[o];
            acc[b] += w0  * bf16_to_f32(static_cast<uint16_t>(x4.x & 0xffffu));
            acc[b] += w1  * bf16_to_f32(static_cast<uint16_t>(x4.x >> 16u));
            acc[b] += w2  * bf16_to_f32(static_cast<uint16_t>(x4.y & 0xffffu));
            acc[b] += w3  * bf16_to_f32(static_cast<uint16_t>(x4.y >> 16u));
            acc[b] += w4f * bf16_to_f32(static_cast<uint16_t>(x4.z & 0xffffu));
            acc[b] += w5  * bf16_to_f32(static_cast<uint16_t>(x4.z >> 16u));
            acc[b] += w6  * bf16_to_f32(static_cast<uint16_t>(x4.w & 0xffffu));
            acc[b] += w7  * bf16_to_f32(static_cast<uint16_t>(x4.w >> 16u));
        }
    }

    __shared__ float s_w[B][8];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        float ws = warp_sum32(acc[b]);
        if (lane == 0u) s_w[b][wid] = ws;
    }
    __syncthreads();
    if (tid < B) {
        float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                  + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
        if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(tid) * rows + row] = tot;
        else static_cast<uint16_t *>(out)[static_cast<uint64_t>(tid) * rows + row] = f32_to_bf16_rne(tot);
    }
}

/* Weight-reuse F32 matrix x BF16 small-batch GEMM (router & indexer.proj). */
template <uint32_t B>
__global__ __launch_bounds__(128)
void f32_gemm_small_kernel(float          *out,
                           const float    *weights,
                           const uint16_t *input,
                           uint32_t        rows,
                           uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *wrow = weights + static_cast<uint64_t>(row) * cols;
    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t c = tid * 4u; c + 3u < cols; c += 512u) {
        const float4 w4 = *reinterpret_cast<const float4 *>(wrow + c);
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint2 i2 = *reinterpret_cast<const uint2 *>(input + static_cast<uint64_t>(b) * cols + c);
            acc[b] += w4.x * bf16_to_f32(static_cast<uint16_t>(i2.x & 0xffffu));
            acc[b] += w4.y * bf16_to_f32(static_cast<uint16_t>(i2.x >> 16u));
            acc[b] += w4.z * bf16_to_f32(static_cast<uint16_t>(i2.y & 0xffffu));
            acc[b] += w4.w * bf16_to_f32(static_cast<uint16_t>(i2.y >> 16u));
        }
    }
    __shared__ float s_w[B][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        float ws = warp_sum32(acc[b]);
        if (lane == 0u) s_w[b][wid] = ws;
    }
    __syncthreads();
    if (tid < B) {
        out[static_cast<uint64_t>(tid) * rows + row] = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3];
    }
}

/* Grouped MXFP4 UP projection (reads packed+scales ONCE across B_exp tokens selecting same expert!). */
template <uint32_t Bexp>
__global__ __launch_bounds__(128)
void mxfp4_grouped_up_kernel(uint16_t       *out_inter,
                             const uint8_t  *packed,
                             const uint8_t  *scales,
                             const uint16_t *latent_all,
                             uint32_t        t0, uint32_t t1, uint32_t t2, uint32_t t3,
                             uint32_t        rows,
                             uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t groups = cols >> 5;
    const uint4   *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint32_t tids[4] = { t0, t1, t2, t3 };

    float acc[Bexp];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = 0.0f;

    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint4 pk = pk_row[g];
        const float sc = e8m0_to_f32(sc_row[g]);
        const uint32_t ib = g * 4u;
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) {
            const uint4 *in_p = reinterpret_cast<const uint4 *>(latent_all + static_cast<uint64_t>(tids[b]) * cols);
            float gs = dot8_fp4_bf16(pk.x, in_p[ib + 0u])
                     + dot8_fp4_bf16(pk.y, in_p[ib + 1u])
                     + dot8_fp4_bf16(pk.z, in_p[ib + 2u])
                     + dot8_fp4_bf16(pk.w, in_p[ib + 3u]);
            acc[b] += gs * sc;
        }
    }
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        float tot = warp_sum32(acc[b]);
        if (lane == 0u) {
            out_inter[static_cast<uint64_t>(b) * rows + row] = f32_to_bf16_rne(relu2_clamp16(tot));
        }
    }
}

/* Grouped MXFP4 DOWN projection writing directly to each token's deterministic slot (tok, k_idx). */
template <uint32_t Bexp>
__global__ __launch_bounds__(128)
void mxfp4_grouped_down_kernel(float          *latent_slots_all,
                               const uint8_t  *packed,
                               const uint8_t  *scales,
                               const uint16_t *inter_b,
                               uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                               float    w0, float    w1, float    w2, float    w3,
                               uint32_t rows,
                               uint32_t cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t groups = cols >> 5;
    const uint4   *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint32_t dst_slots[4] = { d0, d1, d2, d3 };
    const float    ws[4]        = { w0, w1, w2, w3 };

    float acc[Bexp];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = 0.0f;

    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint4 pk = pk_row[g];
        const float sc = e8m0_to_f32(sc_row[g]);
        const uint32_t ib = g * 4u;
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) {
            const uint4 *in_p = reinterpret_cast<const uint4 *>(inter_b + static_cast<uint64_t>(b) * cols);
            float gs = dot8_fp4_bf16(pk.x, in_p[ib + 0u])
                     + dot8_fp4_bf16(pk.y, in_p[ib + 1u])
                     + dot8_fp4_bf16(pk.z, in_p[ib + 2u])
                     + dot8_fp4_bf16(pk.w, in_p[ib + 3u]);
            acc[b] += gs * sc;
        }
    }
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        float tot = warp_sum32(acc[b]);
        if (lane == 0u) {
            latent_slots_all[static_cast<uint64_t>(dst_slots[b]) * rows + row] = ws[b] * tot;
        }
    }
}

/* Batched embed_init_hc (up to 4 tokens passed by value -> zero H2D copy!). */
__global__ void embed_init_hc_batch_kernel(float          *streams,
                                           const uint16_t *embd,
                                           uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                           uint32_t hidden)
{
    const uint32_t b = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const uint32_t tids[4] = { t0, t1, t2, t3 };
    const float v = bf16_to_f32(embd[static_cast<uint64_t>(tids[b]) * hidden + i]);
    float *sb = streams + static_cast<uint64_t>(b) * 3u * hidden;
    sb[i] = v;
    sb[hidden + i] = v;
    sb[2u * hidden + i] = v;
}

__global__ void hc_read_rmsnorm_batch_kernel(uint16_t    *out_bf16,
                                             float       *out_f32,
                                             const float *streams,
                                             const float *hc_read,
                                             const float *norm_w,
                                             uint32_t     hidden,
                                             float        eps)
{
    __shared__ double s_red[256];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
    const float *sb = streams + static_cast<uint64_t>(b) * 3u * hidden;
    const float *s0 = sb, *s1 = sb + hidden, *s2 = sb + 2u * hidden;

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
    uint16_t *ob = out_bf16 + static_cast<uint64_t>(b) * hidden;
    float    *of = out_f32 ? (out_f32 + static_cast<uint64_t>(b) * hidden) : nullptr;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        const float x = (w0 * s0[i] + w1 * s1[i] + w2 * s2[i]) * inv_rms * norm_w[i];
        ob[i] = f32_to_bf16_rne(x);
        if (of) of[i] = x;
    }
}

__global__ void hc_write_bf16_batch_kernel(float          *streams,
                                           const float    *hc_mix,
                                           const float    *hc_write,
                                           const uint16_t *update_bf16,
                                           uint32_t        hidden)
{
    const uint32_t b = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float *sb = streams + static_cast<uint64_t>(b) * 3u * hidden;
    const float x0 = sb[i], x1 = sb[hidden + i], x2 = sb[2u * hidden + i];
    const float u  = bf16_to_f32(update_bf16[static_cast<uint64_t>(b) * hidden + i]);
    sb[i]              = hc_mix[0] * x0 + hc_mix[1] * x1 + hc_mix[2] * x2 + hc_write[0] * u;
    sb[hidden + i]     = hc_mix[3] * x0 + hc_mix[4] * x1 + hc_mix[5] * x2 + hc_write[1] * u;
    sb[2u * hidden + i]= hc_mix[6] * x0 + hc_mix[7] * x1 + hc_mix[8] * x2 + hc_write[2] * u;
}

__global__ void sum10_rmsnorm_batch_kernel(uint16_t    *out,
                                           const float *slots,
                                           const float *weight,
                                           uint32_t     dim,
                                           uint32_t     n_slots,
                                           float        eps)
{
    __shared__ double s_red[256];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *sb = slots + static_cast<uint64_t>(b) * n_slots * dim;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0u; k < n_slots; ++k) v += sb[k * dim + i];
        local += static_cast<double>(v) * static_cast<double>(v);
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(dim)) + eps);
    uint16_t *ob = out + static_cast<uint64_t>(b) * dim;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0u; k < n_slots; ++k) v += sb[k * dim + i];
        ob[i] = f32_to_bf16_rne(v * inv_rms * weight[i]);
    }
}

__global__ void router_top10_batch_kernel(uint16_t    *out_ids,
                                          float       *out_weights,
                                          const float *logits,
                                          const float *bias,
                                          uint32_t     n_experts,
                                          uint32_t     top_k,
                                          float        scale)
{
    __shared__ float s_sel[512];
    __shared__ float s_log[512];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *lb = logits + static_cast<uint64_t>(b) * n_experts;
    for (uint32_t i = tid; i < n_experts; i += blockDim.x) {
        const float lg = lb[i];
        s_log[i] = lg;
        s_sel[i] = bias ? (lg + bias[i]) : lg;
    }
    __syncthreads();
    if (tid == 0u) {
        uint16_t *oi = out_ids + static_cast<uint64_t>(b) * top_k;
        float    *ow = out_weights + static_cast<uint64_t>(b) * top_k;
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t best_i = 0u;
            float best_v = -FLT_MAX;
            for (uint32_t e = 0u; e < n_experts; ++e) {
                if (s_sel[e] > best_v) { best_v = s_sel[e]; best_i = e; }
            }
            s_sel[best_i] = -FLT_MAX;
            oi[k] = static_cast<uint16_t>(best_i);
            const float prob = 1.0f / (1.0f + expf(-s_log[best_i]));
            ow[k] = prob;
            wsum += prob;
        }
        const float norm = (wsum > 0.0f) ? (scale / wsum) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) ow[k] *= norm;
    }
}

__global__ void argmax_f32_batch_kernel(uint32_t    *out_ids,
                                        float       *out_vals,
                                        const float *logits,
                                        uint32_t     vocab_size)
{
    __shared__ float    s_val[256];
    __shared__ uint32_t s_idx[256];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *lb = logits + static_cast<uint64_t>(b) * vocab_size;
    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        const float v = lb[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] ||
                (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_ids[b] = s_idx[0];
        if (out_vals) out_vals[b] = s_val[0];
    }
}

/* MTP concat(RMSNorm(embd[tok], enorm), RMSNorm(h, hnorm)) -> BF16[2 * hidden]. */
__global__ void mtp_concat_enorm_hnorm_kernel(uint16_t       *out_2H,
                                              const uint16_t *embd,
                                              uint32_t        token_id,
                                              const float    *h_f32,
                                              const float    *enorm_w,
                                              const float    *hnorm_w,
                                              uint32_t        hidden,
                                              float           eps)
{
    __shared__ double s_red[256];
    const uint32_t half = blockIdx.x; /* 0 = enorm(embd), 1 = hnorm(h) */
    const uint32_t tid = threadIdx.x;
    const uint16_t *erow = embd + static_cast<uint64_t>(token_id) * hidden;

    if (half == 0u) {
        double local = 0.0;
        for (uint32_t i = tid; i < hidden; i += blockDim.x) {
            const double v = static_cast<double>(bf16_to_f32(erow[i]));
            local += v * v;
        }
        s_red[tid] = local;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float inv = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(hidden)) + eps);
        for (uint32_t i = tid; i < hidden; i += blockDim.x) {
            out_2H[i] = f32_to_bf16_rne(bf16_to_f32(erow[i]) * inv * enorm_w[i]);
        }
    } else {
        if (!h_f32) {
            for (uint32_t i = tid; i < hidden; i += blockDim.x) out_2H[hidden + i] = 0u;
            return;
        }
        double local = 0.0;
        for (uint32_t i = tid; i < hidden; i += blockDim.x) {
            const double v = static_cast<double>(h_f32[i]);
            local += v * v;
        }
        s_red[tid] = local;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float inv = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(hidden)) + eps);
        for (uint32_t i = tid; i < hidden; i += blockDim.x) {
            out_2H[hidden + i] = f32_to_bf16_rne(h_f32[i] * inv * hnorm_w[i]);
        }
    }
}

__global__ void rmsnorm_bf16_kernel(uint16_t       *out_bf16,
                                    float          *out_f32,
                                    const uint16_t *x_bf16,
                                    const float    *w_f32,
                                    uint32_t        dim,
                                    float           eps)
{
    __shared__ double s_red[256];
    const uint32_t tid = threadIdx.x;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const double v = static_cast<double>(bf16_to_f32(x_bf16[i]));
        local += v * v;
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(dim)) + eps);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float y = bf16_to_f32(x_bf16[i]) * inv * w_f32[i];
        if (out_bf16) out_bf16[i] = f32_to_bf16_rne(y);
        if (out_f32)  out_f32[i] = y;
    }
}

} // namespace

extern "C" bool nc5f_rocm_q8_128_gemm_b_bf16(uint16_t *out, const int8_t *q8, const float *scales,
                                             const uint16_t *in, uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (B) {
    case 1u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<1u, false>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    case 2u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<2u, false>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    case 3u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<3u, false>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    case 4u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<4u, false>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_q8_128_gemm_b_f32(float *out, const int8_t *q8, const float *scales,
                                            const uint16_t *in, uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (B) {
    case 1u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<1u, true>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    case 2u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<2u, true>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    case 3u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<3u, true>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    case 4u: hipLaunchKernelGGL((q8_128_gemm_small_kernel<4u, true>), dim3(rows), dim3(256u), 0, s, out, q8, scales, in, rows, cols); break;
    default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_bf16_gemm_b_bf16(uint16_t *out, const uint16_t *w, const uint16_t *in,
                                           uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (B) {
    case 1u: hipLaunchKernelGGL((bf16_gemm_small_kernel<1u, false>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    case 2u: hipLaunchKernelGGL((bf16_gemm_small_kernel<2u, false>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    case 3u: hipLaunchKernelGGL((bf16_gemm_small_kernel<3u, false>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    case 4u: hipLaunchKernelGGL((bf16_gemm_small_kernel<4u, false>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_bf16_gemm_b_f32(float *out, const uint16_t *w, const uint16_t *in,
                                          uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (B) {
    case 1u: hipLaunchKernelGGL((bf16_gemm_small_kernel<1u, true>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    case 2u: hipLaunchKernelGGL((bf16_gemm_small_kernel<2u, true>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    case 3u: hipLaunchKernelGGL((bf16_gemm_small_kernel<3u, true>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    case 4u: hipLaunchKernelGGL((bf16_gemm_small_kernel<4u, true>), dim3(rows), dim3(256u), 0, s, out, w, in, rows, cols); break;
    default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_f32_gemm_b_bf16_in(float *out, const float *w, const uint16_t *in,
                                             uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (B) {
    case 1u: hipLaunchKernelGGL((f32_gemm_small_kernel<1u>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
    case 2u: hipLaunchKernelGGL((f32_gemm_small_kernel<2u>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
    case 3u: hipLaunchKernelGGL((f32_gemm_small_kernel<3u>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
    case 4u: hipLaunchKernelGGL((f32_gemm_small_kernel<4u>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
    default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_mxfp4_expert_grouped(uint16_t               *inter_Bx7168,
                                               float                  *latent_slots_Bx10x1536,
                                               const uint8_t          *base,
                                               const uint16_t         *latent_in_Bx1536,
                                               const nc5f_expert_group *grp,
                                               void                   *stream)
{
    if (!grp || grp->count == 0u || grp->count > 4u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint8_t *up_pk = base;
    const uint8_t *up_sc = base + NC5F_EXPERT_UP_PACKED_BYTES;
    const uint8_t *dn_pk = up_sc + NC5F_EXPERT_UP_SCALE_BYTES;
    const uint8_t *dn_sc = dn_pk + NC5F_EXPERT_DOWN_PACKED_BYTES;
    const uint32_t up_blks = (NC5F_MOE_INTERMEDIATE_SIZE + 3u) / 4u;
    const uint32_t dn_blks = (NC5F_MOE_LATENT_SIZE + 3u) / 4u;

    const uint32_t t0 = grp->tok_idx[0], t1 = grp->count > 1 ? grp->tok_idx[1] : 0u;
    const uint32_t t2 = grp->count > 2 ? grp->tok_idx[2] : 0u, t3 = grp->count > 3 ? grp->tok_idx[3] : 0u;
    const uint32_t d0 = grp->tok_idx[0] * NC5F_EXPERTS_PER_TOKEN + grp->k_idx[0];
    const uint32_t d1 = grp->count > 1 ? (grp->tok_idx[1] * NC5F_EXPERTS_PER_TOKEN + grp->k_idx[1]) : 0u;
    const uint32_t d2 = grp->count > 2 ? (grp->tok_idx[2] * NC5F_EXPERTS_PER_TOKEN + grp->k_idx[2]) : 0u;
    const uint32_t d3 = grp->count > 3 ? (grp->tok_idx[3] * NC5F_EXPERTS_PER_TOKEN + grp->k_idx[3]) : 0u;
    const float w0 = grp->weight[0], w1 = grp->count > 1 ? grp->weight[1] : 0.0f;
    const float w2 = grp->count > 2 ? grp->weight[2] : 0.0f, w3 = grp->count > 3 ? grp->weight[3] : 0.0f;

    switch (grp->count) {
    case 1u:
        hipLaunchKernelGGL((mxfp4_grouped_up_kernel<1u>), dim3(up_blks), dim3(128u), 0, s,
                           inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3,
                           NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        hipLaunchKernelGGL((mxfp4_grouped_down_kernel<1u>), dim3(dn_blks), dim3(128u), 0, s,
                           latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3,
                           NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    case 2u:
        hipLaunchKernelGGL((mxfp4_grouped_up_kernel<2u>), dim3(up_blks), dim3(128u), 0, s,
                           inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3,
                           NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        hipLaunchKernelGGL((mxfp4_grouped_down_kernel<2u>), dim3(dn_blks), dim3(128u), 0, s,
                           latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3,
                           NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    case 3u:
        hipLaunchKernelGGL((mxfp4_grouped_up_kernel<3u>), dim3(up_blks), dim3(128u), 0, s,
                           inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3,
                           NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        hipLaunchKernelGGL((mxfp4_grouped_down_kernel<3u>), dim3(dn_blks), dim3(128u), 0, s,
                           latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3,
                           NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    case 4u:
        hipLaunchKernelGGL((mxfp4_grouped_up_kernel<4u>), dim3(up_blks), dim3(128u), 0, s,
                           inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3,
                           NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        hipLaunchKernelGGL((mxfp4_grouped_down_kernel<4u>), dim3(dn_blks), dim3(128u), 0, s,
                           latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3,
                           NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_embed_init_hc_batch(float *streams, const uint16_t *embd,
                                              const uint32_t *tids, uint32_t B, uint32_t hidden, void *stream)
{
    uint32_t t0 = tids[0], t1 = B > 1 ? tids[1] : 0u, t2 = B > 2 ? tids[2] : 0u, t3 = B > 3 ? tids[3] : 0u;
    hipLaunchKernelGGL(embed_init_hc_batch_kernel, dim3((hidden + 255u) / 256u, B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), streams, embd, t0, t1, t2, t3, hidden);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_hc_read_rmsnorm_batch(uint16_t *out_bf16, float *out_f32_opt,
                                                const float *streams, const float *hc_read, const float *norm_w,
                                                uint32_t B, uint32_t hidden, float eps, void *stream)
{
    hipLaunchKernelGGL(hc_read_rmsnorm_batch_kernel, dim3(B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, out_f32_opt, streams, hc_read, norm_w, hidden, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_hc_write_bf16_batch(float *streams, const float *hc_mix, const float *hc_write,
                                              const uint16_t *update_bf16, uint32_t B, uint32_t hidden, void *stream)
{
    hipLaunchKernelGGL(hc_write_bf16_batch_kernel, dim3((hidden + 255u) / 256u, B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), streams, hc_mix, hc_write, update_bf16, hidden);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_sum10_rmsnorm_batch(uint16_t *out, const float *slots, const float *weight,
                                              uint32_t B, uint32_t dim, uint32_t n_slots, float eps, void *stream)
{
    hipLaunchKernelGGL(sum10_rmsnorm_batch_kernel, dim3(B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out, slots, weight, dim, n_slots, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_router_top10_batch(uint16_t *out_ids, float *out_w, const float *logits,
                                             const float *bias, uint32_t B, uint32_t n_exp, uint32_t top_k,
                                             float scale, void *stream)
{
    hipLaunchKernelGGL(router_top10_batch_kernel, dim3(B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_ids, out_w, logits, bias, n_exp, top_k, scale);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_argmax_f32_batch(uint32_t *out_ids, float *out_vals, const float *logits,
                                           uint32_t B, uint32_t vocab_size, void *stream)
{
    hipLaunchKernelGGL(argmax_f32_batch_kernel, dim3(B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_ids, out_vals, logits, vocab_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_mtp_concat_enorm_hnorm_bf16(uint16_t *out_2H, const uint16_t *embd, uint32_t token_id,
                                                      const float *h_f32, const float *enorm_w, const float *hnorm_w,
                                                      uint32_t hidden, float eps, void *stream)
{
    hipLaunchKernelGGL(mtp_concat_enorm_hnorm_kernel, dim3(2u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_2H, embd, token_id, h_f32, enorm_w, hnorm_w, hidden, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_rmsnorm_bf16_to_bf16(uint16_t *out_bf16, float *out_f32, const uint16_t *x_bf16,
                                               const float *w_f32, uint32_t dim, float eps, void *stream)
{
    hipLaunchKernelGGL(rmsnorm_bf16_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, out_f32, x_bf16, w_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

namespace {

__global__ void add_f32_bf16_kernel(float *dst, const float *a, const uint16_t *b, uint32_t count)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = a[i] + bf16_to_f32(b[i]);
}

__global__ void add3_f32_bf16_kernel(float *dst, const float *a, const uint16_t *b, const uint16_t *c, uint32_t count)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = a[i] + bf16_to_f32(b[i]) + bf16_to_f32(c[i]);
}

__global__ void rmsnorm_f32_dual_kernel(uint16_t *out_bf16, float *out_f32,
                                        const float *x, const float *w, uint32_t dim, float eps)
{
    __shared__ double s_red[256];
    const uint32_t tid = threadIdx.x;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float v = x[i];
        local += static_cast<double>(v) * static_cast<double>(v);
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(dim)) + eps);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float y = x[i] * inv * w[i];
        if (out_bf16) out_bf16[i] = f32_to_bf16_rne(y);
        if (out_f32) out_f32[i] = y;
    }
}

} /* namespace */

extern "C" bool nc5f_rocm_add_f32_bf16(float *dst, const float *a, const uint16_t *b, uint32_t count, void *stream)
{
    hipLaunchKernelGGL(add_f32_bf16_kernel, dim3((count + 255u) / 256u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), dst, a, b, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_add3_f32_bf16(float *dst, const float *a, const uint16_t *b, const uint16_t *c,
                                        uint32_t count, void *stream)
{
    hipLaunchKernelGGL(add3_f32_bf16_kernel, dim3((count + 255u) / 256u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), dst, a, b, c, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_rmsnorm_f32_dual(uint16_t *out_bf16, float *out_f32_opt, const float *x_f32,
                                           const float *w_f32, uint32_t dim, float eps, void *stream)
{
    hipLaunchKernelGGL(rmsnorm_f32_dual_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, out_f32_opt, x_f32, w_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

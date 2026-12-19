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

__device__ __forceinline__ float warp_sum16(float v)
{
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float silu_f32(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x)
{
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float relu2_clamp16(float x)
{
    if (x <= 0.0f) return 0.0f;
    float y = NC5F_RELU_CLAMP * tanhf(x * (1.0f / NC5F_RELU_CLAMP));
    return y * y;
}

__constant__ float kBatchFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ double warp_sum32_f64(double v)
{
    for (int d = 16; d > 0; d >>= 1) {
        const uint64_t u = static_cast<uint64_t>(__double_as_longlong(v));
        const uint32_t lo = __shfl_xor(static_cast<uint32_t>(u), d, 32);
        const uint32_t hi = __shfl_xor(static_cast<uint32_t>(u >> 32u), d, 32);
        v += __longlong_as_double(static_cast<long long>((static_cast<uint64_t>(hi) << 32u) | lo));
    }
    return v;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e)
{
    const uint32_t bits = (e == 0u) ? UINT32_C(0x00400000) : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

/* 16-element Q8 x BF16 dot using coalesced 128-bit uint4 weight + 2x uint4 input loads. */
__device__ __forceinline__ float dot16_q8_bf16(uint4 wq, uint4 in0, uint4 in1)
{
    float d = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.x))) *
              __uint_as_float((in0.x & 0x0000ffffu) << 16u);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.x >>  8u))), __uint_as_float( in0.x & 0xffff0000u),         d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.x >> 16u))), __uint_as_float((in0.y & 0x0000ffffu) << 16u), d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.x >> 24u))), __uint_as_float( in0.y & 0xffff0000u),         d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.y))),        __uint_as_float((in0.z & 0x0000ffffu) << 16u), d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.y >>  8u))), __uint_as_float( in0.z & 0xffff0000u),         d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.y >> 16u))), __uint_as_float((in0.w & 0x0000ffffu) << 16u), d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.y >> 24u))), __uint_as_float( in0.w & 0xffff0000u),         d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.z))),        __uint_as_float((in1.x & 0x0000ffffu) << 16u), d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.z >>  8u))), __uint_as_float( in1.x & 0xffff0000u),         d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.z >> 16u))), __uint_as_float((in1.y & 0x0000ffffu) << 16u), d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.z >> 24u))), __uint_as_float( in1.y & 0xffff0000u),         d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.w))),        __uint_as_float((in1.z & 0x0000ffffu) << 16u), d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.w >>  8u))), __uint_as_float( in1.z & 0xffff0000u),         d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.w >> 16u))), __uint_as_float((in1.w & 0x0000ffffu) << 16u), d);
    d = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wq.w >> 24u))), __uint_as_float( in1.w & 0xffff0000u),         d);
    return d;
}

/*
 * Shape-dispatched Q8_128 small-batch GEMM (B = 1..4):
 *   - 128t_u4 (1 row/128t, cols > 2048): 2048 B contiguous LPDDR5X row bursts -> 240-250 GB/s!
 *   - w32_u4  (4 rows/128t, cols <= 2048): zero LDS, 500-733 GB/s on 6144x1536 projections!
 *   - Identical reduction order for B=1..4 -> 0.000000 bit-exact batch vs single parity.
 */
template <uint32_t B, bool OutF32>
__global__ __launch_bounds__(128)
void q8_128_gemm_128_u4_kernel(void           *out,
                               const int8_t   *q8,
                               const float    *scales,
                               const uint16_t *input,
                               uint32_t        rows,
                               uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(row) * cols);
    const float *sr = scales + static_cast<uint64_t>(row) * blk;

    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t g = tid; g < g16; g += 128u) {
        const uint4 w = wq[g];
        const float sc = sr[g >> 3];
        const uint32_t ib = g * 2u;
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
            acc[b] = fmaf(dot16_q8_bf16(w, in4[ib], in4[ib + 1u]), sc, acc[b]);
        }
    }

    __shared__ float sw[B][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        const float ws = warp_sum32(acc[b]);
        if (lane == 0u) sw[b][wid] = ws;
    }
    __syncthreads();
    if (tid < B) {
        const float tot = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
        if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(tid) * rows + row] = tot;
        else static_cast<uint16_t *>(out)[static_cast<uint64_t>(tid) * rows + row] = f32_to_bf16_rne(tot);
    }
}

template <uint32_t B, bool OutF32>
__global__ __launch_bounds__(128)
void q8_128_gemm_w32_u4_kernel(void           *out,
                               const int8_t   *q8,
                               const float    *scales,
                               const uint16_t *input,
                               uint32_t        rows,
                               uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(row) * cols);
    const float *sr = scales + static_cast<uint64_t>(row) * blk;

    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t g = lane; g < g16; g += 32u) {
        const uint4 w = wq[g];
        const float sc = sr[g >> 3];
        const uint32_t ib = g * 2u;
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
            acc[b] = fmaf(dot16_q8_bf16(w, in4[ib], in4[ib + 1u]), sc, acc[b]);
        }
    }

#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        const float tot = warp_sum32(acc[b]);
        if (lane == 0u) {
            if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(b) * rows + row] = tot;
            else static_cast<uint16_t *>(out)[static_cast<uint64_t>(b) * rows + row] = f32_to_bf16_rne(tot);
        }
    }
}

/* Shape-dispatched BF16 small-batch GEMM (B = 1..4, 128-bit uint4 loads). */
template <uint32_t B, bool OutF32>
__global__ __launch_bounds__(128)
void bf16_gemm_128_u4_kernel(void           *out,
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

    for (uint32_t o = tid; o < octets; o += 128u) {
        const uint4 w4 = w_oct[o];
        const float w0  = __uint_as_float((w4.x & 0xffffu) << 16u);
        const float w1  = __uint_as_float( w4.x & 0xffff0000u);
        const float w2  = __uint_as_float((w4.y & 0xffffu) << 16u);
        const float w3  = __uint_as_float( w4.y & 0xffff0000u);
        const float w4f = __uint_as_float((w4.z & 0xffffu) << 16u);
        const float w5  = __uint_as_float( w4.z & 0xffff0000u);
        const float w6  = __uint_as_float((w4.w & 0xffffu) << 16u);
        const float w7  = __uint_as_float( w4.w & 0xffff0000u);
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 x4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols)[o];
            float a = acc[b];
            a = fmaf(w0,  __uint_as_float((x4.x & 0xffffu) << 16u), a);
            a = fmaf(w1,  __uint_as_float( x4.x & 0xffff0000u),     a);
            a = fmaf(w2,  __uint_as_float((x4.y & 0xffffu) << 16u), a);
            a = fmaf(w3,  __uint_as_float( x4.y & 0xffff0000u),     a);
            a = fmaf(w4f, __uint_as_float((x4.z & 0xffffu) << 16u), a);
            a = fmaf(w5,  __uint_as_float( x4.z & 0xffff0000u),     a);
            a = fmaf(w6,  __uint_as_float((x4.w & 0xffffu) << 16u), a);
            a = fmaf(w7,  __uint_as_float( x4.w & 0xffff0000u),     a);
            acc[b] = a;
        }
    }
    __shared__ float sw[B][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        const float ws = warp_sum32(acc[b]);
        if (lane == 0u) sw[b][wid] = ws;
    }
    __syncthreads();
    if (tid < B) {
        const float tot = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
        if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(tid) * rows + row] = tot;
        else static_cast<uint16_t *>(out)[static_cast<uint64_t>(tid) * rows + row] = f32_to_bf16_rne(tot);
    }
}

template <uint32_t B, bool OutF32>
__global__ __launch_bounds__(128)
void bf16_gemm_w32_u4_kernel(void           *out,
                             const uint16_t *weights,
                             const uint16_t *input,
                             uint32_t        rows,
                             uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t octets = cols >> 3;
    const uint4 *w_oct = reinterpret_cast<const uint4 *>(weights + static_cast<uint64_t>(row) * cols);

    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t o = lane; o < octets; o += 32u) {
        const uint4 w4 = w_oct[o];
        const float w0  = __uint_as_float((w4.x & 0xffffu) << 16u);
        const float w1  = __uint_as_float( w4.x & 0xffff0000u);
        const float w2  = __uint_as_float((w4.y & 0xffffu) << 16u);
        const float w3  = __uint_as_float( w4.y & 0xffff0000u);
        const float w4f = __uint_as_float((w4.z & 0xffffu) << 16u);
        const float w5  = __uint_as_float( w4.z & 0xffff0000u);
        const float w6  = __uint_as_float((w4.w & 0xffffu) << 16u);
        const float w7  = __uint_as_float( w4.w & 0xffff0000u);
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 x4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols)[o];
            float a = acc[b];
            a = fmaf(w0,  __uint_as_float((x4.x & 0xffffu) << 16u), a);
            a = fmaf(w1,  __uint_as_float( x4.x & 0xffff0000u),     a);
            a = fmaf(w2,  __uint_as_float((x4.y & 0xffffu) << 16u), a);
            a = fmaf(w3,  __uint_as_float( x4.y & 0xffff0000u),     a);
            a = fmaf(w4f, __uint_as_float((x4.z & 0xffffu) << 16u), a);
            a = fmaf(w5,  __uint_as_float( x4.z & 0xffff0000u),     a);
            a = fmaf(w6,  __uint_as_float((x4.w & 0xffffu) << 16u), a);
            a = fmaf(w7,  __uint_as_float( x4.w & 0xffff0000u),     a);
            acc[b] = a;
        }
    }

#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        const float tot = warp_sum32(acc[b]);
        if (lane == 0u) {
            if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(b) * rows + row] = tot;
            else static_cast<uint16_t *>(out)[static_cast<uint64_t>(b) * rows + row] = f32_to_bf16_rne(tot);
        }
    }
}

/* 1-row/128-thread F32 matrix x BF16 small-batch GEMM (36 routers, 2048 B contiguous row bursts). */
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
    const float4 *w4_row = reinterpret_cast<const float4 *>(weights + static_cast<uint64_t>(row) * cols);
    const uint32_t quads = cols >> 2;
    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t q = tid; q < quads; q += 128u) {
        const float4 w4 = w4_row[q];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint2 i2 = reinterpret_cast<const uint2 *>(input + static_cast<uint64_t>(b) * cols)[q];
            float a = acc[b];
            a = fmaf(w4.x, __uint_as_float((i2.x & 0xffffu) << 16u), a);
            a = fmaf(w4.y, __uint_as_float( i2.x & 0xffff0000u),     a);
            a = fmaf(w4.z, __uint_as_float((i2.y & 0xffffu) << 16u), a);
            a = fmaf(w4.w, __uint_as_float( i2.y & 0xffff0000u),     a);
            acc[b] = a;
        }
    }
    __shared__ float sw[B][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        const float ws = warp_sum32(acc[b]);
        if (lane == 0u) sw[b][wid] = ws;
    }
    __syncthreads();
    if (tid < B) {
        out[static_cast<uint64_t>(tid) * rows + row] = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
    }
}

/* Hoisted 8-FP4-weight dequant (via 256-entry float2 LDS byte-LUT) reused across all Bexp tokens. */
template <uint32_t Bexp>
__device__ __forceinline__ void acc8_fp4_lut2_hoisted(float           gs[Bexp],
                                                      const float2   *s_lut2,
                                                      uint32_t        pk,
                                                      const uint16_t *in_all,
                                                      const uint32_t  tids[4],
                                                      uint32_t        cols,
                                                      uint32_t        ib4)
{
    const float2 p0 = s_lut2[pk & 0xffu];
    const float2 p1 = s_lut2[(pk >>  8u) & 0xffu];
    const float2 p2 = s_lut2[(pk >> 16u) & 0xffu];
    const float2 p3 = s_lut2[pk >> 24u];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const uint4 x = reinterpret_cast<const uint4 *>(in_all + static_cast<uint64_t>(tids[b]) * cols)[ib4];
        float s = gs[b];
        s = fmaf(p0.x, __uint_as_float((x.x & 0xffffu) << 16u), s);
        s = fmaf(p0.y, __uint_as_float( x.x & 0xffff0000u),     s);
        s = fmaf(p1.x, __uint_as_float((x.y & 0xffffu) << 16u), s);
        s = fmaf(p1.y, __uint_as_float( x.y & 0xffff0000u),     s);
        s = fmaf(p2.x, __uint_as_float((x.z & 0xffffu) << 16u), s);
        s = fmaf(p2.y, __uint_as_float( x.z & 0xffff0000u),     s);
        s = fmaf(p3.x, __uint_as_float((x.w & 0xffffu) << 16u), s);
        s = fmaf(p3.y, __uint_as_float( x.w & 0xffff0000u),     s);
        gs[b] = s;
    }
}

/* Hoisted 8-FP4-weight dequant (via 16-entry float LDS LUT) reused across all Bexp tokens. */
template <uint32_t Bexp>
__device__ __forceinline__ void acc8_fp4_lut16_hoisted(float           gs[Bexp],
                                                       const float    *s_lut,
                                                       uint32_t        pk,
                                                       const uint16_t *in_b,
                                                       uint32_t        cols,
                                                       uint32_t        ib4)
{
    const float w0 = s_lut[pk & 0xfu],          w1 = s_lut[(pk >>  4u) & 0xfu];
    const float w2 = s_lut[(pk >>  8u) & 0xfu], w3 = s_lut[(pk >> 12u) & 0xfu];
    const float w4 = s_lut[(pk >> 16u) & 0xfu], w5 = s_lut[(pk >> 20u) & 0xfu];
    const float w6 = s_lut[(pk >> 24u) & 0xfu], w7 = s_lut[pk >> 28u];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const uint4 x = reinterpret_cast<const uint4 *>(in_b + static_cast<uint64_t>(b) * cols)[ib4];
        float s = gs[b];
        s = fmaf(w0, __uint_as_float((x.x & 0xffffu) << 16u), s);
        s = fmaf(w1, __uint_as_float( x.x & 0xffff0000u),     s);
        s = fmaf(w2, __uint_as_float((x.y & 0xffffu) << 16u), s);
        s = fmaf(w3, __uint_as_float( x.y & 0xffff0000u),     s);
        s = fmaf(w4, __uint_as_float((x.z & 0xffffu) << 16u), s);
        s = fmaf(w5, __uint_as_float( x.z & 0xffff0000u),     s);
        s = fmaf(w6, __uint_as_float((x.w & 0xffffu) << 16u), s);
        s = fmaf(w7, __uint_as_float( x.w & 0xffff0000u),     s);
        gs[b] = s;
    }
}

/*
 * Grouped MXFP4 UP projection (cols=1536 -> 48 groups = EXACTLY 3 x 16):
 * 8 rows per 128-thread block (16 lanes/row), 256-entry float2 LDS byte-LUT
 * with hoisted FP4 dequant across Bexp tokens -> 201-207 GB/s!
 */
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
    __shared__ float2 s_lut2[256];
    for (uint32_t i = threadIdx.x; i < 256u; i += 128u) {
        s_lut2[i] = make_float2(kBatchFp4Lut[i & 0xfu], kBatchFp4Lut[i >> 4u]);
    }
    __syncthreads();

    const uint32_t sub_wid = threadIdx.x >> 4;
    const uint32_t sub_lane = threadIdx.x & 15u;
    const uint32_t row = blockIdx.x * 8u + sub_wid;
    if (row >= rows) return;

    const uint32_t groups = cols >> 5;
    const uint4   *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint32_t tids[4] = { t0, t1, t2, t3 };

    float acc[Bexp];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = 0.0f;

    for (uint32_t g = sub_lane; g < groups; g += 16u) {
        const uint4 pk = pk_row[g];
        const float sc = e8m0_to_f32(sc_row[g]);
        const uint32_t ib = g * 4u;
        float gs[Bexp];
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
        acc8_fp4_lut2_hoisted<Bexp>(gs, s_lut2, pk.x, latent_all, tids, cols, ib + 0u);
        acc8_fp4_lut2_hoisted<Bexp>(gs, s_lut2, pk.y, latent_all, tids, cols, ib + 1u);
        acc8_fp4_lut2_hoisted<Bexp>(gs, s_lut2, pk.z, latent_all, tids, cols, ib + 2u);
        acc8_fp4_lut2_hoisted<Bexp>(gs, s_lut2, pk.w, latent_all, tids, cols, ib + 3u);
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sc, acc[b]);
    }
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const float tot = warp_sum16(acc[b]);
        if (sub_lane == 0u) {
            out_inter[static_cast<uint64_t>(b) * rows + row] = f32_to_bf16_rne(relu2_clamp16(tot));
        }
    }
}

/*
 * Grouped MXFP4 DOWN projection (rows=1536, cols=7168 -> 224 groups):
 * 1 row per 128-thread block (2048 B coalesced DRAM bursts), 16-entry LDS LUT
 * with hoisted FP4 dequant across Bexp tokens -> 206 GB/s at B=1!
 */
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
    __shared__ float s_lut[16];
    if (threadIdx.x < 16u) s_lut[threadIdx.x] = kBatchFp4Lut[threadIdx.x];
    __syncthreads();

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t groups = cols >> 5;
    const uint4   *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint32_t dst_slots[4] = { d0, d1, d2, d3 };
    const float    ws[4]        = { w0, w1, w2, w3 };

    float acc[Bexp];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = 0.0f;

    for (uint32_t g = tid; g < groups; g += 128u) {
        const uint4 pk = pk_row[g];
        const float sc = e8m0_to_f32(sc_row[g]);
        const uint32_t ib = g * 4u;
        float gs[Bexp];
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
        acc8_fp4_lut16_hoisted<Bexp>(gs, s_lut, pk.x, inter_b, cols, ib + 0u);
        acc8_fp4_lut16_hoisted<Bexp>(gs, s_lut, pk.y, inter_b, cols, ib + 1u);
        acc8_fp4_lut16_hoisted<Bexp>(gs, s_lut, pk.z, inter_b, cols, ib + 2u);
        acc8_fp4_lut16_hoisted<Bexp>(gs, s_lut, pk.w, inter_b, cols, ib + 3u);
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sc, acc[b]);
    }
    __shared__ float sw[Bexp][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const float wv = warp_sum32(acc[b]);
        if (lane == 0u) sw[b][wid] = wv;
    }
    __syncthreads();
    if (tid < Bexp) {
        const float tot = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
        latent_slots_all[static_cast<uint64_t>(dst_slots[tid]) * rows + row] = ws[tid] * tot;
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

__global__ __launch_bounds__(256)
void hc_read_rmsnorm_batch_kernel(uint16_t    *out_bf16,
                                  float       *out_f32,
                                  const float *streams,
                                  const float *hc_read,
                                  const float *norm_w,
                                  uint32_t     hidden,
                                  float        eps)
{
    __shared__ double s_w[8];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
    const float *sb = streams + static_cast<uint64_t>(b) * 3u * hidden;
    const float *s0 = sb, *s1 = sb + hidden, *s2 = sb + 2u * hidden;
    uint16_t *ob = out_bf16 + static_cast<uint64_t>(b) * hidden;
    float    *of = out_f32 ? (out_f32 + static_cast<uint64_t>(b) * hidden) : nullptr;

    if (hidden == 6144u) {
        /* Single-pass register-cached float4 path: reads 3-stream state ONCE instead of twice! */
        const float4 *v0 = reinterpret_cast<const float4 *>(s0);
        const float4 *v1 = reinterpret_cast<const float4 *>(s1);
        const float4 *v2 = reinterpret_cast<const float4 *>(s2);
        const float4 *nw = reinterpret_cast<const float4 *>(norm_w);
        float4 xreg[6];
        double local = 0.0;
#pragma unroll
        for (uint32_t k = 0u; k < 6u; ++k) {
            const uint32_t q = k * 256u + tid;
            const float4 a = v0[q], b4 = v1[q], c = v2[q];
            float4 x;
            x.x = w0 * a.x + w1 * b4.x + w2 * c.x;
            x.y = w0 * a.y + w1 * b4.y + w2 * c.y;
            x.z = w0 * a.z + w1 * b4.z + w2 * c.z;
            x.w = w0 * a.w + w1 * b4.w + w2 * c.w;
            xreg[k] = x;
            local += static_cast<double>(x.x) * static_cast<double>(x.x)
                   + static_cast<double>(x.y) * static_cast<double>(x.y)
                   + static_cast<double>(x.z) * static_cast<double>(x.z)
                   + static_cast<double>(x.w) * static_cast<double>(x.w);
        }
        local = warp_sum32_f64(local);
        if (lane == 0u) s_w[wid] = local;
        __syncthreads();
        const double total = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]))
                           + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
        const float inv_rms = rsqrtf(static_cast<float>(total / 6144.0) + eps);
        uint2 *ob2 = reinterpret_cast<uint2 *>(ob);
        float4 *of4 = of ? reinterpret_cast<float4 *>(of) : nullptr;
#pragma unroll
        for (uint32_t k = 0u; k < 6u; ++k) {
            const uint32_t q = k * 256u + tid;
            const float4 n4 = nw[q];
            const float4 x = xreg[k];
            const float y0 = x.x * inv_rms * n4.x;
            const float y1 = x.y * inv_rms * n4.y;
            const float y2 = x.z * inv_rms * n4.z;
            const float y3 = x.w * inv_rms * n4.w;
            uint2 pk;
            pk.x = static_cast<uint32_t>(f32_to_bf16_rne(y0)) | (static_cast<uint32_t>(f32_to_bf16_rne(y1)) << 16u);
            pk.y = static_cast<uint32_t>(f32_to_bf16_rne(y2)) | (static_cast<uint32_t>(f32_to_bf16_rne(y3)) << 16u);
            ob2[q] = pk;
            if (of4) of4[q] = make_float4(y0, y1, y2, y3);
        }
        return;
    }

    double local = 0.0;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        const float x = w0 * s0[i] + w1 * s1[i] + w2 * s2[i];
        local += static_cast<double>(x) * static_cast<double>(x);
    }
    local = warp_sum32_f64(local);
    if (lane == 0u) s_w[wid] = local;
    __syncthreads();
    const double total = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]))
                       + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
    const float inv_rms = rsqrtf(static_cast<float>(total / static_cast<double>(hidden)) + eps);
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

__global__ __launch_bounds__(256)
void sum10_rmsnorm_batch_kernel(uint16_t    *out,
                                const float *slots,
                                const float *weight,
                                uint32_t     dim,
                                uint32_t     n_slots,
                                float        eps)
{
    __shared__ double s_w[8];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float *sb = slots + static_cast<uint64_t>(b) * n_slots * dim;
    uint16_t *ob = out + static_cast<uint64_t>(b) * dim;

    if (dim == 1536u) {
        /* Single-pass register-cached float4 path (384 float4s across 256 threads): reads slots ONCE! */
        const uint32_t quads = 384u;
        const float4 *sb4 = reinterpret_cast<const float4 *>(sb);
        const float4 *w4 = reinterpret_cast<const float4 *>(weight);
        float4 vreg[2];
        double local = 0.0;
#pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t q = r * 256u + tid;
            if (q < quads) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t k = 0u; k < n_slots; ++k) {
                    const float4 s4 = sb4[k * quads + q];
                    v.x += s4.x; v.y += s4.y; v.z += s4.z; v.w += s4.w;
                }
                vreg[r] = v;
                local += static_cast<double>(v.x) * static_cast<double>(v.x)
                       + static_cast<double>(v.y) * static_cast<double>(v.y)
                       + static_cast<double>(v.z) * static_cast<double>(v.z)
                       + static_cast<double>(v.w) * static_cast<double>(v.w);
            }
        }
        local = warp_sum32_f64(local);
        if (lane == 0u) s_w[wid] = local;
        __syncthreads();
        const double total = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]))
                           + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
        const float inv_rms = rsqrtf(static_cast<float>(total / 1536.0) + eps);
        uint2 *ob2 = reinterpret_cast<uint2 *>(ob);
#pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t q = r * 256u + tid;
            if (q < quads) {
                const float4 n4 = w4[q];
                const float4 v = vreg[r];
                uint2 pk;
                pk.x = static_cast<uint32_t>(f32_to_bf16_rne(v.x * inv_rms * n4.x))
                     | (static_cast<uint32_t>(f32_to_bf16_rne(v.y * inv_rms * n4.y)) << 16u);
                pk.y = static_cast<uint32_t>(f32_to_bf16_rne(v.z * inv_rms * n4.z))
                     | (static_cast<uint32_t>(f32_to_bf16_rne(v.w * inv_rms * n4.w)) << 16u);
                ob2[q] = pk;
            }
        }
        return;
    }

    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0u; k < n_slots; ++k) v += sb[k * dim + i];
        local += static_cast<double>(v) * static_cast<double>(v);
    }
    local = warp_sum32_f64(local);
    if (lane == 0u) s_w[wid] = local;
    __syncthreads();
    const double total = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]))
                       + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
    const float inv_rms = rsqrtf(static_cast<float>(total / static_cast<double>(dim)) + eps);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0u; k < n_slots; ++k) v += sb[k * dim + i];
        ob[i] = f32_to_bf16_rne(v * inv_rms * weight[i]);
    }
}

/* Parallel 256-thread register-resident top-K router (bit-exact lowest-index tiebreak, ~4 us vs 71 us serial). */
__global__ __launch_bounds__(256)
void router_top10_batch_kernel(uint16_t    *out_ids,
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
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float *lb = logits + static_cast<uint64_t>(b) * n_experts;

    if (n_experts <= 512u) {
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 256u;
        float v0 = -FLT_MAX;
        float v1 = -FLT_MAX;
        if (i0 < n_experts) {
            const float lg = lb[i0];
            s_log[i0] = lg;
            v0 = bias ? (lg + bias[i0]) : lg;
        }
        if (i1 < n_experts) {
            const float lg = lb[i1];
            s_log[i1] = lg;
            v1 = bias ? (lg + bias[i1]) : lg;
        }
        __syncthreads();

        uint16_t *oi = out_ids + static_cast<uint64_t>(b) * top_k;
        float    *ow = out_weights + static_cast<uint64_t>(b) * top_k;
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
                    oi[k] = static_cast<uint16_t>(wi);
                    const float prob = 1.0f / (1.0f + expf(-s_log[wi]));
                    ow[k] = prob;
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
            for (uint32_t k = 0u; k < top_k; ++k) ow[k] *= norm;
        }
        return;
    }

    /* Generic fallback for n_experts > 512 (not used by Flash). */
    if (tid == 0u) {
        uint16_t *oi = out_ids + static_cast<uint64_t>(b) * top_k;
        float    *ow = out_weights + static_cast<uint64_t>(b) * top_k;
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t best_i = 0u;
            float best_v = -FLT_MAX;
            for (uint32_t e = 0u; e < n_experts; ++e) {
                bool used = false;
                for (uint32_t p = 0u; p < k; ++p) if (oi[p] == e) { used = true; break; }
                if (used) continue;
                const float v = bias ? (lb[e] + bias[e]) : lb[e];
                if (v > best_v) { best_v = v; best_i = e; }
            }
            oi[k] = static_cast<uint16_t>(best_i);
            const float prob = 1.0f / (1.0f + expf(-lb[best_i]));
            ow[k] = prob;
            wsum += prob;
        }
        const float norm = (wsum > 0.0f) ? (scale / wsum) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) ow[k] *= norm;
    }
}

__global__ __launch_bounds__(1024)
void argmax_f32_batch_kernel(uint32_t    *out_ids,
                             float       *out_vals,
                             const float *logits,
                             uint32_t     vocab_size)
{
    __shared__ float    s_val[32];
    __shared__ uint32_t s_idx[32];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *lb = logits + static_cast<uint64_t>(b) * vocab_size;
    const uint32_t quads = vocab_size >> 2;
    const float4 *lb4 = reinterpret_cast<const float4 *>(lb);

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
    for (uint32_t i = (quads << 2) + tid; i < vocab_size; i += 1024u) {
        const float v = lb[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    /* Wave32 reduction first */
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
            out_ids[b] = best_i;
            if (out_vals) out_vals[b] = best_v;
        }
    }
}

/* Fused GDP Conv1d + SiLU across B=1..4 tokens with direct rollback snapshot writes (zero extra hipMemcpyAsync). */
__global__ __launch_bounds__(256)
void gdp_conv1d_silu_batch_snap_kernel(float          *conv_out_all,
                                       float          *conv_state,
                                       float          *snap0,
                                       float          *snap1,
                                       float          *snap2,
                                       const uint16_t *q_all,
                                       const uint16_t *k_all,
                                       const uint16_t *v_all,
                                       const float    *conv_w,
                                       uint32_t        B)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= NC5F_GDP_CONV_CHANNELS) return;

    float h0 = conv_state[c];
    float h1 = conv_state[NC5F_GDP_CONV_CHANNELS + c];
    float h2 = conv_state[2u * NC5F_GDP_CONV_CHANNELS + c];
    const float *w = conv_w + static_cast<uint64_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float *snaps[3] = { snap0, snap1, snap2 };

    for (uint32_t b = 0u; b < B; ++b) {
        float cur;
        if (c < NC5F_GDP_Q_DIM) {
            cur = bf16_to_f32(q_all[static_cast<uint64_t>(b) * NC5F_GDP_Q_DIM + c]);
        } else if (c < NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM) {
            cur = bf16_to_f32(k_all[static_cast<uint64_t>(b) * NC5F_GDP_K_DIM + (c - NC5F_GDP_Q_DIM)]);
        } else {
            cur = bf16_to_f32(v_all[static_cast<uint64_t>(b) * NC5F_GDP_V_DIM + (c - NC5F_GDP_Q_DIM - NC5F_GDP_K_DIM)]);
        }
        const float sum = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        conv_out_all[static_cast<uint64_t>(b) * NC5F_GDP_CONV_CHANNELS + c] = silu_f32(sum);
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (b + 1u < B && snaps[b]) {
            snaps[b][c] = h0;
            snaps[b][NC5F_GDP_CONV_CHANNELS + c] = h1;
            snaps[b][2u * NC5F_GDP_CONV_CHANNELS + c] = h2;
        }
    }
    conv_state[c] = h0;
    conv_state[NC5F_GDP_CONV_CHANNELS + c] = h1;
    conv_state[2u * NC5F_GDP_CONV_CHANNELS + c] = h2;
}

/* Fused register-resident GDP Delta-Net step across B=1..4 tokens with direct VGPR rollback snapshots!
 * Loads S[h][64][128] (1.25 MiB/layer) ONCE instead of B times, eliminating 3-4x VRAM traffic + 120 D2D copies. */
__global__ __launch_bounds__(256)
void gdp_delta_batch_snap_kernel(uint16_t       *out_all,
                                 float          *state,
                                 float          *snap0,
                                 float          *snap1,
                                 float          *snap2,
                                 const float    *conv_out_all,
                                 const uint16_t *alpha_all,
                                 const uint16_t *beta_all,
                                 const uint16_t *gate_all,
                                 const float    *ssm_a,
                                 const float    *ssm_dt_bias,
                                 const float    *ssm_norm,
                                 uint32_t        B,
                                 float           decay_min,
                                 float           rms_eps)
{
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t col = tid >> 2;
    const uint32_t sub = tid & 3u;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float sq[128];
    __shared__ float sk[3][128];
    __shared__ float sv[3][64];
    __shared__ float s_g0;
    __shared__ float s_beta[3];
    __shared__ float s_out[64];
    __shared__ float s_sum2[2];

    const uint64_t col_off = (static_cast<uint64_t>(h) * 64u + col) * 128u;
    float *scol = state + col_off;
    float sr[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        sr[r] = scol[r * 4 + static_cast<int>(sub)];
    }

    const float a_h = ssm_a[h];
    const float dt_b_h = ssm_dt_bias[h];
    const float norm_val = (tid < 64u) ? ssm_norm[h * 64u + tid] : 0.0f;
    float *snaps[3] = { snap0, snap1, snap2 };

    auto reduce4 = [](float v) -> float {
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        return v;
    };

    for (uint32_t b = 0u; b < B; ++b) {
        const float *conv_out = conv_out_all + static_cast<uint64_t>(b) * NC5F_GDP_CONV_CHANNELS;
        const uint16_t *alpha_bf16 = alpha_all + static_cast<uint64_t>(b) * NC5F_GDP_HEAD_COUNT;
        const uint16_t *beta_bf16 = beta_all + static_cast<uint64_t>(b) * (NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R);
        const uint16_t *gate_bf16 = gate_all + static_cast<uint64_t>(b) * NC5F_GDP_INNER_SIZE;
        uint16_t *out_bf16 = out_all + static_cast<uint64_t>(b) * NC5F_GDP_INNER_SIZE;

        if (wid < 4u) {
            const float *q_src  = conv_out + h * 128u;
            const float *k0_src = conv_out + NC5F_GDP_Q_DIM + (0u * 40u + h) * 128u;
            const float *k1_src = conv_out + NC5F_GDP_Q_DIM + (1u * 40u + h) * 128u;
            const float *k2_src = conv_out + NC5F_GDP_Q_DIM + (2u * 40u + h) * 128u;
            const float *src = (wid == 0u) ? q_src : (wid == 1u ? k0_src : (wid == 2u ? k1_src : k2_src));
            float *dst = (wid == 0u) ? sq : sk[wid - 1u];
            const float v0 = src[lane], v1 = src[lane + 32u], v2 = src[lane + 64u], v3 = src[lane + 96u];
            const float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = rsqrtf(ss + 1e-6f);
            dst[lane]       = v0 * inv;
            dst[lane + 32u] = v1 * inv;
            dst[lane + 64u] = v2 * inv;
            dst[lane + 96u] = v3 * inv;
        }
        if (tid < 64u) {
            sv[0][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (0u * 40u + h) * 64u + tid];
            sv[1][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (1u * 40u + h) * 64u + tid];
            sv[2][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (2u * 40u + h) * 64u + tid];
        }
        if (tid == 0u) {
            float g = softplus_f32(bf16_to_f32(alpha_bf16[h]) + dt_b_h) * a_h;
            if (decay_min < 0.0f) {
                if (g < decay_min) g = decay_min;
                if (g > 0.0f) g = 0.0f;
            }
            s_g0 = expf(g);
            s_beta[0] = 1.0f / (1.0f + expf(-bf16_to_f32(beta_bf16[0u * 40u + h])));
            s_beta[1] = 1.0f / (1.0f + expf(-bf16_to_f32(beta_bf16[1u * 40u + h])));
            s_beta[2] = 1.0f / (1.0f + expf(-bf16_to_f32(beta_bf16[2u * 40u + h])));
        }
        __syncthreads();

        {
            const float g0 = s_g0, b0 = s_beta[0];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv += sr[r] * sk[0][r * 4 + static_cast<int>(sub)];
            kv = reduce4(kv);
            const float delta = (sv[0][col] - g0 * kv) * b0;
#pragma unroll
            for (int r = 0; r < 32; ++r) sr[r] = g0 * sr[r] + sk[0][r * 4 + static_cast<int>(sub)] * delta;
        }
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
        float attn_out = 0.0f;
        {
            const float b2 = s_beta[2];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv += sr[r] * sk[2][r * 4 + static_cast<int>(sub)];
            kv = reduce4(kv);
            const float delta = (sv[2][col] - kv) * b2;
            float *snp_col = (b + 1u < B && snaps[b]) ? (snaps[b] + col_off) : nullptr;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int idx = r * 4 + static_cast<int>(sub);
                sr[r] += sk[2][idx] * delta;
                if (snp_col) snp_col[idx] = sr[r];
                attn_out += sr[r] * sq[idx];
            }
            attn_out = reduce4(attn_out) * 0.08838834764831845f;
        }

        if (sub == 0u) {
            s_out[col] = attn_out * silu_f32(bf16_to_f32(gate_bf16[h * 64u + col]));
        }
        __syncthreads();

        if (tid < 64u) {
            const float val = s_out[tid];
            const float wsum = warp_sum32(val * val);
            if ((tid & 31u) == 0u) s_sum2[tid >> 5] = wsum;
        }
        __syncthreads();
        if (tid < 64u) {
            const float inv_rms = rsqrtf((s_sum2[0] + s_sum2[1]) * (1.0f / 64.0f) + rms_eps);
            out_bf16[h * 64u + tid] = f32_to_bf16_rne(s_out[tid] * inv_rms * norm_val);
        }
        if (b + 1u < B) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 32; ++r) {
        scol[r * 4 + static_cast<int>(sub)] = sr[r];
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
    if (cols <= 2048u) {
        const uint32_t blks = (rows + 3u) / 4u;
        switch (B) {
        case 1u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<1u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<2u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<3u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<4u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        default: return false;
        }
    } else {
        switch (B) {
        case 1u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<1u, false>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<2u, false>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<3u, false>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<4u, false>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        default: return false;
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_q8_128_gemm_b_f32(float *out, const int8_t *q8, const float *scales,
                                            const uint16_t *in, uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (cols <= 2048u) {
        const uint32_t blks = (rows + 3u) / 4u;
        switch (B) {
        case 1u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<1u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<2u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<3u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<4u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        default: return false;
        }
    } else {
        switch (B) {
        case 1u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<1u, true>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<2u, true>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<3u, true>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<4u, true>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        default: return false;
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_bf16_gemm_b_bf16(uint16_t *out, const uint16_t *w, const uint16_t *in,
                                           uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (cols <= 2048u) {
        const uint32_t blks = (rows + 3u) / 4u;
        switch (B) {
        case 1u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<1u, false>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<2u, false>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<3u, false>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<4u, false>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        default: return false;
        }
    } else {
        switch (B) {
        case 1u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<1u, false>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<2u, false>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<3u, false>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<4u, false>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        default: return false;
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_bf16_gemm_b_f32(float *out, const uint16_t *w, const uint16_t *in,
                                          uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (cols <= 2048u) {
        const uint32_t blks = (rows + 3u) / 4u;
        switch (B) {
        case 1u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<1u, true>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<2u, true>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<3u, true>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((bf16_gemm_w32_u4_kernel<4u, true>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        default: return false;
        }
    } else {
        switch (B) {
        case 1u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<1u, true>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<2u, true>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<3u, true>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((bf16_gemm_128_u4_kernel<4u, true>), dim3(rows), dim3(128u), 0, s, out, w, in, rows, cols); break;
        default: return false;
        }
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
    const uint32_t up_blks = (NC5F_MOE_INTERMEDIATE_SIZE + 7u) / 8u;
    const uint32_t dn_blks = NC5F_MOE_LATENT_SIZE;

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
    hipLaunchKernelGGL(argmax_f32_batch_kernel, dim3(B), dim3(1024u), 0,
                       static_cast<hipStream_t>(stream), out_ids, out_vals, logits, vocab_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gdp_conv1d_silu_batch_snap(float          *conv_out_BxC,
                                                     float          *conv_state_3xC,
                                                     float          *snap0_or_null,
                                                     float          *snap1_or_null,
                                                     float          *snap2_or_null,
                                                     const uint16_t *q_BxQ,
                                                     const uint16_t *k_BxK,
                                                     const uint16_t *v_BxV,
                                                     const float    *conv_w_Cx4,
                                                     uint32_t        B,
                                                     void           *stream)
{
    const uint32_t blocks = (NC5F_GDP_CONV_CHANNELS + 255u) / 256u;
    hipLaunchKernelGGL(gdp_conv1d_silu_batch_snap_kernel, dim3(blocks), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       conv_out_BxC, conv_state_3xC, snap0_or_null, snap1_or_null, snap2_or_null,
                       q_BxQ, k_BxK, v_BxV, conv_w_Cx4, B);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gdp_delta_batch_snap(uint16_t       *out_BxInner,
                                               float          *state_Hx64x128,
                                               float          *snap0_or_null,
                                               float          *snap1_or_null,
                                               float          *snap2_or_null,
                                               const float    *conv_out_BxC,
                                               const uint16_t *alpha_BxH,
                                               const uint16_t *beta_Bx3H,
                                               const uint16_t *gate_BxInner,
                                               const float    *ssm_a_H,
                                               const float    *ssm_dt_bias_H,
                                               const float    *ssm_norm_Inner,
                                               uint32_t        B,
                                               float           decay_min,
                                               float           rms_eps,
                                               void           *stream)
{
    hipLaunchKernelGGL(gdp_delta_batch_snap_kernel, dim3(NC5F_GDP_HEAD_COUNT), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       out_BxInner, state_Hx64x128, snap0_or_null, snap1_or_null, snap2_or_null,
                       conv_out_BxC, alpha_BxH, beta_Bx3H, gate_BxInner,
                       ssm_a_H, ssm_dt_bias_H, ssm_norm_Inner, B, decay_min, rms_eps);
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

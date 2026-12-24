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

__device__ __forceinline__ float warp_sum8(float v)
{
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_sum4(float v)
{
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

#if defined(__gfx1103__) || defined(__gfx1151__)
#define NC5F_USE_DOT2_BF16 1
__constant__ uint16_t kBatchFp4Bf16Lut[16] = {
    0x0000u, 0x3f00u, 0x3f80u, 0x3fc0u, 0x4000u, 0x4040u, 0x4080u, 0x40c0u,
    0x0000u, 0xbf00u, 0xbf80u, 0xbfc0u, 0xc000u, 0xc040u, 0xc080u, 0xc0c0u
};
__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float acc)
{
    float res;
    asm("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(res) : "v"(a), "v"(b), "v"(acc));
    return res;
}
#else
#define NC5F_USE_DOT2_BF16 0
#endif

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

/* 16-element Q8 x BF16 dot using coalesced 128-bit uint4 weight + 2x uint4 input loads (pure FP32 FMA). */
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
template <uint32_t B, bool OutF32, bool FuseRelu2 = false>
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
        float tot = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
        if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(tid) * rows + row] = tot;
        else {
            if constexpr (FuseRelu2) tot = relu2_clamp16(bf16_to_f32(f32_to_bf16_rne(tot)));
            static_cast<uint16_t *>(out)[static_cast<uint64_t>(tid) * rows + row] = f32_to_bf16_rne(tot);
        }
    }
}

template <uint32_t B, bool OutF32, bool FuseRelu2 = false>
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
        float tot = warp_sum32(acc[b]);
        if (lane == 0u) {
            if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(b) * rows + row] = tot;
            else {
                if constexpr (FuseRelu2) tot = relu2_clamp16(bf16_to_f32(f32_to_bf16_rne(tot)));
                static_cast<uint16_t *>(out)[static_cast<uint64_t>(b) * rows + row] = f32_to_bf16_rne(tot);
            }
        }
    }
}

/*
 * 2-rows-per-wave wave32 Q8_128 small-batch GEMM (B = 2..4, cols <= 3072):
 * Reuses each loaded BF16 input pair across 2 rows in VGPRs -> cuts L1 load pressure in half!
 * Identical g += 32 / warp_sum32 reduction order as w32_u4 -> 0.000000 bit-exact B=1 vs B=2..4!
 */
template <uint32_t B, bool OutF32, bool FuseRelu2 = false>
__global__ __launch_bounds__(128)
void q8_128_gemm_w32_2row_kernel(void           *out,
                                 const int8_t   *q8,
                                 const float    *scales,
                                 const uint16_t *input,
                                 uint32_t        rows,
                                 uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + wid) * 2u;
    if (r0 >= rows) return;
    const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;

    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    const uint4 *wq0 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
    const uint4 *wq1 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r1) * cols);
    const float *sr0 = scales + static_cast<uint64_t>(r0) * blk;
    const float *sr1 = scales + static_cast<uint64_t>(r1) * blk;

    float a0[B], a1[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    for (uint32_t g = lane; g < g16; g += 32u) {
        const uint4 w0 = wq0[g], w1 = wq1[g];
        const float s0 = sr0[g >> 3], s1 = sr1[g >> 3];
        const uint32_t ib = g * 2u;
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
            const uint4 x0 = in4[ib], x1 = in4[ib + 1u];
            a0[b] = fmaf(dot16_q8_bf16(w0, x0, x1), s0, a0[b]);
            a1[b] = fmaf(dot16_q8_bf16(w1, x0, x1), s1, a1[b]);
        }
    }

#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        float t0 = warp_sum32(a0[b]);
        float t1 = warp_sum32(a1[b]);
        if (lane == 0u) {
            if constexpr (OutF32) {
                static_cast<float *>(out)[static_cast<uint64_t>(b) * rows + r0] = t0;
                if (r0 + 1u < rows) static_cast<float *>(out)[static_cast<uint64_t>(b) * rows + r1] = t1;
            } else {
                if constexpr (FuseRelu2) {
                    t0 = relu2_clamp16(bf16_to_f32(f32_to_bf16_rne(t0)));
                    t1 = relu2_clamp16(bf16_to_f32(f32_to_bf16_rne(t1)));
                }
                static_cast<uint16_t *>(out)[static_cast<uint64_t>(b) * rows + r0] = f32_to_bf16_rne(t0);
                if (r0 + 1u < rows) static_cast<uint16_t *>(out)[static_cast<uint64_t>(b) * rows + r1] = f32_to_bf16_rne(t1);
            }
        }
    }
}

/*
 * 2-rows-per-block 128-thread Q8_128 small-batch GEMM (B = 2..4, cols > 3072):
 * Reuses each loaded BF16 input pair across 2 rows while preserving 2048 B contiguous row bursts.
 * Identical g += 128 / 4-wave reduction order as 128_u4 -> 0.000000 bit-exact B=1 vs B=2..4!
 */
template <uint32_t B, bool OutF32, bool FuseRelu2 = false>
__global__ __launch_bounds__(128)
void q8_128_gemm_128_2row_kernel(void           *out,
                                 const int8_t   *q8,
                                 const float    *scales,
                                 const uint16_t *input,
                                 uint32_t        rows,
                                 uint32_t        cols)
{
    const uint32_t r0 = blockIdx.x * 2u;
    if (r0 >= rows) return;
    const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;
    const uint32_t tid = threadIdx.x;
    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    const uint4 *wq0 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
    const uint4 *wq1 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r1) * cols);
    const float *sr0 = scales + static_cast<uint64_t>(r0) * blk;
    const float *sr1 = scales + static_cast<uint64_t>(r1) * blk;

    float a0[B], a1[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    for (uint32_t g = tid; g < g16; g += 128u) {
        const uint4 w0 = wq0[g], w1 = wq1[g];
        const float s0 = sr0[g >> 3], s1 = sr1[g >> 3];
        const uint32_t ib = g * 2u;
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
            const uint4 x0 = in4[ib], x1 = in4[ib + 1u];
            a0[b] = fmaf(dot16_q8_bf16(w0, x0, x1), s0, a0[b]);
            a1[b] = fmaf(dot16_q8_bf16(w1, x0, x1), s1, a1[b]);
        }
    }

    __shared__ float sw[2][B][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        const float v0 = warp_sum32(a0[b]);
        const float v1 = warp_sum32(a1[b]);
        if (lane == 0u) { sw[0][b][wid] = v0; sw[1][b][wid] = v1; }
    }
    __syncthreads();
    if (tid < 2u * B) {
        const uint32_t rr = tid / B;
        const uint32_t bb = tid % B;
        if (r0 + rr < rows) {
            float tot = (sw[rr][bb][0] + sw[rr][bb][1]) + (sw[rr][bb][2] + sw[rr][bb][3]);
            if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(bb) * rows + (r0 + rr)] = tot;
            else {
                if constexpr (FuseRelu2) tot = relu2_clamp16(bf16_to_f32(f32_to_bf16_rne(tot)));
                static_cast<uint16_t *>(out)[static_cast<uint64_t>(bb) * rows + (r0 + rr)] = f32_to_bf16_rne(tot);
            }
        }
    }
}

/*
 * Wave64 (64 threads/row = 2 waves/row) Q8_128 small-batch GEMM for cols=3072 (g16 = 192 = EXACTLY 3 x 64!):
 * TwoRow=false (B=1): 2 rows/block; TwoRow=true (B=2..4): 4 rows/block with 2x input reuse.
 * Identical g += 64 / 2-wave reduction order for B=1..4 -> 0.000000 bit-exact B=1 vs B=2..4!
 */
template <uint32_t B, bool OutF32, bool FuseRelu2, bool TwoRow>
__global__ __launch_bounds__(128)
void q8_128_gemm_w64_kernel(void           *out,
                            const int8_t   *q8,
                            const float    *scales,
                            const uint16_t *input,
                            uint32_t        rows,
                            uint32_t        cols)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid >> 6;
    const uint32_t sl = tid & 63u;
    const uint32_t wid = (tid >> 5) & 1u;
    const uint32_t lane = tid & 31u;
    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;

    if constexpr (!TwoRow) {
        const uint32_t row = blockIdx.x * 2u + sub;
        const bool valid = (row < rows);
        float acc[B];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;
        if (valid) {
            const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(row) * cols);
            const float *sr = scales + static_cast<uint64_t>(row) * blk;
            for (uint32_t g = sl; g < g16; g += 64u) {
                const uint4 w = wq[g];
                const float sc = sr[g >> 3];
                const uint32_t ib = g * 2u;
#pragma unroll
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
                    acc[b] = fmaf(dot16_q8_bf16(w, in4[ib], in4[ib + 1u]), sc, acc[b]);
                }
            }
        }
        __shared__ float sw[2][B][2];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const float ws = warp_sum32(acc[b]);
            if (lane == 0u) sw[sub][b][wid] = ws;
        }
        __syncthreads();
        if (valid && sl < B) {
            float tot = sw[sub][sl][0] + sw[sub][sl][1];
            if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(sl) * rows + row] = tot;
            else {
                if constexpr (FuseRelu2) tot = relu2_clamp16(bf16_to_f32(f32_to_bf16_rne(tot)));
                static_cast<uint16_t *>(out)[static_cast<uint64_t>(sl) * rows + row] = f32_to_bf16_rne(tot);
            }
        }
    } else {
        const uint32_t r0 = (blockIdx.x * 2u + sub) * 2u;
        const bool valid = (r0 < rows);
        const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;
        float a0[B], a1[B];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }
        if (valid) {
            const uint4 *wq0 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
            const uint4 *wq1 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r1) * cols);
            const float *sr0 = scales + static_cast<uint64_t>(r0) * blk;
            const float *sr1 = scales + static_cast<uint64_t>(r1) * blk;
            for (uint32_t g = sl; g < g16; g += 64u) {
                const uint4 w0 = wq0[g], w1 = wq1[g];
                const float s0 = sr0[g >> 3], s1 = sr1[g >> 3];
                const uint32_t ib = g * 2u;
#pragma unroll
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
                    const uint4 x0 = in4[ib], x1 = in4[ib + 1u];
                    a0[b] = fmaf(dot16_q8_bf16(w0, x0, x1), s0, a0[b]);
                    a1[b] = fmaf(dot16_q8_bf16(w1, x0, x1), s1, a1[b]);
                }
            }
        }
        __shared__ float sw[2][2][B][2];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const float v0 = warp_sum32(a0[b]);
            const float v1 = warp_sum32(a1[b]);
            if (lane == 0u) { sw[sub][0][b][wid] = v0; sw[sub][1][b][wid] = v1; }
        }
        __syncthreads();
        if (valid && sl < 2u * B) {
            const uint32_t rr = sl / B;
            const uint32_t bb = sl % B;
            if (r0 + rr < rows) {
                float tot = sw[sub][rr][bb][0] + sw[sub][rr][bb][1];
                if constexpr (OutF32) static_cast<float *>(out)[static_cast<uint64_t>(bb) * rows + (r0 + rr)] = tot;
                else {
                    if constexpr (FuseRelu2) tot = relu2_clamp16(bf16_to_f32(f32_to_bf16_rne(tot)));
                    static_cast<uint16_t *>(out)[static_cast<uint64_t>(bb) * rows + (r0 + rr)] = f32_to_bf16_rne(tot);
                }
            }
        }
    }
}

template <uint32_t B, bool TwoRow>
__global__ __launch_bounds__(128)
void q8_128_gemm_gdp6_w64_kernel(nc5f_gdp6_q8_desc desc,
                                 const uint16_t   *input,
                                 uint32_t          cols)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = tid >> 6;
    const uint32_t sl = tid & 63u;
    const uint32_t wid = (tid >> 5) & 1u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_row = TwoRow ? ((blockIdx.x * 2u + sub) * 2u) : (blockIdx.x * 2u + sub);

    uint32_t m = 0u;
    uint32_t r0 = g_row;
    bool valid = false;
#pragma unroll
    for (uint32_t k = 0u; k < 6u; ++k) {
        if (r0 < desc.rows[k]) { m = k; valid = true; break; }
        r0 -= desc.rows[k];
    }
    const uint32_t rows = desc.rows[m];
    const int8_t  *q8 = desc.q8[m];
    const float   *scales = desc.scales[m];
    uint16_t      *out = desc.out[m];
    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;

    if constexpr (!TwoRow) {
        float acc[B];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;
        if (valid) {
            const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
            const float *sr = scales + static_cast<uint64_t>(r0) * blk;
            for (uint32_t g = sl; g < g16; g += 64u) {
                const uint4 w = wq[g];
                const float sc = sr[g >> 3];
                const uint32_t ib = g * 2u;
#pragma unroll
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
                    acc[b] = fmaf(dot16_q8_bf16(w, in4[ib], in4[ib + 1u]), sc, acc[b]);
                }
            }
        }
        __shared__ float sw[2][B][2];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const float ws = warp_sum32(acc[b]);
            if (lane == 0u) sw[sub][b][wid] = ws;
        }
        __syncthreads();
        if (valid && sl < B) out[static_cast<uint64_t>(sl) * rows + r0] = f32_to_bf16_rne(sw[sub][sl][0] + sw[sub][sl][1]);
    } else {
        const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;
        float a0[B], a1[B];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }
        if (valid) {
            const uint4 *wq0 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
            const uint4 *wq1 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r1) * cols);
            const float *sr0 = scales + static_cast<uint64_t>(r0) * blk;
            const float *sr1 = scales + static_cast<uint64_t>(r1) * blk;
            for (uint32_t g = sl; g < g16; g += 64u) {
                const uint4 w0 = wq0[g], w1 = wq1[g];
                const float s0 = sr0[g >> 3], s1 = sr1[g >> 3];
                const uint32_t ib = g * 2u;
#pragma unroll
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
                    const uint4 x0 = in4[ib], x1 = in4[ib + 1u];
                    a0[b] = fmaf(dot16_q8_bf16(w0, x0, x1), s0, a0[b]);
                    a1[b] = fmaf(dot16_q8_bf16(w1, x0, x1), s1, a1[b]);
                }
            }
        }
        __shared__ float sw[2][2][B][2];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const float v0 = warp_sum32(a0[b]), v1 = warp_sum32(a1[b]);
            if (lane == 0u) { sw[sub][0][b][wid] = v0; sw[sub][1][b][wid] = v1; }
        }
        __syncthreads();
        if (valid && sl < 2u * B) {
            const uint32_t rr = sl / B, bb = sl % B;
            if (r0 + rr < rows) out[static_cast<uint64_t>(bb) * rows + (r0 + rr)] = f32_to_bf16_rne(sw[sub][rr][bb][0] + sw[sub][rr][bb][1]);
        }
    }
}

/* Fused 6-projection GDP Q8_128 GEMM (q, k, v, gate, alpha, beta in ONE kernel launch!).
 * Every GDP projection row count is a multiple of 8 (both Nano & Flash), so no block straddles matrices. */
template <uint32_t B, bool TwoRow>
__global__ __launch_bounds__(128)
void q8_128_gemm_gdp6_w32_kernel(nc5f_gdp6_q8_desc desc,
                                 const uint16_t   *input,
                                 uint32_t          cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_row = TwoRow ? ((blockIdx.x * 4u + wid) * 2u) : (blockIdx.x * 4u + wid);

    uint32_t m = 0u;
    uint32_t r0 = g_row;
#pragma unroll
    for (uint32_t k = 0u; k < 6u; ++k) {
        if (r0 < desc.rows[k]) { m = k; break; }
        r0 -= desc.rows[k];
        if (k == 5u) return;
    }
    const uint32_t rows = desc.rows[m];
    const int8_t  *q8 = desc.q8[m];
    const float   *scales = desc.scales[m];
    uint16_t      *out = desc.out[m];

    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    if constexpr (!TwoRow) {
        const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
        const float *sr = scales + static_cast<uint64_t>(r0) * blk;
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
            if (lane == 0u) out[static_cast<uint64_t>(b) * rows + r0] = f32_to_bf16_rne(tot);
        }
    } else {
        const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;
        const uint4 *wq0 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
        const uint4 *wq1 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r1) * cols);
        const float *sr0 = scales + static_cast<uint64_t>(r0) * blk;
        const float *sr1 = scales + static_cast<uint64_t>(r1) * blk;
        float a0[B], a1[B];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }
        for (uint32_t g = lane; g < g16; g += 32u) {
            const uint4 w0 = wq0[g], w1 = wq1[g];
            const float s0 = sr0[g >> 3], s1 = sr1[g >> 3];
            const uint32_t ib = g * 2u;
#pragma unroll
            for (uint32_t b = 0u; b < B; ++b) {
                const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
                const uint4 x0 = in4[ib], x1 = in4[ib + 1u];
                a0[b] = fmaf(dot16_q8_bf16(w0, x0, x1), s0, a0[b]);
                a1[b] = fmaf(dot16_q8_bf16(w1, x0, x1), s1, a1[b]);
            }
        }
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const float t0 = warp_sum32(a0[b]);
            const float t1 = warp_sum32(a1[b]);
            if (lane == 0u) {
                out[static_cast<uint64_t>(b) * rows + r0] = f32_to_bf16_rne(t0);
                if (r0 + 1u < rows) out[static_cast<uint64_t>(b) * rows + r1] = f32_to_bf16_rne(t1);
            }
        }
    }
}

template <uint32_t B, bool TwoRow>
__global__ __launch_bounds__(128)
void q8_128_gemm_gdp6_128_kernel(nc5f_gdp6_q8_desc desc,
                                 const uint16_t   *input,
                                 uint32_t          cols)
{
    const uint32_t g_row = TwoRow ? (blockIdx.x * 2u) : blockIdx.x;
    uint32_t m = 0u;
    uint32_t r0 = g_row;
#pragma unroll
    for (uint32_t k = 0u; k < 6u; ++k) {
        if (r0 < desc.rows[k]) { m = k; break; }
        r0 -= desc.rows[k];
        if (k == 5u) return;
    }
    const uint32_t rows = desc.rows[m];
    const int8_t  *q8 = desc.q8[m];
    const float   *scales = desc.scales[m];
    uint16_t      *out = desc.out[m];
    const uint32_t tid = threadIdx.x;
    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    if constexpr (!TwoRow) {
        const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
        const float *sr = scales + static_cast<uint64_t>(r0) * blk;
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
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) { const float ws = warp_sum32(acc[b]); if (lane == 0u) sw[b][wid] = ws; }
        __syncthreads();
        if (tid < B) out[static_cast<uint64_t>(tid) * rows + r0] = f32_to_bf16_rne((sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]));
    } else {
        const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;
        const uint4 *wq0 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r0) * cols);
        const uint4 *wq1 = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(r1) * cols);
        const float *sr0 = scales + static_cast<uint64_t>(r0) * blk;
        const float *sr1 = scales + static_cast<uint64_t>(r1) * blk;
        float a0[B], a1[B];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }
        for (uint32_t g = tid; g < g16; g += 128u) {
            const uint4 w0 = wq0[g], w1 = wq1[g];
            const float s0 = sr0[g >> 3], s1 = sr1[g >> 3];
            const uint32_t ib = g * 2u;
#pragma unroll
            for (uint32_t b = 0u; b < B; ++b) {
                const uint4 *in4 = reinterpret_cast<const uint4 *>(input + static_cast<uint64_t>(b) * cols);
                const uint4 x0 = in4[ib], x1 = in4[ib + 1u];
                a0[b] = fmaf(dot16_q8_bf16(w0, x0, x1), s0, a0[b]);
                a1[b] = fmaf(dot16_q8_bf16(w1, x0, x1), s1, a1[b]);
            }
        }
        __shared__ float sw[2][B][4];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const float v0 = warp_sum32(a0[b]), v1 = warp_sum32(a1[b]);
            if (lane == 0u) { sw[0][b][wid] = v0; sw[1][b][wid] = v1; }
        }
        __syncthreads();
        if (tid < 2u * B) {
            const uint32_t rr = tid / B, bb = tid % B;
            if (r0 + rr < rows) {
                out[static_cast<uint64_t>(bb) * rows + (r0 + rr)] =
                    f32_to_bf16_rne((sw[rr][bb][0] + sw[rr][bb][1]) + (sw[rr][bb][2] + sw[rr][bb][3]));
            }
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

/* Wave32 4-rows/block FP32-weight GEMM (ZERO LDS, ZERO __syncthreads, high MLP for 512x3072 router!). */
template <uint32_t B>
__global__ __launch_bounds__(128)
void f32_gemm_w32_kernel(float          *out,
                         const float    *weights,
                         const uint16_t *input,
                         uint32_t        rows,
                         uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const float4 *w4_row = reinterpret_cast<const float4 *>(weights + static_cast<uint64_t>(row) * cols);
    const uint32_t quads = cols >> 2;
    float acc[B];
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) acc[b] = 0.0f;

    uint32_t q = lane;
    for (; q + 32u < quads; q += 64u) {
        const float4 wa = w4_row[q];
        const float4 wb = w4_row[q + 32u];
#pragma unroll
        for (uint32_t b = 0u; b < B; ++b) {
            const uint2 *in2 = reinterpret_cast<const uint2 *>(input + static_cast<uint64_t>(b) * cols);
            const uint2 ia = in2[q];
            const uint2 ib = in2[q + 32u];
            float a = acc[b];
            a = fmaf(wa.x, __uint_as_float((ia.x & 0xffffu) << 16u), a);
            a = fmaf(wa.y, __uint_as_float( ia.x & 0xffff0000u),     a);
            a = fmaf(wa.z, __uint_as_float((ia.y & 0xffffu) << 16u), a);
            a = fmaf(wa.w, __uint_as_float( ia.y & 0xffff0000u),     a);
            a = fmaf(wb.x, __uint_as_float((ib.x & 0xffffu) << 16u), a);
            a = fmaf(wb.y, __uint_as_float( ib.x & 0xffff0000u),     a);
            a = fmaf(wb.z, __uint_as_float((ib.y & 0xffffu) << 16u), a);
            a = fmaf(wb.w, __uint_as_float( ib.y & 0xffff0000u),     a);
            acc[b] = a;
        }
    }
    if (q < quads) {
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
#pragma unroll
    for (uint32_t b = 0u; b < B; ++b) {
        const float ws = warp_sum32(acc[b]);
        if (lane == 0u) out[static_cast<uint64_t>(b) * rows + row] = ws;
    }
}

struct Fp4LutLds {
#if NC5F_USE_DOT2_BF16
    uint32_t pair[256]; /* 1 KiB LDS: 1 byte (2 FP4 nibbles) -> packed bf16x2 in 1 ds_read_b32! */
#else
    float f32[16];
#endif
};

__device__ __forceinline__ void fp4_lut_init(Fp4LutLds &lut)
{
#if NC5F_USE_DOT2_BF16
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
        const uint32_t lo = kBatchFp4Bf16Lut[i & 0xfu];
        const uint32_t hi = kBatchFp4Bf16Lut[i >> 4u];
        lut.pair[i] = lo | (hi << 16u);
    }
#else
    if (threadIdx.x < 16u) {
        lut.f32[threadIdx.x] = kBatchFp4Lut[threadIdx.x];
    }
#endif
    __syncthreads();
}

/* Hoisted 8-FP4-weight dequant (RDNA3 v_dot2_f32_bf16 on gfx1103/gfx1151, fmaf fallback elsewhere) with indirect tids[4]. */
template <uint32_t Bexp>
__device__ __forceinline__ void acc8_fp4_tids_hoisted(float           gs[Bexp],
                                                      const Fp4LutLds &lut,
                                                      uint32_t        pk,
                                                      const uint16_t *in_all,
                                                      const uint32_t  tids[4],
                                                      uint32_t        cols,
                                                      uint32_t        ib4)
{
#if NC5F_USE_DOT2_BF16
    const uint32_t p0 = lut.pair[ pk        & 0xffu];
    const uint32_t p1 = lut.pair[(pk >>  8u) & 0xffu];
    const uint32_t p2 = lut.pair[(pk >> 16u) & 0xffu];
    const uint32_t p3 = lut.pair[ pk >> 24u];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const uint4 x = reinterpret_cast<const uint4 *>(in_all + static_cast<uint64_t>(tids[b]) * cols)[ib4];
        float s = gs[b];
        s = dot2_bf16(p0, x.x, s);
        s = dot2_bf16(p1, x.y, s);
        s = dot2_bf16(p2, x.z, s);
        s = dot2_bf16(p3, x.w, s);
        gs[b] = s;
    }
#else
    const float w0 = lut.f32[pk & 0xfu],          w1 = lut.f32[(pk >>  4u) & 0xfu];
    const float w2 = lut.f32[(pk >>  8u) & 0xfu], w3 = lut.f32[(pk >> 12u) & 0xfu];
    const float w4 = lut.f32[(pk >> 16u) & 0xfu], w5 = lut.f32[(pk >> 20u) & 0xfu];
    const float w6 = lut.f32[(pk >> 24u) & 0xfu], w7 = lut.f32[pk >> 28u];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const uint4 x = reinterpret_cast<const uint4 *>(in_all + static_cast<uint64_t>(tids[b]) * cols)[ib4];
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
#endif
}

/* Hoisted 8-FP4-weight dequant across 1 row (for w32 Bexp=1). */
template <uint32_t Bexp>
__device__ __forceinline__ void acc8_fp4_1row(float           gs[Bexp],
                                              const Fp4LutLds &lut,
                                              uint32_t        pk,
                                              const uint16_t *in_b,
                                              uint32_t        cols,
                                              uint32_t        ib4)
{
#if NC5F_USE_DOT2_BF16
    const uint32_t p0 = lut.pair[ pk        & 0xffu];
    const uint32_t p1 = lut.pair[(pk >>  8u) & 0xffu];
    const uint32_t p2 = lut.pair[(pk >> 16u) & 0xffu];
    const uint32_t p3 = lut.pair[ pk >> 24u];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const uint4 x = reinterpret_cast<const uint4 *>(in_b + static_cast<uint64_t>(b) * cols)[ib4];
        float s = gs[b];
        s = dot2_bf16(p0, x.x, s);
        s = dot2_bf16(p1, x.y, s);
        s = dot2_bf16(p2, x.z, s);
        s = dot2_bf16(p3, x.w, s);
        gs[b] = s;
    }
#else
    const float w0 = lut.f32[pk & 0xfu],          w1 = lut.f32[(pk >>  4u) & 0xfu];
    const float w2 = lut.f32[(pk >>  8u) & 0xfu], w3 = lut.f32[(pk >> 12u) & 0xfu];
    const float w4 = lut.f32[(pk >> 16u) & 0xfu], w5 = lut.f32[(pk >> 20u) & 0xfu];
    const float w6 = lut.f32[(pk >> 24u) & 0xfu], w7 = lut.f32[pk >> 28u];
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
#endif
}

/* Hoisted 8-FP4-weight dequant across 2 rows sharing the loaded input vector x! */
template <uint32_t Bexp>
__device__ __forceinline__ void acc8_fp4_2row(float           g0[Bexp],
                                              float           g1[Bexp],
                                              const Fp4LutLds &lut,
                                              uint32_t        u0,
                                              uint32_t        u1,
                                              const uint16_t *in_b,
                                              uint32_t        cols,
                                              uint32_t        ib4)
{
#if NC5F_USE_DOT2_BF16
    const uint32_t p00 = lut.pair[ u0        & 0xffu];
    const uint32_t p01 = lut.pair[(u0 >>  8u) & 0xffu];
    const uint32_t p02 = lut.pair[(u0 >> 16u) & 0xffu];
    const uint32_t p03 = lut.pair[ u0 >> 24u];
    const uint32_t p10 = lut.pair[ u1        & 0xffu];
    const uint32_t p11 = lut.pair[(u1 >>  8u) & 0xffu];
    const uint32_t p12 = lut.pair[(u1 >> 16u) & 0xffu];
    const uint32_t p13 = lut.pair[ u1 >> 24u];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const uint4 x = reinterpret_cast<const uint4 *>(in_b + static_cast<uint64_t>(b) * cols)[ib4];
        float t0 = g0[b];
        t0 = dot2_bf16(p00, x.x, t0); t0 = dot2_bf16(p01, x.y, t0);
        t0 = dot2_bf16(p02, x.z, t0); t0 = dot2_bf16(p03, x.w, t0);
        g0[b] = t0;
        float t1 = g1[b];
        t1 = dot2_bf16(p10, x.x, t1); t1 = dot2_bf16(p11, x.y, t1);
        t1 = dot2_bf16(p12, x.z, t1); t1 = dot2_bf16(p13, x.w, t1);
        g1[b] = t1;
    }
#else
    const float w00 = lut.f32[u0 & 0xfu],          w01 = lut.f32[(u0 >>  4u) & 0xfu];
    const float w02 = lut.f32[(u0 >>  8u) & 0xfu], w03 = lut.f32[(u0 >> 12u) & 0xfu];
    const float w04 = lut.f32[(u0 >> 16u) & 0xfu], w05 = lut.f32[(u0 >> 20u) & 0xfu];
    const float w06 = lut.f32[(u0 >> 24u) & 0xfu], w07 = lut.f32[u0 >> 28u];
    const float w10 = lut.f32[u1 & 0xfu],          w11 = lut.f32[(u1 >>  4u) & 0xfu];
    const float w12 = lut.f32[(u1 >>  8u) & 0xfu], w13 = lut.f32[(u1 >> 12u) & 0xfu];
    const float w14 = lut.f32[(u1 >> 16u) & 0xfu], w15 = lut.f32[(u1 >> 20u) & 0xfu];
    const float w16 = lut.f32[(u1 >> 24u) & 0xfu], w17 = lut.f32[u1 >> 28u];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const uint4 x = reinterpret_cast<const uint4 *>(in_b + static_cast<uint64_t>(b) * cols)[ib4];
        const float x0 = __uint_as_float((x.x & 0xffffu) << 16u), x1 = __uint_as_float(x.x & 0xffff0000u);
        const float x2 = __uint_as_float((x.y & 0xffffu) << 16u), x3 = __uint_as_float(x.y & 0xffff0000u);
        const float x4 = __uint_as_float((x.z & 0xffffu) << 16u), x5 = __uint_as_float(x.z & 0xffff0000u);
        const float x6 = __uint_as_float((x.w & 0xffffu) << 16u), x7 = __uint_as_float(x.w & 0xffff0000u);
        float t0 = g0[b];
        t0 = fmaf(w00, x0, t0); t0 = fmaf(w01, x1, t0); t0 = fmaf(w02, x2, t0); t0 = fmaf(w03, x3, t0);
        t0 = fmaf(w04, x4, t0); t0 = fmaf(w05, x5, t0); t0 = fmaf(w06, x6, t0); t0 = fmaf(w07, x7, t0);
        g0[b] = t0;
        float t1 = g1[b];
        t1 = fmaf(w10, x0, t1); t1 = fmaf(w11, x1, t1); t1 = fmaf(w12, x2, t1); t1 = fmaf(w13, x3, t1);
        t1 = fmaf(w14, x4, t1); t1 = fmaf(w15, x5, t1); t1 = fmaf(w16, x6, t1); t1 = fmaf(w17, x7, t1);
        g1[b] = t1;
    }
#endif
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

/* Unified MXFP4 UP body (Lanes=4 for Nano cols=768 w/ 6x upfront MLP; Lanes=8/16 for other shapes). */
template <uint32_t Bexp, uint32_t Lanes>
__device__ __forceinline__ void mxfp4_up_body(uint16_t       *out_inter,
                                              const uint8_t  *packed,
                                              const uint8_t  *scales,
                                              const uint16_t *latent_all,
                                              const Fp4LutLds &lut,
                                              const uint32_t  tids[4],
                                              uint32_t        rows,
                                              uint32_t        cols)
{
    const uint32_t rpb = 128u / Lanes;
    const uint32_t sub_wid = threadIdx.x / Lanes;
    const uint32_t sub_lane = threadIdx.x & (Lanes - 1u);
    const uint32_t row = blockIdx.x * rpb + sub_wid;
    if (row >= rows) return;

    const uint32_t groups = cols >> 5;
    const uint4   *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;

    float acc[Bexp];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = 0.0f;

    if (Lanes == 8u && groups == 24u) {
        /* Nano cols=768 (24 groups = 3x8): issue all 3 uint4 + scale loads upfront (3x DRAM MLP), bit-exact order! */
        const uint4 pk0 = pk_row[sub_lane +  0u];
        const uint4 pk1 = pk_row[sub_lane +  8u];
        const uint4 pk2 = pk_row[sub_lane + 16u];
        const float sc0 = e8m0_to_f32(sc_row[sub_lane +  0u]);
        const float sc1 = e8m0_to_f32(sc_row[sub_lane +  8u]);
        const float sc2 = e8m0_to_f32(sc_row[sub_lane + 16u]);
        const uint32_t ib0 = (sub_lane +  0u) * 4u;
        const uint32_t ib1 = (sub_lane +  8u) * 4u;
        const uint32_t ib2 = (sub_lane + 16u) * 4u;
        {
            float gs[Bexp];
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk0.x, latent_all, tids, cols, ib0 + 0u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk0.y, latent_all, tids, cols, ib0 + 1u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk0.z, latent_all, tids, cols, ib0 + 2u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk0.w, latent_all, tids, cols, ib0 + 3u);
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sc0, acc[b]);
        }
        {
            float gs[Bexp];
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk1.x, latent_all, tids, cols, ib1 + 0u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk1.y, latent_all, tids, cols, ib1 + 1u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk1.z, latent_all, tids, cols, ib1 + 2u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk1.w, latent_all, tids, cols, ib1 + 3u);
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sc1, acc[b]);
        }
        {
            float gs[Bexp];
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk2.x, latent_all, tids, cols, ib2 + 0u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk2.y, latent_all, tids, cols, ib2 + 1u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk2.z, latent_all, tids, cols, ib2 + 2u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk2.w, latent_all, tids, cols, ib2 + 3u);
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sc2, acc[b]);
        }
    } else {
        for (uint32_t g = sub_lane; g < groups; g += Lanes) {
            const uint4 pk = pk_row[g];
            const float sc = e8m0_to_f32(sc_row[g]);
            const uint32_t ib = g * 4u;
            float gs[Bexp];
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk.x, latent_all, tids, cols, ib + 0u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk.y, latent_all, tids, cols, ib + 1u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk.z, latent_all, tids, cols, ib + 2u);
            acc8_fp4_tids_hoisted<Bexp>(gs, lut, pk.w, latent_all, tids, cols, ib + 3u);
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sc, acc[b]);
        }
    }
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const float tot = (Lanes == 4u) ? warp_sum4(acc[b])
                        : ((Lanes == 8u) ? warp_sum8(acc[b]) : warp_sum16(acc[b]));
        if (sub_lane == 0u) {
            out_inter[static_cast<uint64_t>(b) * rows + row] = f32_to_bf16_rne(relu2_clamp16(tot));
        }
    }
}

/* Unified MXFP4 DOWN wave32 body (for Nano cols=3072 -> groups=96 = EXACTLY 3 x 32!).
 * Issues all 3 group loads upfront (3x MLP -> 90 GB/s B=1, 73+ GB/s B=3), zero LDS reduction,
 * identical g += 32 / warp_sum32 reduction order across Bexp=1..4 -> 0.000000 bit-exact! */
template <uint32_t Bexp, bool TwoRow>
__device__ __forceinline__ void mxfp4_down_w32_body(float          *latent_slots_all,
                                                    const uint8_t  *packed,
                                                    const uint8_t  *scales,
                                                    const uint16_t *inter_b,
                                                    const Fp4LutLds &lut,
                                                    const uint32_t  dst_slots[4],
                                                    const float     ws[4],
                                                    uint32_t        rows,
                                                    uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t groups = cols >> 5;

    if constexpr (!TwoRow) {
        const uint32_t row = blockIdx.x * 4u + wid;
        if (row >= rows) return;
        const uint4   *pk = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
        const uint8_t *sc = scales + static_cast<uint64_t>(row) * groups;
        float acc[Bexp];
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = 0.0f;
        uint32_t g = lane;
        for (; g + 32u < groups; g += 64u) {
            const uint4 pa = pk[g];
            const uint4 pb = pk[g + 32u];
            const float sa = e8m0_to_f32(sc[g]);
            const float sb = e8m0_to_f32(sc[g + 32u]);
            const uint32_t iba = g * 4u;
            const uint32_t ibb = (g + 32u) * 4u;
            {
                float gs[Bexp];
#pragma unroll
                for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
                acc8_fp4_1row<Bexp>(gs, lut, pa.x, inter_b, cols, iba + 0u);
                acc8_fp4_1row<Bexp>(gs, lut, pa.y, inter_b, cols, iba + 1u);
                acc8_fp4_1row<Bexp>(gs, lut, pa.z, inter_b, cols, iba + 2u);
                acc8_fp4_1row<Bexp>(gs, lut, pa.w, inter_b, cols, iba + 3u);
#pragma unroll
                for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sa, acc[b]);
            }
            {
                float gs[Bexp];
#pragma unroll
                for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
                acc8_fp4_1row<Bexp>(gs, lut, pb.x, inter_b, cols, ibb + 0u);
                acc8_fp4_1row<Bexp>(gs, lut, pb.y, inter_b, cols, ibb + 1u);
                acc8_fp4_1row<Bexp>(gs, lut, pb.z, inter_b, cols, ibb + 2u);
                acc8_fp4_1row<Bexp>(gs, lut, pb.w, inter_b, cols, ibb + 3u);
#pragma unroll
                for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], sb, acc[b]);
            }
        }
        if (g < groups) {
            const uint4 p = pk[g];
            const float s = e8m0_to_f32(sc[g]);
            const uint32_t ib = g * 4u;
            float gs[Bexp];
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) gs[b] = 0.0f;
            acc8_fp4_1row<Bexp>(gs, lut, p.x, inter_b, cols, ib + 0u);
            acc8_fp4_1row<Bexp>(gs, lut, p.y, inter_b, cols, ib + 1u);
            acc8_fp4_1row<Bexp>(gs, lut, p.z, inter_b, cols, ib + 2u);
            acc8_fp4_1row<Bexp>(gs, lut, p.w, inter_b, cols, ib + 3u);
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) acc[b] = fmaf(gs[b], s, acc[b]);
        }
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) {
            const float tot = warp_sum32(acc[b]);
            if (lane == 0u) latent_slots_all[static_cast<uint64_t>(dst_slots[b]) * rows + row] = ws[b] * tot;
        }
    } else {
        const uint32_t r0 = (blockIdx.x * 4u + wid) * 2u;
        if (r0 >= rows) return;
        const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;
        const uint4   *pk0 = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(r0) * (cols >> 1));
        const uint4   *pk1 = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(r1) * (cols >> 1));
        const uint8_t *sc0 = scales + static_cast<uint64_t>(r0) * groups;
        const uint8_t *sc1 = scales + static_cast<uint64_t>(r1) * groups;
        float a0[Bexp], a1[Bexp];
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint4 p0 = pk0[g], p1 = pk1[g];
            const float s0 = e8m0_to_f32(sc0[g]), s1 = e8m0_to_f32(sc1[g]);
            const uint32_t ib = g * 4u;
            float g0[Bexp], g1[Bexp];
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) { g0[b] = 0.0f; g1[b] = 0.0f; }
            acc8_fp4_2row<Bexp>(g0, g1, lut, p0.x, p1.x, inter_b, cols, ib + 0u);
            acc8_fp4_2row<Bexp>(g0, g1, lut, p0.y, p1.y, inter_b, cols, ib + 1u);
            acc8_fp4_2row<Bexp>(g0, g1, lut, p0.z, p1.z, inter_b, cols, ib + 2u);
            acc8_fp4_2row<Bexp>(g0, g1, lut, p0.w, p1.w, inter_b, cols, ib + 3u);
#pragma unroll
            for (uint32_t b = 0u; b < Bexp; ++b) {
                a0[b] = fmaf(g0[b], s0, a0[b]);
                a1[b] = fmaf(g1[b], s1, a1[b]);
            }
        }
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) {
            const float t0 = warp_sum32(a0[b]);
            const float t1 = warp_sum32(a1[b]);
            if (lane == 0u) {
                latent_slots_all[static_cast<uint64_t>(dst_slots[b]) * rows + r0] = ws[b] * t0;
                if (r0 + 1u < rows) latent_slots_all[static_cast<uint64_t>(dst_slots[b]) * rows + r1] = ws[b] * t1;
            }
        }
    }
}

/* Unified MXFP4 DOWN 128-thread 2-row body (for Flash cols=7168 -> groups=224). */
template <uint32_t Bexp>
__device__ __forceinline__ void mxfp4_down_128_2row_body(float          *latent_slots_all,
                                                         const uint8_t  *packed,
                                                         const uint8_t  *scales,
                                                         const uint16_t *inter_b,
                                                         const Fp4LutLds &lut,
                                                         const uint32_t  dst_slots[4],
                                                         const float     ws[4],
                                                         uint32_t        rows,
                                                         uint32_t        cols)
{
    const uint32_t r0 = blockIdx.x * 2u;
    if (r0 >= rows) return;
    const uint32_t r1 = (r0 + 1u < rows) ? (r0 + 1u) : r0;
    const uint32_t tid = threadIdx.x;
    const uint32_t groups = cols >> 5;
    const uint4   *pk0 = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(r0) * (cols >> 1));
    const uint4   *pk1 = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(r1) * (cols >> 1));
    const uint8_t *sc0 = scales + static_cast<uint64_t>(r0) * groups;
    const uint8_t *sc1 = scales + static_cast<uint64_t>(r1) * groups;

    float a0[Bexp], a1[Bexp];
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    for (uint32_t g = tid; g < groups; g += 128u) {
        const uint4 p0 = pk0[g], p1 = pk1[g];
        const float s0 = e8m0_to_f32(sc0[g]), s1 = e8m0_to_f32(sc1[g]);
        const uint32_t ib = g * 4u;
        float g0[Bexp], g1[Bexp];
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) { g0[b] = 0.0f; g1[b] = 0.0f; }
        acc8_fp4_2row<Bexp>(g0, g1, lut, p0.x, p1.x, inter_b, cols, ib + 0u);
        acc8_fp4_2row<Bexp>(g0, g1, lut, p0.y, p1.y, inter_b, cols, ib + 1u);
        acc8_fp4_2row<Bexp>(g0, g1, lut, p0.z, p1.z, inter_b, cols, ib + 2u);
        acc8_fp4_2row<Bexp>(g0, g1, lut, p0.w, p1.w, inter_b, cols, ib + 3u);
#pragma unroll
        for (uint32_t b = 0u; b < Bexp; ++b) {
            a0[b] = fmaf(g0[b], s0, a0[b]);
            a1[b] = fmaf(g1[b], s1, a1[b]);
        }
    }
    __shared__ float sw[2][Bexp][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t b = 0u; b < Bexp; ++b) {
        const float v0 = warp_sum32(a0[b]);
        const float v1 = warp_sum32(a1[b]);
        if (lane == 0u) { sw[0][b][wid] = v0; sw[1][b][wid] = v1; }
    }
    __syncthreads();
    if (tid < 2u * Bexp) {
        const uint32_t rr = tid / Bexp;
        const uint32_t bb = tid % Bexp;
        if (r0 + rr < rows) {
            const float tot = (sw[rr][bb][0] + sw[rr][bb][1]) + (sw[rr][bb][2] + sw[rr][bb][3]);
            latent_slots_all[static_cast<uint64_t>(dst_slots[bb]) * rows + (r0 + rr)] = ws[bb] * tot;
        }
    }
}

/* ==================== GROUPED SINGLE-EXPERT KERNELS ==================== */
template <uint32_t Bexp, uint32_t Lanes>
__global__ __launch_bounds__(128)
void mxfp4_grouped_up_unified_kernel(uint16_t       *out_inter,
                                     const uint8_t  *packed,
                                     const uint8_t  *scales,
                                     const uint16_t *latent_all,
                                     uint32_t        t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                     uint32_t        rows,
                                     uint32_t        cols)
{
    __shared__ Fp4LutLds s_lut;
    fp4_lut_init(s_lut);
    const uint32_t tids[4] = { t0, t1, t2, t3 };
    mxfp4_up_body<Bexp, Lanes>(out_inter, packed, scales, latent_all, s_lut, tids, rows, cols);
}

template <uint32_t Bexp, bool TwoRow>
__global__ __launch_bounds__(128)
void mxfp4_grouped_down_w32_kernel(float          *latent_slots_all,
                                   const uint8_t  *packed,
                                   const uint8_t  *scales,
                                   const uint16_t *inter_b,
                                   uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                                   float    w0, float    w1, float    w2, float    w3,
                                   uint32_t rows,
                                   uint32_t cols)
{
    __shared__ Fp4LutLds s_lut;
    fp4_lut_init(s_lut);
    const uint32_t dst_slots[4] = { d0, d1, d2, d3 };
    const float    ws[4]        = { w0, w1, w2, w3 };
    mxfp4_down_w32_body<Bexp, TwoRow>(latent_slots_all, packed, scales, inter_b, s_lut, dst_slots, ws, rows, cols);
}

template <uint32_t Bexp>
__global__ __launch_bounds__(128)
void mxfp4_grouped_down_128_2row_kernel(float          *latent_slots_all,
                                        const uint8_t  *packed,
                                        const uint8_t  *scales,
                                        const uint16_t *inter_b,
                                        uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                                        float    w0, float    w1, float    w2, float    w3,
                                        uint32_t rows,
                                        uint32_t cols)
{
    __shared__ Fp4LutLds s_lut;
    fp4_lut_init(s_lut);
    const uint32_t dst_slots[4] = { d0, d1, d2, d3 };
    const float    ws[4]        = { w0, w1, w2, w3 };
    mxfp4_down_128_2row_body<Bexp>(latent_slots_all, packed, scales, inter_b, s_lut, dst_slots, ws, rows, cols);
}

/* ==================== MULTI-EXPERT FUSED PASS-1 HIT KERNELS ==================== */
/* Passed by value in GPU kernargs (L0 scalar-cached, zero uncached MTYPE_NC GTT reads!). */
static constexpr uint32_t kMultiHitMax = 40u;

struct MultiHitUpArgs {
    uint16_t slot[kMultiHitMax];
    uint16_t inter_off[kMultiHitMax];
    uint16_t tok_idx[kMultiHitMax][4]; /* supports prefill T up to 65535 */
};

template <uint32_t Bexp>
struct MultiHitDownArgs {
    uint16_t slot[kMultiHitMax];
    uint16_t inter_off[kMultiHitMax];
    uint16_t dst_slot[kMultiHitMax][Bexp]; /* supports decode (0..39) AND prefill T<=1024 (0..10239) */
    float    weight[kMultiHitMax][Bexp];
};

template <uint32_t Bexp, uint32_t Lanes>
__global__ __launch_bounds__(128)
void mxfp4_multi_hit_up_kernel(uint16_t        *inter_multi,
                               const uint8_t   *expert_pool,
                               const uint16_t  *latent_all,
                               MultiHitUpArgs   args,
                               uint32_t         rows,
                               uint32_t         cols)
{
    __shared__ Fp4LutLds s_lut;
    fp4_lut_init(s_lut);

    const uint32_t idx = blockIdx.y;
    const uint32_t slot      = args.slot[idx];
    const uint32_t inter_off = args.inter_off[idx];
    const uint32_t tids[4] = {
        args.tok_idx[idx][0], args.tok_idx[idx][1],
        args.tok_idx[idx][2], args.tok_idx[idx][3]
    };
    const uint8_t *base = expert_pool + static_cast<uint64_t>(slot) * NC5F_EXPERT_TOTAL_BYTES;
    const uint8_t *up_pk = base;
    const uint8_t *up_sc = base + NC5F_EXPERT_UP_PACKED_BYTES;
    uint16_t *out_inter = inter_multi + static_cast<uint64_t>(inter_off) * rows;

    mxfp4_up_body<Bexp, Lanes>(out_inter, up_pk, up_sc, latent_all, s_lut, tids, rows, cols);
}

template <uint32_t Bexp, bool TwoRow>
__global__ __launch_bounds__(128)
void mxfp4_multi_hit_down_w32_kernel(float                 *latent_slots_all,
                                     const uint8_t         *expert_pool,
                                     const uint16_t        *inter_multi,
                                     MultiHitDownArgs<Bexp> args,
                                     uint32_t               rows,
                                     uint32_t               cols)
{
    __shared__ Fp4LutLds s_lut;
    fp4_lut_init(s_lut);

    const uint32_t idx = blockIdx.y;
    const uint32_t slot      = args.slot[idx];
    const uint32_t inter_off = args.inter_off[idx];
    uint32_t dst_slots[4] = { 0u, 0u, 0u, 0u };
    float ws[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t j = 0u; j < Bexp; ++j) {
        dst_slots[j] = args.dst_slot[idx][j];
        ws[j] = args.weight[idx][j];
    }
    const uint8_t *base = expert_pool + static_cast<uint64_t>(slot) * NC5F_EXPERT_TOTAL_BYTES;
    const uint8_t *dn_pk = base + NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES;
    const uint8_t *dn_sc = dn_pk + NC5F_EXPERT_DOWN_PACKED_BYTES;
    const uint16_t *inter_b = inter_multi + static_cast<uint64_t>(inter_off) * cols;

    mxfp4_down_w32_body<Bexp, TwoRow>(latent_slots_all, dn_pk, dn_sc, inter_b, s_lut, dst_slots, ws, rows, cols);
}

template <uint32_t Bexp>
__global__ __launch_bounds__(128)
void mxfp4_multi_hit_down_kernel(float                 *latent_slots_all,
                                 const uint8_t         *expert_pool,
                                 const uint16_t        *inter_multi,
                                 MultiHitDownArgs<Bexp> args,
                                 uint32_t               rows,
                                 uint32_t               cols)
{
    __shared__ Fp4LutLds s_lut;
    fp4_lut_init(s_lut);

    const uint32_t idx = blockIdx.y;
    const uint32_t slot      = args.slot[idx];
    const uint32_t inter_off = args.inter_off[idx];
    uint32_t dst_slots[4] = { 0u, 0u, 0u, 0u };
    float ws[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t j = 0u; j < Bexp; ++j) {
        dst_slots[j] = args.dst_slot[idx][j];
        ws[j] = args.weight[idx][j];
    }
    const uint8_t *base = expert_pool + static_cast<uint64_t>(slot) * NC5F_EXPERT_TOTAL_BYTES;
    const uint8_t *dn_pk = base + NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES;
    const uint8_t *dn_sc = dn_pk + NC5F_EXPERT_DOWN_PACKED_BYTES;
    const uint16_t *inter_b = inter_multi + static_cast<uint64_t>(inter_off) * cols;

    mxfp4_down_128_2row_body<Bexp>(latent_slots_all, dn_pk, dn_sc, inter_b, s_lut, dst_slots, ws, rows, cols);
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

    if (hidden == 3072u) {
        /* Single-pass register-cached float4 path for Nano (768 float4s = 3 per thread). */
        const float4 *v0 = reinterpret_cast<const float4 *>(s0);
        const float4 *v1 = reinterpret_cast<const float4 *>(s1);
        const float4 *v2 = reinterpret_cast<const float4 *>(s2);
        const float4 *nw = reinterpret_cast<const float4 *>(norm_w);
        float4 xreg[3];
        double local = 0.0;
#pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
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
        const float inv_rms = rsqrtf(static_cast<float>(total / 3072.0) + eps);
        uint2 *ob2 = reinterpret_cast<uint2 *>(ob);
        float4 *of4 = of ? reinterpret_cast<float4 *>(of) : nullptr;
#pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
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
    const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t quads = hidden >> 2;
    if (q >= quads) return;
    float *sb = streams + static_cast<uint64_t>(b) * 3u * hidden;
    float4 *s0 = reinterpret_cast<float4 *>(sb);
    float4 *s1 = reinterpret_cast<float4 *>(sb + hidden);
    float4 *s2 = reinterpret_cast<float4 *>(sb + 2u * hidden);
    const uint2 u2 = reinterpret_cast<const uint2 *>(update_bf16 + static_cast<uint64_t>(b) * hidden)[q];
    const float4 x0 = s0[q], x1 = s1[q], x2 = s2[q];
    const float u0 = __uint_as_float((u2.x & 0xffffu) << 16u);
    const float u1 = __uint_as_float( u2.x & 0xffff0000u);
    const float u2f = __uint_as_float((u2.y & 0xffffu) << 16u);
    const float u3 = __uint_as_float( u2.y & 0xffff0000u);
    const float m0 = hc_mix[0], m1 = hc_mix[1], m2 = hc_mix[2];
    const float m3 = hc_mix[3], m4 = hc_mix[4], m5 = hc_mix[5];
    const float m6 = hc_mix[6], m7 = hc_mix[7], m8 = hc_mix[8];
    const float w0 = hc_write[0], w1 = hc_write[1], w2 = hc_write[2];
    s0[q] = make_float4(m0 * x0.x + m1 * x1.x + m2 * x2.x + w0 * u0,
                        m0 * x0.y + m1 * x1.y + m2 * x2.y + w0 * u1,
                        m0 * x0.z + m1 * x1.z + m2 * x2.z + w0 * u2f,
                        m0 * x0.w + m1 * x1.w + m2 * x2.w + w0 * u3);
    s1[q] = make_float4(m3 * x0.x + m4 * x1.x + m5 * x2.x + w1 * u0,
                        m3 * x0.y + m4 * x1.y + m5 * x2.y + w1 * u1,
                        m3 * x0.z + m4 * x1.z + m5 * x2.z + w1 * u2f,
                        m3 * x0.w + m4 * x1.w + m5 * x2.w + w1 * u3);
    s2[q] = make_float4(m6 * x0.x + m7 * x1.x + m8 * x2.x + w2 * u0,
                        m6 * x0.y + m7 * x1.y + m8 * x2.y + w2 * u1,
                        m6 * x0.z + m7 * x1.z + m8 * x2.z + w2 * u2f,
                        m6 * x0.w + m7 * x1.w + m8 * x2.w + w2 * u3);
}

__global__ void hc_write_add2_bf16_batch_kernel(float          *streams,
                                                const float    *hc_mix,
                                                const float    *hc_write,
                                                const uint16_t *a_bf16,
                                                const uint16_t *b_bf16,
                                                uint32_t        hidden)
{
    const uint32_t b = blockIdx.y;
    const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t quads = hidden >> 2;
    if (q >= quads) return;
    float *sb = streams + static_cast<uint64_t>(b) * 3u * hidden;
    float4 *s0 = reinterpret_cast<float4 *>(sb);
    float4 *s1 = reinterpret_cast<float4 *>(sb + hidden);
    float4 *s2 = reinterpret_cast<float4 *>(sb + 2u * hidden);
    const uint2 a2 = reinterpret_cast<const uint2 *>(a_bf16 + static_cast<uint64_t>(b) * hidden)[q];
    const uint2 b2 = reinterpret_cast<const uint2 *>(b_bf16 + static_cast<uint64_t>(b) * hidden)[q];
    const float4 x0 = s0[q], x1 = s1[q], x2 = s2[q];
    const float u0  = bf16_to_f32(f32_to_bf16_rne(__uint_as_float((a2.x & 0xffffu) << 16u) + __uint_as_float((b2.x & 0xffffu) << 16u)));
    const float u1  = bf16_to_f32(f32_to_bf16_rne(__uint_as_float( a2.x & 0xffff0000u)     + __uint_as_float( b2.x & 0xffff0000u)));
    const float u2f = bf16_to_f32(f32_to_bf16_rne(__uint_as_float((a2.y & 0xffffu) << 16u) + __uint_as_float((b2.y & 0xffffu) << 16u)));
    const float u3  = bf16_to_f32(f32_to_bf16_rne(__uint_as_float( a2.y & 0xffff0000u)     + __uint_as_float( b2.y & 0xffff0000u)));
    const float m0 = hc_mix[0], m1 = hc_mix[1], m2 = hc_mix[2];
    const float m3 = hc_mix[3], m4 = hc_mix[4], m5 = hc_mix[5];
    const float m6 = hc_mix[6], m7 = hc_mix[7], m8 = hc_mix[8];
    const float w0 = hc_write[0], w1 = hc_write[1], w2 = hc_write[2];
    s0[q] = make_float4(m0 * x0.x + m1 * x1.x + m2 * x2.x + w0 * u0,
                        m0 * x0.y + m1 * x1.y + m2 * x2.y + w0 * u1,
                        m0 * x0.z + m1 * x1.z + m2 * x2.z + w0 * u2f,
                        m0 * x0.w + m1 * x1.w + m2 * x2.w + w0 * u3);
    s1[q] = make_float4(m3 * x0.x + m4 * x1.x + m5 * x2.x + w1 * u0,
                        m3 * x0.y + m4 * x1.y + m5 * x2.y + w1 * u1,
                        m3 * x0.z + m4 * x1.z + m5 * x2.z + w1 * u2f,
                        m3 * x0.w + m4 * x1.w + m5 * x2.w + w1 * u3);
    s2[q] = make_float4(m6 * x0.x + m7 * x1.x + m8 * x2.x + w2 * u0,
                        m6 * x0.y + m7 * x1.y + m8 * x2.y + w2 * u1,
                        m6 * x0.z + m7 * x1.z + m8 * x2.z + w2 * u2f,
                        m6 * x0.w + m7 * x1.w + m8 * x2.w + w2 * u3);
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

    if (dim == 768u) {
        /* Single-pass register-cached float4 path for Nano (192 float4s across first 192 threads). */
        const uint32_t quads = 192u;
        const float4 *sb4 = reinterpret_cast<const float4 *>(sb);
        const float4 *w4 = reinterpret_cast<const float4 *>(weight);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        double local = 0.0;
        if (tid < quads) {
            for (uint32_t k = 0u; k < n_slots; ++k) {
                const float4 s4 = sb4[k * quads + tid];
                v.x += s4.x; v.y += s4.y; v.z += s4.z; v.w += s4.w;
            }
            local = static_cast<double>(v.x) * static_cast<double>(v.x)
                  + static_cast<double>(v.y) * static_cast<double>(v.y)
                  + static_cast<double>(v.z) * static_cast<double>(v.z)
                  + static_cast<double>(v.w) * static_cast<double>(v.w);
        }
        local = warp_sum32_f64(local);
        if (lane == 0u) s_w[wid] = local;
        __syncthreads();
        const double total = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]))
                           + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
        const float inv_rms = rsqrtf(static_cast<float>(total / 768.0) + eps);
        if (tid < quads) {
            uint2 *ob2 = reinterpret_cast<uint2 *>(ob);
            const float4 n4 = w4[tid];
            uint2 pk;
            pk.x = static_cast<uint32_t>(f32_to_bf16_rne(v.x * inv_rms * n4.x))
                 | (static_cast<uint32_t>(f32_to_bf16_rne(v.y * inv_rms * n4.y)) << 16u);
            pk.y = static_cast<uint32_t>(f32_to_bf16_rne(v.z * inv_rms * n4.z))
                 | (static_cast<uint32_t>(f32_to_bf16_rne(v.w * inv_rms * n4.w)) << 16u);
            ob2[tid] = pk;
        }
        return;
    }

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
            const float pr = 1.0f / (1.0f + expf(-lg));
            s_log[i0] = pr;
#if NC5F_ROUTER_BIAS_ON_LOGITS
            v0 = bias ? (lg + bias[i0]) : lg;
#else
            v0 = bias ? (pr + bias[i0]) : pr;
#endif
        }
        if (i1 < n_experts) {
            const float lg = lb[i1];
            const float pr = 1.0f / (1.0f + expf(-lg));
            s_log[i1] = pr;
#if NC5F_ROUTER_BIAS_ON_LOGITS
            v1 = bias ? (lg + bias[i1]) : lg;
#else
            v1 = bias ? (pr + bias[i1]) : pr;
#endif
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
                    const float prob = s_log[wi];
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
#if NC5F_ROUTER_BIAS_ON_LOGITS
                const float v = bias ? (lb[e] + bias[e]) : lb[e];
#else
                const float p_e = 1.0f / (1.0f + expf(-lb[e]));
                const float v = bias ? (p_e + bias[e]) : p_e;
#endif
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
    float4 *scol4 = reinterpret_cast<float4 *>(state + col_off);
    float4 sr4[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        sr4[r] = scol4[r * 4 + static_cast<int>(sub)];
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
            const float *k0_src = conv_out + NC5F_GDP_Q_DIM + (0u * NC5F_GDP_HEAD_COUNT + h) * 128u;
            const float *k1_src = conv_out + NC5F_GDP_Q_DIM + (1u * NC5F_GDP_HEAD_COUNT + h) * 128u;
            const float *k2_src = conv_out + NC5F_GDP_Q_DIM + (2u * NC5F_GDP_HEAD_COUNT + h) * 128u;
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
            sv[0][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (0u * NC5F_GDP_HEAD_COUNT + h) * 64u + tid];
            sv[1][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (1u * NC5F_GDP_HEAD_COUNT + h) * 64u + tid];
            sv[2][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (2u * NC5F_GDP_HEAD_COUNT + h) * 64u + tid];
        }
        if (tid == 0u) {
            float g = softplus_f32(bf16_to_f32(alpha_bf16[h]) + dt_b_h) * a_h;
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

        const float4 *sk0_4 = reinterpret_cast<const float4 *>(sk[0]);
        const float4 *sk1_4 = reinterpret_cast<const float4 *>(sk[1]);
        const float4 *sk2_4 = reinterpret_cast<const float4 *>(sk[2]);
        const float4 *sq4   = reinterpret_cast<const float4 *>(sq);

        {
            const float g0 = s_g0, b0 = s_beta[0];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 k = sk0_4[r * 4 + static_cast<int>(sub)];
                kv = fmaf(sr4[r].x, k.x, kv); kv = fmaf(sr4[r].y, k.y, kv);
                kv = fmaf(sr4[r].z, k.z, kv); kv = fmaf(sr4[r].w, k.w, kv);
            }
            kv = reduce4(kv);
            const float delta = (sv[0][col] - g0 * kv) * b0;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 k = sk0_4[r * 4 + static_cast<int>(sub)];
                sr4[r].x = fmaf(k.x, delta, g0 * sr4[r].x);
                sr4[r].y = fmaf(k.y, delta, g0 * sr4[r].y);
                sr4[r].z = fmaf(k.z, delta, g0 * sr4[r].z);
                sr4[r].w = fmaf(k.w, delta, g0 * sr4[r].w);
            }
        }
        {
            const float b1 = s_beta[1];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 k = sk1_4[r * 4 + static_cast<int>(sub)];
                kv = fmaf(sr4[r].x, k.x, kv); kv = fmaf(sr4[r].y, k.y, kv);
                kv = fmaf(sr4[r].z, k.z, kv); kv = fmaf(sr4[r].w, k.w, kv);
            }
            kv = reduce4(kv);
            const float delta = (sv[1][col] - kv) * b1;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 k = sk1_4[r * 4 + static_cast<int>(sub)];
                sr4[r].x = fmaf(k.x, delta, sr4[r].x);
                sr4[r].y = fmaf(k.y, delta, sr4[r].y);
                sr4[r].z = fmaf(k.z, delta, sr4[r].z);
                sr4[r].w = fmaf(k.w, delta, sr4[r].w);
            }
        }
        float attn_out = 0.0f;
        {
            const float b2 = s_beta[2];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 k = sk2_4[r * 4 + static_cast<int>(sub)];
                kv = fmaf(sr4[r].x, k.x, kv); kv = fmaf(sr4[r].y, k.y, kv);
                kv = fmaf(sr4[r].z, k.z, kv); kv = fmaf(sr4[r].w, k.w, kv);
            }
            kv = reduce4(kv);
            const float delta = (sv[2][col] - kv) * b2;
            float4 *snp_col4 = (b + 1u < B && snaps[b]) ? reinterpret_cast<float4 *>(snaps[b] + col_off) : nullptr;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = r * 4 + static_cast<int>(sub);
                const float4 k = sk2_4[idx];
                const float4 q = sq4[idx];
                sr4[r].x = fmaf(k.x, delta, sr4[r].x);
                sr4[r].y = fmaf(k.y, delta, sr4[r].y);
                sr4[r].z = fmaf(k.z, delta, sr4[r].z);
                sr4[r].w = fmaf(k.w, delta, sr4[r].w);
                if (snp_col4) snp_col4[idx] = sr4[r];
                attn_out = fmaf(sr4[r].x, q.x, attn_out);
                attn_out = fmaf(sr4[r].y, q.y, attn_out);
                attn_out = fmaf(sr4[r].z, q.z, attn_out);
                attn_out = fmaf(sr4[r].w, q.w, attn_out);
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
    for (int r = 0; r < 8; ++r) {
        scol4[r * 4 + static_cast<int>(sub)] = sr4[r];
    }
}

/* Multi-slot parallel GDP Conv1d + SiLU across B=1..4 independent sequences (exact B=1 math). */
__global__ __launch_bounds__(256)
void gdp_conv1d_silu_multislot_kernel(float                   *conv_out_all,
                                      nc5f_multislot_gdp_desc  desc,
                                      const uint16_t          *q_all,
                                      const uint16_t          *k_all,
                                      const uint16_t          *v_all,
                                      const float             *conv_w)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= NC5F_GDP_CONV_CHANNELS || b >= desc.B) return;

    float *conv_state = desc.conv_state[b];
    const float h0 = conv_state[c];
    const float h1 = conv_state[NC5F_GDP_CONV_CHANNELS + c];
    const float h2 = conv_state[2u * NC5F_GDP_CONV_CHANNELS + c];
    const float *w = conv_w + static_cast<uint64_t>(c) * 4u;
    float cur;
    if (c < NC5F_GDP_Q_DIM) {
        cur = bf16_to_f32(q_all[static_cast<uint64_t>(b) * NC5F_GDP_Q_DIM + c]);
    } else if (c < NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM) {
        cur = bf16_to_f32(k_all[static_cast<uint64_t>(b) * NC5F_GDP_K_DIM + (c - NC5F_GDP_Q_DIM)]);
    } else {
        cur = bf16_to_f32(v_all[static_cast<uint64_t>(b) * NC5F_GDP_V_DIM + (c - NC5F_GDP_Q_DIM - NC5F_GDP_K_DIM)]);
    }
    const float sum = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
    conv_out_all[static_cast<uint64_t>(b) * NC5F_GDP_CONV_CHANNELS + c] = silu_f32(sum);
    conv_state[c] = h1;
    conv_state[NC5F_GDP_CONV_CHANNELS + c] = h2;
    conv_state[2u * NC5F_GDP_CONV_CHANNELS + c] = cur;
}

/* Multi-slot parallel GDP Delta-Net step across B=1..4 independent sequences (dim3(H, B), bit-exact vs B=1!). */
__global__ __launch_bounds__(256)
void gdp_delta_multislot_kernel(uint16_t                *out_all,
                                nc5f_multislot_gdp_desc  desc,
                                const float             *conv_out_all,
                                const uint16_t          *alpha_all,
                                const uint16_t          *beta_all,
                                const uint16_t          *gate_all,
                                const float             *ssm_a,
                                const float             *ssm_dt_bias,
                                const float             *ssm_norm,
                                float                    decay_min,
                                float                    rms_eps)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= desc.B) return;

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
    float4 *scol4 = reinterpret_cast<float4 *>(desc.ssm_state[b] + col_off);
    float4 sr4[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        sr4[r] = scol4[r * 4 + static_cast<int>(sub)];
    }

    const float a_h = ssm_a[h];
    const float dt_b_h = ssm_dt_bias[h];
    const float norm_val = (tid < 64u) ? ssm_norm[h * 64u + tid] : 0.0f;

    auto reduce4 = [](float v) -> float {
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        return v;
    };

    const float *conv_out = conv_out_all + static_cast<uint64_t>(b) * NC5F_GDP_CONV_CHANNELS;
    const uint16_t *alpha_bf16 = alpha_all + static_cast<uint64_t>(b) * NC5F_GDP_HEAD_COUNT;
    const uint16_t *beta_bf16 = beta_all + static_cast<uint64_t>(b) * (NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R);
    const uint16_t *gate_bf16 = gate_all + static_cast<uint64_t>(b) * NC5F_GDP_INNER_SIZE;
    uint16_t *out_bf16 = out_all + static_cast<uint64_t>(b) * NC5F_GDP_INNER_SIZE;

    if (wid < 4u) {
        const float *q_src  = conv_out + h * 128u;
        const float *k0_src = conv_out + NC5F_GDP_Q_DIM + (0u * NC5F_GDP_HEAD_COUNT + h) * 128u;
        const float *k1_src = conv_out + NC5F_GDP_Q_DIM + (1u * NC5F_GDP_HEAD_COUNT + h) * 128u;
        const float *k2_src = conv_out + NC5F_GDP_Q_DIM + (2u * NC5F_GDP_HEAD_COUNT + h) * 128u;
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
        sv[0][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (0u * NC5F_GDP_HEAD_COUNT + h) * 64u + tid];
        sv[1][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (1u * NC5F_GDP_HEAD_COUNT + h) * 64u + tid];
        sv[2][tid] = conv_out[NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM + (2u * NC5F_GDP_HEAD_COUNT + h) * 64u + tid];
    }
    if (tid == 0u) {
        float g = softplus_f32(bf16_to_f32(alpha_bf16[h]) + dt_b_h) * a_h;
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

    const float4 *sk0_4 = reinterpret_cast<const float4 *>(sk[0]);
    const float4 *sk1_4 = reinterpret_cast<const float4 *>(sk[1]);
    const float4 *sk2_4 = reinterpret_cast<const float4 *>(sk[2]);
    const float4 *sq4   = reinterpret_cast<const float4 *>(sq);

    {
        const float g0 = s_g0, b0 = s_beta[0];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 k = sk0_4[r * 4 + static_cast<int>(sub)];
            kv = fmaf(sr4[r].x, k.x, kv); kv = fmaf(sr4[r].y, k.y, kv);
            kv = fmaf(sr4[r].z, k.z, kv); kv = fmaf(sr4[r].w, k.w, kv);
        }
        kv = reduce4(kv);
        const float delta = (sv[0][col] - g0 * kv) * b0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 k = sk0_4[r * 4 + static_cast<int>(sub)];
            sr4[r].x = fmaf(k.x, delta, g0 * sr4[r].x);
            sr4[r].y = fmaf(k.y, delta, g0 * sr4[r].y);
            sr4[r].z = fmaf(k.z, delta, g0 * sr4[r].z);
            sr4[r].w = fmaf(k.w, delta, g0 * sr4[r].w);
        }
    }
    {
        const float b1 = s_beta[1];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 k = sk1_4[r * 4 + static_cast<int>(sub)];
            kv = fmaf(sr4[r].x, k.x, kv); kv = fmaf(sr4[r].y, k.y, kv);
            kv = fmaf(sr4[r].z, k.z, kv); kv = fmaf(sr4[r].w, k.w, kv);
        }
        kv = reduce4(kv);
        const float delta = (sv[1][col] - kv) * b1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 k = sk1_4[r * 4 + static_cast<int>(sub)];
            sr4[r].x = fmaf(k.x, delta, sr4[r].x);
            sr4[r].y = fmaf(k.y, delta, sr4[r].y);
            sr4[r].z = fmaf(k.z, delta, sr4[r].z);
            sr4[r].w = fmaf(k.w, delta, sr4[r].w);
        }
    }
    float attn_out = 0.0f;
    {
        const float b2 = s_beta[2];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 k = sk2_4[r * 4 + static_cast<int>(sub)];
            kv = fmaf(sr4[r].x, k.x, kv); kv = fmaf(sr4[r].y, k.y, kv);
            kv = fmaf(sr4[r].z, k.z, kv); kv = fmaf(sr4[r].w, k.w, kv);
        }
        kv = reduce4(kv);
        const float delta = (sv[2][col] - kv) * b2;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int idx = r * 4 + static_cast<int>(sub);
            const float4 k = sk2_4[idx];
            const float4 q = sq4[idx];
            sr4[r].x = fmaf(k.x, delta, sr4[r].x);
            sr4[r].y = fmaf(k.y, delta, sr4[r].y);
            sr4[r].z = fmaf(k.z, delta, sr4[r].z);
            sr4[r].w = fmaf(k.w, delta, sr4[r].w);
            attn_out = fmaf(sr4[r].x, q.x, attn_out);
            attn_out = fmaf(sr4[r].y, q.y, attn_out);
            attn_out = fmaf(sr4[r].z, q.z, attn_out);
            attn_out = fmaf(sr4[r].w, q.w, attn_out);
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

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        scol4[r * 4 + static_cast<int>(sub)] = sr4[r];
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
    if (cols == 3072u || cols == 4096u) {
        if (B == 1u) {
            const uint32_t blks = (rows + 1u) / 2u;
            hipLaunchKernelGGL((q8_128_gemm_w64_kernel<1u, false, false, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols);
        } else {
            const uint32_t blks = (rows + 3u) / 4u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_w64_kernel<2u, false, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_w64_kernel<3u, false, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_w64_kernel<4u, false, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            default: return false;
            }
        }
    } else if (cols < 3072u) {
        if (B == 1u) {
            const uint32_t blks = (rows + 3u) / 4u;
            hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<1u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols);
        } else {
            const uint32_t blks = (rows + 7u) / 8u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<2u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<3u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<4u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            default: return false;
            }
        }
    } else {
        if (B == 1u) {
            hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<1u, false>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols);
        } else {
            const uint32_t blks = (rows + 1u) / 2u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<2u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<3u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<4u, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            default: return false;
            }
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_q8_128_gemm_b_bf16_relu2(uint16_t *out, const int8_t *q8, const float *scales,
                                                   const uint16_t *in, uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (cols == 3072u || cols == 4096u) {
        if (B == 1u) {
            const uint32_t blks = (rows + 1u) / 2u;
            hipLaunchKernelGGL((q8_128_gemm_w64_kernel<1u, false, true, false>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols);
        } else {
            const uint32_t blks = (rows + 3u) / 4u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_w64_kernel<2u, false, true, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_w64_kernel<3u, false, true, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_w64_kernel<4u, false, true, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            default: return false;
            }
        }
    } else if (cols < 3072u) {
        if (B == 1u) {
            const uint32_t blks = (rows + 3u) / 4u;
            hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<1u, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols);
        } else {
            const uint32_t blks = (rows + 7u) / 8u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<2u, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<3u, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<4u, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            default: return false;
            }
        }
    } else {
        if (B == 1u) {
            hipLaunchKernelGGL((q8_128_gemm_128_u4_kernel<1u, false, true>), dim3(rows), dim3(128u), 0, s, out, q8, scales, in, rows, cols);
        } else {
            const uint32_t blks = (rows + 1u) / 2u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<2u, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<3u, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<4u, false, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            default: return false;
            }
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_q8_128_gemm_gdp6_bf16(const nc5f_gdp6_q8_desc *desc,
                                                const uint16_t          *in,
                                                uint32_t                 B,
                                                uint32_t                 cols,
                                                void                    *stream)
{
    if (!desc) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    uint32_t total_rows = 0u;
    for (uint32_t k = 0u; k < 6u; ++k) total_rows += desc->rows[k];
    if (cols == 3072u) {
        if (B == 1u) {
            const uint32_t blks = (total_rows + 1u) / 2u;
            hipLaunchKernelGGL((q8_128_gemm_gdp6_w64_kernel<1u, false>), dim3(blks), dim3(128u), 0, s, *desc, in, cols);
        } else {
            const uint32_t blks = (total_rows + 3u) / 4u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_gdp6_w64_kernel<2u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_gdp6_w64_kernel<3u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_gdp6_w64_kernel<4u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            default: return false;
            }
        }
    } else if (cols < 3072u) {
        if (B == 1u) {
            const uint32_t blks = (total_rows + 3u) / 4u;
            hipLaunchKernelGGL((q8_128_gemm_gdp6_w32_kernel<1u, false>), dim3(blks), dim3(128u), 0, s, *desc, in, cols);
        } else {
            const uint32_t blks = (total_rows + 7u) / 8u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_gdp6_w32_kernel<2u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_gdp6_w32_kernel<3u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_gdp6_w32_kernel<4u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            default: return false;
            }
        }
    } else {
        if (B == 1u) {
            hipLaunchKernelGGL((q8_128_gemm_gdp6_128_kernel<1u, false>), dim3(total_rows), dim3(128u), 0, s, *desc, in, cols);
        } else {
            const uint32_t blks = (total_rows + 1u) / 2u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_gdp6_128_kernel<2u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_gdp6_128_kernel<3u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_gdp6_128_kernel<4u, true>), dim3(blks), dim3(128u), 0, s, *desc, in, cols); break;
            default: return false;
            }
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_q8_128_gemm_b_f32(float *out, const int8_t *q8, const float *scales,
                                            const uint16_t *in, uint32_t B, uint32_t rows, uint32_t cols, void *stream)
{
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (cols <= 3072u) {
        if (B == 1u) {
            const uint32_t blks = (rows + 3u) / 4u;
            hipLaunchKernelGGL((q8_128_gemm_w32_u4_kernel<1u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols);
        } else {
            const uint32_t blks = (rows + 7u) / 8u;
            switch (B) {
            case 2u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<2u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 3u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<3u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            case 4u: hipLaunchKernelGGL((q8_128_gemm_w32_2row_kernel<4u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
            default: return false;
            }
        }
    } else {
        /* 128_2row for B=1..4 on Flash lm_head (cols > 3072): 0.000000 bit-exact! */
        const uint32_t blks = (rows + 1u) / 2u;
        switch (B) {
        case 1u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<1u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<2u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<3u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((q8_128_gemm_128_2row_kernel<4u, true>), dim3(blks), dim3(128u), 0, s, out, q8, scales, in, rows, cols); break;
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
    if (rows >= 32u) {
        const uint32_t blks = (rows + 3u) / 4u;
        switch (B) {
        case 1u: hipLaunchKernelGGL((f32_gemm_w32_kernel<1u>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 2u: hipLaunchKernelGGL((f32_gemm_w32_kernel<2u>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((f32_gemm_w32_kernel<3u>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((f32_gemm_w32_kernel<4u>), dim3(blks), dim3(128u), 0, s, out, w, in, rows, cols); break;
        default: return false;
        }
        return hipGetLastError() == hipSuccess;
    }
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
    const uint32_t up_groups = NC5F_MOE_LATENT_SIZE >> 5;
    const bool use_up_w4 = false; /* w8 = 128B contiguous cache-line bursts (24=3x8), beats w4 on cold GTT! */
    const bool use_up_w8 = ((up_groups & 15u) != 0u) && ((up_groups & 7u) == 0u);
    const uint32_t up_blks = use_up_w4 ? ((NC5F_MOE_INTERMEDIATE_SIZE + 31u) / 32u)
                           : (use_up_w8 ? ((NC5F_MOE_INTERMEDIATE_SIZE + 15u) / 16u)
                                        : ((NC5F_MOE_INTERMEDIATE_SIZE + 7u) / 8u));
    const bool use_dn_w32 = (NC5F_MOE_INTERMEDIATE_SIZE <= 4096u) && ((NC5F_MOE_INTERMEDIATE_SIZE & 1023u) == 0u);
    const uint32_t dn_blks_w32_1r = (NC5F_MOE_LATENT_SIZE + 3u) / 4u;
    const uint32_t dn_blks_w32_2r = (NC5F_MOE_LATENT_SIZE + 7u) / 8u;
    const uint32_t dn_blks_2r = (NC5F_MOE_LATENT_SIZE + 1u) / 2u;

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
        if (use_up_w4)      hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<1u, 4u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else if (use_up_w8) hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<1u, 8u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else                hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<1u, 16u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        if (use_dn_w32) hipLaunchKernelGGL((mxfp4_grouped_down_w32_kernel<1u, false>), dim3(dn_blks_w32_1r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        else            hipLaunchKernelGGL((mxfp4_grouped_down_128_2row_kernel<1u>), dim3(dn_blks_2r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    case 2u:
        if (use_up_w4)      hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<2u, 4u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else if (use_up_w8) hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<2u, 8u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else                hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<2u, 16u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        if (use_dn_w32) hipLaunchKernelGGL((mxfp4_grouped_down_w32_kernel<2u, true>), dim3(dn_blks_w32_2r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        else            hipLaunchKernelGGL((mxfp4_grouped_down_128_2row_kernel<2u>), dim3(dn_blks_2r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    case 3u:
        if (use_up_w4)      hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<3u, 4u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else if (use_up_w8) hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<3u, 8u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else                hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<3u, 16u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        if (use_dn_w32) hipLaunchKernelGGL((mxfp4_grouped_down_w32_kernel<3u, true>), dim3(dn_blks_w32_2r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        else            hipLaunchKernelGGL((mxfp4_grouped_down_128_2row_kernel<3u>), dim3(dn_blks_2r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    case 4u:
        if (use_up_w4)      hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<4u, 4u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else if (use_up_w8) hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<4u, 8u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        else                hipLaunchKernelGGL((mxfp4_grouped_up_unified_kernel<4u, 16u>), dim3(up_blks), dim3(128u), 0, s, inter_Bx7168, up_pk, up_sc, latent_in_Bx1536, t0, t1, t2, t3, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
        if (use_dn_w32) hipLaunchKernelGGL((mxfp4_grouped_down_w32_kernel<4u, true>), dim3(dn_blks_w32_2r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        else            hipLaunchKernelGGL((mxfp4_grouped_down_128_2row_kernel<4u>), dim3(dn_blks_2r), dim3(128u), 0, s, latent_slots_Bx10x1536, dn_pk, dn_sc, inter_Bx7168, d0, d1, d2, d3, w0, w1, w2, w3, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        break;
    }
    return hipGetLastError() == hipSuccess;
}

namespace {
template <uint32_t Bv>
void launch_multi_hit_bucket(uint16_t                   *inter_multi,
                             float                      *latent_slots_Bx10xD,
                             const uint8_t              *expert_pool,
                             const uint16_t             *latent_in_BxD,
                             const nc5f_hit_expert_desc *descs_host,
                             const MultiHitUpArgs       &ua,
                             uint32_t                    n_hits,
                             bool                        use_up_w4,
                             bool                        use_up_w8,
                             uint32_t                    up_blks,
                             bool                        use_dn_w32,
                             uint32_t                    dn_blks_w32,
                             uint32_t                    dn_blks,
                             hipStream_t                 s)
{
    MultiHitDownArgs<Bv> da{};
    for (uint32_t i = 0u; i < n_hits; ++i) {
        const nc5f_hit_expert_desc &d = descs_host[i];
        da.slot[i] = static_cast<uint16_t>(d.slot);
        da.inter_off[i] = static_cast<uint16_t>(d.inter_offset);
        for (uint32_t j = 0u; j < Bv; ++j) {
            da.dst_slot[i][j] = static_cast<uint16_t>(d.dst_slot[j]);
            da.weight[i][j] = d.weight[j];
        }
    }
    if (use_up_w4)      hipLaunchKernelGGL((mxfp4_multi_hit_up_kernel<Bv, 4u>), dim3(up_blks, n_hits), dim3(128u), 0, s, inter_multi, expert_pool, latent_in_BxD, ua, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
    else if (use_up_w8) hipLaunchKernelGGL((mxfp4_multi_hit_up_kernel<Bv, 8u>), dim3(up_blks, n_hits), dim3(128u), 0, s, inter_multi, expert_pool, latent_in_BxD, ua, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
    else                hipLaunchKernelGGL((mxfp4_multi_hit_up_kernel<Bv, 16u>), dim3(up_blks, n_hits), dim3(128u), 0, s, inter_multi, expert_pool, latent_in_BxD, ua, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE);
    if (use_dn_w32) {
        if constexpr (Bv == 1u) hipLaunchKernelGGL((mxfp4_multi_hit_down_w32_kernel<Bv, false>), dim3(dn_blks_w32, n_hits), dim3(128u), 0, s, latent_slots_Bx10xD, expert_pool, inter_multi, da, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
        else                    hipLaunchKernelGGL((mxfp4_multi_hit_down_w32_kernel<Bv, true>),  dim3(dn_blks_w32, n_hits), dim3(128u), 0, s, latent_slots_Bx10xD, expert_pool, inter_multi, da, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
    } else {
        hipLaunchKernelGGL((mxfp4_multi_hit_down_kernel<Bv>), dim3(dn_blks, n_hits), dim3(128u), 0, s, latent_slots_Bx10xD, expert_pool, inter_multi, da, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE);
    }
}
} /* namespace */

extern "C" bool nc5f_rocm_mxfp4_multi_hit(uint16_t                   *inter_multi,
                                          float                      *latent_slots_Bx10xD,
                                          const uint8_t              *expert_pool,
                                          const uint16_t             *latent_in_BxD,
                                          const nc5f_hit_expert_desc *descs_host,
                                          uint32_t                    Bexp,
                                          uint32_t                    n_hits,
                                          void                       *stream)
{
    if (n_hits == 0u) return true;
    if (!descs_host || n_hits > kMultiHitMax) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t up_groups = NC5F_MOE_LATENT_SIZE >> 5;
    const bool use_up_w4 = false; /* w8 = 128B contiguous cache-line bursts (24=3x8), beats w4 on cold GTT! */
    const bool use_up_w8 = ((up_groups & 15u) != 0u) && ((up_groups & 7u) == 0u);
    const uint32_t up_blks = use_up_w4 ? ((NC5F_MOE_INTERMEDIATE_SIZE + 31u) / 32u)
                           : (use_up_w8 ? ((NC5F_MOE_INTERMEDIATE_SIZE + 15u) / 16u)
                                        : ((NC5F_MOE_INTERMEDIATE_SIZE + 7u) / 8u));
    const bool use_dn_w32 = (NC5F_MOE_INTERMEDIATE_SIZE <= 4096u) && ((NC5F_MOE_INTERMEDIATE_SIZE & 1023u) == 0u);
    const uint32_t dn_blks_w32_1r = (NC5F_MOE_LATENT_SIZE + 3u) / 4u;
    const uint32_t dn_blks_w32_2r = (NC5F_MOE_LATENT_SIZE + 7u) / 8u;
    const uint32_t dn_blks = (NC5F_MOE_LATENT_SIZE + 1u) / 2u;

    MultiHitUpArgs ua{};
    for (uint32_t i = 0u; i < n_hits; ++i) {
        const nc5f_hit_expert_desc &d = descs_host[i];
        ua.slot[i] = static_cast<uint16_t>(d.slot);
        ua.inter_off[i] = static_cast<uint16_t>(d.inter_offset);
        ua.tok_idx[i][0] = static_cast<uint16_t>(d.tok_idx[0]);
        ua.tok_idx[i][1] = static_cast<uint16_t>(d.tok_idx[1]);
        ua.tok_idx[i][2] = static_cast<uint16_t>(d.tok_idx[2]);
        ua.tok_idx[i][3] = static_cast<uint16_t>(d.tok_idx[3]);
    }

    switch (Bexp) {
    case 1u: launch_multi_hit_bucket<1u>(inter_multi, latent_slots_Bx10xD, expert_pool, latent_in_BxD, descs_host, ua, n_hits, use_up_w4, use_up_w8, up_blks, use_dn_w32, dn_blks_w32_1r, dn_blks, s); break;
    case 2u: launch_multi_hit_bucket<2u>(inter_multi, latent_slots_Bx10xD, expert_pool, latent_in_BxD, descs_host, ua, n_hits, use_up_w4, use_up_w8, up_blks, use_dn_w32, dn_blks_w32_2r, dn_blks, s); break;
    case 3u: launch_multi_hit_bucket<3u>(inter_multi, latent_slots_Bx10xD, expert_pool, latent_in_BxD, descs_host, ua, n_hits, use_up_w4, use_up_w8, up_blks, use_dn_w32, dn_blks_w32_2r, dn_blks, s); break;
    case 4u: launch_multi_hit_bucket<4u>(inter_multi, latent_slots_Bx10xD, expert_pool, latent_in_BxD, descs_host, ua, n_hits, use_up_w4, use_up_w8, up_blks, use_dn_w32, dn_blks_w32_2r, dn_blks, s); break;
    default: return false;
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
    const uint32_t quads = hidden >> 2;
    hipLaunchKernelGGL(hc_write_bf16_batch_kernel, dim3((quads + 255u) / 256u, B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), streams, hc_mix, hc_write, update_bf16, hidden);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_hc_write_add2_bf16_batch(float *streams, const float *hc_mix, const float *hc_write,
                                                   const uint16_t *a_bf16, const uint16_t *b_bf16,
                                                   uint32_t B, uint32_t hidden, void *stream)
{
    const uint32_t quads = hidden >> 2;
    hipLaunchKernelGGL(hc_write_add2_bf16_batch_kernel, dim3((quads + 255u) / 256u, B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), streams, hc_mix, hc_write, a_bf16, b_bf16, hidden);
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

extern "C" bool nc5f_rocm_gdp_conv1d_silu_multislot(float                         *conv_out_BxC,
                                                    const nc5f_multislot_gdp_desc *desc,
                                                    const uint16_t                *q_BxQ,
                                                    const uint16_t                *k_BxK,
                                                    const uint16_t                *v_BxV,
                                                    const float                   *conv_w_Cx4,
                                                    void                          *stream)
{
    if (!desc || desc->B == 0u || desc->B > NC5F_MAX_VERIFY_BATCH) return false;
    const uint32_t blocks = (NC5F_GDP_CONV_CHANNELS + 255u) / 256u;
    hipLaunchKernelGGL(gdp_conv1d_silu_multislot_kernel, dim3(blocks, desc->B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       conv_out_BxC, *desc, q_BxQ, k_BxK, v_BxV, conv_w_Cx4);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gdp_delta_multislot(uint16_t                      *out_BxInner,
                                              const nc5f_multislot_gdp_desc *desc,
                                              const float                   *conv_out_BxC,
                                              const uint16_t                *alpha_BxH,
                                              const uint16_t                *beta_Bx3H,
                                              const uint16_t                *gate_BxInner,
                                              const float                   *ssm_a_H,
                                              const float                   *ssm_dt_bias_H,
                                              const float                   *ssm_norm_Inner,
                                              float                          decay_min,
                                              float                          rms_eps,
                                              void                          *stream)
{
    if (!desc || desc->B == 0u || desc->B > NC5F_MAX_VERIFY_BATCH) return false;
    hipLaunchKernelGGL(gdp_delta_multislot_kernel, dim3(NC5F_GDP_HEAD_COUNT, desc->B), dim3(256u), 0,
                       static_cast<hipStream_t>(stream),
                       out_BxInner, *desc, conv_out_BxC, alpha_BxH, beta_Bx3H, gate_BxInner,
                       ssm_a_H, ssm_dt_bias_H, ssm_norm_Inner, decay_min, rms_eps);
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

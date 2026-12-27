#include "hy41_rocm_ops.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define HY41_HAVE_GFX11_WMMA 1
#endif

namespace {

typedef __bf16 hy41_bf16_t;
typedef hy41_bf16_t hy41_bf16x16_t __attribute__((ext_vector_type(16)));
typedef _Float16 hy41_f16_t;
typedef hy41_f16_t hy41_f16x16_t __attribute__((ext_vector_type(16)));
typedef float hy41_f32x8_t __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits)
{
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

#ifdef HY41_HAVE_GFX11_WMMA
static __device__ __forceinline__ uint16_t f32_to_bf16_rne(float v)
{
    const uint32_t bits = __float_as_uint(v);
    const uint32_t rounding = ((bits >> 16u) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((bits + rounding) >> 16u);
}

static __device__ __forceinline__ hy41_bf16_t f32_to_bf16_t(float v)
{
    const uint16_t bits = f32_to_bf16_rne(v);
    hy41_bf16_t out;
    memcpy(&out, &bits, sizeof out);
    return out;
}
#endif

static __device__ __forceinline__ float f16_bits_to_f32(uint16_t bits)
{
    __half h;
    memcpy(&h, &bits, sizeof h);
    return __half2float(h);
}

static __device__ __forceinline__ uint16_t f32_to_f16_bits(float v)
{
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

/* Exact branch-free bitwise ALU IEEE/OCP FP8 E4M3FN -> FP32 decode (ZERO constant-cache waterfall!). */
static __device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b)
{
    const uint32_t sign  = static_cast<uint32_t>(b & 0x80u) << 24u;
    const uint32_t abs_b = static_cast<uint32_t>(b & 0x7Fu);
    const uint32_t norm  = (abs_b << 20u) + 0x3C000000u; /* exp + (127 - 7) = exp + 120 */
    const uint32_t sub   = __float_as_uint(static_cast<float>(abs_b) * (1.0f / 512.0f));
    const uint32_t mag   = (abs_b == 0x7Fu) ? 0x7FC00000u : ((abs_b >= 8u) ? norm : sub);
    return __uint_as_float(sign | mag);
}

static __device__ __forceinline__ float dot8_f32_preunpacked(float w0, float w1, float w2, float w3,
                                                             float w4, float w5, float w6, float w7,
                                                             float4 x0, float4 x1)
{
    float s = w0 * x0.x;
    s = fmaf(w1, x0.y, s);
    s = fmaf(w2, x0.z, s);
    s = fmaf(w3, x0.w, s);
    s = fmaf(w4, x1.x, s);
    s = fmaf(w5, x1.y, s);
    s = fmaf(w6, x1.z, s);
    s = fmaf(w7, x1.w, s);
    return s;
}

static __device__ __forceinline__ float dot8_bf16_u4_f32(uint4 w8, float4 x0, float4 x1)
{
    return dot8_f32_preunpacked(
        bf16_to_f32(static_cast<uint16_t>(w8.x & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w8.x >> 16u)),
        bf16_to_f32(static_cast<uint16_t>(w8.y & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w8.y >> 16u)),
        bf16_to_f32(static_cast<uint16_t>(w8.z & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w8.z >> 16u)),
        bf16_to_f32(static_cast<uint16_t>(w8.w & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w8.w >> 16u)),
        x0, x1);
}

static __device__ __forceinline__ float dot4_fp8_u32_f32(uint32_t w4, float4 x4)
{
    float s = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w4 & 0xFFu))          * x4.x;
    s = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w4 >>  8u) & 0xFFu)), x4.y, s);
    s = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w4 >> 16u) & 0xFFu)), x4.z, s);
    s = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((w4 >> 24u) & 0xFFu)), x4.w, s);
    return s;
}

static __device__ __forceinline__ float dot16_fp8_u4_f32(uint4 w16, float4 x0, float4 x1, float4 x2, float4 x3)
{
    return dot4_fp8_u32_f32(w16.x, x0) + dot4_fp8_u32_f32(w16.y, x1) +
           dot4_fp8_u32_f32(w16.z, x2) + dot4_fp8_u32_f32(w16.w, x3);
}

static __device__ __forceinline__ float warp_sum32(float v)
{
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

static __device__ __forceinline__ float swiglu_clamp(float gate, float up, float limit)
{
    const float g = fminf(gate, limit);
    const float u = fmaxf(fminf(up, limit), -limit);
    return (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ float fast_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* ---------------- Basic Ops: RMSNorm, Sigmoid-Mul, SwiGLU, Argmax ---------------- */

__global__ void k_rmsnorm_f32(float          *out,
                              const float    *x,
                              const uint16_t *w_bf16,
                              uint32_t        rows,
                              uint32_t        dim,
                              float           eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float *xr = x + static_cast<size_t>(row) * dim;
    float *orow = out + static_cast<size_t>(row) * dim;

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum32(ss);
    __shared__ float s_warp[8];
    const uint32_t wid = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) s_warp[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        const uint32_t nwarps = blockDim.x >> 5u;
        float tot = (lane < nwarps) ? s_warp[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0u) s_warp[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_warp[0];
    if (w_bf16) {
        for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
            orow[i] = xr[i] * inv * bf16_to_f32(w_bf16[i]);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
            orow[i] = xr[i] * inv;
        }
    }
}

__global__ void k_sigmoid_mul_f32(float *out, const float *attn, const float *gate, uint64_t count)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = attn[i] * fast_sigmoid(gate[i]);
    }
}

__global__ void k_swiglu_f32(float *out, const float *gate, const float *up, uint64_t count)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_add_inplace_f32(float *dst, const float *src, uint64_t count)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

__global__ void k_argmax_batch_f32(uint32_t    *out_ids,
                                   float       *out_vals,
                                   const float *logits,
                                   uint32_t     T,
                                   uint32_t     count)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float *row = logits + static_cast<size_t>(t) * count;

    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor(best_v, d, 32);
        const uint32_t oi = __shfl_xor(best_i, d, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    const uint32_t wid = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0u) {
        const uint32_t nw = blockDim.x >> 5u;
        float bv = (lane < nw) ? sv[lane] : -INFINITY;
        uint32_t bi = (lane < nw) ? si[lane] : UINT32_MAX;
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor(bv, d, 32);
            const uint32_t oi = __shfl_xor(bi, d, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            out_ids[t] = bi;
            if (out_vals) out_vals[t] = bv;
        }
    }
}

/* ---------------- BF16 GEMV & WMMA Prefill ---------------- */

__global__ void k_bf16_gemv_f32(float          *out,
                                const uint16_t *w,
                                const uint16_t *bias,
                                const float    *in,
                                uint32_t        T,
                                uint32_t        rows,
                                uint32_t        cols)
{
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = warp_id % rows;
    const uint32_t t       = warp_id / rows;
    if (t >= T) return;

    const uint16_t *wr = w + static_cast<size_t>(row) * cols;
    const float    *xr = in + static_cast<size_t>(t) * cols;

    float acc = 0.0f;
    if ((cols & 7u) == 0u) {
        for (uint32_t c = lane * 8u; c < cols; c += 256u) {
            const uint4 w8 = *reinterpret_cast<const uint4 *>(wr + c);
            const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
            acc += dot8_bf16_u4_f32(w8, x0, x1);
        }
    } else {
        for (uint32_t c = lane * 4u; c + 3u < cols; c += 128u) {
            const uint2 w4 = *reinterpret_cast<const uint2 *>(wr + c);
            const float4 x4 = *reinterpret_cast<const float4 *>(xr + c);
            acc += bf16_to_f32(static_cast<uint16_t>(w4.x & 0xFFFFu)) * x4.x;
            acc += bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u))    * x4.y;
            acc += bf16_to_f32(static_cast<uint16_t>(w4.y & 0xFFFFu)) * x4.z;
            acc += bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u))    * x4.w;
        }
        for (uint32_t rem = (cols & ~3u) + lane; rem < cols; rem += 32u) {
            acc += bf16_to_f32(wr[rem]) * xr[rem];
        }
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        if (bias) acc += bf16_to_f32(bias[row]);
        out[static_cast<size_t>(t) * rows + row] = acc;
    }
}

/* 128-bit uint4 2-rows/warp BF16 GEMV (requires cols % 8 == 0; halves input reads!). */
__global__ void k_bf16_gemv_2row_f32(float          *out,
                                     const uint16_t *w,
                                     const uint16_t *bias,
                                     const float    *in,
                                     uint32_t        T,
                                     uint32_t        rows,
                                     uint32_t        cols)
{
    const uint32_t warp_id   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_pairs = (rows + 1u) >> 1u;
    const uint32_t pair      = warp_id % row_pairs;
    const uint32_t t         = warp_id / row_pairs;
    if (t >= T) return;

    const uint32_t row0 = pair << 1u;
    const uint32_t row1 = row0 + 1u;
    const bool has_r1 = (row1 < rows);

    const uint16_t *wr0 = w + static_cast<size_t>(row0) * cols;
    const uint16_t *wr1 = has_r1 ? (wr0 + cols) : wr0;
    const float    *xr  = in + static_cast<size_t>(t) * cols;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
        const uint4 w0  = *reinterpret_cast<const uint4 *>(wr0 + c);
        acc0 += dot8_bf16_u4_f32(w0, x0, x1);
        if (has_r1) {
            const uint4 w1 = *reinterpret_cast<const uint4 *>(wr1 + c);
            acc1 += dot8_bf16_u4_f32(w1, x0, x1);
        }
    }
    acc0 = warp_sum32(acc0);
    if (has_r1) acc1 = warp_sum32(acc1);
    if (lane == 0u) {
        if (bias) acc0 += bf16_to_f32(bias[row0]);
        out[static_cast<size_t>(t) * rows + row0] = acc0;
        if (has_r1) {
            if (bias) acc1 += bf16_to_f32(bias[row1]);
            out[static_cast<size_t>(t) * rows + row1] = acc1;
        }
    }
}

/* 2-rows/warp x 16-token register-tiled exact-F32 BF16 GEMM (T multiple of 16, cols % 8 == 0):
 * cuts BF16 weight reads 16x, input reads 2x, and pre-unpacks each BF16 uint4 ONCE per 16 tokens
 * while matching k_bf16_gemv_2row_f32 / k_bf16_gemv_f32 BIT-FOR-BIT (0.0f max diff)! */
__global__ void k_bf16_gemv_2row_mt16_f32(float          *out,
                                          const uint16_t *w,
                                          const uint16_t *bias,
                                          const float    *in,
                                          uint32_t        rows,
                                          uint32_t        cols)
{
    const uint32_t pair      = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_pairs = (rows + 1u) >> 1u;
    if (pair >= row_pairs) return;

    const uint32_t t_base = blockIdx.y << 4u;
    const uint32_t row0   = pair << 1u;
    const uint32_t row1   = row0 + 1u;
    const bool has_r1     = (row1 < rows);

    const uint16_t *wr0 = w + static_cast<size_t>(row0) * cols;
    const uint16_t *wr1 = has_r1 ? (wr0 + cols) : wr0;

    float acc0[16];
    float acc1[16];
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        acc0[j] = 0.0f;
        acc1[j] = 0.0f;
    }

    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4 *>(wr0 + c);
        const float w00 = bf16_to_f32(static_cast<uint16_t>(w0.x & 0xFFFFu));
        const float w01 = bf16_to_f32(static_cast<uint16_t>(w0.x >> 16u));
        const float w02 = bf16_to_f32(static_cast<uint16_t>(w0.y & 0xFFFFu));
        const float w03 = bf16_to_f32(static_cast<uint16_t>(w0.y >> 16u));
        const float w04 = bf16_to_f32(static_cast<uint16_t>(w0.z & 0xFFFFu));
        const float w05 = bf16_to_f32(static_cast<uint16_t>(w0.z >> 16u));
        const float w06 = bf16_to_f32(static_cast<uint16_t>(w0.w & 0xFFFFu));
        const float w07 = bf16_to_f32(static_cast<uint16_t>(w0.w >> 16u));
        const uint4 w1 = has_r1 ? *reinterpret_cast<const uint4 *>(wr1 + c) : w0;
        const float w10 = bf16_to_f32(static_cast<uint16_t>(w1.x & 0xFFFFu));
        const float w11 = bf16_to_f32(static_cast<uint16_t>(w1.x >> 16u));
        const float w12 = bf16_to_f32(static_cast<uint16_t>(w1.y & 0xFFFFu));
        const float w13 = bf16_to_f32(static_cast<uint16_t>(w1.y >> 16u));
        const float w14 = bf16_to_f32(static_cast<uint16_t>(w1.z & 0xFFFFu));
        const float w15 = bf16_to_f32(static_cast<uint16_t>(w1.z >> 16u));
        const float w16 = bf16_to_f32(static_cast<uint16_t>(w1.w & 0xFFFFu));
        const float w17 = bf16_to_f32(static_cast<uint16_t>(w1.w >> 16u));
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float *xr = in + static_cast<size_t>(t_base + j) * cols + c;
            const float4 x0 = *reinterpret_cast<const float4 *>(xr);
            const float4 x1 = *reinterpret_cast<const float4 *>(xr + 4u);
            acc0[j] += dot8_f32_preunpacked(w00, w01, w02, w03, w04, w05, w06, w07, x0, x1);
            if (has_r1) acc1[j] += dot8_f32_preunpacked(w10, w11, w12, w13, w14, w15, w16, w17, x0, x1);
        }
    }

    const float b0 = bias ? bf16_to_f32(bias[row0]) : 0.0f;
    const float b1 = (bias && has_r1) ? bf16_to_f32(bias[row1]) : 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        const float s0 = warp_sum32(acc0[j]);
        const float s1 = has_r1 ? warp_sum32(acc1[j]) : 0.0f;
        if (lane == 0u) {
            float *dst = out + static_cast<size_t>(t_base + j) * rows;
            dst[row0] = bias ? (s0 + b0) : s0;
            if (has_r1) dst[row1] = bias ? (s1 + b1) : s1;
        }
    }
}

/* Multi-token register-tiled BF16 GEMV (2 <= T <= 8, cols % 8 == 0):
 * templated on T_CONST so acc[T_CONST] stays 100% in VGPRs (ZERO AMDGPU scratch spill!). */
template <uint32_t T_CONST>
__global__ void k_bf16_gemv_mt_f32(float          *out,
                                   const uint16_t *w,
                                   const uint16_t *bias,
                                   const float    *in,
                                   uint32_t        rows,
                                   uint32_t        cols)
{
    const uint32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    const uint16_t *wr = w + static_cast<size_t>(row) * cols;
    float acc[T_CONST];
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) acc[t] = 0.0f;

    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint4 w8 = *reinterpret_cast<const uint4 *>(wr + c);
        const float w0 = bf16_to_f32(static_cast<uint16_t>(w8.x & 0xFFFFu));
        const float w1 = bf16_to_f32(static_cast<uint16_t>(w8.x >> 16u));
        const float w2 = bf16_to_f32(static_cast<uint16_t>(w8.y & 0xFFFFu));
        const float w3 = bf16_to_f32(static_cast<uint16_t>(w8.y >> 16u));
        const float w4 = bf16_to_f32(static_cast<uint16_t>(w8.z & 0xFFFFu));
        const float w5 = bf16_to_f32(static_cast<uint16_t>(w8.z >> 16u));
        const float w6 = bf16_to_f32(static_cast<uint16_t>(w8.w & 0xFFFFu));
        const float w7 = bf16_to_f32(static_cast<uint16_t>(w8.w >> 16u));
        #pragma unroll
        for (uint32_t t = 0u; t < T_CONST; ++t) {
            const float *xr = in + static_cast<size_t>(t) * cols + c;
            const float4 x0 = *reinterpret_cast<const float4 *>(xr);
            const float4 x1 = *reinterpret_cast<const float4 *>(xr + 4u);
            /* Match single-token dot8 accumulation, including the group boundary. */
            acc[t] += dot8_f32_preunpacked(w0, w1, w2, w3, w4, w5, w6, w7, x0, x1);
        }
    }
    const float bv = bias ? bf16_to_f32(bias[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) {
        const float sum = warp_sum32(acc[t]);
        if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = sum + bv;
    }
}

/* Multi-token register-tiled fused BF16 gate+up+SwiGLU GEMV (2 <= T <= 8, cols % 8 == 0). */
template <uint32_t T_CONST>
__global__ void k_bf16_swiglu_gemv_mt_f32(float          *out,
                                          const uint16_t *w_gate,
                                          const uint16_t *w_up,
                                          const float    *in,
                                          uint32_t        rows,
                                          uint32_t        cols)
{
    const uint32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    const uint16_t *wg = w_gate + static_cast<size_t>(row) * cols;
    const uint16_t *wu = w_up   + static_cast<size_t>(row) * cols;
    float ag[T_CONST];
    float au[T_CONST];
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint32_t c = lane * 8u; c < cols; c += 256u) {
        const uint4 g8 = *reinterpret_cast<const uint4 *>(wg + c);
        const uint4 u8 = *reinterpret_cast<const uint4 *>(wu + c);
        #pragma unroll
        for (uint32_t t = 0u; t < T_CONST; ++t) {
            const float *xr = in + static_cast<size_t>(t) * cols + c;
            const float4 x0 = *reinterpret_cast<const float4 *>(xr);
            const float4 x1 = *reinterpret_cast<const float4 *>(xr + 4u);
            ag[t] += dot8_bf16_u4_f32(g8, x0, x1);
            au[t] += dot8_bf16_u4_f32(u8, x0, x1);
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) {
        const float sg = warp_sum32(ag[t]);
        const float su = warp_sum32(au[t]);
        if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = (sg / (1.0f + expf(-sg))) * su;
    }
}

/* Fused unclamped BF16 gate+up+SwiGLU GEMV (reads `in` ONCE per warp via uint4!). */
__global__ void k_bf16_swiglu_gemv_f32(float          *out,
                                       const uint16_t *w_gate,
                                       const uint16_t *w_up,
                                       const float    *in,
                                       uint32_t        T,
                                       uint32_t        rows,
                                       uint32_t        cols)
{
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = warp_id % rows;
    const uint32_t t       = warp_id / rows;
    if (t >= T) return;

    const uint16_t *wg = w_gate + static_cast<size_t>(row) * cols;
    const uint16_t *wu = w_up   + static_cast<size_t>(row) * cols;
    const float    *xr = in     + static_cast<size_t>(t) * cols;

    float ag = 0.0f, au = 0.0f;
    if ((cols & 7u) == 0u) {
        for (uint32_t c = lane * 8u; c < cols; c += 256u) {
            const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
            ag += dot8_bf16_u4_f32(*reinterpret_cast<const uint4 *>(wg + c), x0, x1);
            au += dot8_bf16_u4_f32(*reinterpret_cast<const uint4 *>(wu + c), x0, x1);
        }
    } else {
        for (uint32_t c = lane; c < cols; c += 32u) {
            const float xv = xr[c];
            ag += bf16_to_f32(wg[c]) * xv;
            au += bf16_to_f32(wu[c]) * xv;
        }
    }
    ag = warp_sum32(ag);
    au = warp_sum32(au);
    if (lane == 0u) {
        out[static_cast<size_t>(t) * rows + row] = (ag / (1.0f + expf(-ag))) * au;
    }
}

static bool hy41_device_has_gfx11_wmma(void)
{
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        hipDeviceProp_t prop;
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
            strncmp(prop.gcnArchName, "gfx11", 5u) == 0) {
            cached = 1;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

/* Cooperative LDS-tiled 128x64 (K_tile=32, 8 warps = 256 threads) RDNA 3.5 BF16 WMMA:
 *   smA[128][40] = BF16 inputs  (10 KiB, +8 half-word row padding avoids 32-bank conflicts)
 *   smB[64][40]  = BF16 weights ( 5 KiB, +8 half-word row padding avoids 32-bank conflicts)
 *   Each warp computes 32 (M) x 32 (N) = 2x2 WMMA tiles (4x higher weight reuse vs 32x64!). */
#ifdef HY41_HAVE_GFX11_WMMA
static __device__ __forceinline__ hy41_bf16x16_t load_bf16x16_lds(const hy41_bf16_t *p)
{
    hy41_bf16x16_t v;
    const uint4 *src = reinterpret_cast<const uint4 *>(p);
    uint4 *dst = reinterpret_cast<uint4 *>(&v);
    dst[0] = src[0];
    dst[1] = src[1];
    return v;
}

static __device__ __forceinline__ hy41_f16x16_t load_f16x16_lds(const hy41_f16_t *p)
{
    hy41_f16x16_t v;
    const uint4 *src = reinterpret_cast<const uint4 *>(p);
    uint4 *dst = reinterpret_cast<uint4 *>(&v);
    dst[0] = src[0];
    dst[1] = src[1];
    return v;
}
#endif

/* Round each activation once, before it is shared across the N tiles. */
__global__ void k_pack_bf16_rne(uint16_t *dst, const float *src, uint32_t count)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = f32_to_bf16_rne(src[i]);
#else
    (void)dst; (void)src; (void)count;
#endif
}

template <bool Packed = false>
__global__ void k_bf16_wmma_f32(float          *out,
                                const uint16_t *w,
                                const uint16_t *bias,
                                const float    *in,
                                uint32_t        T,
                                uint32_t        rows,
                                uint32_t        cols)
{
#ifdef HY41_HAVE_GFX11_WMMA
    alignas(16) __shared__ hy41_bf16_t smA[128][40];
    alignas(16) __shared__ hy41_bf16_t smB[64][40];

    const uint32_t tile_n = blockIdx.x * 64u;
    const uint32_t tile_m = blockIdx.y * 128u;
    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 1u;   /* 0..3 (4 M-slabs of 32 -> 128 M rows) */
    const uint32_t wx     = wid & 1u;    /* 0..1 (2 N-slabs of 32 -> 64 N cols) */

    /* smA[128][32] = 4096 elems / 256 threads = 16 elems/thread (2 threads/row) */
    const uint32_t a_row = tid >> 1u;         /* 0..127 */
    const uint32_t a_col = (tid & 1u) << 4u;  /* 0, 16 */
    /* smB[64][32] = 2048 elems / 256 threads = 8 elems/thread (4 threads/row = 1 uint4!) */
    const uint32_t b_row = tid >> 2u;         /* 0..63 */
    const uint32_t b_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */

    hy41_f32x8_t acc00 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc01 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc10 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc11 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const uint32_t gm_a = tile_m + a_row;
    const uint32_t gn_b = tile_n + b_row;

    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        if constexpr (Packed) {
            /* Packed calls have whole K and N tiles. Only M needs padding. */
            const uint16_t *packed = reinterpret_cast<const uint16_t *>(in);
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; j += 8u) {
                uint4 v = {};
                if (gm_a < T) {
                    v = *reinterpret_cast<const uint4 *>(packed + static_cast<size_t>(gm_a) * cols + k0 + a_col + j);
                }
                *reinterpret_cast<uint4 *>(&smA[a_row][a_col + j]) = v;
            }
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col]) =
                *reinterpret_cast<const uint4 *>(w + static_cast<size_t>(gn_b) * cols + k0 + b_col);
        } else {
            if (gm_a < T && (k0 + a_col + 15u) < cols) {
                const float *src = in + static_cast<size_t>(gm_a) * cols + k0 + a_col;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const float4 xf = *reinterpret_cast<const float4 *>(src + p * 4u);
                    smA[a_row][a_col + p * 4u + 0u] = f32_to_bf16_t(xf.x);
                    smA[a_row][a_col + p * 4u + 1u] = f32_to_bf16_t(xf.y);
                    smA[a_row][a_col + p * 4u + 2u] = f32_to_bf16_t(xf.z);
                    smA[a_row][a_col + p * 4u + 3u] = f32_to_bf16_t(xf.w);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint32_t c = k0 + a_col + j;
                    smA[a_row][a_col + j] = (gm_a < T && c < cols) ? f32_to_bf16_t(in[static_cast<size_t>(gm_a) * cols + c]) : f32_to_bf16_t(0.0f);
                }
            }

            if (gn_b < rows && (k0 + b_col + 7u) < cols) {
                *reinterpret_cast<uint4 *>(&smB[b_row][b_col]) =
                    *reinterpret_cast<const uint4 *>(w + static_cast<size_t>(gn_b) * cols + k0 + b_col);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t c = k0 + b_col + j;
                    uint16_t wb = (gn_b < rows && c < cols) ? w[static_cast<size_t>(gn_b) * cols + c] : 0u;
                    hy41_bf16_t wv; memcpy(&wv, &wb, 2u);
                    smB[b_row][b_col + j] = wv;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 32u + sub][kk]);
            const hy41_bf16x16_t a1 = load_bf16x16_lds(&smA[wy * 32u + 16u + sub][kk]);
            const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
            const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc11);
        }
        __syncthreads();
    }

    const uint32_t m0_idx  = tile_m + wy * 32u + sub;
    const uint32_t m1_idx  = m0_idx + 16u;
    const uint32_t n0_base = tile_n + wx * 32u;
    const uint32_t n1_base = n0_base + 16u;
    if (m0_idx < T) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < rows) out[static_cast<size_t>(m0_idx) * rows + n0] = acc00[r] + (bias ? bf16_to_f32(bias[n0]) : 0.0f);
            if (n1 < rows) out[static_cast<size_t>(m0_idx) * rows + n1] = acc01[r] + (bias ? bf16_to_f32(bias[n1]) : 0.0f);
        }
    }
    if (m1_idx < T) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < rows) out[static_cast<size_t>(m1_idx) * rows + n0] = acc10[r] + (bias ? bf16_to_f32(bias[n0]) : 0.0f);
            if (n1 < rows) out[static_cast<size_t>(m1_idx) * rows + n1] = acc11[r] + (bias ? bf16_to_f32(bias[n1]) : 0.0f);
        }
    }
#else
    (void)out; (void)w; (void)bias; (void)in; (void)T; (void)rows; (void)cols;
#endif
}

/* ---------------- Block-128x128 FP8 E4M3FN GEMV & WMMA ---------------- */

__global__ void k_fp8_block128_gemv_f32(float          *out,
                                        const uint8_t  *w,
                                        const uint16_t *scale,
                                        const float    *in,
                                        uint32_t        T,
                                        uint32_t        rows,
                                        uint32_t        cols)
{
    /* 2 rows/warp (even/odd pair shares exact same 128-row scale block!) with 128-bit uint4
     * (16 FP8 bytes/lane = 512 cols/iter = 4 block-128s/iter) + branch-free kFp8PosLut! */
    const uint32_t warp_id   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_pairs = (rows + 1u) >> 1u;
    const uint32_t pair      = warp_id % row_pairs;
    const uint32_t t         = warp_id / row_pairs;
    if (t >= T) return;

    const uint32_t row0    = pair << 1u;
    const uint32_t row1    = row0 + 1u;
    const bool     has_r1  = (row1 < rows);
    const uint32_t sc_cols = (cols + 127u) >> 7u;
    const uint32_t sb_row  = row0 >> 7u; /* row0 is even -> row0>>7 == row1>>7 ALWAYS! */
    const uint8_t  *wr0    = w + static_cast<size_t>(row0) * cols;
    const uint8_t  *wr1    = has_r1 ? (wr0 + cols) : wr0;
    const uint16_t *sr     = scale + static_cast<size_t>(sb_row) * sc_cols;
    const float    *xr     = in + static_cast<size_t>(t) * cols;

    float acc0 = 0.0f, acc1 = 0.0f;
    if ((cols & 15u) == 0u) {
        for (uint32_t c0 = 0u; c0 < cols; c0 += 512u) {
            const uint32_t c = c0 + (lane << 4u);
            if (c < cols) {
                const float sc  = bf16_to_f32(sr[c >> 7u]);
                const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
                const float4 x2 = *reinterpret_cast<const float4 *>(xr + c + 8u);
                const float4 x3 = *reinterpret_cast<const float4 *>(xr + c + 12u);
                const uint4  w0 = *reinterpret_cast<const uint4 *>(wr0 + c);
                acc0 += dot16_fp8_u4_f32(w0, x0, x1, x2, x3) * sc;
                if (has_r1) {
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wr1 + c);
                    acc1 += dot16_fp8_u4_f32(w1, x0, x1, x2, x3) * sc;
                }
            }
        }
    } else {
        for (uint32_t blk = 0u; blk < sc_cols; ++blk) {
            const float sc = bf16_to_f32(sr[blk]);
            const uint32_t c = (blk << 7u) + lane * 4u;
            float l0 = 0.0f, l1 = 0.0f;
            for (uint32_t j = 0u; j < 4u && (c + j) < cols; ++j) {
                const float xv = xr[c + j];
                l0 += fp8_e4m3fn_to_f32(wr0[c + j]) * xv;
                if (has_r1) l1 += fp8_e4m3fn_to_f32(wr1[c + j]) * xv;
            }
            acc0 += l0 * sc;
            if (has_r1) acc1 += l1 * sc;
        }
    }
    acc0 = warp_sum32(acc0);
    if (has_r1) acc1 = warp_sum32(acc1);
    if (lane == 0u) {
        out[static_cast<size_t>(t) * rows + row0] = acc0;
        if (has_r1) out[static_cast<size_t>(t) * rows + row1] = acc1;
    }
}

/* Multi-token register-tiled block-128x128 FP8 GEMV (2 <= T <= 8, cols % 16 == 0):
 * templated on T_CONST so acc[T_CONST] stays 100% in VGPRs (ZERO AMDGPU scratch spill!). */
template <uint32_t T_CONST>
__global__ void k_fp8_block128_gemv_mt_f32(float          *out,
                                           const uint8_t  *w,
                                           const uint16_t *scale,
                                           const float    *in,
                                           uint32_t        rows,
                                           uint32_t        cols)
{
    const uint32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    const uint32_t sc_cols = (cols + 127u) >> 7u;
    const uint8_t  *wr     = w + static_cast<size_t>(row) * cols;
    const uint16_t *sr     = scale + static_cast<size_t>(row >> 7u) * sc_cols;

    float acc[T_CONST];
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) acc[t] = 0.0f;

    for (uint32_t c0 = 0u; c0 < cols; c0 += 512u) {
        const uint32_t c = c0 + (lane << 4u);
        if (c < cols) {
            const float sc = bf16_to_f32(sr[c >> 7u]);
            const uint4 w16 = *reinterpret_cast<const uint4 *>(wr + c);
            const float f0  = fp8_e4m3fn_to_f32(static_cast<uint8_t>( w16.x        & 0xFFu));
            const float f1  = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.x >>  8) & 0xFFu));
            const float f2  = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.x >> 16) & 0xFFu));
            const float f3  = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.x >> 24) & 0xFFu));
            const float f4  = fp8_e4m3fn_to_f32(static_cast<uint8_t>( w16.y        & 0xFFu));
            const float f5  = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.y >>  8) & 0xFFu));
            const float f6  = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.y >> 16) & 0xFFu));
            const float f7  = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.y >> 24) & 0xFFu));
            const float f8  = fp8_e4m3fn_to_f32(static_cast<uint8_t>( w16.z        & 0xFFu));
            const float f9  = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.z >>  8) & 0xFFu));
            const float f10 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.z >> 16) & 0xFFu));
            const float f11 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.z >> 24) & 0xFFu));
            const float f12 = fp8_e4m3fn_to_f32(static_cast<uint8_t>( w16.w        & 0xFFu));
            const float f13 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.w >>  8) & 0xFFu));
            const float f14 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.w >> 16) & 0xFFu));
            const float f15 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w16.w >> 24) & 0xFFu));
            #pragma unroll
            for (uint32_t t = 0u; t < T_CONST; ++t) {
                const float *xr = in + static_cast<size_t>(t) * cols + c;
                const float4 x0 = *reinterpret_cast<const float4 *>(xr);
                const float4 x1 = *reinterpret_cast<const float4 *>(xr + 4u);
                const float4 x2 = *reinterpret_cast<const float4 *>(xr + 8u);
                const float4 x3 = *reinterpret_cast<const float4 *>(xr + 12u);
                /* Match single-token dot16_fp8_u4_f32 (4 x dot4 + non-FMA scale add) bit-for-bit! */
                float d0 = f0  * x0.x; d0 = fmaf(f1,  x0.y, d0); d0 = fmaf(f2,  x0.z, d0); d0 = fmaf(f3,  x0.w, d0);
                float d1 = f4  * x1.x; d1 = fmaf(f5,  x1.y, d1); d1 = fmaf(f6,  x1.z, d1); d1 = fmaf(f7,  x1.w, d1);
                float d2 = f8  * x2.x; d2 = fmaf(f9,  x2.y, d2); d2 = fmaf(f10, x2.z, d2); d2 = fmaf(f11, x2.w, d2);
                float d3 = f12 * x3.x; d3 = fmaf(f13, x3.y, d3); d3 = fmaf(f14, x3.z, d3); d3 = fmaf(f15, x3.w, d3);
                acc[t] += ((d0 + d1) + d2 + d3) * sc;
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) {
        const float sum = warp_sum32(acc[t]);
        if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = sum;
    }
}

/* 128x64 (K_tile=32, 8 warps = 256 threads, 12 KiB LDS) RDNA 3.5 FP8 block-128x128 WMMA:
 *   - 4x M-reuse of every unpacked FP8 weight tile vs 32x64 (4x less FP8 DRAM traffic!)
 *   - 256 threads cooperate on 64x32 smB -> only 8 FP8 bytes unpacked per thread! */
/* LDS-LUT 128x128 (K_tile=32, 8 warps = 256 threads, 17 KiB LDS) FP8 E4M3FN Block-128 WMMA:
 *   - 256-entry LDS fp8_lut[256] (1 KiB) replaces 15-op software bit decode with 1 LDS lookup!
 *   - 128x128 tile (2x4 WMMA/warp) halves global `in` traffic vs 128x64 and uses 128-bit uint4 FP8 loads.
 *   - Hoisted group-128 scale reload (every 4 K-steps).
 *   - Optional FUSE_SIGMOID_MUL epilogue: out[i] = out[i] * sigmoid(acc), eliminating intermediate gate DRAM! */
template <bool FUSE_SIGMOID_MUL>
__global__ void k_fp8_block128_wmma_f32(float          *out,
                                        const uint8_t  *w,
                                        const uint16_t *scale,
                                        const float    *in,
                                        uint32_t        T,
                                        uint32_t        rows,
                                        uint32_t        cols)
{
#ifdef HY41_HAVE_GFX11_WMMA
    __shared__ float                   fp8_lut[256];
    alignas(16) __shared__ hy41_bf16_t smA[128][40];
    alignas(16) __shared__ hy41_bf16_t smB[128][40];

    const uint32_t tile_n  = blockIdx.x * 128u;
    const uint32_t tile_m  = blockIdx.y * 128u;
    const uint32_t tid     = threadIdx.x; /* 0..255 */
    const uint32_t wid     = tid >> 5u;   /* 0..7 */
    const uint32_t lane    = tid & 31u;
    const uint32_t sub     = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wy      = wid >> 1u;   /* 0..3 (4 M-slabs of 32 -> 128 M rows) */
    const uint32_t wx      = wid & 1u;    /* 0..1 (2 N-slabs of 64 -> 128 N cols) */
    const uint32_t sc_cols = (cols + 127u) >> 7u;

    fp8_lut[tid] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(tid));
    __syncthreads();

    /* Both smA[128][32] and smB[128][32] = 4096 elems / 256 threads = 16 elems/thread (2 threads/row) */
    const uint32_t a_row = tid >> 1u;         /* 0..127 */
    const uint32_t a_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t b_row = a_row;
    const uint32_t b_col = a_col;
    const uint32_t gm_a  = tile_m + a_row;
    const uint32_t gn_b  = tile_n + b_row;
    const uint32_t sb_r  = gn_b >> 7u;

    /* Each warp computes 32 (M) x 64 (N) = 2x4 WMMA tiles (64 float accumulators). */
    hy41_f32x8_t acc00 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc01 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc02 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc03 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc10 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc11 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc12 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc13 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc = 0.0f;
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        if ((k0 & 127u) == 0u) {
            sc = (gn_b < rows) ? bf16_to_f32(scale[static_cast<size_t>(sb_r) * sc_cols + (k0 >> 7u)]) : 0.0f;
        }
        if (gm_a < T && (k0 + a_col + 15u) < cols) {
            const float *src = in + static_cast<size_t>(gm_a) * cols + k0 + a_col;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const float4 xf = *reinterpret_cast<const float4 *>(src + p * 4u);
                smA[a_row][a_col + p * 4u + 0u] = f32_to_bf16_t(xf.x);
                smA[a_row][a_col + p * 4u + 1u] = f32_to_bf16_t(xf.y);
                smA[a_row][a_col + p * 4u + 2u] = f32_to_bf16_t(xf.z);
                smA[a_row][a_col + p * 4u + 3u] = f32_to_bf16_t(xf.w);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t c = k0 + a_col + j;
                smA[a_row][a_col + j] = (gm_a < T && c < cols) ? f32_to_bf16_t(in[static_cast<size_t>(gm_a) * cols + c]) : f32_to_bf16_t(0.0f);
            }
        }

        if (gn_b < rows && (k0 + b_col + 15u) < cols) {
            const uint4 w16 = *reinterpret_cast<const uint4 *>(w + static_cast<size_t>(gn_b) * cols + k0 + b_col);
            const uint32_t words[4] = { w16.x, w16.y, w16.z, w16.w };
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t u = words[p];
                smB[b_row][b_col + p * 4u + 0u] = f32_to_bf16_t(fp8_lut[u & 0xFFu] * sc);
                smB[b_row][b_col + p * 4u + 1u] = f32_to_bf16_t(fp8_lut[(u >>  8u) & 0xFFu] * sc);
                smB[b_row][b_col + p * 4u + 2u] = f32_to_bf16_t(fp8_lut[(u >> 16u) & 0xFFu] * sc);
                smB[b_row][b_col + p * 4u + 3u] = f32_to_bf16_t(fp8_lut[(u >> 24u) & 0xFFu] * sc);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t c = k0 + b_col + j;
                const float v = (gn_b < rows && c < cols) ? (fp8_lut[w[static_cast<size_t>(gn_b) * cols + c]] * sc) : 0.0f;
                smB[b_row][b_col + j] = f32_to_bf16_t(v);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 32u + sub][kk]);
            const hy41_bf16x16_t a1 = load_bf16x16_lds(&smA[wy * 32u + 16u + sub][kk]);
            const uint32_t nb = wx * 64u + sub;
            const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[nb +  0u][kk]);
            const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc11);
            const hy41_bf16x16_t b2 = load_bf16x16_lds(&smB[nb + 32u][kk]);
            const hy41_bf16x16_t b3 = load_bf16x16_lds(&smB[nb + 48u][kk]);
            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, a0, acc02);
            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, a0, acc03);
            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, a1, acc12);
            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, a1, acc13);
        }
        __syncthreads();
    }

    const uint32_t m0_idx  = tile_m + wy * 32u + sub;
    const uint32_t m1_idx  = m0_idx + 16u;
    const uint32_t n0_base = tile_n + wx * 64u;
    auto write_elem = [&](uint32_t m_idx, uint32_t n_idx, float v) {
        if (n_idx < rows) {
            const size_t pos = static_cast<size_t>(m_idx) * rows + n_idx;
            if constexpr (FUSE_SIGMOID_MUL) {
                out[pos] *= fast_sigmoid(v);
            } else {
                out[pos] = v;
            }
        }
    };
    if (m0_idx < T) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t off = r * 2u + half_w;
            write_elem(m0_idx, n0_base +  0u + off, acc00[r]);
            write_elem(m0_idx, n0_base + 16u + off, acc01[r]);
            write_elem(m0_idx, n0_base + 32u + off, acc02[r]);
            write_elem(m0_idx, n0_base + 48u + off, acc03[r]);
        }
    }
    if (m1_idx < T) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t off = r * 2u + half_w;
            write_elem(m1_idx, n0_base +  0u + off, acc10[r]);
            write_elem(m1_idx, n0_base + 16u + off, acc11[r]);
            write_elem(m1_idx, n0_base + 32u + off, acc12[r]);
            write_elem(m1_idx, n0_base + 48u + off, acc13[r]);
        }
    }
#else
    (void)out; (void)w; (void)scale; (void)in; (void)T; (void)rows; (void)cols;
#endif
}

/* ---------------- Compressed-Tensors Symmetric Group-128 INT4 GEMV & WMMA ---------------- */

static __device__ __forceinline__ float dot8_int4_word_f32(uint32_t word, const float *x8)
{
    const float4 xlo = *reinterpret_cast<const float4 *>(x8);
    const float4 xhi = *reinterpret_cast<const float4 *>(x8 + 4);
    float s = static_cast<float>(static_cast<int>((word >>  0u) & 0xFu) - 8) * xlo.x;
    s = fmaf(static_cast<float>(static_cast<int>((word >>  4u) & 0xFu) - 8), xlo.y, s);
    s = fmaf(static_cast<float>(static_cast<int>((word >>  8u) & 0xFu) - 8), xlo.z, s);
    s = fmaf(static_cast<float>(static_cast<int>((word >> 12u) & 0xFu) - 8), xlo.w, s);
    s = fmaf(static_cast<float>(static_cast<int>((word >> 16u) & 0xFu) - 8), xhi.x, s);
    s = fmaf(static_cast<float>(static_cast<int>((word >> 20u) & 0xFu) - 8), xhi.y, s);
    s = fmaf(static_cast<float>(static_cast<int>((word >> 24u) & 0xFu) - 8), xhi.z, s);
    s = fmaf(static_cast<float>(static_cast<int>((word >> 28u) & 0xFu) - 8), xhi.w, s);
    return s;
}

static __device__ __forceinline__ float dot32_int4_u4_f32(uint4 w4, const float *x32)
{
    return dot8_int4_word_f32(w4.x, x32)       + dot8_int4_word_f32(w4.y, x32 + 8u) +
           dot8_int4_word_f32(w4.z, x32 + 16u) + dot8_int4_word_f32(w4.w, x32 + 24u);
}

/* 2-rows/warp 16-lanes/row kernel for cols == 128 (100% lane utilization for DFly lc_out_proj!). */
__global__ void k_int4_g128_gemv_c128_f32(float          *out,
                                          const uint32_t *w_packed,
                                          const uint16_t *w_scale,
                                          const float    *in,
                                          uint32_t        T,
                                          uint32_t        rows)
{
    const uint32_t half_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t sub     = threadIdx.x & 15u;
    const uint32_t row     = half_id % rows;
    const uint32_t t       = half_id / rows;
    if (t >= T) return;

    const uint32_t word = w_packed[static_cast<size_t>(row) * 16u + sub];
    const float sc = bf16_to_f32(w_scale[row]);
    float acc = dot8_int4_word_f32(word, in + static_cast<size_t>(t) * 128u + (sub << 3u));
    for (int d = 8; d > 0; d >>= 1) acc += __shfl_xor(acc, d, 16);
    if (sub == 0u) {
        out[static_cast<size_t>(t) * rows + row] = acc * sc;
    }
}

/* 128-bit uint4 (32 nibbles/lane = 1,024 cols/iter) 2-rows/warp INT4 g128 GEMV (cols >= 256, % 128 == 0). */
__global__ void k_int4_g128_gemv_f32(float          *out,
                                     const uint32_t *w_packed,
                                     const uint16_t *w_scale,
                                     const float    *in,
                                     uint32_t        T,
                                     uint32_t        rows,
                                     uint32_t        cols)
{
    const uint32_t warp_id   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_pairs = (rows + 1u) >> 1u;
    const uint32_t pair      = warp_id % row_pairs;
    const uint32_t t         = warp_id / row_pairs;
    if (t >= T) return;

    const uint32_t row0   = pair << 1u;
    const uint32_t row1   = row0 + 1u;
    const bool     has_r1 = (row1 < rows);
    const uint32_t u4_cols = cols >> 5u; /* 1 uint4 = 4 words = 32 nibbles */
    const uint32_t s_cols  = cols >> 7u; /* 4 uint4s = 128 nibbles per scale */

    const uint4    *wp0 = reinterpret_cast<const uint4 *>(w_packed) + static_cast<size_t>(row0) * u4_cols;
    const uint4    *wp1 = has_r1 ? (wp0 + u4_cols) : wp0;
    const uint16_t *ws0 = w_scale + static_cast<size_t>(row0) * s_cols;
    const uint16_t *ws1 = has_r1 ? (ws0 + s_cols) : ws0;
    const float    *xr  = in + static_cast<size_t>(t) * cols;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t u = lane; u < u4_cols; u += 32u) {
        const uint32_t gidx = u >> 2u;
        const float *x32 = xr + (u << 5u);
        acc0 += dot32_int4_u4_f32(wp0[u], x32) * bf16_to_f32(ws0[gidx]);
        if (has_r1) {
            acc1 += dot32_int4_u4_f32(wp1[u], x32) * bf16_to_f32(ws1[gidx]);
        }
    }
    acc0 = warp_sum32(acc0);
    if (has_r1) acc1 = warp_sum32(acc1);
    if (lane == 0u) {
        out[static_cast<size_t>(t) * rows + row0] = acc0;
        if (has_r1) out[static_cast<size_t>(t) * rows + row1] = acc1;
    }
}

__global__ void k_int4_g128_wmma_f32(float          *out,
                                     const uint32_t *w_packed,
                                     const uint16_t *w_scale,
                                     const float    *in,
                                     uint32_t        T,
                                     uint32_t        rows,
                                     uint32_t        cols)
{
#ifdef HY41_HAVE_GFX11_WMMA
    __shared__ hy41_bf16_t smA[32][32];
    __shared__ hy41_bf16_t smB[64][32];

    const uint32_t tile_n = blockIdx.x * 64u;
    const uint32_t tile_m = blockIdx.y * 32u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 1u;
    const uint32_t wx     = wid & 1u;
    const uint32_t p_cols = cols >> 3u;
    const uint32_t s_cols = cols >> 7u;

    const uint32_t a_row = tid >> 2u;
    const uint32_t a_col = (tid & 3u) << 3u;
    const uint32_t b_row = tid >> 1u;
    const uint32_t b_col = (tid & 1u) << 4u;
    const uint32_t gm_a  = tile_m + a_row;
    const uint32_t gn_b  = tile_n + b_row;

    hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        if (gm_a < T) {
            const float4 x0 = *reinterpret_cast<const float4 *>(in + static_cast<size_t>(gm_a) * cols + k0 + a_col);
            const float4 x1 = *reinterpret_cast<const float4 *>(in + static_cast<size_t>(gm_a) * cols + k0 + a_col + 4u);
            smA[a_row][a_col + 0u] = f32_to_bf16_t(x0.x);
            smA[a_row][a_col + 1u] = f32_to_bf16_t(x0.y);
            smA[a_row][a_col + 2u] = f32_to_bf16_t(x0.z);
            smA[a_row][a_col + 3u] = f32_to_bf16_t(x0.w);
            smA[a_row][a_col + 4u] = f32_to_bf16_t(x1.x);
            smA[a_row][a_col + 5u] = f32_to_bf16_t(x1.y);
            smA[a_row][a_col + 6u] = f32_to_bf16_t(x1.z);
            smA[a_row][a_col + 7u] = f32_to_bf16_t(x1.w);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) smA[a_row][a_col + j] = f32_to_bf16_t(0.0f);
        }

        if (gn_b < rows) {
            const float sc = bf16_to_f32(w_scale[static_cast<size_t>(gn_b) * s_cols + (k0 >> 7u)]);
            const uint2 w2 = *reinterpret_cast<const uint2 *>(w_packed + static_cast<size_t>(gn_b) * p_cols + ((k0 + b_col) >> 3u));
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                smB[b_row][b_col + j]      = f32_to_bf16_t(static_cast<float>(static_cast<int>((w2.x >> (4u * j)) & 0xFu) - 8) * sc);
                smB[b_row][b_col + 8u + j] = f32_to_bf16_t(static_cast<float>(static_cast<int>((w2.y >> (4u * j)) & 0xFu) - 8) * sc);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) smB[b_row][b_col + j] = f32_to_bf16_t(0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
            const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
            const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
        }
        __syncthreads();
    }

    const uint32_t m_idx = tile_m + wy * 16u + sub;
    if (m_idx < T) {
        const uint32_t n0_base = tile_n + wx * 32u;
        const uint32_t n1_base = n0_base + 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < rows) out[static_cast<size_t>(m_idx) * rows + n0] = acc0[r];
            if (n1 < rows) out[static_cast<size_t>(m_idx) * rows + n1] = acc1[r];
        }
    }
#else
    (void)out; (void)w_packed; (void)w_scale; (void)in; (void)T; (void)rows; (void)cols;
#endif
}

/* ---------------- 4-Stream Identity Hyper-Connections (iHC) ---------------- */

__global__ void k_ihc_init_embed_f32(float          *inpL,
                                     const uint16_t *embed_bf16,
                                     const uint32_t *token_ids,
                                     uint32_t        T,
                                     uint32_t        H)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const uint32_t tid = token_ids[t];
    const float v = bf16_to_f32(embed_bf16[static_cast<size_t>(tid) * H + d]);
    float *base = inpL + static_cast<size_t>(t) * (4u * H);
    base[0u * H + d] = v;
    base[1u * H + d] = v;
    base[2u * H + d] = v;
    base[3u * H + d] = v;
}

/* Multi-block float4 iHC pre (part 1): 9 blocks/token compute hc_fn[0..7]@x & inv_flat in parallel across CUs!
 * Stores temporary 9 floats into cur_TxH[t*H + 0..8] (ZERO extra scratch allocation!). */
__global__ void k_ihc_pre_dot_f32(float       *cur_TxH,
                                  const float *inpL_Tx4xH,
                                  const float *hc_fn,
                                  uint32_t     T,
                                  uint32_t     H,
                                  float        rms_eps)
{
    const uint32_t r = blockIdx.x; /* 0..7 = hc_fn rows, 8 = RMS inv_flat */
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t flat4 = H; /* (4 * H) / 4 */
    const float4 *x4 = reinterpret_cast<const float4 *>(inpL_Tx4xH + static_cast<size_t>(t) * (4u * H));
    float acc = 0.0f;
    if (r < 8u) {
        const float4 *f4 = reinterpret_cast<const float4 *>(hc_fn + static_cast<size_t>(r) * (4u * H));
        for (uint32_t i = threadIdx.x; i < flat4; i += blockDim.x) {
            const float4 a = f4[i];
            const float4 b = x4[i];
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < flat4; i += blockDim.x) {
            const float4 b = x4[i];
            acc = fmaf(b.x, b.x, acc);
            acc = fmaf(b.y, b.y, acc);
            acc = fmaf(b.z, b.z, acc);
            acc = fmaf(b.w, b.w, acc);
        }
    }
    acc = warp_sum32(acc);
    __shared__ float s_red[8];
    const uint32_t wid = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0u) {
            cur_TxH[static_cast<size_t>(t) * H + r] =
                (r < 8u) ? tot : rsqrtf(tot / static_cast<float>(4u * H) + rms_eps);
        }
    }
}

/* Multi-block float4 iHC pre (part 2): computes pre/post gates and vectorized pre-reduce + optional RMSNorm. */
__global__ void k_ihc_pre_reduce_f32(float          *cur_TxH,
                                     float          *post_Tx4,
                                     const float    *inpL_Tx4xH,
                                     const float    *hc_scale,
                                     const float    *hc_base,
                                     const uint16_t *layer_norm,
                                     uint32_t        T,
                                     uint32_t        H,
                                     float           rms_eps,
                                     float           hc_magnitude,
                                     float           hc_eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;

    float *cur = cur_TxH + static_cast<size_t>(t) * H;
    __shared__ float s_pre[4];
    __shared__ float s_red[8];

    if (tid < 4u) {
        const float inv_flat = cur[8];
        const float sc_pre   = hc_scale[0];
        const float sc_post  = hc_scale[1];
        const float pre_v    = fast_sigmoid((cur[tid] * inv_flat) * sc_pre + hc_base[tid]) + hc_eps;
        const float post_v   = hc_magnitude * fast_sigmoid((cur[4u + tid] * inv_flat) * sc_post + hc_base[4u + tid]) + hc_eps;
        s_pre[tid] = pre_v;
        post_Tx4[static_cast<size_t>(t) * 4u + tid] = post_v;
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const uint32_t H4 = H >> 2u;
    const float4 *x0 = reinterpret_cast<const float4 *>(inpL_Tx4xH + static_cast<size_t>(t) * (4u * H));
    const float4 *x1 = x0 + H4;
    const float4 *x2 = x1 + H4;
    const float4 *x3 = x2 + H4;
    float4 *c4 = reinterpret_cast<float4 *>(cur);

    float cur_ss = 0.0f;
    for (uint32_t i = tid; i < H4; i += blockDim.x) {
        const float4 a0 = x0[i], a1 = x1[i], a2 = x2[i], a3 = x3[i];
        float4 v;
        v.x = p0 * a0.x + p1 * a1.x + p2 * a2.x + p3 * a3.x;
        v.y = p0 * a0.y + p1 * a1.y + p2 * a2.y + p3 * a3.y;
        v.z = p0 * a0.z + p1 * a1.z + p2 * a2.z + p3 * a3.z;
        v.w = p0 * a0.w + p1 * a1.w + p2 * a2.w + p3 * a3.w;
        c4[i] = v;
        if (layer_norm) {
            cur_ss = fmaf(v.x, v.x, cur_ss);
            cur_ss = fmaf(v.y, v.y, cur_ss);
            cur_ss = fmaf(v.z, v.z, cur_ss);
            cur_ss = fmaf(v.w, v.w, cur_ss);
        }
    }
    if (layer_norm) {
        cur_ss = warp_sum32(cur_ss);
        if (lane == 0u) s_red[wid] = cur_ss;
        __syncthreads();
        if (wid == 0u) {
            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
            tot = warp_sum32(tot);
            if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(H) + rms_eps);
        }
        __syncthreads();
        const float inv_c = s_red[0];
        const uint2 *ln4 = reinterpret_cast<const uint2 *>(layer_norm);
        for (uint32_t i = tid; i < H4; i += blockDim.x) {
            float4 v = c4[i];
            const uint2 w = ln4[i];
            v.x *= inv_c * bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            v.y *= inv_c * bf16_to_f32(static_cast<uint16_t>(w.x >> 16u));
            v.z *= inv_c * bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            v.w *= inv_c * bf16_to_f32(static_cast<uint16_t>(w.y >> 16u));
            c4[i] = v;
        }
    }
}

/* Single-pass fallback per-token iHC pre kernel (arbitrary H). */
__global__ void k_ihc_pre_f32(float          *cur_TxH,
                              float          *post_Tx4,
                              const float    *inpL_Tx4xH,
                              const float    *hc_fn,
                              const float    *hc_scale,
                              const float    *hc_base,
                              const uint16_t *layer_norm,
                              uint32_t        T,
                              uint32_t        H,
                              float           rms_eps,
                              float           hc_magnitude,
                              float           hc_eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t flat_dim = 4u * H;
    const float *x = inpL_Tx4xH + static_cast<size_t>(t) * flat_dim;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float s_red[8];
    __shared__ float s_mix[8];
    __shared__ float s_pre[4];

    /* 1. Compute flat RMS inverse scale over 4*H elements. */
    float ss = 0.0f;
    for (uint32_t i = tid; i < flat_dim; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
    ss = warp_sum32(ss);
    if (lane == 0u) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(flat_dim) + rms_eps);
    }
    __syncthreads();
    const float inv_flat = s_red[0];

    /* 2. 8 warps compute the 8 rows of hc_fn[8, 4*H] @ (x * inv_flat) in parallel! */
    if (wid < 8u) {
        const float *fn_row = hc_fn + static_cast<size_t>(wid) * flat_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < flat_dim; i += 32u) {
            dot += fn_row[i] * (x[i] * inv_flat);
        }
        dot = warp_sum32(dot);
        if (lane == 0u) s_mix[wid] = dot;
    }
    __syncthreads();

    /* 3. Compute pre[0..3] and post[0..3]. */
    if (tid < 4u) {
        const float sc_pre  = hc_scale[0];
        const float sc_post = hc_scale[1];
        const float pre_v   = fast_sigmoid(s_mix[tid] * sc_pre + hc_base[tid]) + hc_eps;
        const float post_v  = hc_magnitude * fast_sigmoid(s_mix[4u + tid] * sc_post + hc_base[4u + tid]) + hc_eps;
        s_pre[tid] = pre_v;
        post_Tx4[static_cast<size_t>(t) * 4u + tid] = post_v;
    }
    __syncthreads();

    /* 4. Pre-reduce streams -> cur[t, d] (+ optional RMSNorm). */
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float *cur = cur_TxH + static_cast<size_t>(t) * H;
    float cur_ss = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        const float v = p0 * x[0u * H + d] + p1 * x[1u * H + d] +
                        p2 * x[2u * H + d] + p3 * x[3u * H + d];
        cur[d] = v;
        if (layer_norm) cur_ss += v * v;
    }
    if (layer_norm) {
        cur_ss = warp_sum32(cur_ss);
        if (lane == 0u) s_red[wid] = cur_ss;
        __syncthreads();
        if (wid == 0u) {
            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
            tot = warp_sum32(tot);
            if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(H) + rms_eps);
        }
        __syncthreads();
        const float inv_c = s_red[0];
        for (uint32_t d = tid; d < H; d += blockDim.x) {
            cur[d] = cur[d] * inv_c * bf16_to_f32(layer_norm[d]);
        }
    }
}

__global__ void k_ihc_post_f32(float       *dst,
                               const float *res,
                               const float *bout,
                               const float *post,
                               uint32_t     T,
                               uint32_t     H)
{
    const uint32_t t = blockIdx.y;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float *pt = post + static_cast<size_t>(t) * 4u;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    if ((H & 3u) == 0u) {
        const uint32_t H4 = H >> 2u;
        if (idx >= H4) return;
        const float4 bv = reinterpret_cast<const float4 *>(bout + static_cast<size_t>(t) * H)[idx];
        const float4 *rt = reinterpret_cast<const float4 *>(res + static_cast<size_t>(t) * (4u * H));
        float4       *dt = reinterpret_cast<float4 *>(dst + static_cast<size_t>(t) * (4u * H));
        auto add4 = [](float4 a, float p, float4 b) -> float4 {
            return make_float4(fmaf(p, b.x, a.x), fmaf(p, b.y, a.y), fmaf(p, b.z, a.z), fmaf(p, b.w, a.w));
        };
        dt[0u * H4 + idx] = add4(rt[0u * H4 + idx], p0, bv);
        dt[1u * H4 + idx] = add4(rt[1u * H4 + idx], p1, bv);
        dt[2u * H4 + idx] = add4(rt[2u * H4 + idx], p2, bv);
        dt[3u * H4 + idx] = add4(rt[3u * H4 + idx], p3, bv);
        return;
    }
    if (idx >= H) return;
    const float bv = bout[static_cast<size_t>(t) * H + idx];
    const float *rt = res  + static_cast<size_t>(t) * (4u * H);
    float       *dt = dst  + static_cast<size_t>(t) * (4u * H);
    dt[0u * H + idx] = rt[0u * H + idx] + p0 * bv;
    dt[1u * H + idx] = rt[1u * H + idx] + p1 * bv;
    dt[2u * H + idx] = rt[2u * H + idx] + p2 * bv;
    dt[3u * H + idx] = rt[3u * H + idx] + p3 * bv;
}

__global__ void k_ihc_head_f32(float          *out_TxH,
                               const float    *inpL_Tx4xH,
                               const float    *hc_head_fn,
                               const float    *hc_head_scale,
                               const float    *hc_head_base,
                               const uint16_t *final_norm,
                               uint32_t        T,
                               uint32_t        H,
                               float           rms_eps,
                               float           hc_eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t flat_dim = 4u * H;
    const float *x = inpL_Tx4xH + static_cast<size_t>(t) * flat_dim;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float s_red[8];
    __shared__ float s_pre[4];

    float ss = 0.0f;
    for (uint32_t i = tid; i < flat_dim; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
    ss = warp_sum32(ss);
    if (lane == 0u) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(flat_dim) + rms_eps);
    }
    __syncthreads();
    const float inv_flat = s_red[0];

    if (wid < 4u) {
        const float *fn_row = hc_head_fn + static_cast<size_t>(wid) * flat_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < flat_dim; i += 32u) {
            dot += fn_row[i] * (x[i] * inv_flat);
        }
        dot = warp_sum32(dot);
        if (lane == 0u) {
            const float sc = hc_head_scale[0];
            s_pre[wid] = fast_sigmoid(dot * sc + hc_head_base[wid]) + hc_eps;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float *out = out_TxH + static_cast<size_t>(t) * H;
    float out_ss = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        const float v = p0 * x[0u * H + d] + p1 * x[1u * H + d] +
                        p2 * x[2u * H + d] + p3 * x[3u * H + d];
        out[d] = v;
        if (final_norm) out_ss += v * v;
    }
    if (final_norm) {
        out_ss = warp_sum32(out_ss);
        if (lane == 0u) s_red[wid] = out_ss;
        __syncthreads();
        if (wid == 0u) {
            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
            tot = warp_sum32(tot);
            if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(H) + rms_eps);
        }
        __syncthreads();
        const float inv_o = s_red[0];
        for (uint32_t d = tid; d < H; d += blockDim.x) {
            out[d] = out[d] * inv_o * bf16_to_f32(final_norm[d]);
        }
    }
}

/* ---------------- Engram Lookup RMSNorm & Gated Combine ---------------- */

__global__ void k_engram_lookup_norm_f32(float          *out,
                                         const void     *raw_rows,
                                         const uint8_t  *valid,
                                         const uint16_t *lookup_gamma,
                                         uint32_t        T,
                                         bool            is_q8_0,
                                         float           rms_eps)
{
    /* 1 warp per (t, head) row of 96 floats (3 x 32). */
    const uint32_t row_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    if (row_id >= T * HY41_ENGRAM_COLS_PER_LAYER) return;

    const uint32_t head = row_id % HY41_ENGRAM_COLS_PER_LAYER;
    float *dst = out + static_cast<size_t>(row_id) * HY41_ENGRAM_HEAD_DIM;

    if (!valid[row_id]) {
        dst[lane]       = 0.0f;
        dst[lane + 32u] = 0.0f;
        dst[lane + 64u] = 0.0f;
        return;
    }

    float v0, v1, v2;
    if (!is_q8_0) {
        const uint16_t *src = reinterpret_cast<const uint16_t *>(raw_rows) +
                              static_cast<size_t>(row_id) * HY41_ENGRAM_HEAD_DIM;
        v0 = bf16_to_f32(src[lane]);
        v1 = bf16_to_f32(src[lane + 32u]);
        v2 = bf16_to_f32(src[lane + 64u]);
    } else {
        const uint8_t *blk = reinterpret_cast<const uint8_t *>(raw_rows) +
                             static_cast<size_t>(row_id) * HY41_ENGRAM_Q8_0_ROW_BYTES;
        uint16_t d0_b, d1_b, d2_b;
        memcpy(&d0_b, blk + 0u,  2u);
        memcpy(&d1_b, blk + 34u, 2u);
        memcpy(&d2_b, blk + 68u, 2u);
        v0 = f16_bits_to_f32(d0_b) * static_cast<float>(static_cast<int8_t>(blk[2u  + lane]));
        v1 = f16_bits_to_f32(d1_b) * static_cast<float>(static_cast<int8_t>(blk[36u + lane]));
        v2 = f16_bits_to_f32(d2_b) * static_cast<float>(static_cast<int8_t>(blk[70u + lane]));
    }

    const float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2);
    const float inv = rsqrtf(ss / static_cast<float>(HY41_ENGRAM_HEAD_DIM) + rms_eps);
    const uint16_t *g = lookup_gamma + static_cast<size_t>(head) * HY41_ENGRAM_HEAD_DIM;
    dst[lane]       = v0 * inv * bf16_to_f32(g[lane]);
    dst[lane + 32u] = v1 * inv * bf16_to_f32(g[lane + 32u]);
    dst[lane + 64u] = v2 * inv * bf16_to_f32(g[lane + 64u]);
}

__global__ void k_engram_combine_inplace_f32(float          *inpL,
                                             const float    *kv,
                                             const uint8_t  *token_valid,
                                             const uint16_t *norm_key,
                                             const uint16_t *norm_query,
                                             const uint16_t *pre_gamma,
                                             const uint16_t *per_hc_scales,
                                             uint32_t        T,
                                             uint32_t        H,
                                             float           kq_rms_eps,
                                             float           val_rms_eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    if (token_valid && !token_valid[t]) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    float *x_tok = inpL + static_cast<size_t>(t) * (4u * H);
    const float *kv_tok = kv + static_cast<size_t>(t) * (5u * H);
    const float *val_tok = kv_tok + 4u * H;

    __shared__ float s_red[8];
    __shared__ float s_val_inv;
    __shared__ float s_gate[4];

    /* 1. Value RMS inverse over H elements. */
    float vss = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        const float v = val_tok[d];
        vss += v * v;
    }
    vss = warp_sum32(vss);
    if (lane == 0u) s_red[wid] = vss;
    __syncthreads();
    if (wid == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0u) s_val_inv = rsqrtf(tot / static_cast<float>(H) + val_rms_eps);
    }

    /* 2. Warps 0..3 compute the 4 HC stream gates in parallel! */
    if (wid < 4u) {
        const float *xh = x_tok + static_cast<size_t>(wid) * H;
        const float *kh = kv_tok + static_cast<size_t>(wid) * H;
        const uint16_t *nkh = norm_key + static_cast<size_t>(wid) * H;
        const uint16_t *nqh = norm_query + static_cast<size_t>(wid) * H;

        float xss = 0.0f, kss = 0.0f, raw_dot = 0.0f;
        for (uint32_t d = lane; d < H; d += 32u) {
            const float xv = xh[d];
            const float kvv = kh[d];
            xss += xv * xv;
            kss += kvv * kvv;
            raw_dot += xv * kvv * bf16_to_f32(nqh[d]) * bf16_to_f32(nkh[d]);
        }
        xss = warp_sum32(xss);
        kss = warp_sum32(kss);
        raw_dot = warp_sum32(raw_dot);
        if (lane == 0u) {
            const float inv_x = rsqrtf(xss / static_cast<float>(H) + kq_rms_eps);
            const float inv_k = rsqrtf(kss / static_cast<float>(H) + kq_rms_eps);
            const float dot   = raw_dot * inv_x * inv_k * rsqrtf(static_cast<float>(H));
            const float mag   = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float sg    = copysignf(mag, dot);
            s_gate[wid]       = fast_sigmoid(sg);
        }
    }
    __syncthreads();

    /* 3. Update all 4 streams in-place. */
    const float inv_v = s_val_inv;
    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        const float sig = val_tok[d] * inv_v * bf16_to_f32(pre_gamma[d]);
        x_tok[0u * H + d] += sig * (g0 + bf16_to_f32(per_hc_scales[0u * H + d]));
        x_tok[1u * H + d] += sig * (g1 + bf16_to_f32(per_hc_scales[1u * H + d]));
        x_tok[2u * H + d] += sig * (g2 + bf16_to_f32(per_hc_scales[2u * H + d]));
        x_tok[3u * H + d] += sig * (g3 + bf16_to_f32(per_hc_scales[3u * H + d]));
    }
}

/* ---------------- Interleaved RoPE / MRoPE [12, 10, 10] ---------------- */

static __device__ __forceinline__ int32_t mrope_pick_pos(uint32_t       pair_k,
                                                         uint32_t       t,
                                                         const int32_t *pos_1d,
                                                         const int32_t *pos_xyz,
                                                         int32_t        pos0)
{
    if (pos_xyz) {
        /* Interleaved MRoPE sections [12, 10, 10] over 32 pairs:
         * H occupies 1, 4, 7, ..., 28 (10 pairs: k%3 == 1 && k < 30)
         * W occupies 2, 5, 8, ..., 29 (10 pairs: k%3 == 2 && k < 30)
         * T occupies 0, 3, ..., 27 plus 30, 31 (12 pairs). */
        uint32_t axis = 0u;
        if (pair_k < 30u) {
            const uint32_t mod3 = pair_k % 3u;
            if (mod3 == 1u) axis = 1u;
            else if (mod3 == 2u) axis = 2u;
        }
        return pos_xyz[static_cast<size_t>(t) * 3u + axis];
    }
    return pos_1d ? pos_1d[t] : (pos0 + static_cast<int32_t>(t));
}

__global__ void k_rope_interleaved_inplace_f32(float         *x,
                                               const int32_t *pos_1d,
                                               const int32_t *pos_xyz,
                                               int32_t        pos0,
                                               uint32_t       T,
                                               uint32_t       n_heads,
                                               uint32_t       head_dim,
                                               uint32_t       rot_dim,
                                               float          rope_theta)
{
    const uint32_t half_rot = rot_dim >> 1u;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(T) * n_heads * half_rot;
    if (idx >= total) return;

    const uint32_t k = static_cast<uint32_t>(idx % half_rot);
    const uint64_t rem = idx / half_rot;
    const uint32_t h = static_cast<uint32_t>(rem % n_heads);
    const uint32_t t = static_cast<uint32_t>(rem / n_heads);

    const int32_t pos = mrope_pick_pos(k, t, pos_1d, pos_xyz, pos0);
    const float inv_freq = powf(rope_theta, -static_cast<float>(2u * k) / static_cast<float>(rot_dim));
    const float angle = static_cast<float>(pos) * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);

    const uint32_t off = head_dim - rot_dim + 2u * k;
    float *p = x + (static_cast<size_t>(t) * n_heads + h) * head_dim + off;
    const float x0 = p[0];
    const float x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

/* ---------------- IndexPool Gated 4-Token Pooling & Top-K Selection ---------------- */

__global__ void k_indexpool_pool_groups_f32(uint16_t      *out_pooled_f16,
                                            const float   *normed_keys,
                                            const float   *key_val_w,
                                            const float   *key_gate_w,
                                            const float   *ape,
                                            const float   *key_norm,
                                            const int32_t *first_pos,
                                            const int32_t *first_pos_xyz,
                                            uint32_t       n_groups,
                                            float          rms_eps,
                                            float          rope_theta)
{
    /* 1 block of 128 threads per group g: thread d computes output dim d in [0..127]! */
    const uint32_t g = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (g >= n_groups || d >= HY41_INDEX_HEAD_DIM) return;

    __shared__ float s_keys[4][HY41_INDEX_HEAD_DIM];
    __shared__ float s_pooled[HY41_INDEX_HEAD_DIM];
    __shared__ float s_red[4];

    const float *gk = normed_keys + static_cast<size_t>(g) * (4u * HY41_INDEX_HEAD_DIM);
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        s_keys[m][d] = gk[m * HY41_INDEX_HEAD_DIM + d];
    }
    __syncthreads();

    /* Compute pv[m, d] and pg[m, d] for m = 0..3 using row d of key_val_w & key_gate_w. */
    const float *wv = key_val_w  + static_cast<size_t>(d) * HY41_INDEX_HEAD_DIM;
    const float *wg = key_gate_w + static_cast<size_t>(d) * HY41_INDEX_HEAD_DIM;
    float pv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float pg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t k = 0u; k < HY41_INDEX_HEAD_DIM; ++k) {
        const float wvv = wv[k];
        const float wgv = wg[k];
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const float xk = s_keys[m][k];
            pv[m] += wvv * xk;
            pg[m] += wgv * xk;
        }
    }

    /* Per-dim 4-way softmax of (pg[m] + ape[m, d]) -> weighted sum of pv[m]. */
    float mx = -INFINITY;
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        pg[m] += ape[m * HY41_INDEX_HEAD_DIM + d];
        if (pg[m] > mx) mx = pg[m];
    }
    float se = 0.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        pg[m] = expf(pg[m] - mx);
        se += pg[m];
    }
    const float inv_se = 1.0f / se;
    const float val = (pg[0] * pv[0] + pg[1] * pv[1] + pg[2] * pv[2] + pg[3] * pv[3]) * inv_se;

    /* RMSNorm across 128 dims with key_norm. */
    const uint32_t wid = d >> 5u;
    const uint32_t lane = d & 31u;
    float ss = warp_sum32(val * val);
    if (lane == 0u) s_red[wid] = ss;
    __syncthreads();
    const float tot_ss = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv_rms = rsqrtf(tot_ss / static_cast<float>(HY41_INDEX_HEAD_DIM) + rms_eps);
    s_pooled[d] = val * inv_rms * key_norm[d];
    __syncthreads();

    /* Trailing 64 dims get interleaved RoPE at first_pos[g]; front 64 dims stay untouched. */
    float out_v = s_pooled[d];
    if (d >= HY41_INDEX_NOPE_DIM) {
        const uint32_t r = d - HY41_INDEX_NOPE_DIM;
        const uint32_t pair_k = r >> 1u;
        const float x0 = s_pooled[HY41_INDEX_NOPE_DIM + 2u * pair_k];
        const float x1 = s_pooled[HY41_INDEX_NOPE_DIM + 2u * pair_k + 1u];
        const float inv_freq = powf(rope_theta, -static_cast<float>(2u * pair_k) / static_cast<float>(HY41_INDEX_ROPE_DIM));
        const int32_t rpos = mrope_pick_pos(pair_k, g, first_pos, first_pos_xyz, 0);
        const float angle = static_cast<float>(rpos) * inv_freq;
        float s, c;
        sincosf(angle, &s, &c);
        out_v = ((r & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    out_pooled_f16[static_cast<size_t>(g) * HY41_INDEX_HEAD_DIM + d] = f32_to_f16_bits(out_v);
}

__global__ void k_indexpool_score_f32(float          *scores,
                                      const float    *iq,
                                      const float    *head_weights,
                                      const uint16_t *pooled_k_f16,
                                      const int32_t  *query_pos,
                                      uint32_t        T,
                                      uint32_t        total_groups)
{
    /* 1 warp computes score[t, g] across all 16 heads x 128 dims! */
    const uint64_t wid = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= static_cast<uint64_t>(T) * total_groups) return;

    const uint32_t g = static_cast<uint32_t>(wid % total_groups);
    const uint32_t t = static_cast<uint32_t>(wid / total_groups);
    const uint32_t q_group = static_cast<uint32_t>(query_pos[t]) >> 2u; /* pos / 4 */
    if (g >= q_group) {
        if (lane == 0u) scores[static_cast<size_t>(t) * total_groups + g] = -INFINITY;
        return;
    }

    const uint16_t *pk = pooled_k_f16 + static_cast<size_t>(g) * HY41_INDEX_HEAD_DIM;
    const float k0 = f16_bits_to_f32(pk[lane]);
    const float k1 = f16_bits_to_f32(pk[lane + 32u]);
    const float k2 = f16_bits_to_f32(pk[lane + 64u]);
    const float k3 = f16_bits_to_f32(pk[lane + 96u]);

    const float *qt = iq + static_cast<size_t>(t) * HY41_INDEX_Q_DIM;
    const float *wt = head_weights + static_cast<size_t>(t) * HY41_INDEX_HEADS;
    const float w_scale = rsqrtf(static_cast<float>(HY41_INDEX_HEAD_DIM * HY41_INDEX_HEADS));

    float total = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < HY41_INDEX_HEADS; ++h) {
        const float *qh = qt + h * HY41_INDEX_HEAD_DIM;
        float dot = qh[lane] * k0 + qh[lane + 32u] * k1 + qh[lane + 64u] * k2 + qh[lane + 96u] * k3;
        dot = warp_sum32(dot);
        if (dot > 0.0f) {
            total += dot * (wt[h] * w_scale);
        }
    }
    if (lane == 0u) {
        scores[static_cast<size_t>(t) * total_groups + g] = total;
    }
}

/* Exact causal IndexPool top-K selection + expansion to token indices (1 block per query token).
 * Selects up to `group_budget = (topk_tokens / 4) - 1` prior groups (max 511) using a clean
 * parallel bitonic/threshold selection in shared memory + always appends the query's own group! */
__global__ void k_indexpool_topk_expand_f32(int32_t       *out_topk_tokens,
                                            const float   *scores,
                                            const int32_t *query_pos,
                                            uint32_t       T,
                                            uint32_t       total_groups,
                                            uint32_t       topk_tokens)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;

    const int32_t qpos = query_pos[t];
    const uint32_t q_group = (qpos >= 0) ? (static_cast<uint32_t>(qpos) >> 2u) : 0u;
    const uint32_t avail_groups = (q_group < total_groups) ? q_group : total_groups;
    const uint32_t group_budget = (topk_tokens >= 4u) ? (topk_tokens / 4u - 1u) : 0u;
    int32_t *dst = out_topk_tokens + static_cast<size_t>(t) * topk_tokens;

    /* Fast path: every prior group fits inside group_budget (or group_budget == 0)! */
    if (group_budget == 0u || avail_groups <= group_budget) {
        const uint32_t own_start = q_group << 2u;
        const uint32_t own_count = (qpos >= 0) ? (static_cast<uint32_t>(qpos) - own_start + 1u) : 0u;
        const uint32_t prior_toks = (group_budget == 0u) ? 0u : (avail_groups << 2u);
        for (uint32_t i = tid; i < topk_tokens; i += blockDim.x) {
            if (i < prior_toks) {
                dst[i] = static_cast<int32_t>(i);
            } else if (i < prior_toks + own_count) {
                dst[i] = static_cast<int32_t>(own_start + (i - prior_toks));
            } else {
                dst[i] = -1;
            }
        }
        return;
    }

    /* General path (avail_groups > group_budget, works up to 1M context = 262,144 groups):
     * 100% deterministic selection (zero atomics): binary search exact K-th score threshold,
     * then compact strictly-greater + earliest tied groups (lower group index wins ties) in
     * strictly ascending group-index order using warp ballot + block prefix sums! */
    const float *srow = scores + static_cast<size_t>(t) * total_groups;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    __shared__ uint32_t s_wgt[2][8];
    __shared__ uint32_t s_weq[8];
    __shared__ int32_t  s_picked[512];

    auto f32_to_ordered_u32 = [](float v) -> uint32_t {
        uint32_t u = __float_as_uint(v);
        if (u == 0x80000000u) u = 0u; /* canonicalize -0.0f to +0.0f */
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    uint32_t lo = 0u, hi = 0xFFFFFFFFu;
    for (int iter = 0; iter < 32; ++iter) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        uint32_t local_cnt = 0u;
        for (uint32_t g = tid; g < avail_groups; g += 256u) {
            if (f32_to_ordered_u32(srow[g]) > mid) local_cnt++;
        }
        for (int d = 16; d > 0; d >>= 1) local_cnt += __shfl_xor(local_cnt, d, 32);
        const int slot = iter & 1;
        if (lane == 0u) s_wgt[slot][wid] = local_cnt;
        __syncthreads();
        uint32_t cnt = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) cnt += s_wgt[slot][w];
        if (cnt >= group_budget) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint32_t thresh = lo; /* count(> thresh) < group_budget <= count(>= thresh) */

    /* Count strictly greater than thresh so we know exact tie budget eq_need. */
    uint32_t gt_cnt = 0u;
    for (uint32_t g = tid; g < avail_groups; g += 256u) {
        if (f32_to_ordered_u32(srow[g]) > thresh) gt_cnt++;
    }
    for (int d = 16; d > 0; d >>= 1) gt_cnt += __shfl_xor(gt_cnt, d, 32);
    if (lane == 0u) s_wgt[0][wid] = gt_cnt;
    __syncthreads();
    uint32_t gt_total = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) gt_total += s_wgt[0][w];
    const uint32_t eq_need = (group_budget > gt_total) ? (group_budget - gt_total) : 0u;
    __syncthreads();

    /* Deterministic ascending compaction over 256-group tiles: lower group index wins ties,
     * and s_picked[0..group_budget-1] is strictly sorted by ascending group index! */
    uint32_t out_base = 0u;
    uint32_t eq_base  = 0u;
    for (uint32_t base = 0u; base < avail_groups && out_base < group_budget; base += 256u) {
        const uint32_t g = base + tid;
        const bool in_b = (g < avail_groups);
        const uint32_t k = in_b ? f32_to_ordered_u32(srow[g]) : 0u;
        const bool is_gt = in_b && (k > thresh);
        const bool is_eq = in_b && (k == thresh) && (eq_need > eq_base);

        const uint32_t m_gt = static_cast<uint32_t>(__ballot(is_gt));
        const uint32_t m_eq = static_cast<uint32_t>(__ballot(is_eq));
        const uint32_t gt_in_warp = __popc(m_gt & lane_mask_lt);
        const uint32_t eq_in_warp = __popc(m_eq & lane_mask_lt);
        if (lane == 0u) {
            s_wgt[0][wid] = __popc(m_gt);
            s_weq[wid]    = __popc(m_eq);
        }
        __syncthreads();

        uint32_t w_gt_off = 0u, w_eq_off = 0u;
        uint32_t tile_gt  = 0u, tile_eq  = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) {
                w_gt_off += s_wgt[0][w];
                w_eq_off += s_weq[w];
            }
            tile_gt += s_wgt[0][w];
            tile_eq += s_weq[w];
        }

        const uint32_t rem_eq    = (eq_need > eq_base) ? (eq_need - eq_base) : 0u;
        const uint32_t gt_before = w_gt_off + gt_in_warp;
        const uint32_t eq_before = w_eq_off + eq_in_warp;
        if (is_gt || (is_eq && eq_before < rem_eq)) {
            const uint32_t eq_taken_before = (eq_before < rem_eq) ? eq_before : rem_eq;
            const uint32_t slot = out_base + gt_before + eq_taken_before;
            if (slot < group_budget) s_picked[slot] = static_cast<int32_t>(g);
        }

        const uint32_t tile_eq_taken = (tile_eq < rem_eq) ? tile_eq : rem_eq;
        out_base += tile_gt + tile_eq_taken;
        eq_base  += tile_eq_taken;
        __syncthreads();
    }

    /* Expand picked groups (4 tokens each) + append query's own group. */
    const uint32_t own_start = q_group << 2u;
    const uint32_t own_count = (qpos >= 0) ? (static_cast<uint32_t>(qpos) - own_start + 1u) : 0u;
    const uint32_t picked_toks = group_budget << 2u;
    for (uint32_t i = tid; i < topk_tokens; i += blockDim.x) {
        if (i < picked_toks) {
            const int32_t grp = s_picked[i >> 2u];
            dst[i] = (grp << 2) | static_cast<int32_t>(i & 3u);
        } else if (i < picked_toks + own_count) {
            dst[i] = static_cast<int32_t>(own_start + (i - picked_toks));
        } else {
            dst[i] = -1;
        }
    }
}

__global__ void k_indexpool_fill_dense_topk_i32(int32_t       *out_topk_tokens,
                                                const int32_t *query_pos,
                                                uint32_t       T,
                                                uint32_t       topk_tokens)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const int32_t qpos = query_pos[t];
    int32_t *dst = out_topk_tokens + static_cast<size_t>(t) * topk_tokens;
    for (uint32_t i = threadIdx.x; i < topk_tokens; i += blockDim.x) {
        dst[i] = (qpos >= 0 && static_cast<int32_t>(i) <= qpos) ? static_cast<int32_t>(i) : -1;
    }
}

/* ---------------- MLA KV Write, Q Absorb, V Unabsorb, IndexPool Assemble ---------------- */

__global__ void k_mla_write_kv_f16(uint16_t       *kv_cache_f16,
                                   const float    *kv_raw,
                                   const uint16_t *kv_a_norm,
                                   const int32_t  *pos_1d,
                                   const int32_t  *pos_xyz,
                                   int32_t         pos0,
                                   uint32_t        T,
                                   uint32_t        kv_cap,
                                   bool            is_ring,
                                   float           rms_eps,
                                   float           rope_theta)
{
    /* 1 block of 256 threads per token t. */
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const float *src = kv_raw + static_cast<size_t>(t) * HY41_KV_CACHE_DIM;
    const int32_t pos = pos_1d ? pos_1d[t] : (pos0 + static_cast<int32_t>(t));
    if (pos < 0) return;
    const uint32_t slot = is_ring ? (static_cast<uint32_t>(pos) % kv_cap)
                                  : static_cast<uint32_t>(pos);
    if (slot >= kv_cap) return;
    uint16_t *dst = kv_cache_f16 + static_cast<size_t>(slot) * HY41_KV_CACHE_DIM;

    /* 1. RMSNorm over [0..511] (2 elements per thread). */
    const float v0 = src[tid];
    const float v1 = src[tid + 256u];
    float ss = warp_sum32(v0 * v0 + v1 * v1);
    __shared__ float s_red[8];
    if (lane == 0u) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(HY41_KV_LORA_RANK) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    dst[tid]        = f32_to_f16_bits(v0 * inv * bf16_to_f32(kv_a_norm[tid]));
    dst[tid + 256u] = f32_to_f16_bits(v1 * inv * bf16_to_f32(kv_a_norm[tid + 256u]));

    /* 2. Interleaved RoPE / MRoPE over k_pe [512..575] (threads 0..31 handle the 32 pairs!). */
    if (tid < (HY41_QK_ROPE_HEAD_DIM >> 1u)) {
        const int32_t rpos = mrope_pick_pos(tid, t, pos_1d, pos_xyz, pos0);
        const float inv_freq = powf(rope_theta, -static_cast<float>(2u * tid) / static_cast<float>(HY41_QK_ROPE_HEAD_DIM));
        const float ang = static_cast<float>(rpos) * inv_freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = src[HY41_KV_LORA_RANK + 2u * tid];
        const float x1 = src[HY41_KV_LORA_RANK + 2u * tid + 1u];
        dst[HY41_KV_LORA_RANK + 2u * tid]      = f32_to_f16_bits(x0 * c - x1 * s);
        dst[HY41_KV_LORA_RANK + 2u * tid + 1u] = f32_to_f16_bits(x0 * s + x1 * c);
    }
}

__global__ void k_mla_absorb_q_f32(float          *out_q_abs,
                                   const float    *q_in,
                                   const uint16_t *kv_b,
                                   uint32_t        T,
                                   uint32_t        n_heads)
{
    /* 4 blocks per (t, h) (128 output cols/block), 64 threads = 4 i-groups x 16 lanes x uint4 (8 BF16)!
     * Coalesced 256-byte bursts along W_kc[h, i, j..j+127] with 4x GPU occupancy vs 1 block/head! */
    const uint32_t h     = blockIdx.x >> 2u;
    const uint32_t slice = blockIdx.x & 3u;
    const uint32_t t     = blockIdx.y;
    const uint32_t tid   = threadIdx.x; /* 0..63 */
    if (h >= n_heads || t >= T) return;

    const uint32_t ig     = tid >> 4u;  /* 0..3: splits 192 i-rows into 4 chunks of 48 */
    const uint32_t lane16 = tid & 15u;  /* 0..15: 8 consecutive BF16 cols each = 128 cols */
    const uint32_t j_base = slice * 128u + lane16 * 8u;

    __shared__ float s_qnope[HY41_QK_NOPE_HEAD_DIM];
    __shared__ float s_part[4][128];

    const float *qh = q_in + (static_cast<size_t>(t) * n_heads + h) * HY41_QK_HEAD_DIM;
    s_qnope[tid]        = qh[tid];
    s_qnope[tid + 64u]  = qh[tid + 64u];
    s_qnope[tid + 128u] = qh[tid + 128u];
    __syncthreads();

    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *wkc = kv_b + static_cast<size_t>(h) * head_rows * HY41_KV_LORA_RANK + j_base;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const uint32_t i_start = ig * 48u;
    const uint32_t i_end   = i_start + 48u;
    for (uint32_t i = i_start; i < i_end; ++i) {
        const float qi = s_qnope[i];
        const uint4 w8 = *reinterpret_cast<const uint4 *>(wkc + static_cast<size_t>(i) * HY41_KV_LORA_RANK);
        acc[0] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.x & 0xFFFFu)), acc[0]);
        acc[1] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.x >> 16u)),    acc[1]);
        acc[2] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.y & 0xFFFFu)), acc[2]);
        acc[3] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.y >> 16u)),    acc[3]);
        acc[4] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.z & 0xFFFFu)), acc[4]);
        acc[5] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.z >> 16u)),    acc[5]);
        acc[6] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.w & 0xFFFFu)), acc[6]);
        acc[7] = fmaf(qi, bf16_to_f32(static_cast<uint16_t>(w8.w >> 16u)),    acc[7]);
    }

    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        s_part[ig][lane16 * 8u + k] = acc[k];
    }
    __syncthreads();

    float *dst = out_q_abs + (static_cast<size_t>(t) * n_heads + h) * HY41_KV_CACHE_DIM;
    const uint32_t j0 = slice * 128u + tid;
    const uint32_t j1 = j0 + 64u;
    dst[j0] = s_part[0][tid]       + s_part[1][tid]       + s_part[2][tid]       + s_part[3][tid];
    dst[j1] = s_part[0][tid + 64u] + s_part[1][tid + 64u] + s_part[2][tid + 64u] + s_part[3][tid + 64u];
    if (slice == 0u) {
        dst[HY41_KV_LORA_RANK + tid] = qh[HY41_QK_NOPE_HEAD_DIM + tid];
    }
}

/* Batched per-head LDS-tiled 32x64 WMMA for mla_absorb_q (T >= 5):
 *   Out_h[T, 512] = Q_nope_h[T, 192] @ W_kc_h[192, 512], plus q_pe copy. */
__global__ void k_mla_absorb_q_wmma_f32(float          *out_q_abs,
                                        const float    *q_in,
                                        const uint16_t *kv_b,
                                        uint32_t        T,
                                        uint32_t        n_heads)
{
#ifdef HY41_HAVE_GFX11_WMMA
    alignas(16) __shared__ hy41_bf16_t smA[32][40];
    alignas(16) __shared__ hy41_bf16_t smB[64][40];

    const uint32_t tile_n = blockIdx.x * 64u;
    const uint32_t tile_m = blockIdx.y * 32u;
    const uint32_t h      = blockIdx.z;
    const uint32_t tid    = threadIdx.x; /* 0..127 */
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 1u;
    const uint32_t wx     = wid & 1u;

    const uint32_t a_row = tid >> 2u;         /* 0..31 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_k   = tid >> 2u;         /* 0..31 (K dim of W_kc) */
    const uint32_t b_n   = (tid & 3u) << 4u;  /* 0, 16, 32, 48 (N dim of W_kc) */
    const uint32_t gm_a  = tile_m + a_row;

    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *wkc = kv_b + static_cast<size_t>(h) * head_rows * HY41_KV_LORA_RANK;

    hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < HY41_QK_NOPE_HEAD_DIM; k0 += 32u) {
        if (gm_a < T) {
            const float *src = q_in + (static_cast<size_t>(gm_a) * n_heads + h) * HY41_QK_HEAD_DIM + k0 + a_col;
            const float4 x0 = *reinterpret_cast<const float4 *>(src);
            const float4 x1 = *reinterpret_cast<const float4 *>(src + 4u);
            smA[a_row][a_col + 0u] = f32_to_bf16_t(x0.x);
            smA[a_row][a_col + 1u] = f32_to_bf16_t(x0.y);
            smA[a_row][a_col + 2u] = f32_to_bf16_t(x0.z);
            smA[a_row][a_col + 3u] = f32_to_bf16_t(x0.w);
            smA[a_row][a_col + 4u] = f32_to_bf16_t(x1.x);
            smA[a_row][a_col + 5u] = f32_to_bf16_t(x1.y);
            smA[a_row][a_col + 6u] = f32_to_bf16_t(x1.z);
            smA[a_row][a_col + 7u] = f32_to_bf16_t(x1.w);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) smA[a_row][a_col + j] = f32_to_bf16_t(0.0f);
        }

        /* Coalesced 16-BF16 load along N, transposed into smB[n][k] for WMMA! */
        const uint16_t *wsrc = wkc + static_cast<size_t>(k0 + b_k) * HY41_KV_LORA_RANK + tile_n + b_n;
        const uint4 u0 = *reinterpret_cast<const uint4 *>(wsrc);
        const uint4 u1 = *reinterpret_cast<const uint4 *>(wsrc + 8u);
        hy41_bf16_t tmp[16];
        memcpy(tmp + 0u, &u0, 16u);
        memcpy(tmp + 8u, &u1, 16u);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            smB[b_n + j][b_k] = tmp[j];
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
            const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
            const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
        }
        __syncthreads();
    }

    const uint32_t m_idx = tile_m + wy * 16u + sub;
    if (m_idx < T) {
        float *dst = out_q_abs + (static_cast<size_t>(m_idx) * n_heads + h) * HY41_KV_CACHE_DIM;
        const uint32_t n0_base = tile_n + wx * 32u;
        const uint32_t n1_base = n0_base + 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            dst[n0_base + r * 2u + half_w] = acc0[r];
            dst[n1_base + r * 2u + half_w] = acc1[r];
        }
    }

    if (blockIdx.x == 0u && gm_a < T) {
        const float *psrc = q_in      + (static_cast<size_t>(gm_a) * n_heads + h) * HY41_QK_HEAD_DIM + HY41_QK_NOPE_HEAD_DIM + b_n;
        float       *pdst = out_q_abs + (static_cast<size_t>(gm_a) * n_heads + h) * HY41_KV_CACHE_DIM + HY41_KV_LORA_RANK + b_n;
        const float4 *s4 = reinterpret_cast<const float4 *>(psrc);
        float4       *d4 = reinterpret_cast<float4 *>(pdst);
        d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
    }
#else
    (void)out_q_abs; (void)q_in; (void)kv_b; (void)T; (void)n_heads;
#endif
}

/* Full-N (N=512 in 4x128 passes, grid.x=1, 8-warp=256-thread, 22.5 KiB padded LDS) WMMA for
 * mla_absorb_q (T >= 65): loads the entire K=192 of q_in[tile_m..+32, h, :] ONCE into smA[32][200]
 * (8x fewer q_in DRAM reads vs grid.x=8!) with bit-identical WMMA reduction order to 32x64! */
__global__ void k_mla_absorb_q_wmma_fulln_f32(float          *out_q_abs,
                                              const float    *q_in,
                                              const uint16_t *kv_b,
                                              uint32_t        T,
                                              uint32_t        n_heads)
{
#ifdef HY41_HAVE_GFX11_WMMA
    alignas(16) __shared__ hy41_bf16_t smA[32][200];
    alignas(16) __shared__ hy41_bf16_t smB[128][40];

    const uint32_t tile_m = blockIdx.y * 32u;
    const uint32_t h      = blockIdx.z;
    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;   /* 0..1 (2 x 16 = 32 M rows) */
    const uint32_t wx     = wid & 3u;    /* 0..3 (4 x 32 = 128 N cols per pass) */

    const uint32_t a_row = tid >> 3u;    /* 0..31 */
    const uint32_t a_t   = tid & 7u;     /* 0..7 (8 threads/row x 6 float4 = 192 exact!) */
    const uint32_t gm_a  = tile_m + a_row;

    if (gm_a < T) {
        const float *qrow = q_in + (static_cast<size_t>(gm_a) * n_heads + h) * HY41_QK_HEAD_DIM;
        #pragma unroll
        for (uint32_t c = a_t * 4u; c < HY41_QK_NOPE_HEAD_DIM; c += 32u) {
            const float4 xf = *reinterpret_cast<const float4 *>(qrow + c);
            smA[a_row][c + 0u] = f32_to_bf16_t(xf.x);
            smA[a_row][c + 1u] = f32_to_bf16_t(xf.y);
            smA[a_row][c + 2u] = f32_to_bf16_t(xf.z);
            smA[a_row][c + 3u] = f32_to_bf16_t(xf.w);
        }
        /* Copy 64-float RoPE tail directly (16 float4s / 8 threads = 2 float4s/thread). */
        const float4 *psrc = reinterpret_cast<const float4 *>(qrow + HY41_QK_NOPE_HEAD_DIM);
        float4       *pdst = reinterpret_cast<float4 *>(
            out_q_abs + (static_cast<size_t>(gm_a) * n_heads + h) * HY41_KV_CACHE_DIM + HY41_KV_LORA_RANK);
        pdst[a_t]      = psrc[a_t];
        pdst[a_t + 8u] = psrc[a_t + 8u];
    } else {
        #pragma unroll
        for (uint32_t c = a_t * 4u; c < HY41_QK_NOPE_HEAD_DIM; c += 32u) {
            smA[a_row][c + 0u] = f32_to_bf16_t(0.0f);
            smA[a_row][c + 1u] = f32_to_bf16_t(0.0f);
            smA[a_row][c + 2u] = f32_to_bf16_t(0.0f);
            smA[a_row][c + 3u] = f32_to_bf16_t(0.0f);
        }
    }
    __syncthreads();

    const uint32_t b_k = tid >> 3u;         /* 0..31 (K dim of W_kc) */
    const uint32_t b_n = (tid & 7u) << 4u;  /* 0, 16, ..., 112 (16 BF16/thread x 8 = 128 N cols) */
    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *wkc = kv_b + static_cast<size_t>(h) * head_rows * HY41_KV_LORA_RANK;

    const uint32_t m_idx = tile_m + wy * 16u + sub;
    float *dst = (m_idx < T)
        ? (out_q_abs + (static_cast<size_t>(m_idx) * n_heads + h) * HY41_KV_CACHE_DIM)
        : nullptr;

    #pragma nounroll
    for (uint32_t tile_n = 0u; tile_n < HY41_KV_LORA_RANK; tile_n += 128u) {
        hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
        hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

        #pragma nounroll
        for (uint32_t k0 = 0u; k0 < HY41_QK_NOPE_HEAD_DIM; k0 += 32u) {
            const uint4 *wsrc = reinterpret_cast<const uint4 *>(
                wkc + static_cast<size_t>(k0 + b_k) * HY41_KV_LORA_RANK + tile_n + b_n);
            const uint4 u0 = wsrc[0];
            const uint4 u1 = wsrc[1];
            hy41_bf16_t tmp[16];
            memcpy(tmp,      &u0, 16u);
            memcpy(tmp + 8u, &u1, 16u);
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                smB[b_n + j][b_k] = tmp[j];
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][k0 + kk]);
                const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
                const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
            }
            __syncthreads();
        }

        if (dst) {
            const uint32_t n0_base = tile_n + wx * 32u;
            const uint32_t n1_base = n0_base + 16u;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                dst[n0_base + r * 2u + half_w] = acc0[r];
                dst[n1_base + r * 2u + half_w] = acc1[r];
            }
        }
    }
#else
    (void)out_q_abs; (void)q_in; (void)kv_b; (void)T; (void)n_heads;
#endif
}

__global__ void k_mla_unabsorb_v_f32(float          *out_v,
                                     const float    *attn_latent,
                                     const uint16_t *kv_b,
                                     uint32_t        T,
                                     uint32_t        n_heads)
{
    /* 1 warp per (t, h, d_pair) (2 output rows/warp) with 128-bit uint4 (only 2 iters for 512 cols!). */
    const uint64_t wid   = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t pairs = HY41_V_HEAD_DIM >> 1u; /* 128 */
    const uint64_t total = static_cast<uint64_t>(T) * n_heads * pairs;
    if (wid >= total) return;

    const uint32_t d0 = static_cast<uint32_t>(wid % pairs) << 1u;
    const uint64_t th = wid / pairs;
    const uint32_t h  = static_cast<uint32_t>(th % n_heads);

    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *w0 = kv_b + (static_cast<size_t>(h) * head_rows + HY41_QK_NOPE_HEAD_DIM + d0) * HY41_KV_LORA_RANK;
    const uint16_t *w1 = w0 + HY41_KV_LORA_RANK;
    const float *lat   = attn_latent + th * HY41_KV_LORA_RANK;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint32_t c = lane * 8u; c < HY41_KV_LORA_RANK; c += 256u) {
        const float4 x0 = *reinterpret_cast<const float4 *>(lat + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(lat + c + 4u);
        acc0 += dot8_bf16_u4_f32(*reinterpret_cast<const uint4 *>(w0 + c), x0, x1);
        acc1 += dot8_bf16_u4_f32(*reinterpret_cast<const uint4 *>(w1 + c), x0, x1);
    }
    acc0 = warp_sum32(acc0);
    acc1 = warp_sum32(acc1);
    if (lane == 0u) {
        float *dst = out_v + th * HY41_V_HEAD_DIM;
        dst[d0]      = acc0;
        dst[d0 + 1u] = acc1;
    }
}

/* Multi-token MLA unabsorb_v GEMV (2 <= T <= 8): templated on T_CONST -> 100% VGPRs! */
template <uint32_t T_CONST>
__global__ void k_mla_unabsorb_v_mt_f32(float          *out_v,
                                        const float    *attn_latent,
                                        const uint16_t *kv_b,
                                        uint32_t        n_heads)
{
    const uint64_t wid  = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= static_cast<uint64_t>(n_heads) * HY41_V_HEAD_DIM) return;

    const uint32_t d = static_cast<uint32_t>(wid % HY41_V_HEAD_DIM);
    const uint32_t h = static_cast<uint32_t>(wid / HY41_V_HEAD_DIM);
    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM;
    const uint16_t *wr = kv_b + (static_cast<size_t>(h) * head_rows + HY41_QK_NOPE_HEAD_DIM + d) * HY41_KV_LORA_RANK;

    float acc[T_CONST];
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) acc[t] = 0.0f;

    #pragma unroll
    for (uint32_t c = lane * 8u; c < HY41_KV_LORA_RANK; c += 256u) {
        const uint4 w8 = *reinterpret_cast<const uint4 *>(wr + c);
        #pragma unroll
        for (uint32_t t = 0u; t < T_CONST; ++t) {
            const float *lat = attn_latent + (static_cast<size_t>(t) * n_heads + h) * HY41_KV_LORA_RANK + c;
            const float4 x0 = *reinterpret_cast<const float4 *>(lat);
            const float4 x1 = *reinterpret_cast<const float4 *>(lat + 4u);
            acc[t] += dot8_bf16_u4_f32(w8, x0, x1);
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < T_CONST; ++t) {
        const float sum = warp_sum32(acc[t]);
        if (lane == 0u) out_v[(static_cast<size_t>(t) * n_heads + h) * HY41_V_HEAD_DIM + d] = sum;
    }
}

/* Batched per-head LDS-tiled 32x64 WMMA for mla_unabsorb_v (T >= 5):
 *   Out_v_h[T, 256] = AttnLatent_h[T, 512] @ W_vc_h[256, 512]^T. */
__global__ void k_mla_unabsorb_v_wmma_f32(float          *out_v,
                                          const float    *attn_latent,
                                          const uint16_t *kv_b,
                                          uint32_t        T,
                                          uint32_t        n_heads)
{
#ifdef HY41_HAVE_GFX11_WMMA
    /* Keep unpadded [32] stride: +8 padding regresses unabsorb_v (~116 -> 126 ms on gfx1151). */
    __shared__ hy41_bf16_t smA[32][32];
    __shared__ hy41_bf16_t smB[64][32];

    const uint32_t tile_n = blockIdx.x * 64u;
    const uint32_t tile_m = blockIdx.y * 32u;
    const uint32_t h      = blockIdx.z;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 1u;
    const uint32_t wx     = wid & 1u;

    const uint32_t a_row = tid >> 2u;
    const uint32_t a_col = (tid & 3u) << 3u;
    const uint32_t b_row = tid >> 1u;
    const uint32_t b_col = (tid & 1u) << 4u;
    const uint32_t gm_a  = tile_m + a_row;
    const uint32_t gn_b  = tile_n + b_row;

    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *wvc = kv_b + (static_cast<size_t>(h) * head_rows + HY41_QK_NOPE_HEAD_DIM) * HY41_KV_LORA_RANK;

    hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < HY41_KV_LORA_RANK; k0 += 32u) {
        if (gm_a < T) {
            const float *src = attn_latent + (static_cast<size_t>(gm_a) * n_heads + h) * HY41_KV_LORA_RANK + k0 + a_col;
            const float4 x0 = *reinterpret_cast<const float4 *>(src);
            const float4 x1 = *reinterpret_cast<const float4 *>(src + 4u);
            smA[a_row][a_col + 0u] = f32_to_bf16_t(x0.x);
            smA[a_row][a_col + 1u] = f32_to_bf16_t(x0.y);
            smA[a_row][a_col + 2u] = f32_to_bf16_t(x0.z);
            smA[a_row][a_col + 3u] = f32_to_bf16_t(x0.w);
            smA[a_row][a_col + 4u] = f32_to_bf16_t(x1.x);
            smA[a_row][a_col + 5u] = f32_to_bf16_t(x1.y);
            smA[a_row][a_col + 6u] = f32_to_bf16_t(x1.z);
            smA[a_row][a_col + 7u] = f32_to_bf16_t(x1.w);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) smA[a_row][a_col + j] = f32_to_bf16_t(0.0f);
        }

        const uint4 *src = reinterpret_cast<const uint4 *>(wvc + static_cast<size_t>(gn_b) * HY41_KV_LORA_RANK + k0 + b_col);
        uint4 *dst = reinterpret_cast<uint4 *>(&smB[b_row][b_col]);
        dst[0] = src[0];
        dst[1] = src[1];
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
            const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
            const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
        }
        __syncthreads();
    }

    const uint32_t m_idx = tile_m + wy * 16u + sub;
    if (m_idx < T) {
        float *dst = out_v + (static_cast<size_t>(m_idx) * n_heads + h) * HY41_V_HEAD_DIM;
        const uint32_t n0_base = tile_n + wx * 32u;
        const uint32_t n1_base = n0_base + 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            dst[n0_base + r * 2u + half_w] = acc0[r];
            dst[n1_base + r * 2u + half_w] = acc1[r];
        }
    }
#else
    (void)out_v; (void)attn_latent; (void)kv_b; (void)T; (void)n_heads;
#endif
}

/* Full-N (32x256, grid.x=1, 8-warp=256-thread, 22.5 KiB padded LDS) WMMA for mla_unabsorb_v (T >= 65):
 * reads attn_latent[T, H, 512] ONCE instead of 4x (4x fewer DRAM reads vs grid.x=4!) with
 * bit-identical WMMA reduction order to 32x64! */
__global__ void k_mla_unabsorb_v_wmma_fulln_f32(float          *out_v,
                                                const float    *attn_latent,
                                                const uint16_t *kv_b,
                                                uint32_t        T,
                                                uint32_t        n_heads)
{
#ifdef HY41_HAVE_GFX11_WMMA
    alignas(16) __shared__ hy41_bf16_t smA[32][40];
    alignas(16) __shared__ hy41_bf16_t smB[256][40];

    const uint32_t tile_m = blockIdx.y * 32u;
    const uint32_t h      = blockIdx.z;
    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;   /* 0..1 (2 x 16 = 32 M rows) */
    const uint32_t wx     = wid & 3u;    /* 0..3 (4 x 64 = 256 N cols = ALL V_HEAD_DIM!) */

    const uint32_t a_row = tid >> 3u;         /* 0..31 */
    const uint32_t a_col = (tid & 7u) << 2u;  /* 0, 4, ..., 28 (1 float4/thread!) */
    const uint32_t b_r0  = tid >> 2u;         /* 0..63 (4 passes x 64 = 256 rows!) */
    const uint32_t b_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 (4 lanes = 64 B coalesced/row!) */
    const uint32_t gm_a  = tile_m + a_row;

    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *wvc = kv_b + (static_cast<size_t>(h) * head_rows + HY41_QK_NOPE_HEAD_DIM) * HY41_KV_LORA_RANK;

    hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc3 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < HY41_KV_LORA_RANK; k0 += 32u) {
        if (gm_a < T) {
            const float *src = attn_latent + (static_cast<size_t>(gm_a) * n_heads + h) * HY41_KV_LORA_RANK + k0 + a_col;
            const float4 xf = *reinterpret_cast<const float4 *>(src);
            smA[a_row][a_col + 0u] = f32_to_bf16_t(xf.x);
            smA[a_row][a_col + 1u] = f32_to_bf16_t(xf.y);
            smA[a_row][a_col + 2u] = f32_to_bf16_t(xf.z);
            smA[a_row][a_col + 3u] = f32_to_bf16_t(xf.w);
        } else {
            smA[a_row][a_col + 0u] = f32_to_bf16_t(0.0f);
            smA[a_row][a_col + 1u] = f32_to_bf16_t(0.0f);
            smA[a_row][a_col + 2u] = f32_to_bf16_t(0.0f);
            smA[a_row][a_col + 3u] = f32_to_bf16_t(0.0f);
        }

        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t br = b_r0 + s * 64u;
            *reinterpret_cast<uint4 *>(&smB[br][b_col]) =
                *reinterpret_cast<const uint4 *>(wvc + static_cast<size_t>(br) * HY41_KV_LORA_RANK + k0 + b_col);
        }
        __syncthreads();

        const uint32_t nb = wx * 64u + sub;
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
            const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[nb +  0u][kk]);
            const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
            const hy41_bf16x16_t b2 = load_bf16x16_lds(&smB[nb + 32u][kk]);
            const hy41_bf16x16_t b3 = load_bf16x16_lds(&smB[nb + 48u][kk]);
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, a0, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, a0, acc3);
        }
        __syncthreads();
    }

    const uint32_t m_idx = tile_m + wy * 16u + sub;
    if (m_idx < T) {
        float *dst = out_v + (static_cast<size_t>(m_idx) * n_heads + h) * HY41_V_HEAD_DIM;
        const uint32_t n0_base = wx * 64u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t off = r * 2u + half_w;
            dst[n0_base +  0u + off] = acc0[r];
            dst[n0_base + 16u + off] = acc1[r];
            dst[n0_base + 32u + off] = acc2[r];
            dst[n0_base + 48u + off] = acc3[r];
        }
    }
#else
    (void)out_v; (void)attn_latent; (void)kv_b; (void)T; (void)n_heads;
#endif
}

__global__ void k_indexpool_assemble_emit_f32(float       *out_groups,
                                              int32_t     *out_first_pos,
                                              const float *carry,
                                              const float *normed_keys,
                                              uint32_t     pos0,
                                              uint32_t     first_g,
                                              uint32_t     n_emit)
{
    const uint32_t gi = blockIdx.x;
    const uint32_t d  = threadIdx.x;
    if (gi >= n_emit || d >= HY41_INDEX_HEAD_DIM) return;
    const uint32_t g_pos0 = (first_g + gi) << 2u;
    if (d == 0u) out_first_pos[gi] = static_cast<int32_t>(g_pos0);

    float *dst = out_groups + static_cast<size_t>(gi) * (4u * HY41_INDEX_HEAD_DIM);
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        const uint32_t tok_pos = g_pos0 + m;
        float val;
        if (tok_pos < pos0) {
            val = carry[static_cast<size_t>(m) * HY41_INDEX_HEAD_DIM + d];
        } else {
            val = normed_keys[static_cast<size_t>(tok_pos - pos0) * HY41_INDEX_HEAD_DIM + d];
        }
        dst[m * HY41_INDEX_HEAD_DIM + d] = val;
    }
}

__global__ void k_indexpool_update_carry_f32(float       *carry,
                                             const float *normed_keys,
                                             uint32_t     pos0,
                                             uint32_t     T)
{
    const uint32_t d = threadIdx.x;
    if (d >= HY41_INDEX_HEAD_DIM) return;
    const uint32_t end_pos = pos0 + T;
    const uint32_t tail_start = (end_pos & ~3u);
    const uint32_t copy_from = (pos0 > tail_start) ? pos0 : tail_start;
    for (uint32_t p = copy_from; p < end_pos; ++p) {
        carry[static_cast<size_t>(p & 3u) * HY41_INDEX_HEAD_DIM + d] =
            normed_keys[static_cast<size_t>(p - pos0) * HY41_INDEX_HEAD_DIM + d];
    }
}

/* ---------------- Gated Absorbed MLA with Learnable Attention Sinks ---------------- */

static __device__ __forceinline__ void unpack_f16x8(uint4 u, float out[8])
{
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &u.x, 4u);
    memcpy(&h1, &u.y, 4u);
    memcpy(&h2, &u.z, 4u);
    memcpy(&h3, &u.w, 4u);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

static __device__ __forceinline__ float2 unpack_f16x2(uint32_t u)
{
    __half2 h;
    memcpy(&h, &u, 4u);
    return __half22float2(h);
}

/* Split-KV 4-warp Wave32 barrier-free decode MLA (T <= 4):
 *   - 1 block of 128 threads (4 warps) per (t, head); each warp holds the FULL 576-dim Q in
 *     registers (18 floats/lane) and streams strided keys via coalesced 128-bit uint4 loads!
 *   - ZERO per-key __syncthreads(); ONE single 4-warp online-softmax merge at the end! */
__global__ void k_mla_attn_latent_split4_f32(float          *out_latent,
                                             const float    *q_absorbed,
                                             const uint16_t *kv_cache_f16,
                                             const float    *sinks_f32,
                                             const int32_t  *query_pos,
                                             const int32_t  *topk_tokens,
                                             uint32_t        T,
                                             uint32_t        n_heads,
                                             uint32_t        kv_cap,
                                             uint32_t        topk_len,
                                             uint32_t        swa_window,
                                             bool            swa_is_ring,
                                             float           kq_scale)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    const uint32_t tid  = threadIdx.x; /* 0..127 */
    const uint32_t wid  = tid >> 5u;   /* 0..3 */
    const uint32_t lane = tid & 31u;   /* 0..31 */

    const float *q = q_absorbed + (static_cast<size_t>(t) * n_heads + h) * HY41_KV_CACHE_DIM;
    const float4 ql0 = *reinterpret_cast<const float4 *>(q + lane * 8u);
    const float4 ql1 = *reinterpret_cast<const float4 *>(q + lane * 8u + 4u);
    const float4 qh0 = *reinterpret_cast<const float4 *>(q + 256u + lane * 8u);
    const float4 qh1 = *reinterpret_cast<const float4 *>(q + 256u + lane * 8u + 4u);
    const float2 qp  = *reinterpret_cast<const float2 *>(q + 512u + lane * 2u);
    const float qlo[8] = { ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w };
    const float qhi[8] = { qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w };

    float m_max = (wid == 0u) ? sinks_f32[h] : -INFINITY;
    float l_sum = (wid == 0u) ? 1.0f : 0.0f;
    float alo[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float ahi[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int32_t qpos = query_pos[t];
    uint32_t n_steps = 0u;
    int32_t swa_start = 0;
    if (topk_tokens) {
        n_steps = topk_len;
    } else {
        swa_start = (qpos + 1 > static_cast<int32_t>(swa_window))
                        ? (qpos + 1 - static_cast<int32_t>(swa_window)) : 0;
        n_steps = (qpos >= swa_start) ? static_cast<uint32_t>(qpos - swa_start + 1) : 0u;
    }
    const int32_t *t_topk = topk_tokens ? (topk_tokens + static_cast<size_t>(t) * topk_len) : nullptr;

    for (uint32_t step = wid; step < n_steps; step += 4u) {
        const int32_t kpos = t_topk ? t_topk[step] : (swa_start + static_cast<int32_t>(step));
        if (kpos < 0) break; /* DSA topk_tokens is contiguously valid then -1 padded! */
        if (kpos > qpos) continue;
        const uint32_t slot = swa_is_ring ? (static_cast<uint32_t>(kpos) % kv_cap)
                                          : static_cast<uint32_t>(kpos);
        if (slot >= kv_cap) continue;

        const uint16_t *kv = kv_cache_f16 + static_cast<size_t>(slot) * HY41_KV_CACHE_DIM;
        float klo[8], khi[8];
        unpack_f16x8(*reinterpret_cast<const uint4 *>(kv + lane * 8u), klo);
        unpack_f16x8(*reinterpret_cast<const uint4 *>(kv + 256u + lane * 8u), khi);
        const float2 kp = unpack_f16x2(*reinterpret_cast<const uint32_t *>(kv + 512u + lane * 2u));

        float dot = qp.x * kp.x + qp.y * kp.y;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qlo[i], klo[i], dot);
            dot = fmaf(qhi[i], khi[i], dot);
        }
        const float logit = warp_sum32(dot) * kq_scale;
        const float new_m = fmaxf(m_max, logit);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
        const float w_cur = expf(logit - new_m);
        l_sum = l_sum * alpha + w_cur;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            alo[i] = fmaf(alo[i], alpha, w_cur * klo[i]);
            ahi[i] = fmaf(ahi[i], alpha, w_cur * khi[i]);
        }
        m_max = new_m;
    }

    /* Single 4-warp online-softmax merge in LDS (8 KiB). */
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_a[4][HY41_KV_LORA_RANK];
    if (lane == 0u) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_a[wid][lane * 8u + i]        = alo[i];
        s_a[wid][256u + lane * 8u + i] = ahi[i];
    }
    __syncthreads();

    const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float sc0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gm) : 0.0f;
    const float sc1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gm) : 0.0f;
    const float sc2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gm) : 0.0f;
    const float sc3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gm) : 0.0f;
    const float inv_l = 1.0f / (s_l[0] * sc0 + s_l[1] * sc1 + s_l[2] * sc2 + s_l[3] * sc3);

    float *out = out_latent + (static_cast<size_t>(t) * n_heads + h) * HY41_KV_LORA_RANK;
    #pragma unroll
    for (uint32_t d = tid; d < HY41_KV_LORA_RANK; d += 128u) {
        out[d] = (s_a[0][d] * sc0 + s_a[1][d] * sc1 + s_a[2][d] * sc2 + s_a[3][d] * sc3) * inv_l;
    }
}

/* Multi-warp barrier-free Wave32 prefill MLA (T >= 5): 1 warp per (t, h), ZERO __syncthreads()! */
__global__ void k_mla_attn_latent_wave_f32(float          *out_latent,
                                           const float    *q_absorbed,
                                           const uint16_t *kv_cache_f16,
                                           const float    *sinks_f32,
                                           const int32_t  *query_pos,
                                           const int32_t  *topk_tokens,
                                           uint32_t        T,
                                           uint32_t        n_heads,
                                           uint32_t        kv_cap,
                                           uint32_t        topk_len,
                                           uint32_t        swa_window,
                                           bool            swa_is_ring,
                                           float           kq_scale)
{
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    if (warp_id >= static_cast<uint64_t>(T) * n_heads) return;

    const uint32_t h = static_cast<uint32_t>(warp_id % n_heads);
    const uint32_t t = static_cast<uint32_t>(warp_id / n_heads);

    const float *q = q_absorbed + warp_id * HY41_KV_CACHE_DIM;
    const float4 ql0 = *reinterpret_cast<const float4 *>(q + lane * 8u);
    const float4 ql1 = *reinterpret_cast<const float4 *>(q + lane * 8u + 4u);
    const float4 qh0 = *reinterpret_cast<const float4 *>(q + 256u + lane * 8u);
    const float4 qh1 = *reinterpret_cast<const float4 *>(q + 256u + lane * 8u + 4u);
    const float2 qp  = *reinterpret_cast<const float2 *>(q + 512u + lane * 2u);
    const float qlo[8] = { ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w };
    const float qhi[8] = { qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w };

    float m_max = sinks_f32[h];
    float l_sum = 1.0f;
    float alo[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float ahi[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int32_t qpos = query_pos[t];
    uint32_t n_steps = 0u;
    int32_t swa_start = 0;
    if (topk_tokens) {
        n_steps = topk_len;
    } else {
        swa_start = (qpos + 1 > static_cast<int32_t>(swa_window))
                        ? (qpos + 1 - static_cast<int32_t>(swa_window)) : 0;
        n_steps = (qpos >= swa_start) ? static_cast<uint32_t>(qpos - swa_start + 1) : 0u;
    }
    const int32_t *t_topk = topk_tokens ? (topk_tokens + static_cast<size_t>(t) * topk_len) : nullptr;

    for (uint32_t step = 0u; step < n_steps; ++step) {
        const int32_t kpos = t_topk ? t_topk[step] : (swa_start + static_cast<int32_t>(step));
        if (kpos < 0) break;
        if (kpos > qpos) continue;
        const uint32_t slot = swa_is_ring ? (static_cast<uint32_t>(kpos) % kv_cap)
                                          : static_cast<uint32_t>(kpos);
        if (slot >= kv_cap) continue;

        const uint16_t *kv = kv_cache_f16 + static_cast<size_t>(slot) * HY41_KV_CACHE_DIM;
        float klo[8], khi[8];
        unpack_f16x8(*reinterpret_cast<const uint4 *>(kv + lane * 8u), klo);
        unpack_f16x8(*reinterpret_cast<const uint4 *>(kv + 256u + lane * 8u), khi);
        const float2 kp = unpack_f16x2(*reinterpret_cast<const uint32_t *>(kv + 512u + lane * 2u));

        float dot = qp.x * kp.x + qp.y * kp.y;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qlo[i], klo[i], dot);
            dot = fmaf(qhi[i], khi[i], dot);
        }
        const float logit = warp_sum32(dot) * kq_scale;
        const float new_m = fmaxf(m_max, logit);
        const float alpha = expf(m_max - new_m);
        const float w_cur = expf(logit - new_m);
        l_sum = l_sum * alpha + w_cur;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            alo[i] = fmaf(alo[i], alpha, w_cur * klo[i]);
            ahi[i] = fmaf(ahi[i], alpha, w_cur * khi[i]);
        }
        m_max = new_m;
    }

    const float inv_l = 1.0f / l_sum;
    float *out = out_latent + warp_id * HY41_KV_LORA_RANK;
    *reinterpret_cast<float4 *>(out + lane * 8u)        = make_float4(alo[0] * inv_l, alo[1] * inv_l, alo[2] * inv_l, alo[3] * inv_l);
    *reinterpret_cast<float4 *>(out + lane * 8u + 4u)   = make_float4(alo[4] * inv_l, alo[5] * inv_l, alo[6] * inv_l, alo[7] * inv_l);
    *reinterpret_cast<float4 *>(out + 256u + lane * 8u) = make_float4(ahi[0] * inv_l, ahi[1] * inv_l, ahi[2] * inv_l, ahi[3] * inv_l);
    *reinterpret_cast<float4 *>(out + 256u + lane * 8u + 4u) = make_float4(ahi[4] * inv_l, ahi[5] * inv_l, ahi[6] * inv_l, ahi[7] * inv_l);
}

/* Head-Batched FP16-WMMA FlashAttention-MLA (prefill T >= 9, n_heads % 32 == 0):
 *   - 1 block = 32 heads x 1 query token (256 threads = 8 Wave32 warps: wy=0..1 x wd=0..3).
 *   - All 32 heads share ONE coalesced 16-key FP16 KV tile load into LDS (32x KV traffic cut!).
 *   - Both Q*K^T (9 WMMAs/warp over 144-col K-slices) and P*V (8 WMMAs/warp over 128-col V-slices)
 *     execute on native gfx1151 FP16 WMMA tensor cores with F32 accumulation and exact sinks.
 *   - Softmax & P-matrix shuffle happen entirely in registers via 2-lane __shfl_xor(..., 16, 32)!
 *   - Total LDS: smQ(36.5 KiB, padded 584) + smKV(18.25 KiB, padded 584) + smS(8 KiB) = 62.8 KiB < 64 KiB. */
__global__ void k_mla_attn_latent_wmma_f16(float          *out_latent,
                                           const float    *q_absorbed,
                                           const uint16_t *kv_cache_f16,
                                           const float    *sinks_f32,
                                           const int32_t  *query_pos,
                                           const int32_t  *topk_tokens,
                                           uint32_t        T,
                                           uint32_t        n_heads,
                                           uint32_t        kv_cap,
                                           uint32_t        topk_len,
                                           uint32_t        swa_window,
                                           bool            swa_is_ring,
                                           float           kq_scale)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t h0 = blockIdx.x * 32u;
    const uint32_t t  = blockIdx.y;
    if (t >= T || h0 >= n_heads) return;

    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;  /* exact head index inside 16-head slab! */
    const uint32_t half_w = lane >> 4u;  /* 0 = even cols/keys, 1 = odd cols/keys */
    const uint32_t wy     = wid >> 2u;   /* 0..1 (2 x 16-head slabs = 32 heads) */
    const uint32_t wd     = wid & 3u;    /* 0..3 (4 x 144 K-slices / 4 x 128 V-slices) */

    alignas(16) __shared__ hy41_f16_t smQ[32][584];  /* 37,376 B (stride 584 avoids LDS bank conflicts) */
    alignas(16) __shared__ hy41_f16_t smKV[16][584]; /* 18,688 B (stride 584 avoids 32-bank V-transpose conflicts) */
    __shared__ float      smS[2][4][256];    /*  8,192 B (partial Q*K^T across wd=0..3) */
    __shared__ uint32_t   smSlot[16];
    __shared__ uint8_t    smValid[16];
    __shared__ uint32_t   smAnyValid;

    /* 1. Cooperatively load Q[t, h0..h0+31, 0..575] (F32 -> FP16) into smQ ONCE per block. */
    const float *q_base = q_absorbed + (static_cast<size_t>(t) * n_heads + h0) * HY41_KV_CACHE_DIM;
    for (uint32_t idx = tid; idx < 32u * (HY41_KV_CACHE_DIM / 4u); idx += 256u) {
        const uint32_t hr = idx / 144u;
        const uint32_t c4 = (idx % 144u) * 4u;
        const float4 qv = *reinterpret_cast<const float4 *>(q_base + static_cast<size_t>(hr) * HY41_KV_CACHE_DIM + c4);
        smQ[hr][c4 + 0u] = static_cast<hy41_f16_t>(qv.x);
        smQ[hr][c4 + 1u] = static_cast<hy41_f16_t>(qv.y);
        smQ[hr][c4 + 2u] = static_cast<hy41_f16_t>(qv.z);
        smQ[hr][c4 + 3u] = static_cast<hy41_f16_t>(qv.w);
    }

    const uint32_t my_head = h0 + wy * 16u + sub;
    float m_max = sinks_f32[my_head];
    float l_sum = 1.0f;
    hy41_f32x8_t o_acc[8];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o_acc[dt] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int32_t qpos = query_pos[t];
    uint32_t n_steps = 0u;
    int32_t swa_start = 0;
    if (topk_tokens) {
        n_steps = topk_len;
    } else {
        swa_start = (qpos + 1 > static_cast<int32_t>(swa_window))
                        ? (qpos + 1 - static_cast<int32_t>(swa_window)) : 0;
        n_steps = (qpos >= swa_start) ? static_cast<uint32_t>(qpos - swa_start + 1) : 0u;
    }
    const int32_t *t_topk = topk_tokens ? (topk_tokens + static_cast<size_t>(t) * topk_len) : nullptr;
    __syncthreads();

    /* 2. Stream KV cache in 16-key tiles across all 32 heads simultaneously! */
    for (uint32_t step0 = 0u; step0 < n_steps; step0 += 16u) {
        if (tid == 0u) smAnyValid = 0u;
        __syncthreads();
        if (tid < 16u) {
            const uint32_t st = step0 + tid;
            uint8_t valid = 0u;
            uint32_t slot = 0u;
            if (st < n_steps) {
                const int32_t kpos = t_topk ? t_topk[st] : (swa_start + static_cast<int32_t>(st));
                if (kpos >= 0 && kpos <= qpos) {
                    slot = swa_is_ring ? (static_cast<uint32_t>(kpos) % kv_cap)
                                       : static_cast<uint32_t>(kpos);
                    if (slot < kv_cap) valid = 1u;
                }
            }
            smValid[tid] = valid;
            smSlot[tid]  = slot;
            if (valid) atomicOr(&smAnyValid, 1u);
        }
        __syncthreads();
        if (smAnyValid == 0u) {
            if (t_topk) break; /* DSA topk_tokens is contiguously valid then -1 padded */
            continue;
        }

        /* Coalesced 128-bit FP16 copy of 16 KV rows (16 * 72 = 1152 uint4s / 256 threads = 4.5/thread). */
        for (uint32_t idx = tid; idx < 16u * (HY41_KV_CACHE_DIM / 8u); idx += 256u) {
            const uint32_t k  = idx / 72u;
            const uint32_t c8 = (idx % 72u) * 8u;
            if (smValid[k]) {
                *reinterpret_cast<uint4 *>(&smKV[k][c8]) =
                    *reinterpret_cast<const uint4 *>(kv_cache_f16 + static_cast<size_t>(smSlot[k]) * HY41_KV_CACHE_DIM + c8);
            } else {
                uint4 z = { 0u, 0u, 0u, 0u };
                *reinterpret_cast<uint4 *>(&smKV[k][c8]) = z;
            }
        }
        __syncthreads();

        /* 2a. Q*K^T partial dot over this warp's 144-col slice (9 x 16 = 144, 4 warps = 576 exact!). */
        hy41_f32x8_t s_part = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const uint32_t k_off = wd * 144u;
        const uint32_t q_row = wy * 16u + sub;
        #pragma unroll
        for (uint32_t kk = 0u; kk < 144u; kk += 16u) {
            const hy41_f16x16_t aq = load_f16x16_lds(&smQ[q_row][k_off + kk]);
            const hy41_f16x16_t bk = load_f16x16_lds(&smKV[sub][k_off + kk]);
            s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bk, aq, s_part);
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            smS[wy][wd][lane * 8u + r] = s_part[r];
        }
        __syncthreads();

        /* 2b. Sum across wd=0..3 + online softmax across 16 keys (2-lane __shfl_xor(..., 16, 32)!). */
        float logits[8];
        float local_max = -INFINITY;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t k_idx = r * 2u + half_w;
            if (smValid[k_idx]) {
                const float tot = (smS[wy][0][lane * 8u + r] + smS[wy][1][lane * 8u + r]) +
                                  (smS[wy][2][lane * 8u + r] + smS[wy][3][lane * 8u + r]);
                logits[r] = tot * kq_scale;
                local_max = fmaxf(local_max, logits[r]);
            } else {
                logits[r] = -INFINITY;
            }
        }
        const float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        const float new_m    = fmaxf(m_max, tile_max);
        const float alpha    = expf(m_max - new_m);

        uint16_t p_u16[8];
        float local_l = 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const float w = (logits[r] > -INFINITY) ? expf(logits[r] - new_m) : 0.0f;
            local_l += w;
            p_u16[r] = f32_to_f16_bits(w);
        }
        const float tile_l = local_l + __shfl_xor(local_l, 16, 32);
        l_sum = l_sum * alpha + tile_l;
        m_max = new_m;

        /* Rescale running O_acc[0..7] by alpha. */
        #pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                o_acc[dt][r] *= alpha;
            }
        }

        /* Assemble full 16-key P row [P[h, 0..15]] in FP16 via 4 partner shuffles (zero LDS!). */
        uint16_t a_bits[16];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t pk    = static_cast<uint32_t>(p_u16[2u * j]) | (static_cast<uint32_t>(p_u16[2u * j + 1u]) << 16u);
            const uint32_t other = __shfl_xor(pk, 16, 32);
            const uint32_t ev    = (half_w == 0u) ? pk : other;
            const uint32_t od    = (half_w == 0u) ? other : pk;
            a_bits[4u * j + 0u] = static_cast<uint16_t>(ev & 0xFFFFu);
            a_bits[4u * j + 1u] = static_cast<uint16_t>(od & 0xFFFFu);
            a_bits[4u * j + 2u] = static_cast<uint16_t>(ev >> 16u);
            a_bits[4u * j + 3u] = static_cast<uint16_t>(od >> 16u);
        }
        hy41_f16x16_t a_p;
        memcpy(&a_p, a_bits, 32u);

        /* 2c. P * V over this warp's 128 output dims (8 x 16 = 128, 4 warps = 512 exact!). */
        const uint32_t d_off = wd * 128u;
        #pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t col = d_off + dt * 16u + sub;
            hy41_f16x16_t b_v;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                b_v[k] = smKV[k][col];
            }
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b_v, a_p, o_acc[dt]);
        }
        __syncthreads();
    }

    /* 3. Normalize by 1 / l_sum and store out_latent[t, my_head, wd*128 .. wd*128+127]. */
    const float inv_l = 1.0f / l_sum;
    float *dst = out_latent + (static_cast<size_t>(t) * n_heads + my_head) * HY41_KV_LORA_RANK + wd * 128u;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t db = dt * 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            dst[db + r * 2u + half_w] = o_acc[dt][r] * inv_l;
        }
    }
#else
    (void)out_latent; (void)q_absorbed; (void)kv_cache_f16; (void)sinks_f32;
    (void)query_pos; (void)topk_tokens; (void)T; (void)n_heads; (void)kv_cap;
    (void)topk_len; (void)swa_window; (void)swa_is_ring; (void)kq_scale;
#endif
}

/* ---------------- LatentMoE Top-16 Sigmoid+Bias Router & Stacked INT4 MoE ---------------- */

__global__ void k_moe_topk_router_f32(int32_t     *out_ids,
                                      float       *out_weights,
                                      const float *logits,
                                      const float *bias,
                                      uint32_t     T,
                                      uint32_t     n_experts,
                                      uint32_t     top_k,
                                      float        routed_scaling_factor)
{
    /* 1 warp per token (sufficient for E=512, top_k=16: 16 passes over 16 elems/lane!). */
    const uint32_t t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (t >= T) return;

    const float *lrow = logits + static_cast<size_t>(t) * n_experts;
    int32_t *id_dst = out_ids + static_cast<size_t>(t) * top_k;
    float   *wt_dst = out_weights + static_cast<size_t>(t) * top_k;

    /* Load sigmoid scores & biased selection scores into thread-local registers (max 16/lane for E=512). */
    float sig_v[16];
    float sel_v[16];
    const uint32_t n_per_lane = (n_experts + 31u) >> 5u;
    for (uint32_t j = 0u; j < n_per_lane && j < 16u; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < n_experts) {
            const float s = fast_sigmoid(lrow[e]);
            sig_v[j] = s;
            sel_v[j] = bias ? (s + bias[e]) : s;
        } else {
            sig_v[j] = 0.0f;
            sel_v[j] = -INFINITY;
        }
    }

    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float best_sc = -INFINITY;
        float best_sg = 0.0f;
        uint32_t best_e = UINT32_MAX;
        uint32_t best_j = 0u;
        for (uint32_t j = 0u; j < n_per_lane && j < 16u; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < n_experts) {
                const float sc = sel_v[j];
                if (sc > best_sc || (sc == best_sc && e < best_e)) {
                    best_sc = sc;
                    best_sg = sig_v[j];
                    best_e  = e;
                    best_j  = j;
                }
            }
        }
        float win_sc = best_sc;
        float win_sg = best_sg;
        uint32_t win_e = best_e;
        for (int d = 16; d > 0; d >>= 1) {
            const float osc = __shfl_xor(win_sc, d, 32);
            const float osg = __shfl_xor(win_sg, d, 32);
            const uint32_t oe = __shfl_xor(win_e, d, 32);
            if (osc > win_sc || (osc == win_sc && oe < win_e)) {
                win_sc = osc;
                win_sg = osg;
                win_e  = oe;
            }
        }
        if (best_e == win_e) {
            sel_v[best_j] = -INFINITY; /* mask out chosen expert */
        }
        w_sum += win_sg;
        if (lane == 0u) {
            id_dst[k] = static_cast<int32_t>(win_e);
            wt_dst[k] = win_sg;
        }
    }

    if (lane == 0u) {
        const float denom = (w_sum > 1e-20f) ? w_sum : 1e-20f;
        const float factor = routed_scaling_factor / denom;
        for (uint32_t k = 0u; k < top_k; ++k) {
            wt_dst[k] *= factor;
        }
    }
}

/* Vectorized uint4 (32 nibbles/lane) decode gate_up+SwiGLU with LDS-cached routed_in! */
__global__ void k_int4_moe_gate_up_swiglu_f32(float          *inter,
                                              const uint32_t *gate_up_packed,
                                              const uint16_t *gate_up_scale,
                                              const float    *routed_in,
                                              const int32_t  *topk_ids,
                                              uint32_t        T,
                                              uint32_t        top_k,
                                              uint32_t        latent_dim,
                                              uint32_t        inter_dim,
                                              float           swiglu_limit)
{
    /* Grid: dim3((inter_dim + 7u)/8u, T * top_k), Block: 256 (8 warps = 8 output rows/block). */
    const uint32_t tk   = blockIdx.y;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (tk >= T * top_k) return;

    const uint32_t t   = tk / top_k;
    const int32_t  exp = topk_ids[tk];
    const float   *xr_global = routed_in + static_cast<size_t>(t) * latent_dim;

    __shared__ float s_in[2048];
    const float *xr = xr_global;
    if (latent_dim <= 2048u) {
        for (uint32_t d = threadIdx.x; d < latent_dim; d += blockDim.x) {
            s_in[d] = xr_global[d];
        }
        __syncthreads();
        xr = s_in;
    }
    if (row >= inter_dim) return;

    const uint32_t u4_cols = latent_dim >> 5u; /* 48 uint4s for 1536 */
    const uint32_t s_cols  = latent_dim >> 7u; /* 12 scales for 1536 */
    const size_t exp_u4_stride = static_cast<size_t>(2u * inter_dim) * u4_cols;
    const size_t exp_s_stride  = static_cast<size_t>(2u * inter_dim) * s_cols;

    const uint4    *wp_g = reinterpret_cast<const uint4 *>(gate_up_packed) + static_cast<size_t>(exp) * exp_u4_stride + static_cast<size_t>(row) * u4_cols;
    const uint16_t *ws_g = gate_up_scale + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
    const uint4    *wp_u = wp_g + static_cast<size_t>(inter_dim) * u4_cols;
    const uint16_t *ws_u = ws_g + static_cast<size_t>(inter_dim) * s_cols;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t u = lane; u < u4_cols; u += 32u) {
        const uint32_t gidx = u >> 2u;
        const float *x32 = xr + (u << 5u);
        ag += dot32_int4_u4_f32(wp_g[u], x32) * bf16_to_f32(ws_g[gidx]);
        au += dot32_int4_u4_f32(wp_u[u], x32) * bf16_to_f32(ws_u[gidx]);
    }
    ag = warp_sum32(ag);
    au = warp_sum32(au);
    if (lane == 0u) {
        inter[static_cast<size_t>(tk) * inter_dim + row] = swiglu_clamp(ag, au, swiglu_limit);
    }
}

/* Split-expert uint4 decode down_accum: 1 block of 128 threads (4 warps) per (t, row) -> 4x parallelism,
 * 4x wider loads, ZERO atomics! */
__global__ void k_int4_moe_down_accum_f32(float          *out_latent,
                                          const uint32_t *down_packed,
                                          const uint16_t *down_scale,
                                          const float    *inter,
                                          const int32_t  *topk_ids,
                                          const float    *topk_weights,
                                          uint32_t        T,
                                          uint32_t        top_k,
                                          uint32_t        latent_dim,
                                          uint32_t        inter_dim)
{
    const uint32_t row  = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t wid  = threadIdx.x >> 5u; /* 0..3 */
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= latent_dim || t >= T) return;

    const uint32_t u4_cols = inter_dim >> 5u; /* 48 uint4s for 1536 */
    const uint32_t s_cols  = inter_dim >> 7u; /* 12 scales for 1536 */
    const size_t exp_u4_stride = static_cast<size_t>(latent_dim) * u4_cols;
    const size_t exp_s_stride  = static_cast<size_t>(latent_dim) * s_cols;
    const uint4 *dp_u4 = reinterpret_cast<const uint4 *>(down_packed);

    float w_sum = 0.0f;
    for (uint32_t k = wid; k < top_k; k += 4u) {
        const size_t tk = static_cast<size_t>(t) * top_k + k;
        const int32_t exp = topk_ids[tk];
        const float   wt  = topk_weights[tk];
        const uint4    *wp = dp_u4 + static_cast<size_t>(exp) * exp_u4_stride + static_cast<size_t>(row) * u4_cols;
        const uint16_t *ws = down_scale + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
        const float    *ir = inter + tk * inter_dim;

        float acc = 0.0f;
        for (uint32_t u = lane; u < u4_cols; u += 32u) {
            acc += dot32_int4_u4_f32(wp[u], ir + (u << 5u)) * bf16_to_f32(ws[u >> 2u]);
        }
        w_sum += warp_sum32(acc) * wt;
    }

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        out_latent[static_cast<size_t>(t) * latent_dim + row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

/* ---------------- GPU-Sorted Grouped INT4 LatentMoE WMMA (Prefill T >= 2) ---------------- */

struct hy41_moe_grouped_layout {
    uint32_t *sorted_pair_idx;
    uint32_t *inv_pair_pos;
    uint32_t *tile_expert;
    uint32_t *tile_start;
    uint32_t *tile_len;
    uint32_t *d_num_tiles;
    uint16_t *sorted_in_bf16;
    uint16_t *sorted_inter_bf16;
    float    *sorted_out_f32;
    size_t    total_bytes;
    uint32_t  max_m_tiles;
};

static size_t align_up_sz(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static hy41_moe_grouped_layout make_moe_grouped_layout(void    *base_opt,
                                                       uint32_t max_T,
                                                       uint32_t top_k,
                                                       uint32_t latent_dim,
                                                       uint32_t inter_dim)
{
    hy41_moe_grouped_layout L;
    memset(&L, 0, sizeof L);
    const uint32_t M = max_T * top_k;
    /* M_tile >= 16 -> upper bound on tiles across up to 512 experts is min(M, 512 + ceil(M/16))! */
    const uint32_t max_tiles = (M < (512u + (M + 15u) / 16u)) ? M : (512u + (M + 15u) / 16u);
    L.max_m_tiles = max_tiles > 0u ? max_tiles : 1u;

    uint8_t *base = static_cast<uint8_t *>(base_opt);
    size_t off = 0u;
    auto carv = [&](size_t bytes) -> void * {
        off = align_up_sz(off, 256u);
        void *p = base ? static_cast<void *>(base + off) : nullptr;
        off += bytes;
        return p;
    };

    L.sorted_pair_idx   = static_cast<uint32_t *>(carv(static_cast<size_t>(M) * sizeof(uint32_t)));
    L.inv_pair_pos      = static_cast<uint32_t *>(carv(static_cast<size_t>(M) * sizeof(uint32_t)));
    L.tile_expert       = static_cast<uint32_t *>(carv(static_cast<size_t>(L.max_m_tiles) * sizeof(uint32_t)));
    L.tile_start        = static_cast<uint32_t *>(carv(static_cast<size_t>(L.max_m_tiles) * sizeof(uint32_t)));
    L.tile_len          = static_cast<uint32_t *>(carv(static_cast<size_t>(L.max_m_tiles) * sizeof(uint32_t)));
    L.d_num_tiles       = static_cast<uint32_t *>(carv(sizeof(uint32_t)));
    L.sorted_in_bf16    = static_cast<uint16_t *>(carv(static_cast<size_t>(M) * latent_dim * sizeof(uint16_t)));
    L.sorted_inter_bf16 = static_cast<uint16_t *>(carv(static_cast<size_t>(M) * inter_dim * sizeof(uint16_t)));
    L.sorted_out_f32    = static_cast<float    *>(carv(static_cast<size_t>(M) * latent_dim * sizeof(float)));
    L.total_bytes       = align_up_sz(off, 256u);
    return L;
}

static __device__ __forceinline__ uint32_t warp_inc_scan_u32(uint32_t v, uint32_t lane)
{
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const uint32_t up = __shfl_up(v, d, 32);
        if (lane >= d) v += up;
    }
    return v;
}

/* 1-block (512-thread) GPU bucket sort + M_TILE-row tile builder (ZERO host sync!). */
template <uint32_t M_TILE>
__global__ void k_moe_bucket_sort(const int32_t *topk_ids,
                                  uint32_t       M,
                                  uint32_t       n_experts,
                                  uint32_t      *sorted_pair_idx,
                                  uint32_t      *inv_pair_pos,
                                  uint32_t      *tile_expert,
                                  uint32_t      *tile_start,
                                  uint32_t      *tile_len,
                                  uint32_t      *d_num_tiles)
{
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cursor[512];
    __shared__ uint32_t s_wtot_cnt[16];
    __shared__ uint32_t s_wtot_til[16];

    const uint32_t tid  = threadIdx.x; /* 0..511 */
    const uint32_t wid  = tid >> 5u;   /* 0..15 */
    const uint32_t lane = tid & 31u;   /* 0..31 */

    s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < M; idx += 512u) {
        const int32_t e = topk_ids[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    const uint32_t my_cnt   = (tid < n_experts) ? s_cnt[tid] : 0u;
    const uint32_t my_tiles = (my_cnt + (M_TILE - 1u)) / M_TILE;

    const uint32_t inc_cnt = warp_inc_scan_u32(my_cnt, lane);
    const uint32_t inc_til = warp_inc_scan_u32(my_tiles, lane);
    if (lane == 31u) {
        s_wtot_cnt[wid] = inc_cnt;
        s_wtot_til[wid] = inc_til;
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t wc = (lane < 16u) ? s_wtot_cnt[lane] : 0u;
        uint32_t wt = (lane < 16u) ? s_wtot_til[lane] : 0u;
        wc = warp_inc_scan_u32(wc, lane);
        wt = warp_inc_scan_u32(wt, lane);
        if (lane < 16u) {
            s_wtot_cnt[lane] = wc;
            s_wtot_til[lane] = wt;
        }
    }
    __syncthreads();

    const uint32_t base_cnt = (wid > 0u) ? s_wtot_cnt[wid - 1u] : 0u;
    const uint32_t base_til = (wid > 0u) ? s_wtot_til[wid - 1u] : 0u;
    const uint32_t my_off   = base_cnt + inc_cnt - my_cnt;
    const uint32_t my_toff  = base_til + inc_til - my_tiles;

    s_cursor[tid] = my_off;
    if (tid == 0u) {
        d_num_tiles[0] = s_wtot_til[15];
    }
    if (tid < n_experts) {
        for (uint32_t k = 0u; k < my_tiles; ++k) {
            const uint32_t mt  = my_toff + k;
            const uint32_t p0  = my_off + k * M_TILE;
            const uint32_t rem = my_cnt - k * M_TILE;
            tile_expert[mt] = tid;
            tile_start[mt]  = p0;
            tile_len[mt]    = (rem < M_TILE) ? rem : M_TILE;
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < M; idx += 512u) {
        const int32_t e = topk_ids[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts) {
            const uint32_t pos = atomicAdd(&s_cursor[e], 1u);
            sorted_pair_idx[pos] = idx;
            inv_pair_pos[idx]    = pos;
        }
    }
}

__global__ void k_moe_gather_in_bf16(uint16_t       *sorted_in_bf16,
                                     const float    *routed_in,
                                     const uint32_t *sorted_pair_idx,
                                     uint32_t        M,
                                     uint32_t        top_k,
                                     uint32_t        latent_dim)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t pos = blockIdx.x;
    if (pos >= M) return;
    const uint32_t tok = sorted_pair_idx[pos] / top_k;
    const float *src = routed_in + static_cast<size_t>(tok) * latent_dim;
    uint16_t    *dst = sorted_in_bf16 + static_cast<size_t>(pos) * latent_dim;
    for (uint32_t d = threadIdx.x * 4u; d < latent_dim; d += blockDim.x * 4u) {
        const float4 x = *reinterpret_cast<const float4 *>(src + d);
        uint2 b4;
        b4.x = static_cast<uint32_t>(f32_to_bf16_rne(x.x)) | (static_cast<uint32_t>(f32_to_bf16_rne(x.y)) << 16u);
        b4.y = static_cast<uint32_t>(f32_to_bf16_rne(x.z)) | (static_cast<uint32_t>(f32_to_bf16_rne(x.w)) << 16u);
        *reinterpret_cast<uint2 *>(dst + d) = b4;
    }
#else
    (void)sorted_in_bf16; (void)routed_in; (void)sorted_pair_idx; (void)M; (void)top_k; (void)latent_dim;
#endif
}

#ifdef HY41_HAVE_GFX11_WMMA
static __device__ __forceinline__ void unpack_int4_u32_to_bf16(uint32_t u, float sc, hy41_bf16_t *dst8)
{
    const float bias = -8.0f * sc;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        dst8[j] = f32_to_bf16_t(fmaf(static_cast<float>((u >> (4u * j)) & 0xFu), sc, bias));
    }
}
#endif

/* Grouped 32x128 (K_tile=32, 8 warps = 256 threads, 22.5 KiB padded LDS) INT4 WMMA fused gate+up+SwiGLU -> BF16!
 *   - 32x128 N-tile halves grid blocks & smA reads vs 32x64 and uses 64-bit uint2 INT4 loads.
 *   - Hoisted group-128 scale reload (every 4 K-steps) + skips idle wy=1 WMMA when m_len <= 16! */
__global__ void k_int4_moe_grouped_gate_up_swiglu_wmma(uint16_t       *sorted_inter_bf16,
                                                       const uint16_t *sorted_in_bf16,
                                                       const uint32_t *gate_up_packed,
                                                       const uint16_t *gate_up_scale,
                                                       const uint32_t *tile_expert,
                                                       const uint32_t *tile_start,
                                                       const uint32_t *tile_len,
                                                       const uint32_t *d_num_tiles,
                                                       uint32_t        latent_dim,
                                                       uint32_t        inter_dim,
                                                       float           swiglu_limit)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[32][40];
    alignas(16) __shared__ hy41_bf16_t smBg[128][40];
    alignas(16) __shared__ hy41_bf16_t smBu[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;   /* 0..1 (2 M-halves of 16 -> 32 rows) */
    const uint32_t wx     = wid & 3u;    /* 0..3 (4 N-quarters of 32 -> 128 cols) */

    /* smA[32][32] = 1024 BF16 / 256 threads = 4 BF16 (uint2) per thread */
    const uint32_t a_row = tid >> 3u;         /* 0..31 */
    const uint32_t a_col = (tid & 7u) << 2u;  /* 0, 4, ..., 28 */
    /* smB[128][32] = 4096 elems / 256 threads = 16 nibbles (uint2!) per thread */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t gn    = tile_n + b_row;

    const uint32_t p_cols = latent_dim >> 3u;
    const uint32_t s_cols = latent_dim >> 7u;
    const size_t exp_p_off = static_cast<size_t>(exp) * (2u * inter_dim) * p_cols;
    const size_t exp_s_off = static_cast<size_t>(exp) * (2u * inter_dim) * s_cols;
    const uint32_t *wp_g_base = gate_up_packed + exp_p_off;
    const uint32_t *wp_u_base = wp_g_base + static_cast<size_t>(inter_dim) * p_cols;
    const uint16_t *ws_g_base = gate_up_scale + exp_s_off;
    const uint16_t *ws_u_base = ws_g_base + static_cast<size_t>(inter_dim) * s_cols;

    hy41_f32x8_t acc_g0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_g1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc_g = 0.0f, sc_u = 0.0f;
    const bool warp_active = (wy == 0u || m_len > 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < inter_dim) {
            const uint32_t gidx = k0 >> 7u;
            sc_g = bf16_to_f32(ws_g_base[static_cast<size_t>(gn) * s_cols + gidx]);
            sc_u = bf16_to_f32(ws_u_base[static_cast<size_t>(gn) * s_cols + gidx]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint2 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint2 *>(
                sorted_in_bf16 + static_cast<size_t>(p0 + a_row) * latent_dim + k0 + a_col);
        } else {
            uint2 z = { 0u, 0u };
            *reinterpret_cast<uint2 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < inter_dim) {
            const size_t woff = static_cast<size_t>(gn) * p_cols + ((k0 + b_col) >> 3u);
            const uint2 wg = *reinterpret_cast<const uint2 *>(wp_g_base + woff);
            const uint2 wu = *reinterpret_cast<const uint2 *>(wp_u_base + woff);
            unpack_int4_u32_to_bf16(wg.x, sc_g, &smBg[b_row][b_col]);
            unpack_int4_u32_to_bf16(wg.y, sc_g, &smBg[b_row][b_col + 8u]);
            unpack_int4_u32_to_bf16(wu.x, sc_u, &smBu[b_row][b_col]);
            unpack_int4_u32_to_bf16(wu.y, sc_u, &smBu[b_row][b_col + 8u]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col + 8u]) = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (warp_active) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0  = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t bg0 = load_bf16x16_lds(&smBg[nb][kk]);
                const hy41_bf16x16_t bu0 = load_bf16x16_lds(&smBu[nb][kk]);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a0, acc_g0);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a0, acc_u0);
                const hy41_bf16x16_t bg1 = load_bf16x16_lds(&smBg[nb + 16u][kk]);
                const hy41_bf16x16_t bu1 = load_bf16x16_lds(&smBu[nb + 16u][kk]);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg1, a0, acc_g1);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu1, a0, acc_u1);
            }
        }
        __syncthreads();
    }

    const uint32_t m_local = wy * 16u + sub;
    if (m_local < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + m_local) * inter_dim;
        const uint32_t n0_base = tile_n + wx * 32u;
        const uint32_t n1_base = n0_base + 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc_g0[r], acc_u0[r], swiglu_limit));
            if (n1 < inter_dim) dst[n1] = f32_to_bf16_rne(swiglu_clamp(acc_g1[r], acc_u1[r], swiglu_limit));
        }
    }
#else
    (void)sorted_inter_bf16; (void)sorted_in_bf16; (void)gate_up_packed; (void)gate_up_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim; (void)swiglu_limit;
#endif
}

/* Grouped 32x128 (K_tile=32, 8 warps = 256 threads, 12.5 KiB padded LDS) INT4 WMMA down_proj -> F32! */
__global__ void k_int4_moe_grouped_down_wmma(float          *sorted_out_f32,
                                             const uint16_t *sorted_inter_bf16,
                                             const uint32_t *down_packed,
                                             const uint16_t *down_scale,
                                             const uint32_t *tile_expert,
                                             const uint32_t *tile_start,
                                             const uint32_t *tile_len,
                                             const uint32_t *d_num_tiles,
                                             uint32_t        latent_dim,
                                             uint32_t        inter_dim)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[32][40];
    alignas(16) __shared__ hy41_bf16_t smB[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;   /* 0..1 (2 M-halves of 16 -> 32 rows) */
    const uint32_t wx     = wid & 3u;    /* 0..3 (4 N-quarters of 32 -> 128 cols) */

    const uint32_t a_row = tid >> 3u;
    const uint32_t a_col = (tid & 7u) << 2u;
    const uint32_t b_row = tid >> 1u;
    const uint32_t b_col = (tid & 1u) << 4u;
    const uint32_t gn    = tile_n + b_row;

    const uint32_t p_cols = inter_dim >> 3u;
    const uint32_t s_cols = inter_dim >> 7u;
    const uint32_t *wp_base = down_packed + static_cast<size_t>(exp) * latent_dim * p_cols;
    const uint16_t *ws_base = down_scale  + static_cast<size_t>(exp) * latent_dim * s_cols;

    hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc = 0.0f;
    const bool warp_active = (wy == 0u || m_len > 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < latent_dim) {
            sc = bf16_to_f32(ws_base[static_cast<size_t>(gn) * s_cols + (k0 >> 7u)]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint2 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint2 *>(
                sorted_inter_bf16 + static_cast<size_t>(p0 + a_row) * inter_dim + k0 + a_col);
        } else {
            uint2 z = { 0u, 0u };
            *reinterpret_cast<uint2 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < latent_dim) {
            const size_t woff = static_cast<size_t>(gn) * p_cols + ((k0 + b_col) >> 3u);
            const uint2 w2 = *reinterpret_cast<const uint2 *>(wp_base + woff);
            unpack_int4_u32_to_bf16(w2.x, sc, &smB[b_row][b_col]);
            unpack_int4_u32_to_bf16(w2.y, sc, &smB[b_row][b_col + 8u]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (warp_active) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[nb][kk]);
                const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
            }
        }
        __syncthreads();
    }

    const uint32_t m_local = wy * 16u + sub;
    if (m_local < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + m_local) * latent_dim;
        const uint32_t n0_base = tile_n + wx * 32u;
        const uint32_t n1_base = n0_base + 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc0[r];
            if (n1 < latent_dim) dst[n1] = acc1[r];
        }
    }
#else
    (void)sorted_out_f32; (void)sorted_inter_bf16; (void)down_packed; (void)down_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim;
#endif
}

/* Grouped 64x128 (K_tile=32, 8 warps = 256 threads, 25 KiB padded LDS) INT4 WMMA gate+up+SwiGLU -> BF16!
 *   - Reuses unpacked smBg/smBu weights across up to 64 rows per hot expert (2x weight reuse vs 32x128),
 *     loading each smBg/smBu tile ONCE from LDS for both 32-row halves and skipping idle halves! */
__global__ void k_int4_moe_grouped_gate_up_swiglu_wmma64(uint16_t       *sorted_inter_bf16,
                                                         const uint16_t *sorted_in_bf16,
                                                         const uint32_t *gate_up_packed,
                                                         const uint16_t *gate_up_scale,
                                                         const uint32_t *tile_expert,
                                                         const uint32_t *tile_start,
                                                         const uint32_t *tile_len,
                                                         const uint32_t *d_num_tiles,
                                                         uint32_t        latent_dim,
                                                         uint32_t        inter_dim,
                                                         float           swiglu_limit)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[64][40];
    alignas(16) __shared__ hy41_bf16_t smBg[128][40];
    alignas(16) __shared__ hy41_bf16_t smBu[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;   /* 0..1 */
    const uint32_t wx     = wid & 3u;    /* 0..3 */

    /* smA[64][32] = 2048 BF16 / 256 threads = 8 BF16 (uint4) per thread */
    const uint32_t a_row = tid >> 2u;         /* 0..63 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t gn    = tile_n + b_row;

    const uint32_t p_cols = latent_dim >> 3u;
    const uint32_t s_cols = latent_dim >> 7u;
    const size_t exp_p_off = static_cast<size_t>(exp) * (2u * inter_dim) * p_cols;
    const size_t exp_s_off = static_cast<size_t>(exp) * (2u * inter_dim) * s_cols;
    const uint32_t *wp_g_base = gate_up_packed + exp_p_off;
    const uint32_t *wp_u_base = wp_g_base + static_cast<size_t>(inter_dim) * p_cols;
    const uint16_t *ws_g_base = gate_up_scale + exp_s_off;
    const uint16_t *ws_u_base = ws_g_base + static_cast<size_t>(inter_dim) * s_cols;

    hy41_f32x8_t acc_g0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_g1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_g0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_g1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_u0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_u1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc_g = 0.0f, sc_u = 0.0f;
    const bool active0 = (wy == 0u || m_len > 16u);
    const bool active1 = (m_len > 32u + wy * 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < inter_dim) {
            const uint32_t gidx = k0 >> 7u;
            sc_g = bf16_to_f32(ws_g_base[static_cast<size_t>(gn) * s_cols + gidx]);
            sc_u = bf16_to_f32(ws_u_base[static_cast<size_t>(gn) * s_cols + gidx]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint4 *>(
                sorted_in_bf16 + static_cast<size_t>(p0 + a_row) * latent_dim + k0 + a_col);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < inter_dim) {
            const size_t woff = static_cast<size_t>(gn) * p_cols + ((k0 + b_col) >> 3u);
            const uint2 wg = *reinterpret_cast<const uint2 *>(wp_g_base + woff);
            const uint2 wu = *reinterpret_cast<const uint2 *>(wp_u_base + woff);
            unpack_int4_u32_to_bf16(wg.x, sc_g, &smBg[b_row][b_col]);
            unpack_int4_u32_to_bf16(wg.y, sc_g, &smBg[b_row][b_col + 8u]);
            unpack_int4_u32_to_bf16(wu.x, sc_u, &smBu[b_row][b_col]);
            unpack_int4_u32_to_bf16(wu.y, sc_u, &smBu[b_row][b_col + 8u]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col + 8u]) = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (active0) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0  = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t a1  = active1 ? load_bf16x16_lds(&smA[32u + wy * 16u + sub][kk]) : a0;
                const hy41_bf16x16_t bg0 = load_bf16x16_lds(&smBg[nb][kk]);
                const hy41_bf16x16_t bu0 = load_bf16x16_lds(&smBu[nb][kk]);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a0, acc_g0);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a0, acc_u0);
                if (active1) {
                    acc2_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a1, acc2_g0);
                    acc2_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a1, acc2_u0);
                }
                const hy41_bf16x16_t bg1 = load_bf16x16_lds(&smBg[nb + 16u][kk]);
                const hy41_bf16x16_t bu1 = load_bf16x16_lds(&smBu[nb + 16u][kk]);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg1, a0, acc_g1);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu1, a0, acc_u1);
                if (active1) {
                    acc2_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg1, a1, acc2_g1);
                    acc2_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu1, a1, acc2_u1);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t n0_base = tile_n + wx * 32u;
    const uint32_t n1_base = n0_base + 16u;
    const uint32_t m0_local = wy * 16u + sub;
    if (m0_local < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + m0_local) * inter_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc_g0[r], acc_u0[r], swiglu_limit));
            if (n1 < inter_dim) dst[n1] = f32_to_bf16_rne(swiglu_clamp(acc_g1[r], acc_u1[r], swiglu_limit));
        }
    }
    const uint32_t m1_local = 32u + m0_local;
    if (m1_local < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + m1_local) * inter_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc2_g0[r], acc2_u0[r], swiglu_limit));
            if (n1 < inter_dim) dst[n1] = f32_to_bf16_rne(swiglu_clamp(acc2_g1[r], acc2_u1[r], swiglu_limit));
        }
    }
#else
    (void)sorted_inter_bf16; (void)sorted_in_bf16; (void)gate_up_packed; (void)gate_up_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim; (void)swiglu_limit;
#endif
}

/* Grouped 64x128 (K_tile=32, 8 warps = 256 threads, 15 KiB padded LDS) INT4 WMMA down_proj -> F32! */
__global__ void k_int4_moe_grouped_down_wmma64(float          *sorted_out_f32,
                                               const uint16_t *sorted_inter_bf16,
                                               const uint32_t *down_packed,
                                               const uint16_t *down_scale,
                                               const uint32_t *tile_expert,
                                               const uint32_t *tile_start,
                                               const uint32_t *tile_len,
                                               const uint32_t *d_num_tiles,
                                               uint32_t        latent_dim,
                                               uint32_t        inter_dim)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[64][40];
    alignas(16) __shared__ hy41_bf16_t smB[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;
    const uint32_t wx     = wid & 3u;

    const uint32_t a_row = tid >> 2u;         /* 0..63 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t gn    = tile_n + b_row;

    const uint32_t p_cols = inter_dim >> 3u;
    const uint32_t s_cols = inter_dim >> 7u;
    const uint32_t *wp_base = down_packed + static_cast<size_t>(exp) * latent_dim * p_cols;
    const uint16_t *ws_base = down_scale  + static_cast<size_t>(exp) * latent_dim * s_cols;

    hy41_f32x8_t acc0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc20 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc21 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc = 0.0f;
    const bool active0 = (wy == 0u || m_len > 16u);
    const bool active1 = (m_len > 32u + wy * 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < latent_dim) {
            sc = bf16_to_f32(ws_base[static_cast<size_t>(gn) * s_cols + (k0 >> 7u)]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint4 *>(
                sorted_inter_bf16 + static_cast<size_t>(p0 + a_row) * inter_dim + k0 + a_col);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < latent_dim) {
            const size_t woff = static_cast<size_t>(gn) * p_cols + ((k0 + b_col) >> 3u);
            const uint2 w2 = *reinterpret_cast<const uint2 *>(wp_base + woff);
            unpack_int4_u32_to_bf16(w2.x, sc, &smB[b_row][b_col]);
            unpack_int4_u32_to_bf16(w2.y, sc, &smB[b_row][b_col + 8u]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (active0) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t a1 = active1 ? load_bf16x16_lds(&smA[32u + wy * 16u + sub][kk]) : a0;
                const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[nb][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
                if (active1) acc20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc20);
                const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
                if (active1) acc21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc21);
            }
        }
        __syncthreads();
    }

    const uint32_t n0_base = tile_n + wx * 32u;
    const uint32_t n1_base = n0_base + 16u;
    const uint32_t m0_local = wy * 16u + sub;
    if (m0_local < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + m0_local) * latent_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc0[r];
            if (n1 < latent_dim) dst[n1] = acc1[r];
        }
    }
    const uint32_t m1_local = 32u + m0_local;
    if (m1_local < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + m1_local) * latent_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc20[r];
            if (n1 < latent_dim) dst[n1] = acc21[r];
        }
    }
#else
    (void)sorted_out_f32; (void)sorted_inter_bf16; (void)down_packed; (void)down_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim;
#endif
}

/* Grouped multi-token exact F32 INT4 MoE GEMV (2 <= T <= 8, m_len <= T <= 8 per active expert!):
 * dedicated m_len==1 fast path + fully unrolled MAX_M VGPR path (ZERO AMDGPU scratch spill!). */
template <uint32_t MAX_M>
__global__ void k_int4_moe_grouped_gate_up_swiglu_gemv_f32(float          *sorted_inter_f32,
                                                           const float    *routed_in,
                                                           const uint32_t *sorted_pair_idx,
                                                           const uint32_t *gate_up_packed,
                                                           const uint16_t *gate_up_scale,
                                                           const uint32_t *tile_expert,
                                                           const uint32_t *tile_start,
                                                           const uint32_t *tile_len,
                                                           const uint32_t *d_num_tiles,
                                                           uint32_t        top_k,
                                                           uint32_t        latent_dim,
                                                           uint32_t        inter_dim,
                                                           float           swiglu_limit)
{
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (row >= inter_dim) return;

    const uint32_t exp   = tile_expert[mt];
    const uint32_t p0    = tile_start[mt];
    const uint32_t m_len = tile_len[mt];

    const uint32_t u4_cols = latent_dim >> 5u;
    const uint32_t s_cols  = latent_dim >> 7u;
    const size_t exp_u4_stride = static_cast<size_t>(2u * inter_dim) * u4_cols;
    const size_t exp_s_stride  = static_cast<size_t>(2u * inter_dim) * s_cols;

    const uint4    *wp_g = reinterpret_cast<const uint4 *>(gate_up_packed) + static_cast<size_t>(exp) * exp_u4_stride + static_cast<size_t>(row) * u4_cols;
    const uint16_t *ws_g = gate_up_scale + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
    const uint4    *wp_u = wp_g + static_cast<size_t>(inter_dim) * u4_cols;
    const uint16_t *ws_u = ws_g + static_cast<size_t>(inter_dim) * s_cols;

    if (m_len == 1u) {
        const float *xin = routed_in + static_cast<size_t>(sorted_pair_idx[p0] / top_k) * latent_dim;
        float ag0 = 0.0f, au0 = 0.0f;
        for (uint32_t u = lane; u < u4_cols; u += 32u) {
            const uint32_t gidx = u >> 2u;
            const float *x32 = xin + (u << 5u);
            ag0 += dot32_int4_u4_f32(wp_g[u], x32) * bf16_to_f32(ws_g[gidx]);
            au0 += dot32_int4_u4_f32(wp_u[u], x32) * bf16_to_f32(ws_u[gidx]);
        }
        const float sg = warp_sum32(ag0);
        const float su = warp_sum32(au0);
        if (lane == 0u) sorted_inter_f32[static_cast<size_t>(p0) * inter_dim + row] = swiglu_clamp(sg, su, swiglu_limit);
        return;
    }

    uint32_t tok_idx[MAX_M];
    float ag[MAX_M];
    float au[MAX_M];
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        tok_idx[m] = (m < m_len) ? (sorted_pair_idx[p0 + m] / top_k) : 0u;
        ag[m] = 0.0f;
        au[m] = 0.0f;
    }
    for (uint32_t u = lane; u < u4_cols; u += 32u) {
        const uint32_t gidx = u >> 2u;
        const uint4 wg = wp_g[u];
        const uint4 wu = wp_u[u];
        const float sc_g = bf16_to_f32(ws_g[gidx]);
        const float sc_u = bf16_to_f32(ws_u[gidx]);
        const uint32_t col_off = u << 5u;
        #pragma unroll
        for (uint32_t m = 0u; m < MAX_M; ++m) {
            if (m < m_len) {
                const float *x32 = routed_in + static_cast<size_t>(tok_idx[m]) * latent_dim + col_off;
                ag[m] += dot32_int4_u4_f32(wg, x32) * sc_g;
                au[m] += dot32_int4_u4_f32(wu, x32) * sc_u;
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        if (m < m_len) {
            const float sg = warp_sum32(ag[m]);
            const float su = warp_sum32(au[m]);
            if (lane == 0u) {
                sorted_inter_f32[static_cast<size_t>(p0 + m) * inter_dim + row] = swiglu_clamp(sg, su, swiglu_limit);
            }
        }
    }
}

template <uint32_t MAX_M>
__global__ void k_int4_moe_grouped_down_gemv_f32(float          *sorted_out_f32,
                                                 const float    *sorted_inter_f32,
                                                 const uint32_t *down_packed,
                                                 const uint16_t *down_scale,
                                                 const uint32_t *tile_expert,
                                                 const uint32_t *tile_start,
                                                 const uint32_t *tile_len,
                                                 const uint32_t *d_num_tiles,
                                                 uint32_t        latent_dim,
                                                 uint32_t        inter_dim)
{
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (row >= latent_dim) return;

    const uint32_t exp   = tile_expert[mt];
    const uint32_t p0    = tile_start[mt];
    const uint32_t m_len = tile_len[mt];

    const uint32_t u4_cols = inter_dim >> 5u;
    const uint32_t s_cols  = inter_dim >> 7u;
    const uint4    *wp = reinterpret_cast<const uint4 *>(down_packed) + (static_cast<size_t>(exp) * latent_dim + row) * u4_cols;
    const uint16_t *ws = down_scale + (static_cast<size_t>(exp) * latent_dim + row) * s_cols;

    if (m_len == 1u) {
        const float *ir0 = sorted_inter_f32 + static_cast<size_t>(p0) * inter_dim;
        float acc0 = 0.0f;
        for (uint32_t u = lane; u < u4_cols; u += 32u) {
            acc0 += dot32_int4_u4_f32(wp[u], ir0 + (u << 5u)) * bf16_to_f32(ws[u >> 2u]);
        }
        const float sum = warp_sum32(acc0);
        if (lane == 0u) sorted_out_f32[static_cast<size_t>(p0) * latent_dim + row] = sum;
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t u = lane; u < u4_cols; u += 32u) {
        const uint4 wd = wp[u];
        const float sc = bf16_to_f32(ws[u >> 2u]);
        const uint32_t col_off = u << 5u;
        #pragma unroll
        for (uint32_t m = 0u; m < MAX_M; ++m) {
            if (m < m_len) {
                const float *ir = sorted_inter_f32 + static_cast<size_t>(p0 + m) * inter_dim + col_off;
                acc[m] += dot32_int4_u4_f32(wd, ir) * sc;
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        if (m < m_len) {
            const float sum = warp_sum32(acc[m]);
            if (lane == 0u) sorted_out_f32[static_cast<size_t>(p0 + m) * latent_dim + row] = sum;
        }
    }
}

/* Deterministic zero-atomic weighted reduction over top_k sorted expert outputs. */
__global__ void k_moe_weighted_reduce(float          *out_latent,
                                      const float    *sorted_out_f32,
                                      const uint32_t *inv_pair_pos,
                                      const float    *topk_weights,
                                      uint32_t        T,
                                      uint32_t        top_k,
                                      uint32_t        latent_dim)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= latent_dim) return;

    float sum = 0.0f;
    const uint32_t base = t * top_k;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t pos = inv_pair_pos[base + k];
        sum = fmaf(topk_weights[base + k], sorted_out_f32[static_cast<size_t>(pos) * latent_dim + d], sum);
    }
    out_latent[static_cast<size_t>(t) * latent_dim + d] = sum;
}

/* Deterministic zero-atomic 4-partial weighted reduction matching split-expert T=1 down_accum! */
__global__ void k_moe_weighted_reduce4(float          *out_latent,
                                       const float    *sorted_out_f32,
                                       const uint32_t *inv_pair_pos,
                                       const float    *topk_weights,
                                       uint32_t        T,
                                       uint32_t        top_k,
                                       uint32_t        latent_dim)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= latent_dim) return;

    float sums[4] = {};
    const uint32_t base = t * top_k;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t pos = inv_pair_pos[base + k];
        sums[k & 3u] = fmaf(topk_weights[base + k],
                            sorted_out_f32[static_cast<size_t>(pos) * latent_dim + d], sums[k & 3u]);
    }
    out_latent[static_cast<size_t>(t) * latent_dim + d] = sums[0] + sums[1] + sums[2] + sums[3];
}

/* ---------------- Stacked Symmetric Group-128 INT8 Routed MoE Kernels ---------------- */

static __device__ __forceinline__ float dot4_i8_u32_f32(uint32_t u, float4 x)
{
    const int32_t s = static_cast<int32_t>(u);
    float acc = static_cast<float>(static_cast<int8_t>(s)) * x.x;
    acc = fmaf(static_cast<float>(static_cast<int8_t>(s >> 8)),  x.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(s >> 16)), x.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>(s >> 24)), x.w, acc);
    return acc;
}

static __device__ __forceinline__ float dot16_i8_u4_f32(uint4 w16, const float *x16)
{
    const float4 x0 = *reinterpret_cast<const float4 *>(x16);
    const float4 x1 = *reinterpret_cast<const float4 *>(x16 + 4u);
    const float4 x2 = *reinterpret_cast<const float4 *>(x16 + 8u);
    const float4 x3 = *reinterpret_cast<const float4 *>(x16 + 12u);
    return (dot4_i8_u32_f32(w16.x, x0) + dot4_i8_u32_f32(w16.y, x1)) +
           (dot4_i8_u32_f32(w16.z, x2) + dot4_i8_u32_f32(w16.w, x3));
}

#ifdef HY41_HAVE_GFX11_WMMA
static __device__ __forceinline__ void unpack_i8_u32_to_bf16(uint32_t u, float sc, hy41_bf16_t *dst4)
{
    const int32_t s = static_cast<int32_t>(u);
    dst4[0] = f32_to_bf16_t(static_cast<float>(static_cast<int8_t>(s))       * sc);
    dst4[1] = f32_to_bf16_t(static_cast<float>(static_cast<int8_t>(s >> 8))  * sc);
    dst4[2] = f32_to_bf16_t(static_cast<float>(static_cast<int8_t>(s >> 16)) * sc);
    dst4[3] = f32_to_bf16_t(static_cast<float>(static_cast<int8_t>(s >> 24)) * sc);
}

static __device__ __forceinline__ void unpack_i8_u4_to_bf16(uint4 w16, float sc, hy41_bf16_t *dst16)
{
    unpack_i8_u32_to_bf16(w16.x, sc, dst16);
    unpack_i8_u32_to_bf16(w16.y, sc, dst16 + 4u);
    unpack_i8_u32_to_bf16(w16.z, sc, dst16 + 8u);
    unpack_i8_u32_to_bf16(w16.w, sc, dst16 + 12u);
}
#endif

__global__ void k_int8_moe_gate_up_swiglu_f32(float          *inter,
                                              const int8_t   *gate_up_i8,
                                              const uint16_t *gate_up_scale,
                                              const float    *routed_in,
                                              const int32_t  *topk_ids,
                                              uint32_t        T,
                                              uint32_t        top_k,
                                              uint32_t        latent_dim,
                                              uint32_t        inter_dim,
                                              float           swiglu_limit)
{
    const uint32_t tk   = blockIdx.y;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (tk >= T * top_k) return;

    const uint32_t t   = tk / top_k;
    const int32_t  exp = topk_ids[tk];
    const float   *xr_global = routed_in + static_cast<size_t>(t) * latent_dim;

    __shared__ float s_in[2048];
    const float *xr = xr_global;
    if (latent_dim <= 2048u) {
        for (uint32_t d = threadIdx.x; d < latent_dim; d += blockDim.x) {
            s_in[d] = xr_global[d];
        }
        __syncthreads();
        xr = s_in;
    }
    if (row >= inter_dim) return;

    const uint32_t u4_cols = latent_dim >> 4u; /* 96 uint4s for 1536 */
    const uint32_t s_cols  = latent_dim >> 7u; /* 12 scales for 1536 */
    const size_t exp_u4_stride = static_cast<size_t>(2u * inter_dim) * u4_cols;
    const size_t exp_s_stride  = static_cast<size_t>(2u * inter_dim) * s_cols;

    const uint4    *wp_g = reinterpret_cast<const uint4 *>(gate_up_i8) + static_cast<size_t>(exp) * exp_u4_stride + static_cast<size_t>(row) * u4_cols;
    const uint16_t *ws_g = gate_up_scale + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
    const uint4    *wp_u = wp_g + static_cast<size_t>(inter_dim) * u4_cols;
    const uint16_t *ws_u = ws_g + static_cast<size_t>(inter_dim) * s_cols;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t u = lane; u < u4_cols; u += 32u) {
        const uint32_t gidx = u >> 3u;
        const float *x16 = xr + (u << 4u);
        ag += dot16_i8_u4_f32(wp_g[u], x16) * bf16_to_f32(ws_g[gidx]);
        au += dot16_i8_u4_f32(wp_u[u], x16) * bf16_to_f32(ws_u[gidx]);
    }
    ag = warp_sum32(ag);
    au = warp_sum32(au);
    if (lane == 0u) {
        inter[static_cast<size_t>(tk) * inter_dim + row] = swiglu_clamp(ag, au, swiglu_limit);
    }
}

__global__ void k_int8_moe_down_accum_f32(float          *out_latent,
                                          const int8_t   *down_i8,
                                          const uint16_t *down_scale,
                                          const float    *inter,
                                          const int32_t  *topk_ids,
                                          const float    *topk_weights,
                                          uint32_t        T,
                                          uint32_t        top_k,
                                          uint32_t        latent_dim,
                                          uint32_t        inter_dim)
{
    const uint32_t row  = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t wid  = threadIdx.x >> 5u; /* 0..3 */
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= latent_dim || t >= T) return;

    const uint32_t u4_cols = inter_dim >> 4u; /* 96 uint4s for 1536 */
    const uint32_t s_cols  = inter_dim >> 7u; /* 12 scales for 1536 */
    const size_t exp_u4_stride = static_cast<size_t>(latent_dim) * u4_cols;
    const size_t exp_s_stride  = static_cast<size_t>(latent_dim) * s_cols;
    const uint4 *dp_u4 = reinterpret_cast<const uint4 *>(down_i8);

    float w_sum = 0.0f;
    for (uint32_t k = wid; k < top_k; k += 4u) {
        const size_t tk = static_cast<size_t>(t) * top_k + k;
        const int32_t exp = topk_ids[tk];
        const float   wt  = topk_weights[tk];
        const uint4    *wp = dp_u4 + static_cast<size_t>(exp) * exp_u4_stride + static_cast<size_t>(row) * u4_cols;
        const uint16_t *ws = down_scale + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
        const float    *ir = inter + tk * inter_dim;

        float acc = 0.0f;
        for (uint32_t u = lane; u < u4_cols; u += 32u) {
            acc += dot16_i8_u4_f32(wp[u], ir + (u << 4u)) * bf16_to_f32(ws[u >> 3u]);
        }
        w_sum += warp_sum32(acc) * wt;
    }

    __shared__ float s_w[4];
    if (lane == 0u) s_w[wid] = w_sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        out_latent[static_cast<size_t>(t) * latent_dim + row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

template <uint32_t MAX_M>
__global__ void k_int8_moe_grouped_gate_up_swiglu_gemv_f32(float          *sorted_inter_f32,
                                                           const float    *routed_in,
                                                           const uint32_t *sorted_pair_idx,
                                                           const int8_t   *gate_up_i8,
                                                           const uint16_t *gate_up_scale,
                                                           const uint32_t *tile_expert,
                                                           const uint32_t *tile_start,
                                                           const uint32_t *tile_len,
                                                           const uint32_t *d_num_tiles,
                                                           uint32_t        top_k,
                                                           uint32_t        latent_dim,
                                                           uint32_t        inter_dim,
                                                           float           swiglu_limit)
{
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (row >= inter_dim) return;

    const uint32_t exp   = tile_expert[mt];
    const uint32_t p0    = tile_start[mt];
    const uint32_t m_len = tile_len[mt];

    const uint32_t u4_cols = latent_dim >> 4u;
    const uint32_t s_cols  = latent_dim >> 7u;
    const size_t exp_u4_stride = static_cast<size_t>(2u * inter_dim) * u4_cols;
    const size_t exp_s_stride  = static_cast<size_t>(2u * inter_dim) * s_cols;

    const uint4    *wp_g = reinterpret_cast<const uint4 *>(gate_up_i8) + static_cast<size_t>(exp) * exp_u4_stride + static_cast<size_t>(row) * u4_cols;
    const uint16_t *ws_g = gate_up_scale + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
    const uint4    *wp_u = wp_g + static_cast<size_t>(inter_dim) * u4_cols;
    const uint16_t *ws_u = ws_g + static_cast<size_t>(inter_dim) * s_cols;

    if (m_len == 1u) {
        const float *xin = routed_in + static_cast<size_t>(sorted_pair_idx[p0] / top_k) * latent_dim;
        float ag0 = 0.0f, au0 = 0.0f;
        for (uint32_t u = lane; u < u4_cols; u += 32u) {
            const uint32_t gidx = u >> 3u;
            const float *x16 = xin + (u << 4u);
            ag0 += dot16_i8_u4_f32(wp_g[u], x16) * bf16_to_f32(ws_g[gidx]);
            au0 += dot16_i8_u4_f32(wp_u[u], x16) * bf16_to_f32(ws_u[gidx]);
        }
        const float sg = warp_sum32(ag0);
        const float su = warp_sum32(au0);
        if (lane == 0u) sorted_inter_f32[static_cast<size_t>(p0) * inter_dim + row] = swiglu_clamp(sg, su, swiglu_limit);
        return;
    }

    uint32_t tok_idx[MAX_M];
    float ag[MAX_M];
    float au[MAX_M];
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        tok_idx[m] = (m < m_len) ? (sorted_pair_idx[p0 + m] / top_k) : 0u;
        ag[m] = 0.0f;
        au[m] = 0.0f;
    }
    for (uint32_t u = lane; u < u4_cols; u += 32u) {
        const uint32_t gidx = u >> 3u;
        const uint4 wg = wp_g[u];
        const uint4 wu = wp_u[u];
        const float sc_g = bf16_to_f32(ws_g[gidx]);
        const float sc_u = bf16_to_f32(ws_u[gidx]);
        const uint32_t col_off = u << 4u;
        #pragma unroll
        for (uint32_t m = 0u; m < MAX_M; ++m) {
            if (m < m_len) {
                const float *x16 = routed_in + static_cast<size_t>(tok_idx[m]) * latent_dim + col_off;
                ag[m] += dot16_i8_u4_f32(wg, x16) * sc_g;
                au[m] += dot16_i8_u4_f32(wu, x16) * sc_u;
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        if (m < m_len) {
            const float sg = warp_sum32(ag[m]);
            const float su = warp_sum32(au[m]);
            if (lane == 0u) {
                sorted_inter_f32[static_cast<size_t>(p0 + m) * inter_dim + row] = swiglu_clamp(sg, su, swiglu_limit);
            }
        }
    }
}

template <uint32_t MAX_M>
__global__ void k_int8_moe_grouped_down_gemv_f32(float          *sorted_out_f32,
                                                 const float    *sorted_inter_f32,
                                                 const int8_t   *down_i8,
                                                 const uint16_t *down_scale,
                                                 const uint32_t *tile_expert,
                                                 const uint32_t *tile_start,
                                                 const uint32_t *tile_len,
                                                 const uint32_t *d_num_tiles,
                                                 uint32_t        latent_dim,
                                                 uint32_t        inter_dim)
{
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (row >= latent_dim) return;

    const uint32_t exp   = tile_expert[mt];
    const uint32_t p0    = tile_start[mt];
    const uint32_t m_len = tile_len[mt];

    const uint32_t u4_cols = inter_dim >> 4u;
    const uint32_t s_cols  = inter_dim >> 7u;
    const uint4    *wp = reinterpret_cast<const uint4 *>(down_i8) + (static_cast<size_t>(exp) * latent_dim + row) * u4_cols;
    const uint16_t *ws = down_scale + (static_cast<size_t>(exp) * latent_dim + row) * s_cols;

    if (m_len == 1u) {
        const float *ir0 = sorted_inter_f32 + static_cast<size_t>(p0) * inter_dim;
        float acc0 = 0.0f;
        for (uint32_t u = lane; u < u4_cols; u += 32u) {
            acc0 += dot16_i8_u4_f32(wp[u], ir0 + (u << 4u)) * bf16_to_f32(ws[u >> 3u]);
        }
        const float sum = warp_sum32(acc0);
        if (lane == 0u) sorted_out_f32[static_cast<size_t>(p0) * latent_dim + row] = sum;
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t u = lane; u < u4_cols; u += 32u) {
        const uint4 wd = wp[u];
        const float sc = bf16_to_f32(ws[u >> 3u]);
        const uint32_t col_off = u << 4u;
        #pragma unroll
        for (uint32_t m = 0u; m < MAX_M; ++m) {
            if (m < m_len) {
                const float *ir = sorted_inter_f32 + static_cast<size_t>(p0 + m) * inter_dim + col_off;
                acc[m] += dot16_i8_u4_f32(wd, ir) * sc;
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        if (m < m_len) {
            const float sum = warp_sum32(acc[m]);
            if (lane == 0u) sorted_out_f32[static_cast<size_t>(p0 + m) * latent_dim + row] = sum;
        }
    }
}

/* Grouped 16x128 (K_tile=32, 8 warps = 1x8 N-split, 21.25 KiB padded LDS) INT8 WMMA gate+up+SwiGLU!
 * Optimized for sparse short-prefill tiles (9 <= T <= 64, typical m_len <= 16): all 8 warps stay 100%
 * active across N=128 with only 2 accumulators/warp (~60 VGPRs -> 2-3x occupancy vs 64x128!). */
__global__ void k_int8_moe_grouped_gate_up_swiglu_wmma16(uint16_t       *sorted_inter_bf16,
                                                         const uint16_t *sorted_in_bf16,
                                                         const int8_t   *gate_up_i8,
                                                         const uint16_t *gate_up_scale,
                                                         const uint32_t *tile_expert,
                                                         const uint32_t *tile_start,
                                                         const uint32_t *tile_len,
                                                         const uint32_t *d_num_tiles,
                                                         uint32_t        latent_dim,
                                                         uint32_t        inter_dim,
                                                         float           swiglu_limit)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[16][40];
    alignas(16) __shared__ hy41_bf16_t smBg[128][40];
    alignas(16) __shared__ hy41_bf16_t smBu[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 (8 N-slabs of 16 -> 128 cols!) */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    /* smA[16][32] = 512 BF16 / 256 threads = 2 BF16 (uint32_t) per thread */
    const uint32_t a_row = tid >> 4u;         /* 0..15 */
    const uint32_t a_col = (tid & 15u) << 1u; /* 0, 2, ..., 30 */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t gn    = tile_n + b_row;

    const uint32_t u4_cols = latent_dim >> 4u;
    const uint32_t s_cols  = latent_dim >> 7u;
    const size_t exp_u4_off = static_cast<size_t>(exp) * (2u * inter_dim) * u4_cols;
    const size_t exp_s_off  = static_cast<size_t>(exp) * (2u * inter_dim) * s_cols;
    const uint4    *wp_g_base = reinterpret_cast<const uint4 *>(gate_up_i8) + exp_u4_off;
    const uint4    *wp_u_base = wp_g_base + static_cast<size_t>(inter_dim) * u4_cols;
    const uint16_t *ws_g_base = gate_up_scale + exp_s_off;
    const uint16_t *ws_u_base = ws_g_base + static_cast<size_t>(inter_dim) * s_cols;

    hy41_f32x8_t acc_g = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc_g = 0.0f, sc_u = 0.0f;
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < inter_dim) {
            const uint32_t gidx = k0 >> 7u;
            sc_g = bf16_to_f32(ws_g_base[static_cast<size_t>(gn) * s_cols + gidx]);
            sc_u = bf16_to_f32(ws_u_base[static_cast<size_t>(gn) * s_cols + gidx]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint32_t *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint32_t *>(
                sorted_in_bf16 + static_cast<size_t>(p0 + a_row) * latent_dim + k0 + a_col);
        } else {
            *reinterpret_cast<uint32_t *>(&smA[a_row][a_col]) = 0u;
        }

        if (gn < inter_dim) {
            const size_t woff = static_cast<size_t>(gn) * u4_cols + ((k0 + b_col) >> 4u);
            unpack_i8_u4_to_bf16(wp_g_base[woff], sc_g, &smBg[b_row][b_col]);
            unpack_i8_u4_to_bf16(wp_u_base[woff], sc_u, &smBu[b_row][b_col]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col + 8u]) = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        const uint32_t nb = wid * 16u + sub;
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0  = load_bf16x16_lds(&smA[sub][kk]);
            const hy41_bf16x16_t bg0 = load_bf16x16_lds(&smBg[nb][kk]);
            const hy41_bf16x16_t bu0 = load_bf16x16_lds(&smBu[nb][kk]);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a0, acc_g);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a0, acc_u);
        }
        __syncthreads();
    }

    if (sub < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + sub) * inter_dim;
        const uint32_t n_base = tile_n + wid * 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc_g[r], acc_u[r], swiglu_limit));
        }
    }
#else
    (void)sorted_inter_bf16; (void)sorted_in_bf16; (void)gate_up_i8; (void)gate_up_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim; (void)swiglu_limit;
#endif
}

/* Grouped 16x128 (K_tile=32, 8 warps = 1x8 N-split, 11.25 KiB padded LDS) INT8 WMMA down_proj -> F32! */
__global__ void k_int8_moe_grouped_down_wmma16(float          *sorted_out_f32,
                                               const uint16_t *sorted_inter_bf16,
                                               const int8_t   *down_i8,
                                               const uint16_t *down_scale,
                                               const uint32_t *tile_expert,
                                               const uint32_t *tile_start,
                                               const uint32_t *tile_len,
                                               const uint32_t *d_num_tiles,
                                               uint32_t        latent_dim,
                                               uint32_t        inter_dim)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[16][40];
    alignas(16) __shared__ hy41_bf16_t smB[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint32_t a_row = tid >> 4u;
    const uint32_t a_col = (tid & 15u) << 1u;
    const uint32_t b_row = tid >> 1u;
    const uint32_t b_col = (tid & 1u) << 4u;
    const uint32_t gn    = tile_n + b_row;

    const uint32_t u4_cols = inter_dim >> 4u;
    const uint32_t s_cols  = inter_dim >> 7u;
    const uint4    *wp_base = reinterpret_cast<const uint4 *>(down_i8) + static_cast<size_t>(exp) * latent_dim * u4_cols;
    const uint16_t *ws_base = down_scale + static_cast<size_t>(exp) * latent_dim * s_cols;

    hy41_f32x8_t acc = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc = 0.0f;
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < latent_dim) {
            sc = bf16_to_f32(ws_base[static_cast<size_t>(gn) * s_cols + (k0 >> 7u)]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint32_t *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint32_t *>(
                sorted_inter_bf16 + static_cast<size_t>(p0 + a_row) * inter_dim + k0 + a_col);
        } else {
            *reinterpret_cast<uint32_t *>(&smA[a_row][a_col]) = 0u;
        }

        if (gn < latent_dim) {
            const size_t woff = static_cast<size_t>(gn) * u4_cols + ((k0 + b_col) >> 4u);
            unpack_i8_u4_to_bf16(wp_base[woff], sc, &smB[b_row][b_col]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        const uint32_t nb = wid * 16u + sub;
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[sub][kk]);
            const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[nb][kk]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc);
        }
        __syncthreads();
    }

    if (sub < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + sub) * latent_dim;
        const uint32_t n_base = tile_n + wid * 16u;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc[r];
        }
    }
#else
    (void)sorted_out_f32; (void)sorted_inter_bf16; (void)down_i8; (void)down_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim;
#endif
}

/* Grouped 64x128 (K_tile=32, 8 warps = 256 threads, 25 KiB padded LDS) INT8 group-128 WMMA gate+up+SwiGLU -> BF16! */
__global__ void k_int8_moe_grouped_gate_up_swiglu_wmma64(uint16_t       *sorted_inter_bf16,
                                                         const uint16_t *sorted_in_bf16,
                                                         const int8_t   *gate_up_i8,
                                                         const uint16_t *gate_up_scale,
                                                         const uint32_t *tile_expert,
                                                         const uint32_t *tile_start,
                                                         const uint32_t *tile_len,
                                                         const uint32_t *d_num_tiles,
                                                         uint32_t        latent_dim,
                                                         uint32_t        inter_dim,
                                                         float           swiglu_limit)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[64][40];
    alignas(16) __shared__ hy41_bf16_t smBg[128][40];
    alignas(16) __shared__ hy41_bf16_t smBu[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;   /* 0..1 */
    const uint32_t wx     = wid & 3u;    /* 0..3 */

    const uint32_t a_row = tid >> 2u;         /* 0..63 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t gn    = tile_n + b_row;

    const uint32_t u4_cols = latent_dim >> 4u;
    const uint32_t s_cols  = latent_dim >> 7u;
    const size_t exp_u4_off = static_cast<size_t>(exp) * (2u * inter_dim) * u4_cols;
    const size_t exp_s_off  = static_cast<size_t>(exp) * (2u * inter_dim) * s_cols;
    const uint4    *wp_g_base = reinterpret_cast<const uint4 *>(gate_up_i8) + exp_u4_off;
    const uint4    *wp_u_base = wp_g_base + static_cast<size_t>(inter_dim) * u4_cols;
    const uint16_t *ws_g_base = gate_up_scale + exp_s_off;
    const uint16_t *ws_u_base = ws_g_base + static_cast<size_t>(inter_dim) * s_cols;

    hy41_f32x8_t acc_g0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_g1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_g0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_g1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_u0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_u1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc_g = 0.0f, sc_u = 0.0f;
    const bool active0 = (wy == 0u || m_len > 16u);
    const bool active1 = (m_len > 32u + wy * 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < inter_dim) {
            const uint32_t gidx = k0 >> 7u;
            sc_g = bf16_to_f32(ws_g_base[static_cast<size_t>(gn) * s_cols + gidx]);
            sc_u = bf16_to_f32(ws_u_base[static_cast<size_t>(gn) * s_cols + gidx]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint4 *>(
                sorted_in_bf16 + static_cast<size_t>(p0 + a_row) * latent_dim + k0 + a_col);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < inter_dim) {
            const size_t woff = static_cast<size_t>(gn) * u4_cols + ((k0 + b_col) >> 4u);
            unpack_i8_u4_to_bf16(wp_g_base[woff], sc_g, &smBg[b_row][b_col]);
            unpack_i8_u4_to_bf16(wp_u_base[woff], sc_u, &smBu[b_row][b_col]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col + 8u]) = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (active0) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0  = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t a1  = active1 ? load_bf16x16_lds(&smA[32u + wy * 16u + sub][kk]) : a0;
                const hy41_bf16x16_t bg0 = load_bf16x16_lds(&smBg[nb][kk]);
                const hy41_bf16x16_t bu0 = load_bf16x16_lds(&smBu[nb][kk]);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a0, acc_g0);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a0, acc_u0);
                if (active1) {
                    acc2_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a1, acc2_g0);
                    acc2_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a1, acc2_u0);
                }
                const hy41_bf16x16_t bg1 = load_bf16x16_lds(&smBg[nb + 16u][kk]);
                const hy41_bf16x16_t bu1 = load_bf16x16_lds(&smBu[nb + 16u][kk]);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg1, a0, acc_g1);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu1, a0, acc_u1);
                if (active1) {
                    acc2_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg1, a1, acc2_g1);
                    acc2_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu1, a1, acc2_u1);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t n0_base = tile_n + wx * 32u;
    const uint32_t n1_base = n0_base + 16u;
    const uint32_t m0_local = wy * 16u + sub;
    if (m0_local < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + m0_local) * inter_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc_g0[r], acc_u0[r], swiglu_limit));
            if (n1 < inter_dim) dst[n1] = f32_to_bf16_rne(swiglu_clamp(acc_g1[r], acc_u1[r], swiglu_limit));
        }
    }
    const uint32_t m1_local = 32u + m0_local;
    if (m1_local < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + m1_local) * inter_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc2_g0[r], acc2_u0[r], swiglu_limit));
            if (n1 < inter_dim) dst[n1] = f32_to_bf16_rne(swiglu_clamp(acc2_g1[r], acc2_u1[r], swiglu_limit));
        }
    }
#else
    (void)sorted_inter_bf16; (void)sorted_in_bf16; (void)gate_up_i8; (void)gate_up_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim; (void)swiglu_limit;
#endif
}

/* Grouped 64x128 (K_tile=32, 8 warps = 256 threads, 15 KiB padded LDS) INT8 group-128 WMMA down_proj -> F32! */
__global__ void k_int8_moe_grouped_down_wmma64(float          *sorted_out_f32,
                                               const uint16_t *sorted_inter_bf16,
                                               const int8_t   *down_i8,
                                               const uint16_t *down_scale,
                                               const uint32_t *tile_expert,
                                               const uint32_t *tile_start,
                                               const uint32_t *tile_len,
                                               const uint32_t *d_num_tiles,
                                               uint32_t        latent_dim,
                                               uint32_t        inter_dim)
{
#ifdef HY41_HAVE_GFX11_WMMA
    const uint32_t mt = blockIdx.y;
    if (mt >= d_num_tiles[0]) return;

    alignas(16) __shared__ hy41_bf16_t smA[64][40];
    alignas(16) __shared__ hy41_bf16_t smB[128][40];

    const uint32_t exp    = tile_expert[mt];
    const uint32_t p0     = tile_start[mt];
    const uint32_t m_len  = tile_len[mt];
    const uint32_t tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;
    const uint32_t wx     = wid & 3u;

    const uint32_t a_row = tid >> 2u;         /* 0..63 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t gn    = tile_n + b_row;

    const uint32_t u4_cols = inter_dim >> 4u;
    const uint32_t s_cols  = inter_dim >> 7u;
    const uint4    *wp_base = reinterpret_cast<const uint4 *>(down_i8) + static_cast<size_t>(exp) * latent_dim * u4_cols;
    const uint16_t *ws_base = down_scale + static_cast<size_t>(exp) * latent_dim * s_cols;

    hy41_f32x8_t acc0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc20 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc21 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc = 0.0f;
    const bool active0 = (wy == 0u || m_len > 16u);
    const bool active1 = (m_len > 32u + wy * 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 32u) {
        if ((k0 & 127u) == 0u && gn < latent_dim) {
            sc = bf16_to_f32(ws_base[static_cast<size_t>(gn) * s_cols + (k0 >> 7u)]);
        }
        if (a_row < m_len) {
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint4 *>(
                sorted_inter_bf16 + static_cast<size_t>(p0 + a_row) * inter_dim + k0 + a_col);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < latent_dim) {
            const size_t woff = static_cast<size_t>(gn) * u4_cols + ((k0 + b_col) >> 4u);
            unpack_i8_u4_to_bf16(wp_base[woff], sc, &smB[b_row][b_col]);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (active0) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t a1 = active1 ? load_bf16x16_lds(&smA[32u + wy * 16u + sub][kk]) : a0;
                const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[nb][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
                if (active1) acc20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc20);
                const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
                if (active1) acc21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc21);
            }
        }
        __syncthreads();
    }

    const uint32_t n0_base = tile_n + wx * 32u;
    const uint32_t n1_base = n0_base + 16u;
    const uint32_t m0_local = wy * 16u + sub;
    if (m0_local < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + m0_local) * latent_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc0[r];
            if (n1 < latent_dim) dst[n1] = acc1[r];
        }
    }
    const uint32_t m1_local = 32u + m0_local;
    if (m1_local < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + m1_local) * latent_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc20[r];
            if (n1 < latent_dim) dst[n1] = acc21[r];
        }
    }
#else
    (void)sorted_out_f32; (void)sorted_inter_bf16; (void)down_i8; (void)down_scale;
    (void)tile_expert; (void)tile_start; (void)tile_len; (void)d_num_tiles;
    (void)latent_dim; (void)inter_dim;
#endif
}

/* ---------------- Slot-Indexed Lossless BF16 Routed MoE Wave Kernels ---------------- */

/* Exact-F32 multi-token BF16 slot-indexed gate_up+SwiGLU GEMV (1 <= m_len <= MAX_M, cols % 8 == 0):
 * pre-unpacks gate & up BF16 weights ONCE per wave tile, exact dot8_bf16_u4_f32 accumulation! */
template <uint32_t MAX_M>
__global__ void k_bf16_moe_wave_gate_up_swiglu_gemv_f32(float                 *sorted_inter_f32,
                                                        const float           *routed_in,
                                                        const uint32_t        *sorted_pair_idx,
                                                        const uint16_t *const *tile_w_ptr,
                                                        const uint32_t        *tile_start,
                                                        const uint32_t        *tile_len,
                                                        uint32_t               top_k,
                                                        uint32_t               latent_dim,
                                                        uint32_t               inter_dim,
                                                        float                  swiglu_limit)
{
    const uint32_t mt   = blockIdx.y;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (row >= inter_dim) return;

    const uint16_t *w_slot = tile_w_ptr[mt];
    const uint32_t  p0     = tile_start[mt];
    const uint32_t  m_len  = tile_len[mt];

    const uint16_t *wg_row = w_slot + static_cast<size_t>(row) * latent_dim;
    const uint16_t *wu_row = wg_row + static_cast<size_t>(inter_dim) * latent_dim;

    if (m_len == 1u) {
        const float *xin = routed_in + static_cast<size_t>(sorted_pair_idx[p0] / top_k) * latent_dim;
        float ag0 = 0.0f, au0 = 0.0f;
        for (uint32_t c = lane * 8u; c < latent_dim; c += 256u) {
            const float4 x0 = *reinterpret_cast<const float4 *>(xin + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(xin + c + 4u);
            ag0 += dot8_bf16_u4_f32(*reinterpret_cast<const uint4 *>(wg_row + c), x0, x1);
            au0 += dot8_bf16_u4_f32(*reinterpret_cast<const uint4 *>(wu_row + c), x0, x1);
        }
        const float sg = warp_sum32(ag0);
        const float su = warp_sum32(au0);
        if (lane == 0u) sorted_inter_f32[static_cast<size_t>(p0) * inter_dim + row] = swiglu_clamp(sg, su, swiglu_limit);
        return;
    }

    uint32_t tok_idx[MAX_M];
    float ag[MAX_M];
    float au[MAX_M];
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        tok_idx[m] = (m < m_len) ? (sorted_pair_idx[p0 + m] / top_k) : 0u;
        ag[m] = 0.0f;
        au[m] = 0.0f;
    }
    for (uint32_t c = lane * 8u; c < latent_dim; c += 256u) {
        const uint4 wg = *reinterpret_cast<const uint4 *>(wg_row + c);
        const float wg0 = bf16_to_f32(static_cast<uint16_t>(wg.x & 0xFFFFu));
        const float wg1 = bf16_to_f32(static_cast<uint16_t>(wg.x >> 16u));
        const float wg2 = bf16_to_f32(static_cast<uint16_t>(wg.y & 0xFFFFu));
        const float wg3 = bf16_to_f32(static_cast<uint16_t>(wg.y >> 16u));
        const float wg4 = bf16_to_f32(static_cast<uint16_t>(wg.z & 0xFFFFu));
        const float wg5 = bf16_to_f32(static_cast<uint16_t>(wg.z >> 16u));
        const float wg6 = bf16_to_f32(static_cast<uint16_t>(wg.w & 0xFFFFu));
        const float wg7 = bf16_to_f32(static_cast<uint16_t>(wg.w >> 16u));
        const uint4 wu = *reinterpret_cast<const uint4 *>(wu_row + c);
        const float wu0 = bf16_to_f32(static_cast<uint16_t>(wu.x & 0xFFFFu));
        const float wu1 = bf16_to_f32(static_cast<uint16_t>(wu.x >> 16u));
        const float wu2 = bf16_to_f32(static_cast<uint16_t>(wu.y & 0xFFFFu));
        const float wu3 = bf16_to_f32(static_cast<uint16_t>(wu.y >> 16u));
        const float wu4 = bf16_to_f32(static_cast<uint16_t>(wu.z & 0xFFFFu));
        const float wu5 = bf16_to_f32(static_cast<uint16_t>(wu.z >> 16u));
        const float wu6 = bf16_to_f32(static_cast<uint16_t>(wu.w & 0xFFFFu));
        const float wu7 = bf16_to_f32(static_cast<uint16_t>(wu.w >> 16u));
        #pragma unroll
        for (uint32_t m = 0u; m < MAX_M; ++m) {
            if (m < m_len) {
                const float *xin = routed_in + static_cast<size_t>(tok_idx[m]) * latent_dim + c;
                const float4 x0 = *reinterpret_cast<const float4 *>(xin);
                const float4 x1 = *reinterpret_cast<const float4 *>(xin + 4u);
                ag[m] += dot8_f32_preunpacked(wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7, x0, x1);
                au[m] += dot8_f32_preunpacked(wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7, x0, x1);
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        if (m < m_len) {
            const float sg = warp_sum32(ag[m]);
            const float su = warp_sum32(au[m]);
            if (lane == 0u) {
                sorted_inter_f32[static_cast<size_t>(p0 + m) * inter_dim + row] = swiglu_clamp(sg, su, swiglu_limit);
            }
        }
    }
}

/* Exact-F32 multi-token BF16 slot-indexed down_proj GEMV (1 <= m_len <= MAX_M, cols % 8 == 0). */
template <uint32_t MAX_M>
__global__ void k_bf16_moe_wave_down_gemv_f32(float                 *sorted_out_f32,
                                              const float           *sorted_inter_f32,
                                              const uint16_t *const *tile_w_ptr,
                                              const uint32_t        *tile_start,
                                              const uint32_t        *tile_len,
                                              uint32_t               latent_dim,
                                              uint32_t               inter_dim)
{
    const uint32_t mt   = blockIdx.y;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + wid;
    if (row >= latent_dim) return;

    const uint16_t *w_slot = tile_w_ptr[mt];
    const uint32_t  p0     = tile_start[mt];
    const uint32_t  m_len  = tile_len[mt];

    const uint16_t *wd_row = w_slot +
                             static_cast<size_t>(2u * inter_dim) * latent_dim +
                             static_cast<size_t>(row) * inter_dim;

    if (m_len == 1u) {
        const float *ir0 = sorted_inter_f32 + static_cast<size_t>(p0) * inter_dim;
        float acc0 = 0.0f;
        for (uint32_t c = lane * 8u; c < inter_dim; c += 256u) {
            const float4 x0 = *reinterpret_cast<const float4 *>(ir0 + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(ir0 + c + 4u);
            acc0 += dot8_bf16_u4_f32(*reinterpret_cast<const uint4 *>(wd_row + c), x0, x1);
        }
        const float sum = warp_sum32(acc0);
        if (lane == 0u) sorted_out_f32[static_cast<size_t>(p0) * latent_dim + row] = sum;
        return;
    }

    float acc[MAX_M];
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t c = lane * 8u; c < inter_dim; c += 256u) {
        const uint4 wd = *reinterpret_cast<const uint4 *>(wd_row + c);
        const float wd0 = bf16_to_f32(static_cast<uint16_t>(wd.x & 0xFFFFu));
        const float wd1 = bf16_to_f32(static_cast<uint16_t>(wd.x >> 16u));
        const float wd2 = bf16_to_f32(static_cast<uint16_t>(wd.y & 0xFFFFu));
        const float wd3 = bf16_to_f32(static_cast<uint16_t>(wd.y >> 16u));
        const float wd4 = bf16_to_f32(static_cast<uint16_t>(wd.z & 0xFFFFu));
        const float wd5 = bf16_to_f32(static_cast<uint16_t>(wd.z >> 16u));
        const float wd6 = bf16_to_f32(static_cast<uint16_t>(wd.w & 0xFFFFu));
        const float wd7 = bf16_to_f32(static_cast<uint16_t>(wd.w >> 16u));
        #pragma unroll
        for (uint32_t m = 0u; m < MAX_M; ++m) {
            if (m < m_len) {
                const float *ir = sorted_inter_f32 + static_cast<size_t>(p0 + m) * inter_dim + c;
                const float4 x0 = *reinterpret_cast<const float4 *>(ir);
                const float4 x1 = *reinterpret_cast<const float4 *>(ir + 4u);
                acc[m] += dot8_f32_preunpacked(wd0, wd1, wd2, wd3, wd4, wd5, wd6, wd7, x0, x1);
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        if (m < m_len) {
            const float sum = warp_sum32(acc[m]);
            if (lane == 0u) sorted_out_f32[static_cast<size_t>(p0 + m) * latent_dim + row] = sum;
        }
    }
}

/* Grouped 64x128 (K_tile=32, 8 warps = 256 threads, 25 KiB padded LDS) pointer-indexed BF16 WMMA gate+up+SwiGLU! */
__global__ void k_bf16_moe_wave_gate_up_swiglu_wmma64(uint16_t              *sorted_inter_bf16,
                                                      const uint16_t        *sorted_in_bf16,
                                                      const uint16_t *const *tile_w_ptr,
                                                      const uint32_t        *tile_start,
                                                      const uint32_t        *tile_len,
                                                      uint32_t               latent_dim,
                                                      uint32_t               inter_dim,
                                                      float                  swiglu_limit)
{
#ifdef HY41_HAVE_GFX11_WMMA
    alignas(16) __shared__ hy41_bf16_t smA[64][40];
    alignas(16) __shared__ hy41_bf16_t smBg[128][40];
    alignas(16) __shared__ hy41_bf16_t smBu[128][40];

    const uint32_t  mt     = blockIdx.y;
    const uint16_t *w_slot = tile_w_ptr[mt];
    const uint32_t  p0     = tile_start[mt];
    const uint32_t  m_len  = tile_len[mt];
    const uint32_t  tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x; /* 0..255 */
    const uint32_t wid    = tid >> 5u;   /* 0..7 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;   /* 0..1 */
    const uint32_t wx     = wid & 3u;    /* 0..3 */

    const uint32_t a_row = tid >> 2u;         /* 0..63 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 (2 x uint4 = 16 BF16/thread!) */
    const uint32_t gn    = tile_n + b_row;

    const uint16_t *wg_base = w_slot;
    const uint16_t *wu_base = wg_base + static_cast<size_t>(inter_dim) * latent_dim;

    hy41_f32x8_t acc_g0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_g1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc_u1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_g0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_g1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_u0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc2_u1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const bool active0 = (wy == 0u || m_len > 16u);
    const bool active1 = (m_len > 32u + wy * 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 32u) {
        if (a_row < m_len) {
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint4 *>(
                sorted_in_bf16 + static_cast<size_t>(p0 + a_row) * latent_dim + k0 + a_col);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < inter_dim) {
            const size_t woff = static_cast<size_t>(gn) * latent_dim + k0 + b_col;
            const uint4 *sg = reinterpret_cast<const uint4 *>(wg_base + woff);
            const uint4 *su = reinterpret_cast<const uint4 *>(wu_base + woff);
            uint4 *dg = reinterpret_cast<uint4 *>(&smBg[b_row][b_col]);
            uint4 *du = reinterpret_cast<uint4 *>(&smBu[b_row][b_col]);
            dg[0] = sg[0]; dg[1] = sg[1];
            du[0] = su[0]; du[1] = su[1];
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBg[b_row][b_col + 8u]) = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smBu[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (active0) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0  = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t a1  = active1 ? load_bf16x16_lds(&smA[32u + wy * 16u + sub][kk]) : a0;
                const hy41_bf16x16_t bg0 = load_bf16x16_lds(&smBg[nb][kk]);
                const hy41_bf16x16_t bu0 = load_bf16x16_lds(&smBu[nb][kk]);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a0, acc_g0);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a0, acc_u0);
                if (active1) {
                    acc2_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg0, a1, acc2_g0);
                    acc2_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu0, a1, acc2_u0);
                }
                const hy41_bf16x16_t bg1 = load_bf16x16_lds(&smBg[nb + 16u][kk]);
                const hy41_bf16x16_t bu1 = load_bf16x16_lds(&smBu[nb + 16u][kk]);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg1, a0, acc_g1);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu1, a0, acc_u1);
                if (active1) {
                    acc2_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bg1, a1, acc2_g1);
                    acc2_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bu1, a1, acc2_u1);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t n0_base = tile_n + wx * 32u;
    const uint32_t n1_base = n0_base + 16u;
    const uint32_t m0_local = wy * 16u + sub;
    if (m0_local < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + m0_local) * inter_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc_g0[r], acc_u0[r], swiglu_limit));
            if (n1 < inter_dim) dst[n1] = f32_to_bf16_rne(swiglu_clamp(acc_g1[r], acc_u1[r], swiglu_limit));
        }
    }
    const uint32_t m1_local = 32u + m0_local;
    if (m1_local < m_len) {
        uint16_t *dst = sorted_inter_bf16 + static_cast<size_t>(p0 + m1_local) * inter_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < inter_dim) dst[n0] = f32_to_bf16_rne(swiglu_clamp(acc2_g0[r], acc2_u0[r], swiglu_limit));
            if (n1 < inter_dim) dst[n1] = f32_to_bf16_rne(swiglu_clamp(acc2_g1[r], acc2_u1[r], swiglu_limit));
        }
    }
#else
    (void)sorted_inter_bf16; (void)sorted_in_bf16; (void)tile_w_ptr;
    (void)tile_start; (void)tile_len;
    (void)latent_dim; (void)inter_dim; (void)swiglu_limit;
#endif
}

/* Grouped 64x128 (K_tile=32, 8 warps = 256 threads, 15 KiB padded LDS) pointer-indexed BF16 WMMA down_proj! */
__global__ void k_bf16_moe_wave_down_wmma64(float                 *sorted_out_f32,
                                            const uint16_t        *sorted_inter_bf16,
                                            const uint16_t *const *tile_w_ptr,
                                            const uint32_t        *tile_start,
                                            const uint32_t        *tile_len,
                                            uint32_t               latent_dim,
                                            uint32_t               inter_dim)
{
#ifdef HY41_HAVE_GFX11_WMMA
    alignas(16) __shared__ hy41_bf16_t smA[64][40];
    alignas(16) __shared__ hy41_bf16_t smB[128][40];

    const uint32_t  mt     = blockIdx.y;
    const uint16_t *w_slot = tile_w_ptr[mt];
    const uint32_t  p0     = tile_start[mt];
    const uint32_t  m_len  = tile_len[mt];
    const uint32_t  tile_n = blockIdx.x * 128u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 2u;
    const uint32_t wx     = wid & 3u;

    const uint32_t a_row = tid >> 2u;         /* 0..63 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_row = tid >> 1u;         /* 0..127 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */
    const uint32_t gn    = tile_n + b_row;

    const uint16_t *wd_base = w_slot + static_cast<size_t>(2u * inter_dim) * latent_dim;

    hy41_f32x8_t acc0  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1  = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc20 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc21 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const bool active0 = (wy == 0u || m_len > 16u);
    const bool active1 = (m_len > 32u + wy * 16u);
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 32u) {
        if (a_row < m_len) {
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = *reinterpret_cast<const uint4 *>(
                sorted_inter_bf16 + static_cast<size_t>(p0 + a_row) * inter_dim + k0 + a_col);
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smA[a_row][a_col]) = z;
        }

        if (gn < latent_dim) {
            const uint4 *sd = reinterpret_cast<const uint4 *>(wd_base + static_cast<size_t>(gn) * inter_dim + k0 + b_col);
            uint4 *dd = reinterpret_cast<uint4 *>(&smB[b_row][b_col]);
            dd[0] = sd[0]; dd[1] = sd[1];
        } else {
            uint4 z = { 0u, 0u, 0u, 0u };
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col])      = z;
            *reinterpret_cast<uint4 *>(&smB[b_row][b_col + 8u]) = z;
        }
        __syncthreads();

        if (active0) {
            const uint32_t nb = wx * 32u + sub;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const hy41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const hy41_bf16x16_t a1 = active1 ? load_bf16x16_lds(&smA[32u + wy * 16u + sub][kk]) : a0;
                const hy41_bf16x16_t b0 = load_bf16x16_lds(&smB[nb][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
                if (active1) acc20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc20);
                const hy41_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc1);
                if (active1) acc21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc21);
            }
        }
        __syncthreads();
    }

    const uint32_t n0_base = tile_n + wx * 32u;
    const uint32_t n1_base = n0_base + 16u;
    const uint32_t m0_local = wy * 16u + sub;
    if (m0_local < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + m0_local) * latent_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc0[r];
            if (n1 < latent_dim) dst[n1] = acc1[r];
        }
    }
    const uint32_t m1_local = 32u + m0_local;
    if (m1_local < m_len) {
        float *dst = sorted_out_f32 + static_cast<size_t>(p0 + m1_local) * latent_dim;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t n0 = n0_base + r * 2u + half_w;
            const uint32_t n1 = n1_base + r * 2u + half_w;
            if (n0 < latent_dim) dst[n0] = acc20[r];
            if (n1 < latent_dim) dst[n1] = acc21[r];
        }
    }
#else
    (void)sorted_out_f32; (void)sorted_inter_bf16; (void)tile_w_ptr;
    (void)tile_start; (void)tile_len;
    (void)latent_dim; (void)inter_dim;
#endif
}

/* ---------------- DFly2.1 & Multimodal / Rewind Helper Kernels ---------------- */

__global__ void k_embed_lookup_f32(float          *out,
                                   const uint16_t *embed_bf16,
                                   const uint32_t *token_ids,
                                   uint32_t        T,
                                   uint32_t        H)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const uint32_t tid = token_ids[t];
    out[static_cast<size_t>(t) * H + d] = bf16_to_f32(embed_bf16[static_cast<size_t>(tid) * H + d]);
}

__global__ void k_ihc_init_from_embeds_f32(float       *inpL,
                                           const float *embeds,
                                           uint32_t     T,
                                           uint32_t     H)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float v = embeds[static_cast<size_t>(t) * H + d];
    float *base = inpL + static_cast<size_t>(t) * (4u * H);
    base[0u * H + d] = v;
    base[1u * H + d] = v;
    base[2u * H + d] = v;
    base[3u * H + d] = v;
}

__global__ void k_indexpool_save_tk_ring_f32(float       *tk_ring,
                                             const float *normed_keys,
                                             uint32_t     pos0,
                                             uint32_t     T)
{
    const uint32_t d = threadIdx.x;
    if (d >= HY41_INDEX_HEAD_DIM) return;
    const uint32_t start_t = (T > 16u) ? (T - 16u) : 0u;
    for (uint32_t t = start_t; t < T; ++t) {
        const uint32_t slot = (pos0 + t) & 15u;
        tk_ring[static_cast<size_t>(slot) * HY41_INDEX_HEAD_DIM + d] =
            normed_keys[static_cast<size_t>(t) * HY41_INDEX_HEAD_DIM + d];
    }
}

__global__ void k_indexpool_restore_carry_f32(float       *carry,
                                              const float *tk_ring,
                                              uint32_t     new_seq_pos)
{
    const uint32_t d = threadIdx.x;
    if (d >= HY41_INDEX_HEAD_DIM) return;
    const uint32_t tail_start = new_seq_pos & ~3u;
    const uint32_t tail_len   = new_seq_pos & 3u;
    for (uint32_t m = 0u; m < 4u; ++m) {
        if (m < tail_len) {
            const uint32_t slot = (tail_start + m) & 15u;
            carry[static_cast<size_t>(m) * HY41_INDEX_HEAD_DIM + d] =
                tk_ring[static_cast<size_t>(slot) * HY41_INDEX_HEAD_DIM + d];
        } else {
            carry[static_cast<size_t>(m) * HY41_INDEX_HEAD_DIM + d] = 0.0f;
        }
    }
}

__global__ void k_dfly_fuse012_apply_f32(float          *hidden,
                                         const float    *fused,
                                         const uint16_t *gate,
                                         const uint16_t *gate1,
                                         const uint16_t *gate2,
                                         uint32_t        width,
                                         uint32_t        H)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const float fv = fused[d];
    if (width > 0u) hidden[0u * H + d] += bf16_to_f32(gate[d])  * fv;
    if (width > 1u) hidden[1u * H + d] += bf16_to_f32(gate1[d]) * fv;
    if (width > 2u) hidden[2u * H + d] += bf16_to_f32(gate2[d]) * fv;
}

__global__ void k_dfly_build_draft_topk_i32(int32_t       *out_5xWxS,
                                            const int32_t *target_topk_5xK,
                                            int32_t        anchor,
                                            uint32_t       width,
                                            uint32_t       target_topk,
                                            uint32_t       out_stride)
{
    /* 1 block of 256 threads per DFly layer l in 0..4!
     * Target top-k is contiguously valid (>= 0) then -1 padded; find valid count, copy + append [anchor..anchor+j]. */
    const uint32_t l   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int32_t *src = target_topk_5xK + static_cast<size_t>(l) * target_topk;

    /* Count valid entries (< anchor and >= 0). */
    uint32_t local_valid = 0u;
    for (uint32_t i = tid; i < target_topk; i += blockDim.x) {
        const int32_t v = src[i];
        if (v >= 0 && v < anchor) local_valid++;
    }
    for (int d = 16; d > 0; d >>= 1) local_valid += __shfl_xor(local_valid, d, 32);
    __shared__ uint32_t s_valid;
    if (tid == 0u) s_valid = 0u;
    __syncthreads();
    if ((tid & 31u) == 0u) atomicAdd(&s_valid, local_valid);
    __syncthreads();
    const uint32_t n_valid = s_valid;

    for (uint32_t j = 0u; j < width; ++j) {
        int32_t *dst = out_5xWxS + (static_cast<size_t>(l) * width + j) * out_stride;
        for (uint32_t i = tid; i < out_stride; i += blockDim.x) {
            int32_t val = -1;
            if (i < n_valid) {
                val = src[i];
            } else if (i <= n_valid + j) {
                val = anchor + static_cast<int32_t>(i - n_valid);
            }
            dst[i] = val;
        }
    }
}

__global__ void k_dfly_lc_scale_and_conf_f32(float          *low,
                                             float          *out_conf,
                                             const float    *hidden,
                                             const uint16_t *slot_scale,
                                             uint32_t        slot_idx,
                                             const uint16_t *conf_w,
                                             const uint16_t *conf_b,
                                             uint32_t        H,
                                             uint32_t        rank)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float sc = bf16_to_f32(slot_scale[slot_idx]);
    for (uint32_t i = tid; i < rank; i += blockDim.x) {
        low[i] *= sc;
    }
    if (!out_conf || !conf_w) return;
    __syncthreads();

    float dot = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        dot = fmaf(hidden[i], bf16_to_f32(conf_w[i]), dot);
    }
    for (uint32_t i = tid; i < rank; i += blockDim.x) {
        dot = fmaf(low[i], bf16_to_f32(conf_w[H + i]), dot);
    }
    dot = warp_sum32(dot);
    __shared__ float s_red[8];
    if (lane == 0u) s_red[wid] = dot;
    __syncthreads();
    if (wid == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0u) {
            if (conf_b) tot += bf16_to_f32(conf_b[0]);
            out_conf[0] = fast_sigmoid(tot);
        }
    }
}

} /* namespace */

/* ============================ Public C API Wrappers ============================ */

extern "C" {

bool hy41_rocm_rmsnorm_f32(float          *out_f32,
                           const float    *x_f32,
                           const uint16_t *weight_bf16_opt,
                           uint32_t        rows,
                           uint32_t        dim,
                           float           eps,
                           void           *stream)
{
    if (!out_f32 || !x_f32 || rows == 0u || dim == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_rmsnorm_f32<<<rows, 256u, 0u, s>>>(out_f32, x_f32, weight_bf16_opt, rows, dim, eps);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_sigmoid_mul_f32(float       *out_f32,
                               const float *attn_f32,
                               const float *gate_f32,
                               uint64_t     count,
                               void        *stream)
{
    if (!out_f32 || !attn_f32 || !gate_f32 || count == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t grid = static_cast<uint32_t>((count + 255u) / 256u);
    k_sigmoid_mul_f32<<<grid, 256u, 0u, s>>>(out_f32, attn_f32, gate_f32, count);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_swiglu_f32(float       *out_f32,
                          const float *gate_f32,
                          const float *up_f32,
                          uint64_t     count,
                          void        *stream)
{
    if (!out_f32 || !gate_f32 || !up_f32 || count == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t grid = static_cast<uint32_t>((count + 255u) / 256u);
    k_swiglu_f32<<<grid, 256u, 0u, s>>>(out_f32, gate_f32, up_f32, count);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_add_inplace_f32(float       *dst_f32,
                               const float *src_f32,
                               uint64_t     count,
                               void        *stream)
{
    if (!dst_f32 || !src_f32 || count == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t grid = static_cast<uint32_t>((count + 255u) / 256u);
    k_add_inplace_f32<<<grid, 256u, 0u, s>>>(dst_f32, src_f32, count);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_argmax_batch_f32(uint32_t    *out_ids,
                                float       *out_vals,
                                const float *logits_TxV,
                                uint32_t     T,
                                uint32_t     count,
                                void        *stream)
{
    if (!out_ids || !logits_TxV || T == 0u || count == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_argmax_batch_f32<<<T, 256u, 0u, s>>>(out_ids, out_vals, logits_TxV, T, count);
    return hipGetLastError() == hipSuccess;
}

/* BF16 projection with temporary storage for T * cols BF16 values.
 * Scratch must be 16-byte aligned and must not alias the inputs or output. */
bool hy41_rocm_bf16_project_f32(float          *out,
                                const uint16_t *weight,
                                const float    *in,
                                uint32_t        T,
                                uint32_t        rows,
                                uint32_t        cols,
                                uint16_t       *scratch,
                                void           *stream)
{
    if (!scratch || T < 9u || T > 48u || (rows % 64u) != 0u || (cols % 32u) != 0u ||
        static_cast<uint64_t>(T) * cols > UINT32_MAX - 255u || !hy41_device_has_gfx11_wmma()) {
        return hy41_rocm_bf16_matmul_f32(out, weight, nullptr, in, T, rows, cols, false, stream);
    }
    if (!out || !weight || !in || !rows || !cols) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_pack_bf16_rne<<<(T * cols + 255u) / 256u, 256u, 0u, s>>>(scratch, in, T * cols);
    if (hipGetLastError() != hipSuccess) return false;
    dim3 grid(rows / 64u, (T + 127u) / 128u, 1u);
    k_bf16_wmma_f32<true><<<grid, 256u, 0u, s>>>(
        out, weight, nullptr, reinterpret_cast<const float *>(scratch), T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_bf16_matmul_f32(float          *out_TxR,
                               const uint16_t *w_bf16,
                               const uint16_t *bias_bf16_opt,
                               const float    *in_TxC,
                               uint32_t        T,
                               uint32_t        rows,
                               uint32_t        cols,
                               bool            force_exact_f32,
                               void           *stream)
{
    if (!out_TxR || !w_bf16 || !in_TxC || T == 0u || rows == 0u || cols == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 2u && T <= 8u && (cols & 7u) == 0u) {
        const uint32_t grid = (rows + 7u) / 8u;
        switch (T) {
            case 2u: k_bf16_gemv_mt_f32<2u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols); break;
            case 3u: k_bf16_gemv_mt_f32<3u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols); break;
            case 4u: k_bf16_gemv_mt_f32<4u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols); break;
            case 5u: k_bf16_gemv_mt_f32<5u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols); break;
            case 6u: k_bf16_gemv_mt_f32<6u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols); break;
            case 7u: k_bf16_gemv_mt_f32<7u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols); break;
            default: k_bf16_gemv_mt_f32<8u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols); break;
        }
        return hipGetLastError() == hipSuccess;
    }
    if (!force_exact_f32 && T >= 9u && (cols % 16u) == 0u && hy41_device_has_gfx11_wmma()) {
        dim3 grid((rows + 63u) / 64u, (T + 127u) / 128u, 1u);
        k_bf16_wmma_f32<false><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 16u && (cols & 7u) == 0u) {
        const uint32_t blocks16  = T >> 4u;
        const uint32_t row_pairs = (rows + 1u) >> 1u;
        dim3 grid((row_pairs + 7u) / 8u, blocks16, 1u);
        k_bf16_gemv_2row_mt16_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, rows, cols);
        if (hipGetLastError() != hipSuccess) return false;
        const uint32_t done = blocks16 << 4u;
        const uint32_t rem  = T - done;
        if (rem == 0u) return true;
        /* Exact dot8_bf16_u4_f32 tail (bit-identical to T=1 GEMV for all T!). */
        float       *o_sub = out_TxR + static_cast<size_t>(done) * rows;
        const float *i_sub = in_TxC  + static_cast<size_t>(done) * cols;
        if (rows >= 256u) {
            const uint64_t total_warps = static_cast<uint64_t>(rem) * row_pairs;
            const uint32_t tgrid = static_cast<uint32_t>((total_warps + 7u) / 8u);
            k_bf16_gemv_2row_f32<<<tgrid, 256u, 0u, s>>>(o_sub, w_bf16, bias_bf16_opt, i_sub, rem, rows, cols);
        } else {
            const uint64_t total_warps = static_cast<uint64_t>(rem) * rows;
            const uint32_t tgrid = static_cast<uint32_t>((total_warps + 7u) / 8u);
            k_bf16_gemv_f32<<<tgrid, 256u, 0u, s>>>(o_sub, w_bf16, bias_bf16_opt, i_sub, rem, rows, cols);
        }
        return hipGetLastError() == hipSuccess;
    }
    if (rows >= 256u && (cols & 7u) == 0u) {
        const uint64_t total_warps = static_cast<uint64_t>(T) * ((rows + 1u) >> 1u);
        const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
        k_bf16_gemv_2row_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * rows;
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_bf16_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_bf16_swiglu_matmul_f32(float          *out_TxR,
                                      float          *scratch_up_TxR,
                                      const uint16_t *w_gate_bf16,
                                      const uint16_t *w_up_bf16,
                                      const float    *in_TxC,
                                      uint32_t        T,
                                      uint32_t        rows,
                                      uint32_t        cols,
                                      void           *stream)
{
    if (!out_TxR || !w_gate_bf16 || !w_up_bf16 || !in_TxC || T == 0u || rows == 0u || cols == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 2u && T <= 8u && (cols & 7u) == 0u) {
        const uint32_t grid = (rows + 7u) / 8u;
        switch (T) {
            case 2u: k_bf16_swiglu_gemv_mt_f32<2u><<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, rows, cols); break;
            case 3u: k_bf16_swiglu_gemv_mt_f32<3u><<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, rows, cols); break;
            case 4u: k_bf16_swiglu_gemv_mt_f32<4u><<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, rows, cols); break;
            case 5u: k_bf16_swiglu_gemv_mt_f32<5u><<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, rows, cols); break;
            case 6u: k_bf16_swiglu_gemv_mt_f32<6u><<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, rows, cols); break;
            case 7u: k_bf16_swiglu_gemv_mt_f32<7u><<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, rows, cols); break;
            default: k_bf16_swiglu_gemv_mt_f32<8u><<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, rows, cols); break;
        }
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 9u && scratch_up_TxR && (cols % 16u) == 0u && hy41_device_has_gfx11_wmma()) {
        dim3 grid((rows + 63u) / 64u, (T + 127u) / 128u, 1u);
        k_bf16_wmma_f32<false><<<grid, 256u, 0u, s>>>(out_TxR,        w_gate_bf16, nullptr, in_TxC, T, rows, cols);
        k_bf16_wmma_f32<false><<<grid, 256u, 0u, s>>>(scratch_up_TxR, w_up_bf16,   nullptr, in_TxC, T, rows, cols);
        const uint64_t cnt = static_cast<uint64_t>(T) * rows;
        const uint32_t sg  = static_cast<uint32_t>((cnt + 255u) / 256u);
        k_swiglu_f32<<<sg, 256u, 0u, s>>>(out_TxR, out_TxR, scratch_up_TxR, cnt);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * rows;
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_bf16_swiglu_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_gate_bf16, w_up_bf16, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_fp8_block128_matmul_f32(float          *out_TxR,
                                       const uint8_t  *w_fp8_e4m3,
                                       const uint16_t *scale_bf16,
                                       const float    *in_TxC,
                                       uint32_t        T,
                                       uint32_t        rows,
                                       uint32_t        cols,
                                       void           *stream)
{
    if (!out_TxR || !w_fp8_e4m3 || !scale_bf16 || !in_TxC || T == 0u || rows == 0u || cols == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 2u && T <= 8u && (cols & 15u) == 0u) {
        const uint32_t grid = (rows + 7u) / 8u;
        switch (T) {
            case 2u: k_fp8_block128_gemv_mt_f32<2u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, rows, cols); break;
            case 3u: k_fp8_block128_gemv_mt_f32<3u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, rows, cols); break;
            case 4u: k_fp8_block128_gemv_mt_f32<4u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, rows, cols); break;
            case 5u: k_fp8_block128_gemv_mt_f32<5u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, rows, cols); break;
            case 6u: k_fp8_block128_gemv_mt_f32<6u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, rows, cols); break;
            case 7u: k_fp8_block128_gemv_mt_f32<7u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, rows, cols); break;
            default: k_fp8_block128_gemv_mt_f32<8u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, rows, cols); break;
        }
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 9u && (cols % 32u) == 0u && hy41_device_has_gfx11_wmma()) {
        dim3 grid((rows + 127u) / 128u, (T + 127u) / 128u, 1u);
        k_fp8_block128_wmma_f32<false><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * ((rows + 1u) >> 1u);
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_fp8_block128_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(uint32_t T, uint32_t cols)
{
    return T >= 9u && cols > 0u && (cols % 32u) == 0u && hy41_device_has_gfx11_wmma();
}

bool hy41_rocm_fp8_block128_matmul_sigmoid_mul_f32(float          *inout_TxR,
                                                   const uint8_t  *w_fp8_e4m3,
                                                   const uint16_t *scale_bf16,
                                                   const float    *in_TxC,
                                                   uint32_t        T,
                                                   uint32_t        rows,
                                                   uint32_t        cols,
                                                   void           *stream)
{
    if (!inout_TxR || !w_fp8_e4m3 || !scale_bf16 || !in_TxC || T == 0u || rows == 0u || cols == 0u) {
        return false;
    }
    if (!hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(T, cols)) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid((rows + 127u) / 128u, (T + 127u) / 128u, 1u);
    k_fp8_block128_wmma_f32<true><<<grid, 256u, 0u, s>>>(inout_TxR, w_fp8_e4m3, scale_bf16, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_int4_g128_matmul_f32(float          *out_TxR,
                                    const uint32_t *w_packed,
                                    const uint16_t *w_scale_bf16,
                                    const float    *in_TxC,
                                    uint32_t        T,
                                    uint32_t        rows,
                                    uint32_t        cols,
                                    void           *stream)
{
    if (!out_TxR || !w_packed || !w_scale_bf16 || !in_TxC ||
        T == 0u || rows == 0u || cols == 0u || (cols % 128u) != 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 5u && hy41_device_has_gfx11_wmma()) {
        dim3 grid((rows + 63u) / 64u, (T + 31u) / 32u, 1u);
        k_int4_g128_wmma_f32<<<grid, 128u, 0u, s>>>(out_TxR, w_packed, w_scale_bf16, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    if (cols == 128u) {
        const uint64_t total_halves = static_cast<uint64_t>(T) * rows;
        const uint32_t grid = static_cast<uint32_t>((total_halves + 15u) / 16u);
        k_int4_g128_gemv_c128_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_packed, w_scale_bf16, in_TxC, T, rows);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * ((rows + 1u) >> 1u);
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_int4_g128_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_packed, w_scale_bf16, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_ihc_init_embed_f32(float          *inpL_Tx4xH,
                                  const uint16_t *embed_table_bf16,
                                  const uint32_t *token_ids_dev,
                                  uint32_t        T,
                                  uint32_t        hidden_size,
                                  void           *stream)
{
    if (!inpL_Tx4xH || !embed_table_bf16 || !token_ids_dev || T == 0u || hidden_size == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid((hidden_size + 255u) / 256u, T, 1u);
    k_ihc_init_embed_f32<<<grid, 256u, 0u, s>>>(inpL_Tx4xH, embed_table_bf16, token_ids_dev, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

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
                           void           *stream)
{
    if (!cur_TxH || !post_Tx4 || !inpL_Tx4xH || !hc_fn_8x4H_f32 ||
        !hc_scale_2_f32 || !hc_base_8_f32 || T == 0u || hidden_size == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if ((hidden_size & 3u) == 0u && hidden_size >= 16u) {
        dim3 dgrid(9u, T, 1u);
        k_ihc_pre_dot_f32<<<dgrid, 256u, 0u, s>>>(cur_TxH, inpL_Tx4xH, hc_fn_8x4H_f32, T, hidden_size, rms_eps);
        if (hipGetLastError() != hipSuccess) return false;
        k_ihc_pre_reduce_f32<<<T, 256u, 0u, s>>>(cur_TxH, post_Tx4, inpL_Tx4xH, hc_scale_2_f32, hc_base_8_f32,
                                                 layer_norm_bf16_opt, T, hidden_size, rms_eps, hc_magnitude, hc_eps);
        return hipGetLastError() == hipSuccess;
    }
    k_ihc_pre_f32<<<T, 256u, 0u, s>>>(cur_TxH, post_Tx4, inpL_Tx4xH, hc_fn_8x4H_f32,
                                      hc_scale_2_f32, hc_base_8_f32, layer_norm_bf16_opt,
                                      T, hidden_size, rms_eps, hc_magnitude, hc_eps);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_ihc_post_f32(float       *dst_Tx4xH,
                            const float *res_Tx4xH,
                            const float *block_out_TxH,
                            const float *post_Tx4,
                            uint32_t     T,
                            uint32_t     hidden_size,
                            void        *stream)
{
    if (!dst_Tx4xH || !res_Tx4xH || !block_out_TxH || !post_Tx4 || T == 0u || hidden_size == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t n_work = ((hidden_size & 3u) == 0u) ? (hidden_size >> 2u) : hidden_size;
    dim3 grid((n_work + 255u) / 256u, T, 1u);
    k_ihc_post_f32<<<grid, 256u, 0u, s>>>(dst_Tx4xH, res_Tx4xH, block_out_TxH, post_Tx4, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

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
                            void           *stream)
{
    if (!out_TxH || !inpL_Tx4xH || !hc_head_fn_4x4H_f32 ||
        !hc_head_scale_1_f32 || !hc_head_base_4_f32 || T == 0u || hidden_size == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_ihc_head_f32<<<T, 256u, 0u, s>>>(out_TxH, inpL_Tx4xH, hc_head_fn_4x4H_f32,
                                       hc_head_scale_1_f32, hc_head_base_4_f32,
                                       final_norm_bf16_opt, T, hidden_size, rms_eps, hc_eps);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_engram_lookup_norm_f32(float          *out_Tx1536,
                                      const void     *raw_rows,
                                      const uint8_t  *valid_Tx16,
                                      const uint16_t *lookup_gamma_16x96_bf16,
                                      uint32_t        T,
                                      bool            is_q8_0,
                                      float           rms_eps,
                                      void           *stream)
{
    if (!out_Tx1536 || !raw_rows || !valid_Tx16 || !lookup_gamma_16x96_bf16 || T == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t n_warps = T * HY41_ENGRAM_COLS_PER_LAYER;
    const uint32_t grid = (n_warps + 7u) / 8u;
    k_engram_lookup_norm_f32<<<grid, 256u, 0u, s>>>(out_Tx1536, raw_rows, valid_Tx16,
                                                    lookup_gamma_16x96_bf16, T, is_q8_0, rms_eps);
    return hipGetLastError() == hipSuccess;
}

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
                                          void           *stream)
{
    if (!inpL_Tx4xH || !kv_Tx5xH || !norm_key_4xH_bf16 || !norm_query_4xH_bf16 ||
        !unified_pre_gamma_H_bf16 || !unified_per_hc_scales_4xH_bf16 || T == 0u || hidden_size == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_engram_combine_inplace_f32<<<T, 256u, 0u, s>>>(inpL_Tx4xH, kv_Tx5xH, token_valid_T,
                                                     norm_key_4xH_bf16, norm_query_4xH_bf16,
                                                     unified_pre_gamma_H_bf16,
                                                     unified_per_hc_scales_4xH_bf16,
                                                     T, hidden_size, kq_rms_eps, val_rms_eps);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_rope_interleaved_inplace_f32(float         *x_TxHxD,
                                            const int32_t *pos_1d_dev,
                                            const int32_t *pos_xyz_dev,
                                            int32_t        pos0,
                                            uint32_t       T,
                                            uint32_t       n_heads,
                                            uint32_t       head_dim,
                                            uint32_t       rot_dim,
                                            float          rope_theta,
                                            void          *stream)
{
    if (!x_TxHxD || T == 0u || n_heads == 0u || rot_dim == 0u ||
        (rot_dim & 1u) != 0u || rot_dim > head_dim) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint64_t total = static_cast<uint64_t>(T) * n_heads * (rot_dim >> 1u);
    const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
    k_rope_interleaved_inplace_f32<<<grid, 256u, 0u, s>>>(x_TxHxD, pos_1d_dev, pos_xyz_dev, pos0,
                                                          T, n_heads, head_dim, rot_dim, rope_theta);
    return hipGetLastError() == hipSuccess;
}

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
                                               void          *stream)
{
    if (!out_pooled_f16 || !normed_keys_Gx4x128 || !key_val_w_f32 || !key_gate_w_f32 ||
        !intra_group_ape_4x128_f32 || !key_norm_128_f32 || (!first_pos_dev && !first_pos_xyz_dev_opt) || n_groups == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_indexpool_pool_groups_f32<<<n_groups, HY41_INDEX_HEAD_DIM, 0u, s>>>(
        out_pooled_f16, normed_keys_Gx4x128, key_val_w_f32, key_gate_w_f32,
        intra_group_ape_4x128_f32, key_norm_128_f32, first_pos_dev, first_pos_xyz_dev_opt,
        n_groups, rms_eps, rope_theta);
    return hipGetLastError() == hipSuccess;
}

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
                                         void          *stream)
{
    return hy41_rocm_indexpool_pool_groups_mrope_f32(
        out_pooled_f16, normed_keys_Gx4x128, key_val_w_f32, key_gate_w_f32,
        intra_group_ape_4x128_f32, key_norm_128_f32, first_pos_dev, nullptr,
        n_groups, rms_eps, rope_theta, stream);
}

bool hy41_rocm_indexpool_select_f32(int32_t        *out_topk_tokens,
                                    float          *scratch_scores,
                                    const float    *iq_Tx16x128,
                                    const float    *head_weights_Tx16,
                                    const uint16_t *pooled_k_f16,
                                    const int32_t  *query_pos_dev,
                                    uint32_t        T,
                                    uint32_t        total_groups,
                                    uint32_t        topk_tokens,
                                    void           *stream)
{
    if (!out_topk_tokens || !iq_Tx16x128 || !head_weights_Tx16 || !query_pos_dev ||
        T == 0u || topk_tokens == 0u || (topk_tokens & 3u) != 0u || topk_tokens > HY41_INDEX_TOP_K) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (total_groups > 0u) {
        if (!scratch_scores || !pooled_k_f16) return false;
        const uint64_t n_warps = static_cast<uint64_t>(T) * total_groups;
        const uint32_t grid = static_cast<uint32_t>((n_warps + 7u) / 8u);
        k_indexpool_score_f32<<<grid, 256u, 0u, s>>>(scratch_scores, iq_Tx16x128, head_weights_Tx16,
                                                     pooled_k_f16, query_pos_dev, T, total_groups);
        if (hipGetLastError() != hipSuccess) return false;
    }
    k_indexpool_topk_expand_f32<<<T, 256u, 0u, s>>>(out_topk_tokens, scratch_scores, query_pos_dev,
                                                    T, total_groups, topk_tokens);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_indexpool_fill_dense_topk_i32(int32_t       *out_topk_tokens,
                                             const int32_t *query_pos_dev,
                                             uint32_t       T,
                                             uint32_t       topk_tokens,
                                             void          *stream)
{
    if (!out_topk_tokens || !query_pos_dev || T == 0u || topk_tokens == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_indexpool_fill_dense_topk_i32<<<T, 256u, 0u, s>>>(out_topk_tokens, query_pos_dev, T, topk_tokens);
    return hipGetLastError() == hipSuccess;
}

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
                                void           *stream)
{
    if (!kv_cache_f16 || !kv_raw_Tx576 || !kv_a_norm_512_bf16 || T == 0u || kv_cap == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_mla_write_kv_f16<<<T, 256u, 0u, s>>>(kv_cache_f16, kv_raw_Tx576, kv_a_norm_512_bf16,
                                           pos_1d_dev, pos_xyz_dev, pos0, T, kv_cap,
                                           is_ring, rms_eps, rope_theta);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_mla_absorb_q_f32(float          *out_q_absorbed_TxHx576,
                                const float    *q_TxHx256,
                                const uint16_t *kv_b_bf16,
                                uint32_t        T,
                                uint32_t        n_heads,
                                void           *stream)
{
    if (!out_q_absorbed_TxHx576 || !q_TxHx256 || !kv_b_bf16 || T == 0u || n_heads == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 65u && hy41_device_has_gfx11_wmma()) {
        dim3 grid(1u, (T + 31u) / 32u, n_heads);
        k_mla_absorb_q_wmma_fulln_f32<<<grid, 256u, 0u, s>>>(out_q_absorbed_TxHx576, q_TxHx256, kv_b_bf16, T, n_heads);
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 9u && hy41_device_has_gfx11_wmma()) {
        dim3 grid(HY41_KV_LORA_RANK / 64u, (T + 31u) / 32u, n_heads);
        k_mla_absorb_q_wmma_f32<<<grid, 128u, 0u, s>>>(out_q_absorbed_TxHx576, q_TxHx256, kv_b_bf16, T, n_heads);
        return hipGetLastError() == hipSuccess;
    }
    dim3 grid(n_heads * 4u, T, 1u);
    k_mla_absorb_q_f32<<<grid, 64u, 0u, s>>>(out_q_absorbed_TxHx576, q_TxHx256, kv_b_bf16, T, n_heads);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_mla_unabsorb_v_f32(float          *out_v_TxHx256,
                                  const float    *attn_latent_TxHx512,
                                  const uint16_t *kv_b_bf16,
                                  uint32_t        T,
                                  uint32_t        n_heads,
                                  void           *stream)
{
    if (!out_v_TxHx256 || !attn_latent_TxHx512 || !kv_b_bf16 || T == 0u || n_heads == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 2u && T <= 8u) {
        const uint64_t total_warps = static_cast<uint64_t>(n_heads) * HY41_V_HEAD_DIM;
        const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
        switch (T) {
            case 2u: k_mla_unabsorb_v_mt_f32<2u><<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, n_heads); break;
            case 3u: k_mla_unabsorb_v_mt_f32<3u><<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, n_heads); break;
            case 4u: k_mla_unabsorb_v_mt_f32<4u><<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, n_heads); break;
            case 5u: k_mla_unabsorb_v_mt_f32<5u><<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, n_heads); break;
            case 6u: k_mla_unabsorb_v_mt_f32<6u><<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, n_heads); break;
            case 7u: k_mla_unabsorb_v_mt_f32<7u><<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, n_heads); break;
            default: k_mla_unabsorb_v_mt_f32<8u><<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, n_heads); break;
        }
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 65u && hy41_device_has_gfx11_wmma()) {
        dim3 grid(1u, (T + 31u) / 32u, n_heads);
        k_mla_unabsorb_v_wmma_fulln_f32<<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, T, n_heads);
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 9u && hy41_device_has_gfx11_wmma()) {
        dim3 grid(HY41_V_HEAD_DIM / 64u, (T + 31u) / 32u, n_heads);
        k_mla_unabsorb_v_wmma_f32<<<grid, 128u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, T, n_heads);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * n_heads * (HY41_V_HEAD_DIM >> 1u);
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_mla_unabsorb_v_f32<<<grid, 256u, 0u, s>>>(out_v_TxHx256, attn_latent_TxHx512, kv_b_bf16, T, n_heads);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_indexpool_assemble_groups_f32(float       *out_groups_Gx4x128,
                                             int32_t     *out_first_pos_G,
                                             float       *carry_4x128,
                                             const float *normed_keys_Tx128,
                                             uint32_t     pos0,
                                             uint32_t     T,
                                             void        *stream)
{
    if (!carry_4x128 || !normed_keys_Tx128 || T == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t first_g = pos0 >> 2u;
    const uint32_t end_g   = (pos0 + T) >> 2u;
    const uint32_t n_emit  = (end_g > first_g) ? (end_g - first_g) : 0u;
    if (n_emit > 0u) {
        if (!out_groups_Gx4x128 || !out_first_pos_G) return false;
        k_indexpool_assemble_emit_f32<<<n_emit, HY41_INDEX_HEAD_DIM, 0u, s>>>(
            out_groups_Gx4x128, out_first_pos_G, carry_4x128, normed_keys_Tx128, pos0, first_g, n_emit);
        if (hipGetLastError() != hipSuccess) return false;
    }
    if (((pos0 + T) & 3u) != 0u) {
        k_indexpool_update_carry_f32<<<1u, HY41_INDEX_HEAD_DIM, 0u, s>>>(carry_4x128, normed_keys_Tx128, pos0, T);
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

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
                                      void           *stream)
{
    if (!out_latent_TxHx512 || !q_absorbed_TxHx576 || !kv_cache_f16 || !sinks_f32 ||
        !query_pos_dev || T == 0u || n_heads == 0u || kv_cap == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (allow_fp16_wmma && T >= 9u && (n_heads % 32u) == 0u && hy41_device_has_gfx11_wmma()) {
        dim3 grid(n_heads / 32u, T, 1u);
        k_mla_attn_latent_wmma_f16<<<grid, 256u, 0u, s>>>(
            out_latent_TxHx512, q_absorbed_TxHx576, kv_cache_f16, sinks_f32, query_pos_dev, topk_tokens_opt,
            T, n_heads, kv_cap, topk_len, swa_window, swa_is_ring, kq_scale);
        return hipGetLastError() == hipSuccess;
    }
    /* Use the same 4-warp partial sums as single-token attention across the full verify block (T <= 8). */
    if (T <= 8u) {
        dim3 grid(n_heads, T, 1u);
        k_mla_attn_latent_split4_f32<<<grid, 128u, 0u, s>>>(
            out_latent_TxHx512, q_absorbed_TxHx576, kv_cache_f16, sinks_f32, query_pos_dev, topk_tokens_opt,
            T, n_heads, kv_cap, topk_len, swa_window, swa_is_ring, kq_scale);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * n_heads;
    const uint32_t grid = static_cast<uint32_t>((total_warps + 3u) / 4u);
    k_mla_attn_latent_wave_f32<<<grid, 128u, 0u, s>>>(
        out_latent_TxHx512, q_absorbed_TxHx576, kv_cache_f16, sinks_f32, query_pos_dev, topk_tokens_opt,
        T, n_heads, kv_cap, topk_len, swa_window, swa_is_ring, kq_scale);
    return hipGetLastError() == hipSuccess;
}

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
                                   void           *stream)
{
    return hy41_rocm_mla_attn_latent_ex_f32(
        out_latent_TxHx512, q_absorbed_TxHx576, kv_cache_f16, sinks_f32, query_pos_dev, topk_tokens_opt,
        T, n_heads, kv_cap, topk_len, swa_window, swa_is_ring, kq_scale, false, stream);
}

bool hy41_rocm_moe_topk_router_f32(int32_t     *out_ids_TxK,
                                   float       *out_weights_TxK,
                                   const float *logits_TxE,
                                   const float *bias_E_f32,
                                   uint32_t     T,
                                   uint32_t     n_experts,
                                   uint32_t     top_k,
                                   float        routed_scaling_factor,
                                   void        *stream)
{
    if (!out_ids_TxK || !out_weights_TxK || !logits_TxE || T == 0u ||
        n_experts == 0u || n_experts > 512u || top_k == 0u || top_k > n_experts) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t grid = (T + 7u) / 8u;
    k_moe_topk_router_f32<<<grid, 256u, 0u, s>>>(out_ids_TxK, out_weights_TxK, logits_TxE, bias_E_f32,
                                                 T, n_experts, top_k, routed_scaling_factor);
    return hipGetLastError() == hipSuccess;
}

size_t hy41_rocm_int4_moe_grouped_scratch_bytes(uint32_t max_T,
                                                uint32_t top_k,
                                                uint32_t latent_dim,
                                                uint32_t inter_dim)
{
    if (max_T == 0u || top_k == 0u || latent_dim == 0u || inter_dim == 0u) return 0u;
    return make_moe_grouped_layout(nullptr, max_T, top_k, latent_dim, inter_dim).total_bytes;
}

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
                                      void           *stream)
{
    if (!out_latent_Tx1536 || !gate_up_packed || !gate_up_scale_bf16 ||
        !down_packed || !down_scale_bf16 || !routed_in_Tx1536 || !topk_ids_TxK || !topk_weights_TxK ||
        T == 0u || n_experts == 0u || top_k == 0u || (latent_dim % 128u) != 0u || (inter_dim % 128u) != 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);

    /* GPU-sorted Grouped INT4 MoE for T >= 2:
     *   - T in 2..8 (speculative verify): exact F32 grouped multi-token GEMV (1 read per unique expert, 100% exact F32!)
     *   - T >= 9 (prefill): 32x64 BF16 WMMA! */
    if (T >= 2u && grouped_scratch_opt && n_experts <= 512u) {
        const hy41_moe_grouped_layout L = make_moe_grouped_layout(grouped_scratch_opt, T, top_k, latent_dim, inter_dim);
        if (grouped_scratch_bytes >= L.total_bytes) {
            if (T <= 8u && scratch_inter_TxKx1536) {
                const uint32_t M = T * top_k;
                k_moe_bucket_sort<32u><<<1u, 512u, 0u, s>>>(topk_ids_TxK, M, n_experts,
                                                            L.sorted_pair_idx, L.inv_pair_pos,
                                                            L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles);
                if (hipGetLastError() != hipSuccess) return false;

                dim3 gu_grid((inter_dim + 7u) / 8u, L.max_m_tiles, 1u);
                dim3 dn_grid((latent_dim + 7u) / 8u, L.max_m_tiles, 1u);
                if (T <= 4u) {
                    k_int4_moe_grouped_gate_up_swiglu_gemv_f32<4u><<<gu_grid, 256u, 0u, s>>>(
                        scratch_inter_TxKx1536, routed_in_Tx1536, L.sorted_pair_idx,
                        gate_up_packed, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        top_k, latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;
                    k_int4_moe_grouped_down_gemv_f32<4u><<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, scratch_inter_TxKx1536, down_packed, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                } else {
                    k_int4_moe_grouped_gate_up_swiglu_gemv_f32<8u><<<gu_grid, 256u, 0u, s>>>(
                        scratch_inter_TxKx1536, routed_in_Tx1536, L.sorted_pair_idx,
                        gate_up_packed, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        top_k, latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;
                    k_int4_moe_grouped_down_gemv_f32<8u><<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, scratch_inter_TxKx1536, down_packed, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                }
                if (hipGetLastError() != hipSuccess) return false;

                dim3 red_grid((latent_dim + 255u) / 256u, T, 1u);
                k_moe_weighted_reduce4<<<red_grid, 256u, 0u, s>>>(
                    out_latent_Tx1536, L.sorted_out_f32, L.inv_pair_pos, topk_weights_TxK,
                    T, top_k, latent_dim);
                return hipGetLastError() == hipSuccess;
            }
            if (T >= 9u && hy41_device_has_gfx11_wmma()) {
                const uint32_t M = T * top_k;
                if (hy41_rocm_moe_use_wide_tile(T, n_experts, top_k, latent_dim, inter_dim)) {
                    const uint32_t max_wide = (M < (512u + (M + 63u) / 64u)) ? M : (512u + (M + 63u) / 64u);
                    k_moe_bucket_sort<64u><<<1u, 512u, 0u, s>>>(topk_ids_TxK, M, n_experts,
                                                                L.sorted_pair_idx, L.inv_pair_pos,
                                                                L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles);
                    if (hipGetLastError() != hipSuccess) return false;

                    k_moe_gather_in_bf16<<<M, 256u, 0u, s>>>(L.sorted_in_bf16, routed_in_Tx1536, L.sorted_pair_idx,
                                                             M, top_k, latent_dim);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 gu_grid((inter_dim + 127u) / 128u, max_wide, 1u);
                    k_int4_moe_grouped_gate_up_swiglu_wmma64<<<gu_grid, 256u, 0u, s>>>(
                        L.sorted_inter_bf16, L.sorted_in_bf16, gate_up_packed, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 dn_grid((latent_dim + 127u) / 128u, max_wide, 1u);
                    k_int4_moe_grouped_down_wmma64<<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, L.sorted_inter_bf16, down_packed, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                    if (hipGetLastError() != hipSuccess) return false;
                } else {
                    k_moe_bucket_sort<32u><<<1u, 512u, 0u, s>>>(topk_ids_TxK, M, n_experts,
                                                                L.sorted_pair_idx, L.inv_pair_pos,
                                                                L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles);
                    if (hipGetLastError() != hipSuccess) return false;

                    k_moe_gather_in_bf16<<<M, 256u, 0u, s>>>(L.sorted_in_bf16, routed_in_Tx1536, L.sorted_pair_idx,
                                                             M, top_k, latent_dim);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 gu_grid((inter_dim + 127u) / 128u, L.max_m_tiles, 1u);
                    k_int4_moe_grouped_gate_up_swiglu_wmma<<<gu_grid, 256u, 0u, s>>>(
                        L.sorted_inter_bf16, L.sorted_in_bf16, gate_up_packed, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 dn_grid((latent_dim + 127u) / 128u, L.max_m_tiles, 1u);
                    k_int4_moe_grouped_down_wmma<<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, L.sorted_inter_bf16, down_packed, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                    if (hipGetLastError() != hipSuccess) return false;
                }

                dim3 red_grid((latent_dim + 255u) / 256u, T, 1u);
                k_moe_weighted_reduce<<<red_grid, 256u, 0u, s>>>(
                    out_latent_Tx1536, L.sorted_out_f32, L.inv_pair_pos, topk_weights_TxK,
                    T, top_k, latent_dim);
                return hipGetLastError() == hipSuccess;
            }
        }
    }

    /* Decode (T == 1) / fallback path: LDS-cached uint4 gate_up + 4-warp split-expert down_accum! */
    if (!scratch_inter_TxKx1536) return false;
    dim3 gu_grid((inter_dim + 7u) / 8u, T * top_k, 1u);
    k_int4_moe_gate_up_swiglu_f32<<<gu_grid, 256u, 0u, s>>>(
        scratch_inter_TxKx1536, gate_up_packed, gate_up_scale_bf16, routed_in_Tx1536, topk_ids_TxK,
        T, top_k, latent_dim, inter_dim, swiglu_limit);
    if (hipGetLastError() != hipSuccess) return false;

    dim3 dn_grid(latent_dim, T, 1u);
    k_int4_moe_down_accum_f32<<<dn_grid, 128u, 0u, s>>>(
        out_latent_Tx1536, down_packed, down_scale_bf16, scratch_inter_TxKx1536,
        topk_ids_TxK, topk_weights_TxK, T, top_k, latent_dim, inter_dim);
    return hipGetLastError() == hipSuccess;
}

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
                                   void           *stream)
{
    return hy41_rocm_int4_latent_moe_ex_f32(
        out_latent_Tx1536, scratch_inter_TxKx1536, nullptr, 0u,
        gate_up_packed, gate_up_scale_bf16, down_packed, down_scale_bf16,
        routed_in_Tx1536, topk_ids_TxK, topk_weights_TxK,
        T, HY41_ROUTED_EXPERTS, top_k, latent_dim, inter_dim, swiglu_limit, stream);
}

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
                                           void           *stream)
{
    if (!out_latent_Tx1536 || !gate_up_i8 || !gate_up_scale_bf16 ||
        !down_i8 || !down_scale_bf16 || !routed_in_Tx1536 || !topk_ids_TxK || !topk_weights_TxK ||
        T == 0u || n_experts == 0u || top_k == 0u || (latent_dim % 128u) != 0u || (inter_dim % 128u) != 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);

    if (T >= 2u && grouped_scratch_opt && n_experts <= 512u) {
        const hy41_moe_grouped_layout L = make_moe_grouped_layout(grouped_scratch_opt, T, top_k, latent_dim, inter_dim);
        if (grouped_scratch_bytes >= L.total_bytes) {
            if (T <= 8u && scratch_inter_TxKx1536) {
                const uint32_t M = T * top_k;
                k_moe_bucket_sort<32u><<<1u, 512u, 0u, s>>>(topk_ids_TxK, M, n_experts,
                                                            L.sorted_pair_idx, L.inv_pair_pos,
                                                            L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles);
                if (hipGetLastError() != hipSuccess) return false;

                dim3 gu_grid((inter_dim + 7u) / 8u, L.max_m_tiles, 1u);
                dim3 dn_grid((latent_dim + 7u) / 8u, L.max_m_tiles, 1u);
                if (T <= 4u) {
                    k_int8_moe_grouped_gate_up_swiglu_gemv_f32<4u><<<gu_grid, 256u, 0u, s>>>(
                        scratch_inter_TxKx1536, routed_in_Tx1536, L.sorted_pair_idx,
                        gate_up_i8, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        top_k, latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;
                    k_int8_moe_grouped_down_gemv_f32<4u><<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, scratch_inter_TxKx1536, down_i8, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                } else {
                    k_int8_moe_grouped_gate_up_swiglu_gemv_f32<8u><<<gu_grid, 256u, 0u, s>>>(
                        scratch_inter_TxKx1536, routed_in_Tx1536, L.sorted_pair_idx,
                        gate_up_i8, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        top_k, latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;
                    k_int8_moe_grouped_down_gemv_f32<8u><<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, scratch_inter_TxKx1536, down_i8, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                }
                if (hipGetLastError() != hipSuccess) return false;

                dim3 red_grid((latent_dim + 255u) / 256u, T, 1u);
                k_moe_weighted_reduce4<<<red_grid, 256u, 0u, s>>>(
                    out_latent_Tx1536, L.sorted_out_f32, L.inv_pair_pos, topk_weights_TxK,
                    T, top_k, latent_dim);
                return hipGetLastError() == hipSuccess;
            }
            if (T >= 9u && hy41_device_has_gfx11_wmma()) {
                const uint32_t M = T * top_k;
                if (T <= 32u) {
                    const uint32_t max_t16 = (M < (512u + (M + 15u) / 16u)) ? M : (512u + (M + 15u) / 16u);
                    k_moe_bucket_sort<16u><<<1u, 512u, 0u, s>>>(topk_ids_TxK, M, n_experts,
                                                                L.sorted_pair_idx, L.inv_pair_pos,
                                                                L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles);
                    if (hipGetLastError() != hipSuccess) return false;

                    k_moe_gather_in_bf16<<<M, 256u, 0u, s>>>(L.sorted_in_bf16, routed_in_Tx1536, L.sorted_pair_idx,
                                                             M, top_k, latent_dim);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 gu_grid((inter_dim + 127u) / 128u, max_t16, 1u);
                    k_int8_moe_grouped_gate_up_swiglu_wmma16<<<gu_grid, 256u, 0u, s>>>(
                        L.sorted_inter_bf16, L.sorted_in_bf16, gate_up_i8, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 dn_grid((latent_dim + 127u) / 128u, max_t16, 1u);
                    k_int8_moe_grouped_down_wmma16<<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, L.sorted_inter_bf16, down_i8, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                    if (hipGetLastError() != hipSuccess) return false;
                } else {
                    const uint32_t max_wide = (M < (512u + (M + 63u) / 64u)) ? M : (512u + (M + 63u) / 64u);
                    k_moe_bucket_sort<64u><<<1u, 512u, 0u, s>>>(topk_ids_TxK, M, n_experts,
                                                                L.sorted_pair_idx, L.inv_pair_pos,
                                                                L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles);
                    if (hipGetLastError() != hipSuccess) return false;

                    k_moe_gather_in_bf16<<<M, 256u, 0u, s>>>(L.sorted_in_bf16, routed_in_Tx1536, L.sorted_pair_idx,
                                                             M, top_k, latent_dim);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 gu_grid((inter_dim + 127u) / 128u, max_wide, 1u);
                    k_int8_moe_grouped_gate_up_swiglu_wmma64<<<gu_grid, 256u, 0u, s>>>(
                        L.sorted_inter_bf16, L.sorted_in_bf16, gate_up_i8, gate_up_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim, swiglu_limit);
                    if (hipGetLastError() != hipSuccess) return false;

                    dim3 dn_grid((latent_dim + 127u) / 128u, max_wide, 1u);
                    k_int8_moe_grouped_down_wmma64<<<dn_grid, 256u, 0u, s>>>(
                        L.sorted_out_f32, L.sorted_inter_bf16, down_i8, down_scale_bf16,
                        L.tile_expert, L.tile_start, L.tile_len, L.d_num_tiles,
                        latent_dim, inter_dim);
                    if (hipGetLastError() != hipSuccess) return false;
                }

                dim3 red_grid((latent_dim + 255u) / 256u, T, 1u);
                k_moe_weighted_reduce<<<red_grid, 256u, 0u, s>>>(
                    out_latent_Tx1536, L.sorted_out_f32, L.inv_pair_pos, topk_weights_TxK,
                    T, top_k, latent_dim);
                return hipGetLastError() == hipSuccess;
            }
        }
    }

    if (!scratch_inter_TxKx1536) return false;
    dim3 gu_grid((inter_dim + 7u) / 8u, T * top_k, 1u);
    k_int8_moe_gate_up_swiglu_f32<<<gu_grid, 256u, 0u, s>>>(
        scratch_inter_TxKx1536, gate_up_i8, gate_up_scale_bf16, routed_in_Tx1536, topk_ids_TxK,
        T, top_k, latent_dim, inter_dim, swiglu_limit);
    if (hipGetLastError() != hipSuccess) return false;

    dim3 dn_grid(latent_dim, T, 1u);
    k_int8_moe_down_accum_f32<<<dn_grid, 128u, 0u, s>>>(
        out_latent_Tx1536, down_i8, down_scale_bf16, scratch_inter_TxKx1536,
        topk_ids_TxK, topk_weights_TxK, T, top_k, latent_dim, inter_dim);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_bf16_moe_gather_in_bf16(uint16_t       *sorted_in_bf16,
                                       const float    *routed_in_TxD,
                                       const uint32_t *sorted_pair_idx,
                                       uint32_t        M,
                                       uint32_t        top_k,
                                       uint32_t        latent_dim,
                                       void           *stream)
{
    if (!sorted_in_bf16 || !routed_in_TxD || !sorted_pair_idx || M == 0u || top_k == 0u || latent_dim == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_moe_gather_in_bf16<<<M, 256u, 0u, s>>>(sorted_in_bf16, routed_in_TxD, sorted_pair_idx, M, top_k, latent_dim);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_bf16_moe_wave_f32(float                  *sorted_out_f32,
                                 void                   *sorted_inter_buf,
                                 const uint16_t         *sorted_in_bf16_opt,
                                 const float            *routed_in_TxD_opt,
                                 const uint32_t         *sorted_pair_idx_opt,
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
                                 void                   *stream)
{
    if (num_tiles == 0u) return true;
    if (!sorted_out_f32 || !sorted_inter_buf || !tile_w_ptr || !tile_start || !tile_len ||
        latent_dim == 0u || inter_dim == 0u || (latent_dim & 7u) != 0u || (inter_dim & 7u) != 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (use_wmma && hy41_device_has_gfx11_wmma() && (latent_dim % 32u) == 0u && (inter_dim % 32u) == 0u) {
        if (!sorted_in_bf16_opt || max_tile_len > 64u) return false;
        uint16_t *inter_bf16 = static_cast<uint16_t *>(sorted_inter_buf);
        dim3 gu_grid((inter_dim + 127u) / 128u, num_tiles, 1u);
        k_bf16_moe_wave_gate_up_swiglu_wmma64<<<gu_grid, 256u, 0u, s>>>(
            inter_bf16, sorted_in_bf16_opt, tile_w_ptr,
            tile_start, tile_len, latent_dim, inter_dim, swiglu_limit);
        if (hipGetLastError() != hipSuccess) return false;

        dim3 dn_grid((latent_dim + 127u) / 128u, num_tiles, 1u);
        k_bf16_moe_wave_down_wmma64<<<dn_grid, 256u, 0u, s>>>(
            sorted_out_f32, inter_bf16, tile_w_ptr,
            tile_start, tile_len, latent_dim, inter_dim);
        return hipGetLastError() == hipSuccess;
    }

    if (!routed_in_TxD_opt || !sorted_pair_idx_opt || top_k == 0u || max_tile_len > 8u) return false;
    float *inter_f32 = static_cast<float *>(sorted_inter_buf);
    dim3 gu_grid((inter_dim + 7u) / 8u, num_tiles, 1u);
    dim3 dn_grid((latent_dim + 7u) / 8u, num_tiles, 1u);
    if (max_tile_len <= 1u) {
        k_bf16_moe_wave_gate_up_swiglu_gemv_f32<1u><<<gu_grid, 256u, 0u, s>>>(
            inter_f32, routed_in_TxD_opt, sorted_pair_idx_opt, tile_w_ptr,
            tile_start, tile_len, top_k, latent_dim, inter_dim, swiglu_limit);
        if (hipGetLastError() != hipSuccess) return false;
        k_bf16_moe_wave_down_gemv_f32<1u><<<dn_grid, 256u, 0u, s>>>(
            sorted_out_f32, inter_f32, tile_w_ptr, tile_start, tile_len, latent_dim, inter_dim);
    } else if (max_tile_len <= 2u) {
        k_bf16_moe_wave_gate_up_swiglu_gemv_f32<2u><<<gu_grid, 256u, 0u, s>>>(
            inter_f32, routed_in_TxD_opt, sorted_pair_idx_opt, tile_w_ptr,
            tile_start, tile_len, top_k, latent_dim, inter_dim, swiglu_limit);
        if (hipGetLastError() != hipSuccess) return false;
        k_bf16_moe_wave_down_gemv_f32<2u><<<dn_grid, 256u, 0u, s>>>(
            sorted_out_f32, inter_f32, tile_w_ptr, tile_start, tile_len, latent_dim, inter_dim);
    } else if (max_tile_len <= 4u) {
        k_bf16_moe_wave_gate_up_swiglu_gemv_f32<4u><<<gu_grid, 256u, 0u, s>>>(
            inter_f32, routed_in_TxD_opt, sorted_pair_idx_opt, tile_w_ptr,
            tile_start, tile_len, top_k, latent_dim, inter_dim, swiglu_limit);
        if (hipGetLastError() != hipSuccess) return false;
        k_bf16_moe_wave_down_gemv_f32<4u><<<dn_grid, 256u, 0u, s>>>(
            sorted_out_f32, inter_f32, tile_w_ptr, tile_start, tile_len, latent_dim, inter_dim);
    } else {
        k_bf16_moe_wave_gate_up_swiglu_gemv_f32<8u><<<gu_grid, 256u, 0u, s>>>(
            inter_f32, routed_in_TxD_opt, sorted_pair_idx_opt, tile_w_ptr,
            tile_start, tile_len, top_k, latent_dim, inter_dim, swiglu_limit);
        if (hipGetLastError() != hipSuccess) return false;
        k_bf16_moe_wave_down_gemv_f32<8u><<<dn_grid, 256u, 0u, s>>>(
            sorted_out_f32, inter_f32, tile_w_ptr, tile_start, tile_len, latent_dim, inter_dim);
    }
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_moe_weighted_reduce_f32(float          *out_latent_TxD,
                                       const float    *sorted_out_f32,
                                       const uint32_t *inv_pair_pos,
                                       const float    *topk_weights_TxK,
                                       uint32_t        T,
                                       uint32_t        top_k,
                                       uint32_t        latent_dim,
                                       void           *stream)
{
    if (!out_latent_TxD || !sorted_out_f32 || !inv_pair_pos || !topk_weights_TxK ||
        T == 0u || top_k == 0u || latent_dim == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 red_grid((latent_dim + 255u) / 256u, T, 1u);
    k_moe_weighted_reduce<<<red_grid, 256u, 0u, s>>>(
        out_latent_TxD, sorted_out_f32, inv_pair_pos, topk_weights_TxK, T, top_k, latent_dim);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_embed_lookup_f32(float          *out_TxH,
                                const uint16_t *embed_table_bf16,
                                const uint32_t *token_ids_dev,
                                uint32_t        T,
                                uint32_t        hidden_size,
                                void           *stream)
{
    if (!out_TxH || !embed_table_bf16 || !token_ids_dev || T == 0u || hidden_size == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid((hidden_size + 255u) / 256u, T, 1u);
    k_embed_lookup_f32<<<grid, 256u, 0u, s>>>(out_TxH, embed_table_bf16, token_ids_dev, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_ihc_init_from_embeds_f32(float       *inpL_Tx4xH,
                                        const float *embeds_TxH,
                                        uint32_t     T,
                                        uint32_t     hidden_size,
                                        void        *stream)
{
    if (!inpL_Tx4xH || !embeds_TxH || T == 0u || hidden_size == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid((hidden_size + 255u) / 256u, T, 1u);
    k_ihc_init_from_embeds_f32<<<grid, 256u, 0u, s>>>(inpL_Tx4xH, embeds_TxH, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_indexpool_save_tk_ring_f32(float       *tk_ring_16x128,
                                          const float *normed_keys_Tx128,
                                          uint32_t     pos0,
                                          uint32_t     T,
                                          void        *stream)
{
    if (!tk_ring_16x128 || !normed_keys_Tx128 || T == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_indexpool_save_tk_ring_f32<<<1u, HY41_INDEX_HEAD_DIM, 0u, s>>>(tk_ring_16x128, normed_keys_Tx128, pos0, T);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_indexpool_restore_carry_f32(float       *carry_4x128,
                                           const float *tk_ring_16x128,
                                           uint32_t     new_seq_pos,
                                           void        *stream)
{
    if (!carry_4x128 || !tk_ring_16x128) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_indexpool_restore_carry_f32<<<1u, HY41_INDEX_HEAD_DIM, 0u, s>>>(carry_4x128, tk_ring_16x128, new_seq_pos);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_dfly_fuse012_apply_f32(float          *hidden_WxH,
                                      const float    *fused_H,
                                      const uint16_t *gate_bf16,
                                      const uint16_t *gate1_bf16,
                                      const uint16_t *gate2_bf16,
                                      uint32_t        width,
                                      uint32_t        hidden_size,
                                      void           *stream)
{
    if (!hidden_WxH || !fused_H || !gate_bf16 || !gate1_bf16 || !gate2_bf16 || width == 0u || hidden_size == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t grid = (hidden_size + 255u) / 256u;
    k_dfly_fuse012_apply_f32<<<grid, 256u, 0u, s>>>(hidden_WxH, fused_H, gate_bf16, gate1_bf16, gate2_bf16, width, hidden_size);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_dfly_build_draft_topk_i32(int32_t       *out_5xWxS,
                                         const int32_t *target_topk_5xK,
                                         int32_t        anchor,
                                         uint32_t       width,
                                         uint32_t       target_topk,
                                         uint32_t       out_stride,
                                         void          *stream)
{
    if (!out_5xWxS || !target_topk_5xK || width == 0u || out_stride < target_topk + width) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_dfly_build_draft_topk_i32<<<HY41_DFLY_LAYER_COUNT, 256u, 0u, s>>>(
        out_5xWxS, target_topk_5xK, anchor, width, target_topk, out_stride);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_dfly_lc_scale_and_conf_f32(float          *low_rank,
                                          float          *out_conf_dev_opt,
                                          const float    *hidden_H,
                                          const uint16_t *slot_scale_bf16,
                                          uint32_t        slot_idx,
                                          const uint16_t *conf_w_bf16_opt,
                                          const uint16_t *conf_b_bf16_opt,
                                          uint32_t        hidden_size,
                                          uint32_t        rank,
                                          void           *stream)
{
    if (!low_rank || !hidden_H || !slot_scale_bf16 || hidden_size == 0u || rank == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_dfly_lc_scale_and_conf_f32<<<1u, 256u, 0u, s>>>(
        low_rank, out_conf_dev_opt, hidden_H, slot_scale_bf16, slot_idx, conf_w_bf16_opt, conf_b_bf16_opt, hidden_size, rank);
    return hipGetLastError() == hipSuccess;
}

} /* extern "C" */

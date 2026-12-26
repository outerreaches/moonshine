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
typedef float hy41_f32x8_t __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits)
{
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

#ifdef HY41_HAVE_GFX11_WMMA
static __device__ __forceinline__ uint16_t f32_to_bf16_rne(float v)
{
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
    }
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

/* Exact IEEE/OCP FP8 E4M3FN -> FP32 decode (bias=7, no inf, 0x7F/0xFF = NaN). */
static __device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b)
{
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24u;
    const uint32_t exp  = (b >> 3u) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        /* Subnormal: (-1)^s * 2^-6 * (mant / 8) = (-1)^s * mant * 2^-9 */
        float val = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u); /* canonical qNaN */
    }
    const uint32_t f_exp  = (exp + 120u) << 23u; /* 127 - 7 = 120 */
    const uint32_t f_mant = mant << 20u;
    return __uint_as_float(sign | f_exp | f_mant);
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
    uint32_t c = lane * 4u;
    for (; c + 3u < cols; c += 128u) {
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
    acc = warp_sum32(acc);
    if (lane == 0u) {
        if (bias) acc += bf16_to_f32(bias[row]);
        out[static_cast<size_t>(t) * rows + row] = acc;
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

/* Cooperative LDS-tiled 32x64 (K_tile=32, 4 warps = 128 threads) RDNA 3.5 BF16 WMMA:
 *   smA[32][32] = BF16 inputs  (2 KiB)
 *   smB[64][32] = BF16 weights (4 KiB)
 *   Each warp computes 16 (M) x 32 (N) via 2 x wmma_f32_16x16x16_bf16 per K-step (kk=0, 16). */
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
#endif

__global__ void k_bf16_wmma_f32(float          *out,
                                const uint16_t *w,
                                const uint16_t *bias,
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
    const uint32_t tid    = threadIdx.x; /* 0..127 */
    const uint32_t wid    = tid >> 5u;   /* 0..3 */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 1u;   /* 0..1 (M 16-row half) */
    const uint32_t wx     = wid & 1u;    /* 0..1 (N 32-row half) */

    /* Load coordinates: 128 threads -> 32x32 smA (8 elems/thread = 4 threads/row)
     * and 64x32 smB (16 elems/thread = 2 threads/row). */
    const uint32_t a_row = tid >> 2u;         /* 0..31 */
    const uint32_t a_col = (tid & 3u) << 3u;  /* 0, 8, 16, 24 */
    const uint32_t b_row = tid >> 1u;         /* 0..63 */
    const uint32_t b_col = (tid & 1u) << 4u;  /* 0, 16 */

    hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const uint32_t gm_a = tile_m + a_row;
    const uint32_t gn_b = tile_n + b_row;

    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        if (gm_a < T && (k0 + a_col + 7u) < cols) {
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
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t c = k0 + a_col + j;
                smA[a_row][a_col + j] = (gm_a < T && c < cols) ? f32_to_bf16_t(in[static_cast<size_t>(gm_a) * cols + c]) : f32_to_bf16_t(0.0f);
            }
        }

        if (gn_b < rows && (k0 + b_col + 15u) < cols) {
            const uint4 *src = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(gn_b) * cols + k0 + b_col);
            uint4 *dst = reinterpret_cast<uint4 *>(&smB[b_row][b_col]);
            dst[0] = src[0];
            dst[1] = src[1];
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t c = k0 + b_col + j;
                uint16_t wb = (gn_b < rows && c < cols) ? w[static_cast<size_t>(gn_b) * cols + c] : 0u;
                hy41_bf16_t wv; memcpy(&wv, &wb, 2u);
                smB[b_row][b_col + j] = wv;
            }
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
            if (n0 < rows) out[static_cast<size_t>(m_idx) * rows + n0] = acc0[r] + (bias ? bf16_to_f32(bias[n0]) : 0.0f);
            if (n1 < rows) out[static_cast<size_t>(m_idx) * rows + n1] = acc1[r] + (bias ? bf16_to_f32(bias[n1]) : 0.0f);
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
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = warp_id % rows;
    const uint32_t t       = warp_id / rows;
    if (t >= T) return;

    const uint32_t sc_cols = (cols + 127u) >> 7u;
    const uint32_t sb_row  = row >> 7u;
    const uint8_t  *wr     = w + static_cast<size_t>(row) * cols;
    const uint16_t *sr     = scale + static_cast<size_t>(sb_row) * sc_cols;
    const float    *xr     = in + static_cast<size_t>(t) * cols;

    float acc = 0.0f;
    /* Process 128-element blocks so every thread in a warp shares one scale per iteration! */
    for (uint32_t blk = 0u; blk < sc_cols; ++blk) {
        const float sc = bf16_to_f32(sr[blk]);
        const uint32_t c0 = blk << 7u;
        const uint32_t c = c0 + lane * 4u;
        float local = 0.0f;
        if (c + 3u < cols) {
            const uint32_t w4 = *reinterpret_cast<const uint32_t *>(wr + c);
            const float4 x4   = *reinterpret_cast<const float4 *>(xr + c);
            local += fp8_e4m3fn_to_f32(static_cast<uint8_t>(w4 & 0xFFu))         * x4.x;
            local += fp8_e4m3fn_to_f32(static_cast<uint8_t>((w4 >> 8u) & 0xFFu)) * x4.y;
            local += fp8_e4m3fn_to_f32(static_cast<uint8_t>((w4 >> 16u) & 0xFFu))* x4.z;
            local += fp8_e4m3fn_to_f32(static_cast<uint8_t>((w4 >> 24u) & 0xFFu))* x4.w;
        } else {
            for (uint32_t j = 0u; j < 4u && (c + j) < cols; ++j) {
                local += fp8_e4m3fn_to_f32(wr[c + j]) * xr[c + j];
            }
        }
        acc += local * sc;
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        out[static_cast<size_t>(t) * rows + row] = acc;
    }
}

__global__ void k_fp8_block128_wmma_f32(float          *out,
                                        const uint8_t  *w,
                                        const uint16_t *scale,
                                        const float    *in,
                                        uint32_t        T,
                                        uint32_t        rows,
                                        uint32_t        cols)
{
#ifdef HY41_HAVE_GFX11_WMMA
    __shared__ hy41_bf16_t smA[32][32];
    __shared__ hy41_bf16_t smB[64][32];

    const uint32_t tile_n  = blockIdx.x * 64u;
    const uint32_t tile_m  = blockIdx.y * 32u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wid     = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t sub     = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wy      = wid >> 1u;
    const uint32_t wx      = wid & 1u;
    const uint32_t sc_cols = (cols + 127u) >> 7u;

    const uint32_t a_row = tid >> 2u;
    const uint32_t a_col = (tid & 3u) << 3u;
    const uint32_t b_row = tid >> 1u;
    const uint32_t b_col = (tid & 1u) << 4u;
    const uint32_t gm_a  = tile_m + a_row;
    const uint32_t gn_b  = tile_n + b_row;
    const uint32_t sb_r  = gn_b >> 7u;

    hy41_f32x8_t acc0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    hy41_f32x8_t acc1 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        if (gm_a < T && (k0 + a_col + 7u) < cols) {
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
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t c = k0 + a_col + j;
                smA[a_row][a_col + j] = (gm_a < T && c < cols) ? f32_to_bf16_t(in[static_cast<size_t>(gm_a) * cols + c]) : f32_to_bf16_t(0.0f);
            }
        }

        const float sc = (gn_b < rows) ? bf16_to_f32(scale[static_cast<size_t>(sb_r) * sc_cols + (k0 >> 7u)]) : 0.0f;
        if (gn_b < rows && (k0 + b_col + 15u) < cols) {
            const uint4 w16 = *reinterpret_cast<const uint4 *>(w + static_cast<size_t>(gn_b) * cols + k0 + b_col);
            const uint32_t words[4] = { w16.x, w16.y, w16.z, w16.w };
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t u = words[p];
                smB[b_row][b_col + p * 4u + 0u] = f32_to_bf16_t(fp8_e4m3fn_to_f32(static_cast<uint8_t>(u & 0xFFu)) * sc);
                smB[b_row][b_col + p * 4u + 1u] = f32_to_bf16_t(fp8_e4m3fn_to_f32(static_cast<uint8_t>((u >> 8u) & 0xFFu)) * sc);
                smB[b_row][b_col + p * 4u + 2u] = f32_to_bf16_t(fp8_e4m3fn_to_f32(static_cast<uint8_t>((u >> 16u) & 0xFFu)) * sc);
                smB[b_row][b_col + p * 4u + 3u] = f32_to_bf16_t(fp8_e4m3fn_to_f32(static_cast<uint8_t>((u >> 24u) & 0xFFu)) * sc);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t c = k0 + b_col + j;
                const float v = (gn_b < rows && c < cols) ? (fp8_e4m3fn_to_f32(w[static_cast<size_t>(gn_b) * cols + c]) * sc) : 0.0f;
                smB[b_row][b_col + j] = f32_to_bf16_t(v);
            }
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
    (void)out; (void)w; (void)scale; (void)in; (void)T; (void)rows; (void)cols;
#endif
}

/* ---------------- Compressed-Tensors Symmetric Group-128 INT4 GEMV & WMMA ---------------- */

static __device__ __forceinline__ float dot8_int4_word_f32(uint32_t word, const float *x8)
{
    const float4 xlo = *reinterpret_cast<const float4 *>(x8);
    const float4 xhi = *reinterpret_cast<const float4 *>(x8 + 4);
    float s = 0.0f;
    s += static_cast<float>(static_cast<int>((word >>  0u) & 0xFu) - 8) * xlo.x;
    s += static_cast<float>(static_cast<int>((word >>  4u) & 0xFu) - 8) * xlo.y;
    s += static_cast<float>(static_cast<int>((word >>  8u) & 0xFu) - 8) * xlo.z;
    s += static_cast<float>(static_cast<int>((word >> 12u) & 0xFu) - 8) * xlo.w;
    s += static_cast<float>(static_cast<int>((word >> 16u) & 0xFu) - 8) * xhi.x;
    s += static_cast<float>(static_cast<int>((word >> 20u) & 0xFu) - 8) * xhi.y;
    s += static_cast<float>(static_cast<int>((word >> 24u) & 0xFu) - 8) * xhi.z;
    s += static_cast<float>(static_cast<int>((word >> 28u) & 0xFu) - 8) * xhi.w;
    return s;
}

__global__ void k_int4_g128_gemv_f32(float          *out,
                                     const uint32_t *w_packed,
                                     const uint16_t *w_scale,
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

    const uint32_t p_cols  = cols >> 3u;
    const uint32_t s_cols  = cols >> 7u;
    const uint32_t *wp     = w_packed + static_cast<size_t>(row) * p_cols;
    const uint16_t *ws     = w_scale  + static_cast<size_t>(row) * s_cols;
    const float    *xr     = in       + static_cast<size_t>(t) * cols;

    float acc = 0.0f;
    /* Each lane handles 1 uint32 word = 8 cols -> 32 lanes cover 256 cols = 2 groups of 128! */
    for (uint32_t widx = lane; widx < p_cols; widx += 32u) {
        const float sc = bf16_to_f32(ws[widx >> 4u]); /* 16 words = 128 elems per scale */
        acc += dot8_int4_word_f32(wp[widx], xr + (widx << 3u)) * sc;
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        out[static_cast<size_t>(t) * rows + row] = acc;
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

/* Single-pass per-token iHC pre kernel (1 block of 256 threads per token):
 *   1) RMS over 4*H elements
 *   2) 8-row dot product against hc_fn[8, 4*H]
 *   3) pre[4], post[4] gates
 *   4) pre-reduce into cur[H] (+ optional fused input_layernorm RMSNorm). */
__global__ void k_ihc_pre_f32(float          *cur_TxH,
                              float          *post_Tx4,
                              const float    *inpL_Tx4xH,
                              const uint16_t *hc_fn,
                              const uint16_t *hc_scale,
                              const uint16_t *hc_base,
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
        const uint16_t *fn_row = hc_fn + static_cast<size_t>(wid) * flat_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < flat_dim; i += 32u) {
            dot += bf16_to_f32(fn_row[i]) * (x[i] * inv_flat);
        }
        dot = warp_sum32(dot);
        if (lane == 0u) s_mix[wid] = dot;
    }
    __syncthreads();

    /* 3. Compute pre[0..3] and post[0..3]. */
    if (tid < 4u) {
        const float sc_pre  = bf16_to_f32(hc_scale[0]);
        const float sc_post = bf16_to_f32(hc_scale[1]);
        const float pre_v   = fast_sigmoid(s_mix[tid] * sc_pre + bf16_to_f32(hc_base[tid])) + hc_eps;
        const float post_v  = hc_magnitude * fast_sigmoid(s_mix[4u + tid] * sc_post + bf16_to_f32(hc_base[4u + tid])) + hc_eps;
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
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float bv = bout[static_cast<size_t>(t) * H + d];
    const float *pt = post + static_cast<size_t>(t) * 4u;
    const float *rt = res  + static_cast<size_t>(t) * (4u * H);
    float       *dt = dst  + static_cast<size_t>(t) * (4u * H);
    dt[0u * H + d] = rt[0u * H + d] + pt[0] * bv;
    dt[1u * H + d] = rt[1u * H + d] + pt[1] * bv;
    dt[2u * H + d] = rt[2u * H + d] + pt[2] * bv;
    dt[3u * H + d] = rt[3u * H + d] + pt[3] * bv;
}

__global__ void k_ihc_head_f32(float          *out_TxH,
                               const float    *inpL_Tx4xH,
                               const uint16_t *hc_head_fn,
                               const uint16_t *hc_head_scale,
                               const uint16_t *hc_head_base,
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
        const uint16_t *fn_row = hc_head_fn + static_cast<size_t>(wid) * flat_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < flat_dim; i += 32u) {
            dot += bf16_to_f32(fn_row[i]) * (x[i] * inv_flat);
        }
        dot = warp_sum32(dot);
        if (lane == 0u) {
            const float sc = bf16_to_f32(hc_head_scale[0]);
            s_pre[wid] = fast_sigmoid(dot * sc + bf16_to_f32(hc_head_base[wid])) + hc_eps;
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

__global__ void k_indexpool_pool_groups_f32(uint16_t       *out_pooled_f16,
                                            const float    *normed_keys,
                                            const uint16_t *key_val_w,
                                            const uint16_t *key_gate_w,
                                            const uint16_t *ape,
                                            const uint16_t *key_norm,
                                            const int32_t  *first_pos,
                                            uint32_t        n_groups,
                                            float           rms_eps,
                                            float           rope_theta)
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
    const uint16_t *wv = key_val_w  + static_cast<size_t>(d) * HY41_INDEX_HEAD_DIM;
    const uint16_t *wg = key_gate_w + static_cast<size_t>(d) * HY41_INDEX_HEAD_DIM;
    float pv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float pg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t k = 0u; k < HY41_INDEX_HEAD_DIM; ++k) {
        const float wvv = bf16_to_f32(wv[k]);
        const float wgv = bf16_to_f32(wg[k]);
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
        pg[m] += bf16_to_f32(ape[m * HY41_INDEX_HEAD_DIM + d]);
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
    s_pooled[d] = val * inv_rms * bf16_to_f32(key_norm[d]);
    __syncthreads();

    /* Trailing 64 dims get interleaved RoPE at first_pos[g]; front 64 dims stay untouched. */
    float out_v = s_pooled[d];
    if (d >= HY41_INDEX_NOPE_DIM) {
        const uint32_t r = d - HY41_INDEX_NOPE_DIM;
        const uint32_t pair_k = r >> 1u;
        const float x0 = s_pooled[HY41_INDEX_NOPE_DIM + 2u * pair_k];
        const float x1 = s_pooled[HY41_INDEX_NOPE_DIM + 2u * pair_k + 1u];
        const float inv_freq = powf(rope_theta, -static_cast<float>(2u * pair_k) / static_cast<float>(HY41_INDEX_ROPE_DIM));
        const float angle = static_cast<float>(first_pos[g]) * inv_freq;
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
     * Binary search for exact K-th score threshold (exact IEEE float monotonic bit key!)
     * in O(32 * avail_groups / blockDim.x), then compact strictly-greater + ties! */
    const float *srow = scores + static_cast<size_t>(t) * total_groups;
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_eq_take;
    __shared__ uint32_t s_write_gt;
    __shared__ uint32_t s_write_eq;
    __shared__ int32_t  s_picked[512];

    auto f32_to_ordered_u32 = [](float v) -> uint32_t {
        uint32_t u = __float_as_uint(v);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    uint32_t lo = 0u, hi = 0xFFFFFFFFu;
    for (int iter = 0; iter < 32; ++iter) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        uint32_t local_cnt = 0u;
        for (uint32_t g = tid; g < avail_groups; g += blockDim.x) {
            if (f32_to_ordered_u32(srow[g]) > mid) local_cnt++;
        }
        /* Warp + block sum */
        for (int d = 16; d > 0; d >>= 1) local_cnt += __shfl_xor(local_cnt, d, 32);
        if (tid == 0u) s_count = 0u;
        __syncthreads();
        if ((tid & 31u) == 0u) atomicAdd(&s_count, local_cnt);
        __syncthreads();
        if (s_count >= group_budget) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint32_t thresh = lo; /* count(> thresh) < group_budget <= count(>= thresh) */

    /* Count strictly greater than thresh so we know how many ties at == thresh to take. */
    uint32_t gt_cnt = 0u;
    for (uint32_t g = tid; g < avail_groups; g += blockDim.x) {
        if (f32_to_ordered_u32(srow[g]) > thresh) gt_cnt++;
    }
    for (int d = 16; d > 0; d >>= 1) gt_cnt += __shfl_xor(gt_cnt, d, 32);
    if (tid == 0u) {
        s_count = 0u;
        s_write_gt = 0u;
        s_write_eq = 0u;
    }
    __syncthreads();
    if ((tid & 31u) == 0u) atomicAdd(&s_count, gt_cnt);
    __syncthreads();
    if (tid == 0u) {
        s_eq_take = (group_budget > s_count) ? (group_budget - s_count) : 0u;
    }
    __syncthreads();

    const uint32_t gt_total = s_count;
    const uint32_t eq_need  = s_eq_take;
    for (uint32_t g = tid; g < avail_groups; g += blockDim.x) {
        const uint32_t k = f32_to_ordered_u32(srow[g]);
        if (k > thresh) {
            const uint32_t slot = atomicAdd(&s_write_gt, 1u);
            if (slot < group_budget) s_picked[slot] = static_cast<int32_t>(g);
        } else if (k == thresh && eq_need > 0u) {
            const uint32_t eq_slot = atomicAdd(&s_write_eq, 1u);
            if (eq_slot < eq_need && (gt_total + eq_slot) < group_budget) {
                s_picked[gt_total + eq_slot] = static_cast<int32_t>(g);
            }
        }
    }
    __syncthreads();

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
    /* 1 block of 256 threads per (t, h): coalesced reads across j in [0..511] of W_kc[h, i, j]! */
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h >= n_heads || t >= T) return;

    __shared__ float s_qnope[HY41_QK_NOPE_HEAD_DIM];
    const float *qh = q_in + (static_cast<size_t>(t) * n_heads + h) * HY41_QK_HEAD_DIM;
    if (tid < HY41_QK_NOPE_HEAD_DIM) {
        s_qnope[tid] = qh[tid];
    }
    __syncthreads();

    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *wkc = kv_b + static_cast<size_t>(h) * head_rows * HY41_KV_LORA_RANK;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t i = 0u; i < HY41_QK_NOPE_HEAD_DIM; ++i) {
        const float qi = s_qnope[i];
        const uint16_t *wrow = wkc + static_cast<size_t>(i) * HY41_KV_LORA_RANK;
        a0 += qi * bf16_to_f32(wrow[tid]);
        a1 += qi * bf16_to_f32(wrow[tid + 256u]);
    }

    float *dst = out_q_abs + (static_cast<size_t>(t) * n_heads + h) * HY41_KV_CACHE_DIM;
    dst[tid]        = a0;
    dst[tid + 256u] = a1;
    if (tid < HY41_QK_ROPE_HEAD_DIM) {
        dst[HY41_KV_LORA_RANK + tid] = qh[HY41_QK_NOPE_HEAD_DIM + tid];
    }
}

__global__ void k_mla_unabsorb_v_f32(float          *out_v,
                                     const float    *attn_latent,
                                     const uint16_t *kv_b,
                                     uint32_t        T,
                                     uint32_t        n_heads)
{
    /* 1 warp per (t, h, d) where d in [0..255]: coalesced dot512 against W_vc[h, d, 0..511]. */
    const uint64_t wid  = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t total = static_cast<uint64_t>(T) * n_heads * HY41_V_HEAD_DIM;
    if (wid >= total) return;

    const uint32_t d = static_cast<uint32_t>(wid % HY41_V_HEAD_DIM);
    const uint64_t th = wid / HY41_V_HEAD_DIM;
    const uint32_t h = static_cast<uint32_t>(th % n_heads);

    const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
    const uint16_t *wvc = kv_b + (static_cast<size_t>(h) * head_rows + HY41_QK_NOPE_HEAD_DIM + d) * HY41_KV_LORA_RANK;
    const float *lat = attn_latent + th * HY41_KV_LORA_RANK;

    float acc = 0.0f;
    for (uint32_t c = lane * 4u; c < HY41_KV_LORA_RANK; c += 128u) {
        const uint2 w4 = *reinterpret_cast<const uint2 *>(wvc + c);
        const float4 x4 = *reinterpret_cast<const float4 *>(lat + c);
        acc += bf16_to_f32(static_cast<uint16_t>(w4.x & 0xFFFFu)) * x4.x;
        acc += bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u))    * x4.y;
        acc += bf16_to_f32(static_cast<uint16_t>(w4.y & 0xFFFFu)) * x4.z;
        acc += bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u))    * x4.w;
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        out_v[wid] = acc;
    }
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

__global__ void k_mla_attn_latent_f32(float          *out_latent,
                                      const float    *q_absorbed,
                                      const uint16_t *kv_cache_f16,
                                      const uint16_t *sinks_bf16,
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
    /* 1 block of 128 threads (4 warps) per (t, head):
     *   - Each thread holds 4 dims of Q_latent[512] (d = tid + 0, 128, 256, 384)
     *     and threads 0..63 hold 1 dim of Q_pe[64] -> full Q in registers!
     *   - Online softmax initialized with m = sink[h], l = 1.0f, acc = 0.0f! */
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    const uint32_t tid  = threadIdx.x; /* 0..127 */
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const float *q = q_absorbed + (static_cast<size_t>(t) * n_heads + h) * HY41_KV_CACHE_DIM;
    const float q0 = q[tid];
    const float q1 = q[tid + 128u];
    const float q2 = q[tid + 256u];
    const float q3 = q[tid + 384u];
    const float qp = (tid < HY41_QK_ROPE_HEAD_DIM) ? q[HY41_KV_LORA_RANK + tid] : 0.0f;

    float m_max = bf16_to_f32(sinks_bf16[h]);
    float l_sum = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ float s_dot[4];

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
        if (kpos < 0 || kpos > qpos) continue;
        const uint32_t slot = swa_is_ring ? (static_cast<uint32_t>(kpos) % kv_cap)
                                          : static_cast<uint32_t>(kpos);
        if (slot >= kv_cap) continue;

        const uint16_t *kv = kv_cache_f16 + static_cast<size_t>(slot) * HY41_KV_CACHE_DIM;
        const float k0 = f16_bits_to_f32(kv[tid]);
        const float k1 = f16_bits_to_f32(kv[tid + 128u]);
        const float k2 = f16_bits_to_f32(kv[tid + 256u]);
        const float k3 = f16_bits_to_f32(kv[tid + 384u]);
        const float kp = (tid < HY41_QK_ROPE_HEAD_DIM) ? f16_bits_to_f32(kv[HY41_KV_LORA_RANK + tid]) : 0.0f;

        float partial = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3 + qp * kp;
        partial = warp_sum32(partial);
        if (lane == 0u) s_dot[wid] = partial;
        __syncthreads();

        const float logit = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * kq_scale;
        const float new_m = fmaxf(m_max, logit);
        const float alpha = expf(m_max - new_m);
        const float w_cur = expf(logit - new_m);

        l_sum = l_sum * alpha + w_cur;
        a0 = a0 * alpha + w_cur * k0;
        a1 = a1 * alpha + w_cur * k1;
        a2 = a2 * alpha + w_cur * k2;
        a3 = a3 * alpha + w_cur * k3;
        m_max = new_m;
    }

    const float inv_l = 1.0f / l_sum;
    float *out = out_latent + (static_cast<size_t>(t) * n_heads + h) * HY41_KV_LORA_RANK;
    out[tid]        = a0 * inv_l;
    out[tid + 128u] = a1 * inv_l;
    out[tid + 256u] = a2 * inv_l;
    out[tid + 384u] = a3 * inv_l;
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
    /* 1 warp per (t, k, row) where row in [0..inter_dim-1]. */
    const uint64_t wid  = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t total = static_cast<uint64_t>(T) * top_k * inter_dim;
    if (wid >= total) return;

    const uint32_t row = static_cast<uint32_t>(wid % inter_dim);
    const uint64_t tk  = wid / inter_dim;
    const uint32_t t   = static_cast<uint32_t>(tk / top_k);
    const int32_t  exp = topk_ids[tk];

    const uint32_t p_cols = latent_dim >> 3u;
    const uint32_t s_cols = latent_dim >> 7u;
    const size_t exp_p_stride = static_cast<size_t>(2u * inter_dim) * p_cols;
    const size_t exp_s_stride = static_cast<size_t>(2u * inter_dim) * s_cols;

    const uint32_t *wp_g = gate_up_packed + static_cast<size_t>(exp) * exp_p_stride + static_cast<size_t>(row) * p_cols;
    const uint16_t *ws_g = gate_up_scale  + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
    const uint32_t *wp_u = wp_g + static_cast<size_t>(inter_dim) * p_cols;
    const uint16_t *ws_u = ws_g + static_cast<size_t>(inter_dim) * s_cols;
    const float    *xr   = routed_in + static_cast<size_t>(t) * latent_dim;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t widx = lane; widx < p_cols; widx += 32u) {
        const uint32_t gidx = widx >> 4u;
        const float *x8 = xr + (widx << 3u);
        ag += dot8_int4_word_f32(wp_g[widx], x8) * bf16_to_f32(ws_g[gidx]);
        au += dot8_int4_word_f32(wp_u[widx], x8) * bf16_to_f32(ws_u[gidx]);
    }
    ag = warp_sum32(ag);
    au = warp_sum32(au);
    if (lane == 0u) {
        inter[tk * inter_dim + row] = swiglu_clamp(ag, au, swiglu_limit);
    }
}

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
    /* 1 warp per (t, row) in [0..latent_dim-1]: loops over k = 0..top_k-1, ZERO atomics! */
    const uint64_t wid  = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t total = static_cast<uint64_t>(T) * latent_dim;
    if (wid >= total) return;

    const uint32_t row = static_cast<uint32_t>(wid % latent_dim);
    const uint32_t t   = static_cast<uint32_t>(wid / latent_dim);

    const uint32_t p_cols = inter_dim >> 3u;
    const uint32_t s_cols = inter_dim >> 7u;
    const size_t exp_p_stride = static_cast<size_t>(latent_dim) * p_cols;
    const size_t exp_s_stride = static_cast<size_t>(latent_dim) * s_cols;

    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const size_t tk = static_cast<size_t>(t) * top_k + k;
        const int32_t exp = topk_ids[tk];
        const float   wt  = topk_weights[tk];
        const uint32_t *wp = down_packed + static_cast<size_t>(exp) * exp_p_stride + static_cast<size_t>(row) * p_cols;
        const uint16_t *ws = down_scale  + static_cast<size_t>(exp) * exp_s_stride + static_cast<size_t>(row) * s_cols;
        const float    *ir = inter       + tk * inter_dim;

        float acc = 0.0f;
        for (uint32_t widx = lane; widx < p_cols; widx += 32u) {
            acc += dot8_int4_word_f32(wp[widx], ir + (widx << 3u)) * bf16_to_f32(ws[widx >> 4u]);
        }
        sum += warp_sum32(acc) * wt;
    }
    if (lane == 0u) {
        out_latent[static_cast<size_t>(t) * latent_dim + row] = sum;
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
    if (!force_exact_f32 && T >= 5u && (cols % 32u) == 0u && hy41_device_has_gfx11_wmma()) {
        dim3 grid((rows + 63u) / 64u, (T + 31u) / 32u, 1u);
        k_bf16_wmma_f32<<<grid, 128u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * rows;
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_bf16_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, bias_bf16_opt, in_TxC, T, rows, cols);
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
    if (T >= 5u && (cols % 32u) == 0u && hy41_device_has_gfx11_wmma()) {
        dim3 grid((rows + 63u) / 64u, (T + 31u) / 32u, 1u);
        k_fp8_block128_wmma_f32<<<grid, 128u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * rows;
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_fp8_block128_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_bf16, in_TxC, T, rows, cols);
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
    const uint64_t total_warps = static_cast<uint64_t>(T) * rows;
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
                           const uint16_t *hc_fn_8x4H_bf16,
                           const uint16_t *hc_scale_2_bf16,
                           const uint16_t *hc_base_8_bf16,
                           const uint16_t *layer_norm_bf16_opt,
                           uint32_t        T,
                           uint32_t        hidden_size,
                           float           rms_eps,
                           float           hc_magnitude,
                           float           hc_eps,
                           void           *stream)
{
    if (!cur_TxH || !post_Tx4 || !inpL_Tx4xH || !hc_fn_8x4H_bf16 ||
        !hc_scale_2_bf16 || !hc_base_8_bf16 || T == 0u || hidden_size == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_ihc_pre_f32<<<T, 256u, 0u, s>>>(cur_TxH, post_Tx4, inpL_Tx4xH, hc_fn_8x4H_bf16,
                                      hc_scale_2_bf16, hc_base_8_bf16, layer_norm_bf16_opt,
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
    dim3 grid((hidden_size + 255u) / 256u, T, 1u);
    k_ihc_post_f32<<<grid, 256u, 0u, s>>>(dst_Tx4xH, res_Tx4xH, block_out_TxH, post_Tx4, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

bool hy41_rocm_ihc_head_f32(float          *out_TxH,
                            const float    *inpL_Tx4xH,
                            const uint16_t *hc_head_fn_4x4H_bf16,
                            const uint16_t *hc_head_scale_1_bf16,
                            const uint16_t *hc_head_base_4_bf16,
                            const uint16_t *final_norm_bf16_opt,
                            uint32_t        T,
                            uint32_t        hidden_size,
                            float           rms_eps,
                            float           hc_eps,
                            void           *stream)
{
    if (!out_TxH || !inpL_Tx4xH || !hc_head_fn_4x4H_bf16 ||
        !hc_head_scale_1_bf16 || !hc_head_base_4_bf16 || T == 0u || hidden_size == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_ihc_head_f32<<<T, 256u, 0u, s>>>(out_TxH, inpL_Tx4xH, hc_head_fn_4x4H_bf16,
                                       hc_head_scale_1_bf16, hc_head_base_4_bf16,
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

bool hy41_rocm_indexpool_pool_groups_f32(uint16_t       *out_pooled_f16,
                                         const float    *normed_keys_Gx4x128,
                                         const uint16_t *key_val_w_bf16,
                                         const uint16_t *key_gate_w_bf16,
                                         const uint16_t *intra_group_ape_4x128_bf16,
                                         const uint16_t *key_norm_128_bf16,
                                         const int32_t  *first_pos_dev,
                                         uint32_t        n_groups,
                                         float           rms_eps,
                                         float           rope_theta,
                                         void           *stream)
{
    if (!out_pooled_f16 || !normed_keys_Gx4x128 || !key_val_w_bf16 || !key_gate_w_bf16 ||
        !intra_group_ape_4x128_bf16 || !key_norm_128_bf16 || !first_pos_dev || n_groups == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_indexpool_pool_groups_f32<<<n_groups, HY41_INDEX_HEAD_DIM, 0u, s>>>(
        out_pooled_f16, normed_keys_Gx4x128, key_val_w_bf16, key_gate_w_bf16,
        intra_group_ape_4x128_bf16, key_norm_128_bf16, first_pos_dev, n_groups, rms_eps, rope_theta);
    return hipGetLastError() == hipSuccess;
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
    dim3 grid(n_heads, T, 1u);
    k_mla_absorb_q_f32<<<grid, 256u, 0u, s>>>(out_q_absorbed_TxHx576, q_TxHx256, kv_b_bf16, T, n_heads);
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
    const uint64_t total_warps = static_cast<uint64_t>(T) * n_heads * HY41_V_HEAD_DIM;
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

bool hy41_rocm_mla_attn_latent_f32(float          *out_latent_TxHx512,
                                   const float    *q_absorbed_TxHx576,
                                   const uint16_t *kv_cache_f16,
                                   const uint16_t *sinks_bf16,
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
    if (!out_latent_TxHx512 || !q_absorbed_TxHx576 || !kv_cache_f16 || !sinks_bf16 ||
        !query_pos_dev || T == 0u || n_heads == 0u || kv_cap == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(n_heads, T, 1u);
    k_mla_attn_latent_f32<<<grid, 128u, 0u, s>>>(out_latent_TxHx512, q_absorbed_TxHx576, kv_cache_f16,
                                                 sinks_bf16, query_pos_dev, topk_tokens_opt,
                                                 T, n_heads, kv_cap, topk_len, swa_window,
                                                 swa_is_ring, kq_scale);
    return hipGetLastError() == hipSuccess;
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
    if (!out_latent_Tx1536 || !scratch_inter_TxKx1536 || !gate_up_packed || !gate_up_scale_bf16 ||
        !down_packed || !down_scale_bf16 || !routed_in_Tx1536 || !topk_ids_TxK || !topk_weights_TxK ||
        T == 0u || top_k == 0u || (latent_dim % 128u) != 0u || (inter_dim % 128u) != 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint64_t gu_warps = static_cast<uint64_t>(T) * top_k * inter_dim;
    const uint32_t gu_grid  = static_cast<uint32_t>((gu_warps + 7u) / 8u);
    k_int4_moe_gate_up_swiglu_f32<<<gu_grid, 256u, 0u, s>>>(
        scratch_inter_TxKx1536, gate_up_packed, gate_up_scale_bf16, routed_in_Tx1536, topk_ids_TxK,
        T, top_k, latent_dim, inter_dim, swiglu_limit);
    if (hipGetLastError() != hipSuccess) return false;

    const uint64_t dn_warps = static_cast<uint64_t>(T) * latent_dim;
    const uint32_t dn_grid  = static_cast<uint32_t>((dn_warps + 7u) / 8u);
    k_int4_moe_down_accum_f32<<<dn_grid, 256u, 0u, s>>>(
        out_latent_Tx1536, down_packed, down_scale_bf16, scratch_inter_TxKx1536,
        topk_ids_TxK, topk_weights_TxK, T, top_k, latent_dim, inter_dim);
    return hipGetLastError() == hipSuccess;
}

} /* extern "C" */

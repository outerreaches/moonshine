#include "ling33_rocm_ops.h"
#include "ling33_architecture.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <rocprim/device/device_radix_sort.hpp>
#pragma GCC diagnostic pop

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define LING33_HAVE_GFX11_WMMA 1
typedef __bf16 ling33_bf16_t;
typedef __bf16 ling33_bf16x16_t __attribute__((ext_vector_type(16)));
typedef float  ling33_f32x8_t   __attribute__((ext_vector_type(8)));
#endif

namespace {

static bool g_wmma_checked = false;
static bool g_wmma_avail   = false;

static bool device_has_gfx11_wmma()
{
    if (!g_wmma_checked) {
        int dev = 0;
        hipDeviceProp_t prop;
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            g_wmma_avail = (prop.major == 11);
        }
        g_wmma_checked = true;
    }
    return g_wmma_avail;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h)
{
    uint32_t u = static_cast<uint32_t>(h) << 16u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

#ifdef LING33_HAVE_GFX11_WMMA
__device__ __forceinline__ ling33_bf16_t f32_to_bf16_t(float f)
{
    uint16_t bits = f32_to_bf16_rne(f);
    ling33_bf16_t out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

__device__ __forceinline__ ling33_bf16x16_t load_bf16x16_lds(const ling33_bf16_t *p)
{
    ling33_bf16x16_t v;
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = p[i];
    return v;
}
#endif

__device__ __forceinline__ float warp_sum32(float v)
{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float *smem)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = warp_sum32(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float total = (threadIdx.x < 8u) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0u) {
        total += __shfl_xor(total, 4, 32);
        total += __shfl_xor(total, 2, 32);
        total += __shfl_xor(total, 1, 32);
        if (lane == 0u) smem[0] = total;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_sum_128(float v, float *smem)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = warp_sum32(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float total = (threadIdx.x < 4u) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0u) {
        total += __shfl_xor(total, 2, 32);
        total += __shfl_xor(total, 1, 32);
        if (lane == 0u) smem[0] = total;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

/* Exact OCP FP8 E4M3FN positive magnitude table (128 entries; 0x7F -> 0.0f). */
__device__ __constant__ float kFp8PosLut[128] = {
    0.000000000f, 0.001953125f, 0.003906250f, 0.005859375f, 0.007812500f, 0.009765625f, 0.011718750f, 0.013671875f,
    0.015625000f, 0.017578125f, 0.019531250f, 0.021484375f, 0.023437500f, 0.025390625f, 0.027343750f, 0.029296875f,
    0.031250000f, 0.035156250f, 0.039062500f, 0.042968750f, 0.046875000f, 0.050781250f, 0.054687500f, 0.058593750f,
    0.062500000f, 0.070312500f, 0.078125000f, 0.085937500f, 0.093750000f, 0.101562500f, 0.109375000f, 0.117187500f,
    0.125000000f, 0.140625000f, 0.156250000f, 0.171875000f, 0.187500000f, 0.203125000f, 0.218750000f, 0.234375000f,
    0.250000000f, 0.281250000f, 0.312500000f, 0.343750000f, 0.375000000f, 0.406250000f, 0.437500000f, 0.468750000f,
    0.500000000f, 0.562500000f, 0.625000000f, 0.687500000f, 0.750000000f, 0.812500000f, 0.875000000f, 0.937500000f,
    1.000000000f, 1.125000000f, 1.250000000f, 1.375000000f, 1.500000000f, 1.625000000f, 1.750000000f, 1.875000000f,
    2.000000000f, 2.250000000f, 2.500000000f, 2.750000000f, 3.000000000f, 3.250000000f, 3.500000000f, 3.750000000f,
    4.000000000f, 4.500000000f, 5.000000000f, 5.500000000f, 6.000000000f, 6.500000000f, 7.000000000f, 7.500000000f,
    8.000000000f, 9.000000000f, 10.00000000f, 11.00000000f, 12.00000000f, 13.00000000f, 14.00000000f, 15.00000000f,
    16.00000000f, 18.00000000f, 20.00000000f, 22.00000000f, 24.00000000f, 26.00000000f, 28.00000000f, 30.00000000f,
    32.00000000f, 36.00000000f, 40.00000000f, 44.00000000f, 48.00000000f, 52.00000000f, 56.00000000f, 60.00000000f,
    64.00000000f, 72.00000000f, 80.00000000f, 88.00000000f, 96.00000000f, 104.0000000f, 112.0000000f, 120.0000000f,
    128.0000000f, 144.0000000f, 160.0000000f, 176.0000000f, 192.0000000f, 208.0000000f, 224.0000000f, 240.0000000f,
    256.0000000f, 288.0000000f, 320.0000000f, 352.0000000f, 384.0000000f, 416.0000000f, 448.0000000f, 0.000000000f
};

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t c)
{
    const uint32_t mag = __float_as_uint(kFp8PosLut[c & 0x7Fu]);
    return __uint_as_float(mag | (static_cast<uint32_t>(c & 0x80u) << 24u));
}

__device__ __forceinline__ float dot4_fp8_u32(uint32_t w4, float4 x)
{
    float s = fp8_e4m3_to_f32(static_cast<uint8_t>(w4 & 0xFFu)) * x.x;
    s = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 8u) & 0xFFu)), x.y, s);
    s = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 16u) & 0xFFu)), x.z, s);
    s = fmaf(fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 24u) & 0xFFu)), x.w, s);
    return s;
}

__device__ __forceinline__ float dot16_fp8_u4(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3)
{
    return (dot4_fp8_u32(w.x, x0) + dot4_fp8_u32(w.y, x1)) +
           (dot4_fp8_u32(w.z, x2) + dot4_fp8_u32(w.w, x3));
}

__device__ __constant__ float kMxfp4Mag[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

__device__ __forceinline__ float mxfp4_nib_to_f32(uint8_t nib)
{
    float v = kMxfp4Mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e)
{
    if (e == 0u) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23u;
    return __uint_as_float(bits);
}

/* ---------------- FP8 Block-128x128 (F32 scale) Kernels ---------------- */

__global__ void k_fp8_gemv_f32(float         *out,
                               const uint8_t *w,
                               const float   *scale,
                               const float   *in,
                               uint32_t       T,
                               uint32_t       rows,
                               uint32_t       cols)
{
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
    const uint32_t sb_row  = row0 >> 7u;
    const uint8_t *wr0     = w + static_cast<size_t>(row0) * cols;
    const uint8_t *wr1     = has_r1 ? (wr0 + cols) : wr0;
    const float   *sr      = scale + static_cast<size_t>(sb_row) * sc_cols;
    const float   *xr      = in + static_cast<size_t>(t) * cols;

    float acc0 = 0.0f, acc1 = 0.0f;
    if ((cols & 15u) == 0u) {
        for (uint32_t c0 = 0u; c0 < cols; c0 += 512u) {
            const uint32_t c = c0 + (lane << 4u);
            if (c < cols) {
                const float  sc = sr[c >> 7u];
                const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
                const float4 x2 = *reinterpret_cast<const float4 *>(xr + c + 8u);
                const float4 x3 = *reinterpret_cast<const float4 *>(xr + c + 12u);
                const uint4  w0 = *reinterpret_cast<const uint4 *>(wr0 + c);
                acc0 += dot16_fp8_u4(w0, x0, x1, x2, x3) * sc;
                if (has_r1) {
                    const uint4 w1 = *reinterpret_cast<const uint4 *>(wr1 + c);
                    acc1 += dot16_fp8_u4(w1, x0, x1, x2, x3) * sc;
                }
            }
        }
    } else {
        for (uint32_t blk = 0u; blk < sc_cols; ++blk) {
            const float sc = sr[blk];
            const uint32_t c = (blk << 7u) + lane * 4u;
            float l0 = 0.0f, l1 = 0.0f;
            for (uint32_t j = 0u; j < 4u && (c + j) < cols; ++j) {
                const float xv = xr[c + j];
                l0 += fp8_e4m3_to_f32(wr0[c + j]) * xv;
                if (has_r1) l1 += fp8_e4m3_to_f32(wr1[c + j]) * xv;
            }
            acc0 += l0 * sc;
            if (has_r1) acc1 += l1 * sc;
        }
    }
    acc0 = warp_sum32(acc0);
    if (has_r1) acc1 = warp_sum32(acc1);
    if (lane == 0u) {
        float *dst = out + static_cast<size_t>(t) * rows;
        dst[row0] = acc0;
        if (has_r1) dst[row1] = acc1;
    }
}

template <uint32_t MT>
__global__ void k_fp8_gemv_mt_f32(float         *out,
                                  const uint8_t *w,
                                  const float   *scale,
                                  const float   *in,
                                  uint32_t       rows,
                                  uint32_t       cols)
{
    const uint32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    const uint32_t sc_cols = (cols + 127u) >> 7u;
    const uint8_t *wr      = w + static_cast<size_t>(row) * cols;
    const float   *sr      = scale + static_cast<size_t>(row >> 7u) * sc_cols;

    float acc[MT];
    #pragma unroll
    for (uint32_t t = 0u; t < MT; ++t) acc[t] = 0.0f;

    for (uint32_t c0 = 0u; c0 < cols; c0 += 512u) {
        const uint32_t c = c0 + (lane << 4u);
        if (c < cols) {
            const float sc = sr[c >> 7u];
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + c);
            #pragma unroll
            for (uint32_t t = 0u; t < MT; ++t) {
                const float *xr = in + static_cast<size_t>(t) * cols + c;
                const float4 x0 = *reinterpret_cast<const float4 *>(xr);
                const float4 x1 = *reinterpret_cast<const float4 *>(xr + 4u);
                const float4 x2 = *reinterpret_cast<const float4 *>(xr + 8u);
                const float4 x3 = *reinterpret_cast<const float4 *>(xr + 12u);
                acc[t] += dot16_fp8_u4(wv, x0, x1, x2, x3) * sc;
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < MT; ++t) {
        acc[t] = warp_sum32(acc[t]);
        if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = acc[t];
    }
}

__global__ void k_fp8_wmma_f32(float         *out,
                               const uint8_t *w,
                               const float   *scale,
                               const float   *in,
                               uint32_t       T,
                               uint32_t       rows,
                               uint32_t       cols)
{
#ifdef LING33_HAVE_GFX11_WMMA
    __shared__ float                   fp8_lut[256];
    alignas(16) __shared__ ling33_bf16_t smA[128][40];
    alignas(16) __shared__ ling33_bf16_t smB[128][40];

    const uint32_t tile_n  = blockIdx.x * 128u;
    const uint32_t tile_m  = blockIdx.y * 128u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wid     = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t sub     = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wy      = wid >> 1u;
    const uint32_t wx      = wid & 1u;
    const uint32_t sc_cols = (cols + 127u) >> 7u;

    fp8_lut[tid] = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
    __syncthreads();

    const uint32_t a_row = tid >> 1u;
    const uint32_t a_col = (tid & 1u) << 4u;
    const uint32_t gm_a  = tile_m + a_row;
    const uint32_t gn_b  = tile_n + a_row;
    const uint32_t sb_r  = gn_b >> 7u;

    ling33_f32x8_t acc00 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc01 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc02 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc03 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc10 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc11 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc12 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc13 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    float sc = 0.0f;
    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        if ((k0 & 127u) == 0u) {
            sc = (gn_b < rows) ? scale[static_cast<size_t>(sb_r) * sc_cols + (k0 >> 7u)] : 0.0f;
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

        if (gn_b < rows && (k0 + a_col + 15u) < cols) {
            const uint4 w16 = *reinterpret_cast<const uint4 *>(w + static_cast<size_t>(gn_b) * cols + k0 + a_col);
            const uint32_t words[4] = { w16.x, w16.y, w16.z, w16.w };
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t u = words[p];
                smB[a_row][a_col + p * 4u + 0u] = f32_to_bf16_t(fp8_lut[u & 0xFFu] * sc);
                smB[a_row][a_col + p * 4u + 1u] = f32_to_bf16_t(fp8_lut[(u >>  8u) & 0xFFu] * sc);
                smB[a_row][a_col + p * 4u + 2u] = f32_to_bf16_t(fp8_lut[(u >> 16u) & 0xFFu] * sc);
                smB[a_row][a_col + p * 4u + 3u] = f32_to_bf16_t(fp8_lut[(u >> 24u) & 0xFFu] * sc);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t c = k0 + a_col + j;
                const float v = (gn_b < rows && c < cols) ? (fp8_lut[w[static_cast<size_t>(gn_b) * cols + c]] * sc) : 0.0f;
                smB[a_row][a_col + j] = f32_to_bf16_t(v);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const ling33_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 32u + sub][kk]);
            const ling33_bf16x16_t a1 = load_bf16x16_lds(&smA[wy * 32u + 16u + sub][kk]);
            const uint32_t nb = wx * 64u + sub;
            const ling33_bf16x16_t b0 = load_bf16x16_lds(&smB[nb +  0u][kk]);
            const ling33_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
            const ling33_bf16x16_t b2 = load_bf16x16_lds(&smB[nb + 32u][kk]);
            const ling33_bf16x16_t b3 = load_bf16x16_lds(&smB[nb + 48u][kk]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc01);
            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b2, acc02);
            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b3, acc03);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc11);
            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b2, acc12);
            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b3, acc13);
        }
        __syncthreads();
    }

    const uint32_t m_base = tile_m + wy * 32u;
    const uint32_t n_base = tile_n + wx * 64u + sub;
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t gm0 = m_base + r * 2u + half_w;
        const uint32_t gm1 = gm0 + 16u;
        if (gm0 < T) {
            float *d0 = out + static_cast<size_t>(gm0) * rows;
            if (n_base +  0u < rows) d0[n_base +  0u] = acc00[r];
            if (n_base + 16u < rows) d0[n_base + 16u] = acc01[r];
            if (n_base + 32u < rows) d0[n_base + 32u] = acc02[r];
            if (n_base + 48u < rows) d0[n_base + 48u] = acc03[r];
        }
        if (gm1 < T) {
            float *d1 = out + static_cast<size_t>(gm1) * rows;
            if (n_base +  0u < rows) d1[n_base +  0u] = acc10[r];
            if (n_base + 16u < rows) d1[n_base + 16u] = acc11[r];
            if (n_base + 32u < rows) d1[n_base + 32u] = acc12[r];
            if (n_base + 48u < rows) d1[n_base + 48u] = acc13[r];
        }
    }
#else
    (void)out; (void)w; (void)scale; (void)in; (void)T; (void)rows; (void)cols;
#endif
}

/* ---------------- BF16 GEMV & WMMA ---------------- */

__global__ void k_bf16_gemv_f32(float          *out,
                                const uint16_t *w,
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
        for (uint32_t c0 = 0u; c0 < cols; c0 += 256u) {
            const uint32_t c = c0 + (lane << 3u);
            if (c < cols) {
                const uint4  wv = *reinterpret_cast<const uint4 *>(wr + c);
                const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), x0.x, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.x >> 16u)),    x0.y, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), x0.z, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.y >> 16u)),    x0.w, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), x1.x, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.z >> 16u)),    x1.y, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), x1.z, acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(wv.w >> 16u)),    x1.w, acc);
            }
        }
    } else {
        for (uint32_t c = lane; c < cols; c += 32u) {
            acc = fmaf(bf16_to_f32(wr[c]), xr[c], acc);
        }
    }
    acc = warp_sum32(acc);
    if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = acc;
}

template <uint32_t NT>
__global__ void k_bf16_gemv_mt_f32(float          *out,
                                   const uint16_t *w,
                                   const float    *in,
                                   uint32_t        rows,
                                   uint32_t        cols)
{
    const uint32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    const uint16_t *wr = w + static_cast<size_t>(row) * cols;
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    for (uint32_t c0 = 0u; c0 < cols; c0 += 256u) {
        const uint32_t c = c0 + (lane << 3u);
        if (c < cols) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(wr + c);
            const float w0 = bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(wv.x >> 16u));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(wv.y >> 16u));
            const float w4 = bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
            const float w5 = bf16_to_f32(static_cast<uint16_t>(wv.z >> 16u));
            const float w6 = bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
            const float w7 = bf16_to_f32(static_cast<uint16_t>(wv.w >> 16u));
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float *xr = in + static_cast<size_t>(t) * cols + c;
                const float4 x0 = *reinterpret_cast<const float4 *>(xr);
                const float4 x1 = *reinterpret_cast<const float4 *>(xr + 4u);
                float a = acc[t];
                a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a);
                a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
                a = fmaf(w4, x1.x, a); a = fmaf(w5, x1.y, a);
                a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
                acc[t] = a;
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        const float s = warp_sum32(acc[t]);
        if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = s;
    }
}

__global__ void k_bf16_wmma_f32(float          *out,
                                const uint16_t *w,
                                const float    *in,
                                uint32_t        T,
                                uint32_t        rows,
                                uint32_t        cols)
{
#ifdef LING33_HAVE_GFX11_WMMA
    alignas(16) __shared__ ling33_bf16_t smA[128][40];
    alignas(16) __shared__ ling33_bf16_t smB[128][40];

    const uint32_t tile_n = blockIdx.x * 128u;
    const uint32_t tile_m = blockIdx.y * 128u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 1u;
    const uint32_t wx     = wid & 1u;

    const uint32_t a_row = tid >> 1u;
    const uint32_t a_col = (tid & 1u) << 4u;
    const uint32_t gm_a  = tile_m + a_row;
    const uint32_t gn_b  = tile_n + a_row;

    ling33_f32x8_t acc00 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc01 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc02 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc03 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc10 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc11 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc12 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc13 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    #pragma nounroll
    for (uint32_t k0 = 0u; k0 < cols; k0 += 32u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t c = k0 + a_col + j;
            smA[a_row][a_col + j] = (gm_a < T && c < cols) ? f32_to_bf16_t(in[static_cast<size_t>(gm_a) * cols + c]) : f32_to_bf16_t(0.0f);
            uint16_t bbits = (gn_b < rows && c < cols) ? w[static_cast<size_t>(gn_b) * cols + c] : 0u;
            ling33_bf16_t bv;
            __builtin_memcpy(&bv, &bbits, sizeof(bv));
            smB[a_row][a_col + j] = bv;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const ling33_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 32u + sub][kk]);
            const ling33_bf16x16_t a1 = load_bf16x16_lds(&smA[wy * 32u + 16u + sub][kk]);
            const uint32_t nb = wx * 64u + sub;
            const ling33_bf16x16_t b0 = load_bf16x16_lds(&smB[nb +  0u][kk]);
            const ling33_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
            const ling33_bf16x16_t b2 = load_bf16x16_lds(&smB[nb + 32u][kk]);
            const ling33_bf16x16_t b3 = load_bf16x16_lds(&smB[nb + 48u][kk]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc01);
            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b2, acc02);
            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b3, acc03);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc11);
            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b2, acc12);
            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b3, acc13);
        }
        __syncthreads();
    }

    const uint32_t m_base = tile_m + wy * 32u;
    const uint32_t n_base = tile_n + wx * 64u + sub;
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t gm0 = m_base + r * 2u + half_w;
        const uint32_t gm1 = gm0 + 16u;
        if (gm0 < T) {
            float *d0 = out + static_cast<size_t>(gm0) * rows;
            if (n_base +  0u < rows) d0[n_base +  0u] = acc00[r];
            if (n_base + 16u < rows) d0[n_base + 16u] = acc01[r];
            if (n_base + 32u < rows) d0[n_base + 32u] = acc02[r];
            if (n_base + 48u < rows) d0[n_base + 48u] = acc03[r];
        }
        if (gm1 < T) {
            float *d1 = out + static_cast<size_t>(gm1) * rows;
            if (n_base +  0u < rows) d1[n_base +  0u] = acc10[r];
            if (n_base + 16u < rows) d1[n_base + 16u] = acc11[r];
            if (n_base + 32u < rows) d1[n_base + 32u] = acc12[r];
            if (n_base + 48u < rows) d1[n_base + 48u] = acc13[r];
        }
    }
#else
    (void)out; (void)w; (void)in; (void)T; (void)rows; (void)cols;
#endif
}

/* ---------------- MXFP4 GEMV ---------------- */

__global__ void k_mxfp4_gemv_f32(float         *out,
                                 const uint8_t *w,
                                 const float   *in,
                                 uint32_t       T,
                                 uint32_t       rows,
                                 uint32_t       cols)
{
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = warp_id % rows;
    const uint32_t t       = warp_id / rows;
    if (t >= T) return;

    const uint32_t nblk   = cols >> 5u;
    const uint8_t *wr     = w + static_cast<size_t>(row) * nblk * 17u;
    const float   *xr     = in + static_cast<size_t>(t) * cols;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nblk; b += 32u) {
        const uint8_t *bp = wr + static_cast<size_t>(b) * 17u;
        const float sc    = e8m0_to_f32(bp[0]);
        const float *xb   = xr + (b << 5u);
        float local = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t pk = bp[1u + j];
            local = fmaf(mxfp4_nib_to_f32(pk & 0x0Fu), xb[j], local);
            local = fmaf(mxfp4_nib_to_f32(pk >> 4u),   xb[16u + j], local);
        }
        acc = fmaf(local, sc, acc);
    }
    acc = warp_sum32(acc);
    if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = acc;
}

template <uint32_t NT>
__global__ void k_mxfp4_gemv_mt_f32(float         *out,
                                    const uint8_t *w,
                                    const float   *in,
                                    uint32_t       rows,
                                    uint32_t       cols)
{
    const uint32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    const uint32_t nblk = cols >> 5u;
    const uint8_t *wr   = w + static_cast<size_t>(row) * nblk * 17u;
    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    for (uint32_t b = lane; b < nblk; b += 32u) {
        const uint8_t *bp = wr + static_cast<size_t>(b) * 17u;
        const float sc    = e8m0_to_f32(bp[0]);
        float loc[NT];
        #pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) loc[t] = 0.0f;
        /* Exact same interleaved (j, 16+j) FMA order as k_mxfp4_gemv_f32 for bit-exact K=0 vs DSpark! */
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t pk = bp[1u + j];
            const float w0   = mxfp4_nib_to_f32(pk & 0x0Fu);
            const float w1   = mxfp4_nib_to_f32(pk >> 4u);
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float *xb = in + static_cast<size_t>(t) * cols + (b << 5u);
                loc[t] = fmaf(w0, xb[j], loc[t]);
                loc[t] = fmaf(w1, xb[16u + j], loc[t]);
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            acc[t] = fmaf(loc[t], sc, acc[t]);
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        const float s = warp_sum32(acc[t]);
        if (lane == 0u) out[static_cast<size_t>(t) * rows + row] = s;
    }
}

__global__ void k_mxfp4_wmma_f32(float         *out,
                                 const uint8_t *w,
                                 const float   *in,
                                 uint32_t       T,
                                 uint32_t       rows,
                                 uint32_t       cols)
{
#ifdef LING33_HAVE_GFX11_WMMA
    alignas(16) __shared__ ling33_bf16_t smA[128][40];
    alignas(16) __shared__ ling33_bf16_t smB[128][40];

    const uint32_t tile_n = blockIdx.x * 128u;
    const uint32_t tile_m = blockIdx.y * 128u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wy     = wid >> 1u;
    const uint32_t wx     = wid & 1u;

    const uint32_t a_row  = tid >> 1u;        /* 0..127 */
    const uint32_t hi_nib = tid & 1u;         /* 0 -> elems 0..15 (lo), 1 -> elems 16..31 (hi) */
    const uint32_t a_col  = hi_nib << 4u;     /* 0 or 16 */
    const uint32_t gm_a   = tile_m + a_row;
    const uint32_t gn_b   = tile_n + a_row;
    const uint32_t nblk   = cols >> 5u;

    ling33_f32x8_t acc00 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc01 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc02 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc03 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc10 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc11 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc12 = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ling33_f32x8_t acc13 = { 0, 0, 0, 0, 0, 0, 0, 0 };

    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint32_t k0 = b << 5u;
        if (gm_a < T) {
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
            for (uint32_t j = 0u; j < 16u; ++j) smA[a_row][a_col + j] = f32_to_bf16_t(0.0f);
        }

        if (gn_b < rows) {
            const uint8_t *bp = w + (static_cast<size_t>(gn_b) * nblk + b) * 17u;
            const float sc = e8m0_to_f32(bp[0]);
            const uint32_t sh = hi_nib << 2u; /* 0 or 4 */
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t nib = (bp[1u + j] >> sh) & 0x0Fu;
                smB[a_row][a_col + j] = f32_to_bf16_t(mxfp4_nib_to_f32(nib) * sc);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) smB[a_row][a_col + j] = f32_to_bf16_t(0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const ling33_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 32u + sub][kk]);
            const ling33_bf16x16_t a1 = load_bf16x16_lds(&smA[wy * 32u + 16u + sub][kk]);
            const uint32_t nb = wx * 64u + sub;
            const ling33_bf16x16_t b0 = load_bf16x16_lds(&smB[nb +  0u][kk]);
            const ling33_bf16x16_t b1 = load_bf16x16_lds(&smB[nb + 16u][kk]);
            const ling33_bf16x16_t b2 = load_bf16x16_lds(&smB[nb + 32u][kk]);
            const ling33_bf16x16_t b3 = load_bf16x16_lds(&smB[nb + 48u][kk]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc01);
            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b2, acc02);
            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b3, acc03);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc11);
            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b2, acc12);
            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b3, acc13);
        }
        __syncthreads();
    }

    const uint32_t m_base = tile_m + wy * 32u;
    const uint32_t n_base = tile_n + wx * 64u + sub;
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t gm0 = m_base + r * 2u + half_w;
        const uint32_t gm1 = gm0 + 16u;
        if (gm0 < T) {
            float *d0 = out + static_cast<size_t>(gm0) * rows;
            if (n_base +  0u < rows) d0[n_base +  0u] = acc00[r];
            if (n_base + 16u < rows) d0[n_base + 16u] = acc01[r];
            if (n_base + 32u < rows) d0[n_base + 32u] = acc02[r];
            if (n_base + 48u < rows) d0[n_base + 48u] = acc03[r];
        }
        if (gm1 < T) {
            float *d1 = out + static_cast<size_t>(gm1) * rows;
            if (n_base +  0u < rows) d1[n_base +  0u] = acc10[r];
            if (n_base + 16u < rows) d1[n_base + 16u] = acc11[r];
            if (n_base + 32u < rows) d1[n_base + 32u] = acc12[r];
            if (n_base + 48u < rows) d1[n_base + 48u] = acc13[r];
        }
    }
#else
    (void)out; (void)w; (void)in; (void)T; (void)rows; (void)cols;
#endif
}

/* ---------------- Norms, SwiGLU, Elementwise ---------------- */

__global__ void k_rmsnorm_f32(float          *out,
                              const float    *in,
                              const uint16_t *w,
                              uint32_t        T,
                              uint32_t        D,
                              float           eps)
{
    __shared__ float smem[8];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float *xr = in + static_cast<size_t>(t) * D;
    float       *yr = out + static_cast<size_t>(t) * D;
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(block_sum_256(sq, smem) / static_cast<float>(D) + eps);
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        /* Exact match to BailingMoeV3RMSNorm: w * bf16(x * inv_rms) */
        const float normed = bf16_to_f32(f32_to_bf16_rne(xr[i] * inv_rms));
        yr[i] = bf16_to_f32(w[i]) * normed;
    }
}

__global__ void k_layernorm_f32(float          *out,
                                const float    *in,
                                const uint16_t *w,
                                const uint16_t *b,
                                uint32_t        T,
                                uint32_t        D,
                                float           eps)
{
    __shared__ float smem[8];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float *xr = in + static_cast<size_t>(t) * D;
    float       *yr = out + static_cast<size_t>(t) * D;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    const float mean = block_sum_256(sum, smem) / static_cast<float>(D);
    float var = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = xr[i] - mean;
        var = fmaf(d, d, var);
    }
    const float inv_std = rsqrtf(block_sum_256(var, smem) / static_cast<float>(D) + eps);
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float y = (xr[i] - mean) * inv_std;
        if (w) y *= bf16_to_f32(w[i]);
        if (b) y += bf16_to_f32(b[i]);
        yr[i] = y;
    }
}

__global__ void k_swiglu_f32(float       *out,
                             const float *gate,
                             const float *up,
                             uint64_t     n,
                             float        limit)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = gate[i];
    float g = gv / (1.0f + expf(-gv)); /* silu */
    float u = up[i];
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    out[i] = g * u;
}

__global__ void k_add_scaled_f32(float *dst, const float *src, float alpha, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fmaf(alpha, src[i], dst[i]);
}

__global__ void k_f32_to_bf16(uint16_t *dst, const float *src, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rne(src[i]);
}

__global__ void k_bf16_to_f32(float *dst, const uint16_t *src, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

__global__ void k_mla_split_kv_f32(float *latent, float *k_rot, const float *kv_a, uint32_t T)
{
    const uint32_t t = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= 576u) return;
    const float v = kv_a[static_cast<size_t>(t) * 576u + c];
    if (c < 512u) latent[static_cast<size_t>(t) * 512u + c] = v;
    else          k_rot[static_cast<size_t>(t) * 64u + (c - 512u)] = v;
}

__global__ void k_gather_rows_f32(float *dst, const float *src, const uint32_t *idx, uint32_t N, uint32_t D)
{
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= D) return;
    dst[static_cast<size_t>(row) * D + col] = src[static_cast<size_t>(idx[row]) * D + col];
}

__global__ void k_scatter_add_rows_f32(float *dst, const float *src, const uint32_t *idx, const float *wt, uint32_t N, uint32_t D)
{
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= D) return;
    const uint32_t t = idx[row];
    dst[static_cast<size_t>(t) * D + col] = fmaf(wt[row], src[static_cast<size_t>(row) * D + col],
                                                 dst[static_cast<size_t>(t) * D + col]);
}

__global__ void k_scatter_store_rows_wt_f32(float          *dst_slots,
                                            float          *dst_wt,
                                            const float    *src,
                                            const uint32_t *slot_idx,
                                            const float    *wt,
                                            uint32_t        N,
                                            uint32_t        D)
{
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= D) return;
    const uint32_t s = slot_idx[row];
    dst_slots[static_cast<size_t>(s) * D + col] = src[static_cast<size_t>(row) * D + col];
    if (col == 0u) dst_wt[s] = wt[row];
}

__global__ void k_moe_reduce8_fma_f32(float       *accum,
                                      const float *slots,
                                      const float *slot_wt,
                                      uint32_t     T,
                                      uint32_t     D)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float s = accum[static_cast<size_t>(t) * D + d];
    const float *base = slots + static_cast<size_t>(t) * 8u * D + d;
    const float *w    = slot_wt + static_cast<size_t>(t) * 8u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        s = fmaf(w[k], base[static_cast<size_t>(k) * D], s);
    }
    accum[static_cast<size_t>(t) * D + d] = s;
}

/* ---------------- 63x KDA Kernels ---------------- */

__global__ void k_kda_conv1d_silu_f32(float          *out,
                                      float          *state_3xC,
                                      float          *snap_base,
                                      size_t          snap_step_stride,
                                      const float    *in,
                                      const uint16_t *w_Cx4,
                                      uint32_t        T,
                                      uint32_t        C)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = bf16_to_f32(w_Cx4[c * 4u + 0u]);
    const float w1 = bf16_to_f32(w_Cx4[c * 4u + 1u]);
    const float w2 = bf16_to_f32(w_Cx4[c * 4u + 2u]);
    const float w3 = bf16_to_f32(w_Cx4[c * 4u + 3u]);

    float s0 = state_3xC[0u * C + c];
    float s1 = state_3xC[1u * C + c];
    float s2 = state_3xC[2u * C + c];

    for (uint32_t t = 0u; t < T; ++t) {
        const float x = in[static_cast<size_t>(t) * C + c];
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        out[static_cast<size_t>(t) * C + c] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (snap_base && (t + 1u) < T) {
            float *dst = snap_base + static_cast<size_t>(t) * snap_step_stride;
            dst[0u * C + c] = s0;
            dst[1u * C + c] = s1;
            dst[2u * C + c] = s2;
        }
    }
    state_3xC[0u * C + c] = s0;
    state_3xC[1u * C + c] = s1;
    state_3xC[2u * C + c] = s2;
}

/* 1 block = (head, v_tile of 8 values), 128 threads = 128 key channels (matches k3_kda_recurrent_kernel). */
constexpr uint32_t kKdaValueTile = 8u;

__global__ void k_kda_recurrent_f32(float       *out,
                                    float       *state,
                                    float       *snap_base,
                                    size_t       snap_step_stride,
                                    const float *q,
                                    const float *k,
                                    const float *v,
                                    const float *f_gate,
                                    const float *raw_beta,
                                    const float *A_log,
                                    const float *dt_bias,
                                    uint32_t     T,
                                    uint32_t     H,
                                    float        lower_bound)
{
    const uint32_t head       = blockIdx.x;
    const uint32_t value_base = blockIdx.y * kKdaValueTile;
    const uint32_t key        = threadIdx.x; /* 0..127 */
    __shared__ float smem[4];

    const float exp_A   = expf(A_log[head]);
    const float bias_k  = dt_bias[head * 128u + key];
    const float q_scale = rsqrtf(128.0f);

    /* Load the 8 state rows for this head/tile into registers for zero-DRAM-write inner loop! */
    float st[kKdaValueTile];
    #pragma unroll
    for (uint32_t j = 0u; j < kKdaValueTile; ++j) {
        const size_t sidx = (static_cast<size_t>(head) * 128u + (value_base + j)) * 128u + key;
        st[j] = state[sidx];
    }

    const size_t tok_stride = static_cast<size_t>(H) * 128u;
    for (uint32_t t = 0u; t < T; ++t) {
        const size_t vbase = static_cast<size_t>(t) * tok_stride + head * 128u;
        const float qr = q[vbase + key];
        const float kr = k[vbase + key];
        const float q_nsq = block_sum_128(qr * qr, smem);
        const float k_nsq = block_sum_128(kr * kr, smem);
        const float qv = qr * rsqrtf(q_nsq + 1e-6f) * q_scale;
        const float kv = kr * rsqrtf(k_nsq + 1e-6f);

        const float g_in  = f_gate[vbase + key] + bias_k;
        const float gk    = lower_bound / (1.0f + expf(-exp_A * g_in));
        const float decay = expf(gk);
        const float beta  = 1.0f / (1.0f + expf(-raw_beta[static_cast<size_t>(t) * H + head]));

        #pragma unroll
        for (uint32_t j = 0u; j < kKdaValueTile; ++j) {
            st[j] *= decay;
            const float pred  = block_sum_128(st[j] * kv, smem);
            const float delta = beta * (v[vbase + value_base + j] - pred);
            st[j] = fmaf(delta, kv, st[j]);
            const float res   = block_sum_128(st[j] * qv, smem);
            if (key == 0u) {
                out[vbase + value_base + j] = res;
            }
        }
        if (snap_base && (t + 1u) < T) {
            float *sdst = snap_base + static_cast<size_t>(t) * snap_step_stride;
            #pragma unroll
            for (uint32_t j = 0u; j < kKdaValueTile; ++j) {
                const size_t sidx = (static_cast<size_t>(head) * 128u + (value_base + j)) * 128u + key;
                sdst[sidx] = st[j];
            }
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < kKdaValueTile; ++j) {
        const size_t sidx = (static_cast<size_t>(head) * 128u + (value_base + j)) * 128u + key;
        state[sidx] = st[j];
    }
}

__global__ void k_kda_o_norm_sigmoid_f32(float          *out,
                                         const float    *in,
                                         const float    *g,
                                         const uint16_t *w,
                                         uint32_t        T,
                                         uint32_t        H,
                                         uint32_t        D,
                                         float           eps)
{
    __shared__ float smem[4];
    const uint32_t head = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    if (t >= T || head >= H) return;
    const uint32_t d    = threadIdx.x;
    const size_t   base = (static_cast<size_t>(t) * H + head) * D;
    const float    xv   = (d < D) ? in[base + d] : 0.0f;
    const float    sq   = block_sum_128(xv * xv, smem);
    if (d < D) {
        const float rstd = rsqrtf(sq / static_cast<float>(D) + eps);
        const float gv   = g[base + d];
        const float sig  = 1.0f / (1.0f + expf(-gv));
        out[base + d] = (xv * rstd * bf16_to_f32(w[d])) * sig;
    }
}

/* ---------------- 9x Absorbed MLA + CSA Kernels ---------------- */

__device__ __forceinline__ void rope_cos_sin_1d(uint32_t pos, uint32_t pair_idx, uint32_t rotary_dim, float theta,
                                                float &c_out, float &s_out)
{
    const float inv_freq = powf(theta, -static_cast<float>(2u * pair_idx) / static_cast<float>(rotary_dim));
    const float angle    = static_cast<float>(pos) * inv_freq;
    sincosf(angle, &s_out, &c_out);
}

__global__ void k_rope_interleave_1d_f32(float   *x,
                                         uint32_t T,
                                         uint32_t H,
                                         uint32_t head_dim,
                                         uint32_t rotary_dim,
                                         uint32_t pos0,
                                         float    theta)
{
    const uint32_t half_r = rotary_dim >> 1u;
    const uint32_t idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total  = T * H * half_r;
    if (idx >= total) return;

    const uint32_t p    = idx % half_r;
    const uint32_t tmp  = idx / half_r;
    const uint32_t h    = tmp % H;
    const uint32_t t    = tmp / H;
    float cs, sn;
    rope_cos_sin_1d(pos0 + t, p, rotary_dim, theta, cs, sn);

    float *base = x + (static_cast<size_t>(t) * H + h) * head_dim + 2u * p;
    const float xe = base[0];
    const float xo = base[1];
    base[0] = xe * cs - xo * sn;
    base[1] = xo * cs + xe * sn;
}

/* Each warp computes 1 (t, h, r) or 16 r's per warp? Use 1 warp per (t, h, r) -> 64*512 = 32768 warps/tok.
 * Better: grid = (512/8 = 64 blocks, H=64, T), 256 threads (8 warps), each warp does 1 r over d=0..127 (4 elems/lane)! */
__global__ void k_mla_absorb_q_f32(float          *out_q_full,
                                   const float    *q_raw,
                                   const uint16_t *w_kc,
                                   uint32_t        T,
                                   uint32_t        pos0,
                                   float           theta)
{
    const uint32_t r_block = blockIdx.x; /* 0..63 (each handles 8 r's) */
    const uint32_t h       = blockIdx.y; /* 0..63 */
    const uint32_t t       = blockIdx.z;
    if (t >= T) return;

    const uint32_t wid  = threadIdx.x >> 5u; /* 0..7 */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = r_block * 8u + wid;

    const float *qp = q_raw + (static_cast<size_t>(t) * 64u + h) * 192u;
    float acc = 0.0f;
    /* w_kc shape: [64, 128, 512] -> w_kc[(h * 128 + d) * 512 + r] */
    const uint16_t *wk_h = w_kc + static_cast<size_t>(h) * 128u * 512u + r;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t d = lane + k * 32u;
        acc = fmaf(qp[d], bf16_to_f32(wk_h[d * 512u]), acc);
    }
    acc = warp_sum32(acc);
    float *dst = out_q_full + (static_cast<size_t>(t) * 64u + h) * 576u;
    if (lane == 0u) {
        dst[r] = acc;
    }

    /* Also copy & interleaved-RoPE the 64 q_rot channels in r_block == 0, wid == 0 */
    if (r_block == 0u && wid == 0u) {
        float cs, sn;
        rope_cos_sin_1d(pos0 + t, lane, 64u, theta, cs, sn);
        const float xe = qp[128u + 2u * lane];
        const float xo = qp[128u + 2u * lane + 1u];
        dst[512u + 2u * lane]      = xe * cs - xo * sn;
        dst[512u + 2u * lane + 1u] = xo * cs + xe * sn;
    }
}

__global__ void k_mla_write_kv_cache(uint16_t    *kv_cache,
                                     const float *latent,
                                     const float *k_rot,
                                     uint32_t     T,
                                     uint32_t     pos0,
                                     float        theta)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    uint16_t *dst = kv_cache + static_cast<size_t>(pos0 + t) * 576u;
    const float *lr = latent + static_cast<size_t>(t) * 512u;
    for (uint32_t i = threadIdx.x; i < 512u; i += blockDim.x) {
        dst[i] = f32_to_bf16_rne(lr[i]);
    }
    if (threadIdx.x < 32u) {
        const uint32_t p = threadIdx.x;
        float cs, sn;
        rope_cos_sin_1d(pos0 + t, p, 64u, theta, cs, sn);
        const float *kr = k_rot + static_cast<size_t>(t) * 64u;
        const float xe = kr[2u * p];
        const float xo = kr[2u * p + 1u];
        dst[512u + 2u * p]      = f32_to_bf16_rne(xe * cs - xo * sn);
        dst[512u + 2u * p + 1u] = f32_to_bf16_rne(xo * cs + xe * sn);
    }
}

/* 1 block (128 threads) per 4-token CSA block. */
__global__ void k_csa_pool_blocks(uint16_t       *csa_k_cache,
                                  const float    *raw_wk,
                                  const float    *raw_wkg,
                                  const uint16_t *ape_4x128,
                                  const uint16_t *ln_w,
                                  const uint16_t *ln_b,
                                  uint32_t        n_blocks,
                                  uint32_t        first_block_idx,
                                  float           eps,
                                  float           theta)
{
    __shared__ float smem[4];
    __shared__ float normed[128];
    const uint32_t b = blockIdx.x;
    const uint32_t d = threadIdx.x; /* 0..127 */
    if (b >= n_blocks) return;

    float gl[4];
    float gmax = -1e30f;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        gl[j] = raw_wkg[(static_cast<size_t>(b) * 4u + j) * 128u + d] + bf16_to_f32(ape_4x128[j * 128u + d]);
        if (gl[j] > gmax) gmax = gl[j];
    }
    float e0 = expf(gl[0] - gmax), e1 = expf(gl[1] - gmax), e2 = expf(gl[2] - gmax), e3 = expf(gl[3] - gmax);
    const float inv_esum = 1.0f / (e0 + e1 + e2 + e3);
    const float pooled_f32 =
        (raw_wk[(static_cast<size_t>(b) * 4u + 0u) * 128u + d] * e0 +
         raw_wk[(static_cast<size_t>(b) * 4u + 1u) * 128u + d] * e1 +
         raw_wk[(static_cast<size_t>(b) * 4u + 2u) * 128u + d] * e2 +
         raw_wk[(static_cast<size_t>(b) * 4u + 3u) * 128u + d] * e3) * inv_esum;
    /* Match BailingCSAIndexer._pool: k_norm(pooled.to(raw.dtype)) */
    const float x = bf16_to_f32(f32_to_bf16_rne(pooled_f32));

    const float mean = block_sum_128(x, smem) * (1.0f / 128.0f);
    const float diff = x - mean;
    const float var  = block_sum_128(diff * diff, smem) * (1.0f / 128.0f);
    const float y    = diff * rsqrtf(var + eps) * bf16_to_f32(ln_w[d]) + bf16_to_f32(ln_b[d]);
    normed[d] = y;
    __syncthreads();

    uint16_t *dst = csa_k_cache + static_cast<size_t>(first_block_idx + b) * 128u;
    if (d < 32u) {
        /* Leading 64 channels use interleaved RoPE at token-0 position of the block! */
        const uint32_t pos0_blk = (first_block_idx + b) * 4u;
        float cs, sn;
        rope_cos_sin_1d(pos0_blk, d, 64u, theta, cs, sn);
        const float xe = normed[2u * d];
        const float xo = normed[2u * d + 1u];
        dst[2u * d]      = f32_to_bf16_rne(xe * cs - xo * sn);
        dst[2u * d + 1u] = f32_to_bf16_rne(xo * cs + xe * sn);
    } else if (d >= 64u) {
        dst[d] = f32_to_bf16_rne(normed[d]);
    }
}

/* Score & select top-512 complete CSA blocks per query token t (1 block of 256 threads per token).
 * For up to 1M context (256K blocks), uses single-pass streaming top-512 merge in shared memory
 * (deterministic ascending block tie-break). */
__global__ void k_csa_select_blocks(int32_t        *out_blocks,
                                    uint32_t       *out_counts,
                                    const float    *q_idx,
                                    const float    *weights,
                                    const uint16_t *csa_k_cache,
                                    uint32_t        T,
                                    uint32_t        pos0)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t pos            = pos0 + t;
    const uint32_t total_visible  = pos + 1u;
    const uint32_t complete_blks  = total_visible / LING33_CSA_COMPRESS_RATIO;

    if (total_visible < LING33_CSA_MIN_SPARSE_TOKENS || complete_blks <= LING33_CSA_TOPK_BLOCKS) {
        if (threadIdx.x == 0u) out_counts[t] = 0u;
        return;
    }

    /* Shared Q[32][128] + W[32] for this token */
    __shared__ float sQ[32][128];
    __shared__ float sW[32];
    /* Candidate scores + indices for iterative top-512 reduction (tile of 512 kept + 256 incoming). */
    __shared__ float   best_sc[512];
    __shared__ int32_t best_id[512];
    __shared__ float   cand_sc[256];

    const float *qt = q_idx + static_cast<size_t>(t) * 32u * 128u;
    for (uint32_t i = threadIdx.x; i < 32u * 128u; i += blockDim.x) {
        sQ[i >> 7u][i & 127u] = qt[i];
    }
    if (threadIdx.x < 32u) sW[threadIdx.x] = weights[static_cast<size_t>(t) * 32u + threadIdx.x];
    for (uint32_t i = threadIdx.x; i < 512u; i += blockDim.x) {
        best_sc[i] = -1e38f;
        best_id[i] = -1;
    }
    __syncthreads();

    /* Process complete blocks in waves of 256 (1 thread computes full 32-head score for 1 block). */
    for (uint32_t b0 = 0u; b0 < complete_blks; b0 += 256u) {
        const uint32_t b = b0 + threadIdx.x;
        float sc = -1e38f;
        if (b < complete_blks) {
            const uint16_t *kb = csa_k_cache + static_cast<size_t>(b) * 128u;
            float kv[128];
            #pragma unroll 4
            for (uint32_t d = 0u; d < 128u; ++d) kv[d] = bf16_to_f32(kb[d]);
            sc = 0.0f;
            for (uint32_t h = 0u; h < 32u; ++h) {
                float dot = 0.0f;
                #pragma unroll 4
                for (uint32_t d = 0u; d < 128u; ++d) dot = fmaf(sQ[h][d], kv[d], dot);
                if (dot > 0.0f) sc = fmaf(dot, sW[h], sc);
            }
        }
        cand_sc[threadIdx.x] = sc;
        __syncthreads();

        /* Thread 0 inserts qualifying candidates into min-heap of size 512 (fast: avg <20 swaps/wave). */
        if (threadIdx.x == 0u) {
            const uint32_t n_in = (complete_blks - b0 < 256u) ? (complete_blks - b0) : 256u;
            for (uint32_t j = 0u; j < n_in; ++j) {
                const float csc = cand_sc[j];
                const int32_t cid = static_cast<int32_t>(b0 + j);
                /* Root (index 0) holds current minimum of the 512-element min-heap. */
                if (csc > best_sc[0] || (csc == best_sc[0] && (best_id[0] < 0 || cid < best_id[0]))) {
                    best_sc[0] = csc;
                    best_id[0] = cid;
                    uint32_t cur = 0u;
                    while (true) {
                        uint32_t l = 2u * cur + 1u;
                        uint32_t r = l + 1u;
                        uint32_t sm = cur;
                        if (l < 512u && (best_sc[l] < best_sc[sm] ||
                                         (best_sc[l] == best_sc[sm] && best_id[l] > best_id[sm]))) {
                            sm = l;
                        }
                        if (r < 512u && (best_sc[r] < best_sc[sm] ||
                                         (best_sc[r] == best_sc[sm] && best_id[r] > best_id[sm]))) {
                            sm = r;
                        }
                        if (sm == cur) break;
                        float ts = best_sc[cur]; best_sc[cur] = best_sc[sm]; best_sc[sm] = ts;
                        int32_t ti = best_id[cur]; best_id[cur] = best_id[sm]; best_id[sm] = ti;
                        cur = sm;
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Sort the 512 selected block IDs ascending for coalesced sequential KV reads & bit-determinism. */
    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t idx = threadIdx.x; idx < 512u; idx += blockDim.x) {
                const uint32_t ixj = idx ^ j;
                if (ixj > idx) {
                    const bool asc = ((idx & k) == 0u);
                    const int32_t a = best_id[idx];
                    const int32_t b = best_id[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        best_id[idx] = b;
                        best_id[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    int32_t *dst = out_blocks + static_cast<size_t>(t) * 512u;
    for (uint32_t i = threadIdx.x; i < 512u; i += blockDim.x) dst[i] = best_id[i];
    if (threadIdx.x == 0u) out_counts[t] = 512u;
}

/* Transpose query [32, 128] -> [128, 32] so adjacent lanes read adjacent heads (coalesced). */
__global__ void k_csa_transpose_query(float *out, const float *q)
{
    __shared__ float tile[32][33];
    const unsigned x = threadIdx.x & 31u, y = threadIdx.x >> 5u, d = blockIdx.x * 32u;
    #pragma unroll
    for (unsigned j = 0u; j < 32u; j += 8u) {
        tile[y + j][x] = q[(y + j) * 128u + d + x];
    }
    __syncthreads();
    #pragma unroll
    for (unsigned j = 0u; j < 32u; j += 8u) {
        out[(d + y + j) * 32u + x] = tile[x][y + j];
    }
}

/* Parallel wave-per-block CSA scorer (preserves exact FMA & head order). */
template<bool Transposed>
__global__ void k_csa_score_blocks_wave(float          *scores,
                                        int32_t        *ids,
                                        const float    *q_32x128,
                                        const float    *w_32,
                                        const uint16_t *csa_k_cache,
                                        uint32_t        complete_blks)
{
    const uint32_t h = threadIdx.x & 31u;
    const uint32_t b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    if (b >= complete_blks) return;
    const uint16_t *kb = csa_k_cache + static_cast<size_t>(b) * 128u;
    const float    *qh = q_32x128 + (Transposed ? h : static_cast<size_t>(h) * 128u);
    float dot = 0.0f;
    #pragma unroll 8
    for (uint32_t d = 0u; d < 128u; ++d) {
        dot = fmaf(qh[Transposed ? d * 32u : d], bf16_to_f32(kb[d]), dot);
    }
    float s = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float tv = __shfl(dot, static_cast<int>(i), 32);
        if (tv > 0.0f) s = fmaf(tv, w_32[i], s);
    }
    if (h == 0u) {
        if (s == 0.0f) s = 0.0f;
        scores[b] = s;
        ids[b]    = static_cast<int32_t>(b);
    }
}

__global__ void k_csa_sort_top512_asc(int32_t *out_512, const int32_t *sorted_ids, uint32_t *out_count)
{
    __shared__ int32_t a[512];
    const uint32_t i = threadIdx.x;
    a[i] = sorted_ids[i];
    __syncthreads();
    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t other = i ^ j;
            if (other > i && (((i & k) == 0u) ? (a[i] > a[other]) : (a[i] < a[other]))) {
                const int32_t tmp = a[i];
                a[i] = a[other];
                a[other] = tmp;
            }
            __syncthreads();
        }
    }
    out_512[i] = a[i];
    if (i == 0u) *out_count = 512u;
}

__global__ void k_csa_zero_count(uint32_t *out_count)
{
    *out_count = 0u;
}

/* 1 block (256 threads = 8 warps) per (head, token): exact online softmax over absorbed MLA KV. */
__global__ void k_mla_attend_f32(float          *out_ctx,
                                 const float    *q_full,
                                 const uint16_t *kv_cache,
                                 const int32_t  *top_blocks,
                                 const uint32_t *top_counts,
                                 uint32_t        T,
                                 uint32_t        pos0,
                                 float           scale)
{
    const uint32_t h = blockIdx.x; /* 0..63 */
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    __shared__ float sQ[576];
    __shared__ float sRed[32];

    const float *qh = q_full + (static_cast<size_t>(t) * 64u + h) * 576u;
    for (uint32_t i = threadIdx.x; i < 576u; i += blockDim.x) sQ[i] = qh[i];
    __syncthreads();

    const uint32_t pos           = pos0 + t;
    const uint32_t total_vis     = pos + 1u;
    const uint32_t n_sel_blocks  = top_counts ? top_counts[t] : 0u;
    const uint32_t complete_blks = total_vis / LING33_CSA_COMPRESS_RATIO;
    const uint32_t tail_start    = complete_blks * LING33_CSA_COMPRESS_RATIO;
    const uint32_t n_keys        = (n_sel_blocks == 0u)
                                   ? total_vis
                                   : (n_sel_blocks * LING33_CSA_COMPRESS_RATIO + (total_vis - tail_start));
    const int32_t *blks          = top_blocks ? (top_blocks + static_cast<size_t>(t) * 512u) : nullptr;

    /* Each thread accumulates 2 latent dims: d0 = threadIdx.x, d1 = threadIdx.x + 256. */
    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + 256u;
    float acc0 = 0.0f, acc1 = 0.0f;
    float max_l = -1e38f;
    float sum_e = 0.0f;

    /* Group each 4-key block into 3 block syncs (preserving exact per-logit reduction tree
     * and sequential online-softmax order). Any trailing 0..3 keys run cleanly below. */
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t wid   = threadIdx.x >> 5u;
    const uint32_t full4 = n_keys & ~3u;
    for (uint32_t base = 0u; base < full4; base += 4u) {
        const uint32_t start = (n_sel_blocks == 0u)
                             ? base
                             : (static_cast<uint32_t>(blks[base >> 2u]) * LING33_CSA_COMPRESS_RATIO);
        float values0[4], values1[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint16_t *krow = kv_cache + static_cast<size_t>(start + j) * 576u;
            const float v0 = bf16_to_f32(krow[d0]);
            const float v1 = bf16_to_f32(krow[d1]);
            values0[j] = v0;
            values1[j] = v1;
            float partial = sQ[d0] * v0 + sQ[d1] * v1;
            if (threadIdx.x < 64u) {
                partial = fmaf(sQ[512u + threadIdx.x], bf16_to_f32(krow[512u + threadIdx.x]), partial);
            }
            const float part = warp_sum32(partial);
            if (lane == 0u) sRed[j * 8u + wid] = part;
        }
        __syncthreads();
        if (wid == 0u) {
            float total = sRed[lane];
            total += __shfl_xor(total, 4, 32);
            total += __shfl_xor(total, 2, 32);
            total += __shfl_xor(total, 1, 32);
            if ((lane & 7u) == 0u) sRed[lane] = total;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float logit = sRed[j * 8u] * scale;
            const float v0 = values0[j];
            const float v1 = values1[j];
            if (logit > max_l) {
                const float corr = expf(max_l - logit);
                acc0  *= corr;
                acc1  *= corr;
                sum_e  = sum_e * corr + 1.0f;
                max_l  = logit;
                acc0  += v0;
                acc1  += v1;
            } else {
                const float w = expf(logit - max_l);
                sum_e += w;
                acc0   = fmaf(w, v0, acc0);
                acc1   = fmaf(w, v1, acc1);
            }
        }
        __syncthreads();
    }

    for (uint32_t ki = full4; ki < n_keys; ++ki) {
        const uint32_t tok_pos = (n_sel_blocks == 0u) ? ki : (tail_start + (ki - full4));
        const uint16_t *krow = kv_cache + static_cast<size_t>(tok_pos) * 576u;
        const float v0 = bf16_to_f32(krow[d0]);
        const float v1 = bf16_to_f32(krow[d1]);
        float partial = sQ[d0] * v0 + sQ[d1] * v1;
        if (threadIdx.x < 64u) {
            partial = fmaf(sQ[512u + threadIdx.x], bf16_to_f32(krow[512u + threadIdx.x]), partial);
        }
        const float logit = block_sum_256(partial, sRed) * scale;

        if (logit > max_l) {
            const float corr = expf(max_l - logit);
            acc0  *= corr;
            acc1  *= corr;
            sum_e  = sum_e * corr + 1.0f;
            max_l  = logit;
            acc0  += v0;
            acc1  += v1;
        } else {
            const float w = expf(logit - max_l);
            sum_e += w;
            acc0   = fmaf(w, v0, acc0);
            acc1   = fmaf(w, v1, acc1);
        }
    }

    const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    float *dst = out_ctx + (static_cast<size_t>(t) * 64u + h) * 512u;
    dst[d0] = acc0 * inv_s;
    dst[d1] = acc1 * inv_s;
}

/* Project context [T, 64, 512] x w_vc [64, 512, 128] and multiply by head-wise sigmoid(g_raw[t, h]).
 * Grid: (128/8 = 16 blocks, H=64, T), 256 threads (8 warps, 1 warp per output dim d). */
__global__ void k_mla_project_v_gate_f32(float          *out,
                                         const float    *ctx,
                                         const uint16_t *w_vc,
                                         const float    *g_raw,
                                         uint32_t        T)
{
    const uint32_t d_blk = blockIdx.x; /* 0..15 */
    const uint32_t h     = blockIdx.y; /* 0..63 */
    const uint32_t t     = blockIdx.z;
    if (t >= T) return;

    const uint32_t wid  = threadIdx.x >> 5u; /* 0..7 */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d    = d_blk * 8u + wid;

    const float    *ch   = ctx + (static_cast<size_t>(t) * 64u + h) * 512u;
    const uint16_t *wv_h = w_vc + static_cast<size_t>(h) * 512u * 128u + d;

    float acc = 0.0f;
    #pragma unroll 4
    for (uint32_t r = lane; r < 512u; r += 32u) {
        acc = fmaf(ch[r], bf16_to_f32(wv_h[r * 128u]), acc);
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        const float gate = 1.0f / (1.0f + expf(-g_raw[static_cast<size_t>(t) * 64u + h]));
        out[(static_cast<size_t>(t) * 64u + h) * 128u + d] = acc * gate;
    }
}

/* ---------------- Group-Limited Top-8 MoE Router ---------------- */

__global__ void k_moe_route_f32(uint32_t    *out_idx,
                                float       *out_wt,
                                const float *logits,
                                const float *expert_bias,
                                uint32_t     T,
                                float        routed_scaling)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float scores[512];
    __shared__ float biased[512];
    __shared__ float grp_sc[8];
    __shared__ uint8_t grp_ok[8];

    const float *lr = logits + static_cast<size_t>(t) * 512u;
    for (uint32_t e = threadIdx.x; e < 512u; e += blockDim.x) {
        const float s = 1.0f / (1.0f + expf(-lr[e]));
        scores[e] = s;
        biased[e] = s + expert_bias[e];
    }
    __syncthreads();

    /* Threads 0..7 compute each group's top-2 sum over its 64 experts. */
    if (threadIdx.x < 8u) {
        const uint32_t g = threadIdx.x;
        float m0 = -1e38f, m1 = -1e38f;
        const uint32_t base = g * 64u;
        for (uint32_t j = 0u; j < 64u; ++j) {
            const float v = biased[base + j];
            if (v > m0) { m1 = m0; m0 = v; }
            else if (v > m1) { m1 = v; }
        }
        grp_sc[g] = m0 + m1;
        grp_ok[g] = 0u;
    }
    __syncthreads();

    /* Thread 0 picks top-4 groups and top-8 experts from those 4 groups (256 candidates). */
    if (threadIdx.x == 0u) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            float best = -1e38f;
            int best_g = -1;
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (!grp_ok[g] && grp_sc[g] > best) {
                    best = grp_sc[g];
                    best_g = static_cast<int>(g);
                }
            }
            if (best_g >= 0) grp_ok[best_g] = 1u;
        }

        uint32_t chosen[8];
        float    chosen_b[8];
        for (uint32_t k = 0u; k < 8u; ++k) { chosen[k] = 0u; chosen_b[k] = -1e38f; }

        for (uint32_t g = 0u; g < 8u; ++g) {
            if (!grp_ok[g]) continue;
            const uint32_t base = g * 64u;
            for (uint32_t j = 0u; j < 64u; ++j) {
                const uint32_t e = base + j;
                const float    v = biased[e];
                if (v > chosen_b[7]) {
                    uint32_t pos = 7u;
                    while (pos > 0u && v > chosen_b[pos - 1u]) {
                        chosen_b[pos] = chosen_b[pos - 1u];
                        chosen[pos]   = chosen[pos - 1u];
                        --pos;
                    }
                    chosen_b[pos] = v;
                    chosen[pos]   = e;
                }
            }
        }

        float wsum = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) wsum += scores[chosen[k]];
        const float inv = routed_scaling / (wsum + 1e-20f);
        uint32_t *id_dst = out_idx + static_cast<size_t>(t) * 8u;
        float    *wt_dst = out_wt  + static_cast<size_t>(t) * 8u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            id_dst[k] = chosen[k];
            wt_dst[k] = scores[chosen[k]] * inv;
        }
    }
}

} /* namespace */

/* ---------------- Public C API ---------------- */

extern "C" {

bool ling33_rocm_fp8_matmul_f32(float         *out_TxR,
                                const uint8_t *w_fp8_e4m3,
                                const float   *scale_f32,
                                const float   *in_TxC,
                                uint32_t       T,
                                uint32_t       rows,
                                uint32_t       cols,
                                void          *stream)
{
    if (!out_TxR || !w_fp8_e4m3 || !scale_f32 || !in_TxC || !T || !rows || !cols) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 2u && T <= 8u && (cols & 15u) == 0u) {
        const uint32_t grid = (rows + 7u) / 8u;
        switch (T) {
            case 2u: k_fp8_gemv_mt_f32<2u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, rows, cols); break;
            case 3u: k_fp8_gemv_mt_f32<3u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, rows, cols); break;
            case 4u: k_fp8_gemv_mt_f32<4u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, rows, cols); break;
            case 5u: k_fp8_gemv_mt_f32<5u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, rows, cols); break;
            case 6u: k_fp8_gemv_mt_f32<6u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, rows, cols); break;
            case 7u: k_fp8_gemv_mt_f32<7u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, rows, cols); break;
            default: k_fp8_gemv_mt_f32<8u><<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, rows, cols); break;
        }
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 9u && (cols % 32u) == 0u && device_has_gfx11_wmma()) {
        dim3 grid((rows + 127u) / 128u, (T + 127u) / 128u, 1u);
        k_fp8_wmma_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * ((rows + 1u) >> 1u);
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_fp8_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_fp8_e4m3, scale_f32, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_bf16_matmul_f32(float          *out_TxR,
                                 const uint16_t *w_bf16,
                                 const float    *in_TxC,
                                 uint32_t        T,
                                 uint32_t        rows,
                                 uint32_t        cols,
                                 void           *stream)
{
    if (!out_TxR || !w_bf16 || !in_TxC || !T || !rows || !cols) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 2u && T <= 8u && (cols & 7u) == 0u) {
        const uint32_t grid = (rows + 7u) / 8u;
        switch (T) {
            case 2u: k_bf16_gemv_mt_f32<2u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, rows, cols); break;
            case 3u: k_bf16_gemv_mt_f32<3u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, rows, cols); break;
            case 4u: k_bf16_gemv_mt_f32<4u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, rows, cols); break;
            case 5u: k_bf16_gemv_mt_f32<5u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, rows, cols); break;
            case 6u: k_bf16_gemv_mt_f32<6u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, rows, cols); break;
            case 7u: k_bf16_gemv_mt_f32<7u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, rows, cols); break;
            default: k_bf16_gemv_mt_f32<8u><<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, rows, cols); break;
        }
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 9u && (cols % 32u) == 0u && device_has_gfx11_wmma()) {
        dim3 grid((rows + 127u) / 128u, (T + 127u) / 128u, 1u);
        k_bf16_wmma_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * rows;
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_bf16_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_bf16, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_mxfp4_matmul_f32(float         *out_TxR,
                                  const uint8_t *w_mxfp4,
                                  const float   *in_TxC,
                                  uint32_t       T,
                                  uint32_t       rows,
                                  uint32_t       cols,
                                  void          *stream)
{
    if (!out_TxR || !w_mxfp4 || !in_TxC || !T || !rows || !cols || (cols & 31u) != 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 2u && T <= 8u) {
        const uint32_t grid = (rows + 7u) / 8u;
        switch (T) {
            case 2u: k_mxfp4_gemv_mt_f32<2u><<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, rows, cols); break;
            case 3u: k_mxfp4_gemv_mt_f32<3u><<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, rows, cols); break;
            case 4u: k_mxfp4_gemv_mt_f32<4u><<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, rows, cols); break;
            case 5u: k_mxfp4_gemv_mt_f32<5u><<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, rows, cols); break;
            case 6u: k_mxfp4_gemv_mt_f32<6u><<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, rows, cols); break;
            case 7u: k_mxfp4_gemv_mt_f32<7u><<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, rows, cols); break;
            default: k_mxfp4_gemv_mt_f32<8u><<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, rows, cols); break;
        }
        return hipGetLastError() == hipSuccess;
    }
    if (T >= 9u && device_has_gfx11_wmma()) {
        dim3 grid((rows + 127u) / 128u, (T + 127u) / 128u, 1u);
        k_mxfp4_wmma_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, T, rows, cols);
        return hipGetLastError() == hipSuccess;
    }
    const uint64_t total_warps = static_cast<uint64_t>(T) * rows;
    const uint32_t grid = static_cast<uint32_t>((total_warps + 7u) / 8u);
    k_mxfp4_gemv_f32<<<grid, 256u, 0u, s>>>(out_TxR, w_mxfp4, in_TxC, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_rmsnorm_f32(float          *out_TxD,
                             const float    *in_TxD,
                             const uint16_t *weight_bf16,
                             uint32_t        T,
                             uint32_t        D,
                             float           eps,
                             void           *stream)
{
    if (!out_TxD || !in_TxD || !weight_bf16 || !T || !D) return false;
    k_rmsnorm_f32<<<T, 256u, 0u, static_cast<hipStream_t>(stream)>>>(out_TxD, in_TxD, weight_bf16, T, D, eps);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_layernorm_f32(float          *out_TxD,
                               const float    *in_TxD,
                               const uint16_t *weight_bf16,
                               const uint16_t *bias_bf16,
                               uint32_t        T,
                               uint32_t        D,
                               float           eps,
                               void           *stream)
{
    if (!out_TxD || !in_TxD || !T || !D) return false;
    k_layernorm_f32<<<T, 256u, 0u, static_cast<hipStream_t>(stream)>>>(out_TxD, in_TxD, weight_bf16, bias_bf16, T, D, eps);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_swiglu_f32(float       *out_TxI,
                            const float *gate_TxI,
                            const float *up_TxI,
                            uint32_t     T,
                            uint32_t     I,
                            float        limit,
                            void        *stream)
{
    if (!out_TxI || !gate_TxI || !up_TxI || !T || !I) return false;
    const uint64_t n = static_cast<uint64_t>(T) * I;
    const uint32_t grid = static_cast<uint32_t>((n + 255u) / 256u);
    k_swiglu_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(out_TxI, gate_TxI, up_TxI, n, limit);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_add_scaled_f32(float *dst, const float *src, float alpha, uint64_t n, void *stream)
{
    if (!dst || !src || !n) return false;
    const uint32_t grid = static_cast<uint32_t>((n + 255u) / 256u);
    k_add_scaled_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(dst, src, alpha, n);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_f32_to_bf16(uint16_t *dst_bf16, const float *src_f32, uint64_t n, void *stream)
{
    if (!dst_bf16 || !src_f32 || !n) return false;
    const uint32_t grid = static_cast<uint32_t>((n + 255u) / 256u);
    k_f32_to_bf16<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(dst_bf16, src_f32, n);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_bf16_to_f32(float *dst_f32, const uint16_t *src_bf16, uint64_t n, void *stream)
{
    if (!dst_f32 || !src_bf16 || !n) return false;
    const uint32_t grid = static_cast<uint32_t>((n + 255u) / 256u);
    k_bf16_to_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(dst_f32, src_bf16, n);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_mla_split_kv_f32(float       *latent_Tx512,
                                  float       *k_rot_Tx64,
                                  const float *kv_a_Tx576,
                                  uint32_t     T,
                                  void        *stream)
{
    if (!latent_Tx512 || !k_rot_Tx64 || !kv_a_Tx576 || !T) return false;
    dim3 grid((576u + 255u) / 256u, T, 1u);
    k_mla_split_kv_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(latent_Tx512, k_rot_Tx64, kv_a_Tx576, T);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_gather_rows_f32(float          *dst_NxD,
                                 const float    *src_TxD,
                                 const uint32_t *tok_idx_N,
                                 uint32_t        N,
                                 uint32_t        D,
                                 void           *stream)
{
    if (!dst_NxD || !src_TxD || !tok_idx_N || !N || !D) return false;
    dim3 grid((D + 255u) / 256u, N, 1u);
    k_gather_rows_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(dst_NxD, src_TxD, tok_idx_N, N, D);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_scatter_add_rows_f32(float          *dst_TxD,
                                      const float    *src_NxD,
                                      const uint32_t *tok_idx_N,
                                      const float    *wt_N,
                                      uint32_t        N,
                                      uint32_t        D,
                                      void           *stream)
{
    if (!dst_TxD || !src_NxD || !tok_idx_N || !wt_N || !N || !D) return false;
    dim3 grid((D + 255u) / 256u, N, 1u);
    k_scatter_add_rows_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(dst_TxD, src_NxD, tok_idx_N, wt_N, N, D);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_scatter_store_rows_wt_f32(float          *dst_slots_SxD,
                                           float          *dst_wt_S,
                                           const float    *src_NxD,
                                           const uint32_t *slot_idx_N,
                                           const float    *wt_N,
                                           uint32_t        N,
                                           uint32_t        D,
                                           void           *stream)
{
    if (!dst_slots_SxD || !dst_wt_S || !src_NxD || !slot_idx_N || !wt_N || !N || !D) return false;
    dim3 grid((D + 255u) / 256u, N, 1u);
    k_scatter_store_rows_wt_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        dst_slots_SxD, dst_wt_S, src_NxD, slot_idx_N, wt_N, N, D);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_moe_reduce8_fma_f32(float       *accum_TxD,
                                     const float *slots_Tx8xD,
                                     const float *slot_wt_Tx8,
                                     uint32_t     T,
                                     uint32_t     D,
                                     void        *stream)
{
    if (!accum_TxD || !slots_Tx8xD || !slot_wt_Tx8 || !T || !D) return false;
    dim3 grid((D + 255u) / 256u, T, 1u);
    k_moe_reduce8_fma_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        accum_TxD, slots_Tx8xD, slot_wt_Tx8, T, D);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_kda_conv1d_silu_f32(float          *out_TxC,
                                     float          *conv_state_3xC,
                                     const float    *in_TxC,
                                     const uint16_t *weight_Cx4_bf16,
                                     uint32_t        T,
                                     uint32_t        C,
                                     void           *stream)
{
    return ling33_rocm_kda_conv1d_silu_snaps_f32(out_TxC, conv_state_3xC, nullptr, 0u,
                                                 in_TxC, weight_Cx4_bf16, T, C, stream);
}

bool ling33_rocm_kda_conv1d_silu_snaps_f32(float          *out_TxC,
                                           float          *conv_state_3xC,
                                           float          *snap_base,
                                           size_t          snap_step_stride_floats,
                                           const float    *in_TxC,
                                           const uint16_t *weight_Cx4_bf16,
                                           uint32_t        T,
                                           uint32_t        C,
                                           void           *stream)
{
    if (!out_TxC || !conv_state_3xC || !in_TxC || !weight_Cx4_bf16 || !T || !C) return false;
    const uint32_t grid = (C + 255u) / 256u;
    k_kda_conv1d_silu_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_TxC, conv_state_3xC, snap_base, snap_step_stride_floats, in_TxC, weight_Cx4_bf16, T, C);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_kda_recurrent_f32(float       *out_TxHxD,
                                   float       *state_HxDxD,
                                   const float *q_TxHxD,
                                   const float *k_TxHxD,
                                   const float *v_TxHxD,
                                   const float *f_TxHxD,
                                   const float *raw_beta_TxH,
                                   const float *A_log_H,
                                   const float *dt_bias_HxD,
                                   uint32_t     T,
                                   uint32_t     H,
                                   uint32_t     D,
                                   float        lower_bound,
                                   void        *stream)
{
    return ling33_rocm_kda_recurrent_snaps_f32(out_TxHxD, state_HxDxD, nullptr, 0u,
                                               q_TxHxD, k_TxHxD, v_TxHxD, f_TxHxD,
                                               raw_beta_TxH, A_log_H, dt_bias_HxD,
                                               T, H, D, lower_bound, stream);
}

bool ling33_rocm_kda_recurrent_snaps_f32(float       *out_TxHxD,
                                         float       *state_HxDxD,
                                         float       *snap_base,
                                         size_t       snap_step_stride_floats,
                                         const float *q_TxHxD,
                                         const float *k_TxHxD,
                                         const float *v_TxHxD,
                                         const float *f_TxHxD,
                                         const float *raw_beta_TxH,
                                         const float *A_log_H,
                                         const float *dt_bias_HxD,
                                         uint32_t     T,
                                         uint32_t     H,
                                         uint32_t     D,
                                         float        lower_bound,
                                         void        *stream)
{
    if (!out_TxHxD || !state_HxDxD || !q_TxHxD || !k_TxHxD || !v_TxHxD || !f_TxHxD ||
        !raw_beta_TxH || !A_log_H || !dt_bias_HxD || !T || !H || D != 128u || lower_bound >= 0.0f) {
        return false;
    }
    dim3 grid(H, 128u / kKdaValueTile, 1u);
    k_kda_recurrent_f32<<<grid, 128u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_TxHxD, state_HxDxD, snap_base, snap_step_stride_floats,
        q_TxHxD, k_TxHxD, v_TxHxD, f_TxHxD, raw_beta_TxH, A_log_H, dt_bias_HxD,
        T, H, lower_bound);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_kda_o_norm_sigmoid_f32(float          *out_TxHxD,
                                        const float    *in_TxHxD,
                                        const float    *g_TxHxD,
                                        const uint16_t *weight_D_bf16,
                                        uint32_t        T,
                                        uint32_t        H,
                                        uint32_t        D,
                                        float           eps,
                                        void           *stream)
{
    if (!out_TxHxD || !in_TxHxD || !g_TxHxD || !weight_D_bf16 || !T || !H || D == 0u || D > 128u) {
        return false;
    }
    dim3 grid(H, T, 1u);
    k_kda_o_norm_sigmoid_f32<<<grid, 128u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_TxHxD, in_TxHxD, g_TxHxD, weight_D_bf16, T, H, D, eps);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_rope_interleave_1d_f32(float   *inout_TxHxD,
                                        uint32_t T,
                                        uint32_t H,
                                        uint32_t head_dim,
                                        uint32_t rotary_dim,
                                        uint32_t pos0,
                                        float    theta,
                                        void    *stream)
{
    if (!inout_TxHxD || !T || !H || !rotary_dim || (rotary_dim & 1u) != 0u || rotary_dim > head_dim) {
        return false;
    }
    const uint32_t total = T * H * (rotary_dim >> 1u);
    const uint32_t grid  = (total + 255u) / 256u;
    k_rope_interleave_1d_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        inout_TxHxD, T, H, head_dim, rotary_dim, pos0, theta);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_mla_absorb_q_f32(float          *out_q_TxHx576,
                                  const float    *q_raw_TxHx192,
                                  const uint16_t *w_kc_Hx128x512_bf16,
                                  uint32_t        T,
                                  uint32_t        pos0,
                                  float           theta,
                                  void           *stream)
{
    if (!out_q_TxHx576 || !q_raw_TxHx192 || !w_kc_Hx128x512_bf16 || !T) return false;
    dim3 grid(64u, 64u, T);
    k_mla_absorb_q_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_q_TxHx576, q_raw_TxHx192, w_kc_Hx128x512_bf16, T, pos0, theta);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_mla_write_kv_cache(uint16_t    *kv_cache_bf16,
                                    const float *latent_Tx512,
                                    const float *k_rot_Tx64,
                                    uint32_t     T,
                                    uint32_t     pos0,
                                    float        theta,
                                    void        *stream)
{
    if (!kv_cache_bf16 || !latent_Tx512 || !k_rot_Tx64 || !T) return false;
    k_mla_write_kv_cache<<<T, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        kv_cache_bf16, latent_Tx512, k_rot_Tx64, T, pos0, theta);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_csa_pool_blocks(uint16_t       *csa_k_cache_bf16,
                                 const float    *raw_wk_4Bx128,
                                 const float    *raw_wkg_4Bx128,
                                 const uint16_t *wk_gate_ape_4x128_bf16,
                                 const uint16_t *k_norm_w_128_bf16,
                                 const uint16_t *k_norm_b_128_bf16,
                                 uint32_t        n_blocks,
                                 uint32_t        first_block_idx,
                                 float           eps,
                                 float           theta,
                                 void           *stream)
{
    if (!csa_k_cache_bf16 || !raw_wk_4Bx128 || !raw_wkg_4Bx128 || !wk_gate_ape_4x128_bf16 ||
        !k_norm_w_128_bf16 || !k_norm_b_128_bf16 || !n_blocks) {
        return false;
    }
    k_csa_pool_blocks<<<n_blocks, 128u, 0u, static_cast<hipStream_t>(stream)>>>(
        csa_k_cache_bf16, raw_wk_4Bx128, raw_wkg_4Bx128, wk_gate_ape_4x128_bf16,
        k_norm_w_128_bf16, k_norm_b_128_bf16, n_blocks, first_block_idx, eps, theta);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_csa_select_blocks(int32_t        *out_top_blocks_Tx512,
                                   uint32_t       *out_top_counts_T,
                                   const float    *q_idx_Tx32x128,
                                   const float    *weights_Tx32,
                                   const uint16_t *csa_k_cache_bf16,
                                   uint32_t        T,
                                   uint32_t        pos0,
                                   void           *stream)
{
    if (!out_top_blocks_Tx512 || !out_top_counts_T || !q_idx_Tx32x128 || !weights_Tx32 ||
        !csa_k_cache_bf16 || !T) {
        return false;
    }
    k_csa_select_blocks<<<T, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_top_blocks_Tx512, out_top_counts_T, q_idx_Tx32x128, weights_Tx32,
        csa_k_cache_bf16, T, pos0);
    return hipGetLastError() == hipSuccess;
}

static inline size_t csa_align256(size_t x) { return (x + 255u) & ~static_cast<size_t>(255u); }

size_t ling33_rocm_csa_fast_scratch_bytes(uint32_t max_blocks)
{
    if (max_blocks <= LING33_CSA_TOPK_BLOCKS) return 0u;
    size_t sort_tmp = 0u;
    if (rocprim::radix_sort_pairs_desc(nullptr, sort_tmp,
                                       static_cast<float *>(nullptr), static_cast<float *>(nullptr),
                                       static_cast<int32_t *>(nullptr), static_cast<int32_t *>(nullptr),
                                       max_blocks, 0u, static_cast<unsigned int>(sizeof(float) * 8u),
                                       static_cast<hipStream_t>(nullptr)) != hipSuccess) {
        return 0u;
    }
    size_t off = 0u;
    off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(float));   /* vals */
    off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(float));   /* sorted_vals */
    off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(int32_t)); /* ids */
    off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(int32_t)); /* sorted_ids */
    off = csa_align256(off + sort_tmp);
    return off;
}

bool ling33_rocm_csa_select_blocks_fast(int32_t        *out_top_blocks_Tx512,
                                        uint32_t       *out_top_counts_T,
                                        const float    *q_idx_Tx32x128,
                                        const float    *weights_Tx32,
                                        const uint16_t *csa_k_cache_bf16,
                                        uint32_t        T,
                                        uint32_t        pos0,
                                        void           *scratch_dev,
                                        size_t          scratch_bytes,
                                        uint32_t        max_blocks,
                                        void           *stream)
{
    if (!out_top_blocks_Tx512 || !out_top_counts_T || !q_idx_Tx32x128 || !weights_Tx32 ||
        !csa_k_cache_bf16 || !T) {
        return false;
    }
    const uint32_t last_complete = (pos0 + T) / LING33_CSA_COMPRESS_RATIO;
    /* The scorer and sort reuse the same one-row scratch in stream order.
     * Keep very large (T > 1024) or mostly dense prefill (< 8192 visible tokens) on the heap path. */
    if (T > 1024u || (T > 8u && static_cast<uint64_t>(pos0) + T < 8192ull) ||
        !scratch_dev || max_blocks <= LING33_CSA_TOPK_BLOCKS || last_complete > max_blocks) {
        return ling33_rocm_csa_select_blocks(out_top_blocks_Tx512, out_top_counts_T,
                                             q_idx_Tx32x128, weights_Tx32, csa_k_cache_bf16,
                                             T, pos0, stream);
    }

    uint8_t *base = static_cast<uint8_t *>(scratch_dev);
    size_t off = 0u;
    float   *vals        = reinterpret_cast<float *>(base + off);   off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(float));
    float   *sorted_vals = reinterpret_cast<float *>(base + off);   off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(float));
    int32_t *ids         = reinterpret_cast<int32_t *>(base + off); off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(int32_t));
    int32_t *sorted_ids  = reinterpret_cast<int32_t *>(base + off); off = csa_align256(off + static_cast<size_t>(max_blocks) * sizeof(int32_t));
    /* Partial radix sort storage is insufficient even if the four arrays fit. */
    const size_t required = ling33_rocm_csa_fast_scratch_bytes(max_blocks);
    if (!required || scratch_bytes < required || off >= scratch_bytes) {
        return ling33_rocm_csa_select_blocks(out_top_blocks_Tx512, out_top_counts_T,
                                             q_idx_Tx32x128, weights_Tx32, csa_k_cache_bf16,
                                             T, pos0, stream);
    }
    void *sort_tmp = base + off;
    const size_t sort_cap = scratch_bytes - off;
    hipStream_t s = static_cast<hipStream_t>(stream);

    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t pos           = pos0 + t;
        const uint32_t total_visible = pos + 1u;
        const uint32_t complete_blks = total_visible / LING33_CSA_COMPRESS_RATIO;
        if (total_visible < LING33_CSA_MIN_SPARSE_TOKENS || complete_blks <= LING33_CSA_TOPK_BLOCKS) {
            k_csa_zero_count<<<1u, 1u, 0u, s>>>(out_top_counts_T + t);
            if (hipGetLastError() != hipSuccess) return false;
            continue;
        }
        const uint32_t grid = (complete_blks + 3u) / 4u; /* 4 waves (128 threads) per block */
        const float *query   = q_idx_Tx32x128 + static_cast<size_t>(t) * 32u * 128u;
        const float *weights = weights_Tx32   + static_cast<size_t>(t) * 32u;
        if (complete_blks >= 4096u && sort_cap >= 4096u * sizeof(float)) {
            /* Sort starts after scoring on this stream, so its workspace holds the 16 KiB transposed query. */
            float *qt = static_cast<float *>(sort_tmp);
            k_csa_transpose_query<<<4u, 256u, 0u, s>>>(qt, query);
            if (hipGetLastError() != hipSuccess) return false;
            k_csa_score_blocks_wave<true><<<grid, 128u, 0u, s>>>(
                vals, ids, qt, weights, csa_k_cache_bf16, complete_blks);
        } else {
            k_csa_score_blocks_wave<false><<<grid, 128u, 0u, s>>>(
                vals, ids, query, weights, csa_k_cache_bf16, complete_blks);
        }
        if (hipGetLastError() != hipSuccess) return false;

        size_t avail = sort_cap;
        if (rocprim::radix_sort_pairs_desc(sort_tmp, avail, vals, sorted_vals, ids, sorted_ids,
                                           complete_blks, 0u, static_cast<unsigned int>(sizeof(float) * 8u), s) != hipSuccess) {
            return false;
        }
        k_csa_sort_top512_asc<<<1u, 512u, 0u, s>>>(
            out_top_blocks_Tx512 + static_cast<size_t>(t) * 512u,
            sorted_ids,
            out_top_counts_T + t);
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

bool ling33_rocm_mla_attend_f32(float          *out_ctx_TxHx512,
                                const float    *q_full_TxHx576,
                                const uint16_t *kv_cache_bf16,
                                const int32_t  *top_blocks_Tx512,
                                const uint32_t *top_counts_T,
                                uint32_t        T,
                                uint32_t        pos0,
                                float           scale,
                                void           *stream)
{
    if (!out_ctx_TxHx512 || !q_full_TxHx576 || !kv_cache_bf16 || !T) return false;
    dim3 grid(64u, T, 1u);
    k_mla_attend_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_ctx_TxHx512, q_full_TxHx576, kv_cache_bf16, top_blocks_Tx512, top_counts_T,
        T, pos0, scale);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_mla_project_v_gate_f32(float          *out_TxHx128,
                                        const float    *ctx_TxHx512,
                                        const uint16_t *w_vc_Hx512x128_bf16,
                                        const float    *g_raw_TxH,
                                        uint32_t        T,
                                        void           *stream)
{
    if (!out_TxHx128 || !ctx_TxHx512 || !w_vc_Hx512x128_bf16 || !g_raw_TxH || !T) return false;
    dim3 grid(16u, 64u, T);
    k_mla_project_v_gate_f32<<<grid, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_TxHx128, ctx_TxHx512, w_vc_Hx512x128_bf16, g_raw_TxH, T);
    return hipGetLastError() == hipSuccess;
}

bool ling33_rocm_moe_route_f32(uint32_t    *out_topk_idx_Tx8,
                               float       *out_topk_wt_Tx8,
                               const float *logits_Tx512,
                               const float *expert_bias_512,
                               uint32_t     T,
                               float        routed_scaling,
                               void        *stream)
{
    if (!out_topk_idx_Tx8 || !out_topk_wt_Tx8 || !logits_Tx512 || !expert_bias_512 || !T) return false;
    k_moe_route_f32<<<T, 256u, 0u, static_cast<hipStream_t>(stream)>>>(
        out_topk_idx_Tx8, out_topk_wt_Tx8, logits_Tx512, expert_bias_512, T, routed_scaling);
    return hipGetLastError() == hipSuccess;
}

} /* extern "C" */

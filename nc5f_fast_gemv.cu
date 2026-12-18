#include "nc5f_rocm_ops.h"
#include "nc5f_architecture.h"

#include <hip/hip_runtime.h>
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

__device__ __constant__ float kFastFp4Lut[16] = {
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
    s += kFastFp4Lut[ pk        & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.x & 0xffffu));
    s += kFastFp4Lut[(pk >>  4) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.x >> 16u));
    s += kFastFp4Lut[(pk >>  8) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.y & 0xffffu));
    s += kFastFp4Lut[(pk >> 12) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.y >> 16u));
    s += kFastFp4Lut[(pk >> 16) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.z & 0xffffu));
    s += kFastFp4Lut[(pk >> 20) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.z >> 16u));
    s += kFastFp4Lut[(pk >> 24) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.w & 0xffffu));
    s += kFastFp4Lut[(pk >> 28) & 0xfu] * bf16_to_f32(static_cast<uint16_t>(in4.w >> 16u));
    return s;
}

__device__ __forceinline__ float dot4_i8_bf16(uint32_t q4, uint2 in2)
{
    int8_t a = static_cast<int8_t>(q4 & 0xffu);
    int8_t b = static_cast<int8_t>((q4 >> 8u) & 0xffu);
    int8_t c = static_cast<int8_t>((q4 >> 16u) & 0xffu);
    int8_t d = static_cast<int8_t>((q4 >> 24u) & 0xffu);
    float s = static_cast<float>(a) * bf16_to_f32(static_cast<uint16_t>(in2.x & 0xffffu));
    s += static_cast<float>(b) * bf16_to_f32(static_cast<uint16_t>(in2.x >> 16u));
    s += static_cast<float>(c) * bf16_to_f32(static_cast<uint16_t>(in2.y & 0xffffu));
    s += static_cast<float>(d) * bf16_to_f32(static_cast<uint16_t>(in2.y >> 16u));
    return s;
}

/*
 * Fast 4-rows-per-block wave32 Q8_128 GEMV (zero LDS, zero __syncthreads,
 * 128-bit uint4 weight loads, factored scale outside 16-elem inner dot, 4x L1 input reuse).
 */
template <bool OutF32>
__global__ __launch_bounds__(128)
void fast_q8_128_gemv_kernel(void           *out,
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

    const uint32_t chunks16 = cols >> 4; /* cols / 16 (8 chunks per 128-elem block) */
    const uint32_t blocks = cols >> 7;
    const uint4 *qrow = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(row) * cols);
    const float *srow = scales + static_cast<uint64_t>(row) * blocks;
    const uint2 *in2  = reinterpret_cast<const uint2 *>(input); /* 4 BF16 per uint2 */

    float acc = 0.0f;
    for (uint32_t c = lane; c < chunks16; c += 32u) {
        const uint4 qw = qrow[c];
        const uint32_t ib = c * 4u;
        float dot = dot4_i8_bf16(qw.x, in2[ib + 0u])
                  + dot4_i8_bf16(qw.y, in2[ib + 1u])
                  + dot4_i8_bf16(qw.z, in2[ib + 2u])
                  + dot4_i8_bf16(qw.w, in2[ib + 3u]);
        acc += dot * srow[c >> 3];
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        if constexpr (OutF32) static_cast<float *>(out)[row] = acc;
        else static_cast<uint16_t *>(out)[row] = f32_to_bf16_rne(acc);
    }
}

/*
 * Fast 4-rows-per-block wave32 BF16 GEMV (128-bit uint4 = 8 BF16 weight loads,
 * zero LDS, zero __syncthreads, 4x L1 input reuse).
 */
template <bool OutF32>
__global__ __launch_bounds__(128)
void fast_bf16_gemv_kernel(void           *out,
                           const uint16_t *weights,
                           const uint16_t *input,
                           uint32_t        rows,
                           uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t chunks8 = cols >> 3;
    const uint4 *wrow = reinterpret_cast<const uint4 *>(weights + static_cast<uint64_t>(row) * cols);
    const uint4 *in4  = reinterpret_cast<const uint4 *>(input);

    float acc = 0.0f;
    for (uint32_t c = lane; c < chunks8; c += 32u) {
        const uint4 w = wrow[c];
        const uint4 x = in4[c];
        acc += bf16_to_f32(static_cast<uint16_t>(w.x & 0xffffu)) * bf16_to_f32(static_cast<uint16_t>(x.x & 0xffffu));
        acc += bf16_to_f32(static_cast<uint16_t>(w.x >> 16u))    * bf16_to_f32(static_cast<uint16_t>(x.x >> 16u));
        acc += bf16_to_f32(static_cast<uint16_t>(w.y & 0xffffu)) * bf16_to_f32(static_cast<uint16_t>(x.y & 0xffffu));
        acc += bf16_to_f32(static_cast<uint16_t>(w.y >> 16u))    * bf16_to_f32(static_cast<uint16_t>(x.y >> 16u));
        acc += bf16_to_f32(static_cast<uint16_t>(w.z & 0xffffu)) * bf16_to_f32(static_cast<uint16_t>(x.z & 0xffffu));
        acc += bf16_to_f32(static_cast<uint16_t>(w.z >> 16u))    * bf16_to_f32(static_cast<uint16_t>(x.z >> 16u));
        acc += bf16_to_f32(static_cast<uint16_t>(w.w & 0xffffu)) * bf16_to_f32(static_cast<uint16_t>(x.w & 0xffffu));
        acc += bf16_to_f32(static_cast<uint16_t>(w.w >> 16u))    * bf16_to_f32(static_cast<uint16_t>(x.w >> 16u));
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        if constexpr (OutF32) static_cast<float *>(out)[row] = acc;
        else static_cast<uint16_t *>(out)[row] = f32_to_bf16_rne(acc);
    }
}

/*
 * Fast 4-rows-per-block wave32 OCP MXFP4 GEMV (100% lane utilization on cols=1536 [48 groups]
 * AND cols=7168 [224 groups], zero LDS, zero __syncthreads, 4x L1 input reuse!).
 */
template <bool FuseClamp16, bool AccumF32>
__global__ __launch_bounds__(128)
void fast_mxfp4_gemv_kernel(void           *out,
                            const uint8_t  *packed,
                            const uint8_t  *scales,
                            const uint16_t *input,
                            uint32_t        rows,
                            uint32_t        cols,
                            float           weight)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t groups = cols >> 5;
    const uint4 *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint4 *in_p = reinterpret_cast<const uint4 *>(input);

    float acc = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint4 pk = pk_row[g];
        const uint32_t ib = g * 4u;
        float gs = dot8_fp4_bf16(pk.x, in_p[ib + 0u])
                 + dot8_fp4_bf16(pk.y, in_p[ib + 1u])
                 + dot8_fp4_bf16(pk.z, in_p[ib + 2u])
                 + dot8_fp4_bf16(pk.w, in_p[ib + 3u]);
        acc += gs * e8m0_to_f32(sc_row[g]);
    }
    acc = warp_sum32(acc);
    if (lane == 0u) {
        if constexpr (AccumF32) {
            static_cast<float *>(out)[row] += weight * acc;
        } else {
            if constexpr (FuseClamp16) acc = relu2_clamp16(acc);
            static_cast<uint16_t *>(out)[row] = f32_to_bf16_rne(acc);
        }
    }
}

} // namespace

extern "C" bool nc5f_rocm_fast_q8_128_gemv_bf16(uint16_t       *out_bf16,
                                                const int8_t   *q8,
                                                const float    *scales,
                                                const uint16_t *input_bf16,
                                                uint32_t        rows,
                                                uint32_t        cols,
                                                void           *stream)
{
    const uint32_t blocks = (rows + 3u) / 4u;
    hipLaunchKernelGGL(fast_q8_128_gemv_kernel<false>, dim3(blocks), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, q8, scales, input_bf16, rows, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_fast_q8_128_gemv_f32(float          *out_f32,
                                               const int8_t   *q8,
                                               const float    *scales,
                                               const uint16_t *input_bf16,
                                               uint32_t        rows,
                                               uint32_t        cols,
                                               void           *stream)
{
    const uint32_t blocks = (rows + 3u) / 4u;
    hipLaunchKernelGGL(fast_q8_128_gemv_kernel<true>, dim3(blocks), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), out_f32, q8, scales, input_bf16, rows, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_fast_bf16_gemv_bf16(uint16_t       *out_bf16,
                                              const uint16_t *weights,
                                              const uint16_t *input_bf16,
                                              uint32_t        rows,
                                              uint32_t        cols,
                                              void           *stream)
{
    const uint32_t blocks = (rows + 3u) / 4u;
    hipLaunchKernelGGL(fast_bf16_gemv_kernel<false>, dim3(blocks), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, weights, input_bf16, rows, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_fast_bf16_gemv_f32(float          *out_f32,
                                             const uint16_t *weights,
                                             const uint16_t *input_bf16,
                                             uint32_t        rows,
                                             uint32_t        cols,
                                             void           *stream)
{
    const uint32_t blocks = (rows + 3u) / 4u;
    hipLaunchKernelGGL(fast_bf16_gemv_kernel<true>, dim3(blocks), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), out_f32, weights, input_bf16, rows, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_fast_mxfp4_gemv_bf16(uint16_t       *out_bf16,
                                               const uint8_t  *packed,
                                               const uint8_t  *scales,
                                               const uint16_t *input_bf16,
                                               uint32_t        rows,
                                               uint32_t        cols,
                                               bool            fuse_relu2_clamp16,
                                               void           *stream)
{
    const uint32_t blocks = (rows + 3u) / 4u;
    if (fuse_relu2_clamp16) {
        hipLaunchKernelGGL((fast_mxfp4_gemv_kernel<true, false>), dim3(blocks), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_bf16, packed, scales, input_bf16, rows, cols, 1.0f);
    } else {
        hipLaunchKernelGGL((fast_mxfp4_gemv_kernel<false, false>), dim3(blocks), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_bf16, packed, scales, input_bf16, rows, cols, 1.0f);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_fast_mxfp4_gemv_accum_f32(float          *accum_f32,
                                                    const uint8_t  *packed,
                                                    const uint8_t  *scales,
                                                    const uint16_t *input_bf16,
                                                    uint32_t        rows,
                                                    uint32_t        cols,
                                                    float           weight,
                                                    void           *stream)
{
    const uint32_t blocks = (rows + 3u) / 4u;
    hipLaunchKernelGGL((fast_mxfp4_gemv_kernel<false, true>), dim3(blocks), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), accum_f32, packed, scales, input_bf16, rows, cols, weight);
    return hipGetLastError() == hipSuccess;
}

namespace {
__global__ __launch_bounds__(128)
void fast_mxfp4_gemv_write_f32_kernel(float          *dst,
                                      const uint8_t  *packed,
                                      const uint8_t  *scales,
                                      const uint16_t *input,
                                      uint32_t        rows,
                                      uint32_t        cols,
                                      float           weight)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t groups = cols >> 5;
    const uint4 *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint4 *in_p = reinterpret_cast<const uint4 *>(input);

    float acc = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint4 pk = pk_row[g];
        const uint32_t ib = g * 4u;
        float gs = dot8_fp4_bf16(pk.x, in_p[ib + 0u])
                 + dot8_fp4_bf16(pk.y, in_p[ib + 1u])
                 + dot8_fp4_bf16(pk.z, in_p[ib + 2u])
                 + dot8_fp4_bf16(pk.w, in_p[ib + 3u]);
        acc += gs * e8m0_to_f32(sc_row[g]);
    }
    acc = warp_sum32(acc);
    if (lane == 0u) dst[row] = weight * acc;
}

__global__ void sum10_rmsnorm_f32_to_bf16_kernel(uint16_t    *out,
                                                 const float *slots,
                                                 const float *weight,
                                                 uint32_t     dim,
                                                 uint32_t     n_slots,
                                                 float        eps)
{
    __shared__ double s_red[256];
    const uint32_t tid = threadIdx.x;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0u; k < n_slots; ++k) v += slots[k * dim + i];
        local += static_cast<double>(v) * static_cast<double>(v);
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(static_cast<float>(s_red[0] / static_cast<double>(dim)) + eps);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t k = 0u; k < n_slots; ++k) v += slots[k * dim + i];
        out[i] = f32_to_bf16_rne(v * inv_rms * weight[i]);
    }
}
} // namespace

extern "C" bool nc5f_rocm_fast_mxfp4_gemv_write_f32(float          *dst_f32,
                                                    const uint8_t  *packed,
                                                    const uint8_t  *scales,
                                                    const uint16_t *input_bf16,
                                                    uint32_t        rows,
                                                    uint32_t        cols,
                                                    float           weight,
                                                    void           *stream)
{
    const uint32_t blocks = (rows + 3u) / 4u;
    hipLaunchKernelGGL(fast_mxfp4_gemv_write_f32_kernel, dim3(blocks), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), dst_f32, packed, scales, input_bf16, rows, cols, weight);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_sum10_rmsnorm_f32_to_bf16(uint16_t    *out_bf16,
                                                    const float *slots_10xD_f32,
                                                    const float *weight_f32,
                                                    uint32_t     dim,
                                                    uint32_t     n_slots,
                                                    float        eps,
                                                    void        *stream)
{
    hipLaunchKernelGGL(sum10_rmsnorm_f32_to_bf16_kernel, dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_bf16, slots_10xD_f32, weight_f32, dim, n_slots, eps);
    return hipGetLastError() == hipSuccess;
}

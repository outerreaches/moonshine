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

__device__ __forceinline__ float warp_sum16(float v)
{
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__constant__ float kFastFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float e8m0_to_f32(uint8_t e)
{
    const uint32_t bits = (e == 0u) ? UINT32_C(0x00400000) : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dot8_fp4_lds(const float *lut, uint32_t pk, uint4 in4)
{
    float s = lut[pk & 0xfu] * __uint_as_float((in4.x & 0xffffu) << 16u);
    s = fmaf(lut[(pk >>  4u) & 0xfu], __uint_as_float( in4.x & 0xffff0000u),     s);
    s = fmaf(lut[(pk >>  8u) & 0xfu], __uint_as_float((in4.y & 0xffffu) << 16u), s);
    s = fmaf(lut[(pk >> 12u) & 0xfu], __uint_as_float( in4.y & 0xffff0000u),     s);
    s = fmaf(lut[(pk >> 16u) & 0xfu], __uint_as_float((in4.z & 0xffffu) << 16u), s);
    s = fmaf(lut[(pk >> 20u) & 0xfu], __uint_as_float( in4.z & 0xffff0000u),     s);
    s = fmaf(lut[(pk >> 24u) & 0xfu], __uint_as_float((in4.w & 0xffffu) << 16u), s);
    s = fmaf(lut[ pk >> 28u        ], __uint_as_float( in4.w & 0xffff0000u),     s);
    return s;
}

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

template <bool OutF32>
__global__ __launch_bounds__(128)
void fast_q8_128_gemv_128_u4_kernel(void           *out,
                                    const int8_t   *q8,
                                    const float    *scales,
                                    const uint16_t *input,
                                    uint32_t        rows,
                                    uint32_t        cols)
{
    (void)rows;
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(row) * cols);
    const float *sr = scales + static_cast<uint64_t>(row) * blk;
    const uint4 *in4 = reinterpret_cast<const uint4 *>(input);

    float acc = 0.0f;
    for (uint32_t g = tid; g < g16; g += 128u) {
        const uint4 w = wq[g];
        const uint32_t ib = g * 2u;
        acc = fmaf(dot16_q8_bf16(w, in4[ib], in4[ib + 1u]), sr[g >> 3], acc);
    }
    acc = warp_sum32(acc);
    __shared__ float sw[4];
    if ((tid & 31u) == 0u) sw[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float tot = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        if constexpr (OutF32) static_cast<float *>(out)[row] = tot;
        else static_cast<uint16_t *>(out)[row] = f32_to_bf16_rne(tot);
    }
}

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

    const uint32_t g16 = cols >> 4;
    const uint32_t blk = cols >> 7;
    const uint4 *wq = reinterpret_cast<const uint4 *>(q8 + static_cast<uint64_t>(row) * cols);
    const float *sr = scales + static_cast<uint64_t>(row) * blk;
    const uint4 *in4 = reinterpret_cast<const uint4 *>(input);

    float acc = 0.0f;
    for (uint32_t g = lane; g < g16; g += 32u) {
        const uint4 w = wq[g];
        const uint32_t ib = g * 2u;
        acc = fmaf(dot16_q8_bf16(w, in4[ib], in4[ib + 1u]), sr[g >> 3], acc);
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
    __shared__ float s_lut[16];
    if (threadIdx.x < 16u) s_lut[threadIdx.x] = kFastFp4Lut[threadIdx.x];
    __syncthreads();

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
        const float gs = (dot8_fp4_lds(s_lut, pk.x, in_p[ib + 0u]) + dot8_fp4_lds(s_lut, pk.y, in_p[ib + 1u]))
                       + (dot8_fp4_lds(s_lut, pk.z, in_p[ib + 2u]) + dot8_fp4_lds(s_lut, pk.w, in_p[ib + 3u]));
        acc = fmaf(gs, e8m0_to_f32(sc_row[g]), acc);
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

template <bool FuseClamp16>
__global__ __launch_bounds__(128)
void fast_mxfp4_gemv_w16_kernel(uint16_t       *out,
                                const uint8_t  *packed,
                                const uint8_t  *scales,
                                const uint16_t *input,
                                uint32_t        rows,
                                uint32_t        cols)
{
    __shared__ float s_lut[16];
    if (threadIdx.x < 16u) s_lut[threadIdx.x] = kFastFp4Lut[threadIdx.x];
    __syncthreads();

    const uint32_t sub_wid = threadIdx.x >> 4;
    const uint32_t sub_lane = threadIdx.x & 15u;
    const uint32_t row = blockIdx.x * 8u + sub_wid;
    if (row >= rows) return;
    const uint32_t groups = cols >> 5;
    const uint4 *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint4 *in_p = reinterpret_cast<const uint4 *>(input);
    float acc = 0.0f;
    for (uint32_t g = sub_lane; g < groups; g += 16u) {
        const uint4 pk = pk_row[g];
        const uint32_t ib = g * 4u;
        const float gs = (dot8_fp4_lds(s_lut, pk.x, in_p[ib + 0u]) + dot8_fp4_lds(s_lut, pk.y, in_p[ib + 1u]))
                       + (dot8_fp4_lds(s_lut, pk.z, in_p[ib + 2u]) + dot8_fp4_lds(s_lut, pk.w, in_p[ib + 3u]));
        acc = fmaf(gs, e8m0_to_f32(sc_row[g]), acc);
    }
    acc = warp_sum16(acc);
    if (sub_lane == 0u) {
        if constexpr (FuseClamp16) acc = relu2_clamp16(acc);
        out[row] = f32_to_bf16_rne(acc);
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
    if (cols <= 2048u) {
        const uint32_t blocks = (rows + 3u) / 4u;
        hipLaunchKernelGGL(fast_q8_128_gemv_kernel<false>, dim3(blocks), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_bf16, q8, scales, input_bf16, rows, cols);
    } else {
        hipLaunchKernelGGL(fast_q8_128_gemv_128_u4_kernel<false>, dim3(rows), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_bf16, q8, scales, input_bf16, rows, cols);
    }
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
    if (cols <= 2048u) {
        const uint32_t blocks = (rows + 3u) / 4u;
        hipLaunchKernelGGL(fast_q8_128_gemv_kernel<true>, dim3(blocks), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_f32, q8, scales, input_bf16, rows, cols);
    } else {
        hipLaunchKernelGGL(fast_q8_128_gemv_128_u4_kernel<true>, dim3(rows), dim3(128u), 0,
                           static_cast<hipStream_t>(stream), out_f32, q8, scales, input_bf16, rows, cols);
    }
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
    if ((cols & 1023u) != 0u && (cols & 511u) == 0u) {
        const uint32_t blocks = (rows + 7u) / 8u;
        if (fuse_relu2_clamp16) {
            hipLaunchKernelGGL((fast_mxfp4_gemv_w16_kernel<true>), dim3(blocks), dim3(128u), 0,
                               static_cast<hipStream_t>(stream), out_bf16, packed, scales, input_bf16, rows, cols);
        } else {
            hipLaunchKernelGGL((fast_mxfp4_gemv_w16_kernel<false>), dim3(blocks), dim3(128u), 0,
                               static_cast<hipStream_t>(stream), out_bf16, packed, scales, input_bf16, rows, cols);
        }
        return hipGetLastError() == hipSuccess;
    }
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
    (void)rows;
    __shared__ float s_lut[16];
    if (threadIdx.x < 16u) s_lut[threadIdx.x] = kFastFp4Lut[threadIdx.x];
    __syncthreads();

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t groups = cols >> 5;
    const uint4 *pk_row = reinterpret_cast<const uint4 *>(packed + static_cast<uint64_t>(row) * (cols >> 1));
    const uint8_t *sc_row = scales + static_cast<uint64_t>(row) * groups;
    const uint4 *in_p = reinterpret_cast<const uint4 *>(input);

    float acc = 0.0f;
    for (uint32_t g = tid; g < groups; g += 128u) {
        const uint4 pk = pk_row[g];
        const uint32_t ib = g * 4u;
        const float gs = (dot8_fp4_lds(s_lut, pk.x, in_p[ib + 0u]) + dot8_fp4_lds(s_lut, pk.y, in_p[ib + 1u]))
                       + (dot8_fp4_lds(s_lut, pk.z, in_p[ib + 2u]) + dot8_fp4_lds(s_lut, pk.w, in_p[ib + 3u]));
        acc = fmaf(gs, e8m0_to_f32(sc_row[g]), acc);
    }
    acc = warp_sum32(acc);
    __shared__ float sw[4];
    if ((tid & 31u) == 0u) sw[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) dst[row] = weight * ((sw[0] + sw[1]) + (sw[2] + sw[3]));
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
    hipLaunchKernelGGL(fast_mxfp4_gemv_write_f32_kernel, dim3(rows), dim3(128u), 0,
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

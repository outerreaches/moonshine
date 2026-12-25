#include "ds41_rocm_ops.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define DS41_HAVE_GFX11_WMMA 1
#endif

namespace {

/* ---- Basic numeric & wave32 helpers ---- */

typedef __bf16 ds41_bf16_t;
typedef ds41_bf16_t ds41_bf16x16_t __attribute__((ext_vector_type(16)));
typedef _Float16 ds41_f16x16_t __attribute__((ext_vector_type(16)));
typedef float ds41_f32x8_t __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float ds41_bf16_to_f32(uint16_t bits)
{
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

static __device__ __forceinline__ uint16_t ds41_f32_to_bf16_rne(float value)
{
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
    }
    const uint32_t rounding = ((bits >> 16u) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((bits + rounding) >> 16u);
}

static __device__ __forceinline__ float ds41_f16_bits_to_f32(uint16_t bits)
{
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

static __device__ __forceinline__ uint16_t ds41_f32_to_f16_bits(float v)
{
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static __device__ __forceinline__ float ds41_e8m0_to_f32(uint8_t e)
{
    const uint32_t bits = (e == 0u) ? UINT32_C(0x00400000) : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

static __device__ __forceinline__ float ds41_warp_sum32(float v)
{
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

static __device__ __forceinline__ float ds41_dpp_xor(float x, int off)
{
#ifdef DS41_HAVE_GFX11_WMMA
    const int v = __builtin_bit_cast(int, x);
    switch (off) {
        case 16: return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false));
        case 8:  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, v, 0x160 + 8, 0xf, 0xf, false));
        case 4:  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, v, 0x160 + 4, 0xf, 0xf, false));
        case 2:  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, v, 0x160 + 2, 0xf, 0xf, false));
        default: return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, v, 0x160 + 1, 0xf, 0xf, false));
    }
#else
    return __shfl_xor(x, off, 32);
#endif
}

static __device__ __forceinline__ float ds41_dpp_bcast(float x, int r)
{
#ifdef DS41_HAVE_GFX11_WMMA
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), r));
#else
    return __shfl(x, r, 32);
#endif
}

/* Exact ggml_swiglu_clamp_single: clamp gate <= limit BEFORE silu, clamp up in [-limit, limit]. */
static __device__ __forceinline__ float ds41_swiglu_clamp(float gate, float up, float limit)
{
    const float g = fminf(gate, limit);
    const float u = fmaxf(fminf(up, limit), -limit);
    return (g / (1.0f + expf(-g))) * u;
}

__constant__ float kDs41Fp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* ---- Exact DeepSeek-V4.1 Compact KV Codec (ggml-dsv4-round.h) ---- */

static __device__ __forceinline__ float rd_pow2(int32_t e)
{
    return __uint_as_float(static_cast<uint32_t>(e + 127) << 23u);
}

static __device__ __forceinline__ float rd_pow2_ceil(float v)
{
    const uint32_t b = __float_as_uint(v);
    const int32_t e = static_cast<int32_t>((b >> 23u) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return rd_pow2(e);
}

static __device__ __forceinline__ float rd_mini(float v, int32_t mbits, int32_t emin)
{
    int32_t e = static_cast<int32_t>((__float_as_uint(v) >> 23u) & 0xffu) - 127;
    if (e < emin) e = emin;
    const int32_t q = e - mbits;
    return rintf(v * rd_pow2(-q)) * rd_pow2(q);
}

static __device__ __forceinline__ float rd_e4m3(float v) { return rd_mini(v, 3, -6); }
static __device__ __forceinline__ float rd_e2m1(float v) { return rd_mini(v, 1, 0); }

static __device__ __forceinline__ float rd_clamp(float v, float m)
{
    return fminf(fmaxf(v, -m), m);
}

static __device__ __forceinline__ uint8_t rd_e2m1_code(float q)
{
    const int32_t t = static_cast<int32_t>(fabsf(q) * 2.0f);
    const uint8_t m = (t <= 4) ? static_cast<uint8_t>(t) : (t == 6 ? 5u : (t == 8 ? 6u : 7u));
    return static_cast<uint8_t>((q < 0.0f ? 8u : 0u) | m);
}

static __device__ __forceinline__ uint8_t rd_ue4m3_byte(float s)
{
    const uint32_t b = __float_as_uint(s);
    const int32_t e = static_cast<int32_t>((b >> 23u) & 0xffu) - 127;
    if (e >= -6) {
        return static_cast<uint8_t>(((e + 7) << 3) | ((b >> 20u) & 7u));
    }
    return static_cast<uint8_t>(s * 512.0f);
}

static __device__ __forceinline__ float rd_ue4m3_value(uint32_t b)
{
    const uint32_t e = (b >> 3u) & 0xfu;
    const uint32_t m = b & 7u;
    return (e == 0u) ? (static_cast<float>(m) * 0x1p-9f)
                     : __uint_as_float(((e + 120u) << 23u) | (m << 20u));
}

static __device__ __forceinline__ float rd_e8m0_value(uint32_t b)
{
    return (b == 0u) ? 0x1p-127f : __uint_as_float(b << 23u);
}

/* Encode 64 unrounded F32 values -> 36 B NVFP4 block (d[4] UE4M3 + qs[32]). */
static __device__ __forceinline__ void rd_store_nvfp4_blk64(const float *x, uint8_t *out)
{
    for (int sb = 0; sb < 4; ++sb) {
        const float *xs = x + 16 * sb;
        float amax = 0.0f;
        for (int k = 0; k < 16; ++k) amax = fmaxf(amax, fabsf(xs[k]));
        const float s = rd_e4m3(fminf(fmaxf(amax, 0x1.8p-7f) / 6.0f, 448.0f));
        out[sb] = rd_ue4m3_byte(s);
        uint8_t *qs = out + 4 + 8 * sb;
        for (int j = 0; j < 8; ++j) {
            const uint8_t c0 = rd_e2m1_code(rd_e2m1(rd_clamp(xs[j]     / s, 6.0f)));
            const uint8_t c1 = rd_e2m1_code(rd_e2m1(rd_clamp(xs[j + 8] / s, 6.0f)));
            qs[j] = static_cast<uint8_t>(c0 | (c1 << 4u));
        }
    }
}

/* Encode 32 unrounded F32 values -> 17 B MXFP4 block (e E8M0 + qs[16]). */
static __device__ __forceinline__ void rd_store_mxfp4_blk32(const float *x, uint8_t *out)
{
    float amax = 0.0f;
    for (int k = 0; k < 32; ++k) amax = fmaxf(amax, fabsf(x[k]));
    const float s = rd_pow2_ceil(fmaxf(amax, 0x1.8p-124f) * (1.0f / 6.0f));
    out[0] = static_cast<uint8_t>((__float_as_uint(s) >> 23u) & 0xffu);
    for (int j = 0; j < 16; ++j) {
        const uint8_t c0 = rd_e2m1_code(rd_e2m1(rd_clamp(x[j]      / s, 6.0f)));
        const uint8_t c1 = rd_e2m1_code(rd_e2m1(rd_clamp(x[j + 16] / s, 6.0f)));
        out[1 + j] = static_cast<uint8_t>(c0 | (c1 << 4u));
    }
}

/* Decode 8 consecutive FP16 values (chunk ch in 0..63) from a 288 B NVFP4 row using v_perm_b32. */
static __device__ __forceinline__ uint4 nvfp4_load8_f16(const uint8_t *row_bytes, int ch)
{
    const uint8_t *blk = row_bytes + 36 * (ch >> 3);
    const int cb = ch & 7;
    const int sb = cb >> 1;
    const int sh = (cb & 1) * 4;
    uint32_t w0, w1;
    memcpy(&w0, blk + 4 + 8 * sb, 4);
    memcpy(&w1, blk + 8 + 8 * sb, 4);

    const __half2 sc2 = __half2half2(__float2half(rd_ue4m3_value(blk[sb])));
    const uint32_t n0 = (w0 >> sh) & 0x0F0F0F0Fu;
    const uint32_t n1 = (w1 >> sh) & 0x0F0F0F0Fu;
    const uint32_t sm = (blk[sb] & 0x7Fu) ? 0x80808080u : 0u;
    uint32_t h0 = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, n0 & 0x07070707u);
    uint32_t h1 = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, n1 & 0x07070707u);
    h0 |= ((n0 & 0x08080808u) << 4u) & ((h0 + 0x7F7F7F7Fu) & sm);
    h1 |= ((n1 & 0x08080808u) << 4u) & ((h1 + 0x7F7F7F7Fu) & sm);

    uint4 out;
    out.x = __builtin_amdgcn_perm(0u, h0, 0x010C000Cu);
    out.y = __builtin_amdgcn_perm(0u, h0, 0x030C020Cu);
    out.z = __builtin_amdgcn_perm(0u, h1, 0x010C000Cu);
    out.w = __builtin_amdgcn_perm(0u, h1, 0x030C020Cu);
    __half2 *o = reinterpret_cast<__half2 *>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[i] = __hmul2(o[i], sc2);
    }
    return out;
}

/* ---- RoPE YaRN helper (exact match to ggml rope.cu + dsv4_rope_attn_factor) ---- */

static inline void compute_yarn_corr_dims(float dims[2])
{
    /* DS4.1: n_dims=64, orig_ctx=65536, base=160000, beta_fast=32, beta_slow=1 */
    const float two_pi = 6.28318530717958647692f;
    const float denom = 2.0f * logf(DS41_COMPRESS_ROPE_BASE);
    const float c_fast = DS41_ATTN_ROPE_DIM * logf((float)DS41_ROPE_YARN_ORIG_CTX / (DS41_ROPE_YARN_BETA_FAST * two_pi)) / denom;
    const float c_slow = DS41_ATTN_ROPE_DIM * logf((float)DS41_ROPE_YARN_ORIG_CTX / (DS41_ROPE_YARN_BETA_SLOW * two_pi)) / denom;
    float s = floorf(c_fast);
    float e = ceilf(c_slow);
    dims[0] = (s < 0.0f) ? 0.0f : s;
    dims[1] = (e > (float)(DS41_ATTN_ROPE_DIM - 1u)) ? (float)(DS41_ATTN_ROPE_DIM - 1u) : e;
}

static __device__ __forceinline__ void ds41_rope_cos_sin(
    int32_t pos, int iw, bool forward, bool is_yarn,
    float corr0, float corr1, float &cos_theta, float &sin_theta)
{
    const float base = is_yarn ? DS41_COMPRESS_ROPE_BASE : DS41_ROPE_FREQ_BASE;
    const float theta_scale = powf(base, -2.0f / 64.0f);
    const float theta_extrap = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(iw) * 0.5f);
    float theta = theta_extrap;
    if (is_yarn) {
        const float freq_scale = 1.0f / DS41_ROPE_YARN_FACTOR; /* 1/16 */
        const float theta_interp = freq_scale * theta_extrap;
        const float y = (static_cast<float>(iw >> 1) - corr0) / fmaxf(0.001f, corr1 - corr0);
        const float ramp_mix = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        /* dsv4_rope_attn_factor cancels YaRN's mscale -> effective mscale = 1.0f. */
    }
    cos_theta = cosf(theta);
    sin_theta = forward ? sinf(theta) : -sinf(theta);
}

/* ============================================================================
 * 1. Embeddings, RMSNorm, Conversion, Argmax
 * ============================================================================ */

__global__ void embed_init_hc_kernel(float          *inpL,
                                     float          *pre_mix,
                                     const uint16_t *token_embd,
                                     const uint32_t *token_ids,
                                     uint32_t        T,
                                     uint32_t        H)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    if (blockIdx.x == 0u && threadIdx.x < DS41_HC_MULT) {
        pre_mix[(size_t)t * DS41_HC_MULT + threadIdx.x] = (threadIdx.x == 0u) ? 1.0f : 0.0f;
    }
    if (d >= H) return;
    const uint32_t tid = token_ids[t];
    const float v = ds41_bf16_to_f32(token_embd[(size_t)tid * H + d]);
    float *dst = inpL + (size_t)t * (DS41_HC_MULT * H);
    #pragma unroll
    for (uint32_t hc = 0u; hc < DS41_HC_MULT; ++hc) {
        dst[(size_t)hc * H + d] = v;
    }
}

__global__ void embed_init_hc_f32_kernel(float       *inpL,
                                         float       *pre_mix,
                                         const float *embd_f32,
                                         uint32_t     T,
                                         uint32_t     H)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    if (blockIdx.x == 0u && threadIdx.x < DS41_HC_MULT) {
        pre_mix[(size_t)t * DS41_HC_MULT + threadIdx.x] = (threadIdx.x == 0u) ? 1.0f : 0.0f;
    }
    if (d >= H) return;
    const float v = embd_f32[(size_t)t * H + d];
    float *dst = inpL + (size_t)t * (DS41_HC_MULT * H);
    #pragma unroll
    for (uint32_t hc = 0u; hc < DS41_HC_MULT; ++hc) {
        dst[(size_t)hc * H + d] = v;
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_f32_kernel(float       *out,
                        const float *x,
                        const float *w,
                        uint32_t     dim,
                        float        eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *xr = x + (size_t)row * dim;
    float *yr = out + (size_t)row * dim;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    sum = ds41_warp_sum32(sum);
    __shared__ float sw[8];
    if ((tid & 31u) == 0u) sw[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    if (w) {
        for (uint32_t i = tid; i < dim; i += 256u) {
            yr[i] = xr[i] * inv * w[i];
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256u) {
            yr[i] = xr[i] * inv;
        }
    }
}

__global__ void f32_to_bf16_kernel(uint16_t *out, const float *in, uint64_t count)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = ds41_f32_to_bf16_rne(in[i]);
}

__global__ __launch_bounds__(256)
void argmax_f32_kernel(uint32_t *out_id, float *out_val, const float *logits, uint32_t count)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *row = logits + (size_t)t * count;
    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < count; i += 256u) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint32_t oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_id[t] = si[0];
        out_val[t] = sv[0];
    }
}

/* Exact dsv41_hc_mean: 0.25f * (s0 + s1 + s2 + s3) into [N, 3, H] slot `feat_slot`. */
__global__ void hc_mean_extract_f32_kernel(float       *dst,
                                           const float *inpL,
                                           uint32_t     src_tok_start,
                                           uint32_t     dst_row_start,
                                           uint32_t     n_tok,
                                           uint32_t     feat_slot,
                                           uint32_t     H)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i = blockIdx.y;
    if (d >= H || i >= n_tok) return;
    const float *x = inpL + (size_t)(src_tok_start + i) * (DS41_HC_MULT * H) + d;
    const float sum = ((x[0] + x[H]) + x[2u * H]) + x[3u * H];
    dst[(size_t)(dst_row_start + i) * (DS41_DSPARK_TARGET_LAYERS * H) + (size_t)feat_slot * H + d] = sum * 0.25f;
}

/* ============================================================================
 * 2. 4-Stream Lagged Sinkhorn HyperConnections (exact dsv4-hc.cu match)
 * ============================================================================ */

__global__ __launch_bounds__(256)
void hc_fn_gemm_f32_kernel(float       *mixes,
                           const float *flat_norm,
                           const float *hc_fn,
                           uint32_t     T,
                           uint32_t     hc_dim)
{
    (void)T;
    /* blockIdx.x = mix row r in [0..23], blockIdx.y = token t in [0..T-1] */
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float4 *x4 = reinterpret_cast<const float4 *>(flat_norm + (size_t)t * hc_dim);
    const float4 *w4 = reinterpret_cast<const float4 *>(hc_fn + (size_t)r * hc_dim);
    const uint32_t n4 = hc_dim >> 2;

    float acc = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    acc = ds41_warp_sum32(acc);
    __shared__ float sw[8];
    if ((tid & 31u) == 0u) sw[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sw[i];
        mixes[(size_t)t * DS41_HC_MIX_DIM + r] = tot;
    }
}

static __device__ void hc_comb_norm_cols(float *comb, float eps)
{
    for (int idst = 0; idst < 4; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < 4; ++isrc) sum += comb[idst + 4 * isrc];
        const float inv = 1.0f / sum;
        for (int isrc = 0; isrc < 4; ++isrc) comb[idst + 4 * isrc] *= inv;
    }
}

static __device__ void hc_comb_norm_rows(float *comb, float eps)
{
    for (int isrc = 0; isrc < 4; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < 4; ++idst) sum += comb[idst + 4 * isrc];
        const float inv = 1.0f / sum;
        for (int idst = 0; idst < 4; ++idst) comb[idst + 4 * isrc] *= inv;
    }
}

__global__ void hc_sinkhorn_mix_kernel(float       *pre,
                                       float       *post,
                                       float       *comb_out,
                                       const float *mixes,
                                       const float *scale,
                                       const float *base,
                                       uint32_t     T,
                                       float        eps,
                                       uint32_t     n_iter)
{
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float *m = mixes + (size_t)t * DS41_HC_MIX_DIM;

    /* Exact operation order from dsv4-hc.cu (no FMA contraction on pre/post). */
    {
#pragma clang fp contract(off)
        const float s0 = scale[0];
        const float s1 = scale[1];
        for (int j = 0; j < 4; ++j) {
            float v0 = m[j] * s0;
            v0 = v0 + base[j];
            v0 = 1.0f / (1.0f + expf(-v0));
            pre[(size_t)t * 4u + j] = v0 + eps;

            float v1 = m[4 + j] * s1;
            v1 = v1 + base[4 + j];
            v1 = 1.0f / (1.0f + expf(-v1));
            post[(size_t)t * 4u + j] = 2.0f * v1;
        }
    }

    const float sc = scale[2];
    float comb[16];
    for (int isrc = 0; isrc < 4; ++isrc) {
        float mx = -INFINITY;
        for (int idst = 0; idst < 4; ++idst) {
            const int idx = idst + 4 * isrc;
            const float v = m[8 + idx] * sc + base[8 + idx];
            comb[idx] = v;
            mx = fmaxf(mx, v);
        }
        float sum = 0.0f;
        for (int idst = 0; idst < 4; ++idst) {
            const int idx = idst + 4 * isrc;
            const float v = expf(comb[idx] - mx);
            comb[idx] = v;
            sum += v;
        }
        const float inv = 1.0f / sum;
        for (int idst = 0; idst < 4; ++idst) {
            const int idx = idst + 4 * isrc;
            comb[idx] = comb[idx] * inv + eps;
        }
    }
    hc_comb_norm_cols(comb, eps);
    for (uint32_t i = 1u; i < n_iter; ++i) {
        hc_comb_norm_rows(comb, eps);
        hc_comb_norm_cols(comb, eps);
    }
    float *cd = comb_out + (size_t)t * 16u;
    for (int i = 0; i < 16; ++i) cd[i] = comb[i];
}

__global__ void hc_pre_kernel(float       *cur,
                              const float *inpL,
                              const float *pre_mix,
                              uint32_t     T,
                              uint32_t     H)
{
    const uint64_t ir = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nr = (uint64_t)T * H;
    if (ir >= nr) return;
    const uint32_t d = static_cast<uint32_t>(ir % H);
    const uint32_t t = static_cast<uint32_t>(ir / H);
    const float *x = inpL + (size_t)t * (4u * H) + d;
    const float *w = pre_mix + (size_t)t * 4u;
    float sum = x[0] * w[0];
    sum += x[H] * w[1];
    sum += x[2u * H] * w[2];
    sum += x[3u * H] * w[3];
    cur[ir] = sum;
}

__global__ void hc_post_kernel(float       *dst,
                               const float *x,
                               const float *res,
                               const float *post,
                               const float *comb,
                               uint32_t     T,
                               uint32_t     H)
{
    const uint64_t ir = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nr = (uint64_t)T * 4u * H;
    if (ir >= nr) return;
    const uint32_t d = static_cast<uint32_t>(ir % H);
    const uint32_t rem = static_cast<uint32_t>(ir / H);
    const uint32_t idst = rem & 3u;
    const uint32_t t = rem >> 2;

    const float *r = res + (size_t)t * (4u * H) + d;
    const float *c = comb + (size_t)t * 16u;
    float sum = x ? (x[(size_t)t * H + d] * post[(size_t)t * 4u + idst]) : 0.0f;
    #pragma unroll
    for (uint32_t isrc = 0u; isrc < 4u; ++isrc) {
        sum += r[(size_t)isrc * H] * c[idst + 4u * isrc];
    }
    dst[ir] = sum;
}

__global__ __launch_bounds__(256)
void hc_rlens_pre_rmsnorm_f32_kernel(float       *out,
                                     const float *inpL,
                                     const float *attn_pre,
                                     const float *comb,
                                     const float *ffn_norm,
                                     uint32_t     H,
                                     float        eps)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *ap = attn_pre + (size_t)t * 4u;
    const float *cm = comb + (size_t)t * 16u;

    float eff[4];
    #pragma unroll
    for (int isrc = 0; isrc < 4; ++isrc) {
        eff[isrc] = ap[0] * cm[0 + 4 * isrc]
                  + ap[1] * cm[1 + 4 * isrc]
                  + ap[2] * cm[2 + 4 * isrc]
                  + ap[3] * cm[3 + 4 * isrc];
    }

    const float *x0 = inpL + (size_t)t * (4u * H);
    const float *x1 = x0 + H;
    const float *x2 = x0 + 2u * H;
    const float *x3 = x0 + 3u * H;
    float *yr = out + (size_t)t * H;

    float sum = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float v = x0[d] * eff[0] + x1[d] * eff[1] + x2[d] * eff[2] + x3[d] * eff[3];
        yr[d] = v;
        sum = fmaf(v, v, sum);
    }
    sum = ds41_warp_sum32(sum);
    __shared__ float sw[8];
    if ((tid & 31u) == 0u) sw[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    if (ffn_norm) {
        for (uint32_t d = tid; d < H; d += 256u) {
            yr[d] = yr[d] * inv * ffn_norm[d];
        }
    } else {
        for (uint32_t d = tid; d < H; d += 256u) {
            yr[d] = yr[d] * inv;
        }
    }
}

/* ============================================================================
 * 3. Native GGUF Q8_0 and BF16 Matrix Operations
 * ============================================================================ */

/* Q8_0 block (34 B): uint16_t fp16 scale d + int8_t qs[32]. */
static __device__ __forceinline__ float dot32_q8_0_f32(const uint8_t *blk, const float *x)
{
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2);
    const float d = ds41_f16_bits_to_f32(d_bits);

    uint32_t q[8];
    memcpy(q, blk + 2, 32);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 xv = x4[i];
        const uint32_t w = q[i];
        s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w        ))), xv.x, s);
        s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >>  8u))), xv.y, s);
        s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 16u))), xv.z, s);
        s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 24u))), xv.w, s);
    }
    return s * d;
}

#ifdef DS41_HAVE_GFX11_WMMA
/* Decode 32 Q8_0 elements into 32 BF16 values in LDS (16 uint32_t pairs). */
static __device__ __forceinline__ void dequant_q8_0_block32_bf16(ds41_bf16_t *dst, const uint8_t *blk)
{
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2);
    const float d = ds41_f16_bits_to_f32(d_bits);
    uint32_t q[8];
    memcpy(q, blk + 2, 32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = q[i];
        dst[4 * i + 0] = static_cast<ds41_bf16_t>(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w        ))) * d);
        dst[4 * i + 1] = static_cast<ds41_bf16_t>(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >>  8u))) * d);
        dst[4 * i + 2] = static_cast<ds41_bf16_t>(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 16u))) * d);
        dst[4 * i + 3] = static_cast<ds41_bf16_t>(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 24u))) * d);
    }
}
#endif

/* Fast warp-per-row Q8_0 GEMV for T == 1 (4 warps = 4 rows/block, zero LDS, zero __syncthreads). */
__global__ __launch_bounds__(128)
void q8_0_gemv_4warp_f32_kernel(float         *out,
                                const uint8_t *w_q8,
                                const float   *in,
                                uint32_t       T,
                                uint32_t       rows,
                                uint32_t       cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t t = blockIdx.y;
    if (row >= rows || t >= T) return;

    const uint32_t nb = cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *wr = w_q8 + (size_t)row * row_bytes;
    const float *xt = in + (size_t)t * cols;

    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        acc += dot32_q8_0_f32(wr + (size_t)b * 34u, xt + (size_t)b * 32u);
    }
    acc = ds41_warp_sum32(acc);
    if (lane == 0u) {
        out[(size_t)t * rows + row] = acc;
    }
}

/* Fused decode (T=1) Q8_0 gate + up + clamped SwiGLU (reads input x once, 1 launch instead of 3). */
__global__ __launch_bounds__(128)
void q8_0_gate_up_swiglu_decode_f32_kernel(float         *out,
                                           const uint8_t *w_gate,
                                           const uint8_t *w_up,
                                           const float   *in,
                                           uint32_t       rows,
                                           uint32_t       cols,
                                           float          clamp_limit)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t nb = cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *wg = w_gate + (size_t)row * row_bytes;
    const uint8_t *wu = w_up   + (size_t)row * row_bytes;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const float *xb = in + (size_t)b * 32u;
        ag += dot32_q8_0_f32(wg + (size_t)b * 34u, xb);
        au += dot32_q8_0_f32(wu + (size_t)b * 34u, xb);
    }
    ag = ds41_warp_sum32(ag);
    au = ds41_warp_sum32(au);
    if (lane == 0u) {
        out[row] = ds41_swiglu_clamp(ag, au, clamp_limit);
    }
}

/* Cooperatively load 32 contiguous Q8_0 blocks (1,088 B = 68 x uint4) into per-warp LDS with
 * coalesced 128-bit loads and wave-local barrier (ZERO s_barrier stall between warps!). */
static __device__ __forceinline__ void load_q8_0_32_lds_wave(uint8_t       *sm_row,
                                                             const uint8_t *src,
                                                             uint32_t       lane)
{
    const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
    uint4 *d4 = reinterpret_cast<uint4 *>(sm_row);
    d4[lane]       = s4[lane];
    d4[lane + 32u] = s4[lane + 32u];
    if (lane < 4u) d4[lane + 64u] = s4[lane + 64u];
#if defined(__AMDGCN__)
    __builtin_amdgcn_wave_barrier();
#else
    __syncwarp();
#endif
}

/* Multi-token (2 <= NT <= 8) weight-reusing exact F32 Q8_0 GEMV (zero LDS, decodes int8->f32 ONCE across NT,
 * bit-exact FMA order to T=1!). */
template <uint32_t NT>
__global__ __launch_bounds__(128)
void q8_0_gemv_multi_f32_kernel(float         *out,
                                const uint8_t *w_q8,
                                const float   *in,
                                uint32_t       rows,
                                uint32_t       cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t nb = cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *wr = w_q8 + (size_t)row * row_bytes;

    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t *blk = wr + (size_t)b * 34u;
        uint16_t d_bits;
        memcpy(&d_bits, blk, 2u);
        const float d = ds41_f16_bits_to_f32(d_bits);

        float s[NT];
        #pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) s[t] = 0.0f;

        const size_t b_col = (size_t)b * 32u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t w;
            memcpy(&w, blk + 2u + i * 4, 4u);
            const float w0 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w        )));
            const float w1 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >>  8u)));
            const float w2 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 16u)));
            const float w3 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 24u)));
            const size_t col_off = b_col + (size_t)i * 4u;
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float4 xv = *reinterpret_cast<const float4 *>(in + (size_t)t * cols + col_off);
                float st = s[t];
                st = fmaf(w0, xv.x, st);
                st = fmaf(w1, xv.y, st);
                st = fmaf(w2, xv.z, st);
                st = fmaf(w3, xv.w, st);
                s[t] = st;
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) acc[t] += s[t] * d;
    }
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = ds41_warp_sum32(acc[t]);
        if (lane == 0u) out[(size_t)t * rows + row] = acc[t];
    }
}

/* Multi-token (2 <= NT <= 8) weight-reusing exact F32 fused Q8_0 gate + up + SwiGLU (zero LDS, single decode). */
template <uint32_t NT>
__global__ __launch_bounds__(128)
void q8_0_gate_up_swiglu_multi_f32_kernel(float         *out,
                                          const uint8_t *w_gate,
                                          const uint8_t *w_up,
                                          const float   *in,
                                          uint32_t       rows,
                                          uint32_t       cols,
                                          float          clamp_limit)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t nb = cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *wg = w_gate + (size_t)row * row_bytes;
    const uint8_t *wu = w_up   + (size_t)row * row_bytes;

    float ag[NT], au[NT];
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint8_t *blkg = wg + (size_t)b * 34u;
        const uint8_t *blku = wu + (size_t)b * 34u;
        uint16_t dg_bits, du_bits;
        memcpy(&dg_bits, blkg, 2u);
        memcpy(&du_bits, blku, 2u);
        const float dg = ds41_f16_bits_to_f32(dg_bits);
        const float du = ds41_f16_bits_to_f32(du_bits);

        float sg[NT], su[NT];
        #pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) { sg[t] = 0.0f; su[t] = 0.0f; }

        const size_t b_col = (size_t)b * 32u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t wg_i, wu_i;
            memcpy(&wg_i, blkg + 2u + i * 4, 4u);
            memcpy(&wu_i, blku + 2u + i * 4, 4u);
            const float g0 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wg_i        )));
            const float g1 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wg_i >>  8u)));
            const float g2 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wg_i >> 16u)));
            const float g3 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wg_i >> 24u)));
            const float u0 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wu_i        )));
            const float u1 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wu_i >>  8u)));
            const float u2 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wu_i >> 16u)));
            const float u3 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(wu_i >> 24u)));
            const size_t col_off = b_col + (size_t)i * 4u;
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float4 xv = *reinterpret_cast<const float4 *>(in + (size_t)t * cols + col_off);
                float stg = sg[t];
                stg = fmaf(g0, xv.x, stg);
                stg = fmaf(g1, xv.y, stg);
                stg = fmaf(g2, xv.z, stg);
                stg = fmaf(g3, xv.w, stg);
                sg[t] = stg;
                float stu = su[t];
                stu = fmaf(u0, xv.x, stu);
                stu = fmaf(u1, xv.y, stu);
                stu = fmaf(u2, xv.z, stu);
                stu = fmaf(u3, xv.w, stu);
                su[t] = stu;
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            ag[t] += sg[t] * dg;
            au[t] += su[t] * du;
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        ag[t] = ds41_warp_sum32(ag[t]);
        au[t] = ds41_warp_sum32(au[t]);
        if (lane == 0u) out[(size_t)t * rows + row] = ds41_swiglu_clamp(ag[t], au[t], clamp_limit);
    }
}

/* Multi-token (2 <= NT <= 8) coalesced wave-LDS weight-reusing exact F32 grouped Q8_0 GEMV for attn_output_a. */
template <uint32_t NT>
__global__ __launch_bounds__(128)
void q8_0_grouped_gemv_multi_f32_kernel(float         *out,
                                        const uint8_t *w_q8,
                                        const float   *in,
                                        uint32_t       G,
                                        uint32_t       R,
                                        uint32_t       C)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t g = blockIdx.y;
    if (row >= R || g >= G) return;

    __shared__ alignas(16) uint8_t smW[4][1088];
    const uint32_t nb = C >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *wr = w_q8 + ((size_t)g * R + row) * row_bytes;
    const size_t in_stride = (size_t)G * C;
    const size_t out_stride = (size_t)G * R;
    const size_t grp_off = (size_t)g * C;

    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    const bool use_lds = ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) && ((nb & 31u) == 0u);
    if (use_lds) {
        for (uint32_t b0 = 0u; b0 < nb; b0 += 32u) {
            load_q8_0_32_lds_wave(smW[wid], wr + (size_t)b0 * 34u, lane);
            const uint8_t *blk = smW[wid] + (size_t)lane * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, blk, 2u);
            const float d = ds41_f16_bits_to_f32(d_bits);

            float s[NT];
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) s[t] = 0.0f;

            const size_t b_col = grp_off + (size_t)(b0 + lane) * 32u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t w;
                memcpy(&w, blk + 2u + i * 4, 4u);
                const float w0 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w        )));
                const float w1 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >>  8u)));
                const float w2 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 16u)));
                const float w3 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 24u)));
                const size_t col_off = b_col + (size_t)i * 4u;
                #pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    const float4 xv = *reinterpret_cast<const float4 *>(in + (size_t)t * in_stride + col_off);
                    float st = s[t];
                    st = fmaf(w0, xv.x, st);
                    st = fmaf(w1, xv.y, st);
                    st = fmaf(w2, xv.z, st);
                    st = fmaf(w3, xv.w, st);
                    s[t] = st;
                }
            }
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) acc[t] += s[t] * d;
#if defined(__AMDGCN__)
            __builtin_amdgcn_wave_barrier();
#endif
        }
    } else {
        for (uint32_t b = lane; b < nb; b += 32u) {
            const uint8_t *blk = wr + (size_t)b * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, blk, 2u);
            const float d = ds41_f16_bits_to_f32(d_bits);

            float s[NT];
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) s[t] = 0.0f;

            const size_t b_col = grp_off + (size_t)b * 32u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t w;
                memcpy(&w, blk + 2u + i * 4, 4u);
                const float w0 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w        )));
                const float w1 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >>  8u)));
                const float w2 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 16u)));
                const float w3 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(w >> 24u)));
                const size_t col_off = b_col + (size_t)i * 4u;
                #pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    const float4 xv = *reinterpret_cast<const float4 *>(in + (size_t)t * in_stride + col_off);
                    float st = s[t];
                    st = fmaf(w0, xv.x, st);
                    st = fmaf(w1, xv.y, st);
                    st = fmaf(w2, xv.z, st);
                    st = fmaf(w3, xv.w, st);
                    s[t] = st;
                }
            }
            #pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) acc[t] += s[t] * d;
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = ds41_warp_sum32(acc[t]);
        if (lane == 0u) out[(size_t)t * out_stride + (size_t)g * R + row] = acc[t];
    }
}

/* Grouped warp-per-row Q8_0 GEMV for attn_output_a (T == 1): grid = (ceil(R/4), T, G). */
__global__ __launch_bounds__(128)
void q8_0_grouped_gemv_4warp_f32_kernel(float         *out,
                                        const uint8_t *w_q8,
                                        const float   *in,
                                        uint32_t       T,
                                        uint32_t       G,
                                        uint32_t       R,
                                        uint32_t       C)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t t = blockIdx.y;
    const uint32_t g = blockIdx.z;
    if (row >= R || t >= T || g >= G) return;

    const uint32_t nb = C >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *wr = w_q8 + ((size_t)g * R + row) * row_bytes;
    const float *xt = in + ((size_t)t * G + g) * C;

    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        acc += dot32_q8_0_f32(wr + (size_t)b * 34u, xt + (size_t)b * 32u);
    }
    acc = ds41_warp_sum32(acc);
    if (lane == 0u) {
        out[((size_t)t * G + g) * R + row] = acc;
    }
}

#ifdef DS41_HAVE_GFX11_WMMA
static __device__ __forceinline__ ds41_bf16x16_t load_bf16x16_lds(const ds41_bf16_t *p)
{
    const uint4 *u = reinterpret_cast<const uint4 *>(p);
    uint4 v[2] = { u[0], u[1] };
    ds41_bf16x16_t out;
    memcpy(&out, v, sizeof(out));
    return out;
}
#endif

/* RDNA3.5 BF16 WMMA 64x64 k64 Q8_0 GEMM -> F32 (4 waves = 128 threads, supports grouped via blockIdx.z). */
__global__ __launch_bounds__(128)
void q8_0_wmma_64x64_f32_kernel(float         *out,
                                const uint8_t *w_q8,
                                const float   *in,
                                uint32_t       M,
                                uint32_t       N,
                                uint32_t       K,
                                uint32_t       G)
{
#ifdef DS41_HAVE_GFX11_WMMA
    __shared__ __align__(16) ds41_bf16_t smA[64][72];
    __shared__ __align__(16) ds41_bf16_t smB[64][72];

    const uint32_t m_blk = blockIdx.x * 64u;
    const uint32_t n_blk = blockIdx.y * 64u;
    const uint32_t g = blockIdx.z;
    if (m_blk >= M || n_blk >= N || g >= G) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;
    const uint32_t wx = wid & 1u;

    ds41_f32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in_i = 0; in_i < 2; ++in_i)
            acc[im][in_i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t *wg = w_q8 + (size_t)g * N * row_bytes;
    const size_t in_stride = (size_t)G * K;
    const size_t out_stride = (size_t)G * N;

    /* 128 threads load 64x64: 2 threads per row, each handles 32 elems (1 Q8_0 block!). */
    const uint32_t ld_row = tid >> 1;       /* 0..63 */
    const uint32_t ld_half = tid & 1u;      /* 0 or 1 */
    const uint32_t ld_col = ld_half << 5;   /* 0 or 32 */
    const uint32_t gm_row = m_blk + ld_row;
    const uint32_t gn_row = n_blk + ld_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);

    for (uint32_t b = 0u; b < nb; b += 2u) {
        const uint32_t k0 = (b << 5) + ld_col;
        if (gm_ok) {
            const float *src = in + (size_t)gm_row * in_stride + (size_t)g * K + k0;
            ds41_bf16_t *dst = &smA[ld_row][ld_col];
            #pragma unroll
            for (int i = 0; i < 32; ++i) dst[i] = static_cast<ds41_bf16_t>(src[i]);
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smA[ld_row][ld_col]);
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn_ok) {
            const uint8_t *blk = wg + (size_t)gn_row * row_bytes + (size_t)(b + ld_half) * 34u;
            dequant_q8_0_block32_bf16(&smB[ld_row][ld_col], blk);
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smB[ld_row][ld_col]);
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            const ds41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 32u + sub][kk]);
            const ds41_bf16x16_t a1 = load_bf16x16_lds(&smA[wy * 32u + 16u + sub][kk]);
            const ds41_bf16x16_t b0 = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
            const ds41_bf16x16_t b1 = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            #pragma unroll
            for (int in_i = 0; in_i < 2; ++in_i) {
                const uint32_t n_base = n_blk + wx * 32u + in_i * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) {
                        out[(size_t)m_row * out_stride + (size_t)g * N + c] = acc[im][in_i][i];
                    }
                }
            }
        }
    }
#else
    (void)out; (void)w_q8; (void)in; (void)M; (void)N; (void)K; (void)G;
#endif
}

/* Exact F32-accumulated warp-per-row BF16 GEMV (4 warps = 4 rows/block, coalesced 512 B/wave). */
__global__ __launch_bounds__(128)
void bf16_gemv_4warp_f32_kernel(float          *out,
                                const uint16_t *w_bf16,
                                const float    *in,
                                uint32_t        T,
                                uint32_t        rows,
                                uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t t = blockIdx.y;
    if (row >= rows || t >= T) return;

    const uint32_t n8 = cols >> 3;
    const uint4 *w = reinterpret_cast<const uint4 *>(w_bf16 + (size_t)row * cols);
    const float4 *x4 = reinterpret_cast<const float4 *>(in + (size_t)t * cols);

    float acc = 0.0f;
    for (uint32_t i = lane; i < n8; i += 32u) {
        const float4 xa = x4[2u * i];
        const float4 xb = x4[2u * i + 1u];
        const uint4 u = w[i];
        acc = fmaf(ds41_bf16_to_f32(u.x & 0xffffu), xa.x, acc);
        acc = fmaf(ds41_bf16_to_f32(u.x >> 16u),    xa.y, acc);
        acc = fmaf(ds41_bf16_to_f32(u.y & 0xffffu), xa.z, acc);
        acc = fmaf(ds41_bf16_to_f32(u.y >> 16u),    xa.w, acc);
        acc = fmaf(ds41_bf16_to_f32(u.z & 0xffffu), xb.x, acc);
        acc = fmaf(ds41_bf16_to_f32(u.z >> 16u),    xb.y, acc);
        acc = fmaf(ds41_bf16_to_f32(u.w & 0xffffu), xb.z, acc);
        acc = fmaf(ds41_bf16_to_f32(u.w >> 16u),    xb.w, acc);
    }
    acc = ds41_warp_sum32(acc);
    if (lane == 0u) {
        out[(size_t)t * rows + row] = acc;
    }
}

/* Multi-token (2 <= NT <= 8) weight-reusing exact F32 BF16 GEMV (bit-exact to T=1!). */
template <uint32_t NT>
__global__ __launch_bounds__(128)
void bf16_gemv_multi_f32_kernel(float          *out,
                                const uint16_t *w_bf16,
                                const float    *in,
                                uint32_t        rows,
                                uint32_t        cols)
{
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= rows) return;

    const uint32_t n8 = cols >> 3;
    const uint4 *w = reinterpret_cast<const uint4 *>(w_bf16 + (size_t)row * cols);

    float acc[NT];
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    for (uint32_t i = lane; i < n8; i += 32u) {
        const uint4 u = w[i];
        const float w0 = ds41_bf16_to_f32(u.x & 0xffffu);
        const float w1 = ds41_bf16_to_f32(u.x >> 16u);
        const float w2 = ds41_bf16_to_f32(u.y & 0xffffu);
        const float w3 = ds41_bf16_to_f32(u.y >> 16u);
        const float w4 = ds41_bf16_to_f32(u.z & 0xffffu);
        const float w5 = ds41_bf16_to_f32(u.z >> 16u);
        const float w6 = ds41_bf16_to_f32(u.w & 0xffffu);
        const float w7 = ds41_bf16_to_f32(u.w >> 16u);
        #pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            const float4 *x4 = reinterpret_cast<const float4 *>(in + (size_t)t * cols);
            const float4 xa = x4[2u * i];
            const float4 xb = x4[2u * i + 1u];
            float a = acc[t];
            a = fmaf(w0, xa.x, a);
            a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a);
            a = fmaf(w3, xa.w, a);
            a = fmaf(w4, xb.x, a);
            a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a);
            a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = ds41_warp_sum32(acc[t]);
        if (lane == 0u) out[(size_t)t * rows + row] = acc[t];
    }
}

/* RDNA3.5 BF16 WMMA 64x64 k64 BF16 GEMM -> F32 (for compressor_kv/gate & output head prefill). */
__global__ __launch_bounds__(128)
void bf16_wmma_64x64_f32_kernel(float          *out,
                                const uint16_t *w_bf16,
                                const float    *in,
                                uint32_t        M,
                                uint32_t        N,
                                uint32_t        K)
{
#ifdef DS41_HAVE_GFX11_WMMA
    __shared__ __align__(16) ds41_bf16_t smA[64][72];
    __shared__ __align__(16) ds41_bf16_t smB[64][72];

    const uint32_t m_blk = blockIdx.x * 64u;
    const uint32_t n_blk = blockIdx.y * 64u;
    if (m_blk >= M || n_blk >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;
    const uint32_t wx = wid & 1u;

    ds41_f32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in_i = 0; in_i < 2; ++in_i)
            acc[im][in_i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ld_row = tid >> 1;
    const uint32_t ld_col = (tid & 1u) << 5;
    const uint32_t gm_row = m_blk + ld_row;
    const uint32_t gn_row = n_blk + ld_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);

    for (uint32_t k_blk = 0u; k_blk < K; k_blk += 64u) {
        const uint32_t k0 = k_blk + ld_col;
        if (gm_ok) {
            const float *src = in + (size_t)gm_row * K + k0;
            ds41_bf16_t *dst = &smA[ld_row][ld_col];
            #pragma unroll
            for (int i = 0; i < 32; ++i) dst[i] = static_cast<ds41_bf16_t>(src[i]);
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smA[ld_row][ld_col]);
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn_ok) {
            const uint4 *src = reinterpret_cast<const uint4 *>(w_bf16 + (size_t)gn_row * K + k0);
            uint4 *dst = reinterpret_cast<uint4 *>(&smB[ld_row][ld_col]);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smB[ld_row][ld_col]);
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            const ds41_bf16x16_t a0 = load_bf16x16_lds(&smA[wy * 32u + sub][kk]);
            const ds41_bf16x16_t a1 = load_bf16x16_lds(&smA[wy * 32u + 16u + sub][kk]);
            const ds41_bf16x16_t b0 = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
            const ds41_bf16x16_t b1 = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            #pragma unroll
            for (int in_i = 0; in_i < 2; ++in_i) {
                const uint32_t n_base = n_blk + wx * 32u + in_i * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) out[(size_t)m_row * N + c] = acc[im][in_i][i];
                }
            }
        }
    }
#else
    (void)out; (void)w_bf16; (void)in; (void)M; (void)N; (void)K;
#endif
}

/* ============================================================================
 * 4. Engram Dequant & Fused Gated HC Add
 * ============================================================================ */

__global__ void dequant_q8_0_f32_kernel(float *out, const uint8_t *in_q8, uint64_t n_blocks)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t b = idx >> 5;
    const uint32_t j = static_cast<uint32_t>(idx & 31u);
    if (b >= n_blocks) return;
    const uint8_t *blk = in_q8 + b * 34u;
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2);
    const float d = ds41_f16_bits_to_f32(d_bits);
    const int8_t q = static_cast<int8_t>(blk[2u + j]);
    out[idx] = d * static_cast<float>(q);
}

__global__ __launch_bounds__(256)
void engram_gate_add_kernel(float          *inpL,
                            const float    *kv,
                            const uint16_t *engram_k,
                            const uint16_t *engram_q,
                            uint32_t        T,
                            uint32_t        H,
                            float           rms_eps)
{
    /* One block per (hc, t): computes RMSNorm(key), RMSNorm(x), dot -> gate, adds gate*val. */
    const uint32_t hc = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (hc >= DS41_HC_MULT || t >= T) return;

    float *x_row = inpL + ((size_t)t * DS41_HC_MULT + hc) * H;
    const float *k_row = kv + (size_t)t * ((DS41_HC_MULT + 1u) * H) + (size_t)hc * H;
    const float *v_row = kv + (size_t)t * ((DS41_HC_MULT + 1u) * H) + (size_t)DS41_HC_MULT * H;
    const uint16_t *wk = engram_k + (size_t)hc * H;
    const uint16_t *wq = engram_q + (size_t)hc * H;

    float sx = 0.0f, sk = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float xv = x_row[d];
        const float kv_d = k_row[d];
        sx = fmaf(xv, xv, sx);
        sk = fmaf(kv_d, kv_d, sk);
    }
    sx = ds41_warp_sum32(sx);
    sk = ds41_warp_sum32(sk);
    __shared__ float swx[8], swk[8];
    if ((tid & 31u) == 0u) { swx[tid >> 5] = sx; swk[tid >> 5] = sk; }
    __syncthreads();
    if (tid == 0u) {
        float tx = 0.0f, tk = 0.0f;
        for (int i = 0; i < 8; ++i) { tx += swx[i]; tk += swk[i]; }
        swx[0] = rsqrtf(tx / static_cast<float>(H) + rms_eps);
        swk[0] = rsqrtf(tk / static_cast<float>(H) + rms_eps);
    }
    __syncthreads();
    const float inv_x = swx[0];
    const float inv_k = swk[0];

    float dot = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float qd = x_row[d] * inv_x * ds41_bf16_to_f32(wq[d]);
        const float kd = k_row[d] * inv_k * ds41_bf16_to_f32(wk[d]);
        dot = fmaf(qd, kd, dot);
    }
    dot = ds41_warp_sum32(dot);
    if ((tid & 31u) == 0u) swx[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += swx[i];
        s *= rsqrtf(static_cast<float>(H));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        swx[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
    }
    __syncthreads();
    const float gate = swx[0];
    for (uint32_t d = tid; d < H; d += 256u) {
        x_row[d] = fmaf(gate, v_row[d], x_row[d]);
    }
}

/* ============================================================================
 * 5. RoPE, Raw KV Write, Ratio-2 / Ratio-1 Compressors & Indexer Key Write
 * ============================================================================ */

__global__ void rope_norm_inplace_kernel(float         *x,
                                         const int32_t *pos_dev,
                                         int32_t        pos0,
                                         uint32_t       T,
                                         uint32_t       n_heads,
                                         uint32_t       head_dim,
                                         uint32_t       n_offs,
                                         uint32_t       n_dims,
                                         bool           forward,
                                         bool           is_yarn,
                                         float          corr0,
                                         float          corr1)
{
    /* 32 threads per (head, token): each handles one pair (2k, 2k+1) in [n_offs, n_offs + n_dims). */
    const uint32_t pair = threadIdx.x;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (pair * 2u >= n_dims || h >= n_heads || t >= T) return;

    const int32_t pos = pos_dev ? pos_dev[t] : (pos0 + static_cast<int32_t>(t));
    const int iw = static_cast<int>(pair * 2u);
    float c, s;
    ds41_rope_cos_sin(pos, iw, forward, is_yarn, corr0, corr1, c, s);

    float *row = x + ((size_t)t * n_heads + h) * head_dim + n_offs + pair * 2u;
    const float x0 = row[0];
    const float x1 = row[1];
    row[0] = x0 * c - x1 * s;
    row[1] = x0 * s + x1 * c;
}

__global__ void write_raw_kv_f16_kernel(uint16_t    *ring,
                                        const float *kv,
                                        uint32_t     pos0,
                                        uint32_t     T,
                                        uint32_t     ring_cap)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= DS41_ATTN_HEAD_DIM || t >= T) return;
    const uint32_t slot = (pos0 + t) % ring_cap;
    ring[(size_t)slot * DS41_ATTN_HEAD_DIM + d] = ds41_f32_to_f16_bits(kv[(size_t)t * DS41_ATTN_HEAD_DIM + d]);
}

template <bool CompactKV>
__global__ __launch_bounds__(256)
void compress_ratio2_kernel(void        *comp_kv_cache,
                            float       *latent_pre_out,
                            int32_t     *emit_pos_dev,
                            const float *carry_kv,
                            const float *carry_score,
                            const float *state_kv,
                            const float *state_score,
                            const float *comp_norm,
                            uint32_t     pos0,
                            uint32_t     n_emit,
                            float        rms_eps,
                            float        corr0,
                            float        corr1)
{
    const uint32_t bi = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bi >= n_emit) return;

    const uint32_t comp_row = (pos0 >> 1) + bi;
    const int32_t source_start = static_cast<int32_t>(comp_row * 2u);
    if (tid == 0u && emit_pos_dev) emit_pos_dev[bi] = source_start;

    /* Determine pointers for even token (source_start) and odd token (source_start + 1). */
    const bool use_carry = (bi == 0u && (pos0 & 1u) != 0u);
    const uint32_t t_odd = static_cast<uint32_t>(source_start + 1 - static_cast<int32_t>(pos0));
    const float *kv0 = use_carry ? carry_kv    : (state_kv    + (size_t)(t_odd - 1u) * DS41_ATTN_HEAD_DIM);
    const float *sc0 = use_carry ? carry_score : (state_score + (size_t)(t_odd - 1u) * DS41_ATTN_HEAD_DIM);
    const float *kv1 = state_kv    + (size_t)t_odd * DS41_ATTN_HEAD_DIM;
    const float *sc1 = state_score + (size_t)t_odd * DS41_ATTN_HEAD_DIM;

    __shared__ float pooled[DS41_ATTN_HEAD_DIM];
    float sq = 0.0f;
    for (uint32_t d = tid; d < DS41_ATTN_HEAD_DIM; d += 256u) {
        const float s0 = sc0[d];
        const float s1 = sc1[d];
        const float mx = fmaxf(s0, s1);
        const float e0 = expf(s0 - mx);
        const float e1 = expf(s1 - mx);
        const float inv = 1.0f / (e0 + e1);
        const float p = (e0 * inv) * kv0[d] + (e1 * inv) * kv1[d];
        pooled[d] = p;
        sq = fmaf(p, p, sq);
    }
    sq = ds41_warp_sum32(sq);
    __shared__ float sw[8];
    if ((tid & 31u) == 0u) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / static_cast<float>(DS41_ATTN_HEAD_DIM) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = sw[0];

    float *pre_dst = latent_pre_out + (size_t)bi * DS41_ATTN_HEAD_DIM;
    for (uint32_t d = tid; d < DS41_ATTN_HEAD_DIM; d += 256u) {
        const float v = pooled[d] * inv_rms * comp_norm[d];
        pooled[d] = v;
        pre_dst[d] = v;
    }
    __syncthreads();

    /* Apply forward YaRN RoPE on last 64 dims [448..511] at pos = source_start. */
    if (tid < 32u) {
        const int iw = static_cast<int>(tid * 2u);
        float c, s;
        ds41_rope_cos_sin(source_start, iw, true, true, corr0, corr1, c, s);
        const uint32_t d0 = DS41_ATTN_NOPE_DIM + tid * 2u;
        const float x0 = pooled[d0];
        const float x1 = pooled[d0 + 1u];
        pooled[d0]      = x0 * c - x1 * s;
        pooled[d0 + 1u] = x0 * s + x1 * c;
    }
    __syncthreads();

    if constexpr (!CompactKV) {
        uint16_t *dst = static_cast<uint16_t *>(comp_kv_cache) + (size_t)comp_row * DS41_ATTN_HEAD_DIM;
        for (uint32_t d = tid; d < DS41_ATTN_HEAD_DIM; d += 256u) {
            dst[d] = ds41_f32_to_f16_bits(pooled[d]);
        }
    } else {
        /* 8 blocks of 64 values -> 8 * 36 = 288 B NVFP4 row. */
        if (tid < 8u) {
            uint8_t *dst = static_cast<uint8_t *>(comp_kv_cache) + (size_t)comp_row * DS41_NVFP4_ROW_BYTES + tid * 36u;
            rd_store_nvfp4_blk64(pooled + tid * 64u, dst);
        }
    }
}

__global__ __launch_bounds__(256)
void save_ratio2_carry_kernel(float       *carry_kv,
                              float       *carry_score,
                              const float *state_kv_last,
                              const float *state_score_last)
{
    const uint32_t tid = threadIdx.x;
    for (uint32_t d = tid; d < DS41_ATTN_HEAD_DIM; d += 256u) {
        carry_kv[d] = state_kv_last[d];
        carry_score[d] = state_score_last[d];
    }
}

template <bool CompactKV>
__global__ __launch_bounds__(256)
void compress_ratio1_kernel(void        *comp_kv_cache,
                            float       *latent_pre_out,
                            const float *state_kv,
                            const float *comp_norm,
                            uint32_t     pos0,
                            uint32_t     T,
                            float        rms_eps,
                            float        corr0,
                            float        corr1)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (t >= T) return;
    const uint32_t row = pos0 + t;
    const float *src = state_kv + (size_t)t * DS41_ATTN_HEAD_DIM;

    __shared__ float buf[DS41_ATTN_HEAD_DIM];
    float sq = 0.0f;
    for (uint32_t d = tid; d < DS41_ATTN_HEAD_DIM; d += 256u) {
        const float v = src[d];
        buf[d] = v;
        sq = fmaf(v, v, sq);
    }
    sq = ds41_warp_sum32(sq);
    __shared__ float sw[8];
    if ((tid & 31u) == 0u) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / static_cast<float>(DS41_ATTN_HEAD_DIM) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = sw[0];

    float *pre_dst = latent_pre_out + (size_t)t * DS41_ATTN_HEAD_DIM;
    for (uint32_t d = tid; d < DS41_ATTN_HEAD_DIM; d += 256u) {
        const float v = buf[d] * inv_rms * comp_norm[d];
        buf[d] = v;
        pre_dst[d] = v;
    }
    __syncthreads();

    if (tid < 32u) {
        const int iw = static_cast<int>(tid * 2u);
        float c, s;
        ds41_rope_cos_sin(static_cast<int32_t>(row), iw, true, true, corr0, corr1, c, s);
        const uint32_t d0 = DS41_ATTN_NOPE_DIM + tid * 2u;
        const float x0 = buf[d0];
        const float x1 = buf[d0 + 1u];
        buf[d0]      = x0 * c - x1 * s;
        buf[d0 + 1u] = x0 * s + x1 * c;
    }
    __syncthreads();

    if constexpr (!CompactKV) {
        uint16_t *dst = static_cast<uint16_t *>(comp_kv_cache) + (size_t)row * DS41_ATTN_HEAD_DIM;
        for (uint32_t d = tid; d < DS41_ATTN_HEAD_DIM; d += 256u) {
            dst[d] = ds41_f32_to_f16_bits(buf[d]);
        }
    } else {
        if (tid < 8u) {
            uint8_t *dst = static_cast<uint8_t *>(comp_kv_cache) + (size_t)row * DS41_NVFP4_ROW_BYTES + tid * 36u;
            rd_store_nvfp4_blk64(buf + tid * 64u, dst);
        }
    }
}

template <bool CompactKV>
__global__ __launch_bounds__(128)
void write_idx_k_kernel(void          *idx_k_cache,
                        const float   *idx_k_raw,
                        const float   *k_norm,
                        const int32_t *pos_dev,
                        int32_t        pos0,
                        uint32_t       first_row,
                        uint32_t       n_emit,
                        float          rms_eps,
                        float          corr0,
                        float          corr1)
{
    const uint32_t i = blockIdx.x;
    const uint32_t tid = threadIdx.x; /* 0..127 -> 1 dim per thread */
    if (i >= n_emit) return;
    const uint32_t dst_row = first_row + i;
    const int32_t pos = pos_dev ? pos_dev[i] : (pos0 + static_cast<int32_t>(i));

    const float v = idx_k_raw[(size_t)i * DS41_INDEX_HEAD_DIM + tid];
    float sq = ds41_warp_sum32(v * v);
    __shared__ float sw[4];
    __shared__ float buf[DS41_INDEX_HEAD_DIM];
    if ((tid & 31u) == 0u) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0u) {
        sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / static_cast<float>(DS41_INDEX_HEAD_DIM) + rms_eps);
    }
    __syncthreads();
    buf[tid] = v * sw[0] * k_norm[tid];
    __syncthreads();

    if (tid < 32u) {
        const int iw = static_cast<int>(tid * 2u);
        float c, s;
        ds41_rope_cos_sin(pos, iw, true, true, corr0, corr1, c, s);
        const uint32_t d0 = 64u + tid * 2u;
        const float x0 = buf[d0];
        const float x1 = buf[d0 + 1u];
        buf[d0]      = x0 * c - x1 * s;
        buf[d0 + 1u] = x0 * s + x1 * c;
    }
    __syncthreads();

    if constexpr (!CompactKV) {
        uint16_t *dst = static_cast<uint16_t *>(idx_k_cache) + (size_t)dst_row * DS41_INDEX_HEAD_DIM;
        dst[tid] = ds41_f32_to_f16_bits(buf[tid]);
    } else {
        if (tid < 4u) {
            uint8_t *dst = static_cast<uint8_t *>(idx_k_cache) + (size_t)dst_row * DS41_MXFP4_IK_BYTES + tid * 17u;
            rd_store_mxfp4_blk32(buf + tid * 32u, dst);
        }
    }
}

/* ============================================================================
 * 6. Two-Level Hierarchical Lightning Indexer + Deterministic Wave32 Radix Top-K
 * ============================================================================ */

template <bool CompactKV>
static __device__ __forceinline__ void lid_load_k128(const void *k_cache, uint32_t row, float4 (&kr)[32])
{
    if constexpr (!CompactKV) {
        const __half2 *kp = reinterpret_cast<const __half2 *>(
            static_cast<const uint8_t *>(k_cache) + (size_t)row * DS41_FP16_IK_BYTES);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const __half2 a = kp[2 * j];
            const __half2 b = kp[2 * j + 1];
            kr[j] = make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
        }
    } else {
        /* 68 B MXFP4 row (4-byte aligned): 17 dwords, exact lightning-indexer.cu decode. */
        const uint32_t *kw = reinterpret_cast<const uint32_t *>(
            static_cast<const uint8_t *>(k_cache) + (size_t)row * DS41_MXFP4_IK_BYTES);
        uint32_t w[17];
        #pragma unroll
        for (int i = 0; i < 17; ++i) w[i] = kw[i];
        float sc[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            sc[b] = rd_e8m0_value((w[(17 * b) / 4] >> (8 * ((17 * b) % 4))) & 0xFFu);
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float v[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int e = 4 * j + c;
                const int p = e & 31;
                const int bi = 17 * (e >> 5) + 1 + (p < 16 ? p : p - 16);
                const uint32_t byte = (w[bi >> 2] >> (8 * (bi & 3))) & 0xFFu;
                const uint32_t code = (p < 16) ? (byte & 0xFu) : (byte >> 4u);
                const uint32_t m = code & 7u;
                const float a = static_cast<float>((0xC8643210u >> (4u * m)) & 0xFu) * 0.5f;
                v[c] = (((code & 8u) && m != 0u) ? -a : a) * sc[e >> 5];
            }
            kr[j] = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

typedef const __attribute__((address_space(4))) float ds41_c_float;

static __device__ __forceinline__ float lid_score_keyrow_scalar_q(
    const float4 (&kr)[32], const float *q_tok, const float *w_tok)
{
    float score = 0.0f;
    for (int h = 0; h < 32; ++h) {
        float r[32];
        ds41_c_float *qh = (ds41_c_float *)(q_tok + h * 128);
        #pragma unroll
        for (int j0 = 0; j0 < 32; j0 += 8) {
            float4 qc[8];
            #pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int o = 4 * (j0 + jj);
                qc[jj] = make_float4(qh[o], qh[o + 1], qh[o + 2], qh[o + 3]);
            }
            #pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int j = j0 + jj;
                float qk = qc[jj].x * kr[j].x;
                qk = fmaf(qc[jj].y, kr[j].y, qk);
                qk = fmaf(qc[jj].z, kr[j].z, qk);
                qk = fmaf(qc[jj].w, kr[j].w, qk);
                r[j] = qk;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int j = 0; j < off; ++j) r[j] += r[j + off];
        }
        const float sum = (r[0] > 0.0f) ? r[0] : 0.0f;
        /* Exact scaling by 1 / sqrt(32 * 128) = 1 / 64 (power of two: bit-exact). */
        const float wh = ((ds41_c_float *)w_tok)[h] * 0.015625f;
        score = fmaf(sum, wh, score);
    }
    return score;
}

/* One thread per key row, walking up to 16 query tokens while keeping key in VGPRs. */
template <bool CompactKV>
__global__ __launch_bounds__(256)
void indexer_score_dense_kernel(float       *scores,
                                const float *q,
                                const void  *k_cache,
                                const float *w,
                                uint32_t     pos0,
                                uint32_t     T,
                                uint32_t     n_comp,
                                uint32_t     ratio)
{
    const uint32_t j = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 16u;
    const uint32_t t1 = (t0 + 16u < T) ? (t0 + 16u) : T;
    const bool live = (j < n_comp);

    float4 kr[32];
    if (live) {
        lid_load_k128<CompactKV>(k_cache, j, kr);
    } else {
        #pragma unroll
        for (int i = 0; i < 32; ++i) kr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t n_vis = (pos0 + t + 1u) / ratio;
        const float sc = lid_score_keyrow_scalar_q(kr, q + (size_t)t * DS41_INDEX_Q_DIM, w + (size_t)t * DS41_INDEX_HEADS);
        if (live) {
            scores[(size_t)t * n_comp + j] = (j < n_vis) ? sc : -INFINITY;
        }
    }
}

static __device__ __forceinline__ uint32_t float_to_order_u32(float f)
{
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

/* Deterministic 4-pass 8-bit MSB radix top-K (1 block of 256 threads per row).
 * Selects exact top `k_out` columns by (score DESC, col ASC) and outputs them
 * in strictly ascending column order (zero extra sort needed!). */
__global__ __launch_bounds__(256)
void topk_rows_radix_kernel(int32_t     *out_idx,
                            const float *scores,
                            uint32_t     T,
                            uint32_t     ncols,
                            uint32_t     k_out)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= T) return;

    int32_t *dst = out_idx + (size_t)row * k_out;
    if (ncols <= k_out) {
        for (uint32_t i = tid; i < k_out; i += 256u) {
            dst[i] = (i < ncols) ? static_cast<int32_t>(i) : -1;
        }
        return;
    }

    const float *sr = scores + (size_t)row * ncols;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ uint32_t s_rem;

    if (tid == 0u) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_rem = k_out;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t pval = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        hist[tid] = 0u;
        __syncthreads();

        for (uint32_t j = tid; j < ncols; j += 256u) {
            const uint32_t key = float_to_order_u32(sr[j]);
            if ((key & pmask) == pval) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = s_rem;
            uint32_t tb = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = hist[b];
                if (cnt >= rem) {
                    tb = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix_val = pval | (tb << shift);
            s_prefix_mask = pmask | (0xFFu << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix_val;
    const uint32_t eq_needed = s_rem;

    /* Chunk-ascending single pass collecting (key > thresh) and first `eq_needed` (key == thresh)
     * in exact ascending column order! */
    __shared__ uint32_t warp_eq[8];
    __shared__ uint32_t warp_out[8];
    __shared__ uint32_t base_eq;
    __shared__ uint32_t base_out;

    if (tid == 0u) { base_eq = 0u; base_out = 0u; }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    for (uint32_t j0 = 0u; j0 < ncols; j0 += 256u) {
        const uint32_t j = j0 + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (j < ncols) {
            const uint32_t key = float_to_order_u32(sr[j]);
            is_gt = (key > thresh) ? 1u : 0u;
            is_eq = (key == thresh) ? 1u : 0u;
        }

        /* Prefix scan for is_eq first so we know which eq elements are selected. */
        uint32_t eq_incl = is_eq;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(eq_incl, off, 32);
            if (lane >= static_cast<uint32_t>(off)) eq_incl += v;
        }
        if (lane == 31u) warp_eq[warp] = eq_incl;
        __syncthreads();

        uint32_t eq_warp_off = 0u, eq_chunk_tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) eq_warp_off += warp_eq[w];
            eq_chunk_tot += warp_eq[w];
        }
        const uint32_t eq_rank = base_eq + eq_warp_off + eq_incl - is_eq;
        const uint32_t is_sel = (is_gt || (is_eq && eq_rank < eq_needed)) ? 1u : 0u;

        /* Prefix scan for is_sel to emit selected column indices in strictly ascending j order! */
        uint32_t out_incl = is_sel;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(out_incl, off, 32);
            if (lane >= static_cast<uint32_t>(off)) out_incl += v;
        }
        if (lane == 31u) warp_out[warp] = out_incl;
        __syncthreads();

        uint32_t out_warp_off = 0u, out_chunk_tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) out_warp_off += warp_out[w];
            out_chunk_tot += warp_out[w];
        }
        const uint32_t out_pos = base_out + out_warp_off + out_incl - is_sel;
        if (is_sel && out_pos < k_out) {
            dst[out_pos] = static_cast<int32_t>(j);
        }
        __syncthreads();

        if (tid == 0u) {
            base_eq += eq_chunk_tot;
            base_out += out_chunk_tot;
        }
        __syncthreads();
    }
}

/* Stage 1 of bit-exact 2-stage block-parallel radix top-K:
 * Grid = (P, T), Block = (256). Each block processes contiguous slice [c0, c1) of row `row`
 * (guaranteed clen >= k_out), emitting local top-`k_out` (score, orig_col) in strictly ascending
 * orig_col order so concatenated chunks [0..P-1] preserve exact global tie-break order! */
__global__ __launch_bounds__(256)
void topk_chunk_radix_kernel(float       *stage_scores,
                             int32_t     *stage_cols,
                             const float *scores,
                             uint32_t     T,
                             uint32_t     ncols,
                             uint32_t     k_out,
                             uint32_t     P)
{
    const uint32_t p = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (p >= P || row >= T) return;

    const uint32_t c0 = static_cast<uint32_t>((static_cast<uint64_t>(p) * ncols) / P);
    const uint32_t c1 = static_cast<uint32_t>((static_cast<uint64_t>(p + 1u) * ncols) / P);
    const uint32_t clen = c1 - c0;
    const float *sr = scores + (size_t)row * ncols + c0;
    const size_t dst_off = ((size_t)row * P + p) * k_out;
    float   *dst_sc  = stage_scores + dst_off;
    int32_t *dst_col = stage_cols + dst_off;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ uint32_t s_rem;

    if (tid == 0u) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_rem = k_out;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t pval = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        hist[tid] = 0u;
        __syncthreads();

        for (uint32_t j = tid; j < clen; j += 256u) {
            const uint32_t key = float_to_order_u32(sr[j]);
            if ((key & pmask) == pval) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = s_rem;
            uint32_t tb = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = hist[b];
                if (cnt >= rem) {
                    tb = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix_val = pval | (tb << shift);
            s_prefix_mask = pmask | (0xFFu << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix_val;
    const uint32_t eq_needed = s_rem;

    __shared__ uint32_t warp_eq[8];
    __shared__ uint32_t warp_out[8];
    __shared__ uint32_t base_eq;
    __shared__ uint32_t base_out;

    if (tid == 0u) { base_eq = 0u; base_out = 0u; }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    for (uint32_t j0 = 0u; j0 < clen; j0 += 256u) {
        const uint32_t j = j0 + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        float val = -INFINITY;
        if (j < clen) {
            val = sr[j];
            const uint32_t key = float_to_order_u32(val);
            is_gt = (key > thresh) ? 1u : 0u;
            is_eq = (key == thresh) ? 1u : 0u;
        }

        uint32_t eq_incl = is_eq;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(eq_incl, off, 32);
            if (lane >= static_cast<uint32_t>(off)) eq_incl += v;
        }
        if (lane == 31u) warp_eq[warp] = eq_incl;
        __syncthreads();

        uint32_t eq_warp_off = 0u, eq_chunk_tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) eq_warp_off += warp_eq[w];
            eq_chunk_tot += warp_eq[w];
        }
        const uint32_t eq_rank = base_eq + eq_warp_off + eq_incl - is_eq;
        const uint32_t is_sel = (is_gt || (is_eq && eq_rank < eq_needed)) ? 1u : 0u;

        uint32_t out_incl = is_sel;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(out_incl, off, 32);
            if (lane >= static_cast<uint32_t>(off)) out_incl += v;
        }
        if (lane == 31u) warp_out[warp] = out_incl;
        __syncthreads();

        uint32_t out_warp_off = 0u, out_chunk_tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) out_warp_off += warp_out[w];
            out_chunk_tot += warp_out[w];
        }
        const uint32_t out_pos = base_out + out_warp_off + out_incl - is_sel;
        if (is_sel && out_pos < k_out) {
            dst_sc[out_pos] = val;
            dst_col[out_pos] = static_cast<int32_t>(c0 + j);
        }
        __syncthreads();

        if (tid == 0u) {
            base_eq += eq_chunk_tot;
            base_out += out_chunk_tot;
        }
        __syncthreads();
    }
}

/* Stage 2 of bit-exact 2-stage radix top-K:
 * Grid = (T), Block = (256). Merges M = P * k_out pre-ordered candidates into exact global top-`k_out`. */
__global__ __launch_bounds__(256)
void topk_merge_radix_kernel(int32_t       *out_idx,
                             const float   *stage_scores,
                             const int32_t *stage_cols,
                             uint32_t       T,
                             uint32_t       M,
                             uint32_t       k_out)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= T) return;

    int32_t *dst = out_idx + (size_t)row * k_out;
    const float   *sr   = stage_scores + (size_t)row * M;
    const int32_t *cols = stage_cols   + (size_t)row * M;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ uint32_t s_rem;

    if (tid == 0u) {
        s_prefix_val = 0u;
        s_prefix_mask = 0u;
        s_rem = k_out;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t pval = s_prefix_val;
        const uint32_t pmask = s_prefix_mask;
        hist[tid] = 0u;
        __syncthreads();

        for (uint32_t j = tid; j < M; j += 256u) {
            const uint32_t key = float_to_order_u32(sr[j]);
            if ((key & pmask) == pval) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = s_rem;
            uint32_t tb = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = hist[b];
                if (cnt >= rem) {
                    tb = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix_val = pval | (tb << shift);
            s_prefix_mask = pmask | (0xFFu << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix_val;
    const uint32_t eq_needed = s_rem;

    __shared__ uint32_t warp_eq[8];
    __shared__ uint32_t warp_out[8];
    __shared__ uint32_t base_eq;
    __shared__ uint32_t base_out;

    if (tid == 0u) { base_eq = 0u; base_out = 0u; }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    for (uint32_t j0 = 0u; j0 < M; j0 += 256u) {
        const uint32_t j = j0 + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (j < M) {
            const uint32_t key = float_to_order_u32(sr[j]);
            is_gt = (key > thresh) ? 1u : 0u;
            is_eq = (key == thresh) ? 1u : 0u;
        }

        uint32_t eq_incl = is_eq;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(eq_incl, off, 32);
            if (lane >= static_cast<uint32_t>(off)) eq_incl += v;
        }
        if (lane == 31u) warp_eq[warp] = eq_incl;
        __syncthreads();

        uint32_t eq_warp_off = 0u, eq_chunk_tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) eq_warp_off += warp_eq[w];
            eq_chunk_tot += warp_eq[w];
        }
        const uint32_t eq_rank = base_eq + eq_warp_off + eq_incl - is_eq;
        const uint32_t is_sel = (is_gt || (is_eq && eq_rank < eq_needed)) ? 1u : 0u;

        uint32_t out_incl = is_sel;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up(out_incl, off, 32);
            if (lane >= static_cast<uint32_t>(off)) out_incl += v;
        }
        if (lane == 31u) warp_out[warp] = out_incl;
        __syncthreads();

        uint32_t out_warp_off = 0u, out_chunk_tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) out_warp_off += warp_out[w];
            out_chunk_tot += warp_out[w];
        }
        const uint32_t out_pos = base_out + out_warp_off + out_incl - is_sel;
        if (is_sel && out_pos < k_out) {
            dst[out_pos] = cols[j];
        }
        __syncthreads();

        if (tid == 0u) {
            base_eq += eq_chunk_tot;
            base_out += out_chunk_tot;
        }
        __syncthreads();
    }
}

__global__ void cand_pool_and_pin_kernel(float       *blk_scores,
                                         const float *scores,
                                         uint32_t     pos0,
                                         uint32_t     T,
                                         uint32_t     n_comp,
                                         uint32_t     n_blk)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (b >= n_blk || t >= T) return;

    const float *sr = scores + (size_t)t * n_comp;
    const uint32_t p0 = b * DS41_CANDIDATE_BLOCK_SIZE;
    float mx = -INFINITY;
    #pragma unroll
    for (uint32_t k = 0u; k < DS41_CANDIDATE_BLOCK_SIZE; ++k) {
        if (p0 + k < n_comp) mx = fmaxf(mx, sr[p0 + k]);
    }
    const uint32_t pos = pos0 + t;
    const uint32_t pin_blk = pos / DS41_CANDIDATE_BLOCK_SIZE; /* newest visible block (ratio=1) */
    if (b == pin_blk) mx += 1e30f;
    blk_scores[(size_t)t * n_blk + b] = mx;
}

template <bool CompactKV>
__global__ __launch_bounds__(256)
void indexer_cand_score_kernel(float         *cand_scores,
                               const float   *q,
                               const void    *k_cache,
                               const float   *w,
                               const int32_t *cand_blocks,
                               uint32_t       pos0,
                               uint32_t       T,
                               uint32_t       n_comp,
                               uint32_t       n_keep)
{
    const uint32_t n_cand = n_keep * DS41_CANDIDATE_BLOCK_SIZE;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= n_cand || t >= T) return;

    const int32_t blk = cand_blocks[(size_t)t * n_keep + (c / DS41_CANDIDATE_BLOCK_SIZE)];
    const uint32_t pos_k = (blk >= 0) ? (static_cast<uint32_t>(blk) * DS41_CANDIDATE_BLOCK_SIZE + (c % DS41_CANDIDATE_BLOCK_SIZE)) : UINT32_MAX;
    const uint32_t n_vis = pos0 + t + 1u; /* ratio = 1 */
    const bool live = (blk >= 0 && pos_k < n_comp && pos_k < n_vis);

    float4 kr[32];
    if (live) {
        lid_load_k128<CompactKV>(k_cache, pos_k, kr);
    } else {
        #pragma unroll
        for (int i = 0; i < 32; ++i) kr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const float sc = lid_score_keyrow_scalar_q(kr, q + (size_t)t * DS41_INDEX_Q_DIM, w + (size_t)t * DS41_INDEX_HEADS);
    cand_scores[(size_t)t * n_cand + c] = live ? sc : -INFINITY;
}

__global__ void indexer_cand_map_kernel(int32_t       *out_idx,
                                        const int32_t *local_idx,
                                        const float   *cand_scores,
                                        const int32_t *cand_blocks,
                                        uint32_t       T,
                                        uint32_t       n_keep,
                                        uint32_t       k_out)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= k_out || t >= T) return;
    const uint32_t n_cand = n_keep * DS41_CANDIDATE_BLOCK_SIZE;
    const int32_t c = local_idx[(size_t)t * k_out + i];
    if (c < 0 || static_cast<uint32_t>(c) >= n_cand || cand_scores[(size_t)t * n_cand + c] == -INFINITY) {
        out_idx[(size_t)t * k_out + i] = -1;
        return;
    }
    const int32_t blk = cand_blocks[(size_t)t * n_keep + (static_cast<uint32_t>(c) / DS41_CANDIDATE_BLOCK_SIZE)];
    out_idx[(size_t)t * k_out + i] = (blk >= 0)
        ? static_cast<int32_t>(static_cast<uint32_t>(blk) * DS41_CANDIDATE_BLOCK_SIZE + (static_cast<uint32_t>(c) % DS41_CANDIDATE_BLOCK_SIZE))
        : -1;
}

/* ============================================================================
 * 7. CSA2 + SWA Sparse Attention (64 Q / 1 KV / D=512 / sinks[64])
 *    Exact port of sparse-attn.cu F32 split-K (T <= 16) + WMMA F16 (T > 16)
 * ============================================================================ */

template <bool CompactKV, int HPB>
__global__ __launch_bounds__(32 * HPB, 1)
void sparse_attn_f32_splitk_kernel(const float    * __restrict__ q,
                                   const uint16_t * __restrict__ raw_kv_ring,
                                   uint32_t        raw_ring_cap,
                                   uint32_t        raw_valid_from,
                                   const void     * __restrict__ comp_kv,
                                   const int32_t  * __restrict__ topk_idx,
                                   uint32_t        k_sel,
                                   uint32_t        pos0,
                                   uint32_t        ratio,
                                   uint32_t        sel_per_split,
                                   float          * __restrict__ part,
                                   float           scale)
{
    constexpr int D = 512;
    constexpr int TR = 32;
    constexpr int DPL = 16; /* 512 / 32 */
    constexpr int KP = D + 8;

    const int lane = threadIdx.x;
    const int w = threadIdx.y;
    const int tid = w * 32 + lane;
    const uint32_t h = blockIdx.x * HPB + w;
    const uint32_t t = blockIdx.y;
    const uint32_t z = blockIdx.z;

    const uint32_t pos = pos0 + t;
    uint32_t raw_start = (pos >= DS41_ATTN_SWA_WINDOW - 1u) ? (pos - (DS41_ATTN_SWA_WINDOW - 1u)) : 0u;
    if (raw_start < raw_valid_from) raw_start = raw_valid_from;
    const uint32_t n_raw = (pos >= raw_start) ? (pos - raw_start + 1u) : 0u; /* 0..128 */
    const uint32_t n_vis = (ratio > 0u) ? ((pos + 1u) / ratio) : 0u;
    const uint32_t n_comp_slots = (ratio > 0u && comp_kv) ? (topk_idx ? k_sel : n_vis) : 0u;
    const uint32_t n_tot = n_raw + n_comp_slots;
    const uint32_t s0 = z * sel_per_split;
    const uint32_t s1 = (s0 + sel_per_split < n_tot) ? (s0 + sel_per_split) : n_tot;

    __shared__ __half kt[TR][KP];
    __shared__ const uint8_t *rowp[TR];
    __shared__ bool rowq[TR];

    float qv[DPL];
    const float *qh = q + ((size_t)t * DS41_ATTN_Q_HEADS + h) * D + lane * DPL;
    #pragma unroll
    for (int i = 0; i < DPL; ++i) qv[i] = qh[i];

    float o[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; ++i) o[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int32_t *idt = topk_idx ? (topk_idx + (size_t)t * k_sel) : nullptr;
    const size_t comp_stride = CompactKV ? DS41_NVFP4_ROW_BYTES : DS41_FP16_ROW_BYTES;

    for (uint32_t kb = s0; kb < s1; kb += TR) {
        bool slot_live = false;
        if (w == 0) {
            const uint32_t j = kb + lane;
            const uint8_t *rp = nullptr;
            bool from_comp = false;
            if (j < s1 && j < n_raw) {
                const uint32_t slot = (raw_start + j) % raw_ring_cap;
                rp = reinterpret_cast<const uint8_t *>(raw_kv_ring + (size_t)slot * D);
            } else if (j < s1) {
                const uint32_t cs = j - n_raw;
                const int32_t rj = idt ? idt[cs] : static_cast<int32_t>(cs);
                if (rj >= 0 && static_cast<uint32_t>(rj) < n_vis) {
                    rp = static_cast<const uint8_t *>(comp_kv) + (size_t)rj * comp_stride;
                    from_comp = true;
                }
            }
            rowp[lane] = rp;
            rowq[lane] = from_comp;
            slot_live = (rp != nullptr);
        }
        if (!__syncthreads_or(slot_live)) continue;

        /* Stage 32 rows x 64 uint4 chunks into LDS as FP16. */
        for (int e = tid; e < TR * 64; e += 32 * HPB) {
            const int r = e >> 6;
            const int c = e & 63;
            const uint8_t *rp = rowp[r];
            uint4 v;
            if (!rp) {
                v = make_uint4(0u, 0u, 0u, 0u);
            } else if (CompactKV && rowq[r]) {
                v = nvfp4_load8_f16(rp, c);
            } else {
                v = reinterpret_cast<const uint4 *>(rp)[c];
            }
            *reinterpret_cast<uint4 *>(&kt[r][8 * c]) = v;
        }
        __syncthreads();

        float s = -INFINITY;
        #pragma unroll 4
        for (int r = 0; r < TR; ++r) {
            const __half *kr = &kt[r][lane * DPL];
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL; ++i) acc = fmaf(qv[i], __half2float(kr[i]), acc);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += ds41_dpp_xor(acc, off);
            if (lane == r) {
                s = rowp[r] ? (acc * scale) : -INFINITY;
            }
        }

        float mx = s;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, ds41_dpp_xor(mx, off));
        const float m_new = fmaxf(m, mx);
        float alpha = 1.0f;
        float p = 0.0f;
        if (m_new != -INFINITY) {
            alpha = expf(m - m_new);
            p = expf(s - m_new);
        }
        float ps = p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ps += ds41_dpp_xor(ps, off);
        l = l * alpha + ps;
        m = m_new;

        #pragma unroll
        for (int i = 0; i < DPL; ++i) o[i] *= alpha;
        #pragma unroll 4
        for (int r = 0; r < TR; ++r) {
            const float pr = ds41_dpp_bcast(p, r);
            const __half *kr = &kt[r][lane * DPL];
            #pragma unroll
            for (int i = 0; i < DPL; ++i) o[i] = fmaf(pr, __half2float(kr[i]), o[i]);
        }
        __syncthreads();
    }

    float *pp = part + (((size_t)t * DS41_ATTN_Q_HEADS + h) * gridDim.z + z) * (D + 2);
    if (lane == 0) {
        pp[0] = m;
        pp[1] = l;
    }
    #pragma unroll
    for (int i = 0; i < DPL; ++i) pp[2 + lane * DPL + i] = o[i];
}

__global__ __launch_bounds__(128)
void sparse_attn_f32_merge_kernel(const float * __restrict__ part,
                                  int          nsplit,
                                  const float * __restrict__ sinks,
                                  float       * __restrict__ dst)
{
    constexpr int D = 512;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const float *pp = part + ((size_t)t * DS41_ATTN_Q_HEADS + h) * nsplit * (D + 2);
    __shared__ float wz_sh[32];
    __shared__ float M_sh;

    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int z = 0; z < nsplit; ++z) M = fmaxf(M, pp[z * (D + 2)]);
        M_sh = M;
    }
    __syncthreads();
    const float M = M_sh;
    for (int z = threadIdx.x; z < nsplit; z += 128) {
        wz_sh[z] = (M != -INFINITY) ? expf(pp[z * (D + 2)] - M) : 0.0f;
    }
    __syncthreads();

    float *out = dst + ((size_t)t * DS41_ATTN_Q_HEADS + h) * D;
    for (int d = threadIdx.x; d < D; d += 128) {
        float L = 0.0f, O = 0.0f;
        if (M != -INFINITY) {
            for (int z = 0; z < nsplit; ++z) {
                const float wz = wz_sh[z];
                if (wz != 0.0f) {
                    L = fmaf(wz, pp[z * (D + 2) + 1], L);
                    O = fmaf(wz, pp[z * (D + 2) + 2 + d], O);
                }
            }
            if (sinks) L += expf(sinks[h] - M);
        }
        out[d] = (L > 0.0f) ? (O / L) : 0.0f;
    }
}

/* RDNA3.5 WMMA F16 Sparse Attention for prefill (T > 16): 1 block = (16 heads, 1 token), 4 warps. */
template <bool CompactKV>
__global__ __launch_bounds__(128, 1)
void sparse_attn_wmma_kernel(const float    * __restrict__ q,
                             const uint16_t * __restrict__ raw_kv_ring,
                             uint32_t        raw_ring_cap,
                             uint32_t        raw_valid_from,
                             const void     * __restrict__ comp_kv,
                             const int32_t  * __restrict__ topk_idx,
                             uint32_t        k_sel,
                             const float    * __restrict__ sinks,
                             float          * __restrict__ dst,
                             uint32_t        pos0,
                             uint32_t        ratio,
                             float           scale)
{
#ifdef DS41_HAVE_GFX11_WMMA
    constexpr int NW = 4; /* 512 / 128 */
    constexpr int KP = 128 + 8;

    const int lane = threadIdx.x;
    const int w = threadIdx.y;
    const int c = lane & 15;
    const int hi = lane >> 4;
    const uint32_t h0 = blockIdx.x * 16u;
    const uint32_t t = blockIdx.y;

    const uint32_t pos = pos0 + t;
    uint32_t raw_start = (pos >= DS41_ATTN_SWA_WINDOW - 1u) ? (pos - (DS41_ATTN_SWA_WINDOW - 1u)) : 0u;
    if (raw_start < raw_valid_from) raw_start = raw_valid_from;
    const uint32_t n_raw = (pos >= raw_start) ? (pos - raw_start + 1u) : 0u;
    const uint32_t n_vis = (ratio > 0u) ? ((pos + 1u) / ratio) : 0u;
    const uint32_t n_comp_slots = (ratio > 0u && comp_kv) ? (topk_idx ? k_sel : n_vis) : 0u;
    const uint32_t n_tot = n_raw + n_comp_slots;

    __shared__ _Float16 kt[NW][16][KP];
    __shared__ float sp[2][NW][32][8];
    __shared__ float bias[2][16];

    ds41_f16x16_t qb[8];
    {
        const float4 *qh = reinterpret_cast<const float4 *>(
            q + ((size_t)t * DS41_ATTN_Q_HEADS + (h0 + c)) * DS41_ATTN_HEAD_DIM) + 32 * w;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float4 f = qh[4 * s + u];
                qb[s][4 * u + 0] = (_Float16)f.x;
                qb[s][4 * u + 1] = (_Float16)f.y;
                qb[s][4 * u + 2] = (_Float16)f.z;
                qb[s][4 * u + 3] = (_Float16)f.w;
            }
        }
    }

    ds41_f32x8_t o[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) o[n] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY;
    float l = 0.0f;

    const int32_t *idt = topk_idx ? (topk_idx + (size_t)t * k_sel) : nullptr;
    const size_t comp_stride = CompactKV ? DS41_NVFP4_ROW_BYTES : DS41_FP16_ROW_BYTES;

    int it = 0;
    for (uint32_t kb = 0u; kb < n_tot; kb += 16u, ++it) {
        const int b = it & 1;
        const uint32_t j = kb + c;
        const uint8_t *rp = nullptr;
        bool from_comp = false;
        if (j < n_raw) {
            const uint32_t slot = (raw_start + j) % raw_ring_cap;
            rp = reinterpret_cast<const uint8_t *>(raw_kv_ring + (size_t)slot * DS41_ATTN_HEAD_DIM);
        } else if (j < n_tot) {
            const uint32_t cs = j - n_raw;
            const int32_t rj = idt ? idt[cs] : static_cast<int32_t>(cs);
            if (rj >= 0 && static_cast<uint32_t>(rj) < n_vis) {
                rp = static_cast<const uint8_t *>(comp_kv) + (size_t)rj * comp_stride;
                from_comp = true;
            }
        }
        const bool dead = (rp == nullptr);
        if (__ballot(!dead) == 0u) continue;
        if (w == 0 && hi == 0) bias[b][c] = dead ? -INFINITY : 0.0f;

        ds41_f32x8_t sacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint4 *kr = dead ? nullptr : reinterpret_cast<const uint4 *>(rp + 256 * w);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            ds41_f16x16_t a;
            uint4 *av = reinterpret_cast<uint4 *>(&a);
            if (!dead) {
                if (CompactKV && from_comp) {
                    av[0] = nvfp4_load8_f16(rp, 16 * w + 2 * s + 0);
                    av[1] = nvfp4_load8_f16(rp, 16 * w + 2 * s + 1);
                } else {
                    av[0] = kr[2 * s + 0];
                    av[1] = kr[2 * s + 1];
                }
            } else {
                av[0] = make_uint4(0u, 0u, 0u, 0u);
                av[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (hi == 0) {
                uint4 *dstv = reinterpret_cast<uint4 *>(&kt[w][c][16 * s]);
                dstv[0] = av[0];
                dstv[1] = av[1];
            }
            sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, qb[s], sacc);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) sp[b][w][lane][r] = sacc[r];
        __syncthreads();

        float sv[8];
        float mx = -INFINITY;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v = sp[b][0][lane][r] + sp[b][1][lane][r] + sp[b][2][lane][r] + sp[b][3][lane][r];
            sv[r] = v * scale + bias[b][2 * r + hi];
            mx = fmaxf(mx, sv[r]);
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float m_new = fmaxf(m, mx);
        float alpha = 1.0f;
        float p[8];
        float ps = 0.0f;
        if (m_new == -INFINITY) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) p[r] = 0.0f;
        } else {
            alpha = expf(m - m_new);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                p[r] = expf(sv[r] - m_new);
                ps += p[r];
            }
        }
        ps += __shfl_xor(ps, 16, 32);
        l = l * alpha + ps;
        m = m_new;

        ds41_f16x16_t pb;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float other = __shfl_xor(p[r], 16, 32);
            pb[2 * r + hi]     = (_Float16)p[r];
            pb[2 * r + 1 - hi] = (_Float16)other;
        }

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            ds41_f16x16_t va;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) va[kk] = kt[w][kk][16 * n + c];
            #pragma unroll
            for (int r = 0; r < 8; ++r) o[n][r] *= alpha;
            o[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, pb, o[n]);
        }
        __syncthreads();
    }

    if (sinks && m != -INFINITY) l += expf(sinks[h0 + c] - m);
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float *out = dst + ((size_t)t * DS41_ATTN_Q_HEADS + (h0 + c)) * DS41_ATTN_HEAD_DIM + 128 * w;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            out[16 * n + 2 * r + hi] = o[n][r] * inv;
        }
    }
#else
    (void)q; (void)raw_kv_ring; (void)raw_ring_cap; (void)raw_valid_from; (void)comp_kv; (void)topk_idx;
    (void)k_sel; (void)sinks; (void)dst; (void)pos0; (void)ratio; (void)scale;
#endif
}

/* ============================================================================
 * 8. MoE Router (sqrtsoftplus), Clamped SwiGLU & MXFP4 Experts (Decode + WMMA)
 * ============================================================================ */

__global__ __launch_bounds__(32)
void router_sqrtsoftplus_topk_kernel(uint16_t    *out_ids,
                                     float       *out_weights,
                                     const float *logits,
                                     const float *exp_probs_b,
                                     uint32_t     T,
                                     uint32_t     n_experts,
                                     uint32_t     top_k,
                                     float        weight_scale)
{
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (t >= T) return;

    __shared__ float s_probs[DS41_ROUTED_EXPERTS_PER_LAYER];
    __shared__ float s_sel[DS41_ROUTED_EXPERTS_PER_LAYER];

    const float *lr = logits + (size_t)t * n_experts;
    for (uint32_t e = lane; e < n_experts; e += 32u) {
        const float x = lr[e];
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        const float p = sqrtf(fmaxf(sp, 0.0f));
        s_probs[e] = p;
        s_sel[e] = exp_probs_b ? (p + exp_probs_b[e]) : p;
    }
    __syncthreads();

    uint16_t picked_id[16];
    float picked_p[16];
    float p_sum = 0.0f;

    for (uint32_t k = 0u; k < top_k; ++k) {
        float best_v = -INFINITY;
        uint32_t best_e = n_experts;
        for (uint32_t e = lane; e < n_experts; e += 32u) {
            const float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const uint32_t oe = __shfl_xor(best_e, off, 32);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0u) {
            picked_id[k] = static_cast<uint16_t>(best_e);
            picked_p[k] = s_probs[best_e];
            p_sum += picked_p[k];
            s_sel[best_e] = -INFINITY;
        }
        __syncthreads();
    }

    if (lane == 0u) {
        uint16_t *id_dst = out_ids + (size_t)t * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            id_dst[k] = picked_id[k];
        }
        if (out_weights) {
            const float denom = fmaxf(p_sum, 6.103515625e-5f);
            const float inv = weight_scale / denom;
            float *w_dst = out_weights + (size_t)t * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                w_dst[k] = picked_p[k] * inv;
            }
        }
    }
}

__global__ void swiglu_clamp_f32_kernel(float *out, const float *gate, const float *up, uint64_t count, float limit)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = ds41_swiglu_clamp(gate[i], up[i], limit);
}

/* Decode fused MXFP4 gate+up GEMV with clamped SwiGLU -> inter_f32[inter_dim]. */
__global__ __launch_bounds__(128)
void mxfp4_gate_up_swiglu_decode_kernel(float         *inter_f32,
                                        const uint8_t *gate_packed,
                                        const uint8_t *gate_scales,
                                        const uint8_t *up_packed,
                                        const uint8_t *up_scales,
                                        const float   *input_f32,
                                        uint32_t       inter_dim,
                                        uint32_t       hidden_dim,
                                        float          clamp_limit)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;

    __shared__ float lut[16];
    if (tid < 16u) lut[tid] = kDs41Fp4Lut[tid];
    __syncthreads();
    if (row >= inter_dim) return;

    const uint32_t nb = hidden_dim >> 5; /* 5120 / 32 = 160 */
    const uint4 *gp = reinterpret_cast<const uint4 *>(gate_packed + (size_t)row * (hidden_dim >> 1));
    const uint8_t *gs = gate_scales + (size_t)row * nb;
    const uint4 *up_p = reinterpret_cast<const uint4 *>(up_packed + (size_t)row * (hidden_dim >> 1));
    const uint8_t *us = up_scales + (size_t)row * nb;
    const float4 *x4 = reinterpret_cast<const float4 *>(input_f32);

    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint4 gq = gp[b];
        const uint4 uq = up_p[b];
        const float gsc = ds41_e8m0_to_f32(gs[b]);
        const float usc = ds41_e8m0_to_f32(us[b]);
        const float4 *xb = x4 + b * 8u;

        auto dot32 = [&](uint4 pk) -> float {
            const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w = words[k];
                const float4 x0 = xb[2 * k];
                const float4 x1 = xb[2 * k + 1];
                s = fmaf(lut[ w        & 0xfu], x0.x, s);
                s = fmaf(lut[(w >>  4) & 0xfu], x0.y, s);
                s = fmaf(lut[(w >>  8) & 0xfu], x0.z, s);
                s = fmaf(lut[(w >> 12) & 0xfu], x0.w, s);
                s = fmaf(lut[(w >> 16) & 0xfu], x1.x, s);
                s = fmaf(lut[(w >> 20) & 0xfu], x1.y, s);
                s = fmaf(lut[(w >> 24) & 0xfu], x1.z, s);
                s = fmaf(lut[(w >> 28)       ], x1.w, s);
            }
            return s;
        };
        ag = fmaf(dot32(gq), gsc, ag);
        au = fmaf(dot32(uq), usc, au);
    }

    ag = ds41_warp_sum32(ag);
    au = ds41_warp_sum32(au);
    if (lane == 0u) {
        inter_f32[row] = ds41_swiglu_clamp(ag, au, clamp_limit);
    }
}

/* Decode MXFP4 down GEMV: 4 warps = 4 rows/block -> dst_slot[r] = weight * dot(W[r], inter). */
__global__ __launch_bounds__(128)
void mxfp4_down_decode_4warp_kernel(float         *dst_slot,
                                    const uint8_t *down_packed,
                                    const uint8_t *down_scales,
                                    const float   *inter_f32,
                                    uint32_t       hidden_dim,
                                    uint32_t       inter_dim,
                                    float          weight)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;

    __shared__ float lut[16];
    if (tid < 16u) lut[tid] = kDs41Fp4Lut[tid];
    __syncthreads();
    if (row >= hidden_dim) return;

    const uint32_t nb = inter_dim >> 5; /* 2304 / 32 = 72 */
    const uint4 *p = reinterpret_cast<const uint4 *>(down_packed + (size_t)row * (inter_dim >> 1));
    const uint8_t *s = down_scales + (size_t)row * nb;
    const float4 *x4 = reinterpret_cast<const float4 *>(inter_f32);

    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint4 pk = p[b];
        const float4 *xb = x4 + b * 8u;
        const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = words[k];
            const float4 x0 = xb[2 * k];
            const float4 x1 = xb[2 * k + 1];
            d = fmaf(lut[ w        & 0xfu], x0.x, d);
            d = fmaf(lut[(w >>  4) & 0xfu], x0.y, d);
            d = fmaf(lut[(w >>  8) & 0xfu], x0.z, d);
            d = fmaf(lut[(w >> 12) & 0xfu], x0.w, d);
            d = fmaf(lut[(w >> 16) & 0xfu], x1.x, d);
            d = fmaf(lut[(w >> 20) & 0xfu], x1.y, d);
            d = fmaf(lut[(w >> 24) & 0xfu], x1.z, d);
            d = fmaf(lut[(w >> 28)       ], x1.w, d);
        }
        acc = fmaf(d, ds41_e8m0_to_f32(s[b]), acc);
    }
    acc = ds41_warp_sum32(acc);
    if (lane == 0u) {
        dst_slot[row] = weight * acc;
    }
}

struct Ds41DecodeMoeBatchArgs {
    uint32_t slot[DS41_EXPERTS_PER_TOKEN];
    uint32_t rank[DS41_EXPERTS_PER_TOKEN];
    float    weight[DS41_EXPERTS_PER_TOKEN];
};

__global__ __launch_bounds__(128)
void mxfp4_gate_up_swiglu_decode_batch_kernel(float                  *inter_KxI,
                                              const uint8_t          *expert_pool,
                                              const float            *input_f32,
                                              Ds41DecodeMoeBatchArgs  args,
                                              float                   clamp_limit)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t bi = blockIdx.y;

    __shared__ float lut[16];
    if (tid < 16u) lut[tid] = kDs41Fp4Lut[tid];
    __syncthreads();
    if (row >= DS41_MOE_INTERMEDIATE_SIZE) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[bi] * DS41_EXPERT_TOTAL_BYTES;
    constexpr uint32_t nb = DS41_HIDDEN_SIZE >> 5;
    const uint4 *gp = reinterpret_cast<const uint4 *>(base + DS41_EXPERT_GATE_PACKED_OFF + (size_t)row * (DS41_HIDDEN_SIZE >> 1));
    const uint8_t *gs = base + DS41_EXPERT_GATE_SCALE_OFF + (size_t)row * nb;
    const uint4 *up_p = reinterpret_cast<const uint4 *>(base + DS41_EXPERT_UP_PACKED_OFF + (size_t)row * (DS41_HIDDEN_SIZE >> 1));
    const uint8_t *us = base + DS41_EXPERT_UP_SCALE_OFF + (size_t)row * nb;
    const float4 *x4 = reinterpret_cast<const float4 *>(input_f32);

    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint4 gq = gp[b];
        const uint4 uq = up_p[b];
        const float gsc = ds41_e8m0_to_f32(gs[b]);
        const float usc = ds41_e8m0_to_f32(us[b]);
        const float4 *xb = x4 + b * 8u;
        auto dot32 = [&](uint4 pk) -> float {
            const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w = words[k];
                const float4 x0 = xb[2 * k];
                const float4 x1 = xb[2 * k + 1];
                s = fmaf(lut[ w        & 0xfu], x0.x, s);
                s = fmaf(lut[(w >>  4) & 0xfu], x0.y, s);
                s = fmaf(lut[(w >>  8) & 0xfu], x0.z, s);
                s = fmaf(lut[(w >> 12) & 0xfu], x0.w, s);
                s = fmaf(lut[(w >> 16) & 0xfu], x1.x, s);
                s = fmaf(lut[(w >> 20) & 0xfu], x1.y, s);
                s = fmaf(lut[(w >> 24) & 0xfu], x1.z, s);
                s = fmaf(lut[(w >> 28)       ], x1.w, s);
            }
            return s;
        };
        ag = fmaf(dot32(gq), gsc, ag);
        au = fmaf(dot32(uq), usc, au);
    }
    ag = ds41_warp_sum32(ag);
    au = ds41_warp_sum32(au);
    if (lane == 0u) {
        inter_KxI[(size_t)args.rank[bi] * DS41_MOE_INTERMEDIATE_SIZE + row] =
            ds41_swiglu_clamp(ag, au, clamp_limit);
    }
}

__global__ __launch_bounds__(128)
void mxfp4_down_decode_batch_kernel(float                  *moe_slots_KxH,
                                    const uint8_t          *expert_pool,
                                    const float            *inter_KxI,
                                    Ds41DecodeMoeBatchArgs  args)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t bi = blockIdx.y;

    __shared__ float lut[16];
    if (tid < 16u) lut[tid] = kDs41Fp4Lut[tid];
    __syncthreads();
    if (row >= DS41_HIDDEN_SIZE) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[bi] * DS41_EXPERT_TOTAL_BYTES;
    const uint32_t rank = args.rank[bi];
    constexpr uint32_t nb = DS41_MOE_INTERMEDIATE_SIZE >> 5;
    const uint4 *p = reinterpret_cast<const uint4 *>(base + DS41_EXPERT_DOWN_PACKED_OFF + (size_t)row * (DS41_MOE_INTERMEDIATE_SIZE >> 1));
    const uint8_t *s = base + DS41_EXPERT_DOWN_SCALE_OFF + (size_t)row * nb;
    const float4 *x4 = reinterpret_cast<const float4 *>(inter_KxI + (size_t)rank * DS41_MOE_INTERMEDIATE_SIZE);

    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint4 pk = p[b];
        const float4 *xb = x4 + b * 8u;
        const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = words[k];
            const float4 x0 = xb[2 * k];
            const float4 x1 = xb[2 * k + 1];
            d = fmaf(lut[ w        & 0xfu], x0.x, d);
            d = fmaf(lut[(w >>  4) & 0xfu], x0.y, d);
            d = fmaf(lut[(w >>  8) & 0xfu], x0.z, d);
            d = fmaf(lut[(w >> 12) & 0xfu], x0.w, d);
            d = fmaf(lut[(w >> 16) & 0xfu], x1.x, d);
            d = fmaf(lut[(w >> 20) & 0xfu], x1.y, d);
            d = fmaf(lut[(w >> 24) & 0xfu], x1.z, d);
            d = fmaf(lut[(w >> 28)       ], x1.w, d);
        }
        acc = fmaf(d, ds41_e8m0_to_f32(s[b]), acc);
    }
    acc = ds41_warp_sum32(acc);
    if (lane == 0u) {
        moe_slots_KxH[(size_t)rank * DS41_HIDDEN_SIZE + row] = args.weight[bi] * acc;
    }
}
#ifdef DS41_HAVE_GFX11_WMMA
/* ---- Pure-VALU zero-spill MXFP4 -> BF16 block32 helper (exact from ergo_rocm_ops.cu) ---- */

static __device__ __forceinline__ uint32_t fp4_nib_to_bf16_valu(uint32_t nib, uint32_t base_exp)
{
    const uint32_t m = nib & 7u;
    const uint32_t mag = m ? (base_exp + ((m > 1u) ? (m << 6) : 0u)) : 0u;
    return ((nib & 8u) << 12) | mag;
}

static __device__ __forceinline__ uint32_t fp4_pair_to_bf16x2_valu(uint8_t byte, uint32_t base_exp)
{
    const uint32_t lo = fp4_nib_to_bf16_valu(byte & 0xfu, base_exp);
    const uint32_t hi = fp4_nib_to_bf16_valu(byte >> 4,   base_exp);
    return lo | (hi << 16);
}

static __device__ __forceinline__ void dequant_mxfp4_block32_bf16(
    uint32_t *dst_u32_16, const uint8_t *pk_row, uint8_t sc_u8, uint32_t k0)
{
    const uint4 pv = *reinterpret_cast<const uint4 *>(pk_row + (k0 >> 1));
    const uint8_t *bp = reinterpret_cast<const uint8_t *>(&pv);
    if (sc_u8 >= 2u && sc_u8 <= 251u) {
        const uint32_t base_exp = static_cast<uint32_t>(sc_u8 - 1u) << 7;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dst_u32_16[i] = fp4_pair_to_bf16x2_valu(bp[i], base_exp);
    } else {
        const float sc = ds41_e8m0_to_f32(sc_u8);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint16_t b0 = ds41_f32_to_bf16_rne(kDs41Fp4Lut[bp[i] & 0xfu] * sc);
            const uint16_t b1 = ds41_f32_to_bf16_rne(kDs41Fp4Lut[bp[i] >> 4]   * sc);
            dst_u32_16[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
    }
}
#endif

struct Ds41WmmaMoeArgs {
    uint32_t slot[DS41_WMMA_MOE_MAX_BATCH];
    uint32_t count[DS41_WMMA_MOE_MAX_BATCH];
    uint32_t assign_off[DS41_WMMA_MOE_MAX_BATCH];
    uint32_t inter_off[DS41_WMMA_MOE_MAX_BATCH];
};

/* Multi-token verify (1 <= M <= 8) exact F32 MXFP4 gate+up+clamped-SwiGLU (reads weights ONCE per expert). */
template <uint32_t M>
__global__ __launch_bounds__(128)
void mxfp4_gate_up_swiglu_verify_f32_kernel(float           *inter_f32,
                                            const uint8_t   *expert_pool,
                                            const float     *input_TxH_f32,
                                            const uint32_t  *tok_idx_dev,
                                            Ds41WmmaMoeArgs  args,
                                            float            clamp_limit)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t bi = blockIdx.y;

    __shared__ float lut[16];
    __shared__ uint32_t s_tok[M];
    if (tid < 16u) lut[tid] = kDs41Fp4Lut[tid];
    if (tid < M) s_tok[tid] = tok_idx_dev[args.assign_off[bi] + tid];
    __syncthreads();
    if (row >= DS41_MOE_INTERMEDIATE_SIZE) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[bi] * DS41_EXPERT_TOTAL_BYTES;
    constexpr uint32_t nb = DS41_HIDDEN_SIZE >> 5;
    const uint4 *gp = reinterpret_cast<const uint4 *>(base + DS41_EXPERT_GATE_PACKED_OFF + (size_t)row * (DS41_HIDDEN_SIZE >> 1));
    const uint8_t *gs = base + DS41_EXPERT_GATE_SCALE_OFF + (size_t)row * nb;
    const uint4 *up_p = reinterpret_cast<const uint4 *>(base + DS41_EXPERT_UP_PACKED_OFF + (size_t)row * (DS41_HIDDEN_SIZE >> 1));
    const uint8_t *us = base + DS41_EXPERT_UP_SCALE_OFF + (size_t)row * nb;

    float ag[M], au[M];
    #pragma unroll
    for (uint32_t j = 0u; j < M; ++j) { ag[j] = 0.0f; au[j] = 0.0f; }

    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint4 gq = gp[b];
        const uint4 uq = up_p[b];
        const float gsc = ds41_e8m0_to_f32(gs[b]);
        const float usc = ds41_e8m0_to_f32(us[b]);
        const uint32_t gw[4] = { gq.x, gq.y, gq.z, gq.w };
        const uint32_t uw[4] = { uq.x, uq.y, uq.z, uq.w };

        #pragma unroll
        for (uint32_t j = 0u; j < M; ++j) {
            const float4 *xb = reinterpret_cast<const float4 *>(input_TxH_f32 + (size_t)s_tok[j] * DS41_HIDDEN_SIZE) + b * 8u;
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 x0 = xb[2 * k];
                const float4 x1 = xb[2 * k + 1];
                const uint32_t wg = gw[k];
                const uint32_t wu = uw[k];
                sg = fmaf(lut[ wg        & 0xfu], x0.x, sg);
                sg = fmaf(lut[(wg >>  4) & 0xfu], x0.y, sg);
                sg = fmaf(lut[(wg >>  8) & 0xfu], x0.z, sg);
                sg = fmaf(lut[(wg >> 12) & 0xfu], x0.w, sg);
                sg = fmaf(lut[(wg >> 16) & 0xfu], x1.x, sg);
                sg = fmaf(lut[(wg >> 20) & 0xfu], x1.y, sg);
                sg = fmaf(lut[(wg >> 24) & 0xfu], x1.z, sg);
                sg = fmaf(lut[(wg >> 28)       ], x1.w, sg);

                su = fmaf(lut[ wu        & 0xfu], x0.x, su);
                su = fmaf(lut[(wu >>  4) & 0xfu], x0.y, su);
                su = fmaf(lut[(wu >>  8) & 0xfu], x0.z, su);
                su = fmaf(lut[(wu >> 12) & 0xfu], x0.w, su);
                su = fmaf(lut[(wu >> 16) & 0xfu], x1.x, su);
                su = fmaf(lut[(wu >> 20) & 0xfu], x1.y, su);
                su = fmaf(lut[(wu >> 24) & 0xfu], x1.z, su);
                su = fmaf(lut[(wu >> 28)       ], x1.w, su);
            }
            ag[j] = fmaf(sg, gsc, ag[j]);
            au[j] = fmaf(su, usc, au[j]);
        }
    }

    const uint32_t ioff = args.inter_off[bi];
    #pragma unroll
    for (uint32_t j = 0u; j < M; ++j) {
        ag[j] = ds41_warp_sum32(ag[j]);
        au[j] = ds41_warp_sum32(au[j]);
        if (lane == 0u) {
            inter_f32[(size_t)(ioff + j) * DS41_MOE_INTERMEDIATE_SIZE + row] =
                ds41_swiglu_clamp(ag[j], au[j], clamp_limit);
        }
    }
}

/* Multi-token verify (1 <= M <= 8) exact F32 MXFP4 down + weighted scatter (reads weights ONCE). */
template <uint32_t M>
__global__ __launch_bounds__(128)
void mxfp4_down_verify_f32_kernel(float           *dst_slots_f32,
                                  const uint8_t   *expert_pool,
                                  const float     *inter_f32,
                                  const uint32_t  *dst_slot_dev,
                                  const float     *wt_dev,
                                  Ds41WmmaMoeArgs  args)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    const uint32_t bi = blockIdx.y;

    __shared__ float lut[16];
    __shared__ uint32_t s_dst[M];
    __shared__ float s_wt[M];
    if (tid < 16u) lut[tid] = kDs41Fp4Lut[tid];
    if (tid < M) {
        const uint32_t aoff = args.assign_off[bi] + tid;
        s_dst[tid] = dst_slot_dev[aoff];
        s_wt[tid]  = wt_dev[aoff];
    }
    __syncthreads();
    if (row >= DS41_HIDDEN_SIZE) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[bi] * DS41_EXPERT_TOTAL_BYTES;
    constexpr uint32_t nb = DS41_MOE_INTERMEDIATE_SIZE >> 5;
    const uint4 *p = reinterpret_cast<const uint4 *>(base + DS41_EXPERT_DOWN_PACKED_OFF + (size_t)row * (DS41_MOE_INTERMEDIATE_SIZE >> 1));
    const uint8_t *s = base + DS41_EXPERT_DOWN_SCALE_OFF + (size_t)row * nb;
    const uint32_t ioff = args.inter_off[bi];

    float acc[M];
    #pragma unroll
    for (uint32_t j = 0u; j < M; ++j) acc[j] = 0.0f;

    for (uint32_t b = lane; b < nb; b += 32u) {
        const uint4 pk = p[b];
        const float sc = ds41_e8m0_to_f32(s[b]);
        const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };

        #pragma unroll
        for (uint32_t j = 0u; j < M; ++j) {
            const float4 *xb = reinterpret_cast<const float4 *>(inter_f32 + (size_t)(ioff + j) * DS41_MOE_INTERMEDIATE_SIZE) + b * 8u;
            float d = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w = words[k];
                const float4 x0 = xb[2 * k];
                const float4 x1 = xb[2 * k + 1];
                d = fmaf(lut[ w        & 0xfu], x0.x, d);
                d = fmaf(lut[(w >>  4) & 0xfu], x0.y, d);
                d = fmaf(lut[(w >>  8) & 0xfu], x0.z, d);
                d = fmaf(lut[(w >> 12) & 0xfu], x0.w, d);
                d = fmaf(lut[(w >> 16) & 0xfu], x1.x, d);
                d = fmaf(lut[(w >> 20) & 0xfu], x1.y, d);
                d = fmaf(lut[(w >> 24) & 0xfu], x1.z, d);
                d = fmaf(lut[(w >> 28)       ], x1.w, d);
            }
            acc[j] = fmaf(d, sc, acc[j]);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < M; ++j) {
        acc[j] = ds41_warp_sum32(acc[j]);
        if (lane == 0u) {
            dst_slots_f32[(size_t)s_dst[j] * DS41_HIDDEN_SIZE + row] = s_wt[j] * acc[j];
        }
    }
}

/* 2D-batched fused GATE+UP+Clamped-SwiGLU (IsGateUp=true) or DOWN+Weighted-Scatter (IsGateUp=false).
 * Bucket 1 (m <= 16): 16x64 k64 w2 (64 threads); Bucket 2 (m <= 32): 32x64 k64 w4 (128 threads);
 * Bucket 3 (m > 32): 64x64 k64 w4 (128 threads, tiled across M via blockIdx.y). */
template <bool IsGateUp>
__global__ __launch_bounds__(64)
void mxfp4_swiglu_wmma_16x64_w2_kernel(uint16_t       *inter_bf16,
                                       float          *dst_slots_f32,
                                       const uint8_t  *expert_pool,
                                       const uint16_t *input_bf16,
                                       const uint32_t *tok_idx_dev,
                                       const uint32_t *dst_slot_dev,
                                       const float    *wt_dev,
                                       Ds41WmmaMoeArgs args,
                                       float           clamp_limit)
{
#ifdef DS41_HAVE_GFX11_WMMA
    __shared__ __align__(16) ds41_bf16_t smA[16][72];
    __shared__ __align__(16) ds41_bf16_t smB[64][72];
    __shared__ uint32_t s_tok[16];

    const uint32_t e = blockIdx.z;
    const uint32_t M = args.count[e];
    const uint32_t off = args.assign_off[e];
    const uint32_t inter_off = args.inter_off[e];
    constexpr uint32_t N = IsGateUp ? DS41_MOE_INTERMEDIATE_SIZE : DS41_HIDDEN_SIZE;
    constexpr uint32_t K = IsGateUp ? DS41_HIDDEN_SIZE : DS41_MOE_INTERMEDIATE_SIZE;
    const uint32_t n_blk = blockIdx.x * 64u;
    if (M == 0u || n_blk >= N) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[e] * DS41_EXPERT_TOTAL_BYTES;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;

    if constexpr (IsGateUp) {
        if (tid < 16u) s_tok[tid] = (tid < M) ? tok_idx_dev[off + tid] : 0u;
        __syncthreads();
    }

    ds41_f32x8_t acc0[2] = { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} };
    ds41_f32x8_t acc1[2] = { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} };

    const uint32_t blocks_k = K >> 5;
    const uint32_t half_k = K >> 1;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = (tid & 3u) << 4;
    const uint32_t b_row = tid;
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (a_row < M);
    const bool gn_ok = (gn_row < N);
    const uint32_t src_row = gm_ok ? (IsGateUp ? s_tok[a_row] : (inter_off + a_row)) : 0u;
    const uint16_t *a_base = IsGateUp ? input_bf16 : inter_bf16;

    const uint8_t *pk0 = base + (IsGateUp ? DS41_EXPERT_GATE_PACKED_OFF : DS41_EXPERT_DOWN_PACKED_OFF);
    const uint8_t *sc0 = base + (IsGateUp ? DS41_EXPERT_GATE_SCALE_OFF  : DS41_EXPERT_DOWN_SCALE_OFF);
    const uint8_t *pk1 = base + DS41_EXPERT_UP_PACKED_OFF;
    const uint8_t *sc1 = base + DS41_EXPERT_UP_SCALE_OFF;

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = reinterpret_cast<const uint4 *>(a_base + (size_t)src_row * K + ak0);
            uint4 *dst = reinterpret_cast<uint4 *>(&smA[a_row][a_col]);
            dst[0] = src[0]; dst[1] = src[1];
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smA[a_row][a_col]);
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        /* Load GATE (or DOWN) weights into smB. */
        if (gn_ok) {
            const uint8_t *pk_r = pk0 + (size_t)gn_row * half_k;
            const uint8_t *sc_r = sc0 + (size_t)gn_row * blocks_k + blk;
            dequant_mxfp4_block32_bf16(reinterpret_cast<uint32_t *>(&smB[b_row][0]),  pk_r, sc_r[0], (blk << 5));
            dequant_mxfp4_block32_bf16(reinterpret_cast<uint32_t *>(&smB[b_row][32]), pk_r, sc_r[1], (blk << 5) + 32u);
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smB[b_row][0]);
            #pragma unroll
            for (int z = 0; z < 8; ++z) dst[z] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            const ds41_bf16x16_t a_f = load_bf16x16_lds(&smA[sub][kk]);
            const ds41_bf16x16_t b0  = load_bf16x16_lds(&smB[wid * 32u + sub][kk]);
            const ds41_bf16x16_t b1  = load_bf16x16_lds(&smB[wid * 32u + 16u + sub][kk]);
            acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a_f, acc0[0]);
            acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a_f, acc0[1]);
        }

        if constexpr (IsGateUp) {
            __syncthreads();
            /* Reuse smA and load UP weights into smB! */
            if (gn_ok) {
                const uint8_t *pk_r = pk1 + (size_t)gn_row * half_k;
                const uint8_t *sc_r = sc1 + (size_t)gn_row * blocks_k + blk;
                dequant_mxfp4_block32_bf16(reinterpret_cast<uint32_t *>(&smB[b_row][0]),  pk_r, sc_r[0], (blk << 5));
                dequant_mxfp4_block32_bf16(reinterpret_cast<uint32_t *>(&smB[b_row][32]), pk_r, sc_r[1], (blk << 5) + 32u);
            }
            __syncthreads();
            #pragma nounroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                const ds41_bf16x16_t a_f = load_bf16x16_lds(&smA[sub][kk]);
                const ds41_bf16x16_t b0  = load_bf16x16_lds(&smB[wid * 32u + sub][kk]);
                const ds41_bf16x16_t b1  = load_bf16x16_lds(&smB[wid * 32u + 16u + sub][kk]);
                acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a_f, acc1[0]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a_f, acc1[1]);
            }
        }
        __syncthreads();
    }

    if (sub < M) {
        const uint32_t dslot = IsGateUp ? (inter_off + sub) : dst_slot_dev[off + sub];
        const float wt = IsGateUp ? 1.0f : wt_dev[off + sub];
        #pragma unroll
        for (int in_i = 0; in_i < 2; ++in_i) {
            const uint32_t n_base = n_blk + wid * 32u + in_i * 16u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t c = n_base + i * 2u + half_w;
                if (c < N) {
                    if constexpr (IsGateUp) {
                        inter_bf16[(size_t)dslot * N + c] =
                            ds41_f32_to_bf16_rne(ds41_swiglu_clamp(acc0[in_i][i], acc1[in_i][i], clamp_limit));
                    } else {
                        dst_slots_f32[(size_t)dslot * N + c] = wt * acc0[in_i][i];
                    }
                }
            }
        }
    }
#else
    (void)inter_bf16; (void)dst_slots_f32; (void)expert_pool; (void)input_bf16;
    (void)tok_idx_dev; (void)dst_slot_dev; (void)wt_dev; (void)args; (void)clamp_limit;
#endif
}

template <bool IsGateUp>
__global__ __launch_bounds__(128)
void mxfp4_swiglu_wmma_32x64_w4_kernel(uint16_t       *inter_bf16,
                                       float          *dst_slots_f32,
                                       const uint8_t  *expert_pool,
                                       const uint16_t *input_bf16,
                                       const uint32_t *tok_idx_dev,
                                       const uint32_t *dst_slot_dev,
                                       const float    *wt_dev,
                                       Ds41WmmaMoeArgs args,
                                       float           clamp_limit)
{
#ifdef DS41_HAVE_GFX11_WMMA
    __shared__ __align__(16) ds41_bf16_t smA[32][72];
    __shared__ __align__(16) ds41_bf16_t smB[64][72];
    __shared__ uint32_t s_tok[32];

    const uint32_t e = blockIdx.z;
    const uint32_t M_tot = args.count[e];
    const uint32_t m_blk = blockIdx.y * 32u;
    if (m_blk >= M_tot) return;
    const uint32_t M = (M_tot - m_blk < 32u) ? (M_tot - m_blk) : 32u;
    const uint32_t off = args.assign_off[e] + m_blk;
    const uint32_t inter_off = args.inter_off[e] + m_blk;
    constexpr uint32_t N = IsGateUp ? DS41_MOE_INTERMEDIATE_SIZE : DS41_HIDDEN_SIZE;
    constexpr uint32_t K = IsGateUp ? DS41_HIDDEN_SIZE : DS41_MOE_INTERMEDIATE_SIZE;
    const uint32_t n_blk = blockIdx.x * 64u;
    if (n_blk >= N) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[e] * DS41_EXPERT_TOTAL_BYTES;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;
    const uint32_t wx = wid & 1u;

    if constexpr (IsGateUp) {
        if (tid < 32u) s_tok[tid] = (tid < M) ? tok_idx_dev[off + tid] : 0u;
        __syncthreads();
    }

    ds41_f32x8_t acc0[2] = { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} };
    ds41_f32x8_t acc1[2] = { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} };

    const uint32_t blocks_k = K >> 5;
    const uint32_t half_k = K >> 1;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = (tid & 3u) << 4;
    const uint32_t b_row = tid >> 1;
    const uint32_t b_half = tid & 1u;
    const uint32_t b_col = b_half << 5;
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (a_row < M);
    const bool gn_ok = (gn_row < N);
    const uint32_t src_row = gm_ok ? (IsGateUp ? s_tok[a_row] : (inter_off + a_row)) : 0u;
    const uint16_t *a_base = IsGateUp ? input_bf16 : inter_bf16;

    const uint8_t *pk0 = base + (IsGateUp ? DS41_EXPERT_GATE_PACKED_OFF : DS41_EXPERT_DOWN_PACKED_OFF);
    const uint8_t *sc0 = base + (IsGateUp ? DS41_EXPERT_GATE_SCALE_OFF  : DS41_EXPERT_DOWN_SCALE_OFF);
    const uint8_t *pk1 = base + DS41_EXPERT_UP_PACKED_OFF;
    const uint8_t *sc1 = base + DS41_EXPERT_UP_SCALE_OFF;

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = reinterpret_cast<const uint4 *>(a_base + (size_t)src_row * K + ak0);
            uint4 *dst = reinterpret_cast<uint4 *>(&smA[a_row][a_col]);
            dst[0] = src[0]; dst[1] = src[1];
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smA[a_row][a_col]);
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t bk0 = (blk << 5) + b_col;
        if (gn_ok) {
            const uint8_t sc_u8 = sc0[(size_t)gn_row * blocks_k + blk + b_half];
            dequant_mxfp4_block32_bf16(reinterpret_cast<uint32_t *>(&smB[b_row][b_col]), pk0 + (size_t)gn_row * half_k, sc_u8, bk0);
        } else {
            uint4 *dst = reinterpret_cast<uint4 *>(&smB[b_row][b_col]);
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            const ds41_bf16x16_t a_f = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
            const ds41_bf16x16_t b0  = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
            const ds41_bf16x16_t b1  = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
            acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a_f, acc0[0]);
            acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a_f, acc0[1]);
        }

        if constexpr (IsGateUp) {
            __syncthreads();
            if (gn_ok) {
                const uint8_t sc_u8 = sc1[(size_t)gn_row * blocks_k + blk + b_half];
                dequant_mxfp4_block32_bf16(reinterpret_cast<uint32_t *>(&smB[b_row][b_col]), pk1 + (size_t)gn_row * half_k, sc_u8, bk0);
            }
            __syncthreads();
            #pragma nounroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                const ds41_bf16x16_t a_f = load_bf16x16_lds(&smA[wy * 16u + sub][kk]);
                const ds41_bf16x16_t b0  = load_bf16x16_lds(&smB[wx * 32u + sub][kk]);
                const ds41_bf16x16_t b1  = load_bf16x16_lds(&smB[wx * 32u + 16u + sub][kk]);
                acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a_f, acc1[0]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a_f, acc1[1]);
            }
        }
        __syncthreads();
    }

    const uint32_t m_row = wy * 16u + sub;
    if (m_row < M) {
        const uint32_t dslot = IsGateUp ? (inter_off + m_row) : dst_slot_dev[off + m_row];
        const float wt = IsGateUp ? 1.0f : wt_dev[off + m_row];
        #pragma unroll
        for (int in_i = 0; in_i < 2; ++in_i) {
            const uint32_t n_base = n_blk + wx * 32u + in_i * 16u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t c = n_base + i * 2u + half_w;
                if (c < N) {
                    if constexpr (IsGateUp) {
                        inter_bf16[(size_t)dslot * N + c] =
                            ds41_f32_to_bf16_rne(ds41_swiglu_clamp(acc0[in_i][i], acc1[in_i][i], clamp_limit));
                    } else {
                        dst_slots_f32[(size_t)dslot * N + c] = wt * acc0[in_i][i];
                    }
                }
            }
        }
    }
#else
    (void)inter_bf16; (void)dst_slots_f32; (void)expert_pool; (void)input_bf16;
    (void)tok_idx_dev; (void)dst_slot_dev; (void)wt_dev; (void)args; (void)clamp_limit;
#endif
}

__global__ void moe_reduce_add_shared_f32_kernel(float       *out,
                                                 const float *moe_slots,
                                                 const float *shared,
                                                 uint32_t     T,
                                                 uint32_t     top_k,
                                                 uint32_t     H)
{
    const uint64_t ir = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nr = (uint64_t)T * H;
    if (ir >= nr) return;
    const uint32_t d = static_cast<uint32_t>(ir % H);
    const uint32_t t = static_cast<uint32_t>(ir / H);
    const float *base = moe_slots + (size_t)t * top_k * H + d;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        acc += base[(size_t)k * H];
    }
    out[ir] = acc + shared[ir];
}

__global__ void gguf_mxfp4_unpack_mat_kernel(uint8_t       *dst_packed,
                                             uint8_t       *dst_scales,
                                             const uint8_t *raw_gguf,
                                             uint32_t       n_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint8_t *blk = raw_gguf + (size_t)b * 17u;
    dst_scales[b] = blk[0];
    const uint8_t *qs = blk + 1u;
    uint8_t *dst = dst_packed + (size_t)b * 16u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint8_t e0 = qs[2 * k]     & 0x0fu;
        uint8_t e1 = qs[2 * k + 1] & 0x0fu;
        if (e0 == 0x08u) e0 = 0u;
        if (e1 == 0x08u) e1 = 0u;
        dst[k] = static_cast<uint8_t>(e0 | (e1 << 4u));

        uint8_t h0 = (qs[2 * k]     >> 4u) & 0x0fu;
        uint8_t h1 = (qs[2 * k + 1] >> 4u) & 0x0fu;
        if (h0 == 0x08u) h0 = 0u;
        if (h1 == 0x08u) h1 = 0u;
        dst[8 + k] = static_cast<uint8_t>(h0 | (h1 << 4u));
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Public C Launch Wrappers
 * ============================================================================ */

extern "C" bool ds41_rocm_embed_init_hc(float          *inpL_Tx4xH,
                                        float          *pre_mix_Tx4,
                                        const uint16_t *token_embd_bf16,
                                        const uint32_t *token_ids_dev,
                                        uint32_t        T,
                                        uint32_t        hidden_size,
                                        void           *stream)
{
    if (T == 0u) return true;
    dim3 grid((hidden_size + 255u) / 256u, T, 1u);
    hipLaunchKernelGGL(embed_init_hc_kernel, grid, dim3(256u), 0, static_cast<hipStream_t>(stream),
                       inpL_Tx4xH, pre_mix_Tx4, token_embd_bf16, token_ids_dev, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_embed_init_hc_f32(float       *inpL_Tx4xH,
                                            float       *pre_mix_Tx4,
                                            const float *embd_TxH_f32,
                                            uint32_t     T,
                                            uint32_t     hidden_size,
                                            void        *stream)
{
    if (T == 0u) return true;
    dim3 grid((hidden_size + 255u) / 256u, T, 1u);
    hipLaunchKernelGGL(embed_init_hc_f32_kernel, grid, dim3(256u), 0, static_cast<hipStream_t>(stream),
                       inpL_Tx4xH, pre_mix_Tx4, embd_TxH_f32, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_rmsnorm_f32(float       *out_f32,
                                      const float *x_f32,
                                      const float *weight_f32,
                                      uint32_t     rows,
                                      uint32_t     dim,
                                      float        eps,
                                      void        *stream)
{
    if (rows == 0u) return true;
    hipLaunchKernelGGL(rmsnorm_f32_kernel, dim3(rows), dim3(256u), 0, static_cast<hipStream_t>(stream),
                       out_f32, x_f32, weight_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_f32_to_bf16(uint16_t    *out_bf16,
                                      const float *in_f32,
                                      uint64_t     count,
                                      void        *stream)
{
    if (count == 0u) return true;
    const uint32_t blocks = static_cast<uint32_t>((count + 255u) / 256u);
    hipLaunchKernelGGL(f32_to_bf16_kernel, dim3(blocks), dim3(256u), 0, static_cast<hipStream_t>(stream),
                       out_bf16, in_f32, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_argmax_f32(uint32_t    *out_id,
                                     float       *out_val,
                                     const float *logits_f32,
                                     uint32_t     count,
                                     void        *stream)
{
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(1u), dim3(256u), 0, static_cast<hipStream_t>(stream),
                       out_id, out_val, logits_f32, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_argmax_batch_f32(uint32_t    *out_ids,
                                           float       *out_vals,
                                           const float *logits_TxV,
                                           uint32_t     T,
                                           uint32_t     count,
                                           void        *stream)
{
    if (T == 0u) return true;
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(T), dim3(256u), 0, static_cast<hipStream_t>(stream),
                       out_ids, out_vals, logits_TxV, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_hc_mean_extract_f32(float       *dst_feat_Nx3xH,
                                              const float *inpL_Tx4xH,
                                              uint32_t     src_tok_start,
                                              uint32_t     dst_row_start,
                                              uint32_t     n_tok,
                                              uint32_t     feat_slot,
                                              uint32_t     hidden_size,
                                              void        *stream)
{
    if (n_tok == 0u) return true;
    dim3 grid((hidden_size + 255u) / 256u, n_tok, 1u);
    hipLaunchKernelGGL(hc_mean_extract_f32_kernel, grid, dim3(256u), 0, static_cast<hipStream_t>(stream),
                       dst_feat_Nx3xH, inpL_Tx4xH, src_tok_start, dst_row_start, n_tok, feat_slot, hidden_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_hc_mix(float       *pre_Tx4,
                                 float       *post_Tx4,
                                 float       *comb_Tx16,
                                 float       *scratch_norm_Tx20480,
                                 float       *scratch_mixes_Tx24,
                                 const float *inpL_Tx4xH,
                                 const float *hc_fn_24x20480_f32,
                                 const float *hc_scale_3_f32,
                                 const float *hc_base_24_f32,
                                 uint32_t     T,
                                 uint32_t     hidden_size,
                                 float        rms_eps,
                                 float        hc_eps,
                                 uint32_t     sinkhorn_iters,
                                 void        *stream)
{
    if (T == 0u) return true;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint32_t hc_dim = DS41_HC_MULT * hidden_size;
    hipLaunchKernelGGL(rmsnorm_f32_kernel, dim3(T), dim3(256u), 0, st,
                       scratch_norm_Tx20480, inpL_Tx4xH, nullptr, hc_dim, rms_eps);
    hipLaunchKernelGGL(hc_fn_gemm_f32_kernel, dim3(DS41_HC_MIX_DIM, T), dim3(256u), 0, st,
                       scratch_mixes_Tx24, scratch_norm_Tx20480, hc_fn_24x20480_f32, T, hc_dim);
    hipLaunchKernelGGL(hc_sinkhorn_mix_kernel, dim3((T + 63u) / 64u), dim3(64u), 0, st,
                       pre_Tx4, post_Tx4, comb_Tx16, scratch_mixes_Tx24, hc_scale_3_f32, hc_base_24_f32,
                       T, hc_eps, sinkhorn_iters);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_hc_mix_q8_0(float       *pre_Tx4,
                                      float       *post_Tx4,
                                      float       *comb_Tx16,
                                      float       *scratch_norm_Tx20480,
                                      float       *scratch_mixes_Tx24,
                                      const float *inpL_Tx4xH,
                                      const void  *hc_fn_24x20480_q8_0,
                                      const float *hc_scale_3_f32,
                                      const float *hc_base_24_f32,
                                      uint32_t     T,
                                      uint32_t     hidden_size,
                                      float        rms_eps,
                                      float        hc_eps,
                                      uint32_t     sinkhorn_iters,
                                      void        *stream)
{
    if (T == 0u) return true;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint32_t hc_dim = DS41_HC_MULT * hidden_size;
    hipLaunchKernelGGL(rmsnorm_f32_kernel, dim3(T), dim3(256u), 0, st,
                       scratch_norm_Tx20480, inpL_Tx4xH, nullptr, hc_dim, rms_eps);
    if (!ds41_rocm_q8_0_matmul_f32(scratch_mixes_Tx24, hc_fn_24x20480_q8_0, scratch_norm_Tx20480,
                                   T, DS41_HC_MIX_DIM, hc_dim, stream)) {
        return false;
    }
    hipLaunchKernelGGL(hc_sinkhorn_mix_kernel, dim3((T + 63u) / 64u), dim3(64u), 0, st,
                       pre_Tx4, post_Tx4, comb_Tx16, scratch_mixes_Tx24, hc_scale_3_f32, hc_base_24_f32,
                       T, hc_eps, sinkhorn_iters);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_hc_pre(float       *cur_TxH,
                                 const float *inpL_Tx4xH,
                                 const float *pre_mix_Tx4,
                                 uint32_t     T,
                                 uint32_t     hidden_size,
                                 void        *stream)
{
    if (T == 0u) return true;
    const uint64_t nr = (uint64_t)T * hidden_size;
    hipLaunchKernelGGL(hc_pre_kernel, dim3(static_cast<uint32_t>((nr + 255u) / 256u)), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), cur_TxH, inpL_Tx4xH, pre_mix_Tx4, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_hc_post(float       *dst_Tx4xH,
                                  const float *x_TxH,
                                  const float *res_Tx4xH,
                                  const float *post_Tx4,
                                  const float *comb_Tx16,
                                  uint32_t     T,
                                  uint32_t     hidden_size,
                                  void        *stream)
{
    if (T == 0u) return true;
    const uint64_t nr = (uint64_t)T * DS41_HC_MULT * hidden_size;
    hipLaunchKernelGGL(hc_post_kernel, dim3(static_cast<uint32_t>((nr + 255u) / 256u)), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), dst_Tx4xH, x_TxH, res_Tx4xH, post_Tx4, comb_Tx16, T, hidden_size);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_hc_rlens_pre_rmsnorm_f32(float       *out_TxH,
                                                   const float *inpL_Tx4xH,
                                                   const float *attn_pre_Tx4,
                                                   const float *comb_Tx16,
                                                   const float *ffn_norm_H,
                                                   uint32_t     T,
                                                   uint32_t     hidden_size,
                                                   float        eps,
                                                   void        *stream)
{
    if (T == 0u) return true;
    hipLaunchKernelGGL(hc_rlens_pre_rmsnorm_f32_kernel, dim3(T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_TxH, inpL_Tx4xH, attn_pre_Tx4, comb_Tx16,
                       ffn_norm_H, hidden_size, eps);
    return hipGetLastError() == hipSuccess;
}

static void launch_q8_0_gemv_exact_chunk(float *out, const uint8_t *w, const float *in,
                                         uint32_t T, uint32_t rows, uint32_t cols, hipStream_t st)
{
    const uint32_t rblk = (rows + 3u) / 4u;
    switch (T) {
        case 1u: hipLaunchKernelGGL(q8_0_gemv_4warp_f32_kernel, dim3(rblk, 1u), dim3(128u), 0, st, out, w, in, 1u, rows, cols); break;
        case 2u: hipLaunchKernelGGL((q8_0_gemv_multi_f32_kernel<2u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((q8_0_gemv_multi_f32_kernel<3u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((q8_0_gemv_multi_f32_kernel<4u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 5u: hipLaunchKernelGGL((q8_0_gemv_multi_f32_kernel<5u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 6u: hipLaunchKernelGGL((q8_0_gemv_multi_f32_kernel<6u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 7u: hipLaunchKernelGGL((q8_0_gemv_multi_f32_kernel<7u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 8u: hipLaunchKernelGGL((q8_0_gemv_multi_f32_kernel<8u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        default: break;
    }
}

extern "C" bool ds41_rocm_q8_0_matmul_f32(float       *out_TxR,
                                          const void  *w_q8_0,
                                          const float *in_TxC,
                                          uint32_t     T,
                                          uint32_t     rows,
                                          uint32_t     cols,
                                          void        *stream)
{
    if (T == 0u || rows == 0u) return true;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint8_t *w = static_cast<const uint8_t *>(w_q8_0);
    if (T <= 8u) {
        launch_q8_0_gemv_exact_chunk(out_TxR, w, in_TxC, T, rows, cols, st);
    } else if ((cols % 64u) != 0u) {
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tn = (T - t0 < 8u) ? (T - t0) : 8u;
            launch_q8_0_gemv_exact_chunk(out_TxR + (size_t)t0 * rows, w, in_TxC + (size_t)t0 * cols, tn, rows, cols, st);
        }
    } else {
        dim3 grid((T + 63u) / 64u, (rows + 63u) / 64u, 1u);
        hipLaunchKernelGGL(q8_0_wmma_64x64_f32_kernel, grid, dim3(128u), 0, st,
                           out_TxR, w, in_TxC, T, rows, cols, 1u);
    }
    return hipGetLastError() == hipSuccess;
}

static void launch_q8_0_grouped_exact_chunk(float *out, const uint8_t *w, const float *in,
                                            uint32_t T, uint32_t G, uint32_t R, uint32_t C, hipStream_t st)
{
    const uint32_t rblk = (R + 3u) / 4u;
    switch (T) {
        case 1u: hipLaunchKernelGGL(q8_0_grouped_gemv_4warp_f32_kernel, dim3(rblk, 1u, G), dim3(128u), 0, st, out, w, in, 1u, G, R, C); break;
        case 2u: hipLaunchKernelGGL((q8_0_grouped_gemv_multi_f32_kernel<2u>), dim3(rblk, G), dim3(128u), 0, st, out, w, in, G, R, C); break;
        case 3u: hipLaunchKernelGGL((q8_0_grouped_gemv_multi_f32_kernel<3u>), dim3(rblk, G), dim3(128u), 0, st, out, w, in, G, R, C); break;
        case 4u: hipLaunchKernelGGL((q8_0_grouped_gemv_multi_f32_kernel<4u>), dim3(rblk, G), dim3(128u), 0, st, out, w, in, G, R, C); break;
        case 5u: hipLaunchKernelGGL((q8_0_grouped_gemv_multi_f32_kernel<5u>), dim3(rblk, G), dim3(128u), 0, st, out, w, in, G, R, C); break;
        case 6u: hipLaunchKernelGGL((q8_0_grouped_gemv_multi_f32_kernel<6u>), dim3(rblk, G), dim3(128u), 0, st, out, w, in, G, R, C); break;
        case 7u: hipLaunchKernelGGL((q8_0_grouped_gemv_multi_f32_kernel<7u>), dim3(rblk, G), dim3(128u), 0, st, out, w, in, G, R, C); break;
        case 8u: hipLaunchKernelGGL((q8_0_grouped_gemv_multi_f32_kernel<8u>), dim3(rblk, G), dim3(128u), 0, st, out, w, in, G, R, C); break;
        default: break;
    }
}

extern "C" bool ds41_rocm_q8_0_grouped_matmul_f32(float       *out_TxGxR,
                                                  const void  *w_q8_0,
                                                  const float *in_TxGxC,
                                                  uint32_t     T,
                                                  uint32_t     groups,
                                                  uint32_t     rows_per_group,
                                                  uint32_t     cols_per_group,
                                                  void        *stream)
{
    if (T == 0u || groups == 0u) return true;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint8_t *w = static_cast<const uint8_t *>(w_q8_0);
    if (T <= 8u) {
        launch_q8_0_grouped_exact_chunk(out_TxGxR, w, in_TxGxC, T, groups, rows_per_group, cols_per_group, st);
    } else if ((cols_per_group % 64u) != 0u) {
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tn = (T - t0 < 8u) ? (T - t0) : 8u;
            launch_q8_0_grouped_exact_chunk(out_TxGxR + (size_t)t0 * groups * rows_per_group, w,
                                            in_TxGxC + (size_t)t0 * groups * cols_per_group,
                                            tn, groups, rows_per_group, cols_per_group, st);
        }
    } else {
        dim3 grid((T + 63u) / 64u, (rows_per_group + 63u) / 64u, groups);
        hipLaunchKernelGGL(q8_0_wmma_64x64_f32_kernel, grid, dim3(128u), 0, st,
                           out_TxGxR, w, in_TxGxC,
                           T, rows_per_group, cols_per_group, groups);
    }
    return hipGetLastError() == hipSuccess;
}

static void launch_bf16_gemv_exact_chunk(float *out, const uint16_t *w, const float *in,
                                         uint32_t T, uint32_t rows, uint32_t cols, hipStream_t st)
{
    const uint32_t rblk = (rows + 3u) / 4u;
    switch (T) {
        case 1u: hipLaunchKernelGGL(bf16_gemv_4warp_f32_kernel, dim3(rblk, 1u), dim3(128u), 0, st, out, w, in, 1u, rows, cols); break;
        case 2u: hipLaunchKernelGGL((bf16_gemv_multi_f32_kernel<2u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 3u: hipLaunchKernelGGL((bf16_gemv_multi_f32_kernel<3u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 4u: hipLaunchKernelGGL((bf16_gemv_multi_f32_kernel<4u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 5u: hipLaunchKernelGGL((bf16_gemv_multi_f32_kernel<5u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 6u: hipLaunchKernelGGL((bf16_gemv_multi_f32_kernel<6u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 7u: hipLaunchKernelGGL((bf16_gemv_multi_f32_kernel<7u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        case 8u: hipLaunchKernelGGL((bf16_gemv_multi_f32_kernel<8u>), dim3(rblk), dim3(128u), 0, st, out, w, in, rows, cols); break;
        default: break;
    }
}

extern "C" bool ds41_rocm_bf16_matmul_f32(float          *out_TxR,
                                          const uint16_t *w_bf16,
                                          const float    *in_TxC,
                                          uint32_t        T,
                                          uint32_t        rows,
                                          uint32_t        cols,
                                          bool            force_exact_f32,
                                          void           *stream)
{
    if (T == 0u || rows == 0u) return true;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (T <= 8u) {
        launch_bf16_gemv_exact_chunk(out_TxR, w_bf16, in_TxC, T, rows, cols, st);
    } else if (force_exact_f32 || (cols % 64u) != 0u) {
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tn = (T - t0 < 8u) ? (T - t0) : 8u;
            launch_bf16_gemv_exact_chunk(out_TxR + (size_t)t0 * rows, w_bf16, in_TxC + (size_t)t0 * cols, tn, rows, cols, st);
        }
    } else {
        dim3 grid((T + 63u) / 64u, (rows + 63u) / 64u, 1u);
        hipLaunchKernelGGL(bf16_wmma_64x64_f32_kernel, grid, dim3(128u), 0, st,
                           out_TxR, w_bf16, in_TxC, T, rows, cols);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_dequant_q8_0_f32(float      *out_f32,
                                           const void *in_q8_0,
                                           uint64_t    n_blocks_32,
                                           void       *stream)
{
    if (n_blocks_32 == 0u) return true;
    const uint64_t elems = n_blocks_32 * 32u;
    hipLaunchKernelGGL(dequant_q8_0_f32_kernel,
                       dim3(static_cast<uint32_t>((elems + 255u) / 256u)), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_f32, static_cast<const uint8_t *>(in_q8_0), n_blocks_32);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_engram_gate_add_inplace(float          *inpL_Tx4xH,
                                                  const float    *kv_Tx25600,
                                                  const uint16_t *engram_k_4xH_bf16,
                                                  const uint16_t *engram_q_4xH_bf16,
                                                  uint32_t        T,
                                                  uint32_t        hidden_size,
                                                  float           rms_eps,
                                                  void           *stream)
{
    if (T == 0u) return true;
    hipLaunchKernelGGL(engram_gate_add_kernel, dim3(DS41_HC_MULT, T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), inpL_Tx4xH, kv_Tx25600,
                       engram_k_4xH_bf16, engram_q_4xH_bf16, T, hidden_size, rms_eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_rope_norm_inplace(float          *x_TxHxD,
                                            const int32_t  *pos_dev,
                                            int32_t         pos0,
                                            uint32_t        T,
                                            uint32_t        n_heads,
                                            uint32_t        head_dim,
                                            uint32_t        n_offs,
                                            uint32_t        n_dims,
                                            bool            forward,
                                            bool            is_yarn,
                                            void           *stream)
{
    if (T == 0u || n_heads == 0u) return true;
    float corr[2] = { 0.0f, 0.0f };
    if (is_yarn) compute_yarn_corr_dims(corr);
    hipLaunchKernelGGL(rope_norm_inplace_kernel, dim3(n_heads, T), dim3(32u), 0,
                       static_cast<hipStream_t>(stream), x_TxHxD, pos_dev, pos0,
                       T, n_heads, head_dim, n_offs, n_dims, forward, is_yarn, corr[0], corr[1]);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_write_raw_kv_f16(uint16_t    *raw_kv_ring_f16,
                                           const float *kv_Tx512_f32,
                                           uint32_t     pos0,
                                           uint32_t     T,
                                           uint32_t     ring_cap,
                                           void        *stream)
{
    if (T == 0u) return true;
    hipLaunchKernelGGL(write_raw_kv_f16_kernel, dim3(2u, T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), raw_kv_ring_f16, kv_Tx512_f32, pos0, T, ring_cap);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_compress_ratio2(void        *comp_kv_cache,
                                          float       *latent_pre_out,
                                          int32_t     *emit_pos_dev,
                                          float       *carry_kv_512,
                                          float       *carry_score_512,
                                          const float *state_kv_Tx512,
                                          const float *state_score_Tx512,
                                          const float *comp_norm_512,
                                          uint32_t     pos0,
                                          uint32_t     T,
                                          float        rms_eps,
                                          bool         compact_kv,
                                          void        *stream)
{
    if (T == 0u) return true;
    const uint32_t n_emit = ((pos0 + T) >> 1) - (pos0 >> 1);
    const uint32_t save_carry = ((pos0 + T) & 1u);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (n_emit > 0u) {
        float corr[2];
        compute_yarn_corr_dims(corr);
        if (compact_kv) {
            hipLaunchKernelGGL((compress_ratio2_kernel<true>), dim3(n_emit), dim3(256u), 0, st,
                               comp_kv_cache, latent_pre_out, emit_pos_dev, carry_kv_512, carry_score_512,
                               state_kv_Tx512, state_score_Tx512, comp_norm_512, pos0, n_emit,
                               rms_eps, corr[0], corr[1]);
        } else {
            hipLaunchKernelGGL((compress_ratio2_kernel<false>), dim3(n_emit), dim3(256u), 0, st,
                               comp_kv_cache, latent_pre_out, emit_pos_dev, carry_kv_512, carry_score_512,
                               state_kv_Tx512, state_score_Tx512, comp_norm_512, pos0, n_emit,
                               rms_eps, corr[0], corr[1]);
        }
    }
    if (save_carry) {
        hipLaunchKernelGGL(save_ratio2_carry_kernel, dim3(1u), dim3(256u), 0, st,
                           carry_kv_512, carry_score_512,
                           state_kv_Tx512 + (size_t)(T - 1u) * DS41_ATTN_HEAD_DIM,
                           state_score_Tx512 + (size_t)(T - 1u) * DS41_ATTN_HEAD_DIM);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_compress_ratio1(void        *comp_kv_cache,
                                          float       *latent_pre_out,
                                          const float *state_kv_Tx512,
                                          const float *comp_norm_512,
                                          uint32_t     pos0,
                                          uint32_t     T,
                                          float        rms_eps,
                                          bool         compact_kv,
                                          void        *stream)
{
    if (T == 0u) return true;
    float corr[2];
    compute_yarn_corr_dims(corr);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (compact_kv) {
        hipLaunchKernelGGL((compress_ratio1_kernel<true>), dim3(T), dim3(256u), 0, st,
                           comp_kv_cache, latent_pre_out, state_kv_Tx512, comp_norm_512,
                           pos0, T, rms_eps, corr[0], corr[1]);
    } else {
        hipLaunchKernelGGL((compress_ratio1_kernel<false>), dim3(T), dim3(256u), 0, st,
                           comp_kv_cache, latent_pre_out, state_kv_Tx512, comp_norm_512,
                           pos0, T, rms_eps, corr[0], corr[1]);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_write_idx_k(void          *idx_k_cache,
                                      const float   *idx_k_raw_Nx128,
                                      const float   *k_norm_128,
                                      const int32_t *pos_dev,
                                      int32_t        pos0,
                                      uint32_t       first_row,
                                      uint32_t       n_emit,
                                      float          rms_eps,
                                      bool           compact_kv,
                                      void          *stream)
{
    if (n_emit == 0u) return true;
    float corr[2];
    compute_yarn_corr_dims(corr);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (compact_kv) {
        hipLaunchKernelGGL((write_idx_k_kernel<true>), dim3(n_emit), dim3(128u), 0, st,
                           idx_k_cache, idx_k_raw_Nx128, k_norm_128, pos_dev, pos0, first_row, n_emit,
                           rms_eps, corr[0], corr[1]);
    } else {
        hipLaunchKernelGGL((write_idx_k_kernel<false>), dim3(n_emit), dim3(128u), 0, st,
                           idx_k_cache, idx_k_raw_Nx128, k_norm_128, pos_dev, pos0, first_row, n_emit,
                           rms_eps, corr[0], corr[1]);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_indexer_score_dense(float       *scores_TxNcomp,
                                              const float *q_Tx32x128,
                                              const void  *k_cache,
                                              const float *w_Tx32,
                                              uint32_t     pos0,
                                              uint32_t     T,
                                              uint32_t     n_comp,
                                              uint32_t     ratio,
                                              bool         compact_kv,
                                              void        *stream)
{
    if (T == 0u || n_comp == 0u) return true;
    dim3 grid((n_comp + 255u) / 256u, (T + 15u) / 16u, 1u);
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (compact_kv) {
        hipLaunchKernelGGL((indexer_score_dense_kernel<true>), grid, dim3(256u), 0, st,
                           scores_TxNcomp, q_Tx32x128, k_cache, w_Tx32, pos0, T, n_comp, ratio);
    } else {
        hipLaunchKernelGGL((indexer_score_dense_kernel<false>), grid, dim3(256u), 0, st,
                           scores_TxNcomp, q_Tx32x128, k_cache, w_Tx32, pos0, T, n_comp, ratio);
    }
    return hipGetLastError() == hipSuccess;
}

static inline uint32_t choose_topk_chunks(uint32_t T, uint32_t ncols, uint32_t k_out, size_t scratch_cap_elems)
{
    if (T == 0u || k_out == 0u || ncols < 32768u || scratch_cap_elems == 0u || T >= 32u) return 1u;
    const size_t per_chunk = (size_t)T * k_out;
    if (per_chunk == 0u || scratch_cap_elems < 2u * per_chunk) return 1u;
    const uint32_t max_p_mem = static_cast<uint32_t>(scratch_cap_elems / per_chunk);
    const uint32_t max_p_len = ncols / (2u * k_out);
    uint32_t target_p = (ncols >= 262144u) ? 32u : ((ncols >= 65536u) ? 16u : 8u);
    if (T >= 16u && target_p > 4u) target_p = 4u;
    else if (T >= 8u && target_p > 8u) target_p = 8u;
    uint32_t P = target_p;
    if (P > max_p_mem) P = max_p_mem;
    if (P > max_p_len) P = max_p_len;
    return (P >= 2u) ? P : 1u;
}

extern "C" bool ds41_rocm_topk_rows_f32_ex(int32_t     *out_idx_TxK,
                                           const float *scores_TxN,
                                           float       *stage_scores_opt,
                                           int32_t     *stage_cols_opt,
                                           size_t       stage_cap_elems,
                                           uint32_t     T,
                                           uint32_t     ncols,
                                           uint32_t     k_out,
                                           void        *stream)
{
    if (T == 0u || k_out == 0u) return true;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint32_t P = (stage_scores_opt && stage_cols_opt)
        ? choose_topk_chunks(T, ncols, k_out, stage_cap_elems)
        : 1u;
    if (P >= 2u) {
        hipLaunchKernelGGL(topk_chunk_radix_kernel, dim3(P, T), dim3(256u), 0, st,
                           stage_scores_opt, stage_cols_opt, scores_TxN, T, ncols, k_out, P);
        hipLaunchKernelGGL(topk_merge_radix_kernel, dim3(T), dim3(256u), 0, st,
                           out_idx_TxK, stage_scores_opt, stage_cols_opt, T, P * k_out, k_out);
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL(topk_rows_radix_kernel, dim3(T), dim3(256u), 0, st,
                       out_idx_TxK, scores_TxN, T, ncols, k_out);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_topk_rows_f32(int32_t     *out_idx_TxK,
                                        const float *scores_TxN,
                                        uint32_t     T,
                                        uint32_t     ncols,
                                        uint32_t     k_out,
                                        void        *stream)
{
    return ds41_rocm_topk_rows_f32_ex(out_idx_TxK, scores_TxN, nullptr, nullptr, 0u, T, ncols, k_out, stream);
}

extern "C" bool ds41_rocm_select_cand_blocks_ex(int32_t     *cand_blocks_TxNkeep,
                                                float       *scratch_blk_scores_TxNblk,
                                                float       *stage_scores_opt,
                                                int32_t     *stage_cols_opt,
                                                size_t       stage_cap_elems,
                                                const float *scores_TxNcomp,
                                                uint32_t     pos0,
                                                uint32_t     T,
                                                uint32_t     n_comp,
                                                uint32_t     n_keep,
                                                void        *stream)
{
    if (T == 0u || n_comp == 0u || n_keep == 0u) return true;
    const uint32_t n_blk = (n_comp + DS41_CANDIDATE_BLOCK_SIZE - 1u) / DS41_CANDIDATE_BLOCK_SIZE;
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(cand_pool_and_pin_kernel, dim3((n_blk + 255u) / 256u, T), dim3(256u), 0, st,
                       scratch_blk_scores_TxNblk, scores_TxNcomp, pos0, T, n_comp, n_blk);
    return ds41_rocm_topk_rows_f32_ex(cand_blocks_TxNkeep, scratch_blk_scores_TxNblk,
                                      stage_scores_opt, stage_cols_opt, stage_cap_elems,
                                      T, n_blk, n_keep, stream);
}

extern "C" bool ds41_rocm_select_cand_blocks(int32_t     *cand_blocks_TxNkeep,
                                             float       *scratch_blk_scores_TxNblk,
                                             const float *scores_TxNcomp,
                                             uint32_t     pos0,
                                             uint32_t     T,
                                             uint32_t     n_comp,
                                             uint32_t     n_keep,
                                             void        *stream)
{
    return ds41_rocm_select_cand_blocks_ex(cand_blocks_TxNkeep, scratch_blk_scores_TxNblk,
                                           nullptr, nullptr, 0u, scores_TxNcomp, pos0, T, n_comp, n_keep, stream);
}

extern "C" bool ds41_rocm_indexer_cand_topk(int32_t       *out_idx_TxK,
                                            float         *scratch_cand_scores_TxNcand,
                                            int32_t       *scratch_local_idx_TxK,
                                            const float   *q_Tx32x128,
                                            const void    *k_cache,
                                            const float   *w_Tx32,
                                            const int32_t *cand_blocks_TxNkeep,
                                            uint32_t       pos0,
                                            uint32_t       T,
                                            uint32_t       n_comp,
                                            uint32_t       n_keep,
                                            uint32_t       k_out,
                                            bool           compact_kv,
                                            void          *stream)
{
    if (T == 0u || n_keep == 0u || k_out == 0u) return true;
    const uint32_t n_cand = n_keep * DS41_CANDIDATE_BLOCK_SIZE;
    hipStream_t st = static_cast<hipStream_t>(stream);
    dim3 sgrid((n_cand + 255u) / 256u, T, 1u);
    if (compact_kv) {
        hipLaunchKernelGGL((indexer_cand_score_kernel<true>), sgrid, dim3(256u), 0, st,
                           scratch_cand_scores_TxNcand, q_Tx32x128, k_cache, w_Tx32,
                           cand_blocks_TxNkeep, pos0, T, n_comp, n_keep);
    } else {
        hipLaunchKernelGGL((indexer_cand_score_kernel<false>), sgrid, dim3(256u), 0, st,
                           scratch_cand_scores_TxNcand, q_Tx32x128, k_cache, w_Tx32,
                           cand_blocks_TxNkeep, pos0, T, n_comp, n_keep);
    }
    hipLaunchKernelGGL(topk_rows_radix_kernel, dim3(T), dim3(256u), 0, st,
                       scratch_local_idx_TxK, scratch_cand_scores_TxNcand, T, n_cand, k_out);
    hipLaunchKernelGGL(indexer_cand_map_kernel, dim3((k_out + 255u) / 256u, T), dim3(256u), 0, st,
                       out_idx_TxK, scratch_local_idx_TxK, scratch_cand_scores_TxNcand,
                       cand_blocks_TxNkeep, T, n_keep, k_out);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_sparse_attn(float          *out_Tx64x512,
                                      float          *splitk_scratch,
                                      const float    *q_Tx64x512,
                                      const uint16_t *raw_kv_ring_f16,
                                      uint32_t        raw_ring_cap,
                                      uint32_t        raw_valid_from,
                                      const void     *comp_kv_cache_or_null,
                                      const int32_t  *topk_idx_TxK_or_null,
                                      uint32_t        k_sel,
                                      const float    *sinks_64,
                                      uint32_t        pos0,
                                      uint32_t        T,
                                      uint32_t        ratio,
                                      bool            compact_kv,
                                      void           *stream)
{
    if (T == 0u) return true;
    const float scale = 1.0f / sqrtf(static_cast<float>(DS41_ATTN_HEAD_DIM));
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (T <= 16u) {
        const uint32_t pos_max = pos0 + T - 1u;
        const uint32_t n_raw_max = (pos_max + 1u < DS41_ATTN_SWA_WINDOW) ? (pos_max + 1u) : DS41_ATTN_SWA_WINDOW;
        const uint32_t n_vis_max = (ratio > 0u) ? ((pos_max + 1u) / ratio) : 0u;
        const uint32_t n_comp_max = (ratio > 0u && comp_kv_cache_or_null) ? (topk_idx_TxK_or_null ? k_sel : n_vis_max) : 0u;
        const uint32_t n_tot_max = n_raw_max + n_comp_max;
        /* Fixed 64-key split width whenever n_tot_max <= 1024 (DS4.1 max is 128 + 512 = 640)
         * so each query row gets an identical reduction partition regardless of batch size T. */
        uint32_t sel_per_split = 64u;
        uint32_t nsplit = (n_tot_max + sel_per_split - 1u) / sel_per_split;
        if (nsplit < 1u) nsplit = 1u;
        if (nsplit > 16u) {
            nsplit = 16u;
            sel_per_split = (((n_tot_max + nsplit - 1u) / nsplit) + 31u) & ~31u;
        }

        dim3 grid(DS41_ATTN_Q_HEADS / 16u, T, nsplit);
        dim3 block(32u, 16u, 1u);
        if (compact_kv) {
            hipLaunchKernelGGL((sparse_attn_f32_splitk_kernel<true, 16>), grid, block, 0, st,
                               q_Tx64x512, raw_kv_ring_f16, raw_ring_cap, raw_valid_from, comp_kv_cache_or_null,
                               topk_idx_TxK_or_null, k_sel, pos0, ratio, sel_per_split, splitk_scratch, scale);
        } else {
            hipLaunchKernelGGL((sparse_attn_f32_splitk_kernel<false, 16>), grid, block, 0, st,
                               q_Tx64x512, raw_kv_ring_f16, raw_ring_cap, raw_valid_from, comp_kv_cache_or_null,
                               topk_idx_TxK_or_null, k_sel, pos0, ratio, sel_per_split, splitk_scratch, scale);
        }
        hipLaunchKernelGGL(sparse_attn_f32_merge_kernel, dim3(DS41_ATTN_Q_HEADS, T), dim3(128u), 0, st,
                           splitk_scratch, static_cast<int>(nsplit), sinks_64, out_Tx64x512);
    } else {
        dim3 grid(DS41_ATTN_Q_HEADS / 16u, T, 1u);
        dim3 block(32u, 4u, 1u);
        if (compact_kv) {
            hipLaunchKernelGGL((sparse_attn_wmma_kernel<true>), grid, block, 0, st,
                               q_Tx64x512, raw_kv_ring_f16, raw_ring_cap, raw_valid_from, comp_kv_cache_or_null,
                               topk_idx_TxK_or_null, k_sel, sinks_64, out_Tx64x512, pos0, ratio, scale);
        } else {
            hipLaunchKernelGGL((sparse_attn_wmma_kernel<false>), grid, block, 0, st,
                               q_Tx64x512, raw_kv_ring_f16, raw_ring_cap, raw_valid_from, comp_kv_cache_or_null,
                               topk_idx_TxK_or_null, k_sel, sinks_64, out_Tx64x512, pos0, ratio, scale);
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_router_sqrtsoftplus_topk(uint16_t    *out_ids_TxK,
                                                   float       *out_weights_TxK,
                                                   const float *logits_TxE,
                                                   const float *exp_probs_b_E,
                                                   uint32_t     T,
                                                   uint32_t     n_experts,
                                                   uint32_t     top_k,
                                                   float        weight_scale,
                                                   void        *stream)
{
    if (T == 0u) return true;
    hipLaunchKernelGGL(router_sqrtsoftplus_topk_kernel, dim3(T), dim3(32u), 0,
                       static_cast<hipStream_t>(stream), out_ids_TxK, out_weights_TxK,
                       logits_TxE, exp_probs_b_E, T, n_experts, top_k, weight_scale);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_swiglu_clamp_f32(float       *out_f32,
                                           const float *gate_f32,
                                           const float *up_f32,
                                           uint64_t     count,
                                           float        limit,
                                           void        *stream)
{
    if (count == 0u) return true;
    hipLaunchKernelGGL(swiglu_clamp_f32_kernel, dim3(static_cast<uint32_t>((count + 255u) / 256u)),
                       dim3(256u), 0, static_cast<hipStream_t>(stream),
                       out_f32, gate_f32, up_f32, count, limit);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_q8_0_gate_up_swiglu_decode_f32(float       *out_f32,
                                                          const void  *w_gate_q8_0,
                                                          const void  *w_up_q8_0,
                                                          const float *in_f32,
                                                          uint32_t     rows,
                                                          uint32_t     cols,
                                                          float        clamp_limit,
                                                          void        *stream)
{
    if (rows == 0u) return true;
    hipLaunchKernelGGL(q8_0_gate_up_swiglu_decode_f32_kernel, dim3((rows + 3u) / 4u), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), out_f32,
                       static_cast<const uint8_t *>(w_gate_q8_0),
                       static_cast<const uint8_t *>(w_up_q8_0),
                       in_f32, rows, cols, clamp_limit);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_q8_0_gate_up_swiglu_f32(float       *out_TxR,
                                                  const void  *w_gate_q8_0,
                                                  const void  *w_up_q8_0,
                                                  const float *in_TxC,
                                                  uint32_t     T,
                                                  uint32_t     rows,
                                                  uint32_t     cols,
                                                  float        clamp_limit,
                                                  void        *stream)
{
    if (T == 0u || rows == 0u) return true;
    if (T > DS41_MAX_VERIFY_TOKENS) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint8_t *wg = static_cast<const uint8_t *>(w_gate_q8_0);
    const uint8_t *wu = static_cast<const uint8_t *>(w_up_q8_0);
    const uint32_t rblk = (rows + 3u) / 4u;
    switch (T) {
        case 1u: hipLaunchKernelGGL(q8_0_gate_up_swiglu_decode_f32_kernel, dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        case 2u: hipLaunchKernelGGL((q8_0_gate_up_swiglu_multi_f32_kernel<2u>), dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        case 3u: hipLaunchKernelGGL((q8_0_gate_up_swiglu_multi_f32_kernel<3u>), dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        case 4u: hipLaunchKernelGGL((q8_0_gate_up_swiglu_multi_f32_kernel<4u>), dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        case 5u: hipLaunchKernelGGL((q8_0_gate_up_swiglu_multi_f32_kernel<5u>), dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        case 6u: hipLaunchKernelGGL((q8_0_gate_up_swiglu_multi_f32_kernel<6u>), dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        case 7u: hipLaunchKernelGGL((q8_0_gate_up_swiglu_multi_f32_kernel<7u>), dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        case 8u: hipLaunchKernelGGL((q8_0_gate_up_swiglu_multi_f32_kernel<8u>), dim3(rblk), dim3(128u), 0, st, out_TxR, wg, wu, in_TxC, rows, cols, clamp_limit); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_mxfp4_gate_up_swiglu_decode_f32(float         *inter_f32,
                                                          const uint8_t *gate_packed,
                                                          const uint8_t *gate_scales,
                                                          const uint8_t *up_packed,
                                                          const uint8_t *up_scales,
                                                          const float   *input_f32,
                                                          uint32_t       inter_dim,
                                                          uint32_t       hidden_dim,
                                                          float          clamp_limit,
                                                          void          *stream)
{
    hipLaunchKernelGGL(mxfp4_gate_up_swiglu_decode_kernel, dim3((inter_dim + 3u) / 4u), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), inter_f32, gate_packed, gate_scales,
                       up_packed, up_scales, input_f32, inter_dim, hidden_dim, clamp_limit);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_mxfp4_down_decode_f32(float         *dst_slot_f32,
                                                const uint8_t *down_packed,
                                                const uint8_t *down_scales,
                                                const float   *inter_f32,
                                                uint32_t       hidden_dim,
                                                uint32_t       inter_dim,
                                                float          weight,
                                                void          *stream)
{
    hipLaunchKernelGGL(mxfp4_down_decode_4warp_kernel, dim3((hidden_dim + 3u) / 4u), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), dst_slot_f32, down_packed, down_scales,
                       inter_f32, hidden_dim, inter_dim, weight);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_mxfp4_decode_batch_f32(float          *inter_KxI,
                                                 float          *moe_slots_KxH,
                                                 const uint8_t  *expert_pool,
                                                 const float    *input_f32,
                                                 const uint32_t *pool_slots,
                                                 const uint32_t *out_ranks,
                                                 const float    *weights,
                                                 uint32_t        n_experts,
                                                 float           clamp_limit,
                                                 void           *stream)
{
    if (n_experts == 0u) return true;
    if (n_experts > DS41_EXPERTS_PER_TOKEN) return false;
    Ds41DecodeMoeBatchArgs args;
    memset(&args, 0, sizeof(args));
    for (uint32_t i = 0u; i < n_experts; ++i) {
        args.slot[i]   = pool_slots[i];
        args.rank[i]   = out_ranks[i];
        args.weight[i] = weights[i];
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(mxfp4_gate_up_swiglu_decode_batch_kernel,
                       dim3((DS41_MOE_INTERMEDIATE_SIZE + 3u) / 4u, n_experts), dim3(128u), 0, st,
                       inter_KxI, expert_pool, input_f32, args, clamp_limit);
    hipLaunchKernelGGL(mxfp4_down_decode_batch_kernel,
                       dim3((DS41_HIDDEN_SIZE + 3u) / 4u, n_experts), dim3(128u), 0, st,
                       moe_slots_KxH, expert_pool, inter_KxI, args);
    return hipGetLastError() == hipSuccess;
}

template <uint32_t M>
static void launch_mxfp4_verify_bucket(float *inter_f32, float *dst_slots_f32, const uint8_t *expert_pool,
                                       const float *input_TxH_f32, const uint32_t *tok_idx_dev,
                                       const uint32_t *dst_slot_dev, const float *wt_dev,
                                       const Ds41WmmaMoeArgs &args, uint32_t cnt, float clamp_limit, hipStream_t st)
{
    hipLaunchKernelGGL((mxfp4_gate_up_swiglu_verify_f32_kernel<M>),
                       dim3((DS41_MOE_INTERMEDIATE_SIZE + 3u) / 4u, cnt), dim3(128u), 0, st,
                       inter_f32, expert_pool, input_TxH_f32, tok_idx_dev, args, clamp_limit);
    hipLaunchKernelGGL((mxfp4_down_verify_f32_kernel<M>),
                       dim3((DS41_HIDDEN_SIZE + 3u) / 4u, cnt), dim3(128u), 0, st,
                       dst_slots_f32, expert_pool, inter_f32, dst_slot_dev, wt_dev, args);
}

extern "C" bool ds41_rocm_mxfp4_verify_f32_batch(float                    *inter_f32,
                                                 float                    *dst_slots_f32,
                                                 const uint8_t            *expert_pool,
                                                 const float              *input_TxH_f32,
                                                 const uint32_t           *tok_idx_dev,
                                                 const uint32_t           *dst_slot_dev,
                                                 const float              *wt_dev,
                                                 const ds41_wmma_moe_item *items_host,
                                                 uint32_t                  n_experts,
                                                 float                     clamp_limit,
                                                 void                     *stream)
{
    if (n_experts == 0u) return true;
    hipStream_t st = static_cast<hipStream_t>(stream);

    /* Bucket items by exact token count m in [1..8] so every kernel has static VGPR indexing & zero spills. */
    for (uint32_t m = 1u; m <= DS41_MAX_VERIFY_TOKENS; ++m) {
        Ds41WmmaMoeArgs args;
        uint32_t cnt = 0u;
        auto flush = [&]() {
            if (cnt == 0u) return;
            switch (m) {
                case 1u: launch_mxfp4_verify_bucket<1u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                case 2u: launch_mxfp4_verify_bucket<2u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                case 3u: launch_mxfp4_verify_bucket<3u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                case 4u: launch_mxfp4_verify_bucket<4u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                case 5u: launch_mxfp4_verify_bucket<5u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                case 6u: launch_mxfp4_verify_bucket<6u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                case 7u: launch_mxfp4_verify_bucket<7u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                case 8u: launch_mxfp4_verify_bucket<8u>(inter_f32, dst_slots_f32, expert_pool, input_TxH_f32, tok_idx_dev, dst_slot_dev, wt_dev, args, cnt, clamp_limit, st); break;
                default: break;
            }
            cnt = 0u;
        };
        for (uint32_t i = 0u; i < n_experts; ++i) {
            if (items_host[i].count == 0u || items_host[i].count > DS41_MAX_VERIFY_TOKENS) return false;
            if (items_host[i].count != m) continue;
            if (cnt == 0u) memset(&args, 0, sizeof(args));
            args.slot[cnt]       = items_host[i].slot;
            args.count[cnt]      = items_host[i].count;
            args.assign_off[cnt] = items_host[i].assign_off;
            args.inter_off[cnt]  = items_host[i].inter_off;
            cnt++;
            if (cnt == DS41_WMMA_MOE_MAX_BATCH) flush();
        }
        flush();
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_mxfp4_swiglu_wmma_batch(uint16_t                 *inter_bf16,
                                                  float                    *dst_slots_f32,
                                                  const uint8_t            *expert_pool,
                                                  const uint16_t           *input_TxH_bf16,
                                                  const uint32_t           *tok_idx_dev,
                                                  const uint32_t           *dst_slot_dev,
                                                  const float              *wt_dev,
                                                  const ds41_wmma_moe_item *items_host,
                                                  uint32_t                  n_experts,
                                                  uint32_t                  max_m,
                                                  float                     clamp_limit,
                                                  void                     *stream)
{
    if (n_experts == 0u || max_m == 0u) return true;
    if (n_experts > DS41_WMMA_MOE_MAX_BATCH) return false;

    Ds41WmmaMoeArgs args;
    memset(&args, 0, sizeof(args));
    for (uint32_t i = 0u; i < n_experts; ++i) {
        args.slot[i]       = items_host[i].slot;
        args.count[i]      = items_host[i].count;
        args.assign_off[i] = items_host[i].assign_off;
        args.inter_off[i]  = items_host[i].inter_off;
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint32_t n_tiles_gu = (DS41_MOE_INTERMEDIATE_SIZE + 63u) / 64u; /* 36 */
    const uint32_t n_tiles_dn = (DS41_HIDDEN_SIZE + 63u) / 64u;           /* 80 */

    if (max_m <= 16u) {
        hipLaunchKernelGGL((mxfp4_swiglu_wmma_16x64_w2_kernel<true>),
                           dim3(n_tiles_gu, 1u, n_experts), dim3(64u), 0, st,
                           inter_bf16, dst_slots_f32, expert_pool, input_TxH_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args, clamp_limit);
        hipLaunchKernelGGL((mxfp4_swiglu_wmma_16x64_w2_kernel<false>),
                           dim3(n_tiles_dn, 1u, n_experts), dim3(64u), 0, st,
                           inter_bf16, dst_slots_f32, expert_pool, input_TxH_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args, clamp_limit);
    } else {
        const uint32_t m_tiles = (max_m + 31u) / 32u;
        hipLaunchKernelGGL((mxfp4_swiglu_wmma_32x64_w4_kernel<true>),
                           dim3(n_tiles_gu, m_tiles, n_experts), dim3(128u), 0, st,
                           inter_bf16, dst_slots_f32, expert_pool, input_TxH_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args, clamp_limit);
        hipLaunchKernelGGL((mxfp4_swiglu_wmma_32x64_w4_kernel<false>),
                           dim3(n_tiles_dn, m_tiles, n_experts), dim3(128u), 0, st,
                           inter_bf16, dst_slots_f32, expert_pool, input_TxH_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args, clamp_limit);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_moe_reduce_add_shared_f32(float       *out_TxH,
                                                    const float *moe_slots_TxKxH,
                                                    const float *shared_TxH,
                                                    uint32_t     T,
                                                    uint32_t     top_k,
                                                    uint32_t     hidden_dim,
                                                    void        *stream)
{
    if (T == 0u) return true;
    const uint64_t nr = (uint64_t)T * hidden_dim;
    hipLaunchKernelGGL(moe_reduce_add_shared_f32_kernel,
                       dim3(static_cast<uint32_t>((nr + 255u) / 256u)), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_TxH, moe_slots_TxKxH, shared_TxH, T, top_k, hidden_dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_rocm_gguf_mxfp4_unpack_ocp(uint8_t       *dst_slot,
                                                const uint8_t *raw_gate_gguf,
                                                const uint8_t *raw_up_gguf,
                                                const uint8_t *raw_down_gguf,
                                                void          *stream)
{
    const uint32_t n_blocks = static_cast<uint32_t>(DS41_EXPERT_MAT_SCALE_BYTES); /* 368,640 */
    const uint32_t grid = (n_blocks + 255u) / 256u;
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(gguf_mxfp4_unpack_mat_kernel, dim3(grid), dim3(256u), 0, st,
                       dst_slot + DS41_EXPERT_GATE_PACKED_OFF, dst_slot + DS41_EXPERT_GATE_SCALE_OFF, raw_gate_gguf, n_blocks);
    hipLaunchKernelGGL(gguf_mxfp4_unpack_mat_kernel, dim3(grid), dim3(256u), 0, st,
                       dst_slot + DS41_EXPERT_UP_PACKED_OFF, dst_slot + DS41_EXPERT_UP_SCALE_OFF, raw_up_gguf, n_blocks);
    hipLaunchKernelGGL(gguf_mxfp4_unpack_mat_kernel, dim3(grid), dim3(256u), 0, st,
                       dst_slot + DS41_EXPERT_DOWN_PACKED_OFF, dst_slot + DS41_EXPERT_DOWN_SCALE_OFF, raw_down_gguf, n_blocks);
    return hipGetLastError() == hipSuccess;
}

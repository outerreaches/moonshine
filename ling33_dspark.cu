#include "ling33_dspark.h"
#include "ling33_rocm_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdarg.h>
#include <string>
#include <vector>

namespace {

static constexpr uint32_t kRingCap     = LING33_DSPARK_SWA_WINDOW; /* 2048 (power of 2!) */
static constexpr uint32_t kMaxInject   = 256u;
static constexpr uint32_t kBlockSize   = LING33_DSPARK_BLOCK_SIZE; /* 5 */
static constexpr uint32_t kNumExperts  = LING33_DSPARK_ROUTED_EXPERTS; /* 128 */
static constexpr uint32_t kTopK        = LING33_DSPARK_EXPERTS_PER_TOK; /* 4 */
static constexpr uint32_t kMarkovRank  = LING33_DSPARK_MARKOV_RANK; /* 256 */

static void set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (!error || error_size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

static uint64_t align_up(uint64_t v, uint64_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t h)
{
    return __uint_as_float(static_cast<uint32_t>(h) << 16u);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16_rne(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

__device__ __forceinline__ float d_warp_sum32(float v)
{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float d_block_sum_256(float v, float *smem)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = d_warp_sum32(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8u) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0u) {
        tot += __shfl_xor(tot, 4, 32);
        tot += __shfl_xor(tot, 2, 32);
        tot += __shfl_xor(tot, 1, 32);
        if (lane == 0u) smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void d_rope_cos_sin(uint32_t pos, uint32_t p, float &c, float &s)
{
    const float inv = powf(LING33_ROPE_THETA, -static_cast<float>(2u * p) / 64.0f);
    sincosf(static_cast<float>(pos) * inv, &s, &c);
}

__device__ __constant__ float kDsparkMxfp4Mag[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

__device__ __forceinline__ float d_mxfp4_nib(uint8_t nib)
{
    const float v = kDsparkMxfp4Mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float d_e8m0(uint8_t e)
{
    return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

/* ============================================================================
 * 1. KV Ring / Ephemeral Pack (kv_a_layernorm(latent[:512]) + RoPE(k_rot[64]))
 * ============================================================================ */

__global__ void k_dspark_pack_kv(uint16_t       *dst_bf16,   /* [ring_cap or T, 576] */
                                 const float    *kv_a_Tx576, /* raw kv_a_proj_with_mqa output */
                                 const uint16_t *kv_norm_512,
                                 uint32_t        T,
                                 uint32_t        pos0,
                                 uint32_t        ring_mask)  /* kRingCap-1 for ring, 0 for linear [0..T-1] */
{
    __shared__ float smem[8];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float *src = kv_a_Tx576 + static_cast<size_t>(t) * 576u;
    const uint32_t row = (ring_mask > 0u) ? ((pos0 + t) & ring_mask) : t;
    uint16_t *dst = dst_bf16 + static_cast<size_t>(row) * 576u;

    /* RMSNorm on first 512 channels matching BailingMoeV3RMSNorm: w * bf16(x * rstd) */
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < 512u; i += blockDim.x) {
        const float v = src[i];
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(d_block_sum_256(sq, smem) * (1.0f / 512.0f) + LING33_RMS_NORM_EPS);
    for (uint32_t i = threadIdx.x; i < 512u; i += blockDim.x) {
        const float normed = d_bf16_to_f32(d_f32_to_bf16_rne(src[i] * inv_rms));
        dst[i] = d_f32_to_bf16_rne(d_bf16_to_f32(kv_norm_512[i]) * normed);
    }
    if (threadIdx.x < 32u) {
        const uint32_t p = threadIdx.x;
        float cs, sn;
        d_rope_cos_sin(pos0 + t, p, cs, sn);
        const float xe = src[512u + 2u * p];
        const float xo = src[512u + 2u * p + 1u];
        dst[512u + 2u * p]      = d_f32_to_bf16_rne(xe * cs - xo * sn);
        dst[512u + 2u * p + 1u] = d_f32_to_bf16_rne(xo * cs + xe * sn);
    }
}

/* ============================================================================
 * 2. Non-Causal SWA-2048 Absorbed MLA Attention (ENCODER_ONLY on noise block)
 *    Grid = (64 heads, n_draft), Block = 256 threads.
 * ============================================================================ */

__global__ void k_dspark_noncausal_swa_mla_f32(float          *out_ctx_Tx64x512,
                                               const float    *q_full_Tx64x576,
                                               const uint16_t *kv_ring_2048x576,
                                               const uint16_t *noise_kv_Tx576,
                                               uint32_t        pos0,
                                               uint32_t        n_draft,
                                               uint32_t        valid_from,
                                               float           scale)
{
    const uint32_t h = blockIdx.x; /* 0..63 */
    const uint32_t t = blockIdx.y; /* 0..n_draft-1 */
    if (t >= n_draft) return;

    __shared__ float sQ[576];
    __shared__ float sRed[8];

    const float *qh = q_full_Tx64x576 + (static_cast<size_t>(t) * 64u + h) * 576u;
    for (uint32_t i = threadIdx.x; i < 576u; i += blockDim.x) sQ[i] = qh[i];
    __syncthreads();

    const uint32_t pos = pos0 + t;
    uint32_t raw_start = (pos >= kRingCap - 1u) ? (pos - (kRingCap - 1u)) : 0u;
    if (raw_start < valid_from) raw_start = valid_from;
    const uint32_t n_inj = (pos0 > raw_start) ? (pos0 - raw_start) : 0u;
    const uint32_t n_tot = n_inj + n_draft;

    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + 256u;
    float acc0 = 0.0f, acc1 = 0.0f;
    float max_l = -1e38f;
    float sum_e = 0.0f;

    for (uint32_t ki = 0u; ki < n_tot; ++ki) {
        const uint16_t *krow = (ki < n_inj)
            ? (kv_ring_2048x576 + static_cast<size_t>((raw_start + ki) & (kRingCap - 1u)) * 576u)
            : (noise_kv_Tx576   + static_cast<size_t>(ki - n_inj) * 576u);

        const float v0 = d_bf16_to_f32(krow[d0]);
        const float v1 = d_bf16_to_f32(krow[d1]);
        float partial = sQ[d0] * v0 + sQ[d1] * v1;
        if (threadIdx.x < 64u) {
            partial = fmaf(sQ[512u + threadIdx.x], d_bf16_to_f32(krow[512u + threadIdx.x]), partial);
        }
        const float logit = d_block_sum_256(partial, sRed) * scale;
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
    float *dst = out_ctx_Tx64x512 + (static_cast<size_t>(t) * 64u + h) * 512u;
    dst[d0] = acc0 * inv_s;
    dst[d1] = acc1 * inv_s;
}

/* ============================================================================
 * 3. Group-Limited Top-4 MoE Router (128 experts, n_group=8, topk_group=4, scale=2.5)
 * ============================================================================ */

__global__ void k_dspark_moe_route_128_top4(uint32_t    *out_idx,
                                            float       *out_wt,
                                            const float *logits,
                                            const float *expert_bias,
                                            uint32_t     T)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float scores[128];
    __shared__ float biased[128];
    __shared__ float grp_sc[8];
    __shared__ uint8_t grp_ok[8];

    const float *lr = logits + static_cast<size_t>(t) * 128u;
    if (threadIdx.x < 128u) {
        const float s = 1.0f / (1.0f + expf(-lr[threadIdx.x]));
        scores[threadIdx.x] = s;
        biased[threadIdx.x] = s + expert_bias[threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x < 8u) {
        const uint32_t g = threadIdx.x;
        float m0 = -1e38f, m1 = -1e38f;
        const uint32_t base = g * 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float v = biased[base + j];
            if (v > m0) { m1 = m0; m0 = v; }
            else if (v > m1) { m1 = v; }
        }
        grp_sc[g] = m0 + m1;
        grp_ok[g] = 0u;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            float best = -1e38f;
            int bg = -1;
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (!grp_ok[g] && grp_sc[g] > best) { best = grp_sc[g]; bg = static_cast<int>(g); }
            }
            if (bg >= 0) grp_ok[bg] = 1u;
        }
        uint32_t chosen[4] = { 0u, 0u, 0u, 0u };
        float    cb[4]     = { -1e38f, -1e38f, -1e38f, -1e38f };
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (!grp_ok[g]) continue;
            const uint32_t base = g * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t e = base + j;
                const float v = biased[e];
                if (v > cb[3]) {
                    uint32_t pos = 3u;
                    while (pos > 0u && v > cb[pos - 1u]) {
                        cb[pos] = cb[pos - 1u];
                        chosen[pos] = chosen[pos - 1u];
                        --pos;
                    }
                    cb[pos] = v;
                    chosen[pos] = e;
                }
            }
        }
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) wsum += scores[chosen[k]];
        const float inv = LING33_ROUTED_SCALING_FACTOR / (wsum + 1e-20f);
        for (uint32_t k = 0u; k < 4u; ++k) {
            out_idx[t * 4u + k] = chosen[k];
            out_wt[t * 4u + k]  = scores[chosen[k]] * inv;
        }
    }
}

/* ============================================================================
 * 4. Resident MoE Kernels (MXFP4 or Lossless BF16, Zero Mid-Layer Host Syncs!)
 * ============================================================================ */

__global__ __launch_bounds__(128)
void k_dspark_moe_mxfp4_gate_up_swiglu(float          *inter_TxKx1280,
                                       const uint8_t  *slab,
                                       const float    *in_Tx4096,
                                       const uint32_t *topk_ids)
{
    const uint32_t wid  = threadIdx.x >> 5u; /* 0..3 */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;
    const uint32_t pair = blockIdx.y; /* t * 4 + k */
    if (row >= 1280u) return;

    const uint32_t t   = pair >> 2u;
    const uint32_t eid = topk_ids[pair];
    const uint8_t *eb  = slab + static_cast<size_t>(eid) * LING33_MXFP4_EXPERT_SLOT_BYTES;
    const uint8_t *wg  = eb + LING33_MXFP4_EXPERT_GATE_OFF + static_cast<size_t>(row) * (128u * 17u);
    const uint8_t *wu  = eb + LING33_MXFP4_EXPERT_UP_OFF   + static_cast<size_t>(row) * (128u * 17u);
    const float   *xr  = in_Tx4096 + static_cast<size_t>(t) * 4096u;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = lane; b < 128u; b += 32u) {
        const float *xb = xr + (b << 5u);
        const uint8_t *bg = wg + static_cast<size_t>(b) * 17u;
        const uint8_t *bu = wu + static_cast<size_t>(b) * 17u;
        const float sg = d_e8m0(bg[0]);
        const float su = d_e8m0(bu[0]);
        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float x0 = xb[j], x1 = xb[16u + j];
            const uint8_t pg = bg[1u + j], pu = bu[1u + j];
            lg = fmaf(d_mxfp4_nib(pg & 0x0Fu), x0, lg);
            lg = fmaf(d_mxfp4_nib(pg >> 4u),   x1, lg);
            lu = fmaf(d_mxfp4_nib(pu & 0x0Fu), x0, lu);
            lu = fmaf(d_mxfp4_nib(pu >> 4u),   x1, lu);
        }
        ag = fmaf(lg, sg, ag);
        au = fmaf(lu, su, au);
    }
    ag = d_warp_sum32(ag);
    au = d_warp_sum32(au);
    if (lane == 0u) {
        inter_TxKx1280[static_cast<size_t>(pair) * 1280u + row] = (ag / (1.0f + expf(-ag))) * au;
    }
}

__global__ __launch_bounds__(128)
void k_dspark_moe_mxfp4_down(float          *slots_TxKx4096,
                             const uint8_t  *slab,
                             const float    *inter_TxKx1280,
                             const uint32_t *topk_ids,
                             const float    *topk_wt)
{
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;
    const uint32_t pair = blockIdx.y;
    if (row >= 4096u) return;

    const uint32_t eid = topk_ids[pair];
    const float    wt  = topk_wt[pair];
    const uint8_t *wd  = slab + static_cast<size_t>(eid) * LING33_MXFP4_EXPERT_SLOT_BYTES +
                         LING33_MXFP4_EXPERT_DOWN_OFF + static_cast<size_t>(row) * (40u * 17u);
    const float   *xr  = inter_TxKx1280 + static_cast<size_t>(pair) * 1280u;

    float acc = 0.0f;
    for (uint32_t b = lane; b < 40u; b += 32u) {
        const float *xb = xr + (b << 5u);
        const uint8_t *bp = wd + static_cast<size_t>(b) * 17u;
        const float sc = d_e8m0(bp[0]);
        float loc = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t pk = bp[1u + j];
            loc = fmaf(d_mxfp4_nib(pk & 0x0Fu), xb[j], loc);
            loc = fmaf(d_mxfp4_nib(pk >> 4u),   xb[16u + j], loc);
        }
        acc = fmaf(loc, sc, acc);
    }
    acc = d_warp_sum32(acc);
    if (lane == 0u) slots_TxKx4096[static_cast<size_t>(pair) * 4096u + row] = wt * acc;
}

__global__ __launch_bounds__(128)
void k_dspark_moe_bf16_gate_up_swiglu(float          *inter_TxKx1280,
                                      const uint8_t  *slab,
                                      const float    *in_Tx4096,
                                      const uint32_t *topk_ids)
{
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;
    const uint32_t pair = blockIdx.y;
    if (row >= 1280u) return;

    constexpr size_t kProjB = 1280ull * 4096ull * 2ull;
    constexpr size_t kSlotB = 3ull * kProjB;
    const uint32_t t   = pair >> 2u;
    const uint32_t eid = topk_ids[pair];
    const uint8_t *eb  = slab + static_cast<size_t>(eid) * kSlotB;
    const uint16_t *wg = reinterpret_cast<const uint16_t *>(eb + 0u * kProjB) + static_cast<size_t>(row) * 4096u;
    const uint16_t *wu = reinterpret_cast<const uint16_t *>(eb + 1u * kProjB) + static_cast<size_t>(row) * 4096u;
    const float    *xr = in_Tx4096 + static_cast<size_t>(t) * 4096u;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t c0 = 0u; c0 < 4096u; c0 += 256u) {
        const uint32_t c = c0 + (lane << 3u);
        const uint4  gv = *reinterpret_cast<const uint4 *>(wg + c);
        const uint4  uv = *reinterpret_cast<const uint4 *>(wu + c);
        const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
        ag = fmaf(d_bf16_to_f32(gv.x & 0xFFFFu), x0.x, ag); au = fmaf(d_bf16_to_f32(uv.x & 0xFFFFu), x0.x, au);
        ag = fmaf(d_bf16_to_f32(gv.x >> 16u),    x0.y, ag); au = fmaf(d_bf16_to_f32(uv.x >> 16u),    x0.y, au);
        ag = fmaf(d_bf16_to_f32(gv.y & 0xFFFFu), x0.z, ag); au = fmaf(d_bf16_to_f32(uv.y & 0xFFFFu), x0.z, au);
        ag = fmaf(d_bf16_to_f32(gv.y >> 16u),    x0.w, ag); au = fmaf(d_bf16_to_f32(uv.y >> 16u),    x0.w, au);
        ag = fmaf(d_bf16_to_f32(gv.z & 0xFFFFu), x1.x, ag); au = fmaf(d_bf16_to_f32(uv.z & 0xFFFFu), x1.x, au);
        ag = fmaf(d_bf16_to_f32(gv.z >> 16u),    x1.y, ag); au = fmaf(d_bf16_to_f32(uv.z >> 16u),    x1.y, au);
        ag = fmaf(d_bf16_to_f32(gv.w & 0xFFFFu), x1.z, ag); au = fmaf(d_bf16_to_f32(uv.w & 0xFFFFu), x1.z, au);
        ag = fmaf(d_bf16_to_f32(gv.w >> 16u),    x1.w, ag); au = fmaf(d_bf16_to_f32(uv.w >> 16u),    x1.w, au);
    }
    ag = d_warp_sum32(ag);
    au = d_warp_sum32(au);
    if (lane == 0u) {
        inter_TxKx1280[static_cast<size_t>(pair) * 1280u + row] = (ag / (1.0f + expf(-ag))) * au;
    }
}

__global__ __launch_bounds__(128)
void k_dspark_moe_bf16_down(float          *slots_TxKx4096,
                            const uint8_t  *slab,
                            const float    *inter_TxKx1280,
                            const uint32_t *topk_ids,
                            const float    *topk_wt)
{
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;
    const uint32_t pair = blockIdx.y;
    if (row >= 4096u) return;

    constexpr size_t kProjB = 1280ull * 4096ull * 2ull;
    constexpr size_t kSlotB = 3ull * kProjB;
    const uint32_t eid = topk_ids[pair];
    const float    wt  = topk_wt[pair];
    const uint16_t *wd = reinterpret_cast<const uint16_t *>(slab + static_cast<size_t>(eid) * kSlotB + 2u * kProjB)
                         + static_cast<size_t>(row) * 1280u;
    const float    *xr = inter_TxKx1280 + static_cast<size_t>(pair) * 1280u;

    float acc = 0.0f;
    for (uint32_t c0 = 0u; c0 < 1280u; c0 += 256u) {
        const uint32_t c = c0 + (lane << 3u);
        const uint4  dv = *reinterpret_cast<const uint4 *>(wd + c);
        const float4 x0 = *reinterpret_cast<const float4 *>(xr + c);
        const float4 x1 = *reinterpret_cast<const float4 *>(xr + c + 4u);
        acc = fmaf(d_bf16_to_f32(dv.x & 0xFFFFu), x0.x, acc);
        acc = fmaf(d_bf16_to_f32(dv.x >> 16u),    x0.y, acc);
        acc = fmaf(d_bf16_to_f32(dv.y & 0xFFFFu), x0.z, acc);
        acc = fmaf(d_bf16_to_f32(dv.y >> 16u),    x0.w, acc);
        acc = fmaf(d_bf16_to_f32(dv.z & 0xFFFFu), x1.x, acc);
        acc = fmaf(d_bf16_to_f32(dv.z >> 16u),    x1.y, acc);
        acc = fmaf(d_bf16_to_f32(dv.w & 0xFFFFu), x1.z, acc);
        acc = fmaf(d_bf16_to_f32(dv.w >> 16u),    x1.w, acc);
    }
    acc = d_warp_sum32(acc);
    if (lane == 0u) slots_TxKx4096[static_cast<size_t>(pair) * 4096u + row] = wt * acc;
}

__global__ void k_dspark_moe_reduce_residual(float       *hidden_Tx4096,
                                             const float *slots_Tx4x4096,
                                             const float *shared_Tx4096,
                                             uint32_t     T)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = T * 4096u;
    if (idx >= total) return;
    const uint32_t t = idx / 4096u;
    const uint32_t d = idx % 4096u;
    const float *s = slots_Tx4x4096 + static_cast<size_t>(t) * 4u * 4096u + d;
    hidden_Tx4096[idx] += shared_Tx4096[idx] + s[0] + s[4096u] + s[8192u] + s[12288u];
}

/* ============================================================================
 * 5. Chained VanillaMarkov + ConfidenceHead + Full-Vocab Argmax on GPU
 * ============================================================================ */

__global__ __launch_bounds__(256)
void k_dspark_markov_w1_and_conf(float          *w1_prev_256,
                                 float          *conf_out_slot,
                                 const uint16_t *markov_w1_bf16,
                                 const uint16_t *conf_w_4352_bf16,
                                 const uint16_t *conf_b_1_bf16,
                                 const float    *final_hidden_slot_4096,
                                 const uint32_t *cur_prev_tok)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t prev = *cur_prev_tok;
    const float w1v = d_bf16_to_f32(markov_w1_bf16[static_cast<size_t>(prev) * 256u + tid]);
    w1_prev_256[tid] = w1v;

    float acc = w1v * d_bf16_to_f32(conf_w_4352_bf16[4096u + tid]);
    for (uint32_t i = tid; i < 4096u; i += 256u) {
        acc = fmaf(final_hidden_slot_4096[i], d_bf16_to_f32(conf_w_4352_bf16[i]), acc);
    }
    __shared__ float smem[8];
    const float tot = d_block_sum_256(acc, smem);
    if (tid == 0u) {
        const float raw = tot + d_bf16_to_f32(conf_b_1_bf16[0]);
        *conf_out_slot = 1.0f / (1.0f + expf(-raw));
    }
}

/* Fused markov_w2 [157184, 256] dot w1_prev[256] + base_logits -> block partial argmax!
 * Grid = (ceil(157184 / 256) = 614 blocks), Block = 256 threads (8 warps, 32 rows/warp -> NO, 1 warp = 1 row -> 8 rows/block?
 * Better: 256 threads = 8 warps; each warp handles 1 row -> 157184 / 8 = 19648 blocks -> too many partial maxes;
 * Use persistent 512 blocks of 256 threads (8 warps), each warp loops striding by 512*8=4096 rows!
 * Only 512 partial maxes for stage-2 reduction, zero 157K intermediate DRAM write! */
__global__ __launch_bounds__(256)
void k_dspark_markov_bias_argmax_p1(float          *blk_vals_512,
                                    uint32_t       *blk_ids_512,
                                    const float    *base_logits_V,
                                    const uint16_t *markov_w2_bf16,
                                    const float    *w1_prev_256)
{
    __shared__ float sw1[256];
    __shared__ float sv[8];
    __shared__ uint32_t si[8];

    sw1[threadIdx.x] = w1_prev_256[threadIdx.x];
    __syncthreads();

    const uint32_t wid    = threadIdx.x >> 5u; /* 0..7 */
    const uint32_t lane   = threadIdx.x & 31u; /* 0..31 -> 8 elems/lane of 256! */
    const uint32_t w_glob = blockIdx.x * 8u + wid;
    const uint32_t w_str  = gridDim.x * 8u;

    float best_v = -1e38f;
    uint32_t best_i = 0u;
    const uint32_t c = lane << 3u;
    const float4 x0 = *reinterpret_cast<const float4 *>(sw1 + c);
    const float4 x1 = *reinterpret_cast<const float4 *>(sw1 + c + 4u);

    for (uint32_t row = w_glob; row < LING33_VOCAB_SIZE; row += w_str) {
        const uint16_t *wr = markov_w2_bf16 + static_cast<size_t>(row) * 256u + c;
        const uint4 wv = *reinterpret_cast<const uint4 *>(wr);
        float acc = d_bf16_to_f32(wv.x & 0xFFFFu) * x0.x;
        acc = fmaf(d_bf16_to_f32(wv.x >> 16u),    x0.y, acc);
        acc = fmaf(d_bf16_to_f32(wv.y & 0xFFFFu), x0.z, acc);
        acc = fmaf(d_bf16_to_f32(wv.y >> 16u),    x0.w, acc);
        acc = fmaf(d_bf16_to_f32(wv.z & 0xFFFFu), x1.x, acc);
        acc = fmaf(d_bf16_to_f32(wv.z >> 16u),    x1.y, acc);
        acc = fmaf(d_bf16_to_f32(wv.w & 0xFFFFu), x1.z, acc);
        acc = fmaf(d_bf16_to_f32(wv.w >> 16u),    x1.w, acc);
        acc = d_warp_sum32(acc);
        if (lane == 0u) {
            const float val = base_logits_V[row] + acc;
            if (val > best_v) { best_v = val; best_i = row; }
        }
    }
    if (lane == 0u) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = sv[0];
        uint32_t bi = si[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        blk_vals_512[blockIdx.x] = bv;
        blk_ids_512[blockIdx.x]  = bi;
    }
}

__global__ __launch_bounds__(256)
void k_dspark_argmax_p2(uint32_t       *draft_slot,
                        uint32_t       *cur_prev_tok,
                        const float    *blk_vals_512,
                        const uint32_t *blk_ids_512,
                        uint32_t        n_blks)
{
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    const uint32_t tid = threadIdx.x;
    float bv = -1e38f;
    uint32_t bi = UINT32_MAX;
    for (uint32_t i = tid; i < n_blks; i += 256u) {
        const float v = blk_vals_512[i];
        const uint32_t id = blk_ids_512[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *draft_slot   = si[0];
        *cur_prev_tok = si[0];
    }
}

/* Add markov_w2 [157184, 256] dot w1_prev[256] in-place into base_logits_V for sampled drafting. */
__global__ __launch_bounds__(256)
void k_dspark_markov_bias_add(float          *base_logits_V,
                              const uint16_t *markov_w2_bf16,
                              const float    *w1_prev_256)
{
    __shared__ float sw1[256];
    sw1[threadIdx.x] = w1_prev_256[threadIdx.x];
    __syncthreads();

    const uint32_t wid    = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t w_glob = blockIdx.x * 8u + wid;
    const uint32_t w_str  = gridDim.x * 8u;
    const uint32_t c      = lane << 3u;
    const float4 x0 = *reinterpret_cast<const float4 *>(sw1 + c);
    const float4 x1 = *reinterpret_cast<const float4 *>(sw1 + c + 4u);

    for (uint32_t row = w_glob; row < LING33_VOCAB_SIZE; row += w_str) {
        const uint16_t *wr = markov_w2_bf16 + static_cast<size_t>(row) * 256u + c;
        const uint4 wv = *reinterpret_cast<const uint4 *>(wr);
        float acc = d_bf16_to_f32(wv.x & 0xFFFFu) * x0.x;
        acc = fmaf(d_bf16_to_f32(wv.x >> 16u),    x0.y, acc);
        acc = fmaf(d_bf16_to_f32(wv.y & 0xFFFFu), x0.z, acc);
        acc = fmaf(d_bf16_to_f32(wv.y >> 16u),    x0.w, acc);
        acc = fmaf(d_bf16_to_f32(wv.z & 0xFFFFu), x1.x, acc);
        acc = fmaf(d_bf16_to_f32(wv.z >> 16u),    x1.y, acc);
        acc = fmaf(d_bf16_to_f32(wv.w & 0xFFFFu), x1.z, acc);
        acc = fmaf(d_bf16_to_f32(wv.w >> 16u),    x1.w, acc);
        acc = d_warp_sum32(acc);
        if (lane == 0u) base_logits_V[row] += acc;
    }
}

/* ============================================================================
 * 6. DSpark Runtime State Struct
 * ============================================================================ */

struct DsparkLayerW {
    const uint16_t *in_norm;
    const uint16_t *post_norm;
    const uint16_t *q_a;
    const uint16_t *q_a_norm;
    const uint16_t *q_b;
    const uint16_t *kv_a;
    const uint16_t *kv_a_norm;
    const uint16_t *w_kc;
    const uint16_t *w_vc;
    const uint16_t *g_proj;
    const uint16_t *dense;
    const uint16_t *gate;
    const float    *expert_bias;
    const uint16_t *sh_gate;
    const uint16_t *sh_up;
    const uint16_t *sh_down;
    const uint8_t  *experts_slab;
};

} /* namespace */

struct ling33_dspark {
    hipStream_t     stream = nullptr;
    bool            is_mxfp4 = true;
    const uint16_t *shared_lm_head_bf16 = nullptr;

    uint8_t *arena = nullptr;
    size_t   arena_bytes = 0u;

    const uint16_t *target_proj = nullptr;
    const uint16_t *target_norm = nullptr;
    const uint16_t *final_norm  = nullptr;
    const uint16_t *markov_w1   = nullptr;
    const uint16_t *markov_w2   = nullptr;
    const uint16_t *conf_w      = nullptr;
    const uint16_t *conf_b      = nullptr;
    DsparkLayerW    layers[LING33_DSPARK_LAYER_COUNT];

    /* 3-layer SWA-2048 absorbed MLA BF16 KV ring (6.75 MiB total) */
    uint16_t *kv_ring[LING33_DSPARK_LAYER_COUNT] = {};
    uint32_t  injected_valid_from = UINT32_MAX;
    uint32_t  injected_pos = 0u;

    /* Cached mask token (156894) F32 embedding on GPU */
    float *mask_embed_d = nullptr;

    /* Scratch buffers */
    float    *inj_ctx_f32    = nullptr; /* [kMaxInject, 4096] */
    float    *inj_kv_a_f32   = nullptr; /* [kMaxInject, 576] */
    float    *hidden_f32     = nullptr; /* [B, 4096] */
    float    *normed_f32     = nullptr; /* [B, 4096] */
    float    *q_a_f32        = nullptr; /* [B, 1536] */
    float    *q_b_f32        = nullptr; /* [B, 12288] */
    float    *q_full_f32     = nullptr; /* [B, 64 * 576] */
    float    *kv_a_f32       = nullptr; /* [B, 576] */
    uint16_t *noise_kv_bf16  = nullptr; /* [B, 576] */
    float    *attn_ctx_f32   = nullptr; /* [B, 64 * 512] */
    float    *attn_out_f32   = nullptr; /* [B, 8192] */
    float    *attn_g_f32     = nullptr; /* [B, 64] */
    float    *proj_f32       = nullptr; /* [B, 4096] */
    float    *router_f32     = nullptr; /* [B, 128] */
    uint32_t *topk_ids_d     = nullptr; /* [B, 4] */
    float    *topk_wt_d      = nullptr; /* [B, 4] */
    float    *moe_inter_f32  = nullptr; /* [B * 4, 1280] */
    float    *moe_slots_f32  = nullptr; /* [B * 4, 4096] */
    float    *sh_gate_f32    = nullptr; /* [B, 1280] */
    float    *sh_up_f32      = nullptr; /* [B, 1280] */
    float    *sh_out_f32     = nullptr; /* [B, 4096] */
    float    *base_logits_d  = nullptr; /* [B, 157184] */
    float    *w1_prev_d      = nullptr; /* [256] */
    uint32_t *cur_prev_d     = nullptr; /* [1] */
    float    *blk_vals_d     = nullptr; /* [512] */
    uint32_t *blk_ids_d      = nullptr; /* [512] */

    /* Host-mapped small I/O */
    uint32_t *draft_ids_h = nullptr, *draft_ids_d = nullptr;
    float    *conf_h      = nullptr, *conf_d      = nullptr;
    std::vector<float> sampled_logits_h;
};

struct ling33_dspark_snapshot {
    uint32_t injected_valid_from;
    uint32_t injected_pos;
    uint16_t kv_ring[LING33_DSPARK_LAYER_COUNT][kRingCap * 576u];
};

extern "C" bool ling33_dspark_create(ling33_dspark  **out,
                                     const char      *dspark_pack_path,
                                     const uint16_t  *shared_lm_head_bf16_dev,
                                     const float     *mask_embed_f32_host,
                                     void            *stream,
                                     char            *error,
                                     size_t           error_size)
{
    if (!out || !dspark_pack_path || !shared_lm_head_bf16_dev || !mask_embed_f32_host) {
        set_err(error, error_size, "invalid ling33_dspark_create arguments");
        return false;
    }
    *out = nullptr;

    ling33_pack_file pf;
    if (!ling33_pack_open(&pf, dspark_pack_path, true, false, error, error_size)) return false;
    if (pf.header.role != LING33_PACK_ROLE_DSPARK) {
        set_err(error, error_size, "%s is not ROLE_DSPARK (role=%u)", dspark_pack_path, pf.header.role);
        ling33_pack_close(&pf);
        return false;
    }

    ling33_dspark *d = new (std::nothrow) ling33_dspark();
    if (!d) {
        ling33_pack_close(&pf);
        set_err(error, error_size, "OOM allocating ling33_dspark");
        return false;
    }
    d->stream = static_cast<hipStream_t>(stream);
    d->shared_lm_head_bf16 = shared_lm_head_bf16_dev;
    d->is_mxfp4 = (pf.header.flags & LING33_PACK_FLAG_EXPERTS_MXFP4) != 0u;

    struct Req {
        std::string name;
        const void **ptr_out;
        uint64_t off;
        const ling33_pack_tensor *t;
    };
    std::vector<Req> reqs;
    reqs.reserve(64u);
    auto add = [&](const std::string &name, auto **ptr_out) {
        reqs.push_back({ name, reinterpret_cast<const void **>(ptr_out), 0u, nullptr });
    };

    add("dspark.target_proj.weight",          &d->target_proj);
    add("dspark.target_norm.weight",          &d->target_norm);
    add("dspark.final_layernorm.weight",      &d->final_norm);
    add("dspark.markov_head.markov_w1.weight",&d->markov_w1);
    add("dspark.markov_head.markov_w2.weight",&d->markov_w2);
    add("dspark.confidence_head.proj.weight", &d->conf_w);
    add("dspark.confidence_head.proj.bias",   &d->conf_b);

    for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT; ++L) {
        const std::string p = "dspark.layers." + std::to_string(L) + ".";
        DsparkLayerW &lw = d->layers[L];
        add(p + "input_layernorm.weight",                &lw.in_norm);
        add(p + "post_attention_layernorm.weight",       &lw.post_norm);
        add(p + "attention.q_a_proj.weight",             &lw.q_a);
        add(p + "attention.q_a_layernorm.weight",        &lw.q_a_norm);
        add(p + "attention.q_b_proj.weight",             &lw.q_b);
        add(p + "attention.kv_a_proj_with_mqa.weight",   &lw.kv_a);
        add(p + "attention.kv_a_layernorm.weight",       &lw.kv_a_norm);
        add(p + "attention.w_kc.weight",                 &lw.w_kc);
        add(p + "attention.w_vc.weight",                 &lw.w_vc);
        add(p + "attention.g_proj.weight",               &lw.g_proj);
        add(p + "attention.dense.weight",                &lw.dense);
        add(p + "mlp.gate.weight",                       &lw.gate);
        add(p + "mlp.gate.expert_bias",                  &lw.expert_bias);
        add(p + "mlp.shared_experts.gate_proj.weight",   &lw.sh_gate);
        add(p + "mlp.shared_experts.up_proj.weight",     &lw.sh_up);
        add(p + "mlp.shared_experts.down_proj.weight",   &lw.sh_down);
        add(p + "experts.slab",                          &lw.experts_slab);
    }

    uint64_t total_arena = 0u;
    for (auto &r : reqs) {
        r.t = ling33_pack_find(&pf, r.name.c_str());
        if (!r.t) {
            set_err(error, error_size, "missing DSpark tensor: %s", r.name.c_str());
            ling33_pack_close(&pf);
            ling33_dspark_destroy(d);
            return false;
        }
        total_arena = align_up(total_arena, 256u);
        r.off = total_arena;
        total_arena += r.t->nbytes;
    }

    d->arena_bytes = static_cast<size_t>(total_arena);
    if (hipMalloc(&d->arena, d->arena_bytes) != hipSuccess) {
        set_err(error, error_size, "hipMalloc DSpark arena (%.2f GiB) failed",
                static_cast<double>(total_arena) / (1024.0 * 1024.0 * 1024.0));
        ling33_pack_close(&pf);
        ling33_dspark_destroy(d);
        return false;
    }

    const uint8_t *map_base = static_cast<const uint8_t *>(pf.map_base);
    for (auto &r : reqs) {
        *r.ptr_out = d->arena + r.off;
        if (hipMemcpy(d->arena + r.off, map_base + r.t->offset, r.t->nbytes, hipMemcpyHostToDevice) != hipSuccess) {
            set_err(error, error_size, "hipMemcpy failed for %s", r.name.c_str());
            ling33_pack_close(&pf);
            ling33_dspark_destroy(d);
            return false;
        }
    }
    ling33_pack_close(&pf);

    auto alloc_d = [](auto **p, size_t b) -> bool {
        return hipMalloc(reinterpret_cast<void **>(p), b) == hipSuccess;
    };
    auto alloc_m = [](auto **h, auto **dev, size_t b) -> bool {
        return hipHostMalloc(reinterpret_cast<void **>(h), b, hipHostMallocMapped) == hipSuccess &&
               hipHostGetDevicePointer(reinterpret_cast<void **>(dev), *h, 0) == hipSuccess;
    };

    bool ok = true;
    for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT; ++L) {
        ok = ok && alloc_d(&d->kv_ring[L], static_cast<size_t>(kRingCap) * 576u * sizeof(uint16_t));
    }
    ok = ok && alloc_d(&d->mask_embed_d, 4096u * sizeof(float));
    if (ok) {
        ok = hipMemcpy(d->mask_embed_d, mask_embed_f32_host, 4096u * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
    }
    ok = ok && alloc_d(&d->inj_ctx_f32,   static_cast<size_t>(kMaxInject) * 4096u * 4u);
    ok = ok && alloc_d(&d->inj_kv_a_f32,  static_cast<size_t>(kMaxInject) * 576u * 4u);
    ok = ok && alloc_d(&d->hidden_f32,    kBlockSize * 4096u * 4u);
    ok = ok && alloc_d(&d->normed_f32,    kBlockSize * 4096u * 4u);
    ok = ok && alloc_d(&d->q_a_f32,       kBlockSize * 1536u * 4u);
    ok = ok && alloc_d(&d->q_b_f32,       kBlockSize * 12288u * 4u);
    ok = ok && alloc_d(&d->q_full_f32,    kBlockSize * 64u * 576u * 4u);
    ok = ok && alloc_d(&d->kv_a_f32,      kBlockSize * 576u * 4u);
    ok = ok && alloc_d(&d->noise_kv_bf16, kBlockSize * 576u * 2u);
    ok = ok && alloc_d(&d->attn_ctx_f32,  kBlockSize * 64u * 512u * 4u);
    ok = ok && alloc_d(&d->attn_out_f32,  kBlockSize * 8192u * 4u);
    ok = ok && alloc_d(&d->attn_g_f32,    kBlockSize * 64u * 4u);
    ok = ok && alloc_d(&d->proj_f32,      kBlockSize * 4096u * 4u);
    ok = ok && alloc_d(&d->router_f32,    kBlockSize * kNumExperts * 4u);
    ok = ok && alloc_d(&d->topk_ids_d,    kBlockSize * kTopK * 4u);
    ok = ok && alloc_d(&d->topk_wt_d,     kBlockSize * kTopK * 4u);
    ok = ok && alloc_d(&d->moe_inter_f32, kBlockSize * kTopK * 1280u * 4u);
    ok = ok && alloc_d(&d->moe_slots_f32, kBlockSize * kTopK * 4096u * 4u);
    ok = ok && alloc_d(&d->sh_gate_f32,   kBlockSize * 1280u * 4u);
    ok = ok && alloc_d(&d->sh_up_f32,     kBlockSize * 1280u * 4u);
    ok = ok && alloc_d(&d->sh_out_f32,    kBlockSize * 4096u * 4u);
    ok = ok && alloc_d(&d->base_logits_d, static_cast<size_t>(kBlockSize) * LING33_VOCAB_SIZE * 4u);
    ok = ok && alloc_d(&d->w1_prev_d,     kMarkovRank * 4u);
    ok = ok && alloc_d(&d->cur_prev_d,    4u);
    ok = ok && alloc_d(&d->blk_vals_d,    512u * 4u);
    ok = ok && alloc_d(&d->blk_ids_d,     512u * 4u);
    ok = ok && alloc_m(&d->draft_ids_h, &d->draft_ids_d, kBlockSize * 4u);
    ok = ok && alloc_m(&d->conf_h,      &d->conf_d,      kBlockSize * 4u);

    if (!ok) {
        set_err(error, error_size, "ling33_dspark scratch allocation failed");
        ling33_dspark_destroy(d);
        return false;
    }

    *out = d;
    return true;
}

extern "C" void ling33_dspark_destroy(ling33_dspark *d)
{
    if (!d) return;
    if (d->stream) (void)hipStreamSynchronize(d->stream);
    auto fd = [](auto *p) { if (p) (void)hipFree(p); };
    auto fh = [](auto *p) { if (p) (void)hipHostFree(p); };
    fd(d->arena);
    for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT; ++L) fd(d->kv_ring[L]);
    fd(d->mask_embed_d);
    fd(d->inj_ctx_f32); fd(d->inj_kv_a_f32);
    fd(d->hidden_f32); fd(d->normed_f32);
    fd(d->q_a_f32); fd(d->q_b_f32); fd(d->q_full_f32);
    fd(d->kv_a_f32); fd(d->noise_kv_bf16);
    fd(d->attn_ctx_f32); fd(d->attn_out_f32); fd(d->attn_g_f32); fd(d->proj_f32);
    fd(d->router_f32); fd(d->topk_ids_d); fd(d->topk_wt_d);
    fd(d->moe_inter_f32); fd(d->moe_slots_f32);
    fd(d->sh_gate_f32); fd(d->sh_up_f32); fd(d->sh_out_f32);
    fd(d->base_logits_d); fd(d->w1_prev_d); fd(d->cur_prev_d);
    fd(d->blk_vals_d); fd(d->blk_ids_d);
    fh(d->draft_ids_h); fh(d->conf_h);
    delete d;
}

extern "C" void ling33_dspark_reset(ling33_dspark *d)
{
    if (!d) return;
    d->injected_valid_from = UINT32_MAX;
    d->injected_pos = 0u;
}

extern "C" uint32_t ling33_dspark_injected_pos(const ling33_dspark *d)
{
    return d ? d->injected_pos : 0u;
}

extern "C" bool ling33_dspark_is_mxfp4(const ling33_dspark *d)
{
    return d ? d->is_mxfp4 : false;
}

extern "C" size_t ling33_dspark_snapshot_bytes(void)
{
    return sizeof(ling33_dspark_snapshot);
}

extern "C" bool ling33_dspark_save_snapshot(const ling33_dspark     *d,
                                            ling33_dspark_snapshot **out,
                                            char                    *error,
                                            size_t                   error_size)
{
    if (!d || !out) { set_err(error, error_size, "invalid snapshot args"); return false; }
    *out = nullptr;
    ling33_dspark_snapshot *s = new (std::nothrow) ling33_dspark_snapshot();
    if (!s) { set_err(error, error_size, "OOM ling33_dspark_snapshot"); return false; }
    s->injected_valid_from = d->injected_valid_from;
    s->injected_pos = d->injected_pos;
    const size_t lb = static_cast<size_t>(kRingCap) * 576u * sizeof(uint16_t);
    for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT; ++L) {
        if (hipMemcpyAsync(s->kv_ring[L], d->kv_ring[L], lb, hipMemcpyDeviceToHost, d->stream) != hipSuccess) {
            delete s;
            set_err(error, error_size, "dspark snapshot D2H failed");
            return false;
        }
    }
    if (hipStreamSynchronize(d->stream) != hipSuccess) {
        delete s;
        set_err(error, error_size, "dspark snapshot sync failed");
        return false;
    }
    *out = s;
    return true;
}

extern "C" bool ling33_dspark_restore_snapshot(ling33_dspark                *d,
                                               const ling33_dspark_snapshot *snap,
                                               char                         *error,
                                               size_t                        error_size)
{
    if (!d || !snap) { set_err(error, error_size, "invalid restore args"); return false; }
    const size_t lb = static_cast<size_t>(kRingCap) * 576u * sizeof(uint16_t);
    for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT; ++L) {
        if (hipMemcpyAsync(d->kv_ring[L], snap->kv_ring[L], lb, hipMemcpyHostToDevice, d->stream) != hipSuccess) {
            set_err(error, error_size, "dspark restore H2D failed");
            return false;
        }
    }
    if (hipStreamSynchronize(d->stream) != hipSuccess) {
        set_err(error, error_size, "dspark restore sync failed");
        return false;
    }
    d->injected_valid_from = snap->injected_valid_from;
    d->injected_pos = snap->injected_pos;
    return true;
}

extern "C" void ling33_dspark_snapshot_destroy(ling33_dspark_snapshot *snap)
{
    delete snap;
}

extern "C" bool ling33_dspark_inject(ling33_dspark *d,
                                     const float   *target_feat_dev,
                                     uint32_t       pos0,
                                     uint32_t       count,
                                     char          *error,
                                     size_t         error_size)
{
    if (!d || (!target_feat_dev && count > 0u)) {
        set_err(error, error_size, "invalid ling33_dspark_inject arguments");
        return false;
    }
    uint32_t done = 0u;
    while (done < count) {
        const uint32_t T = std::min(count - done, kMaxInject);
        const float *src = target_feat_dev + static_cast<size_t>(done) * 12288u;
        if (!ling33_rocm_bf16_matmul_f32(d->inj_ctx_f32, d->target_proj, src, T, 4096u, 12288u, d->stream) ||
            !ling33_rocm_rmsnorm_f32(d->inj_ctx_f32, d->inj_ctx_f32, d->target_norm, T, 4096u, LING33_RMS_NORM_EPS, d->stream)) {
            set_err(error, error_size, "dspark target_proj/norm failed");
            return false;
        }
        for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT; ++L) {
            if (!ling33_rocm_bf16_matmul_f32(d->inj_kv_a_f32, d->layers[L].kv_a, d->inj_ctx_f32, T, 576u, 4096u, d->stream)) {
                set_err(error, error_size, "dspark inject kv_a failed L%u", L);
                return false;
            }
            hipLaunchKernelGGL(k_dspark_pack_kv, dim3(T), dim3(256u), 0, d->stream,
                               d->kv_ring[L], d->inj_kv_a_f32, d->layers[L].kv_a_norm, T, pos0 + done, kRingCap - 1u);
            if (hipGetLastError() != hipSuccess) {
                set_err(error, error_size, "dspark inject pack_kv failed L%u", L);
                return false;
            }
        }
        done += T;
    }
    if (d->injected_valid_from == UINT32_MAX || pos0 < d->injected_valid_from) {
        d->injected_valid_from = pos0;
    }
    d->injected_pos = pos0 + count;
    return true;
}

static bool run_dspark_trunk_and_lmhead(ling33_dspark *d,
                                        const float   *anchor_embed_f32_host,
                                        uint32_t       pos0,
                                        uint32_t       n_draft,
                                        char          *error,
                                        size_t         error_size)
{
    /* 1. Assemble noise-block embeddings: row 0 = anchor_embed, rows 1..n_draft-1 = cached mask_embed. */
    if (hipMemcpyAsync(d->hidden_f32, anchor_embed_f32_host, 4096u * sizeof(float), hipMemcpyHostToDevice, d->stream) != hipSuccess) {
        set_err(error, error_size, "anchor embed H2D failed");
        return false;
    }
    for (uint32_t i = 1u; i < n_draft; ++i) {
        if (hipMemcpyAsync(d->hidden_f32 + static_cast<size_t>(i) * 4096u, d->mask_embed_d,
                           4096u * sizeof(float), hipMemcpyDeviceToDevice, d->stream) != hipSuccess) {
            set_err(error, error_size, "mask embed D2D failed");
            return false;
        }
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(LING33_QK_HEAD_DIM));
    const uint32_t valid_from = (d->injected_valid_from == UINT32_MAX) ? pos0 : d->injected_valid_from;

    /* 2. Run 3 MoE MLA SWA-2048 layers completely asynchronously on GPU. */
    for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT; ++L) {
        const DsparkLayerW &lw = d->layers[L];

        if (!ling33_rocm_rmsnorm_f32(d->normed_f32, d->hidden_f32, lw.in_norm, n_draft, 4096u, LING33_RMS_NORM_EPS, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->q_a_f32, lw.q_a, d->normed_f32, n_draft, 1536u, 4096u, d->stream) ||
            !ling33_rocm_rmsnorm_f32(d->q_a_f32, d->q_a_f32, lw.q_a_norm, n_draft, 1536u, LING33_RMS_NORM_EPS, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->q_b_f32, lw.q_b, d->q_a_f32, n_draft, 12288u, 1536u, d->stream) ||
            !ling33_rocm_mla_absorb_q_f32(d->q_full_f32, d->q_b_f32, lw.w_kc, n_draft, pos0, LING33_ROPE_THETA, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->kv_a_f32, lw.kv_a, d->normed_f32, n_draft, 576u, 4096u, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->attn_g_f32, lw.g_proj, d->normed_f32, n_draft, 64u, 4096u, d->stream)) {
            set_err(error, error_size, "dspark MLA proj failed L%u", L);
            return false;
        }
        hipLaunchKernelGGL(k_dspark_pack_kv, dim3(n_draft), dim3(256u), 0, d->stream,
                           d->noise_kv_bf16, d->kv_a_f32, lw.kv_a_norm, n_draft, pos0, 0u);
        hipLaunchKernelGGL(k_dspark_noncausal_swa_mla_f32, dim3(64u, n_draft), dim3(256u), 0, d->stream,
                           d->attn_ctx_f32, d->q_full_f32, d->kv_ring[L], d->noise_kv_bf16,
                           pos0, n_draft, valid_from, attn_scale);
        if (hipGetLastError() != hipSuccess ||
            !ling33_rocm_mla_project_v_gate_f32(d->attn_out_f32, d->attn_ctx_f32, lw.w_vc, d->attn_g_f32, n_draft, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->proj_f32, lw.dense, d->attn_out_f32, n_draft, 4096u, 8192u, d->stream) ||
            !ling33_rocm_add_scaled_f32(d->hidden_f32, d->proj_f32, 1.0f, static_cast<uint64_t>(n_draft) * 4096u, d->stream)) {
            set_err(error, error_size, "dspark MLA attend/out failed L%u", L);
            return false;
        }

        /* MoE FFN (128 experts, top-4 group-limited 8/4 + 1 shared expert, unclamped SwiGLU) */
        if (!ling33_rocm_rmsnorm_f32(d->normed_f32, d->hidden_f32, lw.post_norm, n_draft, 4096u, LING33_RMS_NORM_EPS, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->router_f32, lw.gate, d->normed_f32, n_draft, kNumExperts, 4096u, d->stream)) {
            set_err(error, error_size, "dspark router matmul failed L%u", L);
            return false;
        }
        hipLaunchKernelGGL(k_dspark_moe_route_128_top4, dim3(n_draft), dim3(128u), 0, d->stream,
                           d->topk_ids_d, d->topk_wt_d, d->router_f32, lw.expert_bias, n_draft);

        const uint32_t n_pairs = n_draft * kTopK;
        if (d->is_mxfp4) {
            hipLaunchKernelGGL(k_dspark_moe_mxfp4_gate_up_swiglu, dim3(1280u / 4u, n_pairs), dim3(128u), 0, d->stream,
                               d->moe_inter_f32, lw.experts_slab, d->normed_f32, d->topk_ids_d);
            hipLaunchKernelGGL(k_dspark_moe_mxfp4_down, dim3(4096u / 4u, n_pairs), dim3(128u), 0, d->stream,
                               d->moe_slots_f32, lw.experts_slab, d->moe_inter_f32, d->topk_ids_d, d->topk_wt_d);
        } else {
            hipLaunchKernelGGL(k_dspark_moe_bf16_gate_up_swiglu, dim3(1280u / 4u, n_pairs), dim3(128u), 0, d->stream,
                               d->moe_inter_f32, lw.experts_slab, d->normed_f32, d->topk_ids_d);
            hipLaunchKernelGGL(k_dspark_moe_bf16_down, dim3(4096u / 4u, n_pairs), dim3(128u), 0, d->stream,
                               d->moe_slots_f32, lw.experts_slab, d->moe_inter_f32, d->topk_ids_d, d->topk_wt_d);
        }

        if (hipGetLastError() != hipSuccess ||
            !ling33_rocm_bf16_matmul_f32(d->sh_gate_f32, lw.sh_gate, d->normed_f32, n_draft, 1280u, 4096u, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->sh_up_f32,   lw.sh_up,   d->normed_f32, n_draft, 1280u, 4096u, d->stream) ||
            !ling33_rocm_swiglu_f32(d->sh_gate_f32, d->sh_gate_f32, d->sh_up_f32, n_draft, 1280u, 0.0f, d->stream) ||
            !ling33_rocm_bf16_matmul_f32(d->sh_out_f32, lw.sh_down, d->sh_gate_f32, n_draft, 4096u, 1280u, d->stream)) {
            set_err(error, error_size, "dspark MoE/shared failed L%u", L);
            return false;
        }
        hipLaunchKernelGGL(k_dspark_moe_reduce_residual, dim3((n_draft * 4096u + 255u) / 256u), dim3(256u), 0, d->stream,
                           d->hidden_f32, d->moe_slots_f32, d->sh_out_f32, n_draft);
        if (hipGetLastError() != hipSuccess) {
            set_err(error, error_size, "dspark moe reduce failed L%u", L);
            return false;
        }
    }

    /* 3. Final RMSNorm + shared target lm_head -> base_logits [n_draft, 157184]. */
    if (!ling33_rocm_rmsnorm_f32(d->normed_f32, d->hidden_f32, d->final_norm, n_draft, 4096u, LING33_RMS_NORM_EPS, d->stream) ||
        !ling33_rocm_bf16_matmul_f32(d->base_logits_d, d->shared_lm_head_bf16, d->normed_f32,
                                     n_draft, LING33_VOCAB_SIZE, 4096u, d->stream)) {
        set_err(error, error_size, "dspark final norm / lm_head failed");
        return false;
    }
    return true;
}

extern "C" bool ling33_dspark_draft(ling33_dspark *d,
                                    uint32_t       anchor_tok,
                                    const float   *anchor_embed_f32_host,
                                    uint32_t       pos0,
                                    uint32_t       n_draft,
                                    float          p_min,
                                    uint32_t      *out_draft_tokens,
                                    uint32_t      *out_n_emitted,
                                    float         *out_conf_opt,
                                    double        *out_ms_opt,
                                    char          *error,
                                    size_t         error_size)
{
    if (!d || !anchor_embed_f32_host || !out_draft_tokens || !out_n_emitted ||
        n_draft == 0u || n_draft > kBlockSize || anchor_tok >= LING33_VOCAB_SIZE) {
        set_err(error, error_size, "invalid ling33_dspark_draft arguments (n_draft=%u)", n_draft);
        return false;
    }
    const double t0 = now_ms();
    if (!run_dspark_trunk_and_lmhead(d, anchor_embed_f32_host, pos0, n_draft, error, error_size)) {
        return false;
    }

    /* 4. Chained VanillaMarkov + ConfidenceHead on GPU (zero mid-chain syncs!). */
    if (hipMemcpyAsync(d->cur_prev_d, &anchor_tok, sizeof(uint32_t), hipMemcpyHostToDevice, d->stream) != hipSuccess) {
        set_err(error, error_size, "dspark cur_prev_d init failed");
        return false;
    }
    for (uint32_t i = 0u; i < n_draft; ++i) {
        hipLaunchKernelGGL(k_dspark_markov_w1_and_conf, dim3(1u), dim3(256u), 0, d->stream,
                           d->w1_prev_d, d->conf_d + i, d->markov_w1, d->conf_w, d->conf_b,
                           d->normed_f32 + static_cast<size_t>(i) * 4096u, d->cur_prev_d);
        hipLaunchKernelGGL(k_dspark_markov_bias_argmax_p1, dim3(512u), dim3(256u), 0, d->stream,
                           d->blk_vals_d, d->blk_ids_d,
                           d->base_logits_d + static_cast<size_t>(i) * LING33_VOCAB_SIZE,
                           d->markov_w2, d->w1_prev_d);
        hipLaunchKernelGGL(k_dspark_argmax_p2, dim3(1u), dim3(256u), 0, d->stream,
                           d->draft_ids_d + i, d->cur_prev_d, d->blk_vals_d, d->blk_ids_d, 512u);
    }
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(d->stream) != hipSuccess) {
        set_err(error, error_size, "dspark Markov chain / sync failed");
        return false;
    }

    uint32_t emitted = 0u;
    for (uint32_t i = 0u; i < n_draft; ++i) {
        if (out_conf_opt) out_conf_opt[i] = d->conf_h[i];
        if (p_min > 0.0f && d->conf_h[i] < p_min) break;
        out_draft_tokens[emitted++] = d->draft_ids_h[i];
    }
    *out_n_emitted = emitted;
    if (out_ms_opt) *out_ms_opt = now_ms() - t0;
    return true;
}

extern "C" bool ling33_dspark_draft_sampled(ling33_dspark    *d,
                                            uint32_t          anchor_tok,
                                            const float      *anchor_embed_f32_host,
                                            uint32_t          pos0,
                                            uint32_t          n_draft,
                                            float             p_min,
                                            float             temperature,
                                            uint32_t          top_k,
                                            float             top_p,
                                            uint64_t         *rng_state,
                                            uint32_t         *out_draft_tokens,
                                            nc5f_sparse_dist *out_q_dists,
                                            uint32_t         *out_n_emitted,
                                            float            *out_conf_opt,
                                            double           *out_ms_opt,
                                            char             *error,
                                            size_t            error_size)
{
    if (!d || !anchor_embed_f32_host || !rng_state || !out_draft_tokens || !out_q_dists || !out_n_emitted ||
        n_draft == 0u || n_draft > kBlockSize || anchor_tok >= LING33_VOCAB_SIZE ||
        !std::isfinite(temperature) || temperature <= 0.0f) {
        set_err(error, error_size, "invalid ling33_dspark_draft_sampled arguments");
        return false;
    }
    for (uint32_t i = 0u; i < n_draft; ++i) std::memset(&out_q_dists[i], 0, sizeof(nc5f_sparse_dist));
    const double t0 = now_ms();
    if (!run_dspark_trunk_and_lmhead(d, anchor_embed_f32_host, pos0, n_draft, error, error_size)) {
        return false;
    }
    if (d->sampled_logits_h.size() != LING33_VOCAB_SIZE) {
        d->sampled_logits_h.resize(LING33_VOCAB_SIZE);
    }

    uint32_t prev_tok = anchor_tok;
    uint32_t emitted = 0u;
    for (uint32_t i = 0u; i < n_draft; ++i) {
        float *row_dev = d->base_logits_d + static_cast<size_t>(i) * LING33_VOCAB_SIZE;
        if (hipMemcpyAsync(d->cur_prev_d, &prev_tok, sizeof(uint32_t), hipMemcpyHostToDevice, d->stream) != hipSuccess) {
            set_err(error, error_size, "dspark sampled prev_tok H2D failed");
            goto fail_cleanup;
        }
        hipLaunchKernelGGL(k_dspark_markov_w1_and_conf, dim3(1u), dim3(256u), 0, d->stream,
                           d->w1_prev_d, d->conf_d + i, d->markov_w1, d->conf_w, d->conf_b,
                           d->normed_f32 + static_cast<size_t>(i) * 4096u, d->cur_prev_d);
        hipLaunchKernelGGL(k_dspark_markov_bias_add, dim3(512u), dim3(256u), 0, d->stream,
                           row_dev, d->markov_w2, d->w1_prev_d);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(d->sampled_logits_h.data(), row_dev,
                           static_cast<size_t>(LING33_VOCAB_SIZE) * sizeof(float),
                           hipMemcpyDeviceToHost, d->stream) != hipSuccess ||
            hipStreamSynchronize(d->stream) != hipSuccess) {
            set_err(error, error_size, "dspark sampled step %u sync failed", i);
            goto fail_cleanup;
        }
        if (out_conf_opt) out_conf_opt[i] = d->conf_h[i];
        if (p_min > 0.0f && d->conf_h[i] < p_min) break;

        if (!nc5f_sparse_dist_from_dense(d->sampled_logits_h.data(), LING33_VOCAB_SIZE,
                                         temperature, top_k, top_p, &out_q_dists[emitted])) {
            set_err(error, error_size, "dspark sampled dist construction failed step %u", i);
            goto fail_cleanup;
        }
        const uint32_t tok = nc5f_sparse_dist_sample(&out_q_dists[emitted], rng_state, nullptr);
        out_draft_tokens[emitted++] = tok;
        prev_tok = tok;
    }

    *out_n_emitted = emitted;
    if (out_ms_opt) *out_ms_opt = now_ms() - t0;
    return true;

fail_cleanup:
    for (uint32_t j = 0u; j < emitted; ++j) nc5f_sparse_dist_free(&out_q_dists[j]);
    *out_n_emitted = 0u;
    return false;
}

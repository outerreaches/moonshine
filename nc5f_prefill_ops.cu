#include "nc5f_prefill_ops.h"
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

__device__ __forceinline__ float silu_f32(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x)
{
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__global__ void embed_init_hc_chunk_kernel(float          *streams,
                                           const uint16_t *embd,
                                           const uint32_t *tids,
                                           uint32_t        hidden)
{
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float v = bf16_to_f32(embd[static_cast<uint64_t>(tids[t]) * hidden + i]);
    float *sb = streams + static_cast<uint64_t>(t) * 3u * hidden;
    sb[i] = v;
    sb[hidden + i] = v;
    sb[2u * hidden + i] = v;
}

__global__ void gdp_conv1d_silu_chunk_kernel(float          *conv_out,
                                             float          *conv_state,
                                             const uint16_t *q_all,
                                             const uint16_t *k_all,
                                             const uint16_t *v_all,
                                             const float    *conv_w,
                                             uint32_t        T)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= NC5F_GDP_CONV_CHANNELS) return;

    float h0 = conv_state[c];
    float h1 = conv_state[NC5F_GDP_CONV_CHANNELS + c];
    float h2 = conv_state[2u * NC5F_GDP_CONV_CHANNELS + c];

    const float *w = conv_w + static_cast<uint64_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < T; ++t) {
        float cur;
        if (c < NC5F_GDP_Q_DIM) {
            cur = bf16_to_f32(q_all[static_cast<uint64_t>(t) * NC5F_GDP_Q_DIM + c]);
        } else if (c < NC5F_GDP_Q_DIM + NC5F_GDP_K_DIM) {
            cur = bf16_to_f32(k_all[static_cast<uint64_t>(t) * NC5F_GDP_K_DIM + (c - NC5F_GDP_Q_DIM)]);
        } else {
            cur = bf16_to_f32(v_all[static_cast<uint64_t>(t) * NC5F_GDP_V_DIM + (c - NC5F_GDP_Q_DIM - NC5F_GDP_K_DIM)]);
        }
        const float sum = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        conv_out[static_cast<uint64_t>(t) * NC5F_GDP_CONV_CHANNELS + c] = silu_f32(sum);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    conv_state[c] = h0;
    conv_state[NC5F_GDP_CONV_CHANNELS + c] = h1;
    conv_state[2u * NC5F_GDP_CONV_CHANNELS + c] = h2;
}

__global__ __launch_bounds__(256)
void gdp_delta_chunk_kernel(uint16_t       *out_all,
                            float          *state,
                            const float    *conv_out_all,
                            const uint16_t *alpha_all,
                            const uint16_t *beta_all,
                            const uint16_t *gate_all,
                            const float    *ssm_a,
                            const float    *ssm_dt_bias,
                            const float    *ssm_norm,
                            uint32_t        T,
                            float           decay_min,
                            float           rms_eps)
{
    const uint32_t h = blockIdx.x; /* 0..39 */
    const uint32_t tid = threadIdx.x;
    const uint32_t col = tid >> 2;  /* 0..63 */
    const uint32_t sub = tid & 3u;  /* 0..3 */
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float sq[128];
    __shared__ float sk[3][128];
    __shared__ float sv[3][64];
    __shared__ float s_g0;
    __shared__ float s_beta[3];
    __shared__ float s_out[64];
    __shared__ float s_sum2[2];

    /* Load recurrent state S[h][col][0..127] ONCE into 32 VGPRs per thread! */
    float *scol = state + (static_cast<uint64_t>(h) * 64u + col) * 128u;
    float sr[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        sr[r] = scol[r * 4 + static_cast<int>(sub)];
    }

    const float a_h = ssm_a[h];
    const float dt_b_h = ssm_dt_bias[h];
    const float norm_val = (tid < 64u) ? ssm_norm[h * 64u + tid] : 0.0f;

    auto reduce4 = [](float v) -> float {
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        return v;
    };

    for (uint32_t t = 0u; t < T; ++t) {
        const float *conv_out = conv_out_all + static_cast<uint64_t>(t) * NC5F_GDP_CONV_CHANNELS;
        const uint16_t *alpha_bf16 = alpha_all + static_cast<uint64_t>(t) * NC5F_GDP_HEAD_COUNT;
        const uint16_t *beta_bf16 = beta_all + static_cast<uint64_t>(t) * (NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R);
        const uint16_t *gate_bf16 = gate_all + static_cast<uint64_t>(t) * NC5F_GDP_INNER_SIZE;
        uint16_t *out_bf16 = out_all + static_cast<uint64_t>(t) * NC5F_GDP_INNER_SIZE;

        if (wid < 4u) {
            const float *q_src = conv_out + h * 128u;
            const float *k0_src = conv_out + NC5F_GDP_Q_DIM + (0u * NC5F_GDP_HEAD_COUNT + h) * 128u;
            const float *k1_src = conv_out + NC5F_GDP_Q_DIM + (1u * NC5F_GDP_HEAD_COUNT + h) * 128u;
            const float *k2_src = conv_out + NC5F_GDP_Q_DIM + (2u * NC5F_GDP_HEAD_COUNT + h) * 128u;
            const float *src = (wid == 0u) ? q_src : (wid == 1u ? k0_src : (wid == 2u ? k1_src : k2_src));
            float *dst = (wid == 0u) ? sq : sk[wid - 1u];
            float v0 = src[lane], v1 = src[lane + 32u], v2 = src[lane + 64u], v3 = src[lane + 96u];
            float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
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

        /* Step 0: decay g0 + Householder 0 */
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
        /* Step 1: Householder 1 */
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
        /* Step 2: Householder 2 + read out */
        float attn_out = 0.0f;
        {
            const float b2 = s_beta[2];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv += sr[r] * sk[2][r * 4 + static_cast<int>(sub)];
            kv = reduce4(kv);
            const float delta = (sv[2][col] - kv) * b2;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int idx = r * 4 + static_cast<int>(sub);
                sr[r] += sk[2][idx] * delta;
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
            float wsum = warp_sum32(val * val);
            if ((tid & 31u) == 0u) s_sum2[tid >> 5] = wsum;
        }
        __syncthreads();
        if (tid < 64u) {
            const float inv_rms = rsqrtf((s_sum2[0] + s_sum2[1]) * (1.0f / 64.0f) + rms_eps);
            out_bf16[h * 64u + tid] = f32_to_bf16_rne(s_out[tid] * inv_rms * norm_val);
        }
        __syncthreads();
    }

    /* Store final recurrent state ONCE back to VRAM! */
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        scol[r * 4 + static_cast<int>(sub)] = sr[r];
    }
}

__global__ void layernorm_bf16_chunk_kernel(uint16_t       *out,
                                            const uint16_t *x,
                                            const float    *w,
                                            const float    *b,
                                            uint32_t        dim,
                                            float           eps)
{
    __shared__ double s_sum[256];
    __shared__ double s_sq[256];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t *xt = x + static_cast<uint64_t>(t) * dim;
    uint16_t *ot = out + static_cast<uint64_t>(t) * dim;

    double lsum = 0.0, lsq = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const double v = static_cast<double>(bf16_to_f32(xt[i]));
        lsum += v;
        lsq += v * v;
    }
    s_sum[tid] = lsum;
    s_sq[tid] = lsq;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { s_sum[tid] += s_sum[tid + s]; s_sq[tid] += s_sq[tid + s]; }
        __syncthreads();
    }
    const double mean = s_sum[0] / static_cast<double>(dim);
    double var = s_sq[0] / static_cast<double>(dim) - mean * mean;
    if (var < 0.0) var = 0.0;
    const float inv_std = rsqrtf(static_cast<float>(var) + eps);
    const float mean_f = static_cast<float>(mean);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        ot[i] = f32_to_bf16_rne((bf16_to_f32(xt[i]) - mean_f) * inv_std * w[i] + b[i]);
    }
}

__global__ void dsa_kv_append_chunk_kernel(uint16_t       *k_cache,
                                           uint16_t       *v_cache,
                                           uint16_t       *idx_k_cache,
                                           const uint16_t *k_in,
                                           const uint16_t *v_in,
                                           const uint16_t *idx_k_raw,
                                           const float    *idx_k_w,
                                           const float    *idx_k_b,
                                           uint32_t        pos0,
                                           float           ln_eps)
{
    const uint32_t t = blockIdx.x;
    const uint32_t pos = pos0 + t;
    const uint32_t tid = threadIdx.x;
    k_cache[static_cast<uint64_t>(pos) * 256u + tid] = k_in[static_cast<uint64_t>(t) * 256u + tid];
    v_cache[static_cast<uint64_t>(pos) * 256u + tid] = v_in[static_cast<uint64_t>(t) * 256u + tid];

    __shared__ float s_sum[4];
    __shared__ float s_sq[4];
    if (tid < 128u) {
        const float v = bf16_to_f32(idx_k_raw[static_cast<uint64_t>(t) * 128u + tid]);
        float ws = warp_sum32(v);
        float wq = warp_sum32(v * v);
        if ((tid & 31u) == 0u) { s_sum[tid >> 5] = ws; s_sq[tid >> 5] = wq; }
    }
    __syncthreads();
    if (tid < 128u) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f) - mean * mean;
        if (var < 0.0f) var = 0.0f;
        const float inv = rsqrtf(var + ln_eps);
        const float v = bf16_to_f32(idx_k_raw[static_cast<uint64_t>(t) * 128u + tid]);
        idx_k_cache[static_cast<uint64_t>(pos) * 128u + tid] =
            f32_to_bf16_rne((v - mean) * inv * idx_k_w[tid] + idx_k_b[tid]);
    }
}

/*
 * 16-head-grouped DSA NoPE MQA prefill (1 KV head shared across all 16 Q heads in LDS!):
 * Each block (256 threads = 8 waves) handles 16 Q heads (2 heads/wave) for 1 token `t`,
 * cooperatively loading 8 KV rows into LDS (8 KiB, zero bank conflicts, 128 B coalesced)
 * and reusing every K/V row across all 16 Q heads -> 16x less KV DRAM traffic!
 */
__global__ __launch_bounds__(256)
void dsa_mqa_prefill_kernel(uint16_t       *out_all,
                            const uint16_t *q_all,
                            const uint16_t *k_cache,
                            const uint16_t *v_cache,
                            const int32_t  *topk_all,
                            uint32_t        pos0,
                            uint32_t        top_k_limit)
{
    const uint32_t h_base = blockIdx.x * 16u;
    const uint32_t t = blockIdx.y; /* 0..T-1 */
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;   /* 0..7 */
    const uint32_t lane = tid & 31u; /* 0..31 */
    constexpr float kScale = 0.0625f; /* 1 / sqrt(256) */

    const uint32_t n_kv = pos0 + t + 1u;
    const bool use_idx = (topk_all != nullptr) && (n_kv > top_k_limit);
    const uint32_t n_active = use_idx ? top_k_limit : n_kv;
    const int32_t *indices = use_idx ? (topk_all + static_cast<uint64_t>(t) * top_k_limit) : nullptr;

    const uint32_t h0 = h_base + wid;
    const uint32_t h1 = h0 + 8u;
    const uint32_t *qh0 = reinterpret_cast<const uint32_t *>(
        q_all + static_cast<uint64_t>(t) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h0) * 256u);
    const uint32_t *qh1 = reinterpret_cast<const uint32_t *>(
        q_all + static_cast<uint64_t>(t) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h1) * 256u);

    /* Each lane owns 4 bf16x2 pairs (8 dims): idx = j*32 + lane in [0..127]. */
    float q0_lo[4], q0_hi[4], q1_lo[4], q1_hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p0 = qh0[j * 32 + static_cast<int>(lane)];
        const uint32_t p1 = qh1[j * 32 + static_cast<int>(lane)];
        q0_lo[j] = __uint_as_float((p0 & 0xffffu) << 16u) * kScale;
        q0_hi[j] = __uint_as_float( p0 & 0xffff0000u)     * kScale;
        q1_lo[j] = __uint_as_float((p1 & 0xffffu) << 16u) * kScale;
        q1_hi[j] = __uint_as_float( p1 & 0xffff0000u)     * kScale;
    }

    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
    float o0_lo[4] = {0, 0, 0, 0}, o0_hi[4] = {0, 0, 0, 0};
    float o1_lo[4] = {0, 0, 0, 0}, o1_hi[4] = {0, 0, 0, 0};

    __shared__ uint32_t s_k[8][128];
    __shared__ uint32_t s_v[8][128];

    for (uint32_t base = 0u; base < n_active; base += 8u) {
        const uint32_t cnt = (base + 8u <= n_active) ? 8u : (n_active - base);
        if (wid < cnt) {
            const uint32_t pos = indices ? static_cast<uint32_t>(indices[base + wid]) : (base + wid);
            const uint32_t *kp = reinterpret_cast<const uint32_t *>(k_cache + static_cast<uint64_t>(pos) * 256u);
            const uint32_t *vp = reinterpret_cast<const uint32_t *>(v_cache + static_cast<uint64_t>(pos) * 256u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t idx = static_cast<uint32_t>(j) * 32u + lane;
                s_k[wid][idx] = kp[idx];
                s_v[wid][idx] = vp[idx];
            }
        }
        __syncthreads();

        for (uint32_t s = 0u; s < cnt; ++s) {
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t kv = s_k[s][static_cast<uint32_t>(j) * 32u + lane];
                const float kl = __uint_as_float((kv & 0xffffu) << 16u);
                const float kh = __uint_as_float( kv & 0xffff0000u);
                d0 = fmaf(q0_lo[j], kl, fmaf(q0_hi[j], kh, d0));
                d1 = fmaf(q1_lo[j], kl, fmaf(q1_hi[j], kh, d1));
            }
            d0 = warp_sum32(d0);
            d1 = warp_sum32(d1);

            const float m0_new = fmaxf(m0, d0);
            const float a0 = (m0 == -FLT_MAX) ? 0.0f : expf(m0 - m0_new);
            const float p0 = expf(d0 - m0_new);
            l0 = l0 * a0 + p0;
            m0 = m0_new;

            const float m1_new = fmaxf(m1, d1);
            const float a1 = (m1 == -FLT_MAX) ? 0.0f : expf(m1 - m1_new);
            const float p1 = expf(d1 - m1_new);
            l1 = l1 * a1 + p1;
            m1 = m1_new;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t vv = s_v[s][static_cast<uint32_t>(j) * 32u + lane];
                const float vl = __uint_as_float((vv & 0xffffu) << 16u);
                const float vh = __uint_as_float( vv & 0xffff0000u);
                o0_lo[j] = fmaf(p0, vl, o0_lo[j] * a0);
                o0_hi[j] = fmaf(p0, vh, o0_hi[j] * a0);
                o1_lo[j] = fmaf(p1, vl, o1_lo[j] * a1);
                o1_hi[j] = fmaf(p1, vh, o1_hi[j] * a1);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    uint32_t *oh0 = reinterpret_cast<uint32_t *>(
        out_all + static_cast<uint64_t>(t) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h0) * 256u);
    uint32_t *oh1 = reinterpret_cast<uint32_t *>(
        out_all + static_cast<uint64_t>(t) * NC5F_DSA_Q_DIM + static_cast<uint64_t>(h1) * 256u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t idx = static_cast<uint32_t>(j) * 32u + lane;
        oh0[idx] = static_cast<uint32_t>(f32_to_bf16_rne(o0_lo[j] * inv0)) |
                  (static_cast<uint32_t>(f32_to_bf16_rne(o0_hi[j] * inv0)) << 16u);
        oh1[idx] = static_cast<uint32_t>(f32_to_bf16_rne(o1_lo[j] * inv1)) |
                  (static_cast<uint32_t>(f32_to_bf16_rne(o1_hi[j] * inv1)) << 16u);
    }
}

/* Weight-reuse F32 [rows, cols] x BF16 [T, cols] -> F32 [T, rows], tiles of 16 tokens/block (2x less DRAM!). */
__global__ __launch_bounds__(128)
void f32_gemm_chunk_kernel(float          *out,
                           const float    *weights,
                           const uint16_t *input,
                           uint32_t        T,
                           uint32_t        rows,
                           uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t t0 = blockIdx.y * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t cnt = (t0 + 16u <= T) ? 16u : (T - t0);
    const float *wrow = weights + static_cast<uint64_t>(row) * cols;

    float acc[16] = {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    for (uint32_t c = tid * 4u; c + 3u < cols; c += 512u) {
        const float4 w4 = *reinterpret_cast<const float4 *>(wrow + c);
        if (cnt == 16u) {
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint2 i2 = *reinterpret_cast<const uint2 *>(input + static_cast<uint64_t>(t0 + j) * cols + c);
                float a = acc[j];
                a = fmaf(w4.x, __uint_as_float((i2.x & 0xffffu) << 16u), a);
                a = fmaf(w4.y, __uint_as_float( i2.x & 0xffff0000u),     a);
                a = fmaf(w4.z, __uint_as_float((i2.y & 0xffffu) << 16u), a);
                a = fmaf(w4.w, __uint_as_float( i2.y & 0xffff0000u),     a);
                acc[j] = a;
            }
        } else {
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint2 i2 = *reinterpret_cast<const uint2 *>(input + static_cast<uint64_t>(t0 + j) * cols + c);
                float a = acc[j];
                a = fmaf(w4.x, __uint_as_float((i2.x & 0xffffu) << 16u), a);
                a = fmaf(w4.y, __uint_as_float( i2.x & 0xffff0000u),     a);
                a = fmaf(w4.z, __uint_as_float((i2.y & 0xffffu) << 16u), a);
                a = fmaf(w4.w, __uint_as_float( i2.y & 0xffff0000u),     a);
                acc[j] = a;
            }
        }
    }

    __shared__ float s_w[16][4];
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t j = 0u; j < cnt; ++j) {
        float ws = warp_sum32(acc[j]);
        if (lane == 0u) s_w[j][wid] = ws;
    }
    __syncthreads();
    if (tid < cnt) {
        out[static_cast<uint64_t>(t0 + tid) * rows + row] =
            (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]);
    }
}

__global__ void gather_bf16_rows_kernel(uint16_t       *dst,
                                        const uint16_t *src,
                                        const uint32_t *tok_idx,
                                        uint32_t        dim)
{
    const uint32_t j = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const uint32_t t = tok_idx[j];
    dst[static_cast<uint64_t>(j) * dim + i] = src[static_cast<uint64_t>(t) * dim + i];
}

__global__ void scatter_weighted_bf16_to_f32_kernel(float          *dst_slots,
                                                    const uint16_t *src,
                                                    const uint32_t *dst_idx,
                                                    const float    *weights,
                                                    uint32_t        dim)
{
    const uint32_t j = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const uint32_t slot = dst_idx[j];
    const float w = weights[j];
    dst_slots[static_cast<uint64_t>(slot) * dim + i] =
        w * bf16_to_f32(src[static_cast<uint64_t>(j) * dim + i]);
}

__global__ void mtp_concat_enorm_hnorm_chunk_kernel(uint16_t       *out_Tx2H,
                                                    const uint16_t *embd,
                                                    const uint32_t *tids,
                                                    const float    *h_prev0_or_null,
                                                    const float    *h_chunk_f32,
                                                    const float    *enorm_w,
                                                    const float    *hnorm_w,
                                                    uint32_t        hidden,
                                                    float           eps)
{
    __shared__ double s_red[256];
    const uint32_t half = blockIdx.x; /* 0 = enorm(embd), 1 = hnorm(h) */
    const uint32_t j = blockIdx.y;    /* 0..T-1 */
    const uint32_t tid = threadIdx.x;
    uint16_t *out = out_Tx2H + static_cast<uint64_t>(j) * 2u * hidden;

    if (half == 0u) {
        const uint16_t *erow = embd + static_cast<uint64_t>(tids[j]) * hidden;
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
            out[i] = f32_to_bf16_rne(bf16_to_f32(erow[i]) * inv * enorm_w[i]);
        }
    } else {
        const float *h_src = (j == 0u) ? h_prev0_or_null
                                       : (h_chunk_f32 + static_cast<uint64_t>(j - 1u) * hidden);
        if (!h_src) {
            for (uint32_t i = tid; i < hidden; i += blockDim.x) out[hidden + i] = 0u;
            return;
        }
        double local = 0.0;
        for (uint32_t i = tid; i < hidden; i += blockDim.x) {
            const double v = static_cast<double>(h_src[i]);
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
            out[hidden + i] = f32_to_bf16_rne(h_src[i] * inv * hnorm_w[i]);
        }
    }
}

__global__ void rmsnorm_bf16_chunk_kernel(uint16_t       *out,
                                          const uint16_t *x,
                                          const float    *w,
                                          uint32_t        dim,
                                          float           eps)
{
    __shared__ double s_red[256];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t *xt = x + static_cast<uint64_t>(t) * dim;
    uint16_t *ot = out + static_cast<uint64_t>(t) * dim;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const double v = static_cast<double>(bf16_to_f32(xt[i]));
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
        ot[i] = f32_to_bf16_rne(bf16_to_f32(xt[i]) * inv * w[i]);
    }
}

} // namespace

extern "C" bool nc5f_rocm_embed_init_hc_chunk(float *streams, const uint16_t *embd,
                                              const uint32_t *tids_dev, uint32_t T,
                                              uint32_t hidden, void *stream)
{
    hipLaunchKernelGGL(embed_init_hc_chunk_kernel, dim3((hidden + 255u) / 256u, T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), streams, embd, tids_dev, hidden);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gdp_conv1d_silu_chunk_f32(float *conv_out, float *conv_state,
                                                    const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                                    const float *conv_w, uint32_t T, void *stream)
{
    hipLaunchKernelGGL(gdp_conv1d_silu_chunk_kernel, dim3((NC5F_GDP_CONV_CHANNELS + 255u) / 256u), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), conv_out, conv_state, q, k, v, conv_w, T);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gdp_delta_chunk_bf16(uint16_t *out, float *state, const float *conv_out,
                                               const uint16_t *alpha, const uint16_t *beta, const uint16_t *gate,
                                               const float *ssm_a, const float *ssm_dt_bias, const float *ssm_norm,
                                               uint32_t T, float decay_min, float rms_eps, void *stream)
{
    hipLaunchKernelGGL(gdp_delta_chunk_kernel, dim3(NC5F_GDP_HEAD_COUNT), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out, state, conv_out, alpha, beta, gate,
                       ssm_a, ssm_dt_bias, ssm_norm, T, decay_min, rms_eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_layernorm_bf16_chunk(uint16_t *out, const uint16_t *x, const float *w,
                                               const float *b, uint32_t T, uint32_t dim, float eps, void *stream)
{
    hipLaunchKernelGGL(layernorm_bf16_chunk_kernel, dim3(T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out, x, w, b, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_kv_append_chunk(uint16_t *k_cache, uint16_t *v_cache, uint16_t *idx_k_cache,
                                              const uint16_t *k_in, const uint16_t *v_in, const uint16_t *idx_k_raw,
                                              const float *idx_k_w, const float *idx_k_b,
                                              uint32_t pos0, uint32_t T, float ln_eps, void *stream)
{
    hipLaunchKernelGGL(dsa_kv_append_chunk_kernel, dim3(T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), k_cache, v_cache, idx_k_cache,
                       k_in, v_in, idx_k_raw, idx_k_w, idx_k_b, pos0, ln_eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_dsa_mqa_prefill_bf16(uint16_t *out, const uint16_t *q,
                                               const uint16_t *k_cache, const uint16_t *v_cache,
                                               const int32_t *topk_all, uint32_t pos0, uint32_t T,
                                               uint32_t top_k_limit, void *stream)
{
    const uint32_t head_groups = NC5F_DSA_Q_HEADS / 16u;
    hipLaunchKernelGGL(dsa_mqa_prefill_kernel, dim3(head_groups, T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out, q, k_cache, v_cache, topk_all, pos0, top_k_limit);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_f32_gemm_chunk_bf16_in(float *out, const float *w, const uint16_t *in,
                                                 uint32_t T, uint32_t rows, uint32_t cols, void *stream)
{
    hipLaunchKernelGGL(f32_gemm_chunk_kernel, dim3(rows, (T + 15u) / 16u), dim3(128u), 0,
                       static_cast<hipStream_t>(stream), out, w, in, T, rows, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_gather_bf16_rows(uint16_t *dst, const uint16_t *src,
                                           const uint32_t *tok_idx, uint32_t m, uint32_t dim, void *stream)
{
    hipLaunchKernelGGL(gather_bf16_rows_kernel, dim3((dim + 255u) / 256u, m), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), dst, src, tok_idx, dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_scatter_weighted_bf16_to_f32(float *dst_slots, const uint16_t *src,
                                                       const uint32_t *dst_idx, const float *weights,
                                                       uint32_t m, uint32_t dim, void *stream)
{
    hipLaunchKernelGGL(scatter_weighted_bf16_to_f32_kernel, dim3((dim + 255u) / 256u, m), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), dst_slots, src, dst_idx, weights, dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_mtp_concat_enorm_hnorm_chunk_bf16(uint16_t *out_Tx2H, const uint16_t *embd,
                                                            const uint32_t *tids_dev, const float *h_prev0_or_null,
                                                            const float *h_chunk_f32, const float *enorm_w,
                                                            const float *hnorm_w, uint32_t T, uint32_t hidden,
                                                            float eps, void *stream)
{
    hipLaunchKernelGGL(mtp_concat_enorm_hnorm_chunk_kernel, dim3(2u, T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out_Tx2H, embd, tids_dev, h_prev0_or_null,
                       h_chunk_f32, enorm_w, hnorm_w, hidden, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool nc5f_rocm_rmsnorm_bf16_chunk(uint16_t *out, const uint16_t *x, const float *w,
                                             uint32_t T, uint32_t dim, float eps, void *stream)
{
    hipLaunchKernelGGL(rmsnorm_bf16_chunk_kernel, dim3(T), dim3(256u), 0,
                       static_cast<hipStream_t>(stream), out, x, w, dim, eps);
    return hipGetLastError() == hipSuccess;
}

__global__ void embed_init_hc_from_embd_kernel(float          *streams_T3H,
                                               const uint16_t *embd_TH,
                                               uint32_t        hidden)
{
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float v = bf16_to_f32(embd_TH[static_cast<uint64_t>(t) * hidden + i]);
    float *dst = streams_T3H + static_cast<uint64_t>(t) * 3u * hidden;
    dst[i] = v;
    dst[hidden + i] = v;
    dst[2u * hidden + i] = v;
}

extern "C" bool nc5f_rocm_embed_init_hc_from_embd(float          *streams_T3H_f32,
                                                   const uint16_t *embd_TH_bf16,
                                                   uint32_t        T,
                                                   uint32_t        hidden_size,
                                                   void           *stream)
{
    dim3 grid((hidden_size + 255u) / 256u, T);
    embed_init_hc_from_embd_kernel<<<grid, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        streams_T3H_f32, embd_TH_bf16, hidden_size);
    return hipGetLastError() == hipSuccess;
}

__global__ void mtp_concat_enorm_hnorm_from_embd_kernel(uint16_t       *out_Tx2H,
                                                        const uint16_t *embd_TH,
                                                        const float    *h_prev0,
                                                        const float    *h_chunk,
                                                        const float    *enorm_w,
                                                        const float    *hnorm_w,
                                                        uint32_t        H,
                                                        float           eps)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t *e_row = embd_TH + static_cast<uint64_t>(t) * H;
    const float *h_row = (t == 0u) ? h_prev0 : (h_chunk + static_cast<uint64_t>(t - 1u) * H);

    float se = 0.0f, sh = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        const float ev = bf16_to_f32(e_row[i]);
        se += ev * ev;
        if (h_row) {
            const float hv = h_row[i];
            sh += hv * hv;
        }
    }
    se = warp_sum32(se);
    sh = warp_sum32(sh);
    __shared__ float sm_e[8], sm_h[8];
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (lane == 0u) { sm_e[warp] = se; sm_h[warp] = sh; }
    __syncthreads();
    float tot_e = 0.0f, tot_h = 0.0f;
    if (warp == 0u) {
        tot_e = warp_sum32(lane < 8u ? sm_e[lane] : 0.0f);
        tot_h = warp_sum32(lane < 8u ? sm_h[lane] : 0.0f);
    }
    __shared__ float s_re, s_rh;
    if (tid == 0u) {
        s_re = rsqrtf(tot_e / static_cast<float>(H) + eps);
        s_rh = h_row ? rsqrtf(tot_h / static_cast<float>(H) + eps) : 0.0f;
    }
    __syncthreads();
    const float re = s_re;
    const float rh = s_rh;

    uint16_t *dst = out_Tx2H + static_cast<uint64_t>(t) * (2u * H);
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        dst[i]     = f32_to_bf16_rne(bf16_to_f32(e_row[i]) * re * enorm_w[i]);
        dst[H + i] = h_row ? f32_to_bf16_rne(h_row[i] * rh * hnorm_w[i]) : static_cast<uint16_t>(0u);
    }
}

extern "C" bool nc5f_rocm_mtp_concat_enorm_hnorm_from_embd(uint16_t       *out_Tx2H,
                                                           const uint16_t *embd_TH_bf16,
                                                           const float    *h_prev0_or_null,
                                                           const float    *h_chunk_f32,
                                                           const float    *enorm_w_f32,
                                                           const float    *hnorm_w_f32,
                                                           uint32_t        T,
                                                           uint32_t        hidden_size,
                                                           float           eps,
                                                           void           *stream)
{
    mtp_concat_enorm_hnorm_from_embd_kernel<<<T, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        out_Tx2H, embd_TH_bf16, h_prev0_or_null, h_chunk_f32, enorm_w_f32, hnorm_w_f32, hidden_size, eps);
    return hipGetLastError() == hipSuccess;
}

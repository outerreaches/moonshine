#include "ds41_dspark.h"
#include "ds41_rocm_ops.h"
#include "nc5f_gguf.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdarg.h>
#include <string>
#include <vector>

namespace {

static constexpr uint32_t kDsparkRingCap     = 256u;
static constexpr uint32_t kDsparkMaxInject   = 160u;
static constexpr float    kDsparkRmsEps      = 1e-20f;
static constexpr uint32_t kQ2KBlockBytes     = 84u;
static constexpr uint32_t kQ2KBlockElems     = 256u;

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

static __device__ __forceinline__ float dspark_bf16_to_f32(uint16_t bits)
{
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

static __device__ __forceinline__ float dspark_f16_bits_to_f32(uint16_t bits)
{
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

static __device__ __forceinline__ float dspark_warp_sum32(float v)
{
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

static __device__ __forceinline__ float dspark_swiglu_clamp(float gate, float up, float limit)
{
    const float g = fminf(gate, limit);
    const float u = fmaxf(fminf(up, limit), -limit);
    return (g / (1.0f + expf(-g))) * u;
}

/* ============================================================================
 * 1. Exact Q2_K Sub-Block Dot Product & Resident MoE Kernels
 *    Exact match to ggml-quants.c dequantize_row_q2_K:
 *      block_q2_K (84 B / 256 elems): scales[16], qs[64], fp16 d, fp16 dmin
 * ============================================================================ */

static __device__ __forceinline__ float dot16_q2k_subblock(
    const uint8_t *blk, uint32_t sb, const float *x16)
{
    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits,    blk + 80u, 2u);
    memcpy(&dmin_bits, blk + 82u, 2u);
    const float d    = dspark_f16_bits_to_f32(d_bits);
    const float dmin = dspark_f16_bits_to_f32(dmin_bits);

    const uint8_t sc = blk[sb];
    const float dl = d    * static_cast<float>(sc & 0x0Fu);
    const float ml = dmin * static_cast<float>(sc >> 4u);

    const uint32_t n     = sb >> 3;        /* 0 or 1 (128-elem half) */
    const uint32_t j     = (sb >> 1) & 3u; /* 0..3 */
    const uint32_t hi16  = sb & 1u;        /* 0 or 1 */
    const uint32_t shift = j * 2u;

    uint32_t qw[4];
    memcpy(qw, blk + 16u + n * 32u + hi16 * 16u, 16u);
    const float4 *x4 = reinterpret_cast<const float4 *>(x16);

    float sq = 0.0f;
    float sx = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 xv = x4[k];
        const uint32_t w = qw[k];
        const float q0 = static_cast<float>((w >> ( 0u + shift)) & 3u);
        const float q1 = static_cast<float>((w >> ( 8u + shift)) & 3u);
        const float q2 = static_cast<float>((w >> (16u + shift)) & 3u);
        const float q3 = static_cast<float>((w >> (24u + shift)) & 3u);
        sq = fmaf(q0, xv.x, sq);
        sq = fmaf(q1, xv.y, sq);
        sq = fmaf(q2, xv.z, sq);
        sq = fmaf(q3, xv.w, sq);
        sx += (xv.x + xv.y) + (xv.z + xv.w);
    }
    return fmaf(dl, sq, -ml * sx);
}

/* Fused Q2_K gate + up + clamped SwiGLU for DSpark routed MoE (grid = (ceil(I/4), T * top_k)).
 * Reads expert ID directly from topk_ids_dev on GPU — zero host sync! */
__global__ __launch_bounds__(128)
void dspark_q2k_gate_up_swiglu_moe_kernel(float          *inter_f32,
                                          const uint8_t  *w_gate_exps,
                                          const uint8_t  *w_up_exps,
                                          const float    *input_TxH,
                                          const uint16_t *topk_ids,
                                          uint32_t        top_k,
                                          uint32_t        inter_dim,
                                          uint32_t        hidden_dim,
                                          float           clamp_limit)
{
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;
    const uint32_t pair = blockIdx.y;
    if (row >= inter_dim) return;

    const uint32_t t = pair / top_k;
    const uint32_t eid = topk_ids[pair];

    const uint32_t nb = hidden_dim / kQ2KBlockElems; /* 5120 / 256 = 20 */
    const uint32_t n_sub = hidden_dim >> 4;          /* 320 */
    const size_t row_bytes = (size_t)nb * kQ2KBlockBytes;
    const size_t exp_bytes = (size_t)inter_dim * row_bytes;

    const uint8_t *wg = w_gate_exps + (size_t)eid * exp_bytes + (size_t)row * row_bytes;
    const uint8_t *wu = w_up_exps   + (size_t)eid * exp_bytes + (size_t)row * row_bytes;
    const float   *xt = input_TxH   + (size_t)t * hidden_dim;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t s = lane; s < n_sub; s += 32u) {
        const uint32_t b  = s >> 4;
        const uint32_t sb = s & 15u;
        const float *xs = xt + (size_t)s * 16u;
        ag += dot16_q2k_subblock(wg + (size_t)b * kQ2KBlockBytes, sb, xs);
        au += dot16_q2k_subblock(wu + (size_t)b * kQ2KBlockBytes, sb, xs);
    }
    ag = dspark_warp_sum32(ag);
    au = dspark_warp_sum32(au);
    if (lane == 0u) {
        inter_f32[(size_t)pair * inter_dim + row] = dspark_swiglu_clamp(ag, au, clamp_limit);
    }
}

/* Q2_K down projection + weighted output into moe_slots[pair, H] (grid = (ceil(H/4), T * top_k)). */
__global__ __launch_bounds__(128)
void dspark_q2k_down_moe_kernel(float          *moe_slots_f32,
                                const uint8_t  *w_down_exps,
                                const float    *inter_f32,
                                const uint16_t *topk_ids,
                                const float    *topk_w,
                                uint32_t        hidden_dim,
                                uint32_t        inter_dim)
{
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;
    const uint32_t pair = blockIdx.y;
    if (row >= hidden_dim) return;

    const uint32_t eid = topk_ids[pair];
    const float    wt  = topk_w[pair];

    const uint32_t nb = inter_dim / kQ2KBlockElems; /* 2304 / 256 = 9 */
    const uint32_t n_sub = inter_dim >> 4;          /* 144 */
    const size_t row_bytes = (size_t)nb * kQ2KBlockBytes;
    const size_t exp_bytes = (size_t)hidden_dim * row_bytes;

    const uint8_t *wd = w_down_exps + (size_t)eid * exp_bytes + (size_t)row * row_bytes;
    const float   *xp = inter_f32   + (size_t)pair * inter_dim;

    float acc = 0.0f;
    for (uint32_t s = lane; s < n_sub; s += 32u) {
        const uint32_t b  = s >> 4;
        const uint32_t sb = s & 15u;
        acc += dot16_q2k_subblock(wd + (size_t)b * kQ2KBlockBytes, sb, xp + (size_t)s * 16u);
    }
    acc = dspark_warp_sum32(acc);
    if (lane == 0u) {
        moe_slots_f32[(size_t)pair * hidden_dim + row] = wt * acc;
    }
}

/* ============================================================================
 * 2. Non-Causal SWA Attention (Injected Target FP16 Ring + Ephemeral Noise KVs)
 *    64 Q heads, 1 shared K==V head, D=512, sinks[64], scale = 1/sqrt(512).
 *    Grid = (8 head-groups of 8, n_draft), Block = (32 lanes, 8 heads) = 256.
 * ============================================================================ */

__global__ __launch_bounds__(256)
void dspark_noncausal_swa_attn_kernel(float          * __restrict__ out_Tx64x512,
                                      const float    * __restrict__ q_Tx64x512,
                                      const uint16_t * __restrict__ kv_ring_f16,
                                      const float    * __restrict__ noise_kv_f32,
                                      const float    * __restrict__ sinks_64,
                                      uint32_t        pos0,
                                      uint32_t        n_draft,
                                      uint32_t        injected_valid_from,
                                      float           scale)
{
    constexpr int D   = 512;
    constexpr int TR  = 16;
    constexpr int DPL = 16; /* 512 / 32 */
    constexpr int HPB = 8;
    constexpr int KP  = D + 8;

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int tid  = w * 32 + lane;
    const uint32_t h = blockIdx.x * HPB + w;
    const uint32_t t = blockIdx.y;
    if (h >= DS41_ATTN_Q_HEADS || t >= n_draft) return;

    const uint32_t pos = pos0 + t;
    uint32_t raw_start = (pos >= DS41_ATTN_SWA_WINDOW - 1u) ? (pos - (DS41_ATTN_SWA_WINDOW - 1u)) : 0u;
    if (raw_start < injected_valid_from) raw_start = injected_valid_from;
    const uint32_t n_inj = (pos0 > raw_start) ? (pos0 - raw_start) : 0u;
    const uint32_t n_tot = n_inj + n_draft;

    __shared__ __half kt[TR][KP];

    float qv[DPL];
    const float *qh = q_Tx64x512 + ((size_t)t * DS41_ATTN_Q_HEADS + h) * D + lane * DPL;
    #pragma unroll
    for (int i = 0; i < DPL; ++i) qv[i] = qh[i];

    float o[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; ++i) o[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    for (uint32_t kb = 0u; kb < n_tot; kb += TR) {
        const uint32_t n_tile = (n_tot - kb < TR) ? (n_tot - kb) : TR;

        /* 256 threads cooperatively stage `n_tile` rows x 512 elems into FP16 LDS. */
        for (uint32_t e = tid; e < n_tile * 64u; e += 256u) {
            const uint32_t r = e >> 6;
            const uint32_t c = e & 63u;
            const uint32_t j = kb + r;
            if (j < n_inj) {
                const uint32_t slot = (raw_start + j) & (kDsparkRingCap - 1u);
                const uint4 v = reinterpret_cast<const uint4 *>(kv_ring_f16 + (size_t)slot * D)[c];
                *reinterpret_cast<uint4 *>(&kt[r][8u * c]) = v;
            } else {
                const uint32_t nj = j - n_inj;
                const float *src = noise_kv_f32 + (size_t)nj * D + 8u * c;
                __half *dst = &kt[r][8u * c];
                #pragma unroll
                for (int u = 0; u < 8; ++u) dst[u] = __float2half(src[u]);
            }
        }
        __syncthreads();

        float s = -INFINITY;
        for (uint32_t r = 0u; r < n_tile; ++r) {
            const __half *kr = &kt[r][lane * DPL];
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL; ++i) acc = fmaf(qv[i], __half2float(kr[i]), acc);
            acc = dspark_warp_sum32(acc);
            if (static_cast<uint32_t>(lane) == r) {
                s = acc * scale;
            }
        }

        float mx = s;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        const float m_new = fmaxf(m, mx);
        float alpha = 1.0f;
        float p = 0.0f;
        if (m_new != -INFINITY) {
            alpha = expf(m - m_new);
            p = (static_cast<uint32_t>(lane) < n_tile) ? expf(s - m_new) : 0.0f;
        }
        const float ps = dspark_warp_sum32(p);
        l = l * alpha + ps;
        m = m_new;

        #pragma unroll
        for (int i = 0; i < DPL; ++i) o[i] *= alpha;
        for (uint32_t r = 0u; r < n_tile; ++r) {
            const float pr = __shfl(p, static_cast<int>(r), 32);
            const __half *kr = &kt[r][lane * DPL];
            #pragma unroll
            for (int i = 0; i < DPL; ++i) o[i] = fmaf(pr, __half2float(kr[i]), o[i]);
        }
        __syncthreads();
    }

    if (sinks_64 && m != -INFINITY) {
        l += expf(sinks_64[h] - m);
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float *out = out_Tx64x512 + ((size_t)t * DS41_ATTN_Q_HEADS + h) * D + lane * DPL;
    #pragma unroll
    for (int i = 0; i < DPL; ++i) out[i] = o[i] * inv;
}

/* ============================================================================
 * 3. Chained Markov Head + Confidence Head + d2t Argmax (Zero Mid-Chain Syncs!)
 * ============================================================================ */

/* Dequantize markov_w1[*cur_prev_d] (256 elems = 8 Q8_0 blocks) -> w1_prev[256] F32,
 * AND compute conf[slot] = sigmoid(dot(conf_proj, [hc_out[slot, 0..5119]; w1_prev[0..255]])). */
__global__ __launch_bounds__(256)
void dspark_markov_w1_and_conf_kernel(float          *w1_prev_256,
                                      float          *conf_out_slot,
                                      const uint8_t  *markov_w1_q8,
                                      const uint16_t *conf_proj_bf16,
                                      const float    *hc_out_slot_5120,
                                      const uint32_t *cur_prev_d)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t prev = *cur_prev_d;

    /* 256 threads dequantize 256 Q8_0 elements (8 blocks of 34 B = 272 B). */
    const uint8_t *row = markov_w1_q8 + (size_t)prev * (8u * 34u);
    const uint32_t blk_i = tid >> 5;
    const uint32_t elem  = tid & 31u;
    const uint8_t *blk = row + (size_t)blk_i * 34u;
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2u);
    const float d = dspark_f16_bits_to_f32(d_bits);
    const float w1_v = d * static_cast<float>(static_cast<int8_t>(blk[2u + elem]));
    w1_prev_256[tid] = w1_v;

    /* Dot with conf_proj[0..5375] = [hc_out(5120); w1_prev(256)]. */
    float acc = w1_v * dspark_bf16_to_f32(conf_proj_bf16[DS41_HIDDEN_SIZE + tid]);
    for (uint32_t i = tid; i < DS41_HIDDEN_SIZE; i += 256u) {
        acc = fmaf(hc_out_slot_5120[i], dspark_bf16_to_f32(conf_proj_bf16[i]), acc);
    }
    acc = dspark_warp_sum32(acc);
    __shared__ float sw[8];
    if ((tid & 31u) == 0u) sw[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sw[i];
        *conf_out_slot = 1.0f / (1.0f + expf(-tot));
    }
}

/* Compute logits_out[r] = base_draft[r] + dot(markov_w2[r, 0..255], w1_prev[0..255]) for r in [0..32767]. */
__global__ __launch_bounds__(128)
void dspark_markov_bias_add_kernel(float         *logits_out,
                                   const float   *base_draft,
                                   const uint8_t *markov_w2_q8,
                                   const float   *w1_prev_256,
                                   uint32_t       draft_vocab)
{
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;

    __shared__ float sw1[DS41_DSPARK_MARKOV_RANK];
    if (threadIdx.x < 128u) {
        sw1[threadIdx.x]        = w1_prev_256[threadIdx.x];
        sw1[threadIdx.x + 128u] = w1_prev_256[threadIdx.x + 128u];
    }
    __syncthreads();
    if (row >= draft_vocab) return;

    /* 256 cols = 8 Q8_0 blocks -> 8 lanes active? Even better: 4 lanes per Q8_0 block (8 elems/lane)! */
    const uint32_t blk_i = lane >> 2;         /* 0..7 */
    const uint32_t q_off = (lane & 3u) << 3;  /* 0, 8, 16, 24 */
    const uint8_t *blk = markov_w2_q8 + (size_t)row * (8u * 34u) + (size_t)blk_i * 34u;
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2u);
    const float d = dspark_f16_bits_to_f32(d_bits);

    uint32_t q0, q1;
    memcpy(&q0, blk + 2u + q_off,      4u);
    memcpy(&q1, blk + 2u + q_off + 4u, 4u);
    const float *x = sw1 + (blk_i << 5) + q_off;

    float s = 0.0f;
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q0        ))), x[0], s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q0 >>  8u))), x[1], s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q0 >> 16u))), x[2], s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q0 >> 24u))), x[3], s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q1        ))), x[4], s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q1 >>  8u))), x[5], s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q1 >> 16u))), x[6], s);
    s = fmaf(static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(q1 >> 24u))), x[7], s);

    const float bias = dspark_warp_sum32(s * d);
    if (lane == 0u) {
        logits_out[row] = base_draft[row] + bias;
    }
}

/* Argmax over draft_vocab [32768] mapping best draft row r -> target ID d2t[r],
 * breaking exact ties by lower target ID, writing draft_id_slot AND updating *cur_prev_d. */
__global__ __launch_bounds__(256)
void dspark_argmax_d2t_kernel(uint32_t       *draft_id_slot,
                              uint32_t       *cur_prev_d,
                              const float    *logits_32k,
                              const uint32_t *d2t_u32,
                              uint32_t        draft_vocab)
{
    const uint32_t tid = threadIdx.x;
    float best_v = -INFINITY;
    uint32_t best_t = UINT32_MAX;
    for (uint32_t i = tid; i < draft_vocab; i += 256u) {
        const float v = logits_32k[i];
        const uint32_t mapped = d2t_u32[i];
        if (v > best_v || (v == best_v && mapped < best_t)) {
            best_v = v;
            best_t = mapped;
        }
    }
    __shared__ float sv[256];
    __shared__ uint32_t st[256];
    sv[tid] = best_v;
    st[tid] = best_t;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint32_t ot = st[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && ot < st[tid])) {
                sv[tid] = ov;
                st[tid] = ot;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *draft_id_slot = st[0];
        *cur_prev_d    = st[0];
    }
}

struct DsparkLayerWeights {
    float    *attn_norm      = nullptr; /* F32 [5120] */
    float    *attn_sinks     = nullptr; /* F32 [64] */
    void     *wq_a           = nullptr; /* Q8_0 [5120, 1280] */
    float    *attn_q_a_norm  = nullptr; /* F32 [1280] */
    void     *wq_b           = nullptr; /* Q8_0 [1280, 32768] */
    void     *wkv            = nullptr; /* Q8_0 [5120, 512] */
    float    *attn_kv_norm   = nullptr; /* F32 [512] */
    void     *wo_a           = nullptr; /* Q8_0 [4096, 8192] */
    void     *wo_b           = nullptr; /* Q8_0 [8192, 5120] */

    void     *hc_attn_fn     = nullptr; /* Q8_0 [20480, 24] */
    float    *hc_attn_base   = nullptr; /* F32 [24] */
    float    *hc_attn_scale  = nullptr; /* F32 [3] */
    void     *hc_ffn_fn      = nullptr; /* Q8_0 [20480, 24] */
    float    *hc_ffn_base    = nullptr; /* F32 [24] */
    float    *hc_ffn_scale   = nullptr; /* F32 [3] */

    float    *ffn_norm       = nullptr; /* F32 [5120] */
    uint16_t *ffn_gate_inp   = nullptr; /* BF16 [5120, 128] */
    float    *exp_probs_b    = nullptr; /* F32 [128] */
    uint8_t  *ffn_gate_exps  = nullptr; /* Q2_K [5120, 2304, 128] */
    uint8_t  *ffn_up_exps    = nullptr; /* Q2_K [5120, 2304, 128] */
    uint8_t  *ffn_down_exps  = nullptr; /* Q2_K [2304, 5120, 128] */
    void     *ffn_gate_shexp = nullptr; /* Q8_0 [5120, 2304] */
    void     *ffn_up_shexp   = nullptr; /* Q8_0 [5120, 2304] */
    void     *ffn_down_shexp = nullptr; /* Q8_0 [2304, 5120] */
};

} /* anonymous namespace */

struct ds41_dspark {
    const uint16_t    *token_embd_bf16 = nullptr; /* borrowed from target worker */
    hipStream_t        stream = nullptr;          /* borrowed from target worker */

    uint8_t           *arena = nullptr;           /* single contiguous ~5.0 GiB GPU arena */
    void              *fc_q8 = nullptr;           /* Q8_0 [15360, 5120] */
    float             *enc_output_norm = nullptr; /* F32 [5120] */
    float             *output_norm = nullptr;     /* F32 [5120] */
    void              *output_q8 = nullptr;       /* Q8_0 [5120, 32768] */
    uint8_t           *markov_w1_q8 = nullptr;    /* Q8_0 [256, 129280] */
    uint8_t           *markov_w2_q8 = nullptr;    /* Q8_0 [256, 32768] */
    uint16_t          *conf_proj_bf16 = nullptr;  /* BF16 [5376] */
    DsparkLayerWeights layers[DS41_DSPARK_LAYERS]{};

    uint32_t          *d2t_h = nullptr;           /* host [32768] target IDs */
    uint32_t          *d2t_d = nullptr;           /* device [32768] target IDs */

    /* SWA KV rings [3][256, 512] FP16 (only 768 KiB total!) */
    uint16_t          *kv_ring[DS41_DSPARK_LAYERS]{};
    uint32_t           injected_valid_from = UINT32_MAX;
    uint32_t           injected_pos = 0u;
    mutable bool       device_faulted = false;

    /* Scratch buffers (inject up to 160 tokens, draft up to 5 tokens) */
    float             *inj_g_f32 = nullptr;       /* [160, 5120] */
    float             *inj_kv_f32 = nullptr;      /* [160, 512] */

    float             *inpL[2]{};                 /* [5, 4, 5120] */
    float             *pre_mix_cur = nullptr;     /* [5, 4] */
    float             *attn_pre = nullptr;        /* [5, 4] */
    float             *hc_post_w = nullptr;       /* [5, 4] */
    float             *hc_comb = nullptr;         /* [5, 16] */
    float             *hc_norm = nullptr;         /* [5, 20480] */
    float             *hc_mixes = nullptr;        /* [5, 24] */

    float             *cur_f32 = nullptr;         /* [5, 5120] */
    float             *hc_out_f32 = nullptr;      /* [5, 5120] pre-norm collapsed hidden for conf_proj */
    float             *qr_f32 = nullptr;          /* [5, 1280] */
    float             *q_f32 = nullptr;           /* [5, 32768] */
    float             *noise_kv_f32 = nullptr;    /* [5, 512] */
    float             *attn_out_q = nullptr;      /* [5, 32768] */
    float             *oa_f32 = nullptr;          /* [5, 8192] */

    float             *router_logits = nullptr;   /* [5, 128] */
    uint16_t          *top3_ids_d = nullptr;      /* [5, 3] */
    float             *top3_w_d = nullptr;        /* [5, 3] */
    float             *moe_inter = nullptr;       /* [15, 2304] */
    float             *moe_slots = nullptr;       /* [15, 5120] */
    float             *sh_gate = nullptr;         /* [5, 2304] */
    float             *sh_out = nullptr;          /* [5, 5120] */

    float             *base_logits = nullptr;     /* [5, 32768] */
    float             *final_logits = nullptr;    /* [5, 32768] */
    float             *w1_prev_d = nullptr;       /* [256] */
    uint32_t          *cur_prev_d = nullptr;      /* [1] */

    /* Mapped host/device small control arrays */
    uint32_t          *noise_tids_h = nullptr, *noise_tids_d = nullptr; /* [5] */
    uint32_t          *draft_ids_h = nullptr,  *draft_ids_d = nullptr;  /* [5] */
    float             *conf_h = nullptr,       *conf_d = nullptr;       /* [5] */
};

extern "C" bool ds41_dspark_create(ds41_dspark    **out,
                                   const char      *dspark_gguf_path,
                                   const uint16_t  *shared_token_embd_bf16,
                                   void            *stream,
                                   char            *error,
                                   size_t           error_size)
{
    if (!out || !dspark_gguf_path || !shared_token_embd_bf16 || !stream) {
        set_err(error, error_size, "invalid ds41_dspark_create arguments");
        return false;
    }
    *out = nullptr;

    nc5f_gguf_model gguf{};
    if (!nc5f_gguf_open_path(&gguf, dspark_gguf_path, error, error_size)) {
        return false;
    }

    ds41_dspark *d = new (std::nothrow) ds41_dspark();
    if (!d) {
        nc5f_gguf_close(&gguf);
        set_err(error, error_size, "OOM allocating ds41_dspark");
        return false;
    }
    d->token_embd_bf16 = shared_token_embd_bf16;
    d->stream = static_cast<hipStream_t>(stream);

    /* Load d2t I64[32768] -> uint32_t host + device array. */
    const nc5f_gguf_tensor *t_d2t = nc5f_gguf_find_tensor(&gguf, "d2t");
    if (!t_d2t || t_d2t->ggml_type != NC5F_GGML_TYPE_I64 || t_d2t->ne[0] != DS41_DSPARK_DRAFT_VOCAB) {
        nc5f_gguf_close(&gguf);
        ds41_dspark_destroy(d);
        set_err(error, error_size, "dspark GGUF missing valid I64[32768] d2t tensor");
        return false;
    }
    std::vector<int64_t> d2t_i64(DS41_DSPARK_DRAFT_VOCAB);
    if (!nc5f_gguf_read_tensor(&gguf, t_d2t, d2t_i64.data(), d2t_i64.size() * sizeof(int64_t), error, error_size)) {
        nc5f_gguf_close(&gguf);
        ds41_dspark_destroy(d);
        return false;
    }
    d->d2t_h = static_cast<uint32_t *>(malloc(DS41_DSPARK_DRAFT_VOCAB * sizeof(uint32_t)));
    if (!d->d2t_h) {
        nc5f_gguf_close(&gguf);
        ds41_dspark_destroy(d);
        set_err(error, error_size, "OOM allocating d2t_h");
        return false;
    }
    for (uint32_t i = 0u; i < DS41_DSPARK_DRAFT_VOCAB; ++i) {
        if (d2t_i64[i] < 0 || d2t_i64[i] >= static_cast<int64_t>(DS41_VOCAB_SIZE)) {
            nc5f_gguf_close(&gguf);
            ds41_dspark_destroy(d);
            set_err(error, error_size, "d2t[%u] = %lld out of vocab range", i, static_cast<long long>(d2t_i64[i]));
            return false;
        }
        d->d2t_h[i] = static_cast<uint32_t>(d2t_i64[i]);
    }
    if (hipMalloc(&d->d2t_d, DS41_DSPARK_DRAFT_VOCAB * sizeof(uint32_t)) != hipSuccess ||
        hipMemcpy(d->d2t_d, d->d2t_h, DS41_DSPARK_DRAFT_VOCAB * sizeof(uint32_t), hipMemcpyHostToDevice) != hipSuccess) {
        nc5f_gguf_close(&gguf);
        ds41_dspark_destroy(d);
        set_err(error, error_size, "d2t GPU upload failed");
        return false;
    }

    /* Plan and load all 79 GPU weight tensors into one contiguous arena (~5.0 GiB). */
    struct Req {
        std::string name;
        void **ptr_out;
        uint64_t off;
        uint64_t bytes;
        const nc5f_gguf_tensor *meta;
    };
    std::vector<Req> reqs;
    reqs.reserve(80u);
    auto add = [&](const char *name, void **ptr_out) {
        reqs.push_back({ name, ptr_out, 0u, 0u, nullptr });
    };

    add("fc.weight",              &d->fc_q8);
    add("enc.output_norm.weight", reinterpret_cast<void **>(&d->enc_output_norm));
    add("output_norm.weight",     reinterpret_cast<void **>(&d->output_norm));
    add("output.weight",          &d->output_q8);
    add("markov_w1.weight",       reinterpret_cast<void **>(&d->markov_w1_q8));
    add("markov_w2.weight",       reinterpret_cast<void **>(&d->markov_w2_q8));
    add("conf_proj.weight",       reinterpret_cast<void **>(&d->conf_proj_bf16));

    char tn[128];
    for (uint32_t l = 0u; l < DS41_DSPARK_LAYERS; ++l) {
        DsparkLayerWeights &lw = d->layers[l];
        auto add_l = [&](const char *sub, void **ptr_out) {
            snprintf(tn, sizeof(tn), "blk.%u.%s", l, sub);
            add(tn, ptr_out);
        };
        add_l("attn_norm.weight",      reinterpret_cast<void **>(&lw.attn_norm));
        add_l("attn_sinks.weight",     reinterpret_cast<void **>(&lw.attn_sinks));
        add_l("attn_q_a.weight",       &lw.wq_a);
        add_l("attn_q_a_norm.weight",  reinterpret_cast<void **>(&lw.attn_q_a_norm));
        add_l("attn_q_b.weight",       &lw.wq_b);
        add_l("attn_kv.weight",        &lw.wkv);
        add_l("attn_kv_a_norm.weight", reinterpret_cast<void **>(&lw.attn_kv_norm));
        add_l("attn_output_a.weight",  &lw.wo_a);
        add_l("attn_output_b.weight",  &lw.wo_b);
        add_l("hc_attn_fn.weight",     &lw.hc_attn_fn);
        add_l("hc_attn_base.weight",   reinterpret_cast<void **>(&lw.hc_attn_base));
        add_l("hc_attn_scale.weight",  reinterpret_cast<void **>(&lw.hc_attn_scale));
        add_l("hc_ffn_fn.weight",      &lw.hc_ffn_fn);
        add_l("hc_ffn_base.weight",    reinterpret_cast<void **>(&lw.hc_ffn_base));
        add_l("hc_ffn_scale.weight",   reinterpret_cast<void **>(&lw.hc_ffn_scale));
        add_l("ffn_norm.weight",       reinterpret_cast<void **>(&lw.ffn_norm));
        add_l("ffn_gate_inp.weight",   reinterpret_cast<void **>(&lw.ffn_gate_inp));
        add_l("exp_probs_b.bias",      reinterpret_cast<void **>(&lw.exp_probs_b));
        add_l("ffn_gate_exps.weight",  reinterpret_cast<void **>(&lw.ffn_gate_exps));
        add_l("ffn_up_exps.weight",    reinterpret_cast<void **>(&lw.ffn_up_exps));
        add_l("ffn_down_exps.weight",  reinterpret_cast<void **>(&lw.ffn_down_exps));
        add_l("ffn_gate_shexp.weight", &lw.ffn_gate_shexp);
        add_l("ffn_up_shexp.weight",   &lw.ffn_up_shexp);
        add_l("ffn_down_shexp.weight", &lw.ffn_down_shexp);
    }

    uint64_t total_arena = 0u;
    for (auto &r : reqs) {
        r.meta = nc5f_gguf_find_tensor(&gguf, r.name.c_str());
        if (!r.meta) {
            nc5f_gguf_close(&gguf);
            ds41_dspark_destroy(d);
            set_err(error, error_size, "missing required DSpark tensor: %s", r.name.c_str());
            return false;
        }
        total_arena = align_up(total_arena, 256u);
        r.off = total_arena;
        r.bytes = r.meta->byte_length;
        total_arena += r.bytes;
    }

    if (hipMalloc(&d->arena, static_cast<size_t>(total_arena)) != hipSuccess) {
        nc5f_gguf_close(&gguf);
        ds41_dspark_destroy(d);
        set_err(error, error_size, "hipMalloc DSpark arena (%.2f GiB) failed",
                static_cast<double>(total_arena) / (1024.0 * 1024.0 * 1024.0));
        return false;
    }

    constexpr size_t kBounceBytes = 64u * 1024u * 1024u;
    void *bounce = nullptr;
    if (hipHostMalloc(&bounce, kBounceBytes, hipHostMallocDefault) != hipSuccess) {
        nc5f_gguf_close(&gguf);
        ds41_dspark_destroy(d);
        set_err(error, error_size, "hipHostMalloc DSpark bounce failed");
        return false;
    }

    bool ok = true;
    for (auto &r : reqs) {
        *r.ptr_out = d->arena + r.off;
        uint64_t rem = r.bytes;
        uint64_t done = 0u;
        while (rem > 0u) {
            const size_t chunk = (rem > kBounceBytes) ? kBounceBytes : static_cast<size_t>(rem);
            if (!nc5f_gguf_pread_shard(&gguf, r.meta->shard, r.meta->byte_offset + done,
                                       bounce, chunk, error, error_size)) {
                ok = false;
                break;
            }
            if (hipMemcpy(d->arena + r.off + done, bounce, chunk, hipMemcpyHostToDevice) != hipSuccess) {
                set_err(error, error_size, "hipMemcpy failed for DSpark %s", r.name.c_str());
                ok = false;
                break;
            }
            done += chunk;
            rem -= chunk;
        }
        if (!ok) break;
    }
    (void)hipHostFree(bounce);
    nc5f_gguf_close(&gguf);
    if (!ok) {
        ds41_dspark_destroy(d);
        return false;
    }

    /* Allocate SWA KV rings + scratch buffers (~14 MiB total). */
    auto alloc_d = [&](auto **ptr, size_t bytes) -> bool {
        return hipMalloc(reinterpret_cast<void **>(ptr), bytes) == hipSuccess;
    };
    auto alloc_m = [&](auto **h, auto **dev, size_t bytes) -> bool {
        return hipHostMalloc(reinterpret_cast<void **>(h), bytes, hipHostMallocMapped) == hipSuccess &&
               hipHostGetDevicePointer(reinterpret_cast<void **>(dev), *h, 0) == hipSuccess;
    };

    const size_t B = DS41_DSPARK_BLOCK_SIZE;
    for (uint32_t l = 0u; l < DS41_DSPARK_LAYERS; ++l) {
        ok = ok && alloc_d(&d->kv_ring[l], (size_t)kDsparkRingCap * DS41_ATTN_HEAD_DIM * sizeof(uint16_t));
    }
    ok = ok && alloc_d(&d->inj_g_f32,     (size_t)kDsparkMaxInject * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&d->inj_kv_f32,    (size_t)kDsparkMaxInject * DS41_ATTN_HEAD_DIM * sizeof(float));
    ok = ok && alloc_d(&d->inpL[0],       B * DS41_HC_DIM * sizeof(float));
    ok = ok && alloc_d(&d->inpL[1],       B * DS41_HC_DIM * sizeof(float));
    ok = ok && alloc_d(&d->pre_mix_cur,   B * DS41_HC_MULT * sizeof(float));
    ok = ok && alloc_d(&d->attn_pre,      B * DS41_HC_MULT * sizeof(float));
    ok = ok && alloc_d(&d->hc_post_w,     B * DS41_HC_MULT * sizeof(float));
    ok = ok && alloc_d(&d->hc_comb,       B * 16u * sizeof(float));
    ok = ok && alloc_d(&d->hc_norm,       B * DS41_HC_DIM * sizeof(float));
    ok = ok && alloc_d(&d->hc_mixes,      B * DS41_HC_MIX_DIM * sizeof(float));
    ok = ok && alloc_d(&d->cur_f32,       B * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&d->hc_out_f32,    B * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&d->qr_f32,        B * DS41_ATTN_Q_LORA_RANK * sizeof(float));
    ok = ok && alloc_d(&d->q_f32,         B * DS41_ATTN_Q_DIM * sizeof(float));
    ok = ok && alloc_d(&d->noise_kv_f32,  B * DS41_ATTN_HEAD_DIM * sizeof(float));
    ok = ok && alloc_d(&d->attn_out_q,    B * DS41_ATTN_Q_DIM * sizeof(float));
    ok = ok && alloc_d(&d->oa_f32,        B * DS41_ATTN_O_PROJ_DIM * sizeof(float));
    ok = ok && alloc_d(&d->router_logits, B * DS41_DSPARK_EXPERTS * sizeof(float));
    ok = ok && alloc_d(&d->top3_ids_d,    B * DS41_DSPARK_TOP_K * sizeof(uint16_t));
    ok = ok && alloc_d(&d->top3_w_d,      B * DS41_DSPARK_TOP_K * sizeof(float));
    ok = ok && alloc_d(&d->moe_inter,     B * DS41_DSPARK_TOP_K * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&d->moe_slots,     B * DS41_DSPARK_TOP_K * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&d->sh_gate,       B * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&d->sh_out,        B * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&d->base_logits,   B * DS41_DSPARK_DRAFT_VOCAB * sizeof(float));
    ok = ok && alloc_d(&d->final_logits,  B * DS41_DSPARK_DRAFT_VOCAB * sizeof(float));
    ok = ok && alloc_d(&d->w1_prev_d,     DS41_DSPARK_MARKOV_RANK * sizeof(float));
    ok = ok && alloc_d(&d->cur_prev_d,    sizeof(uint32_t));

    ok = ok && alloc_m(&d->noise_tids_h, &d->noise_tids_d, B * sizeof(uint32_t));
    ok = ok && alloc_m(&d->draft_ids_h,  &d->draft_ids_d,  B * sizeof(uint32_t));
    ok = ok && alloc_m(&d->conf_h,       &d->conf_d,       B * sizeof(float));

    if (!ok) {
        ds41_dspark_destroy(d);
        set_err(error, error_size, "DSpark scratch buffer allocation failed");
        return false;
    }

    *out = d;
    return true;
}

extern "C" void ds41_dspark_destroy(ds41_dspark *d)
{
    if (!d) return;
    if (d->stream) (void)hipStreamSynchronize(d->stream);

    auto free_d = [](auto *p) { if (p) (void)hipFree(p); };
    auto free_h = [](auto *p) { if (p) (void)hipHostFree(p); };

    free(d->d2t_h);
    free_d(d->d2t_d);
    free_d(d->arena);
    for (uint32_t l = 0u; l < DS41_DSPARK_LAYERS; ++l) free_d(d->kv_ring[l]);
    free_d(d->inj_g_f32); free_d(d->inj_kv_f32);
    free_d(d->inpL[0]); free_d(d->inpL[1]);
    free_d(d->pre_mix_cur); free_d(d->attn_pre); free_d(d->hc_post_w); free_d(d->hc_comb);
    free_d(d->hc_norm); free_d(d->hc_mixes);
    free_d(d->cur_f32); free_d(d->hc_out_f32);
    free_d(d->qr_f32); free_d(d->q_f32); free_d(d->noise_kv_f32);
    free_d(d->attn_out_q); free_d(d->oa_f32);
    free_d(d->router_logits); free_d(d->top3_ids_d); free_d(d->top3_w_d);
    free_d(d->moe_inter); free_d(d->moe_slots); free_d(d->sh_gate); free_d(d->sh_out);
    free_d(d->base_logits); free_d(d->final_logits);
    free_d(d->w1_prev_d); free_d(d->cur_prev_d);
    free_h(d->noise_tids_h); free_h(d->draft_ids_h); free_h(d->conf_h);

    delete d;
}

extern "C" void ds41_dspark_reset(ds41_dspark *d)
{
    if (!d) return;
    d->injected_valid_from = UINT32_MAX;
    d->injected_pos = 0u;
}

extern "C" uint32_t ds41_dspark_injected_pos(const ds41_dspark *d)
{
    return d ? d->injected_pos : 0u;
}

struct ds41_dspark_snapshot {
    uint32_t injected_valid_from;
    uint32_t injected_pos;
    uint16_t kv_ring[DS41_DSPARK_LAYERS][kDsparkRingCap * DS41_ATTN_HEAD_DIM];
};

extern "C" bool ds41_dspark_save_snapshot(const ds41_dspark     *d,
                                          ds41_dspark_snapshot **out,
                                          char                  *error,
                                          size_t                 error_size)
{
    if (!d || !out) {
        set_err(error, error_size, "invalid ds41_dspark_save_snapshot arguments");
        return false;
    }
    if (d->device_faulted) {
        set_err(error, error_size, "dspark already in device-faulted state");
        return false;
    }
    *out = nullptr;
    ds41_dspark_snapshot *s = new (std::nothrow) ds41_dspark_snapshot();
    if (!s) {
        set_err(error, error_size, "oom allocating ds41_dspark_snapshot");
        return false;
    }
    s->injected_valid_from = d->injected_valid_from;
    s->injected_pos = d->injected_pos;
    const size_t layer_b = (size_t)kDsparkRingCap * DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
    for (uint32_t l = 0u; l < DS41_DSPARK_LAYERS; ++l) {
        if (hipMemcpyAsync(s->kv_ring[l], d->kv_ring[l], layer_b,
                           hipMemcpyDeviceToHost, d->stream) != hipSuccess) {
            d->device_faulted = true;
            delete s;
            set_err(error, error_size, "ds41_dspark_save_snapshot kv_ring[%u] D2H failed", l);
            return false;
        }
    }
    if (hipStreamSynchronize(d->stream) != hipSuccess) {
        d->device_faulted = true;
        delete s;
        set_err(error, error_size, "ds41_dspark_save_snapshot stream sync failed");
        return false;
    }
    *out = s;
    return true;
}

extern "C" bool ds41_dspark_restore_snapshot(ds41_dspark                *d,
                                             const ds41_dspark_snapshot *snap,
                                             char                       *error,
                                             size_t                      error_size)
{
    if (!d || !snap) {
        set_err(error, error_size, "invalid ds41_dspark_restore_snapshot arguments");
        return false;
    }
    if (d->device_faulted) {
        set_err(error, error_size, "dspark already in device-faulted state");
        return false;
    }
    const size_t layer_b = (size_t)kDsparkRingCap * DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
    for (uint32_t l = 0u; l < DS41_DSPARK_LAYERS; ++l) {
        if (hipMemcpyAsync(d->kv_ring[l], snap->kv_ring[l], layer_b,
                           hipMemcpyHostToDevice, d->stream) != hipSuccess) {
            d->device_faulted = true;
            set_err(error, error_size, "ds41_dspark_restore_snapshot kv_ring[%u] H2D failed", l);
            return false;
        }
    }
    if (hipStreamSynchronize(d->stream) != hipSuccess) {
        d->device_faulted = true;
        set_err(error, error_size, "ds41_dspark_restore_snapshot stream sync failed");
        return false;
    }
    d->injected_valid_from = snap->injected_valid_from;
    d->injected_pos = snap->injected_pos;
    return true;
}

extern "C" void ds41_dspark_snapshot_destroy(ds41_dspark_snapshot *snap)
{
    delete snap;
}

extern "C" size_t ds41_dspark_snapshot_bytes(const ds41_dspark_snapshot *snap)
{
    return snap ? sizeof(ds41_dspark_snapshot) : 0u;
}

extern "C" bool ds41_dspark_is_device_faulted(const ds41_dspark *d)
{
    return d ? d->device_faulted : false;
}

extern "C" bool ds41_dspark_inject(ds41_dspark *d,
                                   const float *target_feat_dev,
                                   uint32_t     pos0,
                                   uint32_t     count,
                                   char        *error,
                                   size_t       error_size)
{
    if (!d || !target_feat_dev) {
        set_err(error, error_size, "invalid ds41_dspark_inject arguments");
        return false;
    }
    if (count == 0u) return true;

    uint32_t done = 0u;
    while (done < count) {
        const uint32_t T = (count - done > kDsparkMaxInject) ? kDsparkMaxInject : (count - done);
        const float *src = target_feat_dev + (size_t)done * DS41_DSPARK_FEAT_DIM;
        const uint32_t p0 = pos0 + done;

        if (!ds41_rocm_q8_0_matmul_f32(d->inj_g_f32, d->fc_q8, src,
                                       T, DS41_HIDDEN_SIZE, DS41_DSPARK_FEAT_DIM, d->stream) ||
            !ds41_rocm_rmsnorm_f32(d->inj_g_f32, d->inj_g_f32, d->enc_output_norm,
                                   T, DS41_HIDDEN_SIZE, kDsparkRmsEps, d->stream)) {
            set_err(error, error_size, "DSpark inject fc/norm failed");
            return false;
        }
        for (uint32_t l = 0u; l < DS41_DSPARK_LAYERS; ++l) {
            const DsparkLayerWeights &lw = d->layers[l];
            if (!ds41_rocm_q8_0_matmul_f32(d->inj_kv_f32, lw.wkv, d->inj_g_f32,
                                           T, DS41_ATTN_HEAD_DIM, DS41_HIDDEN_SIZE, d->stream) ||
                !ds41_rocm_rmsnorm_f32(d->inj_kv_f32, d->inj_kv_f32, lw.attn_kv_norm,
                                       T, DS41_ATTN_HEAD_DIM, kDsparkRmsEps, d->stream) ||
                !ds41_rocm_rope_norm_inplace(d->inj_kv_f32, nullptr, static_cast<int32_t>(p0), T, 1u,
                                             DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM,
                                             true, false, d->stream) ||
                !ds41_rocm_write_raw_kv_f16(d->kv_ring[l], d->inj_kv_f32, p0, T, kDsparkRingCap, d->stream)) {
                set_err(error, error_size, "DSpark inject KV failed at L%u", l);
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

extern "C" bool ds41_dspark_draft(ds41_dspark *d,
                                  uint32_t     anchor_tok,
                                  uint32_t     pos0,
                                  uint32_t     n_draft,
                                  float        p_min,
                                  uint32_t    *out_draft_tokens,
                                  uint32_t    *out_n_emitted,
                                  float       *out_conf_opt,
                                  float       *out_draft_logits_v32k_opt,
                                  double      *out_ms_opt,
                                  char        *error,
                                  size_t       error_size)
{
    if (!d || !out_draft_tokens || !out_n_emitted || n_draft == 0u || n_draft > DS41_DSPARK_BLOCK_SIZE) {
        set_err(error, error_size, "invalid ds41_dspark_draft arguments (n_draft=%u)", n_draft);
        return false;
    }
    const double t0 = now_ms();

    /* 1. Build noise block [anchor_tok, MASK, MASK, ...] of length n_draft. */
    d->noise_tids_h[0] = anchor_tok;
    for (uint32_t i = 1u; i < n_draft; ++i) d->noise_tids_h[i] = DS41_DSPARK_MASK_TOKEN;

    int cur_buf = 0;
    if (!ds41_rocm_embed_init_hc(d->inpL[cur_buf], d->pre_mix_cur, d->token_embd_bf16,
                                 d->noise_tids_d, n_draft, DS41_HIDDEN_SIZE, d->stream)) {
        set_err(error, error_size, "DSpark embed_init_hc failed");
        return false;
    }

    const float attn_scale = 1.0f / sqrtf(static_cast<float>(DS41_ATTN_HEAD_DIM));
    const uint32_t valid_from = (d->injected_valid_from == UINT32_MAX) ? pos0 : d->injected_valid_from;

    /* 2. Run 3 lagged-HC DSV4.1 layers completely asynchronously on GPU (zero mid-graph host sync!). */
    for (uint32_t l = 0u; l < DS41_DSPARK_LAYERS; ++l) {
        const DsparkLayerWeights &lw = d->layers[l];

        /* Pre-Attention HC + Attn Norm */
        if (!ds41_rocm_hc_mix_q8_0(d->attn_pre, d->hc_post_w, d->hc_comb, d->hc_norm, d->hc_mixes,
                                   d->inpL[cur_buf], lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                   n_draft, DS41_HIDDEN_SIZE, kDsparkRmsEps, DS41_HC_EPS, DS41_HC_SINKHORN_ITERS, d->stream) ||
            !ds41_rocm_hc_pre(d->cur_f32, d->inpL[cur_buf], d->pre_mix_cur, n_draft, DS41_HIDDEN_SIZE, d->stream) ||
            !ds41_rocm_rmsnorm_f32(d->cur_f32, d->cur_f32, lw.attn_norm, n_draft, DS41_HIDDEN_SIZE, kDsparkRmsEps, d->stream)) {
            set_err(error, error_size, "DSpark attn HC/norm failed at L%u", l);
            return false;
        }

        /* Noise-block Q & ephemeral KV projections + norms + forward NORM RoPE (base=10000, NO YaRN!) */
        if (!ds41_rocm_q8_0_matmul_f32(d->qr_f32, lw.wq_a, d->cur_f32, n_draft, DS41_ATTN_Q_LORA_RANK, DS41_HIDDEN_SIZE, d->stream) ||
            !ds41_rocm_rmsnorm_f32(d->qr_f32, d->qr_f32, lw.attn_q_a_norm, n_draft, DS41_ATTN_Q_LORA_RANK, kDsparkRmsEps, d->stream) ||
            !ds41_rocm_q8_0_matmul_f32(d->q_f32, lw.wq_b, d->qr_f32, n_draft, DS41_ATTN_Q_DIM, DS41_ATTN_Q_LORA_RANK, d->stream) ||
            !ds41_rocm_rope_norm_inplace(d->q_f32, nullptr, static_cast<int32_t>(pos0), n_draft, DS41_ATTN_Q_HEADS,
                                         DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM, true, false, d->stream) ||
            !ds41_rocm_q8_0_matmul_f32(d->noise_kv_f32, lw.wkv, d->cur_f32, n_draft, DS41_ATTN_HEAD_DIM, DS41_HIDDEN_SIZE, d->stream) ||
            !ds41_rocm_rmsnorm_f32(d->noise_kv_f32, d->noise_kv_f32, lw.attn_kv_norm, n_draft, DS41_ATTN_HEAD_DIM, kDsparkRmsEps, d->stream) ||
            !ds41_rocm_rope_norm_inplace(d->noise_kv_f32, nullptr, static_cast<int32_t>(pos0), n_draft, 1u,
                                         DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM, true, false, d->stream)) {
            set_err(error, error_size, "DSpark Q/KV proj failed at L%u", l);
            return false;
        }

        /* Non-causal SWA attention over injected target ring + ephemeral noise_kv + sinks[64] */
        hipLaunchKernelGGL(dspark_noncausal_swa_attn_kernel,
                           dim3(DS41_ATTN_Q_HEADS / 8u, n_draft), dim3(32u, 8u), 0, d->stream,
                           d->attn_out_q, d->q_f32, d->kv_ring[l], d->noise_kv_f32, lw.attn_sinks,
                           pos0, n_draft, valid_from, attn_scale);
        if (hipGetLastError() != hipSuccess) {
            set_err(error, error_size, "DSpark noncausal SWA attn failed at L%u", l);
            return false;
        }

        /* Inverse NORM RoPE + grouped wo_a + wo_b + post-attn HC */
        const int next_buf = 1 - cur_buf;
        if (!ds41_rocm_rope_norm_inplace(d->attn_out_q, nullptr, static_cast<int32_t>(pos0), n_draft, DS41_ATTN_Q_HEADS,
                                         DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM, false, false, d->stream) ||
            !ds41_rocm_q8_0_grouped_matmul_f32(d->oa_f32, lw.wo_a, d->attn_out_q,
                                               n_draft, DS41_ATTN_O_GROUPS, DS41_ATTN_O_LORA_RANK, DS41_ATTN_O_GROUP_DIM, d->stream) ||
            !ds41_rocm_q8_0_matmul_f32(d->cur_f32, lw.wo_b, d->oa_f32,
                                       n_draft, DS41_HIDDEN_SIZE, DS41_ATTN_O_PROJ_DIM, d->stream) ||
            !ds41_rocm_hc_post(d->inpL[next_buf], d->cur_f32, d->inpL[cur_buf],
                               d->hc_post_w, d->hc_comb, n_draft, DS41_HIDDEN_SIZE, d->stream)) {
            set_err(error, error_size, "DSpark wo/hc_post failed at L%u", l);
            return false;
        }
        cur_buf = next_buf;

        /* Pre-FFN HC (updates pre_mix_cur for NEXT layer / final head) + FFN Norm */
        if (!ds41_rocm_hc_mix_q8_0(d->pre_mix_cur, d->hc_post_w, d->hc_comb, d->hc_norm, d->hc_mixes,
                                   d->inpL[cur_buf], lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                   n_draft, DS41_HIDDEN_SIZE, kDsparkRmsEps, DS41_HC_EPS, DS41_HC_SINKHORN_ITERS, d->stream) ||
            !ds41_rocm_hc_pre(d->cur_f32, d->inpL[cur_buf], d->attn_pre, n_draft, DS41_HIDDEN_SIZE, d->stream) ||
            !ds41_rocm_rmsnorm_f32(d->cur_f32, d->cur_f32, lw.ffn_norm, n_draft, DS41_HIDDEN_SIZE, kDsparkRmsEps, d->stream)) {
            set_err(error, error_size, "DSpark ffn HC/norm failed at L%u", l);
            return false;
        }

        /* Router (128 experts, top-3, sqrtsoftplus, scale=1.5) */
        if (!ds41_rocm_bf16_matmul_f32(d->router_logits, lw.ffn_gate_inp, d->cur_f32,
                                       n_draft, DS41_DSPARK_EXPERTS, DS41_HIDDEN_SIZE, true, d->stream) ||
            !ds41_rocm_router_sqrtsoftplus_topk(d->top3_ids_d, d->top3_w_d, d->router_logits, lw.exp_probs_b,
                                                n_draft, DS41_DSPARK_EXPERTS, DS41_DSPARK_TOP_K,
                                                DS41_EXPERT_WEIGHTS_SCALE, d->stream)) {
            set_err(error, error_size, "DSpark router failed at L%u", l);
            return false;
        }

        /* Resident Q2_K top-3 routed MoE + Q8_0 shared expert + combine + post-FFN HC */
        const uint32_t n_pairs = n_draft * DS41_DSPARK_TOP_K;
        hipLaunchKernelGGL(dspark_q2k_gate_up_swiglu_moe_kernel,
                           dim3((DS41_MOE_INTERMEDIATE_SIZE + 3u) / 4u, n_pairs), dim3(128u), 0, d->stream,
                           d->moe_inter, lw.ffn_gate_exps, lw.ffn_up_exps, d->cur_f32,
                           d->top3_ids_d, DS41_DSPARK_TOP_K, DS41_MOE_INTERMEDIATE_SIZE,
                           DS41_HIDDEN_SIZE, DS41_SWIGLU_CLAMP);
        hipLaunchKernelGGL(dspark_q2k_down_moe_kernel,
                           dim3((DS41_HIDDEN_SIZE + 3u) / 4u, n_pairs), dim3(128u), 0, d->stream,
                           d->moe_slots, lw.ffn_down_exps, d->moe_inter, d->top3_ids_d, d->top3_w_d,
                           DS41_HIDDEN_SIZE, DS41_MOE_INTERMEDIATE_SIZE);
        if (hipGetLastError() != hipSuccess) {
            set_err(error, error_size, "DSpark Q2_K MoE failed at L%u", l);
            return false;
        }

        const int ffn_next = 1 - cur_buf;
        if (!ds41_rocm_q8_0_gate_up_swiglu_f32(d->sh_gate, lw.ffn_gate_shexp, lw.ffn_up_shexp,
                                               d->cur_f32, n_draft, DS41_MOE_INTERMEDIATE_SIZE,
                                               DS41_HIDDEN_SIZE, DS41_SWIGLU_CLAMP, d->stream) ||
            !ds41_rocm_q8_0_matmul_f32(d->sh_out, lw.ffn_down_shexp, d->sh_gate,
                                       n_draft, DS41_HIDDEN_SIZE, DS41_MOE_INTERMEDIATE_SIZE, d->stream) ||
            !ds41_rocm_moe_reduce_add_shared_f32(d->cur_f32, d->moe_slots, d->sh_out,
                                                 n_draft, DS41_DSPARK_TOP_K, DS41_HIDDEN_SIZE, d->stream) ||
            !ds41_rocm_hc_post(d->inpL[ffn_next], d->cur_f32, d->inpL[cur_buf],
                               d->hc_post_w, d->hc_comb, n_draft, DS41_HIDDEN_SIZE, d->stream)) {
            set_err(error, error_size, "DSpark shared/hc_post failed at L%u", l);
            return false;
        }
        cur_buf = ffn_next;
    }

    /* 3. Collapse final inpL -> hc_out (for conf_proj BEFORE output_norm!), then RMSNorm + Q8_0 LM head [32768]. */
    if (!ds41_rocm_hc_pre(d->hc_out_f32, d->inpL[cur_buf], d->pre_mix_cur, n_draft, DS41_HIDDEN_SIZE, d->stream) ||
        !ds41_rocm_rmsnorm_f32(d->cur_f32, d->hc_out_f32, d->output_norm, n_draft, DS41_HIDDEN_SIZE, kDsparkRmsEps, d->stream) ||
        !ds41_rocm_q8_0_matmul_f32(d->base_logits, d->output_q8, d->cur_f32,
                                   n_draft, DS41_DSPARK_DRAFT_VOCAB, DS41_HIDDEN_SIZE, d->stream)) {
        set_err(error, error_size, "DSpark final head failed");
        return false;
    }

    /* 4. Chained Markov + Confidence Head on GPU (cur_prev_d starts at anchor_tok). */
    if (hipMemcpyAsync(d->cur_prev_d, d->noise_tids_d, sizeof(uint32_t), hipMemcpyDeviceToDevice, d->stream) != hipSuccess) {
        set_err(error, error_size, "DSpark init cur_prev_d failed");
        return false;
    }
    for (uint32_t i = 0u; i < n_draft; ++i) {
        hipLaunchKernelGGL(dspark_markov_w1_and_conf_kernel, dim3(1u), dim3(256u), 0, d->stream,
                           d->w1_prev_d, d->conf_d + i, d->markov_w1_q8, d->conf_proj_bf16,
                           d->hc_out_f32 + (size_t)i * DS41_HIDDEN_SIZE, d->cur_prev_d);
        hipLaunchKernelGGL(dspark_markov_bias_add_kernel,
                           dim3((DS41_DSPARK_DRAFT_VOCAB + 3u) / 4u), dim3(128u), 0, d->stream,
                           d->final_logits + (size_t)i * DS41_DSPARK_DRAFT_VOCAB,
                           d->base_logits  + (size_t)i * DS41_DSPARK_DRAFT_VOCAB,
                           d->markov_w2_q8, d->w1_prev_d, DS41_DSPARK_DRAFT_VOCAB);
        hipLaunchKernelGGL(dspark_argmax_d2t_kernel, dim3(1u), dim3(256u), 0, d->stream,
                           d->draft_ids_d + i, d->cur_prev_d,
                           d->final_logits + (size_t)i * DS41_DSPARK_DRAFT_VOCAB,
                           d->d2t_d, DS41_DSPARK_DRAFT_VOCAB);
    }
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(d->stream) != hipSuccess) {
        set_err(error, error_size, "DSpark Markov chain / sync failed");
        return false;
    }

    /* 5. Apply optional confidence truncation (p_min > 0) and emit draft tokens. */
    uint32_t emitted = 0u;
    for (uint32_t i = 0u; i < n_draft; ++i) {
        if (out_conf_opt) out_conf_opt[i] = d->conf_h[i];
        if (p_min > 0.0f && d->conf_h[i] < p_min) break;
        out_draft_tokens[emitted++] = d->draft_ids_h[i];
    }
    *out_n_emitted = emitted;

    if (out_draft_logits_v32k_opt && emitted > 0u) {
        if (hipMemcpy(out_draft_logits_v32k_opt, d->final_logits,
                      (size_t)emitted * DS41_DSPARK_DRAFT_VOCAB * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            set_err(error, error_size, "DSpark draft logits D2H failed");
            return false;
        }
    }

    if (out_ms_opt) *out_ms_opt = now_ms() - t0;
    return true;
}

extern "C" const uint32_t *ds41_dspark_d2t(const ds41_dspark *d)
{
    return d ? d->d2t_h : nullptr;
}

extern "C" uint32_t ds41_dspark_block_size(const ds41_dspark *d)
{
    (void)d;
    return DS41_DSPARK_BLOCK_SIZE;
}

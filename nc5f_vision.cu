#include "nc5f_vision.h"

#include "nc5f_architecture.h"
#include "nc5f_gguf.h"
extern "C" {
#include "vendor/wuffs/wuffs-image.h"
}

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kVisLayers    = 30u;
constexpr uint32_t kVisDim       = 2048u;
constexpr uint32_t kVisHeads     = 16u;
constexpr uint32_t kVisHeadDim   = 128u;
constexpr uint32_t kVisFfnDim    = 6144u;
constexpr uint32_t kVisPatch     = 14u;
constexpr uint32_t kVisMerge     = 2u;
constexpr uint32_t kVisAlign     = kVisPatch * kVisMerge; /* 28 */
constexpr uint32_t kVisLongEdge  = 1540u;
constexpr uint32_t kVisPatchIn   = 3u * kVisPatch * kVisPatch; /* 588 */
constexpr uint32_t kVisMergeIn   = kVisDim * kVisMerge * kVisMerge; /* 8192 */
constexpr uint32_t kVisProjDim   = NC5F_HIDDEN_SIZE; /* 5632 */
constexpr float    kVisEps       = 1e-5f;
constexpr float    kVisRopeTheta = 10000.0f;
constexpr float    kVisMean[3]   = { 0.48145467042922974f, 0.45782750844955444f, 0.40821072459220886f };
constexpr float    kVisStd[3]    = { 0.2686295509338379f,  0.2613025903701782f,  0.27577710151672363f };

void set_err(char *buf, size_t cap, const char *fmt, ...)
{
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

double elapsed_ms(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6;
}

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

static inline uint16_t host_f32_to_bf16_rne(float value)
{
    uint32_t bits = 0u;
    memcpy(&bits, &value, sizeof bits);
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

/* ---- GPU Kernels ---- */

__global__ void vis_rmsnorm_f32_inplace_kernel(float *x, const float *w, uint32_t dim, float eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float *r = x + static_cast<uint64_t>(row) * dim;
    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float v = r[i];
        sum += v * v;
    }
    sum = warp_sum32(sum);
    __shared__ float sm[8];
    const uint32_t lane = tid & 31u, warp = tid >> 5u;
    if (lane == 0u) sm[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0u) tot = warp_sum32(lane < 8u ? sm[lane] : 0.0f);
    __shared__ float s_inv;
    if (tid == 0u) s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    __syncthreads();
    const float inv = s_inv;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        r[i] = r[i] * inv * w[i];
    }
}

__global__ void vis_rmsnorm_f32_to_bf16_kernel(uint16_t *out, const float *x, const float *w,
                                               uint32_t dim, float eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *r = x + static_cast<uint64_t>(row) * dim;
    uint16_t *d = out + static_cast<uint64_t>(row) * dim;
    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float v = r[i];
        sum += v * v;
    }
    sum = warp_sum32(sum);
    __shared__ float sm[8];
    const uint32_t lane = tid & 31u, warp = tid >> 5u;
    if (lane == 0u) sm[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0u) tot = warp_sum32(lane < 8u ? sm[lane] : 0.0f);
    __shared__ float s_inv;
    if (tid == 0u) s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    __syncthreads();
    const float inv = s_inv;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        d[i] = f32_to_bf16_rne(r[i] * inv * w[i]);
    }
}

__global__ void vis_add_f32_bf16_kernel(float *dst, const uint16_t *src, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += bf16_to_f32(src[i]);
}

__global__ void vis_swiglu_bf16_kernel(uint16_t *out, const uint16_t *gate, const uint16_t *up, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = bf16_to_f32(gate[i]);
    const float u = bf16_to_f32(up[i]);
    const float s = g / (1.0f + expf(-g));
    out[i] = f32_to_bf16_rne(s * u);
}

__global__ void vis_gelu_bf16_inplace_kernel(uint16_t *x, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = bf16_to_f32(x[i]);
    const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    const float g = 0.5f * v * (1.0f + tanhf(c));
    x[i] = f32_to_bf16_rne(g);
}

__global__ void vis_f32_to_bf16_kernel(uint16_t *dst, const float *src, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rne(src[i]);
}

/*
 * Exact Pixtral 2D interleaved-frequency RoPE matching mtmd-graph.cpp build_rope_2d:
 *   - First half [0..63], pairs (2i, 2i+1): pos_h (= py), freq = theta^(-2*(2i)/128)
 *   - Second half [64..127], pairs (64+2i, 64+2i+1): pos_w (= px), freq = theta^(-2*(2i+1)/128)
 */
__global__ void vis_rope_2d_bf16_kernel(uint16_t *qk, uint32_t n_patches, uint32_t n_px, float theta_base)
{
    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t pair = threadIdx.x; /* 0..63 */
    if (p >= n_patches || pair >= (kVisHeadDim / 2u)) return;

    const uint32_t py = p / n_px;
    const uint32_t px = p % n_px;

    float angle = 0.0f;
    if (pair < 32u) {
        const float inv_freq = powf(theta_base, -2.0f * static_cast<float>(2u * pair) / static_cast<float>(kVisHeadDim));
        angle = static_cast<float>(py) * inv_freq;
    } else {
        const uint32_t j = pair - 32u;
        const float inv_freq = powf(theta_base, -2.0f * static_cast<float>(2u * j + 1u) / static_cast<float>(kVisHeadDim));
        angle = static_cast<float>(px) * inv_freq;
    }

    const float c = cosf(angle);
    const float s = sinf(angle);
    uint16_t *base = qk + (static_cast<uint64_t>(p) * kVisDim) + static_cast<uint64_t>(h) * kVisHeadDim;
    const float x0 = bf16_to_f32(base[2u * pair]);
    const float x1 = bf16_to_f32(base[2u * pair + 1u]);
    base[2u * pair]      = f32_to_bf16_rne(x0 * c - x1 * s);
    base[2u * pair + 1u] = f32_to_bf16_rne(x0 * s + x1 * c);
}

/*
 * Exact FP32 row-wise softmax -> BF16 probabilities:
 * x_f32[row, 0..N-1] -> p_bf16[row, 0..N-1], grid = rows, block = 256.
 */
__global__ void vis_softmax_f32_to_bf16_kernel(uint16_t    *p_bf16,
                                               const float *x_f32,
                                               uint32_t     n_cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *src = x_f32 + static_cast<uint64_t>(row) * n_cols;
    uint16_t    *dst = p_bf16 + static_cast<uint64_t>(row) * n_cols;

    float local_max = -1e30f;
    for (uint32_t j = tid; j < n_cols; j += blockDim.x) {
        const float v = src[j];
        if (v > local_max) local_max = v;
    }
    for (int d = 16; d > 0; d >>= 1) {
        const float o = __shfl_xor(local_max, d, 32);
        if (o > local_max) local_max = o;
    }
    __shared__ float sm[8];
    const uint32_t lane = tid & 31u, warp = tid >> 5u;
    if (lane == 0u) sm[warp] = local_max;
    __syncthreads();
    float gmax = -1e30f;
    if (warp == 0u) {
        float v = (lane < 8u) ? sm[lane] : -1e30f;
        for (int d = 16; d > 0; d >>= 1) {
            const float o = __shfl_xor(v, d, 32);
            if (o > v) v = o;
        }
        gmax = v;
    }
    __shared__ float s_max;
    if (tid == 0u) s_max = gmax;
    __syncthreads();
    const float m = s_max;

    float local_sum = 0.0f;
    for (uint32_t j = tid; j < n_cols; j += blockDim.x) {
        local_sum += expf(src[j] - m);
    }
    local_sum = warp_sum32(local_sum);
    if (lane == 0u) sm[warp] = local_sum;
    __syncthreads();
    float gsum = 0.0f;
    if (warp == 0u) gsum = warp_sum32(lane < 8u ? sm[lane] : 0.0f);
    __shared__ float s_inv;
    if (tid == 0u) s_inv = 1.0f / gsum;
    __syncthreads();
    const float inv = s_inv;

    for (uint32_t j = tid; j < n_cols; j += blockDim.x) {
        dst[j] = f32_to_bf16_rne(expf(src[j] - m) * inv);
    }
}

/*
 * Exact Pixtral 2x2 spatial patch merger im2col unpack:
 * For merged cell (mx, my), packs [c=0..2047][kh=0..1][kw=0..1] into [8192]
 * matching ggml_im2col (`dst[c * 4 + kh * 2 + kw] = src[(2*my+kh)*n_px + (2*mx+kw), c]`).
 */
__global__ void vis_patch_merge_pack_f32_kernel(float       *dst_merge_in,
                                                const float *src_vit_out,
                                                uint32_t     n_px,
                                                uint32_t     p_x,
                                                uint32_t     p_y)
{
    const uint32_t m_idx = blockIdx.x;
    if (m_idx >= p_x * p_y) return;
    const uint32_t my = m_idx / p_x;
    const uint32_t mx = m_idx % p_x;
    float *dst = dst_merge_in + static_cast<uint64_t>(m_idx) * kVisMergeIn;

    for (uint32_t c = threadIdx.x; c < kVisDim; c += blockDim.x) {
        const uint32_t p00 = (2u * my + 0u) * n_px + (2u * mx + 0u);
        const uint32_t p01 = (2u * my + 0u) * n_px + (2u * mx + 1u);
        const uint32_t p10 = (2u * my + 1u) * n_px + (2u * mx + 0u);
        const uint32_t p11 = (2u * my + 1u) * n_px + (2u * mx + 1u);
        dst[c * 4u + 0u] = src_vit_out[static_cast<uint64_t>(p00) * kVisDim + c];
        dst[c * 4u + 1u] = src_vit_out[static_cast<uint64_t>(p01) * kVisDim + c];
        dst[c * 4u + 2u] = src_vit_out[static_cast<uint64_t>(p10) * kVisDim + c];
        dst[c * 4u + 3u] = src_vit_out[static_cast<uint64_t>(p11) * kVisDim + c];
    }
}

struct VisBlockWeights {
    float    *ln1       = nullptr; /* [2048] F32 */
    float    *ln2       = nullptr; /* [2048] F32 */
    uint16_t *attn_q    = nullptr; /* [2048, 2048] BF16 */
    uint16_t *attn_k    = nullptr; /* [2048, 2048] BF16 */
    uint16_t *attn_v    = nullptr; /* [2048, 2048] BF16 */
    uint16_t *attn_out  = nullptr; /* [2048, 2048] BF16 */
    uint16_t *ffn_gate  = nullptr; /* [6144, 2048] BF16 */
    uint16_t *ffn_up    = nullptr; /* [6144, 2048] BF16 */
    uint16_t *ffn_down  = nullptr; /* [2048, 6144] BF16 */
};

} /* namespace */

/* Contiguous 8 KiB-aligned GPU/host slab layout for one streamed ViT block (~104.02 MiB). */
constexpr size_t kVisLnBytes     = kVisDim * sizeof(float);                  /* 8,192 B */
constexpr size_t kVisAttnBytes   = kVisDim * kVisDim * sizeof(uint16_t);     /* 8,388,608 B */
constexpr size_t kVisFfnBytes    = kVisFfnDim * kVisDim * sizeof(uint16_t);  /* 25,165,824 B */
constexpr size_t kOffLn1         = 0u;
constexpr size_t kOffLn2         = kOffLn1  + kVisLnBytes;
constexpr size_t kOffQ           = kOffLn2  + kVisLnBytes;
constexpr size_t kOffK           = kOffQ    + kVisAttnBytes;
constexpr size_t kOffV           = kOffK    + kVisAttnBytes;
constexpr size_t kOffOut         = kOffV    + kVisAttnBytes;
constexpr size_t kOffGate        = kOffOut  + kVisAttnBytes;
constexpr size_t kOffUp          = kOffGate + kVisFfnBytes;
constexpr size_t kOffDown        = kOffUp   + kVisFfnBytes;
constexpr size_t kBlkSlabBytes   = kOffDown + kVisFfnBytes;                  /* 109,068,288 B */

struct VisBlockTensors {
    const nc5f_gguf_tensor *ln1 = nullptr;
    const nc5f_gguf_tensor *ln2 = nullptr;
    const nc5f_gguf_tensor *attn_q = nullptr;
    const nc5f_gguf_tensor *attn_k = nullptr;
    const nc5f_gguf_tensor *attn_v = nullptr;
    const nc5f_gguf_tensor *attn_out = nullptr;
    const nc5f_gguf_tensor *ffn_gate = nullptr;
    const nc5f_gguf_tensor *ffn_up = nullptr;
    const nc5f_gguf_tensor *ffn_down = nullptr;
};

struct nc5f_vision {
    bool            stream_layers = false;
    bool            gm_open       = false;
    nc5f_gguf_model gm{};

    hipStream_t     stream = nullptr;
    hipblasHandle_t blas   = nullptr;

    /* Resident mode GPU weight pointers (NULL when stream_layers == true). */
    float          *patch_embd_w    = nullptr; /* [2048, 588] F32 */
    float          *pre_ln_w        = nullptr; /* [2048] F32 */
    float          *mm_input_norm_w = nullptr; /* [2048] F32 */
    float          *mm_patch_merger = nullptr; /* [2048, 8192] F32 */
    uint16_t       *mm_1_w          = nullptr; /* [H, 2048] BF16 */
    uint16_t       *mm_2_w          = nullptr; /* [H, H] BF16 */
    uint16_t        img_break_bf16[kVisProjDim]{};
    VisBlockWeights blk[kVisLayers];

    /* Streamed mode GGUF tensor descriptors (validated fail-closed at create). */
    const nc5f_gguf_tensor *t_patch_embd    = nullptr;
    const nc5f_gguf_tensor *t_pre_ln        = nullptr;
    const nc5f_gguf_tensor *t_mm_input_norm = nullptr;
    const nc5f_gguf_tensor *t_mm_merger     = nullptr;
    const nc5f_gguf_tensor *t_mm_1          = nullptr;
    const nc5f_gguf_tensor *t_mm_2          = nullptr;
    VisBlockTensors         blk_t[kVisLayers];

    /* Dynamic GPU scratch sized up to max_patches seen so far. */
    uint32_t  scratch_cap_patches = 0u;
    float    *d_patch_in  = nullptr; /* [N, 588] F32 */
    float    *d_x_f32     = nullptr; /* [N, 2048] F32 */
    uint16_t *d_norm_bf16 = nullptr; /* [N, 2048] BF16 */
    uint16_t *d_q         = nullptr; /* [N, 2048] BF16 */
    uint16_t *d_k         = nullptr; /* [N, 2048] BF16 */
    uint16_t *d_v         = nullptr; /* [N, 2048] BF16 */
    uint16_t *d_attn_out  = nullptr; /* [N, 2048] BF16 */
    uint16_t *d_gate      = nullptr; /* [N, 6144] BF16 */
    uint16_t *d_up        = nullptr; /* [N, 6144] BF16 */
    float    *d_merge_in  = nullptr; /* [N/4, 8192] F32 */
    float    *d_merge_out = nullptr; /* [N/4, 2048] F32 */
    uint16_t *d_proj_a    = nullptr; /* [N/4, H] BF16 */
    uint16_t *d_proj_b    = nullptr; /* [N/4, H] BF16 */
    float    *d_scores_f32 = nullptr;
    uint16_t *d_probs_bf16 = nullptr;
    uint32_t  attn_q_chunk = 0u;
};

static void free_scratch(nc5f_vision *v)
{
    if (!v) return;
    auto hf = [](void *p) { if (p) (void)hipFree(p); };
    hf(v->d_patch_in);  v->d_patch_in = nullptr;
    hf(v->d_x_f32);     v->d_x_f32 = nullptr;
    hf(v->d_norm_bf16); v->d_norm_bf16 = nullptr;
    hf(v->d_q);         v->d_q = nullptr;
    hf(v->d_k);         v->d_k = nullptr;
    hf(v->d_v);         v->d_v = nullptr;
    hf(v->d_attn_out);  v->d_attn_out = nullptr;
    hf(v->d_gate);      v->d_gate = nullptr;
    hf(v->d_up);        v->d_up = nullptr;
    hf(v->d_merge_in);  v->d_merge_in = nullptr;
    hf(v->d_merge_out); v->d_merge_out = nullptr;
    hf(v->d_proj_a);    v->d_proj_a = nullptr;
    hf(v->d_proj_b);    v->d_proj_b = nullptr;
    hf(v->d_scores_f32); v->d_scores_f32 = nullptr;
    hf(v->d_probs_bf16); v->d_probs_bf16 = nullptr;
    v->attn_q_chunk = 0u;
    v->scratch_cap_patches = 0u;
}

static bool ensure_scratch(nc5f_vision *v, uint32_t n_patches, char *error, size_t error_size)
{
    if (n_patches <= v->scratch_cap_patches) return true;
    free_scratch(v);
    const uint32_t m_cells = (n_patches + 3u) / 4u;
    bool ok =
        hipMalloc(&v->d_patch_in,  static_cast<size_t>(n_patches) * kVisPatchIn * sizeof(float)) == hipSuccess &&
        hipMalloc(&v->d_x_f32,     static_cast<size_t>(n_patches) * kVisDim * sizeof(float)) == hipSuccess &&
        hipMalloc(&v->d_norm_bf16, static_cast<size_t>(n_patches) * kVisDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_q,         static_cast<size_t>(n_patches) * kVisDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_k,         static_cast<size_t>(n_patches) * kVisDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_v,         static_cast<size_t>(n_patches) * kVisDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_attn_out,  static_cast<size_t>(n_patches) * kVisDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_gate,      static_cast<size_t>(n_patches) * kVisFfnDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_up,        static_cast<size_t>(n_patches) * kVisFfnDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_merge_in,  static_cast<size_t>(m_cells) * kVisMergeIn * sizeof(float)) == hipSuccess &&
        hipMalloc(&v->d_merge_out, static_cast<size_t>(m_cells) * kVisDim * sizeof(float)) == hipSuccess &&
        hipMalloc(&v->d_proj_a,    static_cast<size_t>(m_cells) * kVisProjDim * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&v->d_proj_b,    static_cast<size_t>(m_cells) * kVisProjDim * sizeof(uint16_t)) == hipSuccess;
    const uint32_t max_rows = static_cast<uint32_t>((8u * 1024u * 1024u) / (n_patches > 0u ? n_patches : 1u)); /* ~32 MiB F32 + 16 MiB BF16 */
    uint32_t q_chunk = max_rows / kVisHeads;
    if (q_chunk < 16u) q_chunk = 16u;
    if (q_chunk > n_patches) q_chunk = n_patches;
    const size_t score_elems = static_cast<size_t>(kVisHeads) * q_chunk * n_patches;
    ok = ok &&
        hipMalloc(&v->d_scores_f32, score_elems * sizeof(float)) == hipSuccess &&
        hipMalloc(&v->d_probs_bf16, score_elems * sizeof(uint16_t)) == hipSuccess;
    if (ok) v->attn_q_chunk = q_chunk;
    if (!ok) {
        free_scratch(v);
        set_err(error, error_size, "OOM allocating vision scratch for %u patches", n_patches);
        return false;
    }
    v->scratch_cap_patches = n_patches;
    return true;
}

static bool find_checked_tensor(const nc5f_gguf_model   *gm,
                                const char              *name,
                                uint32_t                 expected_type,
                                size_t                   expected_bytes,
                                const nc5f_gguf_tensor **out_t,
                                char                    *error,
                                size_t                   error_size)
{
    const nc5f_gguf_tensor *t = nc5f_gguf_find_tensor(gm, name);
    if (!t) {
        set_err(error, error_size, "mmproj missing tensor: %s", name);
        return false;
    }
    if (t->ggml_type != expected_type || t->byte_length != expected_bytes) {
        set_err(error, error_size, "mmproj tensor %s mismatch (type=%u exp %u, bytes=%llu exp %zu)",
                name, t->ggml_type, expected_type, (unsigned long long)t->byte_length, expected_bytes);
        return false;
    }
    *out_t = t;
    return true;
}

static bool read_block_to_host(const nc5f_gguf_model *gm,
                               const VisBlockTensors &bt,
                               uint8_t               *dst,
                               char                  *error,
                               size_t                 error_size)
{
    return nc5f_gguf_read_tensor(gm, bt.ln1,      dst + kOffLn1,  kVisLnBytes,   error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.ln2,      dst + kOffLn2,  kVisLnBytes,   error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.attn_q,   dst + kOffQ,    kVisAttnBytes, error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.attn_k,   dst + kOffK,    kVisAttnBytes, error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.attn_v,   dst + kOffV,    kVisAttnBytes, error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.attn_out, dst + kOffOut,  kVisAttnBytes, error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.ffn_gate, dst + kOffGate, kVisFfnBytes,  error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.ffn_up,   dst + kOffUp,   kVisFfnBytes,  error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.ffn_down, dst + kOffDown, kVisFfnBytes,  error, error_size);
}

static void bind_block_slab(VisBlockWeights &bw, uint8_t *base)
{
    bw.ln1      = reinterpret_cast<float *>(base + kOffLn1);
    bw.ln2      = reinterpret_cast<float *>(base + kOffLn2);
    bw.attn_q   = reinterpret_cast<uint16_t *>(base + kOffQ);
    bw.attn_k   = reinterpret_cast<uint16_t *>(base + kOffK);
    bw.attn_v   = reinterpret_cast<uint16_t *>(base + kOffV);
    bw.attn_out = reinterpret_cast<uint16_t *>(base + kOffOut);
    bw.ffn_gate = reinterpret_cast<uint16_t *>(base + kOffGate);
    bw.ffn_up   = reinterpret_cast<uint16_t *>(base + kOffUp);
    bw.ffn_down = reinterpret_cast<uint16_t *>(base + kOffDown);
}

static bool load_stream_gpu_tensor(const nc5f_gguf_model  *gm,
                                   const nc5f_gguf_tensor *t,
                                   void                  **out_dev,
                                   void                   *host_scratch,
                                   size_t                  scratch_cap,
                                   hipStream_t             stream,
                                   char                   *error,
                                   size_t                  error_size)
{
    const size_t bytes = static_cast<size_t>(t->byte_length);
    if (bytes > scratch_cap) {
        set_err(error, error_size, "mmproj tensor %s exceeds scratch", t->name);
        return false;
    }
    if (!nc5f_gguf_read_tensor(gm, t, host_scratch, bytes, error, error_size)) {
        return false;
    }
    void *d = nullptr;
    if (hipMalloc(&d, bytes) != hipSuccess ||
        hipMemcpyAsync(d, host_scratch, bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
        if (d) (void)hipFree(d);
        set_err(error, error_size, "GPU alloc/copy failed for mmproj %s", t->name);
        return false;
    }
    *out_dev = d;
    return true;
}

static bool load_gpu_tensor(const nc5f_gguf_model *gm,
                            const char            *name,
                            uint32_t               expected_type,
                            size_t                 expected_bytes,
                            void                 **out_dev,
                            void                  *host_scratch,
                            size_t                 scratch_cap,
                            char                  *error,
                            size_t                 error_size)
{
    const nc5f_gguf_tensor *t = nullptr;
    if (!find_checked_tensor(gm, name, expected_type, expected_bytes, &t, error, error_size)) {
        return false;
    }
    if (expected_bytes > scratch_cap) {
        set_err(error, error_size, "mmproj tensor %s exceeds scratch", name);
        return false;
    }
    if (!nc5f_gguf_read_tensor(gm, t, host_scratch, expected_bytes, error, error_size)) {
        return false;
    }
    void *d = nullptr;
    if (hipMalloc(&d, expected_bytes) != hipSuccess ||
        hipMemcpy(d, host_scratch, expected_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        if (d) (void)hipFree(d);
        set_err(error, error_size, "GPU alloc/copy failed for mmproj %s", name);
        return false;
    }
    *out_dev = d;
    return true;
}

/* Row-major C[M, N] = A[M, K] @ B[N, K]^T (BF16 I/O, FP32 accumulation). */
static bool gemm_bf16_tn(hipblasHandle_t blas,
                         uint16_t       *C,
                         const uint16_t *A,
                         const uint16_t *B,
                         uint32_t        M,
                         uint32_t        N,
                         uint32_t        K)
{
    const float alpha = 1.0f, beta = 0.0f;
    return hipblasGemmEx(blas,
                         HIPBLAS_OP_T, HIPBLAS_OP_N,
                         static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                         &alpha,
                         B, HIP_R_16BF, static_cast<int>(K),
                         A, HIP_R_16BF, static_cast<int>(K),
                         &beta,
                         C, HIP_R_16BF, static_cast<int>(N),
                         HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS;
}

/* Row-major C[M, N] = A[M, K] @ B[N, K]^T (F32). */
static bool gemm_f32_tn(hipblasHandle_t blas,
                        float          *C,
                        const float    *A,
                        const float    *B,
                        uint32_t        M,
                        uint32_t        N,
                        uint32_t        K)
{
    const float alpha = 1.0f, beta = 0.0f;
    return hipblasSgemm(blas,
                        HIPBLAS_OP_T, HIPBLAS_OP_N,
                        static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                        &alpha,
                        B, static_cast<int>(K),
                        A, static_cast<int>(K),
                        &beta,
                        C, static_cast<int>(N)) == HIPBLAS_STATUS_SUCCESS;
}

extern "C" bool nc5f_vision_create_ex(nc5f_vision **out,
                                      const char   *mmproj_gguf_path,
                                      bool          stream_layers,
                                      char         *error,
                                      size_t        error_size)
{
    if (!out || !mmproj_gguf_path) {
        set_err(error, error_size, "invalid nc5f_vision_create args");
        return false;
    }
    *out = nullptr;

    nc5f_vision *v = new (std::nothrow) nc5f_vision();
    if (!v) {
        set_err(error, error_size, "OOM allocating nc5f_vision");
        return false;
    }
    v->stream_layers = stream_layers;

    const char *paths[1] = { mmproj_gguf_path };
    if (!nc5f_gguf_open_files(&v->gm, paths, 1u, error, error_size)) {
        delete v;
        return false;
    }
    v->gm_open = true;

    /* Validate & load tiny host img_break_bf16 [H] in both modes. */
    {
        const nc5f_gguf_tensor *tb = nullptr;
        float h_break[kVisProjDim];
        if (!find_checked_tensor(&v->gm, "v.token_embd.img_break", NC5F_GGML_TYPE_F32,
                                 kVisProjDim * sizeof(float), &tb, error, error_size) ||
            !nc5f_gguf_read_tensor(&v->gm, tb, h_break, sizeof h_break, error, error_size)) {
            nc5f_vision_destroy(v);
            return false;
        }
        for (uint32_t i = 0u; i < kVisProjDim; ++i) {
            v->img_break_bf16[i] = host_f32_to_bf16_rne(h_break[i]);
        }
    }

    if (stream_layers) {
        /* Fail-closed validate all 277 tensors up front with ZERO GPU allocation! */
        bool ok =
            find_checked_tensor(&v->gm, "v.patch_embd.weight", NC5F_GGML_TYPE_F32,
                                kVisDim * kVisPatchIn * sizeof(float), &v->t_patch_embd, error, error_size) &&
            find_checked_tensor(&v->gm, "v.pre_ln.weight", NC5F_GGML_TYPE_F32,
                                kVisDim * sizeof(float), &v->t_pre_ln, error, error_size) &&
            find_checked_tensor(&v->gm, "mm.input_norm.weight", NC5F_GGML_TYPE_F32,
                                kVisDim * sizeof(float), &v->t_mm_input_norm, error, error_size) &&
            find_checked_tensor(&v->gm, "mm.patch_merger.weight", NC5F_GGML_TYPE_F32,
                                kVisDim * kVisMergeIn * sizeof(float), &v->t_mm_merger, error, error_size) &&
            find_checked_tensor(&v->gm, "mm.1.weight", NC5F_GGML_TYPE_BF16,
                                kVisProjDim * kVisDim * sizeof(uint16_t), &v->t_mm_1, error, error_size) &&
            find_checked_tensor(&v->gm, "mm.2.weight", NC5F_GGML_TYPE_BF16,
                                kVisProjDim * kVisProjDim * sizeof(uint16_t), &v->t_mm_2, error, error_size);

        for (uint32_t l = 0u; ok && l < kVisLayers; ++l) {
            char n[64];
            VisBlockTensors &bt = v->blk_t[l];
            snprintf(n, sizeof n, "v.blk.%u.ln1.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_F32, kVisLnBytes, &bt.ln1, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.ln2.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_F32, kVisLnBytes, &bt.ln2, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.attn_q.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, &bt.attn_q, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.attn_k.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, &bt.attn_k, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.attn_v.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, &bt.attn_v, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.attn_out.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, &bt.attn_out, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.ffn_gate.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisFfnBytes, &bt.ffn_gate, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.ffn_up.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisFfnBytes, &bt.ffn_up, error, error_size);
            snprintf(n, sizeof n, "v.blk.%u.ffn_down.weight", l);
            ok = ok && find_checked_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisFfnBytes, &bt.ffn_down, error, error_size);
        }
        if (!ok) {
            nc5f_vision_destroy(v);
            return false;
        }
        *out = v;
        return true;
    }

    if (hipStreamCreate(&v->stream) != hipSuccess ||
        hipblasCreate(&v->blas) != HIPBLAS_STATUS_SUCCESS ||
        hipblasSetStream(v->blas, v->stream) != HIPBLAS_STATUS_SUCCESS) {
        nc5f_vision_destroy(v);
        set_err(error, error_size, "hipStream/hipBLAS create failed for vision");
        return false;
    }

    const size_t kScratch = 80u * 1024u * 1024u;
    void *hbuf = malloc(kScratch);
    if (!hbuf) {
        nc5f_vision_destroy(v);
        set_err(error, error_size, "OOM allocating mmproj load scratch");
        return false;
    }

    bool ok =
        load_gpu_tensor(&v->gm, "v.patch_embd.weight", NC5F_GGML_TYPE_F32,
                        kVisDim * kVisPatchIn * sizeof(float), (void **)&v->patch_embd_w, hbuf, kScratch, error, error_size) &&
        load_gpu_tensor(&v->gm, "v.pre_ln.weight", NC5F_GGML_TYPE_F32,
                        kVisDim * sizeof(float), (void **)&v->pre_ln_w, hbuf, kScratch, error, error_size) &&
        load_gpu_tensor(&v->gm, "mm.input_norm.weight", NC5F_GGML_TYPE_F32,
                        kVisDim * sizeof(float), (void **)&v->mm_input_norm_w, hbuf, kScratch, error, error_size) &&
        load_gpu_tensor(&v->gm, "mm.patch_merger.weight", NC5F_GGML_TYPE_F32,
                        kVisDim * kVisMergeIn * sizeof(float), (void **)&v->mm_patch_merger, hbuf, kScratch, error, error_size) &&
        load_gpu_tensor(&v->gm, "mm.1.weight", NC5F_GGML_TYPE_BF16,
                        kVisProjDim * kVisDim * sizeof(uint16_t), (void **)&v->mm_1_w, hbuf, kScratch, error, error_size) &&
        load_gpu_tensor(&v->gm, "mm.2.weight", NC5F_GGML_TYPE_BF16,
                        kVisProjDim * kVisProjDim * sizeof(uint16_t), (void **)&v->mm_2_w, hbuf, kScratch, error, error_size);

    for (uint32_t l = 0u; ok && l < kVisLayers; ++l) {
        char n[64];
        VisBlockWeights &b = v->blk[l];
        snprintf(n, sizeof n, "v.blk.%u.ln1.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_F32, kVisLnBytes, (void **)&b.ln1, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.ln2.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_F32, kVisLnBytes, (void **)&b.ln2, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.attn_q.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, (void **)&b.attn_q, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.attn_k.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, (void **)&b.attn_k, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.attn_v.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, (void **)&b.attn_v, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.attn_out.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisAttnBytes, (void **)&b.attn_out, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.ffn_gate.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisFfnBytes, (void **)&b.ffn_gate, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.ffn_up.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisFfnBytes, (void **)&b.ffn_up, hbuf, kScratch, error, error_size);
        snprintf(n, sizeof n, "v.blk.%u.ffn_down.weight", l);
        ok = ok && load_gpu_tensor(&v->gm, n, NC5F_GGML_TYPE_BF16, kVisFfnBytes, (void **)&b.ffn_down, hbuf, kScratch, error, error_size);
    }

    free(hbuf);
    nc5f_gguf_close(&v->gm);
    v->gm_open = false;

    if (!ok) {
        nc5f_vision_destroy(v);
        return false;
    }
    *out = v;
    return true;
}

extern "C" bool nc5f_vision_create(nc5f_vision **out,
                                   const char   *mmproj_gguf_path,
                                   char         *error,
                                   size_t        error_size)
{
    return nc5f_vision_create_ex(out, mmproj_gguf_path, false, error, error_size);
}

extern "C" bool nc5f_vision_is_streamed(const nc5f_vision *v)
{
    return v ? v->stream_layers : false;
}

extern "C" void nc5f_vision_destroy(nc5f_vision *v)
{
    if (!v) return;
    free_scratch(v);
    auto hf = [](void *p) { if (p) (void)hipFree(p); };
    hf(v->patch_embd_w);
    hf(v->pre_ln_w);
    hf(v->mm_input_norm_w);
    hf(v->mm_patch_merger);
    hf(v->mm_1_w);
    hf(v->mm_2_w);
    for (uint32_t l = 0u; l < kVisLayers; ++l) {
        hf(v->blk[l].ln1);
        hf(v->blk[l].ln2);
        hf(v->blk[l].attn_q);
        hf(v->blk[l].attn_k);
        hf(v->blk[l].attn_v);
        hf(v->blk[l].attn_out);
        hf(v->blk[l].ffn_gate);
        hf(v->blk[l].ffn_up);
        hf(v->blk[l].ffn_down);
    }
    if (v->blas) (void)hipblasDestroy(v->blas);
    if (v->stream) (void)hipStreamDestroy(v->stream);
    if (v->gm_open) {
        nc5f_gguf_close(&v->gm);
        v->gm_open = false;
    }
    delete v;
}

extern "C" void nc5f_vision_output_free(nc5f_vision_output *out)
{
    if (!out) return;
    free(out->embd_bf16);
    memset(out, 0, sizeof *out);
}

/* Exact OpenCV bicubic resize + CLIP normalization matching mtmd-image.cpp. */
static void pixtral_compute_dims(int src_w, int src_h, int *out_w, int *out_h)
{
    const int longest = std::min<int>(static_cast<int>(kVisLongEdge), std::max(src_w, src_h));
    const float scale = std::min(static_cast<float>(longest) / static_cast<float>(src_w),
                                 static_cast<float>(longest) / static_cast<float>(src_h));
    auto ceil_align = [](float x) -> int {
        return std::max<int>(static_cast<int>(kVisAlign),
                             static_cast<int>(std::ceil(x / static_cast<float>(kVisAlign))) * static_cast<int>(kVisAlign));
    };
    *out_w = ceil_align(static_cast<float>(src_w) * scale);
    *out_h = ceil_align(static_cast<float>(src_h) * scale);
}

static void pixtral_preprocess_rgb(const uint8_t     *rgb,
                                   int                src_w,
                                   int                src_h,
                                   int               *out_w,
                                   int               *out_h,
                                   std::vector<float> &out_patches)
{
    int dst_w = 0, dst_h = 0;
    pixtral_compute_dims(src_w, src_h, &dst_w, &dst_h);
    *out_w = dst_w;
    *out_h = dst_h;

    std::vector<float> img_f32(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u);
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0u; i < img_f32.size(); ++i) {
            img_f32[i] = static_cast<float>(rgb[i]) / 255.0f;
        }
    } else {
        struct Filter { int idx[4]; float w[4]; };
        auto build_filters = [](int in_n, int out_n) {
            std::vector<Filter> res(out_n);
            const double sc = static_cast<double>(in_n) / static_cast<double>(out_n);
            constexpr float a = -0.75f;
            for (int i = 0; i < out_n; ++i) {
                const float pos = static_cast<float>((i + 0.5) * sc - 0.5);
                const int base = static_cast<int>(std::floor(pos));
                const float x = pos - static_cast<float>(base);
                const float y = 1.0f - x;
                Filter &f = res[i];
                for (int j = 0; j < 4; ++j) {
                    f.idx[j] = std::max(0, std::min(base + j - 1, in_n - 1));
                }
                f.w[0] = a * x * y * y;
                f.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
                f.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
                f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
            }
            return res;
        };
        const auto cols = build_filters(src_w, dst_w);
        const auto rows = build_filters(src_h, dst_h);
        size_t off = 0u;
        for (int ry = 0; ry < dst_h; ++ry) {
            const Filter &rf = rows[ry];
            for (int rx = 0; rx < dst_w; ++rx) {
                const Filter &cf = cols[rx];
                float acc[3] = { 0.0f, 0.0f, 0.0f };
                for (int j = 0; j < 4; ++j) {
                    const uint8_t *row_ptr = rgb + static_cast<size_t>(rf.idx[j]) * static_cast<size_t>(src_w) * 3u;
                    for (int i = 0; i < 4; ++i) {
                        const float wt = cf.w[i] * rf.w[j];
                        const uint8_t *px = row_ptr + static_cast<size_t>(cf.idx[i]) * 3u;
                        acc[0] += static_cast<float>(px[0]) * wt;
                        acc[1] += static_cast<float>(px[1]) * wt;
                        acc[2] += static_cast<float>(px[2]) * wt;
                    }
                }
                img_f32[off++] = acc[0] / 255.0f;
                img_f32[off++] = acc[1] / 255.0f;
                img_f32[off++] = acc[2] / 255.0f;
            }
        }
    }

    /* Normalize RGB and pack [n_patches, 3*14*14] in GGML conv2d [ic][ky][kx] order. */
    const int n_px = dst_w / static_cast<int>(kVisPatch);
    const int n_py = dst_h / static_cast<int>(kVisPatch);
    out_patches.resize(static_cast<size_t>(n_px) * static_cast<size_t>(n_py) * kVisPatchIn);
    for (int py = 0; py < n_py; ++py) {
        for (int px = 0; px < n_px; ++px) {
            float *dst = out_patches.data() + (static_cast<size_t>(py * n_px + px) * kVisPatchIn);
            for (int c = 0; c < 3; ++c) {
                const float mean = kVisMean[c];
                const float inv_std = 1.0f / kVisStd[c];
                for (int ky = 0; ky < static_cast<int>(kVisPatch); ++ky) {
                    const int iy = py * static_cast<int>(kVisPatch) + ky;
                    for (int kx = 0; kx < static_cast<int>(kVisPatch); ++kx) {
                        const int ix = px * static_cast<int>(kVisPatch) + kx;
                        const float val = img_f32[(static_cast<size_t>(iy) * static_cast<size_t>(dst_w) + static_cast<size_t>(ix)) * 3u + static_cast<size_t>(c)];
                        dst[static_cast<size_t>(c) * 196u + static_cast<size_t>(ky) * 14u + static_cast<size_t>(kx)] = (val - mean) * inv_std;
                    }
                }
            }
        }
    }
}

static bool run_vit_block(nc5f_vision           *v,
                          uint32_t               l,
                          const VisBlockWeights &b,
                          uint32_t               n_patches,
                          uint32_t               n_px,
                          char                  *error,
                          size_t                 error_size)
{
    hipStream_t s = v->stream;
    const uint64_t n_dim_elems = static_cast<uint64_t>(n_patches) * kVisDim;
    const uint64_t n_ffn_elems = static_cast<uint64_t>(n_patches) * kVisFfnDim;

    vis_rmsnorm_f32_to_bf16_kernel<<<n_patches, 256, 0, s>>>(v->d_norm_bf16, v->d_x_f32, b.ln1, kVisDim, kVisEps);
    if (!gemm_bf16_tn(v->blas, v->d_q, v->d_norm_bf16, b.attn_q, n_patches, kVisDim, kVisDim) ||
        !gemm_bf16_tn(v->blas, v->d_k, v->d_norm_bf16, b.attn_k, n_patches, kVisDim, kVisDim) ||
        !gemm_bf16_tn(v->blas, v->d_v, v->d_norm_bf16, b.attn_v, n_patches, kVisDim, kVisDim)) {
        set_err(error, error_size, "vision QKV GEMM failed L%u", l);
        return false;
    }
    vis_rope_2d_bf16_kernel<<<dim3(n_patches, kVisHeads), kVisHeadDim / 2u, 0, s>>>(v->d_q, n_patches, n_px, kVisRopeTheta);
    vis_rope_2d_bf16_kernel<<<dim3(n_patches, kVisHeads), kVisHeadDim / 2u, 0, s>>>(v->d_k, n_patches, n_px, kVisRopeTheta);
    {
        const float attn_scale = 0.08838834764831845f; /* 1 / sqrt(128) */
        const float one = 1.0f, zero = 0.0f;
        const uint32_t q_step = v->attn_q_chunk;
        for (uint32_t q0 = 0u; q0 < n_patches; q0 += q_step) {
            const uint32_t qc = ((n_patches - q0) < q_step) ? (n_patches - q0) : q_step;
            const uint16_t *q_ptr = v->d_q + static_cast<size_t>(q0) * kVisDim;
            uint16_t       *o_ptr = v->d_attn_out + static_cast<size_t>(q0) * kVisDim;
            const long long stride_s = static_cast<long long>(qc) * n_patches;
            if (hipblasGemmStridedBatchedEx(
                    v->blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    static_cast<int>(n_patches), static_cast<int>(qc), static_cast<int>(kVisHeadDim),
                    &attn_scale,
                    v->d_k, HIP_R_16BF, static_cast<int>(kVisDim), static_cast<long long>(kVisHeadDim),
                    q_ptr,  HIP_R_16BF, static_cast<int>(kVisDim), static_cast<long long>(kVisHeadDim),
                    &zero,
                    v->d_scores_f32, HIP_R_32F, static_cast<int>(n_patches), stride_s,
                    static_cast<int>(kVisHeads),
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
                set_err(error, error_size, "vision attn QK GEMM failed L%u", l);
                return false;
            }
            vis_softmax_f32_to_bf16_kernel<<<kVisHeads * qc, 256, 0, s>>>(v->d_probs_bf16, v->d_scores_f32, n_patches);
            if (hipblasGemmStridedBatchedEx(
                    v->blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    static_cast<int>(kVisHeadDim), static_cast<int>(qc), static_cast<int>(n_patches),
                    &one,
                    v->d_v,          HIP_R_16BF, static_cast<int>(kVisDim),    static_cast<long long>(kVisHeadDim),
                    v->d_probs_bf16, HIP_R_16BF, static_cast<int>(n_patches),  stride_s,
                    &zero,
                    o_ptr,           HIP_R_16BF, static_cast<int>(kVisDim),    static_cast<long long>(kVisHeadDim),
                    static_cast<int>(kVisHeads),
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
                set_err(error, error_size, "vision attn PV GEMM failed L%u", l);
                return false;
            }
        }
    }
    if (!gemm_bf16_tn(v->blas, v->d_norm_bf16, v->d_attn_out, b.attn_out, n_patches, kVisDim, kVisDim)) {
        set_err(error, error_size, "vision attn_out GEMM failed L%u", l);
        return false;
    }
    vis_add_f32_bf16_kernel<<<static_cast<uint32_t>((n_dim_elems + 255u) / 256u), 256, 0, s>>>(v->d_x_f32, v->d_norm_bf16, n_dim_elems);

    vis_rmsnorm_f32_to_bf16_kernel<<<n_patches, 256, 0, s>>>(v->d_norm_bf16, v->d_x_f32, b.ln2, kVisDim, kVisEps);
    if (!gemm_bf16_tn(v->blas, v->d_gate, v->d_norm_bf16, b.ffn_gate, n_patches, kVisFfnDim, kVisDim) ||
        !gemm_bf16_tn(v->blas, v->d_up,   v->d_norm_bf16, b.ffn_up,   n_patches, kVisFfnDim, kVisDim)) {
        set_err(error, error_size, "vision FFN gate/up GEMM failed L%u", l);
        return false;
    }
    vis_swiglu_bf16_kernel<<<static_cast<uint32_t>((n_ffn_elems + 255u) / 256u), 256, 0, s>>>(v->d_gate, v->d_gate, v->d_up, n_ffn_elems);
    if (!gemm_bf16_tn(v->blas, v->d_norm_bf16, v->d_gate, b.ffn_down, n_patches, kVisDim, kVisFfnDim)) {
        set_err(error, error_size, "vision FFN down GEMM failed L%u", l);
        return false;
    }
    vis_add_f32_bf16_kernel<<<static_cast<uint32_t>((n_dim_elems + 255u) / 256u), 256, 0, s>>>(v->d_x_f32, v->d_norm_bf16, n_dim_elems);
    return true;
}

extern "C" bool nc5f_vision_encode_rgb(nc5f_vision        *v,
                                       const uint8_t      *rgb,
                                       int                 width,
                                       int                 height,
                                       nc5f_vision_output *out,
                                       char               *error,
                                       size_t              error_size)
{
    if (!v || !rgb || width <= 0 || height <= 0 || !out) {
        set_err(error, error_size, "invalid nc5f_vision_encode_rgb args");
        return false;
    }
    memset(out, 0, sizeof *out);

    struct timespec t0, t1, t2;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int dst_w = 0, dst_h = 0;
    std::vector<float> h_patches;
    pixtral_preprocess_rgb(rgb, width, height, &dst_w, &dst_h, h_patches);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    const uint32_t n_px = static_cast<uint32_t>(dst_w) / kVisPatch;
    const uint32_t n_py = static_cast<uint32_t>(dst_h) / kVisPatch;
    const uint32_t n_patches = n_px * n_py;
    const uint32_t p_x = n_px / kVisMerge;
    const uint32_t p_y = n_py / kVisMerge;
    const uint32_t m_cells = p_x * p_y;

    if (v->stream_layers && (!v->stream || !v->blas)) {
        if ((!v->stream && hipStreamCreate(&v->stream) != hipSuccess) ||
            (!v->blas && hipblasCreate(&v->blas) != HIPBLAS_STATUS_SUCCESS) ||
            hipblasSetStream(v->blas, v->stream) != HIPBLAS_STATUS_SUCCESS) {
            set_err(error, error_size, "lazy hipStream/hipBLAS create failed for vision");
            return false;
        }
    }

    if (!ensure_scratch(v, n_patches, error, error_size)) return false;

    hipStream_t s = v->stream;
    const uint64_t proj_elems = static_cast<uint64_t>(m_cells) * kVisProjDim;
    std::vector<uint16_t> h_proj(proj_elems);

    if (!v->stream_layers) {
        if (hipMemcpyAsync(v->d_patch_in, h_patches.data(), h_patches.size() * sizeof(float),
                           hipMemcpyHostToDevice, s) != hipSuccess ||
            !gemm_f32_tn(v->blas, v->d_x_f32, v->d_patch_in, v->patch_embd_w,
                         n_patches, kVisDim, kVisPatchIn)) {
            set_err(error, error_size, "vision patch_embd failed");
            return false;
        }
        vis_rmsnorm_f32_inplace_kernel<<<n_patches, 256, 0, s>>>(v->d_x_f32, v->pre_ln_w, kVisDim, kVisEps);

        for (uint32_t l = 0u; l < kVisLayers; ++l) {
            if (!run_vit_block(v, l, v->blk[l], n_patches, n_px, error, error_size)) return false;
        }

        vis_rmsnorm_f32_inplace_kernel<<<n_patches, 256, 0, s>>>(v->d_x_f32, v->mm_input_norm_w, kVisDim, kVisEps);
        vis_patch_merge_pack_f32_kernel<<<m_cells, 256, 0, s>>>(v->d_merge_in, v->d_x_f32, n_px, p_x, p_y);
        if (!gemm_f32_tn(v->blas, v->d_merge_out, v->d_merge_in, v->mm_patch_merger,
                         m_cells, kVisDim, kVisMergeIn)) {
            set_err(error, error_size, "vision patch_merger GEMM failed");
            return false;
        }
        const uint64_t merge_elems = static_cast<uint64_t>(m_cells) * kVisDim;
        vis_f32_to_bf16_kernel<<<static_cast<uint32_t>((merge_elems + 255u) / 256u), 256, 0, s>>>(v->d_norm_bf16, v->d_merge_out, merge_elems);
        if (!gemm_bf16_tn(v->blas, v->d_proj_a, v->d_norm_bf16, v->mm_1_w, m_cells, kVisProjDim, kVisDim)) {
            set_err(error, error_size, "vision mm.1 GEMM failed");
            return false;
        }
        vis_gelu_bf16_inplace_kernel<<<static_cast<uint32_t>((proj_elems + 255u) / 256u), 256, 0, s>>>(v->d_proj_a, proj_elems);
        if (!gemm_bf16_tn(v->blas, v->d_proj_b, v->d_proj_a, v->mm_2_w, m_cells, kVisProjDim, kVisProjDim) ||
            hipGetLastError() != hipSuccess) {
            set_err(error, error_size, "vision mm.2 GEMM failed");
            return false;
        }
        if (hipMemcpyAsync(h_proj.data(), v->d_proj_b, proj_elems * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipStreamSynchronize(s) != hipSuccess) {
            set_err(error, error_size, "vision output D2H failed");
            return false;
        }
    } else {
        /* Layer-streamed BF16 path: 0 B permanent GPU weights, ~104 MiB peak weight slab,
         * CPU background thread overlaps layer l+1 pread() with GPU compute on layer l,
         * and frees all temporary GPU weights + scratch before returning. */
        uint8_t *h_blk[2] = { nullptr, nullptr };
        uint8_t *d_blk    = nullptr;
        float   *d_pe = nullptr, *d_pln = nullptr;
        float   *d_min = nullptr, *d_mrg = nullptr;
        uint16_t *d_m1 = nullptr, *d_m2 = nullptr;

        auto cleanup_stream = [&]() {
            if (d_pe)  (void)hipFree(d_pe);
            if (d_pln) (void)hipFree(d_pln);
            if (d_blk) (void)hipFree(d_blk);
            if (d_min) (void)hipFree(d_min);
            if (d_mrg) (void)hipFree(d_mrg);
            if (d_m1)  (void)hipFree(d_m1);
            if (d_m2)  (void)hipFree(d_m2);
            free(h_blk[0]);
            free(h_blk[1]);
            free_scratch(v);
        };

        h_blk[0] = static_cast<uint8_t *>(malloc(kBlkSlabBytes));
        h_blk[1] = static_cast<uint8_t *>(malloc(kBlkSlabBytes));
        if (!h_blk[0] || !h_blk[1]) {
            cleanup_stream();
            set_err(error, error_size, "OOM allocating vision host stream buffers");
            return false;
        }

        /* Phase 1: Patch embed + pre_ln (~4.6 MiB temporary GPU weights). */
        if (!load_stream_gpu_tensor(&v->gm, v->t_patch_embd, (void **)&d_pe, h_blk[0], kBlkSlabBytes, s, error, error_size) ||
            !load_stream_gpu_tensor(&v->gm, v->t_pre_ln, (void **)&d_pln, h_blk[0], kBlkSlabBytes, s, error, error_size) ||
            hipMemcpyAsync(v->d_patch_in, h_patches.data(), h_patches.size() * sizeof(float),
                           hipMemcpyHostToDevice, s) != hipSuccess ||
            !gemm_f32_tn(v->blas, v->d_x_f32, v->d_patch_in, d_pe, n_patches, kVisDim, kVisPatchIn)) {
            cleanup_stream();
            if (!error[0]) set_err(error, error_size, "streamed vision patch_embd failed");
            return false;
        }
        vis_rmsnorm_f32_inplace_kernel<<<n_patches, 256, 0, s>>>(v->d_x_f32, d_pln, kVisDim, kVisEps);
        if (hipStreamSynchronize(s) != hipSuccess) {
            cleanup_stream();
            set_err(error, error_size, "streamed vision patch_embd sync failed");
            return false;
        }
        (void)hipFree(d_pe);  d_pe  = nullptr;
        (void)hipFree(d_pln); d_pln = nullptr;

        /* Phase 2: Stream 30 ViT blocks through 1x 104 MiB GPU slab with overlapped CPU pread(). */
        if (hipMalloc(&d_blk, kBlkSlabBytes) != hipSuccess) {
            cleanup_stream();
            set_err(error, error_size, "OOM allocating 104 MiB vision GPU block slab");
            return false;
        }
        if (!read_block_to_host(&v->gm, v->blk_t[0], h_blk[0], error, error_size)) {
            cleanup_stream();
            return false;
        }
        VisBlockWeights bw{};
        bind_block_slab(bw, d_blk);

        for (uint32_t l = 0u; l < kVisLayers; ++l) {
            if (hipMemcpyAsync(d_blk, h_blk[l & 1u], kBlkSlabBytes, hipMemcpyHostToDevice, s) != hipSuccess) {
                cleanup_stream();
                set_err(error, error_size, "streamed vision H2D failed L%u", l);
                return false;
            }
            bool next_ok = true;
            char next_err[256] = {};
            std::thread prefetch_thr;
            if (l + 1u < kVisLayers) {
                prefetch_thr = std::thread([&, l]() {
                    next_ok = read_block_to_host(&v->gm, v->blk_t[l + 1u], h_blk[(l + 1u) & 1u],
                                                 next_err, sizeof next_err);
                });
            }
            const bool gpu_ok = run_vit_block(v, l, bw, n_patches, n_px, error, error_size) &&
                                (hipStreamSynchronize(s) == hipSuccess);
            if (prefetch_thr.joinable()) prefetch_thr.join();
            if (!gpu_ok) {
                cleanup_stream();
                if (!error[0]) set_err(error, error_size, "streamed vision block failed L%u", l);
                return false;
            }
            if (!next_ok) {
                cleanup_stream();
                set_err(error, error_size, "%s", next_err[0] ? next_err : "streamed vision prefetch failed");
                return false;
            }
        }
        (void)hipFree(d_blk); d_blk = nullptr;

        /* Phase 3: Patch merger + 2-layer GELU MLP projector (~94 MiB Nano / ~146 MiB Flash). */
        if (!load_stream_gpu_tensor(&v->gm, v->t_mm_input_norm, (void **)&d_min, h_blk[0], kBlkSlabBytes, s, error, error_size) ||
            !load_stream_gpu_tensor(&v->gm, v->t_mm_merger,     (void **)&d_mrg, h_blk[0], kBlkSlabBytes, s, error, error_size) ||
            !load_stream_gpu_tensor(&v->gm, v->t_mm_1,          (void **)&d_m1,  h_blk[0], kBlkSlabBytes, s, error, error_size) ||
            !load_stream_gpu_tensor(&v->gm, v->t_mm_2,          (void **)&d_m2,  h_blk[0], kBlkSlabBytes, s, error, error_size)) {
            cleanup_stream();
            return false;
        }
        vis_rmsnorm_f32_inplace_kernel<<<n_patches, 256, 0, s>>>(v->d_x_f32, d_min, kVisDim, kVisEps);
        vis_patch_merge_pack_f32_kernel<<<m_cells, 256, 0, s>>>(v->d_merge_in, v->d_x_f32, n_px, p_x, p_y);
        if (!gemm_f32_tn(v->blas, v->d_merge_out, v->d_merge_in, d_mrg, m_cells, kVisDim, kVisMergeIn)) {
            cleanup_stream();
            set_err(error, error_size, "streamed vision patch_merger GEMM failed");
            return false;
        }
        const uint64_t merge_elems = static_cast<uint64_t>(m_cells) * kVisDim;
        vis_f32_to_bf16_kernel<<<static_cast<uint32_t>((merge_elems + 255u) / 256u), 256, 0, s>>>(v->d_norm_bf16, v->d_merge_out, merge_elems);
        if (!gemm_bf16_tn(v->blas, v->d_proj_a, v->d_norm_bf16, d_m1, m_cells, kVisProjDim, kVisDim)) {
            cleanup_stream();
            set_err(error, error_size, "streamed vision mm.1 GEMM failed");
            return false;
        }
        vis_gelu_bf16_inplace_kernel<<<static_cast<uint32_t>((proj_elems + 255u) / 256u), 256, 0, s>>>(v->d_proj_a, proj_elems);
        if (!gemm_bf16_tn(v->blas, v->d_proj_b, v->d_proj_a, d_m2, m_cells, kVisProjDim, kVisProjDim) ||
            hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_proj.data(), v->d_proj_b, proj_elems * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipStreamSynchronize(s) != hipSuccess) {
            cleanup_stream();
            set_err(error, error_size, "streamed vision projector/D2H failed");
            return false;
        }
        cleanup_stream();
    }
    clock_gettime(CLOCK_MONOTONIC, &t2);

    /* Interleave [IMG_BREAK] after each row except the last (matching pixtral.cpp). */
    const uint32_t n_tokens = m_cells + (p_y > 0u ? (p_y - 1u) : 0u);
    uint16_t *embd = static_cast<uint16_t *>(malloc(static_cast<size_t>(n_tokens) * kVisProjDim * sizeof(uint16_t)));
    if (!embd) {
        set_err(error, error_size, "OOM allocating vision output embeddings");
        return false;
    }
    uint32_t wpos = 0u;
    for (uint32_t ry = 0u; ry < p_y; ++ry) {
        memcpy(embd + static_cast<size_t>(wpos) * kVisProjDim,
               h_proj.data() + static_cast<size_t>(ry) * p_x * kVisProjDim,
               static_cast<size_t>(p_x) * kVisProjDim * sizeof(uint16_t));
        wpos += p_x;
        if (ry + 1u < p_y) {
            memcpy(embd + static_cast<size_t>(wpos) * kVisProjDim,
                   v->img_break_bf16, kVisProjDim * sizeof(uint16_t));
            wpos++;
        }
    }

    out->embd_bf16 = embd;
    out->n_tokens  = n_tokens;
    out->grid_x    = p_x;
    out->grid_y    = p_y;
    out->resized_w = static_cast<uint32_t>(dst_w);
    out->resized_h = static_cast<uint32_t>(dst_h);
    out->preproc_ms = elapsed_ms(t0, t1);
    out->encode_ms  = elapsed_ms(t1, t2);
    return true;
}

extern "C" bool nc5f_vision_measure_memory(const nc5f_vision *v,
                                           const uint8_t     *img_bytes,
                                           size_t             img_len,
                                           uint32_t          *out_n_tokens,
                                           char              *error,
                                           size_t             error_size)
{
    (void)v;
    if (!img_bytes || img_len == 0u || !out_n_tokens) {
        set_err(error, error_size, "invalid nc5f_vision_measure_memory args");
        return false;
    }
    int w = 0, h = 0;
    if (!wuffs_image_info_from_memory(img_bytes, img_len, &w, &h) || w <= 0 || h <= 0) {
        set_err(error, error_size, "failed reading image header (supported: JPEG/PNG/GIF/BMP/TGA)");
        return false;
    }
    int dst_w = 0, dst_h = 0;
    pixtral_compute_dims(w, h, &dst_w, &dst_h);
    const uint32_t p_x = static_cast<uint32_t>(dst_w) / (kVisPatch * kVisMerge);
    const uint32_t p_y = static_cast<uint32_t>(dst_h) / (kVisPatch * kVisMerge);
    *out_n_tokens = p_x * p_y + (p_y > 0u ? (p_y - 1u) : 0u);
    return (*out_n_tokens > 0u);
}

extern "C" bool nc5f_vision_encode_memory(nc5f_vision        *v,
                                          const uint8_t      *img_bytes,
                                          size_t              img_len,
                                          nc5f_vision_output *out,
                                          char               *error,
                                          size_t              error_size)
{
    if (!v || !img_bytes || img_len == 0u || !out) {
        set_err(error, error_size, "invalid nc5f_vision_encode_memory args");
        return false;
    }
    int w = 0, h = 0;
    unsigned char *rgb = wuffs_image_load_rgb_from_memory(img_bytes, img_len, &w, &h);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) wuffs_image_free(rgb);
        set_err(error, error_size, "failed decoding image bytes (supported: JPEG/PNG/GIF/BMP/TGA)");
        return false;
    }
    bool ok = nc5f_vision_encode_rgb(v, rgb, w, h, out, error, error_size);
    wuffs_image_free(rgb);
    return ok;
}

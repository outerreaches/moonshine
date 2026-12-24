#include "ds41_vision.h"

#include "ds41_architecture.h"
#include "nc5f_gguf.h"
extern "C" {
#include "vendor/wuffs/wuffs-image.h"
}

#include <hip/hip_fp16.h>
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

constexpr uint32_t kVisLayers    = 32u;
constexpr uint32_t kVisDim       = 1024u;
constexpr uint32_t kVisHeads     = 16u;
constexpr uint32_t kVisHeadDim   = 64u;
constexpr uint32_t kVisQkvDim    = 3u * kVisDim; /* 3072 */
constexpr uint32_t kVisFfnDim    = 2816u;
constexpr uint32_t kVisPatch     = 14u;
constexpr uint32_t kVisMerge     = 3u;
constexpr uint32_t kVisPatchIn   = 3u * kVisPatch * kVisPatch; /* 588 */
constexpr uint32_t kVisMergeIn   = kVisDim * kVisMerge * kVisMerge; /* 9216 */
constexpr uint32_t kVisOutDim    = DS41_HIDDEN_SIZE; /* 5120 */
constexpr uint32_t kVisMaxTokens = 1024u;
constexpr uint32_t kVisMinPixels = 295936u;
constexpr uint32_t kVisAttnChunk = 512u;
constexpr float    kVisEps       = 1e-6f;
constexpr float    kVisRopeTheta = 10000.0f;

static void set_err(char *buf, size_t cap, const char *fmt, ...)
{
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double elapsed_ms(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6;
}

static inline float host_round_bf16_f32(float v)
{
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        bits = (bits & 0xFFFF0000u) | 0x00400000u;
    } else {
        const uint32_t rounding = ((bits >> 16u) & 1u) + 0x7FFFu;
        bits = (bits + rounding) & 0xFFFF0000u;
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

__device__ __forceinline__ float warp_sum32(float v)
{
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

/* ---- GPU Kernels (100% Pure IEEE-754 FP32 Accumulation) ---- */

__global__ void ds41_vis_f16_to_f32_kernel(float *dst, const __half *src, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void ds41_vis_add_bias_f32_kernel(float *dst, const float *bias, uint32_t rows, uint32_t cols)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    if (i < total) dst[i] += bias[i % cols];
}

__global__ void ds41_vis_add_residual_bias_f32_kernel(float       *dst,
                                                      const float *add,
                                                      const float *bias,
                                                      uint32_t     rows,
                                                      uint32_t     cols)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    if (i < total) dst[i] += add[i] + (bias ? bias[i % cols] : 0.0f);
}

__global__ __launch_bounds__(256)
void ds41_vis_rmsnorm_f32_kernel(float *out, const float *x, const float *w, uint32_t dim, float eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *r = x + static_cast<uint64_t>(row) * dim;
    float *d = out + static_cast<uint64_t>(row) * dim;
    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = r[i];
        sum = fmaf(v, v, sum);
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
    for (uint32_t i = tid; i < dim; i += 256u) {
        d[i] = r[i] * inv * w[i];
    }
}

/*
 * Deinterleave fused QKV [n_patches, 3072] (+ bias) into head-major [16, n_patches, 64]
 * Q, K, V and apply exact GGML_ROPE_TYPE_VISION 2D RoPE to Q and K:
 *   head_dim = 64, n_dims = 32, sections = {16, 16, 0, 0}, theta_scale = 10000^(-2/32)
 *   pair in [0..15]:  row = p / n_px, angle = row * powf(theta_scale, pair)
 *   pair in [16..31]: col = p % n_px, angle = col * powf(theta_scale, pair - 16)
 *   rotates (x[pair], x[pair + 32]).
 */
__global__ __launch_bounds__(32)
void ds41_vis_qkv_split_rope2d_kernel(float       *q_hnd,
                                      float       *k_hnd,
                                      float       *v_hnd,
                                      const float *qkv,
                                      const float *qkv_bias,
                                      uint32_t     n_patches,
                                      uint32_t     n_px,
                                      float        theta_scale)
{
    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t pair = threadIdx.x; /* 0..31 */
    if (p >= n_patches || h >= kVisHeads || pair >= 32u) return;

    const uint32_t py = p / n_px;
    const uint32_t px = p % n_px;
    const float pos = (pair < 16u) ? static_cast<float>(py) : static_cast<float>(px);
    const uint32_t freq_i = (pair < 16u) ? pair : (pair - 16u);
    const float angle = pos * powf(theta_scale, static_cast<float>(freq_i));
    const float c = cosf(angle);
    const float s = sinf(angle);

    const float *row = qkv + static_cast<uint64_t>(p) * kVisQkvDim;
    const uint32_t hb = h * kVisHeadDim;
    const uint64_t dst_off = (static_cast<uint64_t>(h) * n_patches + p) * kVisHeadDim;

    /* Q */
    {
        const uint32_t i0 = hb + pair;
        const uint32_t i1 = i0 + 32u;
        const float x0 = row[i0] + qkv_bias[i0];
        const float x1 = row[i1] + qkv_bias[i1];
        q_hnd[dst_off + pair]       = x0 * c - x1 * s;
        q_hnd[dst_off + pair + 32u] = x0 * s + x1 * c;
    }
    /* K */
    {
        const uint32_t i0 = kVisDim + hb + pair;
        const uint32_t i1 = i0 + 32u;
        const float x0 = row[i0] + qkv_bias[i0];
        const float x1 = row[i1] + qkv_bias[i1];
        k_hnd[dst_off + pair]       = x0 * c - x1 * s;
        k_hnd[dst_off + pair + 32u] = x0 * s + x1 * c;
    }
    /* V (no RoPE) */
    {
        const uint32_t i0 = 2u * kVisDim + hb + pair;
        const uint32_t i1 = i0 + 32u;
        v_hnd[dst_off + pair]       = row[i0] + qkv_bias[i0];
        v_hnd[dst_off + pair + 32u] = row[i1] + qkv_bias[i1];
    }
}

__global__ __launch_bounds__(256)
void ds41_vis_softmax_f32_inplace_kernel(float *scores, uint32_t n_cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float *r = scores + static_cast<uint64_t>(row) * n_cols;

    float lmax = -INFINITY;
    for (uint32_t j = tid; j < n_cols; j += 256u) {
        lmax = fmaxf(lmax, r[j]);
    }
    for (int d = 16; d > 0; d >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, d, 32));
    __shared__ float sm[8];
    const uint32_t lane = tid & 31u, warp = tid >> 5u;
    if (lane == 0u) sm[warp] = lmax;
    __syncthreads();
    float gmax = -INFINITY;
    if (warp == 0u) {
        float v = (lane < 8u) ? sm[lane] : -INFINITY;
        for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
        gmax = v;
    }
    __shared__ float s_max;
    if (tid == 0u) s_max = gmax;
    __syncthreads();
    const float m = s_max;

    float lsum = 0.0f;
    for (uint32_t j = tid; j < n_cols; j += 256u) {
        const float e = expf(r[j] - m);
        r[j] = e;
        lsum += e;
    }
    lsum = warp_sum32(lsum);
    if (lane == 0u) sm[warp] = lsum;
    __syncthreads();
    float gsum = 0.0f;
    if (warp == 0u) gsum = warp_sum32(lane < 8u ? sm[lane] : 0.0f);
    __shared__ float s_inv;
    if (tid == 0u) s_inv = 1.0f / gsum;
    __syncthreads();
    const float inv = s_inv;

    for (uint32_t j = tid; j < n_cols; j += 256u) {
        r[j] *= inv;
    }
}

/* Transpose head-major chunk O[16, qc, 64] -> row-major attn_out[q0..q0+qc-1, 1024]. */
__global__ void ds41_vis_merge_heads_f32_kernel(float       *dst_nd,
                                                const float *src_hqd,
                                                uint32_t     q0,
                                                uint32_t     qc)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(qc) * kVisDim;
    if (idx >= total) return;
    const uint32_t q_local = static_cast<uint32_t>(idx / kVisDim);
    const uint32_t col = static_cast<uint32_t>(idx % kVisDim);
    const uint32_t h = col / kVisHeadDim;
    const uint32_t d = col % kVisHeadDim;
    dst_nd[(static_cast<uint64_t>(q0 + q_local)) * kVisDim + col] =
        src_hqd[(static_cast<uint64_t>(h) * qc + q_local) * kVisHeadDim + d];
}

__global__ void ds41_vis_swiglu_f32_kernel(float *gate_out, const float *up, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate_out[i];
    gate_out[i] = (g / (1.0f + expf(-g))) * up[i];
}

/* Exact erf-based GELU (PyTorch F.gelu / GGML FFN_GELU_ERF). */
__global__ void ds41_vis_gelu_erf_bias_f32_kernel(float *x, const float *bias, uint32_t rows, uint32_t cols)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    if (i >= total) return;
    const float v = x[i] + bias[i % cols];
    x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

/*
 * Exact 3x3 spatial unfold (torch.nn.functional.unfold / ggml_im2col with zero padding
 * to multiple of 3):
 *   dst[my * n_llm_w + mx, c * 9 + kh * 3 + kw] =
 *       (iy < n_py && ix < n_px) ? vit_out[iy * n_px + ix, c] : 0.0f
 */
__global__ void ds41_vis_unfold_3x3_f32_kernel(float       *dst_merge_in,
                                               const float *src_vit_out,
                                               uint32_t     n_px,
                                               uint32_t     n_py,
                                               uint32_t     n_llm_w,
                                               uint32_t     n_llm_h)
{
    const uint32_t m_idx = blockIdx.x;
    if (m_idx >= n_llm_w * n_llm_h) return;
    const uint32_t my = m_idx / n_llm_w;
    const uint32_t mx = m_idx % n_llm_w;
    float *dst = dst_merge_in + static_cast<uint64_t>(m_idx) * kVisMergeIn;

    for (uint32_t c = threadIdx.x; c < kVisDim; c += blockDim.x) {
        #pragma unroll
        for (uint32_t kh = 0u; kh < 3u; ++kh) {
            const uint32_t iy = 3u * my + kh;
            #pragma unroll
            for (uint32_t kw = 0u; kw < 3u; ++kw) {
                const uint32_t ix = 3u * mx + kw;
                float v = 0.0f;
                if (iy < n_py && ix < n_px) {
                    v = src_vit_out[(static_cast<uint64_t>(iy) * n_px + ix) * kVisDim + c];
                }
                dst[c * 9u + kh * 3u + kw] = v;
            }
        }
    }
}

/* ---- Block Slab Layout (exact sizes for mmproj-1214.gguf) ---- */

constexpr size_t kLnBytes      = kVisDim * sizeof(float);                    /* 4,096 B */
constexpr size_t kQkvBiasBytes = kVisQkvDim * sizeof(float);                 /* 12,288 B */
constexpr size_t kOutBiasBytes = kVisDim * sizeof(float);                    /* 4,096 B */
constexpr size_t kQkvWBytes    = kVisQkvDim * kVisDim * sizeof(uint16_t);    /* 6,291,456 B */
constexpr size_t kOutWBytes    = kVisDim * kVisDim * sizeof(uint16_t);       /* 2,097,152 B */
constexpr size_t kFfnWBytes    = kVisFfnDim * kVisDim * sizeof(uint16_t);    /* 5,767,168 B */

constexpr size_t kOffLn1     = 0u;
constexpr size_t kOffLn2     = kOffLn1     + kLnBytes;
constexpr size_t kOffQkvBias = kOffLn2     + kLnBytes;
constexpr size_t kOffOutBias = kOffQkvBias + kQkvBiasBytes;
constexpr size_t kOffQkvW    = kOffOutBias + kOutBiasBytes;
constexpr size_t kOffOutW    = kOffQkvW    + kQkvWBytes;
constexpr size_t kOffGateW   = kOffOutW    + kOutWBytes;
constexpr size_t kOffUpW     = kOffGateW   + kFfnWBytes;
constexpr size_t kOffDownW   = kOffUpW     + kFfnWBytes;
constexpr size_t kBlkSlabBytes = kOffDownW + kFfnWBytes;                     /* 25,714,688 B (~24.5 MiB) */
constexpr size_t kBlkF16Elems  = (kQkvWBytes + kOutWBytes + 3u * kFfnWBytes) / sizeof(uint16_t);

struct VisBlockTensors {
    const nc5f_gguf_tensor *ln1 = nullptr;
    const nc5f_gguf_tensor *ln2 = nullptr;
    const nc5f_gguf_tensor *qkv_w = nullptr;
    const nc5f_gguf_tensor *qkv_b = nullptr;
    const nc5f_gguf_tensor *out_w = nullptr;
    const nc5f_gguf_tensor *out_b = nullptr;
    const nc5f_gguf_tensor *gate_w = nullptr;
    const nc5f_gguf_tensor *up_w = nullptr;
    const nc5f_gguf_tensor *down_w = nullptr;
};

struct VisBlockF32View {
    const float *ln1 = nullptr;
    const float *ln2 = nullptr;
    const float *qkv_b = nullptr;
    const float *out_b = nullptr;
    const float *qkv_w = nullptr;
    const float *out_w = nullptr;
    const float *gate_w = nullptr;
    const float *up_w = nullptr;
    const float *down_w = nullptr;
};

static bool find_checked(const nc5f_gguf_model   *gm,
                         const char              *name,
                         uint32_t                 expected_type,
                         size_t                   expected_bytes,
                         const nc5f_gguf_tensor **out_t,
                         char                    *error,
                         size_t                   error_size)
{
    const nc5f_gguf_tensor *t = nc5f_gguf_find_tensor(gm, name);
    if (!t) {
        set_err(error, error_size, "ds41 mmproj missing tensor: %s", name);
        return false;
    }
    if (t->ggml_type != expected_type || t->byte_length != expected_bytes) {
        set_err(error, error_size, "ds41 mmproj tensor %s mismatch (type=%u exp %u, bytes=%llu exp %zu)",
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
    return nc5f_gguf_read_tensor(gm, bt.ln1,    dst + kOffLn1,     kLnBytes,      error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.ln2,    dst + kOffLn2,     kLnBytes,      error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.qkv_b,  dst + kOffQkvBias, kQkvBiasBytes, error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.out_b,  dst + kOffOutBias, kOutBiasBytes, error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.qkv_w,  dst + kOffQkvW,    kQkvWBytes,    error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.out_w,  dst + kOffOutW,    kOutWBytes,    error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.gate_w, dst + kOffGateW,   kFfnWBytes,    error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.up_w,   dst + kOffUpW,     kFfnWBytes,    error, error_size) &&
           nc5f_gguf_read_tensor(gm, bt.down_w, dst + kOffDownW,   kFfnWBytes,    error, error_size);
}

/* Row-major C[M, N] = A[M, K] @ B[N, K]^T in exact IEEE-754 F32. */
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

/* Exact port of mtmd_image_preprocessor_deepseek41v::plan_grid + preprocess. */
static void ds41_plan_grid(int width, int height, int &best_w, int &best_h)
{
    constexpr int p = static_cast<int>(kVisPatch);
    constexpr int r = static_cast<int>(kVisMerge);
    constexpr int max_n_token = static_cast<int>(kVisMaxTokens);
    constexpr int min_pixels = static_cast<int>(kVisMinPixels);

    auto n_tokens = [&](int bh, int bw) -> int {
        const int n_llm_h = ((bh / p) + r - 1) / r;
        const int n_llm_w = ((bw / p) + r - 1) / r;
        return n_llm_h * (n_llm_w + 1) + 2;
    };
    auto clip_align = [](int x, int a) -> int {
        return ((x + a - 1) / a) * a;
    };

    if (min_pixels > 0 && (int64_t)width * height > 0 && (int64_t)width * height < min_pixels) {
        const double ratio = std::sqrt((double)min_pixels / ((double)width * (double)height));
        width  = static_cast<int>(width * ratio);
        height = static_cast<int>(height * ratio);
    }
    best_w = clip_align(width, p);
    best_h = clip_align(height, p);
    if (n_tokens(best_h, best_w) > max_n_token) {
        const double ratio   = (double)height / (double)width;
        const double max_w_f = std::sqrt((double)(max_n_token - 2) / ratio + 0.25) - 0.5;
        const double max_h_f = max_w_f * ratio;
        const int cell = p * r;
        if (max_w_f < 1.0) {
            best_h = ((max_n_token - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = (max_n_token - 3) * cell;
        } else {
            const double beta = std::min(std::floor(max_w_f) * cell / width,
                                         std::floor(max_h_f) * cell / height);
            best_h = static_cast<int>(std::floor(height * beta / p)) * p;
            best_w = static_cast<int>(std::floor(width  * beta / p)) * p;
        }
    }
}

static void ds41_bicubic_resize_u8(const uint8_t *src, int src_w, int src_h,
                                   uint8_t *dst, int dst_w, int dst_h)
{
    if (src_w == dst_w && src_h == dst_h) {
        memcpy(dst, src, static_cast<size_t>(src_w) * src_h * 3u);
        return;
    }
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
                const uint8_t *rp = src + static_cast<size_t>(rf.idx[j]) * src_w * 3u;
                for (int i = 0; i < 4; ++i) {
                    const float wt = cf.w[i] * rf.w[j];
                    const uint8_t *px = rp + static_cast<size_t>(cf.idx[i]) * 3u;
                    acc[0] += static_cast<float>(px[0]) * wt;
                    acc[1] += static_cast<float>(px[1]) * wt;
                    acc[2] += static_cast<float>(px[2]) * wt;
                }
            }
            for (int c = 0; c < 3; ++c) {
                int v = static_cast<int>(std::lround(acc[c]));
                if (v < 0) v = 0;
                if (v > 255) v = 255;
                dst[off++] = static_cast<uint8_t>(v);
            }
        }
    }
}

static void ds41_preprocess_rgb(const uint8_t      *rgb,
                                int                 src_w,
                                int                 src_h,
                                int                *out_w,
                                int                *out_h,
                                std::vector<float> &out_patches)
{
    int best_w = 0, best_h = 0;
    ds41_plan_grid(src_w, src_h, best_w, best_h);
    *out_w = best_w;
    *out_h = best_h;

    auto round_half_even = [](double x) { return static_cast<int>(std::nearbyint(x)); };
    int new_w = best_w;
    int new_h = best_h;
    const double im_ratio   = static_cast<double>(src_w) / static_cast<double>(src_h);
    const double dest_ratio = static_cast<double>(best_w) / static_cast<double>(best_h);
    if (im_ratio != dest_ratio) {
        if (im_ratio > dest_ratio) {
            new_h = std::max(1, round_half_even(static_cast<double>(src_h) / src_w * best_w));
        } else {
            new_w = std::max(1, round_half_even(static_cast<double>(src_w) / src_h * best_h));
        }
    }

    std::vector<uint8_t> resized(static_cast<size_t>(new_w) * new_h * 3u);
    ds41_bicubic_resize_u8(rgb, src_w, src_h, resized.data(), new_w, new_h);

    std::vector<uint8_t> padded;
    const uint8_t *img_u8 = nullptr;
    if (new_w == best_w && new_h == best_h) {
        img_u8 = resized.data();
    } else {
        padded.assign(static_cast<size_t>(best_w) * best_h * 3u, 127u);
        const int off_x = round_half_even((best_w - new_w) * 0.5);
        const int off_y = round_half_even((best_h - new_h) * 0.5);
        for (int y = 0; y < new_h; ++y) {
            const int dy = off_y + y;
            if (dy < 0 || dy >= best_h) continue;
            const int sx0 = (off_x < 0) ? -off_x : 0;
            const int dx0 = (off_x < 0) ? 0 : off_x;
            const int copy_w = std::min(new_w - sx0, best_w - dx0);
            if (copy_w > 0) {
                memcpy(padded.data() + (static_cast<size_t>(dy) * best_w + dx0) * 3u,
                       resized.data() + (static_cast<size_t>(y) * new_w + sx0) * 3u,
                       static_cast<size_t>(copy_w) * 3u);
            }
        }
        img_u8 = padded.data();
    }

    /* Normalize (mean=std=0.5 -> (x/255 - 0.5)/0.5), round to BF16 RNE, pack [n_patches, 3*14*14]. */
    const int n_px = best_w / static_cast<int>(kVisPatch);
    const int n_py = best_h / static_cast<int>(kVisPatch);
    out_patches.resize(static_cast<size_t>(n_px) * n_py * kVisPatchIn);
    for (int py = 0; py < n_py; ++py) {
        for (int px = 0; px < n_px; ++px) {
            float *dst = out_patches.data() + static_cast<size_t>(py * n_px + px) * kVisPatchIn;
            for (int c = 0; c < 3; ++c) {
                for (int ky = 0; ky < static_cast<int>(kVisPatch); ++ky) {
                    const int iy = py * static_cast<int>(kVisPatch) + ky;
                    for (int kx = 0; kx < static_cast<int>(kVisPatch); ++kx) {
                        const int ix = px * static_cast<int>(kVisPatch) + kx;
                        const uint8_t u = img_u8[(static_cast<size_t>(iy) * best_w + ix) * 3u + c];
                        const float norm = (static_cast<float>(u) / 255.0f - 0.5f) / 0.5f;
                        dst[static_cast<size_t>(c) * 196u + static_cast<size_t>(ky) * 14u + kx] =
                            host_round_bf16_f32(norm);
                    }
                }
            }
        }
    }
}

} /* anonymous namespace */

struct ds41_vision {
    bool            stream_layers = true;
    bool            gm_open       = false;
    nc5f_gguf_model gm{};

    hipStream_t     stream = nullptr;
    hipblasHandle_t blas   = nullptr;

    /* Tiny host sentinel embeddings [5120] F32 (60 KiB total on host). */
    float           img_start_f32[kVisOutDim]{};
    float           img_end_f32[kVisOutDim]{};
    float           img_newline_f32[kVisOutDim]{};

    /* Validated GGUF tensor descriptors (0 B permanent GPU VRAM in stream mode). */
    const nc5f_gguf_tensor *t_patch_w = nullptr;
    const nc5f_gguf_tensor *t_patch_b = nullptr;
    const nc5f_gguf_tensor *t_post_ln = nullptr;
    const nc5f_gguf_tensor *t_mm1_w   = nullptr;
    const nc5f_gguf_tensor *t_mm1_b   = nullptr;
    const nc5f_gguf_tensor *t_mm2_w   = nullptr;
    const nc5f_gguf_tensor *t_mm2_b   = nullptr;
    VisBlockTensors         blk_t[kVisLayers];

    /* Optional resident GPU block slabs (only populated when stream_layers == false). */
    uint8_t *res_blk_slab[kVisLayers]{};
};

static bool run_vit_block_f32(hipStream_t            s,
                              hipblasHandle_t        blas,
                              uint32_t               l,
                              const VisBlockF32View &bw,
                              float                 *d_x,
                              float                 *d_norm,
                              float                 *d_qkv,
                              float                 *d_q,
                              float                 *d_k,
                              float                 *d_v,
                              float                 *d_scores,
                              float                 *d_o_hqd,
                              float                 *d_attn_out,
                              float                 *d_gate,
                              float                 *d_up,
                              uint32_t               n_patches,
                              uint32_t               n_px,
                              char                  *error,
                              size_t                 error_size)
{
    const uint64_t n_dim_elems = static_cast<uint64_t>(n_patches) * kVisDim;
    const uint64_t n_ffn_elems = static_cast<uint64_t>(n_patches) * kVisFfnDim;
    const float theta_scale = powf(kVisRopeTheta, -2.0f / static_cast<float>(kVisHeadDim / 2u));

    /* 1. LN1 -> QKV -> Split + 2D Vision RoPE */
    ds41_vis_rmsnorm_f32_kernel<<<n_patches, 256, 0, s>>>(d_norm, d_x, bw.ln1, kVisDim, kVisEps);
    if (!gemm_f32_tn(blas, d_qkv, d_norm, bw.qkv_w, n_patches, kVisQkvDim, kVisDim)) {
        set_err(error, error_size, "ds41 vision QKV SGEMM failed L%u", l);
        return false;
    }
    ds41_vis_qkv_split_rope2d_kernel<<<dim3(n_patches, kVisHeads), 32, 0, s>>>(
        d_q, d_k, d_v, d_qkv, bw.qkv_b, n_patches, n_px, theta_scale);

    /* 2. Exact FP32 512-query-blocked bidirectional self-attention */
    {
        const float attn_scale = 0.125f; /* 1 / sqrt(64) */
        const float one = 1.0f, zero = 0.0f;
        const long long stride_kv = static_cast<long long>(n_patches) * kVisHeadDim;
        for (uint32_t q0 = 0u; q0 < n_patches; q0 += kVisAttnChunk) {
            const uint32_t qc = ((n_patches - q0) < kVisAttnChunk) ? (n_patches - q0) : kVisAttnChunk;
            const float *q_ptr = d_q + static_cast<size_t>(q0) * kVisHeadDim;
            const long long stride_s = static_cast<long long>(qc) * n_patches;
            const long long stride_o = static_cast<long long>(qc) * kVisHeadDim;

            if (hipblasSgemmStridedBatched(
                    blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    static_cast<int>(n_patches), static_cast<int>(qc), static_cast<int>(kVisHeadDim),
                    &attn_scale,
                    d_k, static_cast<int>(kVisHeadDim), stride_kv,
                    q_ptr, static_cast<int>(kVisHeadDim), stride_kv,
                    &zero,
                    d_scores, static_cast<int>(n_patches), stride_s,
                    static_cast<int>(kVisHeads)) != HIPBLAS_STATUS_SUCCESS) {
                set_err(error, error_size, "ds41 vision attn QK SGEMM failed L%u", l);
                return false;
            }
            ds41_vis_softmax_f32_inplace_kernel<<<kVisHeads * qc, 256, 0, s>>>(d_scores, n_patches);
            if (hipblasSgemmStridedBatched(
                    blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    static_cast<int>(kVisHeadDim), static_cast<int>(qc), static_cast<int>(n_patches),
                    &one,
                    d_v, static_cast<int>(kVisHeadDim), stride_kv,
                    d_scores, static_cast<int>(n_patches), stride_s,
                    &zero,
                    d_o_hqd, static_cast<int>(kVisHeadDim), stride_o,
                    static_cast<int>(kVisHeads)) != HIPBLAS_STATUS_SUCCESS) {
                set_err(error, error_size, "ds41 vision attn PV SGEMM failed L%u", l);
                return false;
            }
            const uint64_t m_elems = static_cast<uint64_t>(qc) * kVisDim;
            ds41_vis_merge_heads_f32_kernel<<<static_cast<uint32_t>((m_elems + 255u) / 256u), 256, 0, s>>>(
                d_attn_out, d_o_hqd, q0, qc);
        }
    }

    /* 3. attn_out + bias + residual */
    if (!gemm_f32_tn(blas, d_norm, d_attn_out, bw.out_w, n_patches, kVisDim, kVisDim)) {
        set_err(error, error_size, "ds41 vision attn_out SGEMM failed L%u", l);
        return false;
    }
    ds41_vis_add_residual_bias_f32_kernel<<<static_cast<uint32_t>((n_dim_elems + 255u) / 256u), 256, 0, s>>>(
        d_x, d_norm, bw.out_b, n_patches, kVisDim);

    /* 4. LN2 -> SwiGLU FFN -> residual */
    ds41_vis_rmsnorm_f32_kernel<<<n_patches, 256, 0, s>>>(d_norm, d_x, bw.ln2, kVisDim, kVisEps);
    if (!gemm_f32_tn(blas, d_gate, d_norm, bw.gate_w, n_patches, kVisFfnDim, kVisDim) ||
        !gemm_f32_tn(blas, d_up,   d_norm, bw.up_w,   n_patches, kVisFfnDim, kVisDim)) {
        set_err(error, error_size, "ds41 vision FFN gate/up SGEMM failed L%u", l);
        return false;
    }
    ds41_vis_swiglu_f32_kernel<<<static_cast<uint32_t>((n_ffn_elems + 255u) / 256u), 256, 0, s>>>(
        d_gate, d_up, n_ffn_elems);
    if (!gemm_f32_tn(blas, d_norm, d_gate, bw.down_w, n_patches, kVisDim, kVisFfnDim)) {
        set_err(error, error_size, "ds41 vision FFN down SGEMM failed L%u", l);
        return false;
    }
    ds41_vis_add_residual_bias_f32_kernel<<<static_cast<uint32_t>((n_dim_elems + 255u) / 256u), 256, 0, s>>>(
        d_x, d_norm, nullptr, n_patches, kVisDim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ds41_vision_create(ds41_vision **out,
                                   const char   *mmproj_gguf_path,
                                   bool          stream_layers,
                                   char         *error,
                                   size_t        error_size)
{
    if (!out || !mmproj_gguf_path) {
        set_err(error, error_size, "invalid ds41_vision_create args");
        return false;
    }
    *out = nullptr;

    ds41_vision *v = new (std::nothrow) ds41_vision();
    if (!v) {
        set_err(error, error_size, "OOM allocating ds41_vision");
        return false;
    }
    v->stream_layers = stream_layers;

    const char *paths[1] = { mmproj_gguf_path };
    if (!nc5f_gguf_open_files(&v->gm, paths, 1u, error, error_size)) {
        delete v;
        return false;
    }
    v->gm_open = true;

    /* Fail-closed validate all 298 required tensors + load 3 host sentinels (60 KiB). */
    const nc5f_gguf_tensor *t_start = nullptr, *t_end = nullptr, *t_nl = nullptr;
    bool ok =
        find_checked(&v->gm, "v.token_embd.img_start", NC5F_GGML_TYPE_F32, kVisOutDim * sizeof(float), &t_start, error, error_size) &&
        find_checked(&v->gm, "v.token_embd.img_end",   NC5F_GGML_TYPE_F32, kVisOutDim * sizeof(float), &t_end,   error, error_size) &&
        find_checked(&v->gm, "v.image_newline",        NC5F_GGML_TYPE_F32, kVisOutDim * sizeof(float), &t_nl,    error, error_size) &&
        nc5f_gguf_read_tensor(&v->gm, t_start, v->img_start_f32,   sizeof(v->img_start_f32),   error, error_size) &&
        nc5f_gguf_read_tensor(&v->gm, t_end,   v->img_end_f32,     sizeof(v->img_end_f32),     error, error_size) &&
        nc5f_gguf_read_tensor(&v->gm, t_nl,    v->img_newline_f32, sizeof(v->img_newline_f32), error, error_size) &&
        find_checked(&v->gm, "v.patch_embd.weight", NC5F_GGML_TYPE_F16, kVisDim * kVisPatchIn * sizeof(uint16_t), &v->t_patch_w, error, error_size) &&
        find_checked(&v->gm, "v.patch_embd.bias",   NC5F_GGML_TYPE_F32, kVisDim * sizeof(float),                  &v->t_patch_b, error, error_size) &&
        find_checked(&v->gm, "v.post_ln.weight",    NC5F_GGML_TYPE_F32, kVisDim * sizeof(float),                  &v->t_post_ln, error, error_size) &&
        find_checked(&v->gm, "mm.1.weight",         NC5F_GGML_TYPE_F16, kVisOutDim * kVisMergeIn * sizeof(uint16_t), &v->t_mm1_w, error, error_size) &&
        find_checked(&v->gm, "mm.1.bias",           NC5F_GGML_TYPE_F32, kVisOutDim * sizeof(float),                  &v->t_mm1_b, error, error_size) &&
        find_checked(&v->gm, "mm.2.weight",         NC5F_GGML_TYPE_F16, kVisOutDim * kVisOutDim * sizeof(uint16_t),  &v->t_mm2_w, error, error_size) &&
        find_checked(&v->gm, "mm.2.bias",           NC5F_GGML_TYPE_F32, kVisOutDim * sizeof(float),                  &v->t_mm2_b, error, error_size);

    for (uint32_t l = 0u; ok && l < kVisLayers; ++l) {
        char n[64];
        VisBlockTensors &bt = v->blk_t[l];
        snprintf(n, sizeof(n), "v.blk.%u.ln1.weight", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F32, kLnBytes, &bt.ln1, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.ln2.weight", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F32, kLnBytes, &bt.ln2, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.attn_qkv.weight", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F16, kQkvWBytes, &bt.qkv_w, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.attn_qkv.bias", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F32, kQkvBiasBytes, &bt.qkv_b, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.attn_out.weight", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F16, kOutWBytes, &bt.out_w, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.attn_out.bias", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F32, kOutBiasBytes, &bt.out_b, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.ffn_gate.weight", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F16, kFfnWBytes, &bt.gate_w, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.ffn_up.weight", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F16, kFfnWBytes, &bt.up_w, error, error_size);
        snprintf(n, sizeof(n), "v.blk.%u.ffn_down.weight", l);
        ok = ok && find_checked(&v->gm, n, NC5F_GGML_TYPE_F16, kFfnWBytes, &bt.down_w, error, error_size);
    }

    if (!ok) {
        ds41_vision_destroy(v);
        return false;
    }

    if (!stream_layers) {
        /* Optional resident F16 slab preload (~785 MiB GPU). */
        uint8_t *h_tmp = static_cast<uint8_t *>(malloc(kBlkSlabBytes));
        if (!h_tmp) {
            ds41_vision_destroy(v);
            set_err(error, error_size, "OOM allocating resident vision load buffer");
            return false;
        }
        for (uint32_t l = 0u; l < kVisLayers; ++l) {
            if (!read_block_to_host(&v->gm, v->blk_t[l], h_tmp, error, error_size) ||
                hipMalloc(&v->res_blk_slab[l], kBlkSlabBytes) != hipSuccess ||
                hipMemcpy(v->res_blk_slab[l], h_tmp, kBlkSlabBytes, hipMemcpyHostToDevice) != hipSuccess) {
                free(h_tmp);
                ds41_vision_destroy(v);
                if (!error[0]) set_err(error, error_size, "resident vision slab upload failed L%u", l);
                return false;
            }
        }
        free(h_tmp);
    }

    *out = v;
    return true;
}

extern "C" bool ds41_vision_is_streamed(const ds41_vision *v)
{
    return v ? v->stream_layers : false;
}

extern "C" void ds41_vision_destroy(ds41_vision *v)
{
    if (!v) return;
    for (uint32_t l = 0u; l < kVisLayers; ++l) {
        if (v->res_blk_slab[l]) (void)hipFree(v->res_blk_slab[l]);
    }
    if (v->blas) (void)hipblasDestroy(v->blas);
    if (v->stream) (void)hipStreamDestroy(v->stream);
    if (v->gm_open) {
        nc5f_gguf_close(&v->gm);
        v->gm_open = false;
    }
    delete v;
}

extern "C" void ds41_vision_output_free(ds41_vision_output *out)
{
    if (!out) return;
    free(out->embd_f32);
    memset(out, 0, sizeof(*out));
}

extern "C" bool ds41_vision_encode_rgb(ds41_vision        *v,
                                       const uint8_t      *rgb,
                                       int                 width,
                                       int                 height,
                                       ds41_vision_output *out,
                                       char               *error,
                                       size_t              error_size)
{
    if (!v || !rgb || width <= 0 || height <= 0 || !out) {
        set_err(error, error_size, "invalid ds41_vision_encode_rgb args");
        return false;
    }
    memset(out, 0, sizeof(*out));

    struct timespec t0, t1, t2;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int dst_w = 0, dst_h = 0;
    std::vector<float> h_patches;
    ds41_preprocess_rgb(rgb, width, height, &dst_w, &dst_h, h_patches);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    const uint32_t n_px = static_cast<uint32_t>(dst_w) / kVisPatch;
    const uint32_t n_py = static_cast<uint32_t>(dst_h) / kVisPatch;
    const uint32_t n_patches = n_px * n_py;
    const uint32_t n_llm_w = (n_px + kVisMerge - 1u) / kVisMerge;
    const uint32_t n_llm_h = (n_py + kVisMerge - 1u) / kVisMerge;
    const uint32_t m_cells = n_llm_w * n_llm_h;
    const uint32_t q_chunk = (n_patches < kVisAttnChunk) ? n_patches : kVisAttnChunk;

    if (!v->stream || !v->blas) {
        if ((!v->stream && hipStreamCreate(&v->stream) != hipSuccess) ||
            (!v->blas && hipblasCreate(&v->blas) != HIPBLAS_STATUS_SUCCESS) ||
            hipblasSetStream(v->blas, v->stream) != HIPBLAS_STATUS_SUCCESS) {
            set_err(error, error_size, "hipStream/hipBLAS create failed for ds41 vision");
            return false;
        }
    }
    hipStream_t s = v->stream;

    /* Allocate temporary activation + single-block weight buffers (ALL freed before return -> 0 B idle VRAM!). */
    float   *d_patch_in = nullptr;
    float   *d_x = nullptr, *d_norm = nullptr, *d_qkv = nullptr;
    float   *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float   *d_scores = nullptr, *d_o_hqd = nullptr, *d_attn_out = nullptr;
    float   *d_gate = nullptr, *d_up = nullptr;
    float   *d_merge_in = nullptr, *d_proj_a = nullptr, *d_proj_b = nullptr;
    uint8_t *d_blk_slab = nullptr;
    float   *d_blk_f32 = nullptr;
    uint16_t *d_tmp_f16 = nullptr;
    float   *d_tmp_f32 = nullptr, *d_tmp_b = nullptr;
    uint8_t *h_blk[2] = { nullptr, nullptr };

    auto cleanup = [&]() {
        auto hf = [](void *p) { if (p) (void)hipFree(p); };
        hf(d_patch_in); hf(d_x); hf(d_norm); hf(d_qkv);
        hf(d_q); hf(d_k); hf(d_v);
        hf(d_scores); hf(d_o_hqd); hf(d_attn_out);
        hf(d_gate); hf(d_up);
        hf(d_merge_in); hf(d_proj_a); hf(d_proj_b);
        hf(d_blk_slab); hf(d_blk_f32);
        hf(d_tmp_f16); hf(d_tmp_f32); hf(d_tmp_b);
        free(h_blk[0]); free(h_blk[1]);
    };

    bool ok =
        hipMalloc(&d_patch_in, static_cast<size_t>(n_patches) * kVisPatchIn * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_x,        static_cast<size_t>(n_patches) * kVisDim     * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_norm,     static_cast<size_t>(n_patches) * kVisDim     * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_qkv,      static_cast<size_t>(n_patches) * kVisQkvDim  * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_q,        static_cast<size_t>(n_patches) * kVisDim     * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_k,        static_cast<size_t>(n_patches) * kVisDim     * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_v,        static_cast<size_t>(n_patches) * kVisDim     * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_scores,   static_cast<size_t>(kVisHeads) * q_chunk * n_patches * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_o_hqd,    static_cast<size_t>(kVisHeads) * q_chunk * kVisHeadDim * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_attn_out, static_cast<size_t>(n_patches) * kVisDim     * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_gate,     static_cast<size_t>(n_patches) * kVisFfnDim  * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_up,       static_cast<size_t>(n_patches) * kVisFfnDim  * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_blk_f32,  kBlkF16Elems * sizeof(float)) == hipSuccess;

    if (v->stream_layers) {
        ok = ok && hipMalloc(&d_blk_slab, kBlkSlabBytes) == hipSuccess;
        h_blk[0] = static_cast<uint8_t *>(malloc(kBlkSlabBytes));
        h_blk[1] = static_cast<uint8_t *>(malloc(kBlkSlabBytes));
        ok = ok && (h_blk[0] != nullptr && h_blk[1] != nullptr);
    }

    if (!ok) {
        cleanup();
        set_err(error, error_size, "OOM allocating ds41 vision GPU scratch for %u patches", n_patches);
        return false;
    }

    /* Phase 1: Patch embedding (v.patch_embd.weight F16 -> F32 + bias). */
    {
        const size_t pe_elems = static_cast<size_t>(kVisDim) * kVisPatchIn;
        std::vector<uint16_t> h_pe(pe_elems);
        std::vector<float>    h_pb(kVisDim);
        if (!nc5f_gguf_read_tensor(&v->gm, v->t_patch_w, h_pe.data(), pe_elems * sizeof(uint16_t), error, error_size) ||
            !nc5f_gguf_read_tensor(&v->gm, v->t_patch_b, h_pb.data(), kVisDim * sizeof(float), error, error_size) ||
            hipMalloc(&d_tmp_f16, pe_elems * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&d_tmp_f32, pe_elems * sizeof(float))    != hipSuccess ||
            hipMalloc(&d_tmp_b,   kVisDim * sizeof(float))     != hipSuccess ||
            hipMemcpyAsync(d_patch_in, h_patches.data(), h_patches.size() * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(d_tmp_f16, h_pe.data(), pe_elems * sizeof(uint16_t), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(d_tmp_b,   h_pb.data(), kVisDim * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess) {
            cleanup();
            if (!error[0]) set_err(error, error_size, "ds41 vision patch_embd upload failed");
            return false;
        }
        ds41_vis_f16_to_f32_kernel<<<static_cast<uint32_t>((pe_elems + 255u) / 256u), 256, 0, s>>>(
            d_tmp_f32, reinterpret_cast<const __half *>(d_tmp_f16), pe_elems);
        if (!gemm_f32_tn(v->blas, d_x, d_patch_in, d_tmp_f32, n_patches, kVisDim, kVisPatchIn)) {
            cleanup();
            set_err(error, error_size, "ds41 vision patch_embd SGEMM failed");
            return false;
        }
        const uint64_t x_elems = static_cast<uint64_t>(n_patches) * kVisDim;
        ds41_vis_add_bias_f32_kernel<<<static_cast<uint32_t>((x_elems + 255u) / 256u), 256, 0, s>>>(
            d_x, d_tmp_b, n_patches, kVisDim);
        if (hipStreamSynchronize(s) != hipSuccess) {
            cleanup();
            set_err(error, error_size, "ds41 vision patch_embd sync failed");
            return false;
        }
        (void)hipFree(d_patch_in); d_patch_in = nullptr;
        (void)hipFree(d_tmp_f16);  d_tmp_f16  = nullptr;
        (void)hipFree(d_tmp_f32);  d_tmp_f32  = nullptr;
        (void)hipFree(d_tmp_b);    d_tmp_b    = nullptr;
    }

    /* Phase 2: 32 ViT blocks (streamed 24.5 MiB F16 slab with overlapped CPU pread -> exact F32 compute). */
    if (v->stream_layers) {
        if (!read_block_to_host(&v->gm, v->blk_t[0], h_blk[0], error, error_size)) {
            cleanup();
            return false;
        }
    }

    for (uint32_t l = 0u; l < kVisLayers; ++l) {
        const uint8_t *slab_d = nullptr;
        bool next_ok = true;
        char next_err[256] = {};
        std::thread prefetch_thr;

        if (v->stream_layers) {
            if (hipMemcpyAsync(d_blk_slab, h_blk[l & 1u], kBlkSlabBytes, hipMemcpyHostToDevice, s) != hipSuccess) {
                cleanup();
                set_err(error, error_size, "ds41 vision H2D failed L%u", l);
                return false;
            }
            slab_d = d_blk_slab;
            if (l + 1u < kVisLayers) {
                prefetch_thr = std::thread([&, l]() {
                    next_ok = read_block_to_host(&v->gm, v->blk_t[l + 1u], h_blk[(l + 1u) & 1u],
                                                 next_err, sizeof(next_err));
                });
            }
        } else {
            slab_d = v->res_blk_slab[l];
        }

        /* Convert this block's F16 weight matrices -> contiguous F32 view for exact FP32 SGEMM. */
        ds41_vis_f16_to_f32_kernel<<<static_cast<uint32_t>((kBlkF16Elems + 255u) / 256u), 256, 0, s>>>(
            d_blk_f32, reinterpret_cast<const __half *>(slab_d + kOffQkvW), kBlkF16Elems);

        VisBlockF32View bw{};
        bw.ln1    = reinterpret_cast<const float *>(slab_d + kOffLn1);
        bw.ln2    = reinterpret_cast<const float *>(slab_d + kOffLn2);
        bw.qkv_b  = reinterpret_cast<const float *>(slab_d + kOffQkvBias);
        bw.out_b  = reinterpret_cast<const float *>(slab_d + kOffOutBias);
        bw.qkv_w  = d_blk_f32;
        bw.out_w  = bw.qkv_w  + (kQkvWBytes / sizeof(uint16_t));
        bw.gate_w = bw.out_w  + (kOutWBytes / sizeof(uint16_t));
        bw.up_w   = bw.gate_w + (kFfnWBytes / sizeof(uint16_t));
        bw.down_w = bw.up_w   + (kFfnWBytes / sizeof(uint16_t));

        const bool gpu_ok = run_vit_block_f32(s, v->blas, l, bw,
                                              d_x, d_norm, d_qkv, d_q, d_k, d_v,
                                              d_scores, d_o_hqd, d_attn_out, d_gate, d_up,
                                              n_patches, n_px, error, error_size) &&
                            (!v->stream_layers || hipStreamSynchronize(s) == hipSuccess);
        if (prefetch_thr.joinable()) prefetch_thr.join();
        if (!gpu_ok) {
            cleanup();
            if (!error[0]) set_err(error, error_size, "ds41 vision block failed L%u", l);
            return false;
        }
        if (!next_ok) {
            cleanup();
            set_err(error, error_size, "%s", next_err[0] ? next_err : "ds41 vision prefetch failed");
            return false;
        }
    }

    /* Release ViT block scratch BEFORE allocating aligner (keeps peak temporary VRAM tiny!). */
    if (!v->stream_layers && hipStreamSynchronize(s) != hipSuccess) {
        cleanup();
        set_err(error, error_size, "ds41 vision ViT sync failed");
        return false;
    }
    auto hf = [](auto *&p) { if (p) { (void)hipFree(p); p = nullptr; } };
    hf(d_norm); hf(d_qkv); hf(d_q); hf(d_k); hf(d_v);
    hf(d_scores); hf(d_o_hqd); hf(d_attn_out); hf(d_gate); hf(d_up);
    hf(d_blk_slab); hf(d_blk_f32);
    free(h_blk[0]); h_blk[0] = nullptr;
    free(h_blk[1]); h_blk[1] = nullptr;

    /* Phase 3: v.post_ln -> 3x3 unfold -> mm.1 (9216->5120 + GELU_ERF) -> mm.2 (5120->5120). */
    std::vector<float> h_proj(static_cast<size_t>(m_cells) * kVisOutDim);
    {
        /* 3a: v.post_ln + 3x3 unfold */
        std::vector<float> h_post_ln(kVisDim);
        if (!nc5f_gguf_read_tensor(&v->gm, v->t_post_ln, h_post_ln.data(), kVisDim * sizeof(float), error, error_size) ||
            hipMalloc(&d_tmp_b,    kVisDim * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_merge_in, static_cast<size_t>(m_cells) * kVisMergeIn * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_proj_a,   static_cast<size_t>(m_cells) * kVisOutDim  * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_proj_b,   static_cast<size_t>(m_cells) * kVisOutDim  * sizeof(float)) != hipSuccess ||
            hipMemcpyAsync(d_tmp_b, h_post_ln.data(), kVisDim * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess) {
            cleanup();
            if (!error[0]) set_err(error, error_size, "ds41 vision post_ln/aligner alloc failed");
            return false;
        }
        ds41_vis_rmsnorm_f32_kernel<<<n_patches, 256, 0, s>>>(d_x, d_x, d_tmp_b, kVisDim, kVisEps);
        ds41_vis_unfold_3x3_f32_kernel<<<m_cells, 256, 0, s>>>(d_merge_in, d_x, n_px, n_py, n_llm_w, n_llm_h);
        if (hipStreamSynchronize(s) != hipSuccess) {
            cleanup();
            set_err(error, error_size, "ds41 vision unfold sync failed");
            return false;
        }
        hf(d_x);
        hf(d_tmp_b);

        /* 3b: mm.1 (9216 -> 5120, F16 -> F32 streamed) + bias + GELU_ERF */
        const size_t mm1_elems = static_cast<size_t>(kVisOutDim) * kVisMergeIn;
        std::vector<uint16_t> h_mm1(mm1_elems);
        std::vector<float>    h_b1(kVisOutDim);
        if (!nc5f_gguf_read_tensor(&v->gm, v->t_mm1_w, h_mm1.data(), mm1_elems * sizeof(uint16_t), error, error_size) ||
            !nc5f_gguf_read_tensor(&v->gm, v->t_mm1_b, h_b1.data(),  kVisOutDim * sizeof(float), error, error_size) ||
            hipMalloc(&d_tmp_f16, mm1_elems * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&d_tmp_f32, mm1_elems * sizeof(float))    != hipSuccess ||
            hipMalloc(&d_tmp_b,   kVisOutDim * sizeof(float))   != hipSuccess ||
            hipMemcpyAsync(d_tmp_f16, h_mm1.data(), mm1_elems * sizeof(uint16_t), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(d_tmp_b,   h_b1.data(),  kVisOutDim * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess) {
            cleanup();
            if (!error[0]) set_err(error, error_size, "ds41 vision mm.1 load failed");
            return false;
        }
        ds41_vis_f16_to_f32_kernel<<<static_cast<uint32_t>((mm1_elems + 255u) / 256u), 256, 0, s>>>(
            d_tmp_f32, reinterpret_cast<const __half *>(d_tmp_f16), mm1_elems);
        if (!gemm_f32_tn(v->blas, d_proj_a, d_merge_in, d_tmp_f32, m_cells, kVisOutDim, kVisMergeIn)) {
            cleanup();
            set_err(error, error_size, "ds41 vision mm.1 SGEMM failed");
            return false;
        }
        const uint64_t proj_elems = static_cast<uint64_t>(m_cells) * kVisOutDim;
        ds41_vis_gelu_erf_bias_f32_kernel<<<static_cast<uint32_t>((proj_elems + 255u) / 256u), 256, 0, s>>>(
            d_proj_a, d_tmp_b, m_cells, kVisOutDim);
        if (hipStreamSynchronize(s) != hipSuccess) {
            cleanup();
            set_err(error, error_size, "ds41 vision mm.1 sync failed");
            return false;
        }
        hf(d_merge_in);
        hf(d_tmp_f16);
        hf(d_tmp_f32);
        hf(d_tmp_b);

        /* 3c: mm.2 (5120 -> 5120, F16 -> F32 streamed) + bias -> D2H */
        const size_t mm2_elems = static_cast<size_t>(kVisOutDim) * kVisOutDim;
        std::vector<uint16_t> h_mm2(mm2_elems);
        std::vector<float>    h_b2(kVisOutDim);
        if (!nc5f_gguf_read_tensor(&v->gm, v->t_mm2_w, h_mm2.data(), mm2_elems * sizeof(uint16_t), error, error_size) ||
            !nc5f_gguf_read_tensor(&v->gm, v->t_mm2_b, h_b2.data(),  kVisOutDim * sizeof(float), error, error_size) ||
            hipMalloc(&d_tmp_f16, mm2_elems * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&d_tmp_f32, mm2_elems * sizeof(float))    != hipSuccess ||
            hipMalloc(&d_tmp_b,   kVisOutDim * sizeof(float))   != hipSuccess ||
            hipMemcpyAsync(d_tmp_f16, h_mm2.data(), mm2_elems * sizeof(uint16_t), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(d_tmp_b,   h_b2.data(),  kVisOutDim * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess) {
            cleanup();
            if (!error[0]) set_err(error, error_size, "ds41 vision mm.2 load failed");
            return false;
        }
        ds41_vis_f16_to_f32_kernel<<<static_cast<uint32_t>((mm2_elems + 255u) / 256u), 256, 0, s>>>(
            d_tmp_f32, reinterpret_cast<const __half *>(d_tmp_f16), mm2_elems);
        if (!gemm_f32_tn(v->blas, d_proj_b, d_proj_a, d_tmp_f32, m_cells, kVisOutDim, kVisOutDim)) {
            cleanup();
            set_err(error, error_size, "ds41 vision mm.2 SGEMM failed");
            return false;
        }
        ds41_vis_add_bias_f32_kernel<<<static_cast<uint32_t>((proj_elems + 255u) / 256u), 256, 0, s>>>(
            d_proj_b, d_tmp_b, m_cells, kVisOutDim);
        if (hipMemcpyAsync(h_proj.data(), d_proj_b, proj_elems * sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipStreamSynchronize(s) != hipSuccess) {
            cleanup();
            set_err(error, error_size, "ds41 vision mm.2 D2H failed");
            return false;
        }
    }
    cleanup();
    clock_gettime(CLOCK_MONOTONIC, &t2);

    /* Phase 4: Reading-order sentinel assembly: [START] ([IMAGE]*w [NEWLINE])*h [END]. */
    const uint32_t n_tokens = n_llm_h * (n_llm_w + 1u) + 2u;
    float *embd = static_cast<float *>(malloc(static_cast<size_t>(n_tokens) * kVisOutDim * sizeof(float)));
    if (!embd) {
        set_err(error, error_size, "OOM allocating ds41 vision output embeddings");
        return false;
    }
    uint32_t wpos = 0u;
    memcpy(embd + static_cast<size_t>(wpos++) * kVisOutDim, v->img_start_f32, kVisOutDim * sizeof(float));
    for (uint32_t ry = 0u; ry < n_llm_h; ++ry) {
        memcpy(embd + static_cast<size_t>(wpos) * kVisOutDim,
               h_proj.data() + static_cast<size_t>(ry) * n_llm_w * kVisOutDim,
               static_cast<size_t>(n_llm_w) * kVisOutDim * sizeof(float));
        wpos += n_llm_w;
        memcpy(embd + static_cast<size_t>(wpos++) * kVisOutDim, v->img_newline_f32, kVisOutDim * sizeof(float));
    }
    memcpy(embd + static_cast<size_t>(wpos++) * kVisOutDim, v->img_end_f32, kVisOutDim * sizeof(float));

    out->embd_f32   = embd;
    out->n_tokens   = n_tokens;
    out->grid_x     = n_llm_w;
    out->grid_y     = n_llm_h;
    out->resized_w  = static_cast<uint32_t>(dst_w);
    out->resized_h  = static_cast<uint32_t>(dst_h);
    out->preproc_ms = elapsed_ms(t0, t1);
    out->encode_ms  = elapsed_ms(t1, t2);
    return true;
}

extern "C" bool ds41_vision_encode_memory(ds41_vision        *v,
                                          const uint8_t      *img_bytes,
                                          size_t              img_len,
                                          ds41_vision_output *out,
                                          char               *error,
                                          size_t              error_size)
{
    if (!v || !img_bytes || img_len == 0u || !out) {
        set_err(error, error_size, "invalid ds41_vision_encode_memory args");
        return false;
    }
    int w = 0, h = 0;
    unsigned char *rgb = wuffs_image_load_rgb_from_memory(img_bytes, img_len, &w, &h);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) wuffs_image_free(rgb);
        set_err(error, error_size, "failed decoding image bytes (supported: JPEG/PNG/GIF/BMP/TGA)");
        return false;
    }
    bool ok = ds41_vision_encode_rgb(v, rgb, w, h, out, error, error_size);
    wuffs_image_free(rgb);
    return ok;
}

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "hy41_vision.h"

#include "hy41_architecture.h"
#include "hy41_rocm_ops.h"
extern "C" {
#include "vendor/wuffs/wuffs-image.h"
}

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <errno.h>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kVitLayers    = HY41_VIT_LAYER_COUNT;        /* 27 */
constexpr uint32_t kVitDim       = HY41_VIT_HIDDEN_SIZE;        /* 1152 */
constexpr uint32_t kVitInter     = HY41_VIT_INTERMEDIATE_SIZE;  /* 4304 */
constexpr uint32_t kVitHeads     = HY41_VIT_HEADS;              /* 16 */
constexpr uint32_t kVitHeadDim   = kVitDim / kVitHeads;         /* 72 */
constexpr uint32_t kVitPatch     = HY41_VIT_PATCH_SIZE;         /* 16 */
constexpr uint32_t kVitMerge     = HY41_VIT_SPATIAL_MERGE;      /* 2 */
constexpr uint32_t kVitFactor    = kVitPatch * kVitMerge;       /* 32 */
constexpr uint32_t kVitPatchIn   = 3u * kVitPatch * kVitPatch;  /* 768 */
constexpr uint32_t kVitMergeIn   = kVitDim * kVitMerge * kVitMerge; /* 4608 */
constexpr uint32_t kVitOutDim    = HY41_VIT_OUT_HIDDEN_SIZE;    /* 3072 */
constexpr uint32_t kVitPosEdge   = 128u;                        /* 2048 / 16 */
constexpr uint32_t kVitMinPixels = 4096u;
constexpr uint32_t kVitMaxPixels = 4194304u;
constexpr float    kVitEps       = 1e-5f;

static bool set_err(char *buf, size_t cap, const char *fmt, ...)
{
    if (buf && cap > 0u) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, cap, fmt, ap);
        va_end(ap);
    }
    return false;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) * 1e-6;
}

static uint64_t align_up_u64(uint64_t v, uint64_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static bool pread_exact(int fd, void *dst, size_t len, uint64_t offset)
{
    uint8_t *p = static_cast<uint8_t *>(dst);
    size_t done = 0u;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t u)
{
    return __uint_as_float(static_cast<uint32_t>(u) << 16u);
}

static __device__ __forceinline__ float warp_sum32(float v)
{
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

/* ---------------- SigLIP2 Vision GPU Kernels (Exact FP32 Accumulation) ---------------- */

/* Bilinear interpolation of pos_embed[1..16384] (128x128x1152 BF16) to (grid_h x grid_w)
 * matching PyTorch F.interpolate(..., scale_factor=((grid_h+0.1)/128, (grid_w+0.1)/128),
 * mode="bilinear", align_corners=False), added in-place to x[N, 1152]. */
__global__ void k_vit_add_pos_embed_bilinear_f32(float          *x,
                                                 const uint16_t *pos_embed_bf16,
                                                 uint32_t        grid_h,
                                                 uint32_t        grid_w,
                                                 uint32_t        dim)
{
    const uint32_t p = blockIdx.x;
    const uint32_t N = grid_h * grid_w;
    if (p >= N) return;
    const uint32_t py = p / grid_w;
    const uint32_t px = p % grid_w;

    /* Real scale = 1 / scale_factor = 128.0 / (grid + 0.1). */
    const float scale_h = static_cast<float>(kVitPosEdge) / (static_cast<float>(grid_h) + 0.1f);
    const float scale_w = static_cast<float>(kVitPosEdge) / (static_cast<float>(grid_w) + 0.1f);
    float fy = (static_cast<float>(py) + 0.5f) * scale_h - 0.5f;
    float fx = (static_cast<float>(px) + 0.5f) * scale_w - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    if (fx < 0.0f) fx = 0.0f;
    if (fy > static_cast<float>(kVitPosEdge - 1u)) fy = static_cast<float>(kVitPosEdge - 1u);
    if (fx > static_cast<float>(kVitPosEdge - 1u)) fx = static_cast<float>(kVitPosEdge - 1u);

    const uint32_t y0 = static_cast<uint32_t>(floorf(fy));
    const uint32_t x0 = static_cast<uint32_t>(floorf(fx));
    const uint32_t y1 = (y0 + 1u < kVitPosEdge) ? (y0 + 1u) : (kVitPosEdge - 1u);
    const uint32_t x1 = (x0 + 1u < kVitPosEdge) ? (x0 + 1u) : (kVitPosEdge - 1u);
    const float wy1 = fy - static_cast<float>(y0);
    const float wx1 = fx - static_cast<float>(x0);
    const float wy0 = 1.0f - wy1;
    const float wx0 = 1.0f - wx1;

    /* Skip slot 0 (CLS slot) in position_embedding.weight[1:]. */
    const uint16_t *p00 = pos_embed_bf16 + (1u + static_cast<size_t>(y0) * kVitPosEdge + x0) * dim;
    const uint16_t *p01 = pos_embed_bf16 + (1u + static_cast<size_t>(y0) * kVitPosEdge + x1) * dim;
    const uint16_t *p10 = pos_embed_bf16 + (1u + static_cast<size_t>(y1) * kVitPosEdge + x0) * dim;
    const uint16_t *p11 = pos_embed_bf16 + (1u + static_cast<size_t>(y1) * kVitPosEdge + x1) * dim;

    float *dst = x + static_cast<size_t>(p) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v00 = bf16_to_f32(p00[d]);
        const float v01 = bf16_to_f32(p01[d]);
        const float v10 = bf16_to_f32(p10[d]);
        const float v11 = bf16_to_f32(p11[d]);
        const float top = v00 * wx0 + v01 * wx1;
        const float bot = v10 * wx0 + v11 * wx1;
        dst[d] += top * wy0 + bot * wy1;
    }
}

/* Exact LayerNorm with mean subtraction + variance + BF16 weight + BF16 bias (eps=1e-5). */
__global__ __launch_bounds__(256)
void k_vit_layernorm_f32(float          *out,
                         const float    *x,
                         const uint16_t *w_bf16,
                         const uint16_t *b_bf16,
                         uint32_t        rows,
                         uint32_t        dim,
                         float           eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const float *xr = x + static_cast<size_t>(row) * dim;
    float *orow     = out + static_cast<size_t>(row) * dim;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) sum += xr[i];
    sum = warp_sum32(sum);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = sum;
    __syncthreads();
    __shared__ float s_mean, s_inv;
    if (warp == 0u) {
        float tot = warp_sum32((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) s_mean = tot / static_cast<float>(dim);
    }
    __syncthreads();
    const float mean = s_mean;

    float vsum = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float diff = xr[i] - mean;
        vsum = fmaf(diff, diff, vsum);
    }
    vsum = warp_sum32(vsum);
    if (lane == 0u) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0u) {
        float tot = warp_sum32((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (uint32_t i = tid; i < dim; i += 256u) {
        orow[i] = (xr[i] - mean) * inv * bf16_to_f32(w_bf16[i]) + bf16_to_f32(b_bf16[i]);
    }
}

/* Tiled online-softmax bidirectional FlashAttention for SigLIP2 ViT:
 *   Q, K, V: [N, 16, 72] contiguous row-major (i.e. [N, 1152]), Out: [N, 1152].
 *   1 block = 128 threads (4 warps = 4 query tokens), 1 block per (ceil(N/4), head).
 *   Caches 32 K + 32 V rows of head h in LDS (18 KiB), ZERO O(N^2) global traffic! */
__global__ __launch_bounds__(128)
void k_vit_flash_attn_f32(float       *out,
                          const float *Q,
                          const float *K,
                          const float *V,
                          uint32_t     N,
                          float        scale)
{
    constexpr uint32_t kTileK = 32u;
    __shared__ float smK[kTileK][kVitHeadDim];
    __shared__ float smV[kTileK][kVitHeadDim];

    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t qidx = blockIdx.x * 4u + warp;
    const bool q_valid  = (qidx < N);

    const uint32_t h_off = h * kVitHeadDim;
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 32u;
    const uint32_t d2 = lane + 64u;
    const bool has_d2 = (d2 < kVitHeadDim);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q_valid) {
        const float *qr = Q + static_cast<size_t>(qidx) * kVitDim + h_off;
        q0 = qr[d0];
        q1 = qr[d1];
        if (has_d2) q2 = qr[d2];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (uint32_t k0 = 0u; k0 < N; k0 += kTileK) {
        const uint32_t tile_n = (N - k0 < kTileK) ? (N - k0) : kTileK;
        const uint32_t total_load = tile_n * kVitHeadDim;
        for (uint32_t i = tid; i < total_load; i += 128u) {
            const uint32_t r = i / kVitHeadDim;
            const uint32_t d = i % kVitHeadDim;
            const size_t src = static_cast<size_t>(k0 + r) * kVitDim + h_off + d;
            smK[r][d] = K[src];
            smV[r][d] = V[src];
        }
        __syncthreads();

        if (q_valid) {
            for (uint32_t r = 0u; r < tile_n; ++r) {
                float dot = q0 * smK[r][d0] + q1 * smK[r][d1];
                if (has_d2) dot = fmaf(q2, smK[r][d2], dot);
                const float logit = warp_sum32(dot) * scale;
                const float new_m = fmaxf(m_max, logit);
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
                const float p     = expf(logit - new_m);
                l_sum = l_sum * alpha + p;
                o0 = fmaf(o0, alpha, p * smV[r][d0]);
                o1 = fmaf(o1, alpha, p * smV[r][d1]);
                if (has_d2) o2 = fmaf(o2, alpha, p * smV[r][d2]);
                m_max = new_m;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float *dst = out + static_cast<size_t>(qidx) * kVitDim + h_off;
        dst[d0] = o0 * inv_l;
        dst[d1] = o1 * inv_l;
        if (has_d2) dst[d2] = o2 * inv_l;
    }
}

/* Exact GELU(erf): 0.5 * x * (1 + erf(x / sqrt(2))). */
__global__ void k_vit_gelu_erf_inplace_f32(float *x, uint64_t n)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

/* 2x2 spatial unfold of [grid_h, grid_w, 1152] -> [rows * cols_m, 4608] in (c, kh, kw) layout,
 * matching Conv2d(1152, 4608, kernel=2, stride=2) on NCHW! */
__global__ void k_vit_unfold_2x2_f32(float       *out,
                                     const float *in,
                                     uint32_t     grid_h,
                                     uint32_t     grid_w)
{
    const uint32_t rows   = grid_h >> 1u;
    const uint32_t cols_m = grid_w >> 1u;
    const uint64_t total  = static_cast<uint64_t>(rows) * cols_m * kVitMergeIn;
    const uint64_t idx    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t cell = static_cast<uint32_t>(idx / kVitMergeIn);
    const uint32_t k    = static_cast<uint32_t>(idx % kVitMergeIn);
    const uint32_t mr   = cell / cols_m;
    const uint32_t mc   = cell % cols_m;
    const uint32_t c    = k >> 2u;
    const uint32_t kh   = (k >> 1u) & 1u;
    const uint32_t kw   = k & 1u;
    const uint32_t py   = (mr << 1u) + kh;
    const uint32_t px   = (mc << 1u) + kw;
    out[idx] = in[(static_cast<size_t>(py) * grid_w + px) * kVitDim + c];
}

/* Append vit.perceive.image_newline[3072] at end of every merged row:
 *   in: [rows, cols_m, 3072] -> out: [rows, cols_m + 1, 3072]. */
__global__ void k_vit_append_newline_f32(float          *out,
                                         const float    *in,
                                         const uint16_t *newline_bf16,
                                         uint32_t        rows,
                                         uint32_t        cols_m)
{
    const uint32_t out_cols = cols_m + 1u;
    const uint64_t total    = static_cast<uint64_t>(rows) * out_cols * kVitOutDim;
    const uint64_t idx      = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t tok = static_cast<uint32_t>(idx / kVitOutDim);
    const uint32_t d   = static_cast<uint32_t>(idx % kVitOutDim);
    const uint32_t r   = tok / out_cols;
    const uint32_t c   = tok % out_cols;
    if (c < cols_m) {
        out[idx] = in[(static_cast<size_t>(r) * cols_m + c) * kVitOutDim + d];
    } else {
        out[idx] = bf16_to_f32(newline_bf16[d]);
    }
}

/* ---------------- CPU Preprocessing (Exact HYV4VLImageProcessor) ---------------- */

static int round_half_even(double x)
{
    return static_cast<int>(std::nearbyint(x));
}

static bool hy41_smart_resize(int height, int width, int *out_h, int *out_w, char *error, size_t error_size)
{
    if (height <= 0 || width <= 0) {
        return set_err(error, error_size, "invalid image dimensions %dx%d", width, height);
    }
    const double aspect = static_cast<double>(std::max(height, width)) /
                          static_cast<double>(std::min(height, width));
    if (aspect > 200.0) {
        return set_err(error, error_size, "image aspect ratio %.1f exceeds max 200", aspect);
    }
    const int factor = static_cast<int>(kVitFactor);
    int h = round_half_even(static_cast<double>(height) / factor) * factor;
    int w = round_half_even(static_cast<double>(width) / factor) * factor;
    const int64_t pix = static_cast<int64_t>(h) * w;
    if (pix > static_cast<int64_t>(kVitMaxPixels)) {
        const double scale = std::sqrt(static_cast<double>(height) * width / static_cast<double>(kVitMaxPixels));
        h = std::max(factor, static_cast<int>(std::floor(height / scale / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::floor(width  / scale / factor)) * factor);
    } else if (pix < static_cast<int64_t>(kVitMinPixels)) {
        const double scale = std::sqrt(static_cast<double>(kVitMinPixels) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * scale / factor)) * factor;
        w = static_cast<int>(std::ceil(width  * scale / factor)) * factor;
    }
    h = std::max(h, factor);
    w = std::max(w, factor);
    if (static_cast<int64_t>(h) * w > static_cast<int64_t>(kVitMaxPixels)) {
        return set_err(error, error_size, "smart_resize %dx%d exceeds max_pixels %u", w, h, kVitMaxPixels);
    }
    *out_h = h;
    *out_w = w;
    return true;
}

static void hy41_bicubic_resize_u8(const uint8_t *src, int src_w, int src_h,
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

struct VitLayerWeights {
    const uint16_t *in_ln_w, *in_ln_b;
    const uint16_t *post_ln_w, *post_ln_b;
    const uint16_t *q_w, *q_b;
    const uint16_t *k_w, *k_b;
    const uint16_t *v_w, *v_b;
    const uint16_t *o_w, *o_b;
    const uint16_t *fc1_w, *fc1_b;
    const uint16_t *fc2_w, *fc2_b;
};

struct VitWeights {
    const uint16_t *patch_w, *patch_b;
    const uint16_t *pos_embed;
    const uint16_t *perceive_norm;
    const uint16_t *perceive_p0_w, *perceive_p0_b;
    const uint16_t *perceive_p2_w, *perceive_p2_b;
    const uint16_t *image_newline;
    VitLayerWeights layers[kVitLayers];
};

static bool load_vision_arena(const hy41_pack_file *pack,
                              uint8_t             **out_arena,
                              VitWeights           *out_w,
                              char                 *error,
                              size_t                error_size)
{
    const uint32_t n = pack->header.tensor_count;
    std::vector<uint64_t> offs(n);
    uint64_t cursor = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        offs[i] = cursor;
        cursor = align_up_u64(cursor + pack->tensors[i].nbytes, 256u);
    }

    uint8_t *arena = nullptr;
    if (hipMalloc(reinterpret_cast<void **>(&arena), cursor) != hipSuccess) {
        return set_err(error, error_size, "hipMalloc failed for vision arena (%.2f MiB)",
                       static_cast<double>(cursor) / (1024.0 * 1024.0));
    }

    constexpr size_t kBounce = 16u * 1024u * 1024u;
    void *bounce = nullptr;
    if (hipHostMalloc(&bounce, kBounce, hipHostMallocDefault) != hipSuccess) {
        (void)hipFree(arena);
        return set_err(error, error_size, "hipHostMalloc bounce failed for vision");
    }

    bool ok = true;
    for (uint32_t i = 0u; i < n && ok; ++i) {
        const hy41_pack_tensor &t = pack->tensors[i];
        uint64_t done = 0u;
        while (done < t.nbytes) {
            const size_t chunk = (t.nbytes - done > kBounce) ? kBounce : static_cast<size_t>(t.nbytes - done);
            if (!pread_exact(pack->fd, bounce, chunk, t.offset + done) ||
                hipMemcpy(arena + offs[i] + done, bounce, chunk, hipMemcpyHostToDevice) != hipSuccess) {
                set_err(error, error_size, "failed loading vision tensor '%s'", t.name);
                ok = false;
                break;
            }
            done += chunk;
        }
        (void)posix_fadvise(pack->fd, static_cast<off_t>(t.offset), static_cast<off_t>(t.nbytes), POSIX_FADV_DONTNEED);
    }
    (void)hipHostFree(bounce);
    if (!ok) {
        (void)hipFree(arena);
        return false;
    }

    auto resolve = [&](const char *name) -> const uint16_t * {
        for (uint32_t i = 0u; i < n; ++i) {
            if (strcmp(pack->tensors[i].name, name) == 0) {
                return reinterpret_cast<const uint16_t *>(arena + offs[i]);
            }
        }
        return nullptr;
    };
    auto resolve_fmt = [&](const char *fmt, uint32_t l) -> const uint16_t * {
        char nm[HY41_PACK_NAME_MAX];
        snprintf(nm, sizeof nm, fmt, l);
        return resolve(nm);
    };

    memset(out_w, 0, sizeof *out_w);
    out_w->patch_w       = resolve("vit.embeddings.patch_embedding.weight");
    out_w->patch_b       = resolve("vit.embeddings.patch_embedding.bias");
    out_w->pos_embed     = resolve("vit.embeddings.position_embedding.weight");
    out_w->perceive_norm = resolve("vit.perceive.norm.weight");
    out_w->perceive_p0_w = resolve("vit.perceive.proj.0.weight");
    out_w->perceive_p0_b = resolve("vit.perceive.proj.0.bias");
    out_w->perceive_p2_w = resolve("vit.perceive.proj.2.weight");
    out_w->perceive_p2_b = resolve("vit.perceive.proj.2.bias");
    out_w->image_newline = resolve("vit.perceive.image_newline");
    for (uint32_t l = 0u; l < kVitLayers; ++l) {
        VitLayerWeights &lw = out_w->layers[l];
        lw.in_ln_w   = resolve_fmt("vit.layers.%u.input_layernorm.weight", l);
        lw.in_ln_b   = resolve_fmt("vit.layers.%u.input_layernorm.bias", l);
        lw.post_ln_w = resolve_fmt("vit.layers.%u.post_attention_layernorm.weight", l);
        lw.post_ln_b = resolve_fmt("vit.layers.%u.post_attention_layernorm.bias", l);
        lw.q_w       = resolve_fmt("vit.layers.%u.self_attn.q_proj.weight", l);
        lw.q_b       = resolve_fmt("vit.layers.%u.self_attn.q_proj.bias", l);
        lw.k_w       = resolve_fmt("vit.layers.%u.self_attn.k_proj.weight", l);
        lw.k_b       = resolve_fmt("vit.layers.%u.self_attn.k_proj.bias", l);
        lw.v_w       = resolve_fmt("vit.layers.%u.self_attn.v_proj.weight", l);
        lw.v_b       = resolve_fmt("vit.layers.%u.self_attn.v_proj.bias", l);
        lw.o_w       = resolve_fmt("vit.layers.%u.self_attn.o_proj.weight", l);
        lw.o_b       = resolve_fmt("vit.layers.%u.self_attn.o_proj.bias", l);
        lw.fc1_w     = resolve_fmt("vit.layers.%u.mlp.dense_h_to_4h.weight", l);
        lw.fc1_b     = resolve_fmt("vit.layers.%u.mlp.dense_h_to_4h.bias", l);
        lw.fc2_w     = resolve_fmt("vit.layers.%u.mlp.dense_4h_to_h.weight", l);
        lw.fc2_b     = resolve_fmt("vit.layers.%u.mlp.dense_4h_to_h.bias", l);
    }

    *out_arena = arena;
    return true;
}

} /* anonymous namespace */

struct hy41_vision {
    std::string    pack_path;
    bool           on_demand = false;
    hipStream_t    stream    = nullptr;
    uint8_t       *res_arena = nullptr;
    VitWeights     res_w{};
};

extern "C" {

bool hy41_vision_create(hy41_vision **out,
                        const char   *vision_pack_path,
                        bool          on_demand,
                        char         *error,
                        size_t        error_size)
{
    if (!out || !vision_pack_path || !vision_pack_path[0]) {
        return set_err(error, error_size, "invalid hy41_vision_create arguments");
    }
    *out = nullptr;

    hy41_pack_file pack;
    if (!hy41_pack_open(&pack, vision_pack_path, false, false, error, error_size) ||
        !hy41_pack_validate_vision(&pack, error, error_size)) {
        hy41_pack_close(&pack);
        return false;
    }

    hy41_vision *v = new hy41_vision();
    v->pack_path = vision_pack_path;
    v->on_demand = on_demand;

    if (hipStreamCreateWithFlags(&v->stream, hipStreamNonBlocking) != hipSuccess) {
        hy41_pack_close(&pack);
        delete v;
        return set_err(error, error_size, "hipStreamCreateWithFlags failed for vision");
    }

    if (!on_demand) {
        if (!load_vision_arena(&pack, &v->res_arena, &v->res_w, error, error_size)) {
            hy41_pack_close(&pack);
            (void)hipStreamDestroy(v->stream);
            delete v;
            return false;
        }
    }

    hy41_pack_close(&pack);
    *out = v;
    return true;
}

bool hy41_vision_is_on_demand(const hy41_vision *v)
{
    return v ? v->on_demand : false;
}

void hy41_vision_destroy(hy41_vision *v)
{
    if (!v) return;
    if (v->res_arena) (void)hipFree(v->res_arena);
    if (v->stream)    (void)hipStreamDestroy(v->stream);
    delete v;
}

void hy41_vision_output_free(hy41_vision_output *out)
{
    if (!out) return;
    free(out->embd_f32);
    memset(out, 0, sizeof *out);
}

bool hy41_vision_encode_rgb(hy41_vision        *v,
                            const uint8_t      *rgb,
                            int                 width,
                            int                 height,
                            hy41_vision_output *out,
                            char               *error,
                            size_t              error_size)
{
    if (!v || !rgb || !out) return set_err(error, error_size, "invalid hy41_vision_encode_rgb args");
    memset(out, 0, sizeof *out);

    const double t_pre0 = now_ms();
    int dst_h = 0, dst_w = 0;
    if (!hy41_smart_resize(height, width, &dst_h, &dst_w, error, error_size)) return false;

    std::vector<uint8_t> resized(static_cast<size_t>(dst_w) * dst_h * 3u);
    hy41_bicubic_resize_u8(rgb, width, height, resized.data(), dst_w, dst_h);

    const uint32_t grid_h  = static_cast<uint32_t>(dst_h) / kVitPatch;
    const uint32_t grid_w  = static_cast<uint32_t>(dst_w) / kVitPatch;
    const uint32_t N       = grid_h * grid_w;
    const uint32_t rows    = grid_h / kVitMerge;
    const uint32_t cols_m  = grid_w / kVitMerge;
    const uint32_t M       = rows * cols_m;
    const uint32_t n_tok   = rows * (cols_m + 1u);

    /* Patchify [N, 3, 16, 16] with mean=std=0.5 normalization -> (u/255 - 0.5)/0.5 = u*(2/255) - 1. */
    std::vector<float> patches(static_cast<size_t>(N) * kVitPatchIn);
    constexpr float kScale = 2.0f / 255.0f;
    for (uint32_t py = 0u; py < grid_h; ++py) {
        for (uint32_t px = 0u; px < grid_w; ++px) {
            float *dst = patches.data() + static_cast<size_t>(py * grid_w + px) * kVitPatchIn;
            for (uint32_t c = 0u; c < 3u; ++c) {
                for (uint32_t ky = 0u; ky < kVitPatch; ++ky) {
                    const uint32_t iy = py * kVitPatch + ky;
                    for (uint32_t kx = 0u; kx < kVitPatch; ++kx) {
                        const uint32_t ix = px * kVitPatch + kx;
                        const uint8_t u = resized[(static_cast<size_t>(iy) * dst_w + ix) * 3u + c];
                        dst[c * 256u + ky * 16u + kx] = static_cast<float>(u) * kScale - 1.0f;
                    }
                }
            }
        }
    }
    out->preproc_ms = now_ms() - t_pre0;

    const double t_enc0 = now_ms();
    uint8_t *temp_arena = nullptr;
    VitWeights temp_w{};
    const VitWeights *W = &v->res_w;
    if (v->on_demand) {
        hy41_pack_file pack;
        if (!hy41_pack_open(&pack, v->pack_path.c_str(), false, false, error, error_size)) return false;
        const bool loaded = load_vision_arena(&pack, &temp_arena, &temp_w, error, error_size);
        hy41_pack_close(&pack);
        if (!loaded) return false;
        W = &temp_w;
    }

    /* Allocate temporary GPU activation buffers (freed cleanly on exit -> 0 B idle footprint!). */
    float *d_patches = nullptr, *d_x = nullptr, *d_norm = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_mlp = nullptr;
    float *d_unfold = nullptr, *d_p0 = nullptr, *d_p2 = nullptr, *d_out = nullptr;
    auto cleanup = [&]() {
        if (d_patches) (void)hipFree(d_patches);
        if (d_x)       (void)hipFree(d_x);
        if (d_norm)    (void)hipFree(d_norm);
        if (d_q)       (void)hipFree(d_q);
        if (d_k)       (void)hipFree(d_k);
        if (d_v)       (void)hipFree(d_v);
        if (d_attn)    (void)hipFree(d_attn);
        if (d_mlp)     (void)hipFree(d_mlp);
        if (d_unfold)  (void)hipFree(d_unfold);
        if (d_p0)      (void)hipFree(d_p0);
        if (d_p2)      (void)hipFree(d_p2);
        if (d_out)     (void)hipFree(d_out);
        if (temp_arena)(void)hipFree(temp_arena);
    };

    const size_t sz_nd = static_cast<size_t>(N) * kVitDim * sizeof(float);
    const size_t sz_ni = static_cast<size_t>(N) * kVitInter * sizeof(float);
    const size_t sz_m4 = static_cast<size_t>(M) * kVitMergeIn * sizeof(float);
    const size_t sz_mo = static_cast<size_t>(M) * kVitOutDim * sizeof(float);
    const size_t sz_oo = static_cast<size_t>(n_tok) * kVitOutDim * sizeof(float);

    if (hipMalloc(&d_patches, patches.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_x,       sz_nd) != hipSuccess ||
        hipMalloc(&d_norm,    sz_nd) != hipSuccess ||
        hipMalloc(&d_q,       sz_nd) != hipSuccess ||
        hipMalloc(&d_k,       sz_nd) != hipSuccess ||
        hipMalloc(&d_v,       sz_nd) != hipSuccess ||
        hipMalloc(&d_attn,    sz_nd) != hipSuccess ||
        hipMalloc(&d_mlp,     sz_ni) != hipSuccess ||
        hipMalloc(&d_unfold,  sz_m4) != hipSuccess ||
        hipMalloc(&d_p0,      sz_m4) != hipSuccess ||
        hipMalloc(&d_p2,      sz_mo) != hipSuccess ||
        hipMalloc(&d_out,     sz_oo) != hipSuccess) {
        cleanup();
        return set_err(error, error_size, "hipMalloc failed for vision activations (N=%u)", N);
    }

    hipStream_t s = v->stream;
    if (hipMemcpyAsync(d_patches, patches.data(), patches.size() * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess ||
        !hy41_rocm_bf16_matmul_f32(d_x, W->patch_w, W->patch_b, d_patches, N, kVitDim, kVitPatchIn, false, s)) {
        cleanup();
        return set_err(error, error_size, "vision patch embedding failed");
    }
    k_vit_add_pos_embed_bilinear_f32<<<N, 256u, 0u, s>>>(d_x, W->pos_embed, grid_h, grid_w, kVitDim);
    if (hipGetLastError() != hipSuccess) {
        cleanup();
        return set_err(error, error_size, "vision pos_embed kernel failed");
    }

    const float attn_scale = 1.0f / sqrtf(static_cast<float>(kVitHeadDim));
    const dim3 attn_grid((N + 3u) / 4u, kVitHeads, 1u);
    const uint64_t n_dim_elems   = static_cast<uint64_t>(N) * kVitDim;
    const uint64_t n_inter_elems = static_cast<uint64_t>(N) * kVitInter;
    const uint32_t gelu_grid     = static_cast<uint32_t>((n_inter_elems + 255u) / 256u);

    for (uint32_t l = 0u; l < kVitLayers; ++l) {
        const VitLayerWeights &lw = W->layers[l];
        k_vit_layernorm_f32<<<N, 256u, 0u, s>>>(d_norm, d_x, lw.in_ln_w, lw.in_ln_b, N, kVitDim, kVitEps);
        if (!hy41_rocm_bf16_matmul_f32(d_q, lw.q_w, lw.q_b, d_norm, N, kVitDim, kVitDim, false, s) ||
            !hy41_rocm_bf16_matmul_f32(d_k, lw.k_w, lw.k_b, d_norm, N, kVitDim, kVitDim, false, s) ||
            !hy41_rocm_bf16_matmul_f32(d_v, lw.v_w, lw.v_b, d_norm, N, kVitDim, kVitDim, false, s)) {
            cleanup();
            return set_err(error, error_size, "vision QKV failed at layer %u", l);
        }
        k_vit_flash_attn_f32<<<attn_grid, 128u, 0u, s>>>(d_attn, d_q, d_k, d_v, N, attn_scale);
        if (hipGetLastError() != hipSuccess ||
            !hy41_rocm_bf16_matmul_f32(d_norm, lw.o_w, lw.o_b, d_attn, N, kVitDim, kVitDim, false, s) ||
            !hy41_rocm_add_inplace_f32(d_x, d_norm, n_dim_elems, s)) {
            cleanup();
            return set_err(error, error_size, "vision attn/o_proj failed at layer %u", l);
        }

        k_vit_layernorm_f32<<<N, 256u, 0u, s>>>(d_norm, d_x, lw.post_ln_w, lw.post_ln_b, N, kVitDim, kVitEps);
        if (!hy41_rocm_bf16_matmul_f32(d_mlp, lw.fc1_w, lw.fc1_b, d_norm, N, kVitInter, kVitDim, false, s)) {
            cleanup();
            return set_err(error, error_size, "vision MLP fc1 failed at layer %u", l);
        }
        k_vit_gelu_erf_inplace_f32<<<gelu_grid, 256u, 0u, s>>>(d_mlp, n_inter_elems);
        if (!hy41_rocm_bf16_matmul_f32(d_norm, lw.fc2_w, lw.fc2_b, d_mlp, N, kVitDim, kVitInter, false, s) ||
            !hy41_rocm_add_inplace_f32(d_x, d_norm, n_dim_elems, s)) {
            cleanup();
            return set_err(error, error_size, "vision MLP fc2 failed at layer %u", l);
        }
    }

    /* Perceive adapter: RMSNorm -> 2x2 unfold -> proj.0 -> GELU -> proj.2 -> append image_newline! */
    if (!hy41_rocm_rmsnorm_f32(d_norm, d_x, W->perceive_norm, N, kVitDim, kVitEps, s)) {
        cleanup();
        return set_err(error, error_size, "vision perceive RMSNorm failed");
    }
    const uint64_t unfold_elems = static_cast<uint64_t>(M) * kVitMergeIn;
    k_vit_unfold_2x2_f32<<<static_cast<uint32_t>((unfold_elems + 255u) / 256u), 256u, 0u, s>>>(
        d_unfold, d_norm, grid_h, grid_w);
    if (!hy41_rocm_bf16_matmul_f32(d_p0, W->perceive_p0_w, W->perceive_p0_b, d_unfold, M, kVitMergeIn, kVitMergeIn, false, s)) {
        cleanup();
        return set_err(error, error_size, "vision perceive proj.0 failed");
    }
    k_vit_gelu_erf_inplace_f32<<<static_cast<uint32_t>((unfold_elems + 255u) / 256u), 256u, 0u, s>>>(d_p0, unfold_elems);
    if (!hy41_rocm_bf16_matmul_f32(d_p2, W->perceive_p2_w, W->perceive_p2_b, d_p0, M, kVitOutDim, kVitMergeIn, false, s)) {
        cleanup();
        return set_err(error, error_size, "vision perceive proj.2 failed");
    }
    const uint64_t out_elems = static_cast<uint64_t>(n_tok) * kVitOutDim;
    k_vit_append_newline_f32<<<static_cast<uint32_t>((out_elems + 255u) / 256u), 256u, 0u, s>>>(
        d_out, d_p2, W->image_newline, rows, cols_m);

    float *host_embd = static_cast<float *>(malloc(sz_oo));
    if (!host_embd) {
        cleanup();
        return set_err(error, error_size, "malloc failed for vision output (%zu bytes)", sz_oo);
    }
    if (hipMemcpyAsync(host_embd, d_out, sz_oo, hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipStreamSynchronize(s) != hipSuccess) {
        free(host_embd);
        cleanup();
        return set_err(error, error_size, "vision output D2H copy/sync failed");
    }

    cleanup();
    out->embd_f32  = host_embd;
    out->n_tokens  = n_tok;
    out->grid_rows = rows;
    out->grid_cols = cols_m + 1u;
    out->resized_w = static_cast<uint32_t>(dst_w);
    out->resized_h = static_cast<uint32_t>(dst_h);
    out->encode_ms = now_ms() - t_enc0;
    return true;
}

bool hy41_vision_encode_memory(hy41_vision        *v,
                               const uint8_t      *img_bytes,
                               size_t              img_len,
                               hy41_vision_output *out,
                               char               *error,
                               size_t              error_size)
{
    if (!v || !img_bytes || img_len == 0u || !out) {
        return set_err(error, error_size, "invalid hy41_vision_encode_memory args");
    }
    int w = 0, h = 0;
    uint8_t *rgb = wuffs_image_load_rgb_from_memory(img_bytes, img_len, &w, &h);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) wuffs_image_free(rgb);
        return set_err(error, error_size, "failed to decode image (supported: PNG, JPEG, GIF, BMP, TGA)");
    }
    const bool ok = hy41_vision_encode_rgb(v, rgb, w, h, out, error, error_size);
    wuffs_image_free(rgb);
    return ok;
}

bool hy41_build_mrope_positions(const uint32_t *tokens,
                                size_t          n_tokens,
                                const uint32_t *img_grid_rows,
                                const uint32_t *img_grid_cols,
                                size_t          n_images,
                                int32_t        *out_pos_xyz,
                                int32_t        *out_delta,
                                char           *error,
                                size_t          error_size)
{
    if (!tokens || !out_pos_xyz || !out_delta) {
        return set_err(error, error_size, "invalid hy41_build_mrope_positions args");
    }
    if (n_tokens == 0u) {
        *out_delta = 0;
        return true;
    }
    if (n_images == 0u) {
        for (size_t i = 0u; i < n_tokens; ++i) {
            const int32_t p = static_cast<int32_t>(i);
            out_pos_xyz[i * 3u + 0u] = p;
            out_pos_xyz[i * 3u + 1u] = p;
            out_pos_xyz[i * 3u + 2u] = p;
        }
        *out_delta = 0;
        return true;
    }
    if (!img_grid_rows || !img_grid_cols) {
        return set_err(error, error_size, "missing image grid dimensions");
    }

    size_t start_pos = 0u;
    int32_t start_idx = 0;
    size_t img_i = 0u;
    size_t i = 0u;
    while (i < n_tokens) {
        if (tokens[i] == HY41_TOKEN_IMAGE_START) {
            if (img_i >= n_images) {
                return set_err(error, error_size, "more IMAGE_START tokens than encoded images");
            }
            const uint32_t rows  = img_grid_rows[img_i];
            const uint32_t cols  = img_grid_cols[img_i];
            const size_t count   = static_cast<size_t>(rows) * cols;
            const size_t begin   = i + 1u;
            const size_t end     = begin + count;
            if (end >= n_tokens || tokens[end] != HY41_TOKEN_IMAGE_END) {
                return set_err(error, error_size, "image %zu placeholder span mismatch (expected %zu pads + IMAGE_END)", img_i, count);
            }
            for (size_t k = begin; k < end; ++k) {
                if (tokens[k] != HY41_TOKEN_IMAGE_PAD) {
                    return set_err(error, error_size, "non-IMAGE_PAD token inside image %zu span", img_i);
                }
            }
            /* Text tokens [start_pos .. begin-1] (including IMAGE_START itself!). */
            for (size_t p = start_pos; p < begin; ++p) {
                out_pos_xyz[p * 3u + 0u] = start_idx;
                out_pos_xyz[p * 3u + 1u] = start_idx;
                out_pos_xyz[p * 3u + 2u] = start_idx;
                ++start_idx;
            }
            /* 2D spatial grid [begin .. end-1]: t=start_idx, h=r+start_idx, w=c+start_idx. */
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    const size_t p = begin + static_cast<size_t>(r) * cols + c;
                    out_pos_xyz[p * 3u + 0u] = start_idx;
                    out_pos_xyz[p * 3u + 1u] = start_idx + static_cast<int32_t>(r);
                    out_pos_xyz[p * 3u + 2u] = start_idx + static_cast<int32_t>(c);
                }
            }
            start_idx += static_cast<int32_t>((rows > cols) ? rows : cols);
            start_pos = end;
            ++img_i;
            i = end + 1u;
        } else {
            ++i;
        }
    }
    if (img_i != n_images) {
        return set_err(error, error_size, "unused image grids (%zu used of %zu)", img_i, n_images);
    }
    for (size_t p = start_pos; p < n_tokens; ++p) {
        out_pos_xyz[p * 3u + 0u] = start_idx;
        out_pos_xyz[p * 3u + 1u] = start_idx;
        out_pos_xyz[p * 3u + 2u] = start_idx;
        ++start_idx;
    }
    int32_t max_pos = 0;
    for (size_t p = 0u; p < n_tokens * 3u; ++p) {
        if (out_pos_xyz[p] > max_pos) max_pos = out_pos_xyz[p];
    }
    *out_delta = max_pos + 1 - static_cast<int32_t>(n_tokens);
    return true;
}

} /* extern "C" */

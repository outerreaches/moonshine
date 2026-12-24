#include "ergo_rocm_ops.h"

#include <hip/hip_runtime.h>

#include <math.h>
#include <stdint.h>

#define ERGO_ROCM_THREADS 256u
#define ERGO_VALUE_UNROLL 16u

__device__ static inline float bf16_to_f32(uint16_t bits)
{
    return __uint_as_float((uint32_t)bits << 16u);
}

__device__ static inline uint16_t f32_to_bf16_rne(float value)
{
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return (uint16_t)((bits >> 16u) | 0x0040u);
    }
    const uint32_t rounding = ((bits >> 16u) & 1u) + 0x7FFFu;
    return (uint16_t)((bits + rounding) >> 16u);
}

__device__ static inline float block_inv_rms_f32(const float *x,
                                                 uint32_t     dim,
                                                 float        eps,
                                                 double      *s_red)
{
    const uint32_t tid = threadIdx.x;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const double v = (double)x[i];
        local += v * v;
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w) {
            s_red[tid] += s_red[tid + w];
        }
        __syncthreads();
    }
    return 1.0f / sqrtf((float)(s_red[0] / (double)dim) + eps);
}

__device__ static inline float block_inv_rms_bf16(const uint16_t *x,
                                                  uint32_t        dim,
                                                  float           eps,
                                                  double         *s_red)
{
    const uint32_t tid = threadIdx.x;
    double local = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const double v = (double)bf16_to_f32(x[i]);
        local += v * v;
    }
    s_red[tid] = local;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w) {
            s_red[tid] += s_red[tid + w];
        }
        __syncthreads();
    }
    return 1.0f / sqrtf((float)(s_red[0] / (double)dim) + eps);
}

__global__ static void rmsnorm_f32_kernel(float       *out,
                                          const float *x,
                                          const float *weight,
                                          uint32_t     dim,
                                          float        eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *xr = x + (uint64_t)row * dim;
    float *orow = out + (uint64_t)row * dim;
    __shared__ double s_red[ERGO_ROCM_THREADS];

    const float inv_rms = block_inv_rms_f32(xr, dim, eps, s_red);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv_rms * weight[i];
    }
}

__global__ static void rmsnorm_f32_to_bf16_kernel(uint16_t    *out,
                                                  const float *x,
                                                  const float *weight,
                                                  uint32_t     dim,
                                                  float        eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *xr = x + (uint64_t)row * dim;
    uint16_t *orow = out + (uint64_t)row * dim;
    __shared__ double s_red[ERGO_ROCM_THREADS];

    const float inv_rms = block_inv_rms_f32(xr, dim, eps, s_red);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        orow[i] = f32_to_bf16_rne(xr[i] * inv_rms * weight[i]);
    }
}

__global__ static void post_norm_residual_blend_kernel(
    float          *residual,
    const uint16_t *branch,
    const float    *post_norm_w,
    const float    *branch_coeff,
    const float    *residual_coeff,
    uint32_t        dim,
    float           eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float *rr = residual + (uint64_t)row * dim;
    const uint16_t *br = branch + (uint64_t)row * dim;
    __shared__ double s_red[ERGO_ROCM_THREADS];

    const float inv_rms = block_inv_rms_bf16(br, dim, eps, s_red);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float normed = bf16_to_f32(br[i]) * inv_rms * post_norm_w[i];
        rr[i] = branch_coeff[i] * normed + residual_coeff[i] * rr[i];
    }
}

/* Grid: dim3(q_heads + 2 * kv_heads, num_tokens);
 * Block: 128 threads (1 thread per head_dim element). */
__global__ static void qkv_norm_rope_kernel(uint16_t       *q_out,
                                            uint16_t       *k_out,
                                            uint16_t       *v_out,
                                            const uint16_t *qkv_in,
                                            const float    *q_norm_w,
                                            const float    *k_norm_w,
                                            const float    *cos_half,
                                            const float    *sin_half,
                                            uint32_t        q_heads,
                                            uint32_t        kv_heads,
                                            int             apply_rope,
                                            float           eps)
{
    const uint32_t h_idx = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t d = threadIdx.x; /* 0..127 */

    const uint32_t qkv_width = (q_heads + 2u * kv_heads) * ERGO_HEAD_DIM;
    const uint32_t q_stride = q_heads * ERGO_HEAD_DIM;
    const uint32_t kv_stride = kv_heads * ERGO_HEAD_DIM;

    const uint16_t *src = qkv_in + (uint64_t)tok * qkv_width +
                          (uint64_t)h_idx * ERGO_HEAD_DIM;

    if (h_idx >= q_heads + kv_heads) {
        /* V head: pure copy. */
        const uint32_t vh = h_idx - (q_heads + kv_heads);
        uint16_t *dst = v_out + (uint64_t)tok * kv_stride +
                        (uint64_t)vh * ERGO_HEAD_DIM;
        dst[d] = src[d];
        return;
    }

    const bool is_q = h_idx < q_heads;
    const float *nw = is_q ? q_norm_w : k_norm_w;
    __shared__ float vals[ERGO_HEAD_DIM];
    __shared__ float inv_rms_s;

    vals[d] = bf16_to_f32(src[d]);
    __syncthreads();
    if (d == 0u) {
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < ERGO_HEAD_DIM; i++) {
            const double v = (double)vals[i];
            sum_sq += v * v;
        }
        inv_rms_s = 1.0f / sqrtf((float)(sum_sq / (double)ERGO_HEAD_DIM) + eps);
    }
    __syncthreads();

    /* QK-norm rounds to BF16 before RoPE (matching modeling_ergo.py:237-243). */
    const uint16_t normed_bf16 = f32_to_bf16_rne(vals[d] * inv_rms_s * nw[d]);
    uint16_t out_bf16 = normed_bf16;

    if (apply_rope) {
        vals[d] = bf16_to_f32(normed_bf16);
        __syncthreads();
        const uint32_t pair = d >> 1u;
        const float x0 = vals[pair * 2u];
        const float x1 = vals[pair * 2u + 1u];
        const float c = cos_half[(uint64_t)tok * (ERGO_HEAD_DIM / 2u) + pair];
        const float s = sin_half[(uint64_t)tok * (ERGO_HEAD_DIM / 2u) + pair];
        const float rot = (d & 1u) == 0u ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        out_bf16 = f32_to_bf16_rne(rot);
    }

    uint16_t *dst = is_q
                        ? (q_out + (uint64_t)tok * q_stride +
                           (uint64_t)h_idx * ERGO_HEAD_DIM)
                        : (k_out + (uint64_t)tok * kv_stride +
                           (uint64_t)(h_idx - q_heads) * ERGO_HEAD_DIM);
    dst[d] = out_bf16;
}

/* Grid: q_heads blocks (one per Q head), 256 threads/block. */
__global__ static void attention_decode_kernel(uint16_t       *out_bf16,
                                               const uint16_t *q_bf16,
                                               const uint16_t *k_cache,
                                               const uint16_t *v_cache,
                                               const uint16_t *k_cur,
                                               const uint16_t *v_cur,
                                               float          *scratch_scores,
                                               uint32_t        kv_capacity,
                                               uint32_t        kv_heads,
                                               int             is_global,
                                               uint64_t        q_pos)
{
    const uint32_t qh = blockIdx.x;
    const uint32_t kvh = qh / ERGO_KV_GROUPS;
    const uint32_t tid = threadIdx.x;
    const uint64_t kv_stride = (uint64_t)kv_heads * ERGO_HEAD_DIM;

    const uint64_t first_k =
        is_global ? 0u
                  : (q_pos >= (uint64_t)(ERGO_LOCAL_WINDOW - 1u)
                         ? (q_pos - (uint64_t)(ERGO_LOCAL_WINDOW - 1u))
                         : 0u);
    const uint64_t span = q_pos - first_k + 1u;
    float *scores = scratch_scores + (uint64_t)qh * span;

    __shared__ float q_s[ERGO_HEAD_DIM];
    __shared__ float red[ERGO_ROCM_THREADS];
    if (tid < ERGO_HEAD_DIM) {
        q_s[tid] = bf16_to_f32(q_bf16[(uint64_t)qh * ERGO_HEAD_DIM + tid]);
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf((float)ERGO_HEAD_DIM);

    /* Pass 1: Q·K scores (exact ascending d order per position). */
    float local_max = -INFINITY;
    for (uint64_t i = tid; i < span; i += blockDim.x) {
        const uint64_t k_pos = first_k + i;
        const uint16_t *k_tok =
            (k_pos == q_pos)
                ? k_cur
                : (k_cache +
                   (is_global ? k_pos : (k_pos % kv_capacity)) * kv_stride);
        const uint16_t *k_head = k_tok + (uint64_t)kvh * ERGO_HEAD_DIM;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < ERGO_HEAD_DIM; d++) {
            dot += q_s[d] * bf16_to_f32(k_head[d]);
        }
        const float s = dot * scale;
        scores[i] = s;
        if (s > local_max) {
            local_max = s;
        }
    }
    red[tid] = local_max;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w && red[tid + w] > red[tid]) {
            red[tid] = red[tid + w];
        }
        __syncthreads();
    }
    const float max_score = red[0];

    /* Pass 2: exp and parallel double-precision sum (fast at 128K, bit-exact
     * between decode and prefill). */
    __shared__ double sum_red[ERGO_ROCM_THREADS];
    double local_sum = 0.0;
    for (uint64_t i = tid; i < span; i += blockDim.x) {
        const float e = expf(scores[i] - max_score);
        scores[i] = e;
        local_sum += (double)e;
    }
    sum_red[tid] = local_sum;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w) {
            sum_red[tid] += sum_red[tid + w];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / (float)sum_red[0];

    /* Hoist BF16-rounded softmax probabilities (matching modeling_ergo.py:186). */
    for (uint64_t i = tid; i < span; i += blockDim.x) {
        scores[i] = bf16_to_f32(f32_to_bf16_rne(scores[i] * inv_sum));
    }
    __syncthreads();

    /* Pass 3: 16x-unrolled V weighted sum preserving exact ascending order. */
    if (tid < ERGO_HEAD_DIM) {
        float acc = 0.0f;
        uint64_t i = 0u;
        const uint64_t vec_end = span >= ERGO_VALUE_UNROLL
                                     ? (span - (span % ERGO_VALUE_UNROLL))
                                     : 0u;
        for (; i < vec_end; i += ERGO_VALUE_UNROLL) {
            float p_reg[ERGO_VALUE_UNROLL];
            float v_reg[ERGO_VALUE_UNROLL];
#pragma unroll
            for (uint32_t u = 0u; u < ERGO_VALUE_UNROLL; u++) {
                const uint64_t k_pos = first_k + i + u;
                const uint16_t *v_tok =
                    (k_pos == q_pos)
                        ? v_cur
                        : (v_cache +
                           (is_global ? k_pos : (k_pos % kv_capacity)) * kv_stride);
                p_reg[u] = scores[i + u];
                v_reg[u] = bf16_to_f32(v_tok[(uint64_t)kvh * ERGO_HEAD_DIM + tid]);
            }
#pragma unroll
            for (uint32_t u = 0u; u < ERGO_VALUE_UNROLL; u++) {
                acc += p_reg[u] * v_reg[u];
            }
        }
        for (; i < span; i++) {
            const uint64_t k_pos = first_k + i;
            const uint16_t *v_tok =
                (k_pos == q_pos)
                    ? v_cur
                    : (v_cache +
                       (is_global ? k_pos : (k_pos % kv_capacity)) * kv_stride);
            acc += scores[i] * bf16_to_f32(v_tok[(uint64_t)kvh * ERGO_HEAD_DIM + tid]);
        }
        out_bf16[(uint64_t)qh * ERGO_HEAD_DIM + tid] = f32_to_bf16_rne(acc);
    }
}

/* Grid: dim3(q_heads, batch_tokens), 256 threads/block. */
__global__ static void attention_prefill_kernel(uint16_t       *out_bf16,
                                                const uint16_t *q_bf16,
                                                const uint16_t *k_cache,
                                                const uint16_t *v_cache,
                                                const uint16_t *k_chunk,
                                                const uint16_t *v_chunk,
                                                float          *scratch_scores,
                                                uint64_t        score_stride,
                                                uint32_t        kv_capacity,
                                                uint32_t        q_heads,
                                                uint32_t        kv_heads,
                                                int             is_global,
                                                uint64_t        chunk_start,
                                                uint32_t        batch_offset)
{
    const uint32_t qh = blockIdx.x;
    const uint32_t tok_in_batch = blockIdx.y;
    const uint32_t tok = batch_offset + tok_in_batch;
    const uint32_t kvh = qh / ERGO_KV_GROUPS;
    const uint32_t tid = threadIdx.x;
    const uint64_t q_stride = (uint64_t)q_heads * ERGO_HEAD_DIM;
    const uint64_t kv_stride = (uint64_t)kv_heads * ERGO_HEAD_DIM;

    const uint64_t q_pos = chunk_start + (uint64_t)tok;
    const uint64_t first_k =
        is_global ? 0u
                  : (q_pos >= (uint64_t)(ERGO_LOCAL_WINDOW - 1u)
                         ? (q_pos - (uint64_t)(ERGO_LOCAL_WINDOW - 1u))
                         : 0u);
    const uint64_t span = q_pos - first_k + 1u;
    float *scores = scratch_scores +
                    ((uint64_t)tok_in_batch * q_heads + qh) * score_stride;

    __shared__ float q_s[ERGO_HEAD_DIM];
    __shared__ float red[ERGO_ROCM_THREADS];
    __shared__ double sum_red[ERGO_ROCM_THREADS];
    if (tid < ERGO_HEAD_DIM) {
        q_s[tid] = bf16_to_f32(
            q_bf16[(uint64_t)tok * q_stride + (uint64_t)qh * ERGO_HEAD_DIM + tid]);
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf((float)ERGO_HEAD_DIM);

    float local_max = -INFINITY;
    for (uint64_t i = tid; i < span; i += blockDim.x) {
        const uint64_t k_pos = first_k + i;
        const uint16_t *k_tok =
            (k_pos >= chunk_start)
                ? (k_chunk + (k_pos - chunk_start) * kv_stride)
                : (k_cache +
                   (is_global ? k_pos : (k_pos % kv_capacity)) * kv_stride);
        const uint16_t *k_head = k_tok + (uint64_t)kvh * ERGO_HEAD_DIM;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < ERGO_HEAD_DIM; d++) {
            dot += q_s[d] * bf16_to_f32(k_head[d]);
        }
        const float s = dot * scale;
        scores[i] = s;
        if (s > local_max) {
            local_max = s;
        }
    }
    red[tid] = local_max;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w && red[tid + w] > red[tid]) {
            red[tid] = red[tid + w];
        }
        __syncthreads();
    }
    const float max_score = red[0];

    double local_sum = 0.0;
    for (uint64_t i = tid; i < span; i += blockDim.x) {
        const float e = expf(scores[i] - max_score);
        scores[i] = e;
        local_sum += (double)e;
    }
    sum_red[tid] = local_sum;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w) {
            sum_red[tid] += sum_red[tid + w];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / (float)sum_red[0];

    for (uint64_t i = tid; i < span; i += blockDim.x) {
        scores[i] = bf16_to_f32(f32_to_bf16_rne(scores[i] * inv_sum));
    }
    __syncthreads();

    if (tid < ERGO_HEAD_DIM) {
        float acc = 0.0f;
        uint64_t i = 0u;
        const uint64_t vec_end = span >= ERGO_VALUE_UNROLL
                                     ? (span - (span % ERGO_VALUE_UNROLL))
                                     : 0u;
        for (; i < vec_end; i += ERGO_VALUE_UNROLL) {
            float p_reg[ERGO_VALUE_UNROLL];
            float v_reg[ERGO_VALUE_UNROLL];
#pragma unroll
            for (uint32_t u = 0u; u < ERGO_VALUE_UNROLL; u++) {
                const uint64_t k_pos = first_k + i + u;
                const uint16_t *v_tok =
                    (k_pos >= chunk_start)
                        ? (v_chunk + (k_pos - chunk_start) * kv_stride)
                        : (v_cache +
                           (is_global ? k_pos : (k_pos % kv_capacity)) * kv_stride);
                p_reg[u] = scores[i + u];
                v_reg[u] = bf16_to_f32(v_tok[(uint64_t)kvh * ERGO_HEAD_DIM + tid]);
            }
#pragma unroll
            for (uint32_t u = 0u; u < ERGO_VALUE_UNROLL; u++) {
                acc += p_reg[u] * v_reg[u];
            }
        }
        for (; i < span; i++) {
            const uint64_t k_pos = first_k + i;
            const uint16_t *v_tok =
                (k_pos >= chunk_start)
                    ? (v_chunk + (k_pos - chunk_start) * kv_stride)
                    : (v_cache +
                       (is_global ? k_pos : (k_pos % kv_capacity)) * kv_stride);
            acc += scores[i] * bf16_to_f32(v_tok[(uint64_t)kvh * ERGO_HEAD_DIM + tid]);
        }
        out_bf16[(uint64_t)tok * q_stride + (uint64_t)qh * ERGO_HEAD_DIM + tid] =
            f32_to_bf16_rne(acc);
    }
}

__global__ static void kv_write_chunk_kernel(uint16_t       *k_cache,
                                             uint16_t       *v_cache,
                                             const uint16_t *k_chunk,
                                             const uint16_t *v_chunk,
                                             uint32_t        kv_capacity,
                                             uint32_t        kv_heads,
                                             int             is_global,
                                             uint64_t        start_pos)
{
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t pos = start_pos + (uint64_t)tok;
    const uint64_t slot = is_global ? pos : (pos % (uint64_t)kv_capacity);
    const uint32_t elems = kv_heads * ERGO_HEAD_DIM;
    uint16_t *kd = k_cache + slot * elems;
    uint16_t *vd = v_cache + slot * elems;
    const uint16_t *ks = k_chunk + (uint64_t)tok * elems;
    const uint16_t *vs = v_chunk + (uint64_t)tok * elems;
    for (uint32_t i = tid; i < elems; i += blockDim.x) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

__global__ static void relu2_bf16_kernel(uint16_t       *out,
                                         const uint16_t *x,
                                         uint64_t        count)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float v = bf16_to_f32(x[i]);
        out[i] = f32_to_bf16_rne(v > 0.0f ? (v * v) : 0.0f);
    }
}

__global__ static void zero_f32_kernel(float *dst, uint64_t count)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = 0.0f;
    }
}

__global__ static void router_topk_kernel(uint32_t    *expert_ids,
                                          float       *expert_weights,
                                          const float *router_logits,
                                          const float *router_bias,
                                          uint32_t     num_experts,
                                          uint32_t     top_k,
                                          float        scaling_factor,
                                          int          round_weights_bf16)
{
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *logits = router_logits + (uint64_t)tok * num_experts;
    uint32_t *out_ids = expert_ids + (uint64_t)tok * top_k;
    float *out_w = expert_weights + (uint64_t)tok * top_k;

    __shared__ float s_scores[ERGO_ROUTED_EXPERTS_PER_LAYER];
    __shared__ float s_biased[ERGO_ROUTED_EXPERTS_PER_LAYER];
    __shared__ uint8_t s_chosen[ERGO_ROUTED_EXPERTS_PER_LAYER];
    __shared__ float s_max_val[ERGO_ROCM_THREADS];
    __shared__ uint32_t s_max_idx[ERGO_ROCM_THREADS];
    __shared__ uint32_t s_ids[ERGO_EXPERTS_PER_TOKEN];

    if (tid < num_experts) {
        const float s = 1.0f / (1.0f + expf(-logits[tid]));
        s_scores[tid] = s;
        s_biased[tid] = s + router_bias[tid];
        s_chosen[tid] = 0u;
    }
    __syncthreads();

    for (uint32_t k = 0u; k < top_k; k++) {
        float v = -INFINITY;
        uint32_t idx = UINT32_MAX;
        if (tid < num_experts && !s_chosen[tid]) {
            v = s_biased[tid];
            idx = tid;
        }
        s_max_val[tid] = v;
        s_max_idx[tid] = idx;
        __syncthreads();

        for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
            if (tid < w) {
                const uint32_t ri = s_max_idx[tid + w];
                const float rv = s_max_val[tid + w];
                const uint32_t li = s_max_idx[tid];
                const float lv = s_max_val[tid];
                if (ri != UINT32_MAX &&
                    (li == UINT32_MAX || rv > lv || (rv == lv && ri < li))) {
                    s_max_val[tid] = rv;
                    s_max_idx[tid] = ri;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            const uint32_t best = s_max_idx[0];
            s_chosen[best] = 1u;
            s_ids[k] = best;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        /* Sort selected IDs ascending for canonical expert accumulation order. */
        for (uint32_t i = 1u; i < top_k; i++) {
            const uint32_t key = s_ids[i];
            uint32_t j = i;
            while (j > 0u && s_ids[j - 1u] > key) {
                s_ids[j] = s_ids[j - 1u];
                j--;
            }
            s_ids[j] = key;
        }

        float sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; k++) {
            sum += s_scores[s_ids[k]];
        }
        const float denom = sum + 1e-20f;
        for (uint32_t k = 0u; k < top_k; k++) {
            out_ids[k] = s_ids[k];
            float w = (s_scores[s_ids[k]] / denom) * scaling_factor;
            if (round_weights_bf16) {
                w = bf16_to_f32(f32_to_bf16_rne(w));
            }
            out_w[k] = w;
        }
    }
}

__global__ static void expert_norm_accum_f32_kernel(float          *accum,
                                                    const uint16_t *expert_out,
                                                    const float    *norm_scale,
                                                    float           route_weight,
                                                    uint32_t        dim,
                                                    float           eps)
{
    const uint32_t tid = threadIdx.x;
    __shared__ double s_red[ERGO_ROCM_THREADS];
    const float inv_rms = block_inv_rms_bf16(expert_out, dim, eps, s_red);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        /* Match modeling_ergo.py:313 (cast normed expert output to BF16) + 364. */
        const float normed = bf16_to_f32(
            f32_to_bf16_rne(bf16_to_f32(expert_out[i]) * inv_rms * norm_scale[i]));
        accum[i] += normed * route_weight;
    }
}

__global__ static void shared_norm_add_bf16_kernel(uint16_t       *out,
                                                   const float    *routed_accum,
                                                   const uint16_t *shared_out,
                                                   const float    *shared_scale,
                                                   uint32_t        dim,
                                                   float           eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *ra = routed_accum + (uint64_t)row * dim;
    const uint16_t *so = shared_out + (uint64_t)row * dim;
    uint16_t *orow = out + (uint64_t)row * dim;
    __shared__ double s_red[ERGO_ROCM_THREADS];
    const float inv_rms = block_inv_rms_bf16(so, dim, eps, s_red);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float r_bf16 = bf16_to_f32(f32_to_bf16_rne(ra[i]));
        const float s_bf16 = bf16_to_f32(
            f32_to_bf16_rne(bf16_to_f32(so[i]) * inv_rms * shared_scale[i]));
        orow[i] = f32_to_bf16_rne(r_bf16 + s_bf16);
    }
}

/* Parallel 256-thread/row deterministic double-precision BF16 GEMV/GEMM.
 * Both gemv (gridDim.y == 1) and gemm (gridDim.y == num_tokens) execute this
 * exact same kernel, guaranteeing bit-exact prefill==decode parity while
 * saturating all CUs with coalesced 64-bit quad loads. */
__global__ static void ordered_bf16_gemm_f32_kernel(float          *out,
                                                    const uint16_t *weights,
                                                    const uint16_t *input,
                                                    uint32_t        rows,
                                                    uint32_t        cols)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint16_t *wr = weights + (uint64_t)row * cols;
    const uint16_t *in = input + (uint64_t)tok * cols;
    __shared__ double s_red[ERGO_ROCM_THREADS];

    double acc = 0.0;
    if ((cols & 3u) == 0u &&
        (((uintptr_t)wr | (uintptr_t)in) & 7u) == 0u) {
        const uint64_t *wq = (const uint64_t *)wr;
        const uint64_t *iq = (const uint64_t *)in;
        const uint32_t quads = cols >> 2u;
        for (uint32_t q = tid; q < quads; q += blockDim.x) {
            const uint64_t wv = wq[q];
            const uint64_t iv = iq[q];
            const uint32_t wl = (uint32_t)wv;
            const uint32_t wh = (uint32_t)(wv >> 32u);
            const uint32_t il = (uint32_t)iv;
            const uint32_t ih = (uint32_t)(iv >> 32u);
            acc += (double)(__uint_as_float((wl & 0x0000ffffu) << 16u) *
                            __uint_as_float((il & 0x0000ffffu) << 16u)) +
                   (double)(__uint_as_float(wl & 0xffff0000u) *
                            __uint_as_float(il & 0xffff0000u)) +
                   (double)(__uint_as_float((wh & 0x0000ffffu) << 16u) *
                            __uint_as_float((ih & 0x0000ffffu) << 16u)) +
                   (double)(__uint_as_float(wh & 0xffff0000u) *
                            __uint_as_float(ih & 0xffff0000u));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            acc += (double)(bf16_to_f32(wr[c]) * bf16_to_f32(in[c]));
        }
    }
    s_red[tid] = acc;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w) {
            s_red[tid] += s_red[tid + w];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out[(uint64_t)tok * rows + row] = (float)s_red[0];
    }
}

__global__ static void scatter_expert_slots_bf16_kernel(uint16_t       *dst_slots,
                                                        const uint16_t *src_rows,
                                                        const uint32_t *tok_ids,
                                                        const uint32_t *rank_ids,
                                                        uint32_t        top_k,
                                                        uint32_t        dim)
{
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tok = tok_ids[h];
    const uint32_t rank = rank_ids[h];
    uint16_t *dst = dst_slots + ((uint64_t)tok * top_k + rank) * dim;
    const uint16_t *src = src_rows + (uint64_t)h * dim;
    if ((dim & 7u) == 0u) {
        uint4 *d4 = (uint4 *)dst;
        const uint4 *s4 = (const uint4 *)src;
        const uint32_t n4 = dim >> 3u;
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (uint32_t i = tid; i < dim; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ static void experts_reduce_and_add_shared_bf16_kernel(
    uint16_t       *out_bf16,
    const uint16_t *expert_slots,
    const uint32_t *expert_ids,
    const float    *expert_weights,
    const float    *expert_norm_scales,
    const uint16_t *shared_out,
    const float    *shared_norm_scale,
    uint32_t        top_k,
    uint32_t        dim,
    float           eps)
{
    const uint32_t tok = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t tid = threadIdx.x;
    const uint16_t *tok_slots = expert_slots + (uint64_t)tok * top_k * dim;
    const uint32_t *tok_eids = expert_ids + (uint64_t)tok * top_k;
    const float *tok_ew = expert_weights + (uint64_t)tok * top_k;
    const uint16_t *so = shared_out + (uint64_t)tok * dim;
    uint16_t *orow = out_bf16 + (uint64_t)tok * dim;

    /* Compute all (top_k + 1) double-precision RMS sums in ONE fused reduction
     * pass (8 barriers total instead of 9 * 9 = 81!), preserving exact thread
     * stride order so inv_rms is bit-identical to block_inv_rms_bf16. */
    __shared__ double s_red[ERGO_EXPERTS_PER_TOKEN + 1u][ERGO_ROCM_THREADS];
    __shared__ float inv_rms_k[ERGO_EXPERTS_PER_TOKEN];
    __shared__ float shared_inv_rms_s;
    __shared__ uint32_t eids_s[ERGO_EXPERTS_PER_TOKEN];
    __shared__ float ew_s[ERGO_EXPERTS_PER_TOKEN];

    if (tid < top_k) {
        eids_s[tid] = tok_eids[tid];
        ew_s[tid] = tok_ew[tid];
    }

    double local[ERGO_EXPERTS_PER_TOKEN + 1u];
    for (uint32_t k = 0u; k <= top_k; k++) {
        local[k] = 0.0;
    }
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        for (uint32_t k = 0u; k < top_k; k++) {
            const double v = (double)bf16_to_f32(tok_slots[(uint64_t)k * dim + i]);
            local[k] += v * v;
        }
        const double sv = (double)bf16_to_f32(so[i]);
        local[top_k] += sv * sv;
    }
    for (uint32_t k = 0u; k <= top_k; k++) {
        s_red[k][tid] = local[k];
    }
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w) {
            for (uint32_t k = 0u; k <= top_k; k++) {
                s_red[k][tid] += s_red[k][tid + w];
            }
        }
        __syncthreads();
    }
    if (tid < top_k) {
        inv_rms_k[tid] = 1.0f / sqrtf((float)(s_red[tid][0] / (double)dim) + eps);
    } else if (tid == top_k) {
        shared_inv_rms_s = 1.0f / sqrtf((float)(s_red[top_k][0] / (double)dim) + eps);
    }
    __syncthreads();

    const float shared_inv_rms = shared_inv_rms_s;
    const uint32_t slice = (dim + n_splits - 1u) / n_splits;
    const uint32_t start = split * slice;
    const uint32_t end = (start + slice < dim) ? (start + slice) : dim;

    for (uint32_t i = start + tid; i < end; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < top_k; k++) {
            const uint32_t eid = eids_s[k];
            const float x = bf16_to_f32(tok_slots[(uint64_t)k * dim + i]);
            const float sc = expert_norm_scales[(uint64_t)eid * dim + i];
            const float normed = bf16_to_f32(f32_to_bf16_rne(x * inv_rms_k[k] * sc));
            acc += normed * ew_s[k];
        }
        const float r_bf16 = bf16_to_f32(f32_to_bf16_rne(acc));
        const float s_bf16 = bf16_to_f32(
            f32_to_bf16_rne(bf16_to_f32(so[i]) * shared_inv_rms * shared_norm_scale[i]));
        orow[i] = f32_to_bf16_rne(r_bf16 + s_bf16);
    }
}

__global__ static void argmax_f32_kernel(uint32_t    *out_id,
                                         float       *out_val,
                                         const float *logits,
                                         uint32_t     count)
{
    const uint32_t tid = threadIdx.x;
    __shared__ float s_val[ERGO_ROCM_THREADS];
    __shared__ uint32_t s_id[ERGO_ROCM_THREADS];

    float best_v = -INFINITY;
    uint32_t best_i = UINT32_MAX;
    for (uint32_t i = tid; i < count; i += blockDim.x) {
        const float v = logits[i];
        if (best_i == UINT32_MAX || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_id[tid] = best_i;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2u; w > 0u; w >>= 1u) {
        if (tid < w) {
            const float rv = s_val[tid + w];
            const uint32_t ri = s_id[tid + w];
            const float lv = s_val[tid];
            const uint32_t li = s_id[tid];
            if (ri != UINT32_MAX &&
                (li == UINT32_MAX || rv > lv || (rv == lv && ri < li))) {
                s_val[tid] = rv;
                s_id[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *out_id = s_id[0];
        if (out_val) {
            *out_val = s_val[0];
        }
    }
}

/* ---- C entry points ---- */

extern "C" bool ergo_rocm_rmsnorm_f32(float       *out_f32,
                                      const float *x_f32,
                                      const float *weight_f32,
                                      uint32_t     rows,
                                      uint32_t     dim,
                                      float        eps,
                                      void        *stream)
{
    if (!out_f32 || !x_f32 || !weight_f32 || rows == 0u || dim == 0u) return false;
    hipLaunchKernelGGL(rmsnorm_f32_kernel, dim3(rows), dim3(ERGO_ROCM_THREADS),
                       0, (hipStream_t)stream, out_f32, x_f32, weight_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_rmsnorm_f32_to_bf16(uint16_t    *out_bf16,
                                              const float *x_f32,
                                              const float *weight_f32,
                                              uint32_t     rows,
                                              uint32_t     dim,
                                              float        eps,
                                              void        *stream)
{
    if (!out_bf16 || !x_f32 || !weight_f32 || rows == 0u || dim == 0u) return false;
    hipLaunchKernelGGL(rmsnorm_f32_to_bf16_kernel, dim3(rows),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       out_bf16, x_f32, weight_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_post_norm_residual_blend(float          *residual_f32,
                                                   const uint16_t *branch_bf16,
                                                   const float    *post_norm_w_f32,
                                                   const float    *branch_coeff_f32,
                                                   const float    *residual_coeff_f32,
                                                   uint32_t        rows,
                                                   uint32_t        dim,
                                                   float           eps,
                                                   void           *stream)
{
    if (!residual_f32 || !branch_bf16 || !post_norm_w_f32 ||
        !branch_coeff_f32 || !residual_coeff_f32 || rows == 0u || dim == 0u) {
        return false;
    }
    hipLaunchKernelGGL(post_norm_residual_blend_kernel, dim3(rows),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       residual_f32, branch_bf16, post_norm_w_f32,
                       branch_coeff_f32, residual_coeff_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_qkv_norm_rope_tp(uint16_t       *q_out,
                                           uint16_t       *k_out,
                                           uint16_t       *v_out,
                                           const uint16_t *qkv_in,
                                           const float    *q_norm_w,
                                           const float    *k_norm_w,
                                           const float    *cos_half,
                                           const float    *sin_half,
                                           bool            apply_rope,
                                           uint32_t        num_tokens,
                                           uint32_t        q_heads,
                                           uint32_t        kv_heads,
                                           float           eps,
                                           void           *stream)
{
    if (!q_out || !k_out || !v_out || !qkv_in || !q_norm_w || !k_norm_w ||
        num_tokens == 0u || q_heads == 0u || kv_heads == 0u ||
        (apply_rope && (!cos_half || !sin_half))) {
        return false;
    }
    const uint32_t total_heads = q_heads + 2u * kv_heads;
    hipLaunchKernelGGL(qkv_norm_rope_kernel, dim3(total_heads, num_tokens),
                       dim3(ERGO_HEAD_DIM), 0, (hipStream_t)stream,
                       q_out, k_out, v_out, qkv_in, q_norm_w, k_norm_w,
                       cos_half, sin_half, q_heads, kv_heads,
                       apply_rope ? 1 : 0, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_qkv_norm_rope(uint16_t       *q_out,
                                        uint16_t       *k_out,
                                        uint16_t       *v_out,
                                        const uint16_t *qkv_in,
                                        const float    *q_norm_w,
                                        const float    *k_norm_w,
                                        const float    *cos_half,
                                        const float    *sin_half,
                                        bool            apply_rope,
                                        uint32_t        num_tokens,
                                        float           eps,
                                        void           *stream)
{
    return ergo_rocm_qkv_norm_rope_tp(q_out, k_out, v_out, qkv_in, q_norm_w,
                                      k_norm_w, cos_half, sin_half, apply_rope,
                                      num_tokens, ERGO_ATTENTION_HEADS,
                                      ERGO_KV_HEADS, eps, stream);
}

extern "C" bool ergo_rocm_attention_decode_tp(uint16_t       *out_bf16,
                                              const uint16_t *q_bf16,
                                              const uint16_t *k_cache,
                                              const uint16_t *v_cache,
                                              const uint16_t *k_cur,
                                              const uint16_t *v_cur,
                                              float          *scratch_scores,
                                              uint32_t        kv_capacity,
                                              uint32_t        q_heads,
                                              uint32_t        kv_heads,
                                              bool            is_global,
                                              uint64_t        q_pos,
                                              void           *stream)
{
    if (!out_bf16 || !q_bf16 || !k_cur || !v_cur || !scratch_scores ||
        kv_capacity == 0u || q_heads == 0u || kv_heads == 0u ||
        (q_pos > 0u && (!k_cache || !v_cache))) {
        return false;
    }
    hipLaunchKernelGGL(attention_decode_kernel, dim3(q_heads),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       out_bf16, q_bf16, k_cache, v_cache, k_cur, v_cur,
                       scratch_scores, kv_capacity, kv_heads,
                       is_global ? 1 : 0, q_pos);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_attention_decode(uint16_t       *out_bf16,
                                           const uint16_t *q_bf16,
                                           const uint16_t *k_cache,
                                           const uint16_t *v_cache,
                                           const uint16_t *k_cur,
                                           const uint16_t *v_cur,
                                           float          *scratch_scores,
                                           uint32_t        kv_capacity,
                                           bool            is_global,
                                           uint64_t        q_pos,
                                           void           *stream)
{
    return ergo_rocm_attention_decode_tp(out_bf16, q_bf16, k_cache, v_cache,
                                         k_cur, v_cur, scratch_scores,
                                         kv_capacity, ERGO_ATTENTION_HEADS,
                                         ERGO_KV_HEADS, is_global, q_pos, stream);
}

extern "C" bool ergo_rocm_attention_prefill_tp(uint16_t       *out_bf16,
                                               const uint16_t *q_bf16,
                                               const uint16_t *k_cache,
                                               const uint16_t *v_cache,
                                               const uint16_t *k_chunk,
                                               const uint16_t *v_chunk,
                                               float          *scratch_scores,
                                               uint64_t        scratch_floats,
                                               uint32_t        kv_capacity,
                                               uint32_t        q_heads,
                                               uint32_t        kv_heads,
                                               bool            is_global,
                                               uint64_t        start_pos,
                                               uint32_t        num_tokens,
                                               void           *stream)
{
    if (!out_bf16 || !q_bf16 || !k_chunk || !v_chunk || !scratch_scores ||
        kv_capacity == 0u || q_heads == 0u || kv_heads == 0u || num_tokens == 0u ||
        (start_pos > 0u && (!k_cache || !v_cache))) {
        return false;
    }
    const uint64_t last_pos = start_pos + (uint64_t)num_tokens - 1u;
    const uint64_t max_span =
        is_global ? (last_pos + 1u)
                  : ((last_pos + 1u) < (uint64_t)ERGO_LOCAL_WINDOW
                         ? (last_pos + 1u)
                         : (uint64_t)ERGO_LOCAL_WINDOW);
    const uint64_t floats_per_tok = (uint64_t)q_heads * max_span;
    if (floats_per_tok == 0u || scratch_floats < floats_per_tok) {
        return false;
    }
    uint32_t sub_batch = (uint32_t)(scratch_floats / floats_per_tok);
    if (sub_batch == 0u) sub_batch = 1u;
    if (sub_batch > num_tokens) sub_batch = num_tokens;

    for (uint32_t off = 0u; off < num_tokens; off += sub_batch) {
        const uint32_t cnt = (num_tokens - off < sub_batch)
                                 ? (num_tokens - off)
                                 : sub_batch;
        hipLaunchKernelGGL(attention_prefill_kernel,
                           dim3(q_heads, cnt),
                           dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                           out_bf16, q_bf16, k_cache, v_cache, k_chunk, v_chunk,
                           scratch_scores, max_span, kv_capacity, q_heads,
                           kv_heads, is_global ? 1 : 0, start_pos, off);
        if (hipGetLastError() != hipSuccess) {
            return false;
        }
    }
    return true;
}

extern "C" bool ergo_rocm_attention_prefill(uint16_t       *out_bf16,
                                            const uint16_t *q_bf16,
                                            const uint16_t *k_cache,
                                            const uint16_t *v_cache,
                                            const uint16_t *k_chunk,
                                            const uint16_t *v_chunk,
                                            float          *scratch_scores,
                                            uint64_t        scratch_floats,
                                            uint32_t        kv_capacity,
                                            bool            is_global,
                                            uint64_t        start_pos,
                                            uint32_t        num_tokens,
                                            void           *stream)
{
    return ergo_rocm_attention_prefill_tp(out_bf16, q_bf16, k_cache, v_cache,
                                          k_chunk, v_chunk, scratch_scores,
                                          scratch_floats, kv_capacity,
                                          ERGO_ATTENTION_HEADS, ERGO_KV_HEADS,
                                          is_global, start_pos, num_tokens, stream);
}

extern "C" bool ergo_rocm_kv_write_chunk_tp(uint16_t       *k_cache,
                                            uint16_t       *v_cache,
                                            const uint16_t *k_chunk,
                                            const uint16_t *v_chunk,
                                            uint32_t        kv_capacity,
                                            uint32_t        kv_heads,
                                            bool            is_global,
                                            uint64_t        start_pos,
                                            uint32_t        num_tokens,
                                            void           *stream)
{
    if (!k_cache || !v_cache || !k_chunk || !v_chunk ||
        kv_capacity == 0u || kv_heads == 0u || num_tokens == 0u) {
        return false;
    }
    if (is_global && start_pos + (uint64_t)num_tokens > (uint64_t)kv_capacity) {
        return false;
    }
    hipLaunchKernelGGL(kv_write_chunk_kernel, dim3(num_tokens),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       k_cache, v_cache, k_chunk, v_chunk, kv_capacity,
                       kv_heads, is_global ? 1 : 0, start_pos);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_kv_write_chunk(uint16_t       *k_cache,
                                         uint16_t       *v_cache,
                                         const uint16_t *k_chunk,
                                         const uint16_t *v_chunk,
                                         uint32_t        kv_capacity,
                                         bool            is_global,
                                         uint64_t        start_pos,
                                         uint32_t        num_tokens,
                                         void           *stream)
{
    return ergo_rocm_kv_write_chunk_tp(k_cache, v_cache, k_chunk, v_chunk,
                                       kv_capacity, ERGO_KV_HEADS, is_global,
                                       start_pos, num_tokens, stream);
}

extern "C" bool ergo_rocm_relu2_bf16(uint16_t       *out_bf16,
                                     const uint16_t *x_bf16,
                                     uint64_t        count,
                                     void           *stream)
{
    if (!out_bf16 || !x_bf16 || count == 0u) return false;
    const uint32_t blocks = (uint32_t)((count + ERGO_ROCM_THREADS - 1u) /
                                       ERGO_ROCM_THREADS);
    hipLaunchKernelGGL(relu2_bf16_kernel, dim3(blocks), dim3(ERGO_ROCM_THREADS),
                       0, (hipStream_t)stream, out_bf16, x_bf16, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_zero_f32(float *dst, uint64_t count, void *stream)
{
    if (!dst || count == 0u) return false;
    const uint32_t blocks = (uint32_t)((count + ERGO_ROCM_THREADS - 1u) /
                                       ERGO_ROCM_THREADS);
    hipLaunchKernelGGL(zero_f32_kernel, dim3(blocks), dim3(ERGO_ROCM_THREADS),
                       0, (hipStream_t)stream, dst, count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_router_topk(uint32_t    *expert_ids,
                                      float       *expert_weights,
                                      const float *router_logits,
                                      const float *router_bias,
                                      uint32_t     num_tokens,
                                      uint32_t     num_experts,
                                      uint32_t     top_k,
                                      float        scaling_factor,
                                      bool         round_weights_bf16,
                                      void        *stream)
{
    if (!expert_ids || !expert_weights || !router_logits || !router_bias ||
        num_tokens == 0u || num_experts == 0u ||
        num_experts > ERGO_ROUTED_EXPERTS_PER_LAYER ||
        top_k == 0u || top_k > ERGO_EXPERTS_PER_TOKEN) {
        return false;
    }
    hipLaunchKernelGGL(router_topk_kernel, dim3(num_tokens),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       expert_ids, expert_weights, router_logits, router_bias,
                       num_experts, top_k, scaling_factor,
                       round_weights_bf16 ? 1 : 0);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_expert_norm_accum_f32(float          *accum_f32,
                                                const uint16_t *expert_out_bf16,
                                                const float    *expert_norm_scale_f32,
                                                float           route_weight,
                                                uint32_t        dim,
                                                float           eps,
                                                void           *stream)
{
    if (!accum_f32 || !expert_out_bf16 || !expert_norm_scale_f32 || dim == 0u) {
        return false;
    }
    hipLaunchKernelGGL(expert_norm_accum_f32_kernel, dim3(1u),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       accum_f32, expert_out_bf16, expert_norm_scale_f32,
                       route_weight, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_shared_norm_add_bf16(uint16_t       *out_bf16,
                                               const float    *routed_accum_f32,
                                               const uint16_t *shared_out_bf16,
                                               const float    *shared_norm_scale_f32,
                                               uint32_t        rows,
                                               uint32_t        dim,
                                               float           eps,
                                               void           *stream)
{
    if (!out_bf16 || !routed_accum_f32 || !shared_out_bf16 ||
        !shared_norm_scale_f32 || rows == 0u || dim == 0u) {
        return false;
    }
    hipLaunchKernelGGL(shared_norm_add_bf16_kernel, dim3(rows),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       out_bf16, routed_accum_f32, shared_out_bf16,
                       shared_norm_scale_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_ordered_bf16_gemv_f32(float          *out_f32,
                                                const uint16_t *weights_bf16,
                                                const uint16_t *input_bf16,
                                                uint32_t        rows,
                                                uint32_t        cols,
                                                void           *stream)
{
    if (!out_f32 || !weights_bf16 || !input_bf16 || rows == 0u || cols == 0u) {
        return false;
    }
    hipLaunchKernelGGL(ordered_bf16_gemm_f32_kernel, dim3(rows, 1u),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       out_f32, weights_bf16, input_bf16, rows, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_ordered_bf16_gemm_f32(float          *out_f32,
                                                const uint16_t *weights_bf16,
                                                const uint16_t *input_bf16,
                                                uint32_t        num_tokens,
                                                uint32_t        rows,
                                                uint32_t        cols,
                                                void           *stream)
{
    if (!out_f32 || !weights_bf16 || !input_bf16 ||
        num_tokens == 0u || rows == 0u || cols == 0u) {
        return false;
    }
    hipLaunchKernelGGL(ordered_bf16_gemm_f32_kernel, dim3(rows, num_tokens),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       out_f32, weights_bf16, input_bf16, rows, cols);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_scatter_expert_slots_bf16(uint16_t       *dst_slots,
                                                    const uint16_t *src_rows,
                                                    const uint32_t *tok_ids,
                                                    const uint32_t *rank_ids,
                                                    uint32_t        hit_count,
                                                    uint32_t        top_k,
                                                    uint32_t        dim,
                                                    void           *stream)
{
    if (!dst_slots || !src_rows || !tok_ids || !rank_ids ||
        hit_count == 0u || top_k == 0u || dim == 0u) {
        return false;
    }
    hipLaunchKernelGGL(scatter_expert_slots_bf16_kernel, dim3(hit_count),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       dst_slots, src_rows, tok_ids, rank_ids, top_k, dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_experts_reduce_and_add_shared_bf16(
    uint16_t       *out_bf16,
    const uint16_t *expert_slots_bf16,
    const uint32_t *expert_ids,
    const float    *expert_weights,
    const float    *expert_norm_scales_f32,
    const uint16_t *shared_out_bf16,
    const float    *shared_norm_scale_f32,
    uint32_t        num_tokens,
    uint32_t        top_k,
    uint32_t        dim,
    float           eps,
    void           *stream)
{
    if (!out_bf16 || !expert_slots_bf16 || !expert_ids || !expert_weights ||
        !expert_norm_scales_f32 || !shared_out_bf16 || !shared_norm_scale_f32 ||
        num_tokens == 0u || top_k == 0u || top_k > ERGO_EXPERTS_PER_TOKEN ||
        dim == 0u) {
        return false;
    }
    const uint32_t splits = (num_tokens <= 4u && dim >= 2048u) ? 8u : 1u;
    hipLaunchKernelGGL(experts_reduce_and_add_shared_bf16_kernel,
                       dim3(num_tokens, splits), dim3(ERGO_ROCM_THREADS), 0,
                       (hipStream_t)stream, out_bf16, expert_slots_bf16,
                       expert_ids, expert_weights, expert_norm_scales_f32,
                       shared_out_bf16, shared_norm_scale_f32, top_k, dim, eps);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_argmax_f32(uint32_t    *out_id,
                                     float       *out_val,
                                     const float *logits,
                                     uint32_t     count,
                                     void        *stream)
{
    if (!out_id || !logits || count == 0u) {
        return false;
    }
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(1u), dim3(ERGO_ROCM_THREADS), 0,
                       (hipStream_t)stream, out_id, out_val, logits, count);
    return hipGetLastError() == hipSuccess;
}

/* ---- RDNA 3.5 (gfx1151) WMMA 16x16x16 BF16->F32 Prefill GEMMs ---- */

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__)
#define ERGO_HAVE_GFX11_WMMA 1
#endif

namespace {

typedef __bf16 ergo_bf16_t;
typedef ergo_bf16_t ergo_bf16x16_t __attribute__((ext_vector_type(16)));
typedef float ergo_f32x8_t __attribute__((ext_vector_type(8)));

__device__ __constant__ uint16_t kErgoFp4Bf16Lut[16] = {
    0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
    0x8000, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0
};

__device__ __constant__ float kErgoFp4WmmaF32Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static __device__ __forceinline__ uint16_t ergo_fp4_scaled_bf16(uint8_t nib,
                                                                int32_t exp_delta_shifted)
{
    const uint16_t u = kErgoFp4Bf16Lut[nib];
    if ((u & 0x7fffu) == 0u) return u;
    int32_t mag = (int32_t)(u & 0x7fffu) + exp_delta_shifted;
    if (mag <= 0x007f) return (uint16_t)(u & 0x8000u);
    if (mag >= 0x7f80) mag = 0x7f7f;
    return (uint16_t)((u & 0x8000u) | (uint16_t)mag);
}

/* Pure-VALU zero-memory, zero-ds_bpermute FP4 E2M1 -> BF16 conversion!
 * Proven 100.000% bit-exact across all 4,000 (nib, sc_u8) pairs in [0..15] x [2..251]:
 *   base_exp = (sc_u8 - 1) << 7;
 *   m = nib & 7; mag = m ? (base_exp + (m > 1 ? (m << 6) : 0)) : 0;
 *   bf16 = ((nib & 8) << 12) | mag. */
static __device__ __forceinline__ uint32_t ergo_fp4_nib_to_bf16_valu(uint32_t nib, uint32_t base_exp)
{
    const uint32_t m = nib & 7u;
    const uint32_t mag = m ? (base_exp + ((m > 1u) ? (m << 6) : 0u)) : 0u;
    return ((nib & 8u) << 12) | mag;
}

static __device__ __forceinline__ uint32_t ergo_fp4_pair_to_bf16x2_valu(uint8_t byte, uint32_t base_exp)
{
    const uint32_t lo = ergo_fp4_nib_to_bf16_valu(byte & 0xfu, base_exp);
    const uint32_t hi = ergo_fp4_nib_to_bf16_valu(byte >> 4,   base_exp);
    return lo | (hi << 16);
}

static __device__ __forceinline__ uint16_t ergo_fp4_scaled_bf16_valu(uint32_t nib, int32_t exp_delta_shifted)
{
    const uint32_t m = nib & 7u;
    if (m == 0u) return (uint16_t)((nib & 8u) << 12);
    const uint32_t base_u = 0x3f00u + ((m > 1u) ? (m << 6) : 0u);
    int32_t mag = (int32_t)base_u + exp_delta_shifted;
    if (mag <= 0x007f) return (uint16_t)((nib & 8u) << 12);
    if (mag >= 0x7f80) mag = 0x7f7f;
    return (uint16_t)(((nib & 8u) << 12) | (uint32_t)mag);
}

/* Branchless FP4->BF16 pair conversion (mathematically bit-identical to
 * ergo_fp4_scaled_bf16 for all 2 <= sc_u8 <= 251 because FP4 magnitudes have
 * <=2 mantissa bits and e8m0 is a pure power of 2, leaving low 16 bits == 0). */
static __device__ __forceinline__ uint32_t ergo_fp4_pair_to_bf16x2_fast(uint8_t byte, float sc_f)
{
    const float a = kErgoFp4WmmaF32Lut[byte & 0xfu] * sc_f;
    const float b = kErgoFp4WmmaF32Lut[byte >> 4]   * sc_f;
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}

static __device__ __forceinline__ ergo_bf16x16_t ergo_load_bf16x16_lds(const ergo_bf16_t *p)
{
    ergo_bf16x16_t v;
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = p[i];
    return v;
}

static __device__ __forceinline__ ergo_bf16x16_t ergo_load_bf16x16_lds_vec(const ergo_bf16_t *p)
{
    const uint4 *u = (const uint4 *)p;
    uint4 v[2] = {u[0], u[1]};
    ergo_bf16x16_t out;
    memcpy(&out, v, sizeof(out));
    return out;
}

__global__ __launch_bounds__(128)
void q8_128_wmma_64x64_k64_kernel(uint16_t       *out,
                                  const int8_t   *q8,
                                  const float    *scales,
                                  const uint16_t *input,
                                  uint32_t        M,
                                  uint32_t        N,
                                  uint32_t        K)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[64][72];
    __shared__ __align__(16) ergo_bf16_t smB[64][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;
    const uint32_t wx = wid & 1u;
    const uint32_t m_blk = blockIdx.x * 64u;
    const uint32_t n_blk = blockIdx.y * 64u;
    if (m_blk >= M || n_blk >= N) return;

    ergo_f32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const uint32_t blocks_k = K >> 7;
    const uint32_t ld_row = tid >> 1;
    const uint32_t ld_col = (tid & 1u) << 5;
    const uint32_t gm_row = m_blk + ld_row;
    const uint32_t gn_row = n_blk + ld_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);

    for (uint32_t b = 0u; b < blocks_k; ++b) {
        const float sc = gn_ok ? scales[(size_t)gn_row * blocks_k + b] : 0.0f;
        const uint32_t k_blk = b << 7;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 128u; ks += 64u) {
            const uint32_t k0 = k_blk + ks + ld_col;
            if (gm_ok) {
                const uint4 *src = (const uint4 *)(input + (size_t)gm_row * K + k0);
                uint4 *dst = (uint4 *)&smA[ld_row][ld_col];
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            } else {
                uint4 *dst = (uint4 *)&smA[ld_row][ld_col];
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn_ok) {
                const uint4 *wsrc = (const uint4 *)(q8 + (size_t)gn_row * K + k0);
                const uint4 w0 = wsrc[0], w1 = wsrc[1];
                const int8_t *p0 = (const int8_t *)&w0;
                const int8_t *p1 = (const int8_t *)&w1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    smB[ld_row][ld_col + i]      = (ergo_bf16_t)((float)p0[i] * sc);
                    smB[ld_row][ld_col + 16 + i] = (ergo_bf16_t)((float)p1[i] * sc);
                }
            } else {
                uint4 *dst = (uint4 *)&smB[ld_row][ld_col];
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                ergo_bf16x16_t a_f[2], b_f[2];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    a_f[im] = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + im * 16u + sub][kk]);
                }
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    b_f[in] = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + in * 16u + sub][kk]);
                }
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    #pragma unroll
                    for (int in = 0; in < 2; ++in) {
                        acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            b_f[in], a_f[im], acc[im][in]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t n_base = n_blk + wx * 32u + in * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) {
                        out[(size_t)m_row * N + c] = f32_to_bf16_rne(acc[im][in][i]);
                    }
                }
            }
        }
    }
#else
    (void)out; (void)q8; (void)scales; (void)input; (void)M; (void)N; (void)K;
#endif
}

/* 100% bit-exact Q8_128 WMMA 128x64 k64 (8 waves = 256 threads, 2x2 WMMA/wave, M-fastest L2 weight reuse). */
__global__ __launch_bounds__(256)
void q8_128_wmma_128x64_k64_w8_kernel(uint16_t       *out,
                                      const int8_t   *q8,
                                      const float    *scales,
                                      const uint16_t *input,
                                      uint32_t        M,
                                      uint32_t        N,
                                      uint32_t        K)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[128][72];
    __shared__ __align__(16) ergo_bf16_t smB[64][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;  /* 0..3 -> 128 M rows */
    const uint32_t wx = wid & 1u;  /* 0..1 ->  64 N cols */
    const uint32_t m_blk = blockIdx.x * 128u;
    const uint32_t n_blk = blockIdx.y * 64u;
    if (m_blk >= M || n_blk >= N) return;

    ergo_f32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const uint32_t blocks_k = K >> 7;
    const uint32_t a_row = tid >> 1;         /* 0..127 */
    const uint32_t a_col = (tid & 1u) << 5;  /* 0 or 32 */
    const uint32_t b_row = tid >> 2;         /* 0..63 */
    const uint32_t b_col = (tid & 3u) << 4;  /* 0, 16, 32, 48 */
    const uint32_t gm_row = m_blk + a_row;
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);

    for (uint32_t b = 0u; b < blocks_k; ++b) {
        const float sc = gn_ok ? scales[(size_t)gn_row * blocks_k + b] : 0.0f;
        const uint32_t k_blk = b << 7;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 128u; ks += 64u) {
            const uint32_t ak0 = k_blk + ks + a_col;
            if (gm_ok) {
                const uint4 *src = (const uint4 *)(input + (size_t)gm_row * K + ak0);
                uint4 *dst = (uint4 *)&smA[a_row][a_col];
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            } else {
                uint4 *dst = (uint4 *)&smA[a_row][a_col];
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            const uint32_t bk0 = k_blk + ks + b_col;
            if (gn_ok) {
                const uint4 w0 = *(const uint4 *)(q8 + (size_t)gn_row * K + bk0);
                const int8_t *p0 = (const int8_t *)&w0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    smB[b_row][b_col + i] = (ergo_bf16_t)((float)p0[i] * sc);
                }
            } else {
                uint4 *dst = (uint4 *)&smB[b_row][b_col];
                dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                ergo_bf16x16_t a_f[2], b_f[2];
                a_f[0] = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + sub][kk]);
                a_f[1] = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + 16u + sub][kk]);
                b_f[0] = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + sub][kk]);
                b_f[1] = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + 16u + sub][kk]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[0], a_f[0], acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[1], a_f[0], acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[0], a_f[1], acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[1], a_f[1], acc[1][1]);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t n_base = n_blk + wx * 32u + in * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) {
                        out[(size_t)m_row * N + c] = f32_to_bf16_rne(acc[im][in][i]);
                    }
                }
            }
        }
    }
#else
    (void)out; (void)q8; (void)scales; (void)input; (void)M; (void)N; (void)K;
#endif
}

/* 100% bit-exact Q8_128 WMMA 128x128 k64 (8 waves = 256 threads, 2x4 WMMA/wave, M-fastest L2 weight reuse). */
__global__ __launch_bounds__(256)
void q8_128_wmma_128x128_k64_w8_kernel(uint16_t       *out,
                                       const int8_t   *q8,
                                       const float    *scales,
                                       const uint16_t *input,
                                       uint32_t        M,
                                       uint32_t        N,
                                       uint32_t        K)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[128][72];
    __shared__ __align__(16) ergo_bf16_t smB[128][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;  /* 0..3 -> 128 M rows (2x16 each) */
    const uint32_t wx = wid & 1u;  /* 0..1 -> 128 N cols (4x16 each) */
    const uint32_t m_blk = blockIdx.x * 128u;
    const uint32_t n_blk = blockIdx.y * 128u;
    if (m_blk >= M || n_blk >= N) return;

    ergo_f32x8_t acc[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const uint32_t blocks_k = K >> 7;
    const uint32_t ld_row = tid >> 1;         /* 0..127 */
    const uint32_t ld_col = (tid & 1u) << 5;  /* 0 or 32 */
    const uint32_t gm_row = m_blk + ld_row;
    const uint32_t gn_row = n_blk + ld_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);

    for (uint32_t b = 0u; b < blocks_k; ++b) {
        const float sc = gn_ok ? scales[(size_t)gn_row * blocks_k + b] : 0.0f;
        const uint32_t k_blk = b << 7;

        #pragma nounroll
        for (uint32_t ks = 0u; ks < 128u; ks += 64u) {
            const uint32_t k0 = k_blk + ks + ld_col;
            if (gm_ok) {
                const uint4 *src = (const uint4 *)(input + (size_t)gm_row * K + k0);
                uint4 *dst = (uint4 *)&smA[ld_row][ld_col];
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            } else {
                uint4 *dst = (uint4 *)&smA[ld_row][ld_col];
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn_ok) {
                const uint4 *wsrc = (const uint4 *)(q8 + (size_t)gn_row * K + k0);
                const uint4 w0 = wsrc[0], w1 = wsrc[1];
                const int8_t *p0 = (const int8_t *)&w0;
                const int8_t *p1 = (const int8_t *)&w1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    smB[ld_row][ld_col + i]      = (ergo_bf16_t)((float)p0[i] * sc);
                    smB[ld_row][ld_col + 16 + i] = (ergo_bf16_t)((float)p1[i] * sc);
                }
            } else {
                uint4 *dst = (uint4 *)&smB[ld_row][ld_col];
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            #pragma nounroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                const ergo_bf16x16_t a0 = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + sub][kk]);
                const ergo_bf16x16_t a1 = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + 16u + sub][kk]);
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const ergo_bf16x16_t b_f = ergo_load_bf16x16_lds_vec(&smB[wx * 64u + in * 16u + sub][kk]);
                    acc[0][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f, a0, acc[0][in]);
                    acc[1][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f, a1, acc[1][in]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const uint32_t n_base = n_blk + wx * 64u + in * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) {
                        out[(size_t)m_row * N + c] = f32_to_bf16_rne(acc[im][in][i]);
                    }
                }
            }
        }
    }
#else
    (void)out; (void)q8; (void)scales; (void)input; (void)M; (void)N; (void)K;
#endif
}

/* 100% bit-exact gfx1151 MXFP4 WMMA 64x128 k64 (8 waves = 256 threads, 2x2 WMMA/wave). */
__global__ __launch_bounds__(256)
void mxfp4_wmma_64x128_k64_w8_kernel(uint16_t       *out,
                                     const uint8_t  *packed,
                                     const uint8_t  *scales,
                                     const uint16_t *input,
                                     uint32_t        M,
                                     uint32_t        N,
                                     uint32_t        K)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[64][72];
    __shared__ __align__(16) ergo_bf16_t smB[128][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 2;
    const uint32_t wx = wid & 3u;
    const uint32_t m_blk = blockIdx.y * 64u;
    const uint32_t n_blk = blockIdx.x * 128u;
    if (m_blk >= M || n_blk >= N) return;

    ergo_f32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const uint32_t blocks_k = K >> 5;
    const uint32_t half_k = K >> 1;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = (tid & 3u) << 4;
    const uint32_t b_row = tid >> 1;
    const uint32_t b_half = tid & 1u;
    const uint32_t b_col = b_half << 5;
    const uint32_t gm_row = m_blk + a_row;
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = (const uint4 *)(input + (size_t)gm_row * K + ak0);
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = src[0]; dst[1] = src[1];
        } else {
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t bk0 = (blk << 5) + b_col;
        if (gn_ok) {
            const uint8_t sc_u8 = scales[(size_t)gn_row * blocks_k + blk + b_half];
            const uint4 pv = *(const uint4 *)(packed + (size_t)gn_row * half_k + (bk0 >> 1));
            const uint8_t *pb = (const uint8_t *)&pv;
            uint32_t *bd = (uint32_t *)&smB[b_row][b_col];
            if (sc_u8 >= 2u && sc_u8 <= 251u) {
                const float sc_f = __uint_as_float((uint32_t)sc_u8 << 23u);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    bd[i] = ergo_fp4_pair_to_bf16x2_fast(pb[i], sc_f);
                }
            } else {
                const int32_t exp_delta = ((int32_t)sc_u8 - 127) << 7;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    bd[i] = (uint32_t)ergo_fp4_scaled_bf16(pb[i] & 0xfu, exp_delta) |
                           ((uint32_t)ergo_fp4_scaled_bf16(pb[i] >> 4, exp_delta) << 16);
                }
            }
        } else {
            uint4 *dst = (uint4 *)&smB[b_row][b_col];
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            ergo_bf16x16_t a_f[2], b_f[2];
            a_f[0] = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + sub][kk]);
            a_f[1] = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + 16u + sub][kk]);
            b_f[0] = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + sub][kk]);
            b_f[1] = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + 16u + sub][kk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[0], a_f[0], acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[1], a_f[0], acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[0], a_f[1], acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[1], a_f[1], acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t n_base = n_blk + wx * 32u + in * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) {
                        out[(size_t)m_row * N + c] = f32_to_bf16_rne(acc[im][in][i]);
                    }
                }
            }
        }
    }
#else
    (void)out; (void)packed; (void)scales; (void)input; (void)M; (void)N; (void)K;
#endif
}

/* 100% bit-exact gfx1151 MXFP4 WMMA 32x64 k64 (4 waves = 128 threads, 1x2 WMMA/wave) for M <= 32. */
__global__ __launch_bounds__(128)
void mxfp4_wmma_32x64_k64_w4_kernel(uint16_t       *out,
                                    const uint8_t  *packed,
                                    const uint8_t  *scales,
                                    const uint16_t *input,
                                    uint32_t        M,
                                    uint32_t        N,
                                    uint32_t        K)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[32][72];
    __shared__ __align__(16) ergo_bf16_t smB[64][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;
    const uint32_t wx = wid & 1u;
    const uint32_t m_blk = blockIdx.y * 32u;
    const uint32_t n_blk = blockIdx.x * 64u;
    if (m_blk >= M || n_blk >= N) return;

    ergo_f32x8_t acc[2] = {
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}
    };

    const uint32_t blocks_k = K >> 5;
    const uint32_t half_k = K >> 1;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = (tid & 3u) << 4;
    const uint32_t b_row = tid >> 1;
    const uint32_t b_half = tid & 1u;
    const uint32_t b_col = b_half << 5;
    const uint32_t gm_row = m_blk + a_row;
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = (const uint4 *)(input + (size_t)gm_row * K + ak0);
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = src[0]; dst[1] = src[1];
        } else {
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t bk0 = (blk << 5) + b_col;
        if (gn_ok) {
            const uint8_t sc_u8 = scales[(size_t)gn_row * blocks_k + blk + b_half];
            const uint4 pv = *(const uint4 *)(packed + (size_t)gn_row * half_k + (bk0 >> 1));
            const uint8_t *pb = (const uint8_t *)&pv;
            uint32_t *bd = (uint32_t *)&smB[b_row][b_col];
            if (sc_u8 >= 2u && sc_u8 <= 251u) {
                const float sc_f = __uint_as_float((uint32_t)sc_u8 << 23u);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    bd[i] = ergo_fp4_pair_to_bf16x2_fast(pb[i], sc_f);
                }
            } else {
                const int32_t exp_delta = ((int32_t)sc_u8 - 127) << 7;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    bd[i] = (uint32_t)ergo_fp4_scaled_bf16(pb[i] & 0xfu, exp_delta) |
                           ((uint32_t)ergo_fp4_scaled_bf16(pb[i] >> 4, exp_delta) << 16);
                }
            }
        } else {
            uint4 *dst = (uint4 *)&smB[b_row][b_col];
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            ergo_bf16x16_t a_f = ergo_load_bf16x16_lds_vec(&smA[wy * 16u + sub][kk]);
            ergo_bf16x16_t b0  = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + sub][kk]);
            ergo_bf16x16_t b1  = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + 16u + sub][kk]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a_f, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a_f, acc[1]);
        }
        __syncthreads();
    }

    const uint32_t m_row = m_blk + wy * 16u + sub;
    if (m_row < M) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const uint32_t n_base = n_blk + wx * 32u + in * 16u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t c = n_base + i * 2u + half_w;
                if (c < N) {
                    out[(size_t)m_row * N + c] = f32_to_bf16_rne(acc[in][i]);
                }
            }
        }
    }
#else
    (void)out; (void)packed; (void)scales; (void)input; (void)M; (void)N; (void)K;
#endif
}

/* ---- 2D-Batched Fused Bit-Exact MXFP4 WMMA MoE Kernels (16x64 w2 / 32x64 w4 / 64x128 w8) ---- */

struct ErgoWmmaMoeArgs {
    uint32_t slot[ERGO_WMMA_MOE_MAX_BATCH];
    uint16_t count[ERGO_WMMA_MOE_MAX_BATCH];
    uint16_t assign_off[ERGO_WMMA_MOE_MAX_BATCH];
    uint16_t inter_off[ERGO_WMMA_MOE_MAX_BATCH];
};

static __device__ __forceinline__ uint16_t ergo_bf16_relu2_clamp_exact(float acc, float limit)
{
    const float x = bf16_to_f32(f32_to_bf16_rne(acc));
    if (x <= 0.0f) return 0u;
    const float y = limit * tanhf(x / limit);
    return f32_to_bf16_rne(y * y);
}

static __device__ __forceinline__ void ergo_dequant_mxfp4_block32(uint32_t      *bd,
                                                                  const uint8_t *packed_row,
                                                                  uint8_t        sc_u8,
                                                                  uint32_t       bk0)
{
    const uint4 pv = *(const uint4 *)(packed_row + (bk0 >> 1));
    const uint8_t *pb = (const uint8_t *)&pv;
    if (sc_u8 >= 2u && sc_u8 <= 251u) {
        const uint32_t base_exp = ((uint32_t)sc_u8 - 1u) << 7;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            bd[i] = ergo_fp4_pair_to_bf16x2_valu(pb[i], base_exp);
        }
    } else {
        const int32_t exp_delta = ((int32_t)sc_u8 - 127) << 7;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            bd[i] = (uint32_t)ergo_fp4_scaled_bf16_valu(pb[i] & 0xfu, exp_delta) |
                   ((uint32_t)ergo_fp4_scaled_bf16_valu(pb[i] >> 4, exp_delta) << 16);
        }
    }
}

/* Bucket 1 (m <= 16): 16x64 k64 w2 (64 threads = 2 waves, zero wasted waves!) */
template <bool IsUp>
__global__ __launch_bounds__(64)
void mxfp4_wmma_moe_16x64_w2_kernel(uint16_t       *inter_bf16,
                                    float          *latent_accum_f32,
                                    const uint8_t  *expert_pool,
                                    const uint16_t *latent_in_bf16,
                                    const uint32_t *tok_idx_dev,
                                    const uint32_t *dst_slot_dev,
                                    const float    *wt_dev,
                                    ErgoWmmaMoeArgs args,
                                    uint32_t        N,
                                    uint32_t        K,
                                    uint64_t        expert_stride,
                                    uint64_t        pk_off,
                                    uint64_t        sc_off,
                                    float           relu_clamp)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[16][72];
    __shared__ __align__(16) ergo_bf16_t smB[64][72];
    __shared__ uint32_t s_tok[16];

    const uint32_t e = blockIdx.z;
    const uint32_t M = args.count[e];
    const uint32_t off = args.assign_off[e];
    const uint32_t inter_off = args.inter_off[e];
    const uint32_t n_blk = blockIdx.x * 64u;
    if (M == 0u || n_blk >= N) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[e] * expert_stride;
    const uint8_t *packed = base + pk_off;
    const uint8_t *scales = base + sc_off;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;

    if constexpr (IsUp) {
        if (tid < 16u) s_tok[tid] = (tid < M) ? tok_idx_dev[off + tid] : 0u;
        __syncthreads();
    }

    ergo_f32x8_t acc[2] = {
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}
    };

    const uint32_t blocks_k = K >> 5;
    const uint32_t half_k = K >> 1;
    const uint32_t a_row = tid >> 2;         /* 0..15 */
    const uint32_t a_col = (tid & 3u) << 4;  /* 0, 16, 32, 48 */
    const uint32_t b_row = tid;              /* 0..63 */
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (a_row < M);
    const bool gn_ok = (gn_row < N);
    const uint32_t src_row = gm_ok ? (IsUp ? s_tok[a_row] : (inter_off + a_row)) : 0u;
    const uint16_t *a_base = IsUp ? latent_in_bf16 : inter_bf16;

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = (const uint4 *)(a_base + (size_t)src_row * K + ak0);
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = src[0]; dst[1] = src[1];
        } else {
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn_ok) {
            const uint8_t *pk_row = packed + (size_t)gn_row * half_k;
            const uint8_t *sc_row = scales + (size_t)gn_row * blocks_k + blk;
            ergo_dequant_mxfp4_block32((uint32_t *)&smB[b_row][0],  pk_row, sc_row[0], (blk << 5));
            ergo_dequant_mxfp4_block32((uint32_t *)&smB[b_row][32], pk_row, sc_row[1], (blk << 5) + 32u);
        } else {
            uint4 *dst = (uint4 *)&smB[b_row][0];
            #pragma unroll
            for (int z = 0; z < 8; ++z) dst[z] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            ergo_bf16x16_t a_f = ergo_load_bf16x16_lds_vec(&smA[sub][kk]);
            ergo_bf16x16_t b0  = ergo_load_bf16x16_lds_vec(&smB[wid * 32u + sub][kk]);
            ergo_bf16x16_t b1  = ergo_load_bf16x16_lds_vec(&smB[wid * 32u + 16u + sub][kk]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a_f, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a_f, acc[1]);
        }
        __syncthreads();
    }

    if (sub < M) {
        const uint32_t dslot = IsUp ? (inter_off + sub) : dst_slot_dev[off + sub];
        const float wt = IsUp ? 1.0f : wt_dev[off + sub];
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const uint32_t n_base = n_blk + wid * 32u + in * 16u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t c = n_base + i * 2u + half_w;
                if (c < N) {
                    if constexpr (IsUp) {
                        inter_bf16[(size_t)dslot * N + c] = ergo_bf16_relu2_clamp_exact(acc[in][i], relu_clamp);
                    } else {
                        latent_accum_f32[(size_t)dslot * N + c] = wt * bf16_to_f32(f32_to_bf16_rne(acc[in][i]));
                    }
                }
            }
        }
    }
#else
    (void)inter_bf16; (void)latent_accum_f32; (void)expert_pool; (void)latent_in_bf16;
    (void)tok_idx_dev; (void)dst_slot_dev; (void)wt_dev; (void)args;
    (void)N; (void)K; (void)expert_stride; (void)pk_off; (void)sc_off; (void)relu_clamp;
#endif
}

/* Bucket 2 (17 <= m <= 32): 32x64 k64 w4 (128 threads = 4 waves) */
template <bool IsUp>
__global__ __launch_bounds__(128)
void mxfp4_wmma_moe_32x64_w4_kernel(uint16_t       *inter_bf16,
                                    float          *latent_accum_f32,
                                    const uint8_t  *expert_pool,
                                    const uint16_t *latent_in_bf16,
                                    const uint32_t *tok_idx_dev,
                                    const uint32_t *dst_slot_dev,
                                    const float    *wt_dev,
                                    ErgoWmmaMoeArgs args,
                                    uint32_t        N,
                                    uint32_t        K,
                                    uint64_t        expert_stride,
                                    uint64_t        pk_off,
                                    uint64_t        sc_off,
                                    float           relu_clamp)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[32][72];
    __shared__ __align__(16) ergo_bf16_t smB[64][72];
    __shared__ uint32_t s_tok[32];

    const uint32_t e = blockIdx.z;
    const uint32_t M = args.count[e];
    const uint32_t off = args.assign_off[e];
    const uint32_t inter_off = args.inter_off[e];
    const uint32_t n_blk = blockIdx.x * 64u;
    if (M == 0u || n_blk >= N) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[e] * expert_stride;
    const uint8_t *packed = base + pk_off;
    const uint8_t *scales = base + sc_off;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;
    const uint32_t wx = wid & 1u;

    if constexpr (IsUp) {
        if (tid < 32u) s_tok[tid] = (tid < M) ? tok_idx_dev[off + tid] : 0u;
        __syncthreads();
    }

    ergo_f32x8_t acc[2] = {
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}
    };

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
    const uint32_t src_row = gm_ok ? (IsUp ? s_tok[a_row] : (inter_off + a_row)) : 0u;
    const uint16_t *a_base = IsUp ? latent_in_bf16 : inter_bf16;

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = (const uint4 *)(a_base + (size_t)src_row * K + ak0);
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = src[0]; dst[1] = src[1];
        } else {
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t bk0 = (blk << 5) + b_col;
        if (gn_ok) {
            const uint8_t sc_u8 = scales[(size_t)gn_row * blocks_k + blk + b_half];
            ergo_dequant_mxfp4_block32((uint32_t *)&smB[b_row][b_col], packed + (size_t)gn_row * half_k, sc_u8, bk0);
        } else {
            uint4 *dst = (uint4 *)&smB[b_row][b_col];
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            ergo_bf16x16_t a_f = ergo_load_bf16x16_lds_vec(&smA[wy * 16u + sub][kk]);
            ergo_bf16x16_t b0  = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + sub][kk]);
            ergo_bf16x16_t b1  = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + 16u + sub][kk]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a_f, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a_f, acc[1]);
        }
        __syncthreads();
    }

    const uint32_t m_row = wy * 16u + sub;
    if (m_row < M) {
        const uint32_t dslot = IsUp ? (inter_off + m_row) : dst_slot_dev[off + m_row];
        const float wt = IsUp ? 1.0f : wt_dev[off + m_row];
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const uint32_t n_base = n_blk + wx * 32u + in * 16u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t c = n_base + i * 2u + half_w;
                if (c < N) {
                    if constexpr (IsUp) {
                        inter_bf16[(size_t)dslot * N + c] = ergo_bf16_relu2_clamp_exact(acc[in][i], relu_clamp);
                    } else {
                        latent_accum_f32[(size_t)dslot * N + c] = wt * bf16_to_f32(f32_to_bf16_rne(acc[in][i]));
                    }
                }
            }
        }
    }
#else
    (void)inter_bf16; (void)latent_accum_f32; (void)expert_pool; (void)latent_in_bf16;
    (void)tok_idx_dev; (void)dst_slot_dev; (void)wt_dev; (void)args;
    (void)N; (void)K; (void)expert_stride; (void)pk_off; (void)sc_off; (void)relu_clamp;
#endif
}

/* Bucket 3 (m >= 33): 64x128 k64 w8 (256 threads = 8 waves, M-fastest L2 weight reuse) */
template <bool IsUp>
__global__ __launch_bounds__(256)
void mxfp4_wmma_moe_64x128_w8_kernel(uint16_t       *inter_bf16,
                                     float          *latent_accum_f32,
                                     const uint8_t  *expert_pool,
                                     const uint16_t *latent_in_bf16,
                                     const uint32_t *tok_idx_dev,
                                     const uint32_t *dst_slot_dev,
                                     const float    *wt_dev,
                                     ErgoWmmaMoeArgs args,
                                     uint32_t        N,
                                     uint32_t        K,
                                     uint64_t        expert_stride,
                                     uint64_t        pk_off,
                                     uint64_t        sc_off,
                                     float           relu_clamp)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[64][72];
    __shared__ __align__(16) ergo_bf16_t smB[128][72];
    __shared__ uint32_t s_tok[64];

    const uint32_t e = blockIdx.z;
    const uint32_t M = args.count[e];
    const uint32_t off = args.assign_off[e];
    const uint32_t inter_off = args.inter_off[e];
    const uint32_t m_blk = blockIdx.x * 64u;
    const uint32_t n_blk = blockIdx.y * 128u;
    if (m_blk >= M || n_blk >= N) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[e] * expert_stride;
    const uint8_t *packed = base + pk_off;
    const uint8_t *scales = base + sc_off;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 2;
    const uint32_t wx = wid & 3u;

    if constexpr (IsUp) {
        if (tid < 64u) {
            const uint32_t r = m_blk + tid;
            s_tok[tid] = (r < M) ? tok_idx_dev[off + r] : 0u;
        }
        __syncthreads();
    }

    ergo_f32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const uint32_t blocks_k = K >> 5;
    const uint32_t half_k = K >> 1;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = (tid & 3u) << 4;
    const uint32_t b_row = tid >> 1;
    const uint32_t b_half = tid & 1u;
    const uint32_t b_col = b_half << 5;
    const uint32_t gm_row = m_blk + a_row;
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);
    const uint32_t src_row = gm_ok ? (IsUp ? s_tok[a_row] : (inter_off + gm_row)) : 0u;
    const uint16_t *a_base = IsUp ? latent_in_bf16 : inter_bf16;

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = (const uint4 *)(a_base + (size_t)src_row * K + ak0);
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = src[0]; dst[1] = src[1];
        } else {
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t bk0 = (blk << 5) + b_col;
        if (gn_ok) {
            const uint8_t sc_u8 = scales[(size_t)gn_row * blocks_k + blk + b_half];
            ergo_dequant_mxfp4_block32((uint32_t *)&smB[b_row][b_col], packed + (size_t)gn_row * half_k, sc_u8, bk0);
        } else {
            uint4 *dst = (uint4 *)&smB[b_row][b_col];
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            ergo_bf16x16_t a_f[2], b_f[2];
            a_f[0] = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + sub][kk]);
            a_f[1] = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + 16u + sub][kk]);
            b_f[0] = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + sub][kk]);
            b_f[1] = ergo_load_bf16x16_lds_vec(&smB[wx * 32u + 16u + sub][kk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[0], a_f[0], acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[1], a_f[0], acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[0], a_f[1], acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f[1], a_f[1], acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            const uint32_t dslot = IsUp ? (inter_off + m_row) : dst_slot_dev[off + m_row];
            const float wt = IsUp ? 1.0f : wt_dev[off + m_row];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t n_base = n_blk + wx * 32u + in * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) {
                        if constexpr (IsUp) {
                            inter_bf16[(size_t)dslot * N + c] = ergo_bf16_relu2_clamp_exact(acc[im][in][i], relu_clamp);
                        } else {
                            latent_accum_f32[(size_t)dslot * N + c] = wt * bf16_to_f32(f32_to_bf16_rne(acc[im][in][i]));
                        }
                    }
                }
            }
        }
    }
#else
    (void)inter_bf16; (void)latent_accum_f32; (void)expert_pool; (void)latent_in_bf16;
    (void)tok_idx_dev; (void)dst_slot_dev; (void)wt_dev; (void)args;
    (void)N; (void)K; (void)expert_stride; (void)pk_off; (void)sc_off; (void)relu_clamp;
#endif
}

/* Bucket 4 (m >= 65): 128x128 k64 w8 (256 threads = 8 waves, 2x4 WMMA/wave, 2x less MXFP4 dequant!) */
template <bool IsUp>
__global__ __launch_bounds__(256)
void mxfp4_wmma_moe_128x128_w8_kernel(uint16_t       *inter_bf16,
                                      float          *latent_accum_f32,
                                      const uint8_t  *expert_pool,
                                      const uint16_t *latent_in_bf16,
                                      const uint32_t *tok_idx_dev,
                                      const uint32_t *dst_slot_dev,
                                      const float    *wt_dev,
                                      ErgoWmmaMoeArgs args,
                                      uint32_t        N,
                                      uint32_t        K,
                                      uint64_t        expert_stride,
                                      uint64_t        pk_off,
                                      uint64_t        sc_off,
                                      float           relu_clamp)
{
#ifdef ERGO_HAVE_GFX11_WMMA
    __shared__ __align__(16) ergo_bf16_t smA[128][72];
    __shared__ __align__(16) ergo_bf16_t smB[128][72];
    __shared__ uint32_t s_tok[128];

    const uint32_t e = blockIdx.z;
    const uint32_t M = args.count[e];
    const uint32_t off = args.assign_off[e];
    const uint32_t inter_off = args.inter_off[e];
    const uint32_t m_blk = blockIdx.x * 128u;
    const uint32_t n_blk = blockIdx.y * 128u;
    if (m_blk >= M || n_blk >= N) return;

    const uint8_t *base = expert_pool + (size_t)args.slot[e] * expert_stride;
    const uint8_t *packed = base + pk_off;
    const uint8_t *scales = base + sc_off;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_w = lane >> 4;
    const uint32_t sub = lane & 15u;
    const uint32_t wy = wid >> 1;  /* 0..3 -> 128 M rows */
    const uint32_t wx = wid & 1u;  /* 0..1 -> 128 N cols */

    if constexpr (IsUp) {
        if (tid < 128u) {
            const uint32_t r = m_blk + tid;
            s_tok[tid] = (r < M) ? tok_idx_dev[off + r] : 0u;
        }
        __syncthreads();
    }

    ergo_f32x8_t acc[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const uint32_t blocks_k = K >> 5;
    const uint32_t half_k = K >> 1;
    const uint32_t a_row = tid >> 1;         /* 0..127 */
    const uint32_t a_col = (tid & 1u) << 5;  /* 0 or 32 */
    const uint32_t b_row = tid >> 1;         /* 0..127 */
    const uint32_t b_half = tid & 1u;
    const uint32_t b_col = b_half << 5;      /* 0 or 32 */
    const uint32_t gm_row = m_blk + a_row;
    const uint32_t gn_row = n_blk + b_row;
    const bool gm_ok = (gm_row < M);
    const bool gn_ok = (gn_row < N);
    const uint32_t src_row = gm_ok ? (IsUp ? s_tok[a_row] : (inter_off + gm_row)) : 0u;
    const uint16_t *a_base = IsUp ? latent_in_bf16 : inter_bf16;

    for (uint32_t blk = 0u; blk < blocks_k; blk += 2u) {
        const uint32_t ak0 = (blk << 5) + a_col;
        if (gm_ok) {
            const uint4 *src = (const uint4 *)(a_base + (size_t)src_row * K + ak0);
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
            uint4 *dst = (uint4 *)&smA[a_row][a_col];
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t bk0 = (blk << 5) + b_col;
        if (gn_ok) {
            const uint8_t sc_u8 = scales[(size_t)gn_row * blocks_k + blk + b_half];
            ergo_dequant_mxfp4_block32((uint32_t *)&smB[b_row][b_col], packed + (size_t)gn_row * half_k, sc_u8, bk0);
        } else {
            uint4 *dst = (uint4 *)&smB[b_row][b_col];
            dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
            const ergo_bf16x16_t a0 = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + sub][kk]);
            const ergo_bf16x16_t a1 = ergo_load_bf16x16_lds_vec(&smA[wy * 32u + 16u + sub][kk]);
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const ergo_bf16x16_t b_f = ergo_load_bf16x16_lds_vec(&smB[wx * 64u + in * 16u + sub][kk]);
                acc[0][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f, a0, acc[0][in]);
                acc[1][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_f, a1, acc[1][in]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t m_row = m_blk + wy * 32u + im * 16u + sub;
        if (m_row < M) {
            const uint32_t dslot = IsUp ? (inter_off + m_row) : dst_slot_dev[off + m_row];
            const float wt = IsUp ? 1.0f : wt_dev[off + m_row];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const uint32_t n_base = n_blk + wx * 64u + in * 16u;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t c = n_base + i * 2u + half_w;
                    if (c < N) {
                        if constexpr (IsUp) {
                            inter_bf16[(size_t)dslot * N + c] = ergo_bf16_relu2_clamp_exact(acc[im][in][i], relu_clamp);
                        } else {
                            latent_accum_f32[(size_t)dslot * N + c] = wt * bf16_to_f32(f32_to_bf16_rne(acc[im][in][i]));
                        }
                    }
                }
            }
        }
    }
#else
    (void)inter_bf16; (void)latent_accum_f32; (void)expert_pool; (void)latent_in_bf16;
    (void)tok_idx_dev; (void)dst_slot_dev; (void)wt_dev; (void)args;
    (void)N; (void)K; (void)expert_stride; (void)pk_off; (void)sc_off; (void)relu_clamp;
#endif
}

}  // namespace

extern "C" bool ergo_rocm_q8_128_gemm_wmma_bf16(void       *out_bf16,
                                                const void *q8_weights,
                                                const void *q8_scales,
                                                const void *input_bf16,
                                                uint32_t    num_tokens,
                                                uint32_t    rows,
                                                uint32_t    cols,
                                                void       *stream)
{
    if (!out_bf16 || !q8_weights || !q8_scales || !input_bf16 ||
        num_tokens == 0u || rows == 0u || cols == 0u || (cols % 128u) != 0u) {
        return false;
    }
    if (num_tokens >= 128u && rows >= 256u) {
        const dim3 grid((num_tokens + 127u) / 128u, (rows + 127u) / 128u);
        hipLaunchKernelGGL(q8_128_wmma_128x128_k64_w8_kernel, grid, dim3(256u), 0,
                           (hipStream_t)stream, (uint16_t *)out_bf16,
                           (const int8_t *)q8_weights, (const float *)q8_scales,
                           (const uint16_t *)input_bf16, num_tokens, rows, cols);
    } else if (num_tokens >= 128u && rows >= 128u) {
        const dim3 grid((num_tokens + 127u) / 128u, (rows + 63u) / 64u);
        hipLaunchKernelGGL(q8_128_wmma_128x64_k64_w8_kernel, grid, dim3(256u), 0,
                           (hipStream_t)stream, (uint16_t *)out_bf16,
                           (const int8_t *)q8_weights, (const float *)q8_scales,
                           (const uint16_t *)input_bf16, num_tokens, rows, cols);
    } else {
        const dim3 grid((num_tokens + 63u) / 64u, (rows + 63u) / 64u);
        hipLaunchKernelGGL(q8_128_wmma_64x64_k64_kernel, grid, dim3(128u), 0,
                           (hipStream_t)stream, (uint16_t *)out_bf16,
                           (const int8_t *)q8_weights, (const float *)q8_scales,
                           (const uint16_t *)input_bf16, num_tokens, rows, cols);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_mxfp4_gemm_wmma_bf16(void       *out_bf16,
                                               const void *packed,
                                               const void *scales,
                                               const void *input_bf16,
                                               uint32_t    num_tokens,
                                               uint32_t    rows,
                                               uint32_t    cols,
                                               void       *stream)
{
    if (!out_bf16 || !packed || !scales || !input_bf16 ||
        num_tokens == 0u || rows == 0u || cols == 0u || (cols % 64u) != 0u) {
        return false;
    }
    if (num_tokens > 32u) {
        const dim3 grid((rows + 127u) / 128u, (num_tokens + 63u) / 64u);
        hipLaunchKernelGGL(mxfp4_wmma_64x128_k64_w8_kernel, grid, dim3(256u), 0,
                           (hipStream_t)stream, (uint16_t *)out_bf16,
                           (const uint8_t *)packed, (const uint8_t *)scales,
                           (const uint16_t *)input_bf16, num_tokens, rows, cols);
    } else {
        const dim3 grid((rows + 63u) / 64u, (num_tokens + 31u) / 32u);
        hipLaunchKernelGGL(mxfp4_wmma_32x64_k64_w4_kernel, grid, dim3(128u), 0,
                           (hipStream_t)stream, (uint16_t *)out_bf16,
                           (const uint8_t *)packed, (const uint8_t *)scales,
                           (const uint16_t *)input_bf16, num_tokens, rows, cols);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_mxfp4_wmma_moe_batch(void                     *inter_bf16,
                                               float                    *latent_accum_f32,
                                               const void               *expert_pool,
                                               const void               *latent_in_bf16,
                                               const uint32_t           *tok_idx_dev,
                                               const uint32_t           *dst_slot_dev,
                                               const float              *wt_dev,
                                               const ergo_wmma_moe_item *items_host,
                                               uint32_t                  n_experts,
                                               uint32_t                  max_m,
                                               uint32_t                  latent_dim,
                                               uint32_t                  inter_dim,
                                               uint64_t                  expert_stride_bytes,
                                               uint64_t                  up_scale_off,
                                               uint64_t                  down_packed_off,
                                               uint64_t                  down_scale_off,
                                               float                     relu_clamp,
                                               void                     *stream)
{
    if (n_experts == 0u) return true;
    if (!inter_bf16 || !latent_accum_f32 || !expert_pool || !latent_in_bf16 ||
        !tok_idx_dev || !dst_slot_dev || !wt_dev || !items_host ||
        n_experts > ERGO_WMMA_MOE_MAX_BATCH || max_m == 0u ||
        (latent_dim % 64u) != 0u || (inter_dim % 64u) != 0u) {
        return false;
    }
    ErgoWmmaMoeArgs args{};
    for (uint32_t i = 0u; i < n_experts; ++i) {
        args.slot[i] = items_host[i].slot;
        args.count[i] = (uint16_t)items_host[i].count;
        args.assign_off[i] = (uint16_t)items_host[i].assign_off;
        args.inter_off[i] = (uint16_t)items_host[i].inter_off;
    }
    hipStream_t s = (hipStream_t)stream;
    if (max_m <= 16u) {
        hipLaunchKernelGGL((mxfp4_wmma_moe_16x64_w2_kernel<true>),
                           dim3((inter_dim + 63u) / 64u, 1u, n_experts), dim3(64u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           inter_dim, latent_dim, expert_stride_bytes, 0ULL, up_scale_off, relu_clamp);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL((mxfp4_wmma_moe_16x64_w2_kernel<false>),
                           dim3((latent_dim + 63u) / 64u, 1u, n_experts), dim3(64u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           latent_dim, inter_dim, expert_stride_bytes, down_packed_off, down_scale_off, relu_clamp);
    } else if (max_m <= 32u) {
        hipLaunchKernelGGL((mxfp4_wmma_moe_32x64_w4_kernel<true>),
                           dim3((inter_dim + 63u) / 64u, 1u, n_experts), dim3(128u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           inter_dim, latent_dim, expert_stride_bytes, 0ULL, up_scale_off, relu_clamp);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL((mxfp4_wmma_moe_32x64_w4_kernel<false>),
                           dim3((latent_dim + 63u) / 64u, 1u, n_experts), dim3(128u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           latent_dim, inter_dim, expert_stride_bytes, down_packed_off, down_scale_off, relu_clamp);
    } else if (max_m <= 64u) {
        const uint32_t m_blks = (max_m + 63u) / 64u;
        hipLaunchKernelGGL((mxfp4_wmma_moe_64x128_w8_kernel<true>),
                           dim3(m_blks, (inter_dim + 127u) / 128u, n_experts), dim3(256u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           inter_dim, latent_dim, expert_stride_bytes, 0ULL, up_scale_off, relu_clamp);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL((mxfp4_wmma_moe_64x128_w8_kernel<false>),
                           dim3(m_blks, (latent_dim + 127u) / 128u, n_experts), dim3(256u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           latent_dim, inter_dim, expert_stride_bytes, down_packed_off, down_scale_off, relu_clamp);
    } else {
        const uint32_t m_blks = (max_m + 127u) / 128u;
        hipLaunchKernelGGL((mxfp4_wmma_moe_128x128_w8_kernel<true>),
                           dim3(m_blks, (inter_dim + 127u) / 128u, n_experts), dim3(256u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           inter_dim, latent_dim, expert_stride_bytes, 0ULL, up_scale_off, relu_clamp);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL((mxfp4_wmma_moe_128x128_w8_kernel<false>),
                           dim3(m_blks, (latent_dim + 127u) / 128u, n_experts), dim3(256u), 0, s,
                           (uint16_t *)inter_bf16, latent_accum_f32,
                           (const uint8_t *)expert_pool, (const uint16_t *)latent_in_bf16,
                           tok_idx_dev, dst_slot_dev, wt_dev, args,
                           latent_dim, inter_dim, expert_stride_bytes, down_packed_off, down_scale_off, relu_clamp);
    }
    return hipGetLastError() == hipSuccess;
}

namespace {

__device__ __constant__ float kErgoFp4F32Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ static inline float ergo_e8m0_to_f32(uint8_t e)
{
    const uint32_t bits = (e == 0u) ? UINT32_C(0x00400000) : ((uint32_t)e << 23u);
    return __uint_as_float(bits);
}

__device__ static inline float ergo_dot8_fp4_unscaled(uint32_t pk, uint4 in4)
{
    float s = 0.0f;
    s += kErgoFp4F32Lut[ pk        & 0xfu] * bf16_to_f32((uint16_t)(in4.x & 0xffffu));
    s += kErgoFp4F32Lut[(pk >>  4) & 0xfu] * bf16_to_f32((uint16_t)(in4.x >> 16u));
    s += kErgoFp4F32Lut[(pk >>  8) & 0xfu] * bf16_to_f32((uint16_t)(in4.y & 0xffffu));
    s += kErgoFp4F32Lut[(pk >> 12) & 0xfu] * bf16_to_f32((uint16_t)(in4.y >> 16u));
    s += kErgoFp4F32Lut[(pk >> 16) & 0xfu] * bf16_to_f32((uint16_t)(in4.z & 0xffffu));
    s += kErgoFp4F32Lut[(pk >> 20) & 0xfu] * bf16_to_f32((uint16_t)(in4.z >> 16u));
    s += kErgoFp4F32Lut[(pk >> 24) & 0xfu] * bf16_to_f32((uint16_t)(in4.w & 0xffffu));
    s += kErgoFp4F32Lut[(pk >> 28) & 0xfu] * bf16_to_f32((uint16_t)(in4.w >> 16u));
    return s;
}

__device__ static inline uint4 ergo_load_u4_safe(const uint8_t *src)
{
    if (((uintptr_t)src & 15u) == 0u) {
        return *(const uint4 *)src;
    }
    const uint64_t *h = (const uint64_t *)src;
    const uint64_t lo = h[0], hi = h[1];
    return make_uint4((uint32_t)lo, (uint32_t)(lo >> 32u),
                      (uint32_t)hi, (uint32_t)(hi >> 32u));
}

template <bool FuseRelu2>
__global__ __launch_bounds__(128)
void mxfp4_gemv_opt_kernel(uint16_t       *out,
                           const uint8_t  *packed,
                           const uint8_t  *scales,
                           const uint16_t *input,
                           uint32_t        columns)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t group_count = columns >> 5;
    const uint8_t *pk_row = packed + (uint64_t)row * (columns >> 1);
    const uint8_t *sc_row = scales + (uint64_t)row * group_count;
    const uint4 *in_oct = (const uint4 *)input;

    float partial = 0.0f;
    for (uint32_t g = tid; g < group_count; g += 128u) {
        const uint4 gw = ergo_load_u4_safe(pk_row + (size_t)g * sizeof(uint4));
        const float sc = ergo_e8m0_to_f32(sc_row[g]);
        const uint4 i0 = in_oct[g * 4u];
        const uint4 i1 = in_oct[g * 4u + 1u];
        const uint4 i2 = in_oct[g * 4u + 2u];
        const uint4 i3 = in_oct[g * 4u + 3u];
        const float gsum = ((ergo_dot8_fp4_unscaled(gw.x, i0) +
                             ergo_dot8_fp4_unscaled(gw.y, i1)) +
                            ergo_dot8_fp4_unscaled(gw.z, i2)) +
                           ergo_dot8_fp4_unscaled(gw.w, i3);
        partial += gsum * sc;
    }

    __shared__ float red[128];
    red[tid] = partial;
    __syncthreads();
    if (tid < 32u) {
        float v = (red[tid] + red[tid + 64u]) + (red[tid + 32u] + red[tid + 96u]);
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (tid == 0u) {
            const uint16_t b = f32_to_bf16_rne(v);
            if (FuseRelu2) {
                float r = bf16_to_f32(b);
                r = r > 0.0f ? r : 0.0f;
                out[row] = f32_to_bf16_rne(r * r);
            } else {
                out[row] = b;
            }
        }
    }
}

__global__ void add_post_norm_residual_blend_kernel(float          *residual_f32,
                                                    const uint16_t *a_bf16,
                                                    const uint16_t *b_bf16,
                                                    const float    *post_norm_w,
                                                    const float    *branch_coeff,
                                                    const float    *residual_coeff,
                                                    uint32_t        dim,
                                                    float           eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float *r = residual_f32 + (size_t)row * dim;
    const uint16_t *a = a_bf16 + (size_t)row * dim;
    const uint16_t *b = b_bf16 + (size_t)row * dim;

    __shared__ double s_sum[ERGO_ROCM_THREADS];
    double local_sq = 0.0;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const uint16_t sum_b = f32_to_bf16_rne(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
        const double v = (double)bf16_to_f32(sum_b);
        local_sq += v * v;
    }
    s_sum[tid] = local_sq;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    const float inv_rms = (float)(1.0 / sqrt(s_sum[0] / (double)dim + (double)eps));
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const uint16_t sum_b = f32_to_bf16_rne(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
        const float normed = bf16_to_f32(sum_b) * inv_rms * post_norm_w[i];
        r[i] = branch_coeff[i] * normed + residual_coeff[i] * r[i];
    }
}

}  // namespace

extern "C" bool ergo_rocm_mxfp4_gemv_bf16_opt(void       *out_bf16,
                                              const void *packed,
                                              const void *scales,
                                              const void *input_bf16,
                                              uint32_t    rows,
                                              uint32_t    cols,
                                              bool        fuse_relu2,
                                              void       *stream)
{
    if (!out_bf16 || !packed || !scales || !input_bf16 ||
        rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        return false;
    }
    if (fuse_relu2) {
        hipLaunchKernelGGL(mxfp4_gemv_opt_kernel<true>, dim3(rows), dim3(128u), 0,
                           (hipStream_t)stream, (uint16_t *)out_bf16,
                           (const uint8_t *)packed, (const uint8_t *)scales,
                           (const uint16_t *)input_bf16, cols);
    } else {
        hipLaunchKernelGGL(mxfp4_gemv_opt_kernel<false>, dim3(rows), dim3(128u), 0,
                           (hipStream_t)stream, (uint16_t *)out_bf16,
                           (const uint8_t *)packed, (const uint8_t *)scales,
                           (const uint16_t *)input_bf16, cols);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ergo_rocm_add_post_norm_residual_blend(float          *residual_f32,
                                                       const uint16_t *a_bf16,
                                                       const uint16_t *b_bf16,
                                                       const float    *post_norm_w_f32,
                                                       const float    *branch_coeff_f32,
                                                       const float    *residual_coeff_f32,
                                                       uint32_t        rows,
                                                       uint32_t        dim,
                                                       float           eps,
                                                       void           *stream)
{
    if (!residual_f32 || !a_bf16 || !b_bf16 || !post_norm_w_f32 ||
        !branch_coeff_f32 || !residual_coeff_f32 || rows == 0u || dim == 0u) {
        return false;
    }
    hipLaunchKernelGGL(add_post_norm_residual_blend_kernel, dim3(rows),
                       dim3(ERGO_ROCM_THREADS), 0, (hipStream_t)stream,
                       residual_f32, a_bf16, b_bf16, post_norm_w_f32,
                       branch_coeff_f32, residual_coeff_f32, dim, eps);
    return hipGetLastError() == hipSuccess;
}

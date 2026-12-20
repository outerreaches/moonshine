#include "k31_dsa_rocm.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint32_t kThreads = 256;
constexpr size_t kAlignment = 256;

__host__ __device__ inline float to_float(hip_bfloat16 value) {
    return static_cast<float>(value);
}

__host__ __device__ inline hip_bfloat16 to_bf16(float value) {
    return hip_bfloat16(value);
}

bool add_aligned(size_t *cursor, size_t bytes, size_t *offset) {
    if (*cursor > SIZE_MAX - (kAlignment - 1u)) return false;
    *cursor = (*cursor + kAlignment - 1u) & ~(kAlignment - 1u);
    if (*cursor > SIZE_MAX - bytes) return false;
    *offset = *cursor;
    *cursor += bytes;
    return true;
}

bool topk_layout(uint32_t token_count,
                 void *stream_pointer,
                 size_t *sorted_scores_offset,
                 size_t *sorted_ids_offset,
                 size_t *initial_ids_offset,
                 size_t *sort_offset,
                 size_t *total_bytes) {
    if (token_count == 0u || token_count > INT_MAX) return false;
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    size_t sort_bytes = 0;
    hipError_t status = hipcub::DeviceRadixSort::SortPairsDescending(
        nullptr, sort_bytes,
        static_cast<const float *>(nullptr),
        static_cast<float *>(nullptr),
        static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        static_cast<int>(token_count), 0, 32, stream);
    if (status != hipSuccess) return false;
    size_t cursor = 0;
    if (!add_aligned(&cursor, (size_t)token_count * sizeof(float),
                     sorted_scores_offset) ||
        !add_aligned(&cursor, (size_t)token_count * sizeof(uint32_t),
                     sorted_ids_offset) ||
        !add_aligned(&cursor, (size_t)token_count * sizeof(uint32_t),
                     initial_ids_offset) ||
        !add_aligned(&cursor, sort_bytes, sort_offset)) {
        return false;
    }
    *total_bytes = cursor;
    return true;
}

bool topk_batch_layout(uint32_t query_count,
                       uint32_t max_visible,
                       void *stream_pointer,
                       size_t *sorted_scores_offset,
                       size_t *sorted_ids_offset,
                       size_t *initial_ids_offset,
                       size_t *begin_offsets_offset,
                       size_t *end_offsets_offset,
                       size_t *sort_offset,
                       size_t *total_bytes) {
    if (query_count == 0u || max_visible == 0u ||
        query_count > INT_MAX || max_visible > INT_MAX) {
        return false;
    }
    const uint64_t total_items = (uint64_t)query_count * max_visible;
    if (total_items == 0u || total_items > (uint64_t)INT_MAX) return false;
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    size_t sort_bytes = 0;
    hipError_t status = hipcub::DeviceSegmentedRadixSort::SortPairsDescending(
        nullptr, sort_bytes,
        static_cast<const float *>(nullptr),
        static_cast<float *>(nullptr),
        static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        static_cast<int>(total_items),
        static_cast<int>(query_count),
        static_cast<const int *>(nullptr),
        static_cast<const int *>(nullptr),
        0, 32, stream);
    if (status != hipSuccess) return false;
    size_t cursor = 0;
    if (!add_aligned(&cursor, (size_t)total_items * sizeof(float),
                     sorted_scores_offset) ||
        !add_aligned(&cursor, (size_t)total_items * sizeof(uint32_t),
                     sorted_ids_offset) ||
        !add_aligned(&cursor, (size_t)total_items * sizeof(uint32_t),
                     initial_ids_offset) ||
        !add_aligned(&cursor, (size_t)query_count * sizeof(int),
                     begin_offsets_offset) ||
        !add_aligned(&cursor, (size_t)query_count * sizeof(int),
                     end_offsets_offset) ||
        !add_aligned(&cursor, sort_bytes, sort_offset)) {
        return false;
    }
    *total_bytes = cursor;
    return true;
}

__global__ void layer_norm_kernel(
        hip_bfloat16 *output,
        const hip_bfloat16 *input,
        const hip_bfloat16 *gamma,
        const hip_bfloat16 *beta,
        uint32_t head_dim,
        float epsilon) {
    const uint32_t vector = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = (uint64_t)vector * head_dim;
    __shared__ float reduction[kThreads];
    float partial = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        partial += to_float(input[base + d]);
    }
    reduction[tid] = partial;
    __syncthreads();
    for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
        if (tid < width) reduction[tid] += reduction[tid + width];
        __syncthreads();
    }
    const float mean = reduction[0] / (float)head_dim;
    partial = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        const float delta = to_float(input[base + d]) - mean;
        partial += delta * delta;
    }
    reduction[tid] = partial;
    __syncthreads();
    for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
        if (tid < width) reduction[tid] += reduction[tid + width];
        __syncthreads();
    }
    const float inverse_stddev = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        output[base + d] = to_bf16(
            (to_float(input[base + d]) - mean) * inverse_stddev *
                to_float(gamma[d]) + to_float(beta[d]));
    }
}

__global__ void index_scores_kernel(
        float *scores,
        const hip_bfloat16 *queries,
        const hip_bfloat16 *keys,
        const hip_bfloat16 *head_weights,
        const float *query_scales,
        const float *key_scales,
        uint32_t index_heads,
        uint32_t index_head_dim) {
    const uint32_t key = blockIdx.x;
    const uint32_t query = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const hip_bfloat16 *key_row = keys + (uint64_t)key * index_head_dim;
    __shared__ float reduction[kThreads];
    __shared__ float score;
    if (tid == 0u) score = 0.0f;
    __syncthreads();
    for (uint32_t head = 0; head < index_heads; head++) {
        const hip_bfloat16 *query_row = queries +
            ((uint64_t)query * index_heads + head) * index_head_dim;
        float partial = 0.0f;
        for (uint32_t d = tid; d < index_head_dim; d += blockDim.x) {
            partial += to_float(query_row[d]) * to_float(key_row[d]);
        }
        reduction[tid] = partial;
        __syncthreads();
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] += reduction[tid + width];
            __syncthreads();
        }
        if (tid == 0u) {
            const float query_scale = query_scales ?
                query_scales[(uint64_t)query * index_heads + head] : 1.0f;
            const float weight = to_float(head_weights[
                (uint64_t)query * index_heads + head]);
            score += weight * query_scale * fmaxf(reduction[0], 0.0f);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        const float key_scale = key_scales ? key_scales[key] : 1.0f;
        scores[(uint64_t)query * gridDim.x + key] =
            score * key_scale * rsqrtf((float)index_heads * index_head_dim);
    }
}

__global__ void initial_ids_kernel(uint32_t *ids, uint32_t count) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) ids[index] = index;
}

__global__ void index_reduce_kernel(
        float *scores,
        const float *dots,
        const hip_bfloat16 *head_weights,
        const float *query_scales,
        const float *key_scales,
        uint32_t index_heads,
        uint32_t index_head_dim) {
    const uint32_t key = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float partial = 0.0f;
    for (uint32_t head = tid; head < index_heads; head += blockDim.x) {
        const float scale = query_scales ? query_scales[head] : 1.0f;
        partial += to_float(head_weights[head]) * scale *
            fmaxf(dots[(uint64_t)head * gridDim.x + key], 0.0f);
    }
    __shared__ float reduction[kThreads];
    reduction[tid] = partial;
    __syncthreads();
    for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
        if (tid < width) reduction[tid] += reduction[tid + width];
        __syncthreads();
    }
    if (tid == 0u) {
        const float key_scale = key_scales ? key_scales[key] : 1.0f;
        scores[key] = reduction[0] * key_scale *
            rsqrtf((float)index_heads * index_head_dim);
    }
}

__global__ void mask_padding_kernel(
        uint32_t *selected_ids,
        const float *sorted_scores,
        uint32_t selected_count) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < selected_count && sorted_scores[index] == -INFINITY) {
        selected_ids[index] = UINT32_MAX;
    }
}

__global__ void init_segmented_topk_kernel(
        uint32_t *initial_ids,
        int *begin_offsets,
        int *end_offsets,
        uint32_t first_visible,
        uint32_t query_count,
        uint32_t max_visible,
        uint32_t total_items) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < total_items) {
        initial_ids[index] = index % max_visible;
    }
    if (index < query_count) {
        const int base = static_cast<int>(index * max_visible);
        begin_offsets[index] = base;
        end_offsets[index] = base + static_cast<int>(first_visible + index);
    }
}

__global__ void extract_topk_batch_kernel(
        uint32_t *selected_ids,
        const float *sorted_scores,
        const uint32_t *sorted_ids,
        uint32_t first_visible,
        uint32_t max_visible,
        uint32_t top_k) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t q = blockIdx.y;
    if (i >= top_k) return;
    const uint32_t valid = first_visible + q;
    const uint64_t src = (uint64_t)q * max_visible + i;
    const uint64_t dst = (uint64_t)q * top_k + i;
    if (i >= valid || sorted_scores[src] == -INFINITY) {
        selected_ids[dst] = UINT32_MAX;
    } else {
        selected_ids[dst] = sorted_ids[src];
    }
}

__device__ inline float dsa_fadd_strict(float a, float b) {
    float r = a + b;
    asm volatile("" : "+v"(r));
    return r;
}

__global__ void index_reduce_batch_32h_kernel(
        float *scores,
        const float *dots,
        const hip_bfloat16 *head_weights,
        const float *query_scales,
        const float *key_scales,
        uint32_t first_visible,
        uint32_t max_visible,
        uint32_t index_head_dim) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t key = blockIdx.x * 8u + wave;
    const uint32_t q = blockIdx.y;
    const uint32_t valid = first_visible + q;
    const float inv_norm = rsqrtf((float)32u * index_head_dim);

    if (warpSize == 32) {
        if (key >= valid) return;
        const uint64_t qh = (uint64_t)q * 32u + lane;
        const float scale = query_scales ? query_scales[qh] : 1.0f;
        const float prod = to_float(head_weights[qh]) * scale *
            fmaxf(dots[qh * max_visible + key], 0.0f);
        float v = dsa_fadd_strict(0.0f, prod);
        v = dsa_fadd_strict(v, __shfl_down(v, 16));
        v = dsa_fadd_strict(v, __shfl_down(v, 8));
        v = dsa_fadd_strict(v, __shfl_down(v, 4));
        v = dsa_fadd_strict(v, __shfl_down(v, 2));
        v = dsa_fadd_strict(v, __shfl_down(v, 1));
        if (lane == 0u) {
            const float key_scale = key_scales ? key_scales[key] : 1.0f;
            scores[(uint64_t)q * max_visible + key] = v * key_scale * inv_norm;
        }
        return;
    }

    __shared__ float sm[8][32];
    float v = 0.0f;
    if (key < valid) {
        const uint64_t qh = (uint64_t)q * 32u + lane;
        const float scale = query_scales ? query_scales[qh] : 1.0f;
        v += to_float(head_weights[qh]) * scale *
            fmaxf(dots[qh * max_visible + key], 0.0f);
    }
    sm[wave][lane] = v;
    __syncthreads();
    for (uint32_t width = 16u; width > 0u; width /= 2u) {
        if (lane < width) sm[wave][lane] += sm[wave][lane + width];
        __syncthreads();
    }
    if (lane == 0u && key < valid) {
        const float key_scale = key_scales ? key_scales[key] : 1.0f;
        scores[(uint64_t)q * max_visible + key] =
            sm[wave][0] * key_scale * inv_norm;
    }
}

__global__ void index_reduce_batch_general_kernel(
        float *scores,
        const float *dots,
        const hip_bfloat16 *head_weights,
        const float *query_scales,
        const float *key_scales,
        uint32_t first_visible,
        uint32_t max_visible,
        uint32_t index_heads,
        uint32_t index_head_dim) {
    const uint32_t key = blockIdx.x;
    const uint32_t q = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (key >= first_visible + q) return;
    float partial = 0.0f;
    for (uint32_t head = tid; head < index_heads; head += blockDim.x) {
        const uint64_t qh = (uint64_t)q * index_heads + head;
        const float scale = query_scales ? query_scales[qh] : 1.0f;
        partial += to_float(head_weights[qh]) * scale *
            fmaxf(dots[qh * max_visible + key], 0.0f);
    }
    __shared__ float reduction[kThreads];
    reduction[tid] = partial;
    __syncthreads();
    for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
        if (tid < width) reduction[tid] += reduction[tid + width];
        __syncthreads();
    }
    if (tid == 0u) {
        const float key_scale = key_scales ? key_scales[key] : 1.0f;
        scores[(uint64_t)q * max_visible + key] = reduction[0] * key_scale *
            rsqrtf((float)index_heads * index_head_dim);
    }
}

__device__ inline float dsa_reduce_256_sum_w32(const float *sm, uint32_t lane) {
    const float a0 = dsa_fadd_strict(sm[lane], sm[lane + 128u]);
    const float a1 = dsa_fadd_strict(sm[lane + 64u], sm[lane + 192u]);
    const float a2 = dsa_fadd_strict(sm[lane + 32u], sm[lane + 160u]);
    const float a3 = dsa_fadd_strict(sm[lane + 96u], sm[lane + 224u]);
    const float b0 = dsa_fadd_strict(a0, a1);
    const float b1 = dsa_fadd_strict(a2, a3);
    float v = dsa_fadd_strict(b0, b1);
    v = dsa_fadd_strict(v, __shfl_down(v, 16));
    v = dsa_fadd_strict(v, __shfl_down(v, 8));
    v = dsa_fadd_strict(v, __shfl_down(v, 4));
    v = dsa_fadd_strict(v, __shfl_down(v, 2));
    v = dsa_fadd_strict(v, __shfl_down(v, 1));
    return v;
}

__device__ inline float dsa_reduce_256_max_w32(const float *sm, uint32_t lane) {
    float v = fmaxf(
        fmaxf(fmaxf(sm[lane], sm[lane + 128u]),
              fmaxf(sm[lane + 64u], sm[lane + 192u])),
        fmaxf(fmaxf(sm[lane + 32u], sm[lane + 160u]),
              fmaxf(sm[lane + 96u], sm[lane + 224u])));
    v = fmaxf(v, __shfl_down(v, 16));
    v = fmaxf(v, __shfl_down(v, 8));
    v = fmaxf(v, __shfl_down(v, 4));
    v = fmaxf(v, __shfl_down(v, 2));
    v = fmaxf(v, __shfl_down(v, 1));
    return v;
}

__global__ void sparse_scores_kernel(
        float *scores,
        const hip_bfloat16 *query,
        const hip_bfloat16 *cache,
        const uint32_t *selected_ids,
        uint32_t selected_count,
        uint32_t cache_dim,
        float attention_scale) {
    const uint32_t selected = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (selected >= selected_count) return;
    const uint32_t token = selected_ids ? selected_ids[selected] : selected;
    if (token == UINT32_MAX) {
        if (tid == 0u) {
            scores[(uint64_t)head * selected_count + selected] = -INFINITY;
        }
        return;
    }
    const hip_bfloat16 *head_query = query + (uint64_t)head * cache_dim;
    const hip_bfloat16 *row = cache + (uint64_t)token * cache_dim;
    float partial = 0.0f;
    for (uint32_t d = tid; d < cache_dim; d += blockDim.x) {
        partial += to_float(head_query[d]) * to_float(row[d]);
    }
    __shared__ float reduction[kThreads];
    reduction[tid] = partial;
    __syncthreads();
    if (warpSize == 32) {
        if (tid < 32u) {
            const float sum = dsa_reduce_256_sum_w32(reduction, tid);
            if (tid == 0u) {
                scores[(uint64_t)head * selected_count + selected] =
                    sum * attention_scale;
            }
        }
        return;
    }
    for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
        if (tid < width) reduction[tid] += reduction[tid + width];
        __syncthreads();
    }
    if (tid == 0u) {
        scores[(uint64_t)head * selected_count + selected] =
            reduction[0] * attention_scale;
    }
}

__global__ void sparse_softmax_kernel(
        hip_bfloat16 *probabilities,
        const float *scores,
        uint32_t selected_count) {
    const uint32_t head = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = (uint64_t)head * selected_count;
    __shared__ float reduction[kThreads];
    __shared__ float maximum;
    __shared__ float denominator;
    float local_maximum = -INFINITY;
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        local_maximum = fmaxf(local_maximum, scores[base + selected]);
    }
    reduction[tid] = local_maximum;
    __syncthreads();
    if (warpSize == 32) {
        if (tid < 32u) {
            const float m = dsa_reduce_256_max_w32(reduction, tid);
            if (tid == 0u) maximum = m;
        }
        __syncthreads();
    } else {
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] = fmaxf(
                reduction[tid], reduction[tid + width]);
            __syncthreads();
        }
        if (tid == 0u) maximum = reduction[0];
        __syncthreads();
    }
    if (maximum == -INFINITY) {
        for (uint32_t selected = tid; selected < selected_count;
             selected += blockDim.x) {
            probabilities[base + selected] = to_bf16(0.0f);
        }
        return;
    }
    float local_sum = 0.0f;
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        local_sum += expf(scores[base + selected] - maximum);
    }
    reduction[tid] = local_sum;
    __syncthreads();
    if (warpSize == 32) {
        if (tid < 32u) {
            const float s = dsa_reduce_256_sum_w32(reduction, tid);
            if (tid == 0u) denominator = s;
        }
        __syncthreads();
    } else {
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] += reduction[tid + width];
            __syncthreads();
        }
        if (tid == 0u) denominator = reduction[0];
        __syncthreads();
    }
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        probabilities[base + selected] = to_bf16(
            expf(scores[base + selected] - maximum) / denominator);
    }
}

constexpr uint32_t kSparseValuesLatentTile = 8u;

__global__ void sparse_values_kernel(
        hip_bfloat16 *output,
        const hip_bfloat16 *probabilities,
        const hip_bfloat16 *cache,
        const uint32_t *selected_ids,
        uint32_t selected_count,
        uint32_t cache_dim,
        uint32_t latent_dim) {
    const uint32_t latent_base = blockIdx.x * kSparseValuesLatentTile;
    const uint32_t head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (latent_base >= latent_dim) return;
    const uint32_t count = (latent_base + kSparseValuesLatentTile <= latent_dim) ?
        kSparseValuesLatentTile : (latent_dim - latent_base);
    float partial[kSparseValuesLatentTile];
#pragma unroll
    for (uint32_t j = 0u; j < kSparseValuesLatentTile; j++) partial[j] = 0.0f;
    const hip_bfloat16 *head_probs =
        probabilities + (uint64_t)head * selected_count;
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        const uint32_t token = selected_ids ? selected_ids[selected] : selected;
        if (token == UINT32_MAX) continue;
        const float prob = to_float(head_probs[selected]);
        const hip_bfloat16 *row =
            cache + (uint64_t)token * cache_dim + latent_base;
#pragma unroll
        for (uint32_t j = 0u; j < kSparseValuesLatentTile; j++) {
            if (j < count) {
                partial[j] += prob * to_float(row[j]);
            }
        }
    }
    if (warpSize == 32) {
        __shared__ float sm[kSparseValuesLatentTile][kThreads];
#pragma unroll
        for (uint32_t j = 0u; j < kSparseValuesLatentTile; j++) {
            sm[j][tid] = partial[j];
        }
        __syncthreads();
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (wave < count) {
            const float sum = dsa_reduce_256_sum_w32(sm[wave], lane);
            if (lane == 0u) {
                output[(uint64_t)head * latent_dim + latent_base + wave] =
                    to_bf16(sum);
            }
        }
        return;
    }
    __shared__ float reduction[kThreads];
    for (uint32_t j = 0u; j < count; j++) {
        reduction[tid] = partial[j];
        __syncthreads();
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] += reduction[tid + width];
            __syncthreads();
        }
        if (tid == 0u) {
            output[(uint64_t)head * latent_dim + latent_base + j] =
                to_bf16(reduction[0]);
        }
        __syncthreads();
    }
}

constexpr uint32_t kCausalScoreQTile = 8u;

__global__ void causal_sparse_scores_batch_kernel(
        float *scores,
        const hip_bfloat16 *queries,
        const hip_bfloat16 *cache,
        uint32_t first_visible,
        uint32_t query_count,
        uint32_t max_visible,
        uint32_t attention_heads,
        uint32_t cache_dim,
        float attention_scale) {
    const uint32_t key = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t q_base = blockIdx.z * kCausalScoreQTile;
    const uint32_t tid = threadIdx.x;
    if (key >= max_visible || q_base >= query_count) return;
    const uint32_t q_end = (q_base + kCausalScoreQTile <= query_count) ?
        (q_base + kCausalScoreQTile) : query_count;
    if (key >= first_visible + q_end - 1u) return;

    const hip_bfloat16 *row = cache + (uint64_t)key * cache_dim;
    const float c0 = (tid < cache_dim) ? to_float(row[tid]) : 0.0f;
    const float c1 = (tid + 256u < cache_dim) ? to_float(row[tid + 256u]) : 0.0f;
    const float c2 = (tid + 512u < cache_dim) ? to_float(row[tid + 512u]) : 0.0f;

    const uint32_t nq = q_end - q_base;
    if (warpSize == 32 && cache_dim <= 768u) {
        __shared__ float sm[kCausalScoreQTile][kThreads];
#pragma unroll
        for (uint32_t j = 0u; j < kCausalScoreQTile; j++) {
            float p = 0.0f;
            if (j < nq && key < first_visible + q_base + j) {
                const hip_bfloat16 *hq = queries +
                    (((uint64_t)(q_base + j) * attention_heads + head) * cache_dim);
                if (tid < cache_dim) p += to_float(hq[tid]) * c0;
                if (tid + 256u < cache_dim) p += to_float(hq[tid + 256u]) * c1;
                if (tid + 512u < cache_dim) p += to_float(hq[tid + 512u]) * c2;
            }
            sm[j][tid] = p;
        }
        __syncthreads();
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (wave < nq && key < first_visible + q_base + wave) {
            const float sum = dsa_reduce_256_sum_w32(sm[wave], lane);
            if (lane == 0u) {
                scores[(((uint64_t)(q_base + wave) * attention_heads + head) *
                        max_visible) + key] = sum * attention_scale;
            }
        }
        return;
    }

    __shared__ float reduction[kThreads];
    for (uint32_t j = 0u; j < nq; j++) {
        const uint32_t q = q_base + j;
        if (key >= first_visible + q) continue;
        const hip_bfloat16 *hq = queries +
            (((uint64_t)q * attention_heads + head) * cache_dim);
        float partial = 0.0f;
        for (uint32_t d = tid; d < cache_dim; d += blockDim.x) {
            partial += to_float(hq[d]) * to_float(row[d]);
        }
        reduction[tid] = partial;
        __syncthreads();
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] += reduction[tid + width];
            __syncthreads();
        }
        if (tid == 0u) {
            scores[(((uint64_t)q * attention_heads + head) *
                    max_visible) + key] = reduction[0] * attention_scale;
        }
        __syncthreads();
    }
}

__global__ void causal_sparse_softmax_batch_kernel(
        hip_bfloat16 *probabilities,
        const float *scores,
        uint32_t first_visible,
        uint32_t max_visible,
        uint32_t attention_heads) {
    const uint32_t head = blockIdx.x;
    const uint32_t q = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t selected_count = first_visible + q;
    const uint64_t base =
        ((uint64_t)q * attention_heads + head) * max_visible;
    __shared__ float reduction[kThreads];
    __shared__ float maximum;
    __shared__ float denominator;
    float local_maximum = -INFINITY;
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        local_maximum = fmaxf(local_maximum, scores[base + selected]);
    }
    reduction[tid] = local_maximum;
    __syncthreads();
    if (warpSize == 32) {
        if (tid < 32u) {
            const float m = dsa_reduce_256_max_w32(reduction, tid);
            if (tid == 0u) maximum = m;
        }
        __syncthreads();
    } else {
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] = fmaxf(
                reduction[tid], reduction[tid + width]);
            __syncthreads();
        }
        if (tid == 0u) maximum = reduction[0];
        __syncthreads();
    }
    float local_sum = 0.0f;
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        local_sum += expf(scores[base + selected] - maximum);
    }
    reduction[tid] = local_sum;
    __syncthreads();
    if (warpSize == 32) {
        if (tid < 32u) {
            const float s = dsa_reduce_256_sum_w32(reduction, tid);
            if (tid == 0u) denominator = s;
        }
        __syncthreads();
    } else {
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] += reduction[tid + width];
            __syncthreads();
        }
        if (tid == 0u) denominator = reduction[0];
        __syncthreads();
    }
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        probabilities[base + selected] = to_bf16(
            expf(scores[base + selected] - maximum) / denominator);
    }
}

__global__ void causal_sparse_values_batch_kernel(
        hip_bfloat16 *output,
        const hip_bfloat16 *probabilities,
        const hip_bfloat16 *cache,
        uint32_t first_visible,
        uint32_t max_visible,
        uint32_t attention_heads,
        uint32_t cache_dim,
        uint32_t latent_dim) {
    const uint32_t latent_base = blockIdx.x * kSparseValuesLatentTile;
    const uint32_t head = blockIdx.y;
    const uint32_t q = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    if (latent_base >= latent_dim) return;
    const uint32_t selected_count = first_visible + q;
    const uint32_t count = (latent_base + kSparseValuesLatentTile <= latent_dim) ?
        kSparseValuesLatentTile : (latent_dim - latent_base);
    float partial[kSparseValuesLatentTile];
#pragma unroll
    for (uint32_t j = 0u; j < kSparseValuesLatentTile; j++) partial[j] = 0.0f;
    const hip_bfloat16 *head_probs = probabilities +
        ((uint64_t)q * attention_heads + head) * max_visible;
    for (uint32_t selected = tid; selected < selected_count;
         selected += blockDim.x) {
        const float prob = to_float(head_probs[selected]);
        const hip_bfloat16 *row =
            cache + (uint64_t)selected * cache_dim + latent_base;
#pragma unroll
        for (uint32_t j = 0u; j < kSparseValuesLatentTile; j++) {
            if (j < count) {
                partial[j] += prob * to_float(row[j]);
            }
        }
    }
    const uint64_t out_base =
        ((uint64_t)q * attention_heads + head) * latent_dim + latent_base;
    if (warpSize == 32) {
        __shared__ float sm[kSparseValuesLatentTile][kThreads];
#pragma unroll
        for (uint32_t j = 0u; j < kSparseValuesLatentTile; j++) {
            sm[j][tid] = partial[j];
        }
        __syncthreads();
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (wave < count) {
            const float sum = dsa_reduce_256_sum_w32(sm[wave], lane);
            if (lane == 0u) {
                output[out_base + wave] = to_bf16(sum);
            }
        }
        return;
    }
    __shared__ float reduction[kThreads];
    for (uint32_t j = 0u; j < count; j++) {
        reduction[tid] = partial[j];
        __syncthreads();
        for (uint32_t width = blockDim.x / 2u; width > 0u; width /= 2u) {
            if (tid < width) reduction[tid] += reduction[tid + width];
            __syncthreads();
        }
        if (tid == 0u) {
            output[out_base + j] = to_bf16(reduction[0]);
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" bool k31_dsa_layer_norm_bf16(
        void *output,
        const void *input,
        const void *gamma,
        const void *beta,
        uint32_t vector_count,
        uint32_t head_dim,
        float epsilon,
        void *stream_pointer) {
    if (head_dim == 0u || !isfinite(epsilon) || epsilon < 0.0f) return false;
    if (vector_count == 0u) return true;
    if (!output || !input || !gamma || !beta || vector_count > 65535u) {
        return false;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    hipLaunchKernelGGL(layer_norm_kernel, dim3(vector_count), dim3(kThreads),
                       0, stream,
                       static_cast<hip_bfloat16 *>(output),
                       static_cast<const hip_bfloat16 *>(input),
                       static_cast<const hip_bfloat16 *>(gamma),
                       static_cast<const hip_bfloat16 *>(beta),
                       head_dim, epsilon);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool k31_dsa_index_scores_f32(
        void *scores,
        const void *queries,
        const void *keys,
        const void *head_weights,
        const void *query_scales,
        const void *key_scales,
        uint32_t query_count,
        uint32_t key_count,
        uint32_t index_heads,
        uint32_t index_head_dim,
        void *stream_pointer) {
    if (index_heads == 0u || index_head_dim == 0u) return false;
    if (query_count == 0u || key_count == 0u) return true;
    if (!scores || !queries || !keys || !head_weights ||
        query_count > 65535u) {
        return false;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    hipLaunchKernelGGL(index_scores_kernel, dim3(key_count, query_count),
                       dim3(kThreads), 0, stream,
                       static_cast<float *>(scores),
                       static_cast<const hip_bfloat16 *>(queries),
                       static_cast<const hip_bfloat16 *>(keys),
                       static_cast<const hip_bfloat16 *>(head_weights),
                       static_cast<const float *>(query_scales),
                       static_cast<const float *>(key_scales),
                       index_heads, index_head_dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool k31_dsa_index_reduce_f32(
        void *scores,
        const void *head_dot_products,
        const void *head_weights,
        const void *query_scales,
        const void *key_scales,
        uint32_t key_count,
        uint32_t index_heads,
        uint32_t index_head_dim,
        void *stream_pointer) {
    if (key_count == 0u) return true;
    if (!scores || !head_dot_products || !head_weights ||
        index_heads == 0u || index_head_dim == 0u) return false;
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    hipLaunchKernelGGL(index_reduce_kernel, dim3(key_count), dim3(kThreads),
                       0, stream, static_cast<float *>(scores),
                       static_cast<const float *>(head_dot_products),
                       static_cast<const hip_bfloat16 *>(head_weights),
                       static_cast<const float *>(query_scales),
                       static_cast<const float *>(key_scales),
                       index_heads, index_head_dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool k31_dsa_index_reduce_batch_f32(
        void *scores,
        const void *head_dot_products,
        const void *head_weights,
        const void *query_scales,
        const void *key_scales,
        uint32_t first_visible,
        uint32_t query_count,
        uint32_t max_visible,
        uint32_t index_heads,
        uint32_t index_head_dim,
        void *stream_pointer) {
    if (query_count == 0u || max_visible == 0u) return true;
    if (!scores || !head_dot_products || !head_weights ||
        first_visible == 0u || index_heads == 0u || index_head_dim == 0u ||
        query_count > 65535u ||
        first_visible > UINT32_MAX - query_count + 1u ||
        first_visible + query_count - 1u > max_visible) {
        return false;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    if (index_heads == 32u) {
        const uint32_t key_blocks = (max_visible + 7u) / 8u;
        hipLaunchKernelGGL(index_reduce_batch_32h_kernel,
                           dim3(key_blocks, query_count), dim3(kThreads),
                           0, stream,
                           static_cast<float *>(scores),
                           static_cast<const float *>(head_dot_products),
                           static_cast<const hip_bfloat16 *>(head_weights),
                           static_cast<const float *>(query_scales),
                           static_cast<const float *>(key_scales),
                           first_visible, max_visible, index_head_dim);
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL(index_reduce_batch_general_kernel,
                       dim3(max_visible, query_count), dim3(kThreads),
                       0, stream,
                       static_cast<float *>(scores),
                       static_cast<const float *>(head_dot_products),
                       static_cast<const hip_bfloat16 *>(head_weights),
                       static_cast<const float *>(query_scales),
                       static_cast<const float *>(key_scales),
                       first_visible, max_visible, index_heads, index_head_dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool k31_dsa_topk_workspace_bytes(
        uint32_t token_count,
        void *stream,
        size_t *workspace_bytes) {
    if (!workspace_bytes) return false;
    *workspace_bytes = 0;
    size_t sorted_scores, sorted_ids, initial_ids, sort;
    return topk_layout(token_count, stream, &sorted_scores, &sorted_ids,
                       &initial_ids, &sort, workspace_bytes);
}

extern "C" bool k31_dsa_topk_batch_workspace_bytes(
        uint32_t query_count,
        uint32_t max_visible,
        void *stream,
        size_t *workspace_bytes) {
    if (!workspace_bytes) return false;
    *workspace_bytes = 0;
    size_t sorted_scores, sorted_ids, initial_ids, beg_off, end_off, sort;
    return topk_batch_layout(query_count, max_visible, stream,
                             &sorted_scores, &sorted_ids, &initial_ids,
                             &beg_off, &end_off, &sort, workspace_bytes);
}

extern "C" bool k31_dsa_topk_batch_f32(
        void *selected_ids,
        const void *scores,
        uint32_t first_visible,
        uint32_t query_count,
        uint32_t max_visible,
        uint32_t top_k,
        void *workspace,
        size_t workspace_bytes,
        void *stream_pointer) {
    if (!selected_ids || !scores || first_visible == 0u ||
        query_count == 0u || max_visible == 0u || top_k == 0u ||
        query_count > 65535u ||
        first_visible > UINT32_MAX - query_count + 1u ||
        first_visible + query_count - 1u > max_visible) {
        return false;
    }
    size_t sorted_scores_offset, sorted_ids_offset, initial_ids_offset;
    size_t begin_offsets_offset, end_offsets_offset, sort_offset, required;
    if (!topk_batch_layout(query_count, max_visible, stream_pointer,
                           &sorted_scores_offset, &sorted_ids_offset,
                           &initial_ids_offset, &begin_offsets_offset,
                           &end_offsets_offset, &sort_offset, &required) ||
        !workspace || workspace_bytes < required) {
        return false;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    uint8_t *bytes = static_cast<uint8_t *>(workspace);
    float *sorted_scores = reinterpret_cast<float *>(bytes + sorted_scores_offset);
    uint32_t *sorted_ids = reinterpret_cast<uint32_t *>(bytes + sorted_ids_offset);
    uint32_t *initial_ids = reinterpret_cast<uint32_t *>(bytes + initial_ids_offset);
    int *begin_offsets = reinterpret_cast<int *>(bytes + begin_offsets_offset);
    int *end_offsets = reinterpret_cast<int *>(bytes + end_offsets_offset);
    void *sort_workspace = bytes + sort_offset;
    size_t sort_bytes = required - sort_offset;
    const uint32_t total_items = query_count * max_visible;
    const uint32_t init_count = total_items > query_count ? total_items : query_count;
    hipLaunchKernelGGL(init_segmented_topk_kernel,
                       dim3((init_count + kThreads - 1u) / kThreads),
                       dim3(kThreads), 0, stream,
                       initial_ids, begin_offsets, end_offsets,
                       first_visible, query_count, max_visible, total_items);
    if (hipGetLastError() != hipSuccess) return false;
    if (hipcub::DeviceSegmentedRadixSort::SortPairsDescending(
            sort_workspace, sort_bytes,
            static_cast<const float *>(scores), sorted_scores,
            initial_ids, sorted_ids,
            static_cast<int>(total_items), static_cast<int>(query_count),
            begin_offsets, end_offsets, 0, 32, stream) != hipSuccess) {
        return false;
    }
    hipLaunchKernelGGL(extract_topk_batch_kernel,
                       dim3((top_k + kThreads - 1u) / kThreads, query_count),
                       dim3(kThreads), 0, stream,
                       static_cast<uint32_t *>(selected_ids),
                       sorted_scores, sorted_ids,
                       first_visible, max_visible, top_k);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool k31_dsa_topk_f32(
        void *selected_ids,
        const void *scores,
        uint32_t token_count,
        uint32_t top_k,
        void *workspace,
        size_t workspace_bytes,
        void *stream_pointer) {
    if (!selected_ids || !scores || top_k == 0u) return false;
    size_t sorted_scores_offset, sorted_ids_offset, initial_ids_offset;
    size_t sort_offset, required;
    if (!topk_layout(token_count, stream_pointer, &sorted_scores_offset,
                     &sorted_ids_offset, &initial_ids_offset, &sort_offset,
                     &required) ||
        !workspace || workspace_bytes < required) {
        return false;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    uint8_t *bytes = static_cast<uint8_t *>(workspace);
    float *sorted_scores = reinterpret_cast<float *>(bytes + sorted_scores_offset);
    uint32_t *sorted_ids = reinterpret_cast<uint32_t *>(bytes + sorted_ids_offset);
    uint32_t *initial_ids = reinterpret_cast<uint32_t *>(bytes + initial_ids_offset);
    void *sort_workspace = bytes + sort_offset;
    size_t sort_bytes = required - sort_offset;
    hipLaunchKernelGGL(initial_ids_kernel,
                       dim3((token_count + kThreads - 1u) / kThreads),
                       dim3(kThreads), 0, stream, initial_ids, token_count);
    if (hipGetLastError() != hipSuccess) return false;
    const size_t selected_bytes = (size_t)top_k * sizeof(uint32_t);
    if (hipMemsetAsync(selected_ids, 0xff, selected_bytes, stream) != hipSuccess) {
        return false;
    }
    if (hipcub::DeviceRadixSort::SortPairsDescending(
            sort_workspace, sort_bytes,
            static_cast<const float *>(scores), sorted_scores,
            initial_ids, sorted_ids, static_cast<int>(token_count),
            0, 32, stream) != hipSuccess) {
        return false;
    }
    const uint32_t selected_count =
        token_count < top_k ? token_count : top_k;
    if (hipMemcpyAsync(selected_ids, sorted_ids,
                       (size_t)selected_count * sizeof(uint32_t),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        return false;
    }
    hipLaunchKernelGGL(mask_padding_kernel,
                       dim3((selected_count + kThreads - 1u) / kThreads),
                       dim3(kThreads), 0, stream,
                       static_cast<uint32_t *>(selected_ids), sorted_scores,
                       selected_count);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool k31_dsa_sparse_attention_bf16(
        void *latent_output,
        void *score_workspace,
        void *probability_workspace,
        const void *absorbed_q,
        const void *cache,
        const void *selected_ids,
        uint32_t selected_count,
        uint32_t attention_heads,
        uint32_t cache_dim,
        uint32_t latent_dim,
        float attention_scale,
        void *stream_pointer) {
    if (!latent_output || attention_heads == 0u || cache_dim == 0u ||
        latent_dim == 0u || latent_dim > cache_dim ||
        attention_heads > 65535u || latent_dim > 65535u ||
        !isfinite(attention_scale) || attention_scale <= 0.0f) {
        return false;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    if (selected_count == 0u) {
        const uint64_t bytes = (uint64_t)attention_heads * latent_dim *
                               sizeof(hip_bfloat16);
        return bytes <= SIZE_MAX &&
               hipMemsetAsync(latent_output, 0, (size_t)bytes, stream) ==
                   hipSuccess;
    }
    if (!score_workspace || !probability_workspace || !absorbed_q || !cache) {
        return false;
    }
    hipLaunchKernelGGL(sparse_scores_kernel,
                       dim3(selected_count, attention_heads),
                       dim3(kThreads), 0, stream,
                       static_cast<float *>(score_workspace),
                       static_cast<const hip_bfloat16 *>(absorbed_q),
                       static_cast<const hip_bfloat16 *>(cache),
                       static_cast<const uint32_t *>(selected_ids),
                       selected_count, cache_dim, attention_scale);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(sparse_softmax_kernel, dim3(attention_heads),
                       dim3(kThreads), 0, stream,
                       static_cast<hip_bfloat16 *>(probability_workspace),
                       static_cast<const float *>(score_workspace),
                       selected_count);
    if (hipGetLastError() != hipSuccess) return false;
    const uint32_t latent_tiles =
        (latent_dim + kSparseValuesLatentTile - 1u) / kSparseValuesLatentTile;
    hipLaunchKernelGGL(sparse_values_kernel,
                       dim3(latent_tiles, attention_heads), dim3(kThreads),
                       0, stream,
                       static_cast<hip_bfloat16 *>(latent_output),
                       static_cast<const hip_bfloat16 *>(probability_workspace),
                       static_cast<const hip_bfloat16 *>(cache),
                       static_cast<const uint32_t *>(selected_ids),
                       selected_count, cache_dim, latent_dim);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool k31_dsa_causal_sparse_attention_batch_bf16(
        void *latent_output,
        void *score_workspace,
        void *probability_workspace,
        const void *absorbed_q,
        const void *cache,
        uint32_t first_visible,
        uint32_t query_count,
        uint32_t attention_heads,
        uint32_t cache_dim,
        uint32_t latent_dim,
        float attention_scale,
        void *stream_pointer) {
    if (!latent_output || !score_workspace || !probability_workspace ||
        !absorbed_q || !cache || first_visible == 0u || query_count == 0u ||
        attention_heads == 0u || cache_dim == 0u || latent_dim == 0u ||
        latent_dim > cache_dim || attention_heads > 65535u ||
        query_count > 65535u || !isfinite(attention_scale) ||
        attention_scale <= 0.0f) {
        return false;
    }
    const uint32_t max_visible = first_visible + query_count - 1u;
    hipStream_t stream = static_cast<hipStream_t>(stream_pointer);
    const uint32_t q_tiles =
        (query_count + kCausalScoreQTile - 1u) / kCausalScoreQTile;
    hipLaunchKernelGGL(causal_sparse_scores_batch_kernel,
                       dim3(max_visible, attention_heads, q_tiles),
                       dim3(kThreads), 0, stream,
                       static_cast<float *>(score_workspace),
                       static_cast<const hip_bfloat16 *>(absorbed_q),
                       static_cast<const hip_bfloat16 *>(cache),
                       first_visible, query_count, max_visible,
                       attention_heads, cache_dim, attention_scale);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(causal_sparse_softmax_batch_kernel,
                       dim3(attention_heads, query_count),
                       dim3(kThreads), 0, stream,
                       static_cast<hip_bfloat16 *>(probability_workspace),
                       static_cast<const float *>(score_workspace),
                       first_visible, max_visible, attention_heads);
    if (hipGetLastError() != hipSuccess) return false;
    const uint32_t latent_tiles =
        (latent_dim + kSparseValuesLatentTile - 1u) / kSparseValuesLatentTile;
    hipLaunchKernelGGL(causal_sparse_values_batch_kernel,
                       dim3(latent_tiles, attention_heads, query_count),
                       dim3(kThreads), 0, stream,
                       static_cast<hip_bfloat16 *>(latent_output),
                       static_cast<const hip_bfloat16 *>(probability_workspace),
                       static_cast<const hip_bfloat16 *>(cache),
                       first_visible, max_visible, attention_heads,
                       cache_dim, latent_dim);
    return hipGetLastError() == hipSuccess;
}

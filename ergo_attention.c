#include "ergo_attention.h"

#include "ergo_ops.h"

#include <math.h>
#include <stdlib.h>

static uint64_t attention_first_pos(uint32_t layer, uint64_t q_pos)
{
    if (ergo_layer_is_global(layer)) {
        return 0u;
    }
    /* Window of 512 tokens including self: q_pos - 511 .. q_pos. */
    return q_pos >= (uint64_t)(ERGO_LOCAL_WINDOW - 1u)
               ? (q_pos - (uint64_t)(ERGO_LOCAL_WINDOW - 1u))
               : 0u;
}

static bool attend_one_position(uint16_t            *out_bf16,
                                const uint16_t      *q_bf16,
                                const ergo_kv_cache *kv,
                                const uint16_t      *chunk_k,
                                const uint16_t      *chunk_v,
                                uint64_t             chunk_first_pos,
                                uint32_t             layer,
                                uint64_t             q_pos)
{
    const uint64_t first_k = attention_first_pos(layer, q_pos);
    const size_t span = (size_t)(q_pos - first_k + 1u);
    float *scores = malloc(span * sizeof *scores);
    if (scores == NULL) {
        return false;
    }
    const float scale = 1.0f / sqrtf((float)ERGO_HEAD_DIM);

    for (uint32_t qh = 0u; qh < ERGO_ATTENTION_HEADS; qh++) {
        const uint32_t kvh = qh / ERGO_KV_GROUPS;
        const uint16_t *q_head = q_bf16 + (size_t)qh * ERGO_HEAD_DIM;
        float q_f32[ERGO_HEAD_DIM];
        for (uint32_t d = 0u; d < ERGO_HEAD_DIM; d++) {
            q_f32[d] = ergo_bf16_to_f32(q_head[d]);
        }

        float max_score = -INFINITY;
        for (size_t i = 0u; i < span; i++) {
            const uint64_t k_pos = first_k + (uint64_t)i;
            const uint16_t *k_tok =
                (k_pos >= chunk_first_pos)
                    ? (chunk_k + (size_t)(k_pos - chunk_first_pos) * ERGO_KV_TOKEN_ELEMS)
                    : ergo_kv_k_ptr(kv, layer, k_pos);
            const uint16_t *k_head = k_tok + (size_t)kvh * ERGO_HEAD_DIM;

            float dot = 0.0f;
            for (uint32_t d = 0u; d < ERGO_HEAD_DIM; d++) {
                dot += q_f32[d] * ergo_bf16_to_f32(k_head[d]);
            }
            const float s = dot * scale;
            scores[i] = s;
            if (s > max_score) {
                max_score = s;
            }
        }

        float sum_exp = 0.0f;
        for (size_t i = 0u; i < span; i++) {
            const float e = expf(scores[i] - max_score);
            scores[i] = e;
            sum_exp += e;
        }
        const float inv_sum = 1.0f / sum_exp;
        for (size_t i = 0u; i < span; i++) {
            scores[i] = ergo_bf16_to_f32(ergo_f32_to_bf16_rne(scores[i] * inv_sum));
        }

        float acc[ERGO_HEAD_DIM];
        for (uint32_t d = 0u; d < ERGO_HEAD_DIM; d++) {
            acc[d] = 0.0f;
        }
        for (size_t i = 0u; i < span; i++) {
            const uint64_t k_pos = first_k + (uint64_t)i;
            const uint16_t *v_tok =
                (k_pos >= chunk_first_pos)
                    ? (chunk_v + (size_t)(k_pos - chunk_first_pos) * ERGO_KV_TOKEN_ELEMS)
                    : ergo_kv_v_ptr(kv, layer, k_pos);
            const uint16_t *v_head = v_tok + (size_t)kvh * ERGO_HEAD_DIM;
            const float p = scores[i];
            for (uint32_t d = 0u; d < ERGO_HEAD_DIM; d++) {
                acc[d] += p * ergo_bf16_to_f32(v_head[d]);
            }
        }

        uint16_t *o_head = out_bf16 + (size_t)qh * ERGO_HEAD_DIM;
        for (uint32_t d = 0u; d < ERGO_HEAD_DIM; d++) {
            o_head[d] = ergo_f32_to_bf16_rne(acc[d]);
        }
    }

    free(scores);
    return true;
}

bool ergo_attention_decode_cpu(uint16_t            *out_bf16,
                               const uint16_t      *q_bf16,
                               const uint16_t      *k_cur_bf16,
                               const uint16_t      *v_cur_bf16,
                               const ergo_kv_cache *kv,
                               uint32_t             layer,
                               uint64_t             q_pos)
{
    if (out_bf16 == NULL || q_bf16 == NULL || k_cur_bf16 == NULL ||
        v_cur_bf16 == NULL || kv == NULL || layer >= ERGO_LAYER_COUNT ||
        q_pos != kv->committed_len || q_pos >= kv->max_context) {
        return false;
    }
    return attend_one_position(out_bf16, q_bf16, kv, k_cur_bf16, v_cur_bf16,
                               q_pos, layer, q_pos);
}

bool ergo_attention_prefill_cpu(uint16_t            *out_bf16,
                                const uint16_t      *q_bf16,
                                const uint16_t      *k_chunk_bf16,
                                const uint16_t      *v_chunk_bf16,
                                const ergo_kv_cache *kv,
                                uint32_t             layer,
                                uint64_t             first_pos,
                                size_t               num_tokens)
{
    if (out_bf16 == NULL || q_bf16 == NULL || k_chunk_bf16 == NULL ||
        v_chunk_bf16 == NULL || kv == NULL || layer >= ERGO_LAYER_COUNT ||
        num_tokens == 0u || first_pos != kv->committed_len ||
        first_pos + num_tokens > kv->max_context) {
        return false;
    }
    for (size_t t = 0u; t < num_tokens; t++) {
        if (!attend_one_position(
                out_bf16 + t * ERGO_HIDDEN_SIZE,
                q_bf16 + t * ERGO_HIDDEN_SIZE,
                kv, k_chunk_bf16, v_chunk_bf16,
                first_pos, layer, first_pos + (uint64_t)t)) {
            return false;
        }
    }
    return true;
}

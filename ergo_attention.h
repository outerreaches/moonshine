#ifndef ERGO_ATTENTION_H
#define ERGO_ATTENTION_H

#include "ergo_architecture.h"
#include "ergo_kv.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * M2 CPU reference GQA attention for Amazon-FMR/Ergo:
 *   - 64 query heads, 8 KV heads (group size 8), head_dim = 128.
 *   - Scaling = 1 / sqrt(128).
 *   - Local layers (48/64): sliding window of 512 tokens inclusive of self
 *     (attends k_pos in [max(0, q_pos - 511), q_pos]).
 *   - Global layers (16/64): full causal [0, q_pos].
 *   - Softmax computed in F32; output rounded RNE to BF16.
 */

/* Single-token decode attention using committed KV history [0, q_pos) plus
 * uncommitted candidate (k_cur, v_cur) at q_pos (leaves KV untouched). */
bool ergo_attention_decode_cpu(uint16_t            *out_bf16,
                               const uint16_t      *q_bf16,
                               const uint16_t      *k_cur_bf16,
                               const uint16_t      *v_cur_bf16,
                               const ergo_kv_cache *kv,
                               uint32_t             layer,
                               uint64_t             q_pos);

/*
 * Multi-token causal prefill attention for `num_tokens` queries starting at
 * `first_pos` (where kv already holds committed positions [0, first_pos), and
 * chunk K/V holds [first_pos, first_pos + num_tokens)).
 * Guaranteed bit-identical to running ergo_attention_decode_cpu sequentially.
 */
bool ergo_attention_prefill_cpu(uint16_t            *out_bf16,
                                const uint16_t      *q_bf16,
                                const uint16_t      *k_chunk_bf16,
                                const uint16_t      *v_chunk_bf16,
                                const ergo_kv_cache *kv,
                                uint32_t             layer,
                                uint64_t             first_pos,
                                size_t               num_tokens);

#ifdef __cplusplus
}
#endif

#endif

#ifndef NC5F_PREFILL_OPS_H
#define NC5F_PREFILL_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Chunked WMMA prefill HIP kernels for Mistral 5.
 * Static Q8_128 matmuls reuse ergo_rocm_q8_128_gemm_wmma_bf16 (6x speedup on gfx1151);
 * Static BF16 matmuls reuse k3_rocm_blas_bf16_gemm_bf16 (hipBLASLt/hipBLAS);
 * Routed MXFP4 experts with m >= 16 reuse ergo_rocm_mxfp4_gemm_wmma_bf16 (cos = 1.0000000).
 */
/* Amortize Flash expert reads over larger prompts. Keep Nano's existing limit. */
#ifdef NC5F_VARIANT_NANO
#define NC5F_MAX_PREFILL_CHUNK 1024u
#else
#define NC5F_MAX_PREFILL_CHUNK 6144u
#endif

/* Initialize [T, 3, H] F32 HC streams from device/mapped token_ids[T]. */
bool nc5f_rocm_embed_init_hc_chunk(float          *streams_Tx3xH,
                                   const uint16_t *token_embd_bf16,
                                   const uint32_t *token_ids_dev,
                                   uint32_t        T,
                                   uint32_t        hidden_size,
                                   void           *stream);

/* Fused T-token causal Conv1d (K=4) + SiLU keeping conv_state[3, 28160] in registers across T tokens! */
bool nc5f_rocm_gdp_conv1d_silu_chunk_f32(float          *conv_out_Tx28160,
                                         float          *conv_state_3x28160,
                                         const uint16_t *q_Tx5120,
                                         const uint16_t *k_Tx15360,
                                         const uint16_t *v_Tx7680,
                                         const float    *conv_w_28160x4,
                                         uint32_t        T,
                                         void           *stream);

/* Fused T-token r=3 Householder GDP Delta-Net keeping [40, 64, 128] state in VGPRs across T tokens! */
bool nc5f_rocm_gdp_delta_chunk_bf16(uint16_t       *out_Tx2560,
                                    float          *state_40x64x128,
                                    const float    *conv_out_Tx28160,
                                    const uint16_t *alpha_Tx40,
                                    const uint16_t *beta_Tx120,
                                    const uint16_t *gate_Tx2560,
                                    const float    *ssm_a_40,
                                    const float    *ssm_dt_bias_40,
                                    const float    *ssm_norm_2560,
                                    uint32_t        T,
                                    float           decay_min,
                                    float           rms_eps,
                                    void           *stream);

/* T-token LayerNorm BF16 -> BF16 (for DSA indexer_q_norm when pos0 + T > 2048). */
bool nc5f_rocm_layernorm_bf16_chunk(uint16_t       *out_TxD,
                                    const uint16_t *x_TxD,
                                    const float    *w_f32,
                                    const float    *b_f32,
                                    uint32_t        T,
                                    uint32_t        dim,
                                    float           eps,
                                    void           *stream);

/* T-token DSA KV + LayerNorm(idx_k) append at positions [pos0 .. pos0 + T - 1] (optional paged block_table). */
bool nc5f_rocm_dsa_kv_append_chunk_paged(uint16_t       *k_cache,
                                         uint16_t       *v_cache,
                                         uint16_t       *idx_k_cache,
                                         const uint16_t *k_Tx256,
                                         const uint16_t *v_Tx256,
                                         const uint16_t *idx_k_raw_Tx128,
                                         const float    *idx_k_w,
                                         const float    *idx_k_b,
                                         uint32_t        pos0,
                                         uint32_t        T,
                                         float           ln_eps,
                                         const int32_t  *block_table_or_null,
                                         void           *stream);

bool nc5f_rocm_dsa_kv_append_chunk(uint16_t       *k_cache,
                                   uint16_t       *v_cache,
                                   uint16_t       *idx_k_cache,
                                   const uint16_t *k_Tx256,
                                   const uint16_t *v_Tx256,
                                   const uint16_t *idx_k_raw_Tx128,
                                   const float    *idx_k_w,
                                   const float    *idx_k_b,
                                   uint32_t        pos0,
                                   uint32_t        T,
                                   float           ln_eps,
                                   void           *stream);

/* T-token causal DSA NoPE MQA attention (supports dense causal <=2048 & per-token top-2048 >2048). */
bool nc5f_rocm_dsa_mqa_prefill_paged_bf16(uint16_t       *out_Tx8192,
                                          const uint16_t *q_Tx8192,
                                          const uint16_t *k_cache,
                                          const uint16_t *v_cache,
                                          const int32_t  *topk_indices_Tx2048_or_null,
                                          uint32_t        pos0,
                                          uint32_t        T,
                                          uint32_t        top_k_limit,
                                          const int32_t  *block_table_or_null,
                                          void           *stream);

bool nc5f_rocm_dsa_mqa_prefill_bf16(uint16_t       *out_Tx8192,
                                    const uint16_t *q_Tx8192,
                                    const uint16_t *k_cache,
                                    const uint16_t *v_cache,
                                    const int32_t  *topk_indices_Tx2048_or_null,
                                    uint32_t        pos0,
                                    uint32_t        T,
                                    uint32_t        top_k_limit,
                                    void           *stream);

/* Weight-reuse F32 matrix [rows, cols] x BF16 [T, cols] -> F32 [T, rows] (router & indexer_proj). */
bool nc5f_rocm_f32_gemm_chunk_bf16_in(float          *out_TxR,
                                      const float    *weights_RxC,
                                      const uint16_t *in_TxC,
                                      uint32_t        T,
                                      uint32_t        rows,
                                      uint32_t        cols,
                                      void           *stream);

/* Gather m rows from src_TxD by tok_indices[m] -> contiguous dst_mxD. */
bool nc5f_rocm_gather_bf16_rows(uint16_t       *dst_mxD,
                                const uint16_t *src_TxD,
                                const uint32_t *tok_indices_dev,
                                uint32_t        m,
                                uint32_t        dim,
                                void           *stream);

/* Scatter-scale m rows from src_mxD (BF16) -> deterministic latent_slots[dst_slots[j]][D] (F32). */
bool nc5f_rocm_scatter_weighted_bf16_to_f32(float          *dst_slots_f32,
                                            const uint16_t *src_mxD_bf16,
                                            const uint32_t *dst_slot_indices_dev,
                                            const float    *weights_dev,
                                            uint32_t        m,
                                            uint32_t        dim,
                                            void           *stream);

/* Batched MTP KV-only concat(enorm(embd[tok_t]), hnorm(h_prev_t)) -> BF16 [T, 2*H].
 * For j == 0: uses h_prev0_or_null (NULL if abs_pos == 0 -> zeros; else pending_h_f32).
 * For j >= 1: uses h_chunk_f32 + (j - 1) * H. */
bool nc5f_rocm_mtp_concat_enorm_hnorm_chunk_bf16(uint16_t       *out_Tx2H,
                                                 const uint16_t *token_embd_bf16,
                                                 const uint32_t *token_ids_dev,
                                                 const float    *h_prev0_or_null,
                                                 const float    *h_chunk_f32,
                                                 const float    *enorm_w_f32,
                                                 const float    *hnorm_w_f32,
                                                 uint32_t        T,
                                                 uint32_t        hidden_size,
                                                 float           eps,
                                                 void           *stream);

/* T-token RMSNorm BF16 -> BF16 (for MTP eh_proj BF16 output -> attn_norm). */
/* Initialize [T, 3, H] F32 HC streams directly from pre-assembled BF16 [T, H] embeddings. */
bool nc5f_rocm_embed_init_hc_from_embd(float          *streams_T3H_f32,
                                       const uint16_t *embd_TH_bf16,
                                       uint32_t        T,
                                       uint32_t        hidden_size,
                                       void           *stream);

/* Batched MTP KV-only concat(enorm(embd_TH[t]), hnorm(h_prev[t])) -> BF16 [T, 2*H]. */
bool nc5f_rocm_mtp_concat_enorm_hnorm_from_embd(uint16_t       *out_Tx2H,
                                                const uint16_t *embd_TH_bf16,
                                                const float    *h_prev0_or_null,
                                                const float    *h_chunk_f32,
                                                const float    *enorm_w_f32,
                                                const float    *hnorm_w_f32,
                                                uint32_t        T,
                                                uint32_t        hidden_size,
                                                float           eps,
                                                void           *stream);

bool nc5f_rocm_rmsnorm_bf16_chunk(uint16_t       *out_TxD,
                                  const uint16_t *x_TxD,
                                  const float    *weight_f32,
                                  uint32_t        T,
                                  uint32_t        dim,
                                  float           eps,
                                  void           *stream);

#ifdef __cplusplus
}

struct nc5f_prefill_group {
    uint32_t slot;
    uint32_t offset;
    uint32_t count;
};

/* Partition one expert's token-ordered assignments [offset, offset + count)
 * into compute windows. Windows with <= small_limit assignments stay isolated
 * so the multi-hit vs WMMA kernel decision matches window-sized chunks.
 * Contiguous WMMA windows (> small_limit) share the exact same K=64 WMMA
 * accumulation order and coalesce into one launch up to max_wmma_group. */
static inline void nc5f_append_prefill_groups(const uint32_t     *tok_idx,
                                              uint32_t            offset,
                                              uint32_t            count,
                                              uint32_t            slot,
                                              uint32_t            window_tokens,
                                              uint32_t            small_limit,
                                              uint32_t            max_wmma_group,
                                              nc5f_prefill_group *groups,
                                              uint32_t           &n)
{
    const uint32_t end = offset + count;
    const uint32_t base_n = n;
    for (uint32_t begin = offset; begin < end; ) {
        const uint32_t window = tok_idx[begin] / window_tokens;
        uint32_t next = begin + 1u;
        while (next < end && tok_idx[next] / window_tokens == window) ++next;
        const uint32_t cnt = next - begin;
        if (cnt > small_limit && n > base_n) {
            nc5f_prefill_group &prev = groups[n - 1u];
            if (prev.count > small_limit &&
                prev.offset + prev.count == begin &&
                prev.count + cnt <= max_wmma_group) {
                prev.count += cnt;
                begin = next;
                continue;
            }
        }
        groups[n++] = { slot, begin, cnt };
        begin = next;
    }
}
#endif

#endif

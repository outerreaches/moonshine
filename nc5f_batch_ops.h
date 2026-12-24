#ifndef NC5F_BATCH_OPS_H
#define NC5F_BATCH_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Small-batch (B = 1..4) weight-reuse HIP kernels for Mistral 5 Flash MTP verification
 * (K = 1, 2, 3 -> B = 2, 3, 4 tokens verified in a single trunk pass) plus MTP blk.52 ops.
 *
 * Every weight matrix is read ONCE from unified memory across all B tokens in the batch,
 * preserving bit-exact per-token reduction order.
 */
#define NC5F_MAX_VERIFY_BATCH 4u

typedef struct {
    uint32_t count;                            /* 1..4 tokens sharing this expert */
    uint32_t tok_idx[NC5F_MAX_VERIFY_BATCH];   /* token index in [0..B-1] */
    uint32_t k_idx[NC5F_MAX_VERIFY_BATCH];     /* slot index in [0..9] */
    float    weight[NC5F_MAX_VERIFY_BATCH];    /* routing weight for each token */
} nc5f_expert_group;

/* Compact GPU-visible descriptor for launching all Pass-1 hit experts in ONE 2D kernel launch! */
typedef struct {
    uint32_t slot;                             /* slot index in expert_pool (or MTP experts[]) */
    uint32_t inter_offset;                     /* starting row offset in exp_inter_bf16 [0..39] */
    uint32_t count;                            /* 1..4 tokens sharing this expert */
    uint32_t pad0;
    uint32_t tok_idx[NC5F_MAX_VERIFY_BATCH];   /* token index in [0..B-1] */
    uint32_t dst_slot[NC5F_MAX_VERIFY_BATCH];  /* flattened tok_idx * 10 + k_idx */
    float    weight[NC5F_MAX_VERIFY_BATCH];    /* routing weight for each token */
} nc5f_hit_expert_desc;

bool nc5f_rocm_q8_128_gemm_b_bf16(uint16_t       *out_bf16,
                                  const int8_t   *q8,
                                  const float    *scales,
                                  const uint16_t *input_bf16,
                                  uint32_t        B,
                                  uint32_t        rows,
                                  uint32_t        cols,
                                  void           *stream);

bool nc5f_rocm_q8_128_gemm_b_bf16_relu2(uint16_t       *out_bf16,
                                        const int8_t   *q8,
                                        const float    *scales,
                                        const uint16_t *input_bf16,
                                        uint32_t        B,
                                        uint32_t        rows,
                                        uint32_t        cols,
                                        void           *stream);

/* Fused 6-projection Q8_128 GDP GEMM (q, k, v, gate, alpha, beta sharing input_bf16). */
typedef struct {
    const int8_t *q8[6];
    const float  *scales[6];
    uint16_t     *out[6];
    uint32_t      rows[6];
} nc5f_gdp6_q8_desc;

bool nc5f_rocm_q8_128_gemm_gdp6_bf16(const nc5f_gdp6_q8_desc *desc,
                                     const uint16_t          *input_bf16,
                                     uint32_t                 B,
                                     uint32_t                 cols,
                                     void                    *stream);

bool nc5f_rocm_q8_128_gemm_b_f32(float          *out_f32,
                                 const int8_t   *q8,
                                 const float    *scales,
                                 const uint16_t *input_bf16,
                                 uint32_t        B,
                                 uint32_t        rows,
                                 uint32_t        cols,
                                 void           *stream);

bool nc5f_rocm_bf16_gemm_b_bf16(uint16_t       *out_bf16,
                                const uint16_t *weights,
                                const uint16_t *input_bf16,
                                uint32_t        B,
                                uint32_t        rows,
                                uint32_t        cols,
                                void           *stream);

bool nc5f_rocm_bf16_gemm_b_f32(float          *out_f32,
                               const uint16_t *weights,
                               const uint16_t *input_bf16,
                               uint32_t        B,
                               uint32_t        rows,
                               uint32_t        cols,
                               void           *stream);

bool nc5f_rocm_f32_gemm_b_bf16_in(float          *out_f32,
                                  const float    *weights_f32,
                                  const uint16_t *input_bf16,
                                  uint32_t        B,
                                  uint32_t        rows,
                                  uint32_t        cols,
                                  void           *stream);

/* Grouped MXFP4 routed expert execution across 1..4 tokens sharing one expert (reads weights ONCE!). */
bool nc5f_rocm_mxfp4_expert_grouped(uint16_t               *inter_Bx7168,
                                    float                  *latent_slots_Bx10x1536,
                                    const uint8_t          *expert_slot_base,
                                    const uint16_t         *latent_in_Bx1536,
                                    const nc5f_expert_group *grp,
                                    void                   *stream);

/* Fused multi-expert Pass-1 hit launcher for a uniform Bexp (1..4) bucket (1 UP + 1 DOWN launch).
 * Accepts host descriptor array and packs compact descriptors by value into GPU kernargs (zero uncached GTT reads). */
bool nc5f_rocm_mxfp4_multi_hit(uint16_t                   *inter_multi,
                               float                      *latent_slots_Bx10xD,
                               const uint8_t              *expert_pool,
                               const uint16_t             *latent_in_BxD,
                               const nc5f_hit_expert_desc *descs_host,
                               uint32_t                    Bexp,
                               uint32_t                    n_hits,
                               void                       *stream);

/* Batched HC / norm / router / argmax (B = 1..4). */
bool nc5f_rocm_embed_init_hc_batch(float          *streams_Bx3xH,
                                   const uint16_t *token_embd_bf16,
                                   const uint32_t *token_ids_host,
                                   uint32_t        B,
                                   uint32_t        hidden_size,
                                   void           *stream);

bool nc5f_rocm_hc_read_rmsnorm_batch(uint16_t    *out_bf16,
                                     float       *out_f32_opt,
                                     const float *streams_Bx3xH,
                                     const float *hc_read_f32,
                                     const float *norm_w_f32,
                                     uint32_t     B,
                                     uint32_t     hidden_size,
                                     float        eps,
                                     void        *stream);

bool nc5f_rocm_hc_write_bf16_batch(float          *streams_Bx3xH,
                                   const float    *hc_mix_f32,
                                   const float    *hc_write_f32,
                                   const uint16_t *update_BxH,
                                   uint32_t        B,
                                   uint32_t        hidden_size,
                                   void           *stream);

/* Fused BF16 add + vectorized float4 HC write: u = bf16_rne(a + b) (bit-exact with add_bf16 + hc_write). */
bool nc5f_rocm_hc_write_add2_bf16_batch(float          *streams_Bx3xH,
                                        const float    *hc_mix_f32,
                                        const float    *hc_write_f32,
                                        const uint16_t *a_BxH,
                                        const uint16_t *b_BxH,
                                        uint32_t        B,
                                        uint32_t        hidden_size,
                                        void           *stream);

bool nc5f_rocm_sum10_rmsnorm_batch(uint16_t    *out_BxD,
                                   const float *slots_Bx10xD,
                                   const float *weight_f32,
                                   uint32_t     B,
                                   uint32_t     dim,
                                   uint32_t     n_slots,
                                   float        eps,
                                   void        *stream);

bool nc5f_rocm_router_top10_batch(uint16_t    *out_ids_Bx10,
                                  float       *out_w_Bx10,
                                  const float *logits_BxE,
                                  const float *exp_probs_b,
                                  uint32_t     B,
                                  uint32_t     n_experts,
                                  uint32_t     top_k,
                                  float        weight_scale,
                                  void        *stream);

bool nc5f_rocm_argmax_f32_batch(uint32_t    *out_ids_B,
                                float       *out_vals_B,
                                const float *logits_BxV,
                                uint32_t     B,
                                uint32_t     vocab_size,
                                void        *stream);

/* Fused register-resident GDP batch (B = 1..4) with optional direct-from-VGPR rollback snapshots! */
bool nc5f_rocm_gdp_conv1d_silu_batch_snap(float          *conv_out_BxC,
                                          float          *conv_state_3xC,
                                          float          *snap0_or_null,
                                          float          *snap1_or_null,
                                          float          *snap2_or_null,
                                          const uint16_t *q_BxQ,
                                          const uint16_t *k_BxK,
                                          const uint16_t *v_BxV,
                                          const float    *conv_w_Cx4,
                                          uint32_t        B,
                                          void           *stream);

bool nc5f_rocm_gdp_delta_batch_snap(uint16_t       *out_BxInner,
                                    float          *state_Hx64x128,
                                    float          *snap0_or_null,
                                    float          *snap1_or_null,
                                    float          *snap2_or_null,
                                    const float    *conv_out_BxC,
                                    const uint16_t *alpha_BxH,
                                    const uint16_t *beta_Bx3H,
                                    const uint16_t *gate_BxInner,
                                    const float    *ssm_a_H,
                                    const float    *ssm_dt_bias_H,
                                    const float    *ssm_norm_Inner,
                                    uint32_t        B,
                                    float           decay_min,
                                    float           rms_eps,
                                    void           *stream);

/* Multi-slot continuous batched decode (B = 1..4 independent sequences with per-slot GDP states). */
typedef struct {
    float   *conv_state[NC5F_MAX_VERIFY_BATCH]; /* per-seq F32 [3, NC5F_GDP_CONV_CHANNELS] */
    float   *ssm_state[NC5F_MAX_VERIFY_BATCH];  /* per-seq F32 [H, 64, 128] */
    uint32_t B;                                 /* 1..NC5F_MAX_VERIFY_BATCH */
} nc5f_multislot_gdp_desc;

bool nc5f_rocm_gdp_conv1d_silu_multislot(float                         *conv_out_BxC,
                                         const nc5f_multislot_gdp_desc *desc,
                                         const uint16_t                *q_BxQ,
                                         const uint16_t                *k_BxK,
                                         const uint16_t                *v_BxV,
                                         const float                   *conv_w_Cx4,
                                         void                          *stream);

bool nc5f_rocm_gdp_delta_multislot(uint16_t                      *out_BxInner,
                                   const nc5f_multislot_gdp_desc *desc,
                                   const float                   *conv_out_BxC,
                                   const uint16_t                *alpha_BxH,
                                   const uint16_t                *beta_Bx3H,
                                   const uint16_t                *gate_BxInner,
                                   const float                   *ssm_a_H,
                                   const float                   *ssm_dt_bias_H,
                                   const float                   *ssm_norm_Inner,
                                   float                          decay_min,
                                   float                          rms_eps,
                                   void                          *stream);

/* MTP blk.52 helpers */
bool nc5f_rocm_mtp_concat_enorm_hnorm_bf16(uint16_t       *out_2H_bf16,
                                           const uint16_t *token_embd_bf16,
                                           uint32_t        token_id,
                                           const float    *h_f32_or_null, /* NULL -> zeros */
                                           const float    *enorm_w_f32,
                                           const float    *hnorm_w_f32,
                                           uint32_t        hidden_size,
                                           float           eps,
                                           void           *stream);

bool nc5f_rocm_rmsnorm_bf16_to_bf16(uint16_t       *out_bf16,
                                    float          *out_f32_opt,
                                    const uint16_t *x_bf16,
                                    const float    *weight_f32,
                                    uint32_t        dim,
                                    float           eps,
                                    void           *stream);

bool nc5f_rocm_add_f32_bf16(float          *dst_f32,
                            const float    *a_f32,
                            const uint16_t *b_bf16,
                            uint32_t        count,
                            void           *stream);

bool nc5f_rocm_add3_f32_bf16(float          *dst_f32,
                             const float    *a_f32,
                             const uint16_t *b_bf16,
                             const uint16_t *c_bf16,
                             uint32_t        count,
                             void           *stream);

bool nc5f_rocm_rmsnorm_f32_dual(uint16_t    *out_bf16,
                                float       *out_f32_opt,
                                const float *x_f32,
                                const float *weight_f32,
                                uint32_t     dim,
                                float        eps,
                                void        *stream);

#ifdef __cplusplus
}
#endif

#endif

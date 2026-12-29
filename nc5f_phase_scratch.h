#ifndef NC5F_PHASE_SCRATCH_H
#define NC5F_PHASE_SCRATCH_H

#include "nc5f_architecture.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

/* GDP prefill runs in bounded sub-chunks (bit-exact with full-chunk recurrence),
 * keeping all 8 GDP activation buffers compact inside phase_scratch. */
static constexpr uint32_t NC5F_GDP_PREFILL_TILE = 1024u;
/* Cap routed MoE intermediate staging rows so large chunks do not over-allocate
 * exp_inter_bf16; coalesced WMMA groups stay <= nc5f_exp_inter_cap(chunk_cap). */
static constexpr uint32_t NC5F_MAX_EXP_INTER_CAP = 4096u;

static constexpr size_t nc5f_gdp_scratch_rows(size_t chunk_cap)
{
    return (chunk_cap < NC5F_GDP_PREFILL_TILE) ? chunk_cap : size_t(NC5F_GDP_PREFILL_TILE);
}

static constexpr size_t nc5f_exp_inter_cap(size_t chunk_cap)
{
    const size_t doubled = (chunk_cap * 2u > 256u) ? (chunk_cap * 2u) : size_t(256u);
    return (doubled < NC5F_MAX_EXP_INTER_CAP) ? doubled : size_t(NC5F_MAX_EXP_INTER_CAP);
}

/* Byte offsets from one HIP allocation. The five phases run sequentially on
 * w->stream:
 *   1. GDP attention (gdp_rows <= 1024): conv_out + q/k/v/gate/alpha/beta/out
 *   2. DSA attention (rows):             q + attn_val + q_ln + topk_idx
 *   3. Dense or Shared FFN (rows):       dense_inter_bf16 / shared_inter_bf16
 *   4. Routed MoE (rows, inter_rows):    latent_accum_f32 + exp_inter_bf16
 *   5. Post-trunk MTP (rows):            h_final_f32 + mtp.eh_bf16
 * Within each phase, simultaneously live arrays are disjoint and 256B aligned. */
struct nc5f_phase_scratch {
    size_t gdp_q, gdp_k, gdp_v, gdp_gate, gdp_alpha, gdp_beta, gdp_out;
    size_t dsa_value, dsa_norm, dsa_topk;
    size_t moe_inter;
    size_t mtp_eh;
    size_t bytes;

    static constexpr size_t aligned(size_t n) { return (n + 255u) & ~size_t(255u); }

    constexpr nc5f_phase_scratch(size_t rows, size_t gdp_rows, size_t inter_rows)
        : gdp_q(aligned(gdp_rows * NC5F_GDP_CONV_CHANNELS * sizeof(float))),
          gdp_k(gdp_q + aligned(gdp_rows * NC5F_GDP_Q_DIM * sizeof(uint16_t))),
          gdp_v(gdp_k + aligned(gdp_rows * NC5F_GDP_K_DIM * sizeof(uint16_t))),
          gdp_gate(gdp_v + aligned(gdp_rows * NC5F_GDP_V_DIM * sizeof(uint16_t))),
          gdp_alpha(gdp_gate + aligned(gdp_rows * NC5F_GDP_INNER_SIZE * sizeof(uint16_t))),
          gdp_beta(gdp_alpha + aligned(gdp_rows * NC5F_GDP_HEAD_COUNT * sizeof(uint16_t))),
          gdp_out(gdp_beta + aligned(gdp_rows * NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R * sizeof(uint16_t))),
          dsa_value(aligned(rows * NC5F_DSA_Q_DIM * sizeof(uint16_t))),
          dsa_norm(dsa_value * 2u),
          dsa_topk(dsa_norm + aligned(rows * NC5F_HIDDEN_SIZE * sizeof(uint16_t))),
          moe_inter(aligned(rows * NC5F_EXPERTS_PER_TOKEN * NC5F_MOE_LATENT_SIZE * sizeof(float))),
          mtp_eh(aligned(rows * NC5F_HIDDEN_SIZE * sizeof(float))),
          bytes(std::max({
              gdp_out + gdp_rows * NC5F_GDP_INNER_SIZE * sizeof(uint16_t),
              dsa_topk + rows * NC5F_DSA_INDEXER_TOP_K * sizeof(int32_t),
              rows * NC5F_DENSE_INTERMEDIATE_SIZE * sizeof(uint16_t),
              rows * NC5F_SHARED_INTERMEDIATE_SIZE * sizeof(uint16_t),
              moe_inter + inter_rows * NC5F_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t),
              mtp_eh + rows * 2u * NC5F_HIDDEN_SIZE * sizeof(uint16_t)
          })) {}
};

#endif

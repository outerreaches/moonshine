#ifndef NC5F_PHASE_SCRATCH_H
#define NC5F_PHASE_SCRATCH_H

#include "nc5f_architecture.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>

/* Byte offsets from one HIP allocation. The four phases run on the same
 * stream. Within DSA and MoE the simultaneously live arrays must be disjoint.
 * Keep offsets aligned even when the configured chunk is an odd size. */
struct nc5f_phase_scratch {
    size_t dsa_value, dsa_norm, dsa_topk, moe_inter, bytes;

    static constexpr size_t aligned(size_t n) { return (n + 255u) & ~size_t(255u); }

    constexpr nc5f_phase_scratch(size_t rows, size_t inter_rows)
        : dsa_value(aligned(rows * NC5F_DSA_Q_DIM * sizeof(uint16_t))),
          dsa_norm(dsa_value * 2u),
          dsa_topk(dsa_norm + aligned(rows * NC5F_HIDDEN_SIZE * sizeof(uint16_t))),
          moe_inter(aligned(rows * NC5F_EXPERTS_PER_TOKEN * NC5F_MOE_LATENT_SIZE * sizeof(float))),
          bytes(std::max({
              rows * NC5F_GDP_CONV_CHANNELS * sizeof(float),
              dsa_topk + rows * NC5F_DSA_INDEXER_TOP_K * sizeof(int32_t),
              rows * NC5F_DENSE_INTERMEDIATE_SIZE * sizeof(uint16_t),
              moe_inter + inter_rows * NC5F_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)
          })) {}
};

#endif

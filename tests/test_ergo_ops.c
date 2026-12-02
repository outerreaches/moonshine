#include "ergo_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail_count = 0;

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                    (msg));                                              \
            fail_count++;                                                \
        }                                                                \
    } while (0)

int main(void)
{
    /* 1. Single-step f64 -> BF16 RNE must avoid f64 -> f32 -> BF16 double rounding. */
    {
        /* Exact midpoint between 1.0 (0x3F80) and 1.0 + 2^-7 (0x3F81) is 1.0 + 2^-8.
         * Slightly below midpoint (1.0 + 2^-8 - 2^-40) rounds UP in f32 (to exact
         * midpoint 1.0 + 2^-8) and then ties-to-even DOWN to 1.0, whereas slightly
         * above (1.0 + 2^-8 + 2^-40) rounds to 1.0 + 2^-7 = 0x3F81! */
        const double above = 1.0 + ldexp(1.0, -8) + ldexp(1.0, -40);
        const double exact_mid_even = 1.0 + ldexp(1.0, -8);
        const double exact_mid_odd  = 1.0 + ldexp(1.0, -7) + ldexp(1.0, -8);
        const double below = 1.0 + ldexp(1.0, -8) - ldexp(1.0, -40);
        CHECK(ergo_f64_to_bf16_rne(above) == 0x3F81u, "above midpoint must round up");
        CHECK(ergo_f64_to_bf16_rne(exact_mid_even) == 0x3F80u, "ties-to-even down");
        CHECK(ergo_f64_to_bf16_rne(exact_mid_odd) == 0x3F82u, "ties-to-even up");
        CHECK(ergo_f64_to_bf16_rne(below) == 0x3F80u, "below midpoint must round down");
    }

    /* 2. OCP MXFP4 E2M1 + UE8M0 exact values. */
    {
        CHECK(ergo_e8m0_to_f32(127u) == 1.0f, "UE8M0 127 == 1.0");
        CHECK(ergo_e8m0_to_f32(128u) == 2.0f, "UE8M0 128 == 2.0");
        CHECK(ergo_e8m0_to_f32(126u) == 0.5f, "UE8M0 126 == 0.5");
        CHECK(ergo_e8m0_to_f32(0u) == ldexpf(1.0f, -127), "UE8M0 0 == 2^-127");
        CHECK(ergo_e2m1_to_f32(7u) == 6.0f && ergo_e2m1_to_f32(15u) == -6.0f,
              "E2M1 extremes +/-6.0");
        /* Low nibble = even index, high nibble = odd index. */
        uint8_t packed[16];
        memset(packed, 0, sizeof packed);
        packed[0] = (uint8_t)(2u | (12u << 4u)); /* even=+1.0 (2), odd=-2.0 (12) */
        uint8_t scale[1] = {128u};               /* 2.0 */
        float dq[32];
        ergo_mxfp4_dequant_row(dq, packed, scale, 32u);
        CHECK(dq[0] == 2.0f && dq[1] == -4.0f && dq[2] == 0.0f,
              "MXFP4 low-nibble-first dequant mismatch");

        uint16_t x[32];
        for (int i = 0; i < 32; i++) x[i] = ergo_f32_to_bf16_rne(1.0f);
        uint16_t y_f32 = 0u, y_f64 = 0u;
        ergo_mxfp4_gemv_bf16(&y_f32, packed, scale, x, 1u, 32u);
        ergo_mxfp4_gemv_bf16_f64_oracle(&y_f64, packed, scale, x, 1u, 32u);
        CHECK(ergo_bf16_to_f32(y_f32) == -2.0f && y_f32 == y_f64,
              "MXFP4 GEMV vs f64 oracle mismatch");
    }

    /* 3. Variance-preserving ErgoResidualGate: b^2 + r^2 == 1 across [-50, +50]. */
    {
        const float scales[7] = {-50.0f, -10.0f, -1.0f, 0.0f, 1.0f, 10.0f, 50.0f};
        float b[7], r[7];
        ergo_residual_gate_prepare(b, r, scales, 7u);
        for (int i = 0; i < 7; i++) {
            const float norm2 = b[i] * b[i] + r[i] * r[i];
            CHECK(isfinite(b[i]) && isfinite(r[i]) && fabsf(norm2 - 1.0f) < 1e-6f,
                  "residual gate orthogonality b^2 + r^2 == 1 violated");
        }
        /* At w=0: b=0.5, r=sqrt(0.75)=0.8660254. */
        CHECK(fabsf(b[3] - 0.5f) < 1e-7f && fabsf(r[3] - sqrtf(0.75f)) < 1e-6f,
              "residual gate w=0 values mismatch");
    }

    /* 4. GPT-J interleaved RoPE: norm preservation & float64 stability at pos=1,000,000. */
    {
        float inv[ERGO_HEAD_DIM / 2u];
        float c[ERGO_HEAD_DIM / 2u], s[ERGO_HEAD_DIM / 2u];
        ergo_rope_inv_freq(inv);
        ergo_rope_cos_sin(c, s, inv, 1000000u);
        uint16_t head[ERGO_HEAD_DIM];
        for (uint32_t i = 0u; i < ERGO_HEAD_DIM; i++) {
            head[i] = ergo_f32_to_bf16_rne((i % 2u == 0u) ? 1.0f : 0.0f);
        }
        ergo_rope_apply_gptj_bf16(head, 1u, c, s);
        /* Pair (1, 0) rotated by theta -> (cos, sin). */
        for (uint32_t k = 0u; k < ERGO_HEAD_DIM / 2u; k++) {
            const float y0 = ergo_bf16_to_f32(head[2u * k]);
            const float y1 = ergo_bf16_to_f32(head[2u * k + 1u]);
            CHECK(fabsf(y0 - c[k]) <= 1e-2f && fabsf(y1 - s[k]) <= 1e-2f,
                  "GPT-J RoPE rotation mismatch at pos=1M");
        }
    }

    /* 5. ReLU^2. */
    {
        const uint16_t in[4] = {
            ergo_f32_to_bf16_rne(-3.0f), ergo_f32_to_bf16_rne(0.0f),
            ergo_f32_to_bf16_rne(2.0f),  ergo_f32_to_bf16_rne(1.5f)
        };
        uint16_t out[4];
        ergo_relu2_bf16(out, in, 4u);
        CHECK(ergo_bf16_to_f32(out[0]) == 0.0f &&
              ergo_bf16_to_f32(out[1]) == 0.0f &&
              ergo_bf16_to_f32(out[2]) == 4.0f &&
              ergo_bf16_to_f32(out[3]) == 2.25f,
              "ReLU^2 output mismatch");
    }

    /* 6. DeepSeek-style sigmoid top-8 router with bias & sqrt(8) scaling. */
    {
        float logits[ERGO_ROUTED_EXPERTS_PER_LAYER];
        float bias[ERGO_ROUTED_EXPERTS_PER_LAYER];
        for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
            logits[e] = -5.0f;
            bias[e] = 0.0f;
        }
        /* Pick 8 experts via bias even when raw logits are identical, verify
         * unbiased score normalization sums to sqrt(8)! */
        const uint32_t targets[8] = {5u, 17u, 42u, 99u, 128u, 200u, 250u, 255u};
        for (int i = 0; i < 8; i++) {
            logits[targets[i]] = 0.0f; /* sigmoid = 0.5 */
            bias[targets[i]] = 1.0f;
        }
        uint32_t ids[8];
        float weights[8];
        ergo_router_topk(ids, weights, logits, bias,
                         ERGO_ROUTED_EXPERTS_PER_LAYER, 8u,
                         (float)ERGO_ROUTED_SCALING_FACTOR, false);
        float wsum = 0.0f;
        for (int i = 0; i < 8; i++) {
            CHECK(ids[i] == targets[i], "router selected wrong expert ID");
            wsum += weights[i];
        }
        CHECK(fabsf(wsum - (float)ERGO_ROUTED_SCALING_FACTOR) < 1e-5f,
              "router weights must sum to sqrt(8)");
    }

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_ops: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_ops: OK\n");
    return 0;
}

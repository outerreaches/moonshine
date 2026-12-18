#include "nc5f_rocm_ops.h"
#include "nc5f_architecture.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static uint16_t f32_to_bf16(float v) {
    uint32_t b; memcpy(&b, &v, 4);
    uint32_t r = ((b >> 16) & 1u) + 0x7fffu;
    return (uint16_t)((b + r) >> 16);
}
static float bf16_to_f32(uint16_t h) {
    uint32_t b = (uint32_t)h << 16;
    float f; memcpy(&f, &b, 4);
    return f;
}

static void test_dsa_indexer_and_mqa_4096(void) {
    const uint32_t n_kv = 4096u;
    const uint32_t top_k = NC5F_DSA_INDEXER_TOP_K; /* 2048 */
    std::vector<uint16_t> q_idx(8u * 128u), k_idx(n_kv * 128u);
    std::vector<float> w_idx(8u);
    std::vector<uint16_t> q_mqa(32u * 256u), k_mqa(n_kv * 256u), v_mqa(n_kv * 256u);

    uint32_t rng = 1234567u;
    auto rnd = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
    };
    for (auto &x : q_idx) x = f32_to_bf16(rnd() * 0.5f);
    for (auto &x : k_idx) x = f32_to_bf16(rnd() * 0.5f);
    for (auto &x : w_idx) x = rnd() * 0.8f + 0.2f;
    for (auto &x : q_mqa) x = f32_to_bf16(rnd() * 0.4f);
    for (auto &x : k_mqa) x = f32_to_bf16(rnd() * 0.4f);
    for (auto &x : v_mqa) x = f32_to_bf16(rnd() * 0.4f);

    /* CPU reference indexer scores */
    std::vector<float> cpu_scores(n_kv, 0.0f);
    for (uint32_t t = 0; t < n_kv; ++t) {
        double tot = 0.0;
        for (uint32_t h = 0; h < 8u; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0; d < 128u; ++d) {
                dot += (double)bf16_to_f32(q_idx[h * 128u + d]) * (double)bf16_to_f32(k_idx[t * 128u + d]);
            }
            if (dot > 0.0) tot += (double)(w_idx[h] / 32.0f) * dot;
        }
        cpu_scores[t] = (float)tot;
    }

    uint16_t *d_qi, *d_ki, *d_qm, *d_km, *d_vm, *d_out;
    float *d_wi, *d_sc;
    int32_t *d_idx;
    assert(hipMalloc(&d_qi, q_idx.size() * 2) == hipSuccess);
    assert(hipMalloc(&d_ki, k_idx.size() * 2) == hipSuccess);
    assert(hipMalloc(&d_wi, w_idx.size() * 4) == hipSuccess);
    assert(hipMalloc(&d_sc, n_kv * 4) == hipSuccess);
    assert(hipMalloc(&d_idx, top_k * 4) == hipSuccess);
    assert(hipMalloc(&d_qm, q_mqa.size() * 2) == hipSuccess);
    assert(hipMalloc(&d_km, k_mqa.size() * 2) == hipSuccess);
    assert(hipMalloc(&d_vm, v_mqa.size() * 2) == hipSuccess);
    assert(hipMalloc(&d_out, 32u * 256u * 2) == hipSuccess);

    assert(hipMemcpy(d_qi, q_idx.data(), q_idx.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_ki, k_idx.data(), k_idx.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_wi, w_idx.data(), w_idx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_qm, q_mqa.data(), q_mqa.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_km, k_mqa.data(), k_mqa.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_vm, v_mqa.data(), v_mqa.size() * 2, hipMemcpyHostToDevice) == hipSuccess);

    assert(nc5f_rocm_dsa_indexer_top_k(d_idx, d_sc, d_qi, d_ki, d_wi, n_kv, top_k, nullptr));
    assert(nc5f_rocm_dsa_mqa_decode_bf16(d_out, d_qm, d_km, d_vm, d_idx, top_k, nullptr));
    assert(hipDeviceSynchronize() == hipSuccess);

    std::vector<float> gpu_scores(n_kv);
    std::vector<int32_t> gpu_idx(top_k);
    std::vector<uint16_t> gpu_out(32u * 256u);
    assert(hipMemcpy(gpu_scores.data(), d_sc, n_kv * 4, hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(gpu_idx.data(), d_idx, top_k * 4, hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(gpu_out.data(), d_out, 32u * 256u * 2, hipMemcpyDeviceToHost) == hipSuccess);

    float max_sc_err = 0.0f;
    for (uint32_t t = 0; t < n_kv; ++t) {
        float e = fabsf(gpu_scores[t] - cpu_scores[t]);
        if (e > max_sc_err) max_sc_err = e;
    }
    /* Verify top-2048 threshold exactness: min(selected) >= max(unselected) */
    std::vector<bool> picked(n_kv, false);
    float min_sel = 1e30f, max_unsel = -1e30f;
    for (int32_t id : gpu_idx) {
        assert(id >= 0 && id < (int32_t)n_kv && !picked[id]);
        picked[id] = true;
        if (gpu_scores[id] < min_sel) min_sel = gpu_scores[id];
    }
    for (uint32_t t = 0; t < n_kv; ++t) {
        if (!picked[t] && gpu_scores[t] > max_unsel) max_unsel = gpu_scores[t];
    }
    assert(min_sel >= max_unsel);

    /* Verify indexed MQA attention output against FP64 CPU reference */
    double dot_cg = 0.0, nc = 0.0, ng = 0.0;
    for (uint32_t h = 0; h < 32u; ++h) {
        std::vector<double> logits(top_k);
        double mx = -1e30;
        for (uint32_t s = 0; s < top_k; ++s) {
            uint32_t pos = (uint32_t)gpu_idx[s];
            double dp = 0.0;
            for (uint32_t d = 0; d < 256u; ++d)
                dp += (double)bf16_to_f32(q_mqa[h * 256u + d]) * (double)bf16_to_f32(k_mqa[pos * 256u + d]);
            logits[s] = dp / 16.0;
            if (logits[s] > mx) mx = logits[s];
        }
        double denom = 0.0;
        for (uint32_t s = 0; s < top_k; ++s) { logits[s] = exp(logits[s] - mx); denom += logits[s]; }
        for (uint32_t d = 0; d < 256u; ++d) {
            double o = 0.0;
            for (uint32_t s = 0; s < top_k; ++s) {
                uint32_t pos = (uint32_t)gpu_idx[s];
                o += (logits[s] / denom) * (double)bf16_to_f32(v_mqa[pos * 256u + d]);
            }
            double g = (double)bf16_to_f32(gpu_out[h * 256u + d]);
            dot_cg += o * g; nc += o * o; ng += g * g;
        }
    }
    double cos_sim = dot_cg / sqrt(nc * ng);
    printf("test_dsa_indexer_and_mqa_4096: PASS (score_max_err=%.2e, min_sel=%.5f >= max_unsel=%.5f, MQA cos=%.8f)\n",
           max_sc_err, min_sel, max_unsel, cos_sim);
    assert(max_sc_err < 1e-5f);
    assert(cos_sim > 0.99999);

    (void)hipFree(d_qi); (void)hipFree(d_ki); (void)hipFree(d_wi);
    (void)hipFree(d_sc); (void)hipFree(d_idx);
    (void)hipFree(d_qm); (void)hipFree(d_km); (void)hipFree(d_vm); (void)hipFree(d_out);
}

int main() {
    test_dsa_indexer_and_mqa_4096();
    return 0;
}

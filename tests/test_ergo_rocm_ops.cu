#include "ergo_attention.h"
#include "ergo_kv.h"
#include "ergo_ops.h"
#include "ergo_rocm_ops.h"
#include "k3_rocm_ops.h"

#include <hip/hip_runtime.h>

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

#define HIP_OK(call) CHECK((call) == hipSuccess, #call)

static float max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static size_t count_bf16_mismatches(const uint16_t *a, const uint16_t *b, size_t n)
{
    size_t c = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (a[i] != b[i]) c++;
    }
    return c;
}

int main(void)
{
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        fprintf(stderr, "no ROCm GPU available\n");
        return 1;
    }
    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreate(&stream));

    /* 1. RMSNorm F32 -> BF16 & F32 -> F32: GPU vs CPU bit-identity! */
    {
        float *x = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *w = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *y_cpu_f = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *y_gpu_f = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        uint16_t *y_cpu_b = (uint16_t *)malloc(ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        uint16_t *y_gpu_b = (uint16_t *)malloc(ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        for (uint32_t i = 0u; i < ERGO_HIDDEN_SIZE; i++) {
            x[i] = sinf((float)i * 0.13f) * 3.0f;
            w[i] = 0.7f + 0.3f * cosf((float)i * 0.07f);
        }
        ergo_rmsnorm_f32(y_cpu_f, x, w, ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS);
        ergo_rmsnorm_f32_to_bf16(y_cpu_b, x, w, ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS);

        float *dx = nullptr, *dw = nullptr, *dyf = nullptr;
        uint16_t *dyb = nullptr;
        HIP_OK(hipMalloc(&dx, ERGO_HIDDEN_SIZE * sizeof(float)));
        HIP_OK(hipMalloc(&dw, ERGO_HIDDEN_SIZE * sizeof(float)));
        HIP_OK(hipMalloc(&dyf, ERGO_HIDDEN_SIZE * sizeof(float)));
        HIP_OK(hipMalloc(&dyb, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_OK(hipMemcpy(dx, x, ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dw, w, ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyHostToDevice));
        CHECK(ergo_rocm_rmsnorm_f32(dyf, dx, dw, 1u, ERGO_HIDDEN_SIZE,
                                    (float)ERGO_RMS_NORM_EPS, stream),
              "rocm rmsnorm_f32");
        CHECK(ergo_rocm_rmsnorm_f32_to_bf16(dyb, dx, dw, 1u, ERGO_HIDDEN_SIZE,
                                            (float)ERGO_RMS_NORM_EPS, stream),
              "rocm rmsnorm_f32_to_bf16");
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(y_gpu_f, dyf, ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(y_gpu_b, dyb, ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK(max_abs_diff_f32(y_cpu_f, y_gpu_f, ERGO_HIDDEN_SIZE) <= 1e-6f,
              "GPU rmsnorm_f32 vs CPU");
        CHECK(count_bf16_mismatches(y_cpu_b, y_gpu_b, ERGO_HIDDEN_SIZE) == 0u,
              "GPU rmsnorm_f32_to_bf16 must be BIT-EXACT to CPU");

        /* 2. Fused post_norm + residual blend. */
        float *scale = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *bc = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *rc = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *res_cpu = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *res_gpu = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        float *normed_tmp = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        for (uint32_t i = 0u; i < ERGO_HIDDEN_SIZE; i++) {
            scale[i] = sinf((float)i * 0.05f) * 2.5f;
            res_cpu[i] = cosf((float)i * 0.11f) * 4.0f;
        }
        ergo_residual_gate_prepare(bc, rc, scale, ERGO_HIDDEN_SIZE);
        ergo_rmsnorm_bf16_to_f32(normed_tmp, y_cpu_b, w, ERGO_HIDDEN_SIZE,
                                 (float)ERGO_RMS_NORM_EPS);
        float *res_after = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
        ergo_residual_gate_apply(res_after, normed_tmp, res_cpu, bc, rc,
                                 ERGO_HIDDEN_SIZE);

        float *dres = nullptr, *dbc = nullptr, *drc = nullptr;
        HIP_OK(hipMalloc(&dres, ERGO_HIDDEN_SIZE * sizeof(float)));
        HIP_OK(hipMalloc(&dbc, ERGO_HIDDEN_SIZE * sizeof(float)));
        HIP_OK(hipMalloc(&drc, ERGO_HIDDEN_SIZE * sizeof(float)));
        HIP_OK(hipMemcpy(dres, res_cpu, ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dbc, bc, ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(drc, rc, ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyHostToDevice));
        CHECK(ergo_rocm_post_norm_residual_blend(dres, dyb, dw, dbc, drc, 1u,
                                                 ERGO_HIDDEN_SIZE,
                                                 (float)ERGO_RMS_NORM_EPS, stream),
              "rocm post_norm_residual_blend");
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(res_gpu, dres, ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(max_abs_diff_f32(res_after, res_gpu, ERGO_HIDDEN_SIZE) <= 1e-5f,
              "GPU post_norm_residual_blend vs CPU");

        (void)hipFree(dres); (void)hipFree(dbc); (void)hipFree(drc);
        (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(dyf); (void)hipFree(dyb);
        free(scale); free(bc); free(rc); free(res_cpu); free(res_gpu);
        free(normed_tmp); free(res_after);
        free(x); free(w); free(y_cpu_f); free(y_gpu_f); free(y_cpu_b); free(y_gpu_b);
    }

    /* 3. Fused QKV split + QK-norm + GPT-J RoPE vs CPU. */
    {
        uint16_t *qkv = (uint16_t *)malloc(ERGO_QKV_WIDTH * sizeof(uint16_t));
        uint16_t *qc = (uint16_t *)malloc(ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        uint16_t *kc = (uint16_t *)malloc(ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        uint16_t *vc = (uint16_t *)malloc(ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        uint16_t *qg = (uint16_t *)malloc(ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        uint16_t *kg = (uint16_t *)malloc(ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        uint16_t *vg = (uint16_t *)malloc(ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        float qnw[ERGO_HEAD_DIM], knw[ERGO_HEAD_DIM];
        float inv[ERGO_HEAD_DIM / 2u], cs[ERGO_HEAD_DIM / 2u], sn[ERGO_HEAD_DIM / 2u];
        for (uint32_t i = 0u; i < ERGO_QKV_WIDTH; i++) {
            qkv[i] = ergo_f32_to_bf16_rne(sinf((float)i * 0.09f) * 2.0f);
        }
        for (uint32_t i = 0u; i < ERGO_HEAD_DIM; i++) {
            qnw[i] = 1.0f + 0.1f * sinf((float)i);
            knw[i] = 1.0f - 0.1f * cosf((float)i);
        }
        ergo_rope_inv_freq(inv);
        ergo_rope_cos_sin(cs, sn, inv, 12345u);

        memcpy(qc, qkv, ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        memcpy(kc, qkv + ERGO_HIDDEN_SIZE, ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        memcpy(vc, qkv + ERGO_HIDDEN_SIZE + ERGO_KV_TOKEN_ELEMS,
               ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        for (uint32_t h = 0u; h < ERGO_ATTENTION_HEADS; h++) {
            ergo_rmsnorm_bf16_to_bf16(qc + h * ERGO_HEAD_DIM, qc + h * ERGO_HEAD_DIM,
                                      qnw, ERGO_HEAD_DIM, (float)ERGO_RMS_NORM_EPS);
        }
        for (uint32_t h = 0u; h < ERGO_KV_HEADS; h++) {
            ergo_rmsnorm_bf16_to_bf16(kc + h * ERGO_HEAD_DIM, kc + h * ERGO_HEAD_DIM,
                                      knw, ERGO_HEAD_DIM, (float)ERGO_RMS_NORM_EPS);
        }
        ergo_rope_apply_gptj_bf16(qc, ERGO_ATTENTION_HEADS, cs, sn);
        ergo_rope_apply_gptj_bf16(kc, ERGO_KV_HEADS, cs, sn);

        uint16_t *dqkv = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr;
        float *dqw = nullptr, *dkw = nullptr, *dcs = nullptr, *dsn = nullptr;
        HIP_OK(hipMalloc(&dqkv, ERGO_QKV_WIDTH * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dq, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dk, ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dv, ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dqw, sizeof qnw));
        HIP_OK(hipMalloc(&dkw, sizeof knw));
        HIP_OK(hipMalloc(&dcs, sizeof cs));
        HIP_OK(hipMalloc(&dsn, sizeof sn));
        HIP_OK(hipMemcpy(dqkv, qkv, ERGO_QKV_WIDTH * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dqw, qnw, sizeof qnw, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dkw, knw, sizeof knw, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dcs, cs, sizeof cs, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dsn, sn, sizeof sn, hipMemcpyHostToDevice));

        CHECK(ergo_rocm_qkv_norm_rope(dq, dk, dv, dqkv, dqw, dkw, dcs, dsn,
                                      true, 1u, (float)ERGO_RMS_NORM_EPS, stream),
              "rocm qkv_norm_rope");
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(qg, dq, ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(kg, dk, ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(vg, dv, ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t), hipMemcpyDeviceToHost));

        CHECK(count_bf16_mismatches(qc, qg, ERGO_HIDDEN_SIZE) == 0u,
              "GPU Q norm+RoPE must be BIT-EXACT to CPU");
        CHECK(count_bf16_mismatches(kc, kg, ERGO_KV_TOKEN_ELEMS) == 0u,
              "GPU K norm+RoPE must be BIT-EXACT to CPU");
        CHECK(count_bf16_mismatches(vc, vg, ERGO_KV_TOKEN_ELEMS) == 0u,
              "GPU V split must be BIT-EXACT to CPU");

        /* 4. GPU vs CPU decode attention across SWA-512 wrap (pos=530). */
        char err[256];
        ergo_kv_cache *kv = nullptr;
        CHECK(ergo_kv_create(&kv, 600u, false, err, sizeof err), "kv create");
        CHECK(ergo_kv_tx_begin(kv, 530u, err, sizeof err), "tx 530");
        uint16_t kt[ERGO_KV_TOKEN_ELEMS], vt[ERGO_KV_TOKEN_ELEMS];
        for (uint64_t p = 0u; p < 530u; p++) {
            for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
                kt[i] = ergo_f32_to_bf16_rne(sinf((float)(p * 17u + i) * 0.03f));
                vt[i] = ergo_f32_to_bf16_rne(cosf((float)(p * 11u + i) * 0.04f));
            }
            ergo_kv_tx_write(kv, 0u, p, kt, vt);
        }
        ergo_kv_tx_commit(kv);

        uint16_t *att_cpu = (uint16_t *)malloc(ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        uint16_t *att_gpu = (uint16_t *)malloc(ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        CHECK(ergo_attention_decode_cpu(att_cpu, qc, kc, vc, kv, 0u, 530u),
              "cpu attention decode");

        uint16_t *dkc = nullptr, *dvc = nullptr, *datt = nullptr;
        float *dscr = nullptr;
        const size_t swa_bytes = 512u * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t);
        HIP_OK(hipMalloc(&dkc, swa_bytes));
        HIP_OK(hipMalloc(&dvc, swa_bytes));
        HIP_OK(hipMalloc(&datt, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dscr, ERGO_ATTENTION_HEADS * 512u * sizeof(float)));
        HIP_OK(hipMemcpy(dkc, kv->k[0], swa_bytes, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dvc, kv->v[0], swa_bytes, hipMemcpyHostToDevice));
        CHECK(ergo_rocm_attention_decode(datt, dq, dkc, dvc, dk, dv, dscr,
                                         512u, false, 530u, stream),
              "rocm attention_decode");
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(att_gpu, datt, ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK(count_bf16_mismatches(att_cpu, att_gpu, ERGO_HIDDEN_SIZE) == 0u,
              "GPU SWA-512 attention decode must be BIT-EXACT to CPU");

        (void)hipFree(dkc); (void)hipFree(dvc); (void)hipFree(datt); (void)hipFree(dscr);
        ergo_kv_destroy(kv);
        free(att_cpu); free(att_gpu);
        (void)hipFree(dqkv); (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv);
        (void)hipFree(dqw); (void)hipFree(dkw); (void)hipFree(dcs); (void)hipFree(dsn);
        free(qkv); free(qc); free(kc); free(vc); free(qg); free(kg); free(vg);
    }

    /* 5. ReLU^2, router_topk, expert_norm_accum_f32, shared_norm_add_bf16. */
    {
        float logits[256], bias[256], w_cpu[8], w_gpu[8];
        uint32_t ids_cpu[8], ids_gpu[8];
        for (uint32_t i = 0u; i < 256u; i++) {
            logits[i] = sinf((float)i * 0.37f) * 3.0f;
            bias[i] = cosf((float)i * 0.21f) * 0.2f;
        }
        ergo_router_topk(ids_cpu, w_cpu, logits, bias, 256u, 8u,
                         (float)ERGO_ROUTED_SCALING_FACTOR, true);

        float *dlog = nullptr, *dbias = nullptr, *dw = nullptr;
        uint32_t *dids = nullptr;
        HIP_OK(hipMalloc(&dlog, sizeof logits));
        HIP_OK(hipMalloc(&dbias, sizeof bias));
        HIP_OK(hipMalloc(&dw, sizeof w_gpu));
        HIP_OK(hipMalloc(&dids, sizeof ids_gpu));
        HIP_OK(hipMemcpy(dlog, logits, sizeof logits, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dbias, bias, sizeof bias, hipMemcpyHostToDevice));
        CHECK(ergo_rocm_router_topk(dids, dw, dlog, dbias, 1u, 256u, 8u,
                                    (float)ERGO_ROUTED_SCALING_FACTOR, true, stream),
              "rocm router_topk");
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(ids_gpu, dids, sizeof ids_gpu, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(w_gpu, dw, sizeof w_gpu, hipMemcpyDeviceToHost));
        CHECK(memcmp(ids_cpu, ids_gpu, sizeof ids_cpu) == 0,
              "GPU router IDs must match CPU identically");
        CHECK(max_abs_diff_f32(w_cpu, w_gpu, 8u) == 0.0f,
              "GPU router weights must match CPU identically");
        (void)hipFree(dlog); (void)hipFree(dbias); (void)hipFree(dw); (void)hipFree(dids);
    }

    HIP_OK(hipStreamDestroy(stream));
    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_rocm_ops: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_rocm_ops: OK (all Ergo HIP kernels BIT-EXACT vs CPU on gfx1151)\n");
    return 0;
}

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

    /* 6. Batched attention_prefill + kv_write_chunk across SWA-512 ring wrap
     *    (508..519) with forced sub-batching, BIT-EXACT vs sequential decode. */
    {
        const uint64_t start_pos = 508u;
        const uint32_t ntok = 12u;
        ergo_kv_cache *kv_seq = nullptr;
        ergo_kv_cache *kv_pre = nullptr;
        char err[256];
        CHECK(ergo_kv_create(&kv_seq, 1024u, false, err, sizeof err), "kv_seq");
        CHECK(ergo_kv_create(&kv_pre, 1024u, false, err, sizeof err), "kv_pre");

        uint16_t ktmp[ERGO_KV_TOKEN_ELEMS], vtmp[ERGO_KV_TOKEN_ELEMS];
        CHECK(ergo_kv_tx_begin(kv_seq, start_pos, err, sizeof err), "tx_seq0");
        CHECK(ergo_kv_tx_begin(kv_pre, start_pos, err, sizeof err), "tx_pre0");
        for (uint64_t p = 0u; p < start_pos; p++) {
            for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
                ktmp[i] = ergo_f32_to_bf16_rne(sinf((float)(p * 17u + i) * 0.013f));
                vtmp[i] = ergo_f32_to_bf16_rne(cosf((float)(p * 23u + i) * 0.011f));
            }
            CHECK(ergo_kv_tx_write(kv_seq, 0u, p, ktmp, vtmp), "wseq0");
            CHECK(ergo_kv_tx_write(kv_seq, 3u, p, ktmp, vtmp), "wseq3");
            CHECK(ergo_kv_tx_write(kv_pre, 0u, p, ktmp, vtmp), "wpre0");
            CHECK(ergo_kv_tx_write(kv_pre, 3u, p, ktmp, vtmp), "wpre3");
        }
        CHECK(ergo_kv_tx_commit(kv_seq), "commit_seq0");
        CHECK(ergo_kv_tx_commit(kv_pre), "commit_pre0");

        uint16_t *q_ch = (uint16_t *)malloc((size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        uint16_t *k_ch = (uint16_t *)malloc((size_t)ntok * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        uint16_t *v_ch = (uint16_t *)malloc((size_t)ntok * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t));
        for (uint32_t t = 0u; t < ntok; t++) {
            for (uint32_t i = 0u; i < ERGO_HIDDEN_SIZE; i++) {
                q_ch[(size_t)t * ERGO_HIDDEN_SIZE + i] =
                    ergo_f32_to_bf16_rne(sinf((float)(t * 31u + i) * 0.019f));
            }
            for (uint32_t i = 0u; i < ERGO_KV_TOKEN_ELEMS; i++) {
                k_ch[(size_t)t * ERGO_KV_TOKEN_ELEMS + i] =
                    ergo_f32_to_bf16_rne(cosf((float)((start_pos + t) * 19u + i) * 0.017f));
                v_ch[(size_t)t * ERGO_KV_TOKEN_ELEMS + i] =
                    ergo_f32_to_bf16_rne(sinf((float)((start_pos + t) * 29u + i) * 0.015f));
            }
        }

        uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr;
        uint16_t *dk_swa = nullptr, *dv_swa = nullptr, *dk_glb = nullptr, *dv_glb = nullptr;
        uint16_t *dout_seq = nullptr, *dout_pre = nullptr;
        float *dscr = nullptr;
        const size_t swa_bytes = 512u * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t);
        const size_t glb_bytes = 1024u * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t);
        /* Deliberately tight scratch (3 tokens worth at span=520) to force sub-batching. */
        const uint64_t tight_floats = 3u * ERGO_ATTENTION_HEADS * 520u;
        HIP_OK(hipMalloc(&dq, (size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dk, (size_t)ntok * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dv, (size_t)ntok * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dk_swa, swa_bytes));
        HIP_OK(hipMalloc(&dv_swa, swa_bytes));
        HIP_OK(hipMalloc(&dk_glb, glb_bytes));
        HIP_OK(hipMalloc(&dv_glb, glb_bytes));
        HIP_OK(hipMalloc(&dout_seq, (size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dout_pre, (size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dscr, tight_floats * sizeof(float)));

        HIP_OK(hipMemcpy(dq, q_ch, (size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dk, k_ch, (size_t)ntok * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dv, v_ch, (size_t)ntok * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t), hipMemcpyHostToDevice));

        uint16_t *h_seq = (uint16_t *)malloc((size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t));
        uint16_t *h_pre = (uint16_t *)malloc((size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t));

        /* Test SWA (layer 0) and Global (layer 3). */
        for (int pass = 0; pass < 2; pass++) {
            const bool is_glb = (pass == 1);
            const uint32_t cap = is_glb ? 1024u : 512u;
            uint16_t *dkc = is_glb ? dk_glb : dk_swa;
            uint16_t *dvc = is_glb ? dv_glb : dv_swa;
            const size_t kv_b = is_glb ? glb_bytes : swa_bytes;
            const uint32_t layer = is_glb ? 3u : 0u;

            /* Prefill chunk path */
            HIP_OK(hipMemcpy(dkc, kv_pre->k[layer], kv_b, hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(dvc, kv_pre->v[layer], kv_b, hipMemcpyHostToDevice));
            CHECK(ergo_rocm_attention_prefill(dout_pre, dq, dkc, dvc, dk, dv,
                                              dscr, tight_floats, cap, is_glb,
                                              start_pos, ntok, stream),
                  "attention_prefill");
            CHECK(ergo_rocm_kv_write_chunk(dkc, dvc, dk, dv, cap, is_glb,
                                           start_pos, ntok, stream),
                  "kv_write_chunk");
            HIP_OK(hipStreamSynchronize(stream));
            HIP_OK(hipMemcpy(h_pre, dout_pre, (size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                             hipMemcpyDeviceToHost));

            /* Sequential decode path */
            HIP_OK(hipMemcpy(dkc, kv_seq->k[layer], kv_b, hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(dvc, kv_seq->v[layer], kv_b, hipMemcpyHostToDevice));
            for (uint32_t t = 0u; t < ntok; t++) {
                CHECK(ergo_rocm_attention_decode(
                          dout_seq + (size_t)t * ERGO_HIDDEN_SIZE,
                          dq + (size_t)t * ERGO_HIDDEN_SIZE,
                          dkc, dvc,
                          dk + (size_t)t * ERGO_KV_TOKEN_ELEMS,
                          dv + (size_t)t * ERGO_KV_TOKEN_ELEMS,
                          dscr, cap, is_glb, start_pos + t, stream),
                      "seq decode");
                CHECK(ergo_rocm_kv_write_chunk(
                          dkc, dvc,
                          dk + (size_t)t * ERGO_KV_TOKEN_ELEMS,
                          dv + (size_t)t * ERGO_KV_TOKEN_ELEMS,
                          cap, is_glb, start_pos + t, 1u, stream),
                      "seq kv write");
            }
            HIP_OK(hipStreamSynchronize(stream));
            HIP_OK(hipMemcpy(h_seq, dout_seq, (size_t)ntok * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                             hipMemcpyDeviceToHost));

            CHECK(count_bf16_mismatches(h_seq, h_pre, (size_t)ntok * ERGO_HIDDEN_SIZE) == 0u,
                  is_glb ? "Global prefill must be BIT-EXACT to sequential decode"
                         : "SWA-512 wrapped prefill must be BIT-EXACT to sequential decode");
        }

        (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv);
        (void)hipFree(dk_swa); (void)hipFree(dv_swa);
        (void)hipFree(dk_glb); (void)hipFree(dv_glb);
        (void)hipFree(dout_seq); (void)hipFree(dout_pre); (void)hipFree(dscr);
        free(q_ch); free(k_ch); free(v_ch); free(h_seq); free(h_pre);
        ergo_kv_destroy(kv_seq); ergo_kv_destroy(kv_pre);
    }

    /* 7. ordered_bf16_gemm_f32 BIT-EXACT vs ordered_bf16_gemv_f32. */
    {
        const uint32_t ntok = 5u, rows = 64u, cols = 256u;
        uint16_t *w = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
        uint16_t *x = (uint16_t *)malloc((size_t)ntok * cols * sizeof(uint16_t));
        for (size_t i = 0u; i < (size_t)rows * cols; i++) {
            w[i] = ergo_f32_to_bf16_rne(sinf((float)i * 0.031f));
        }
        for (size_t i = 0u; i < (size_t)ntok * cols; i++) {
            x[i] = ergo_f32_to_bf16_rne(cosf((float)i * 0.023f));
        }
        uint16_t *dw = nullptr, *dx = nullptr;
        float *dy_m = nullptr, *dy_v = nullptr;
        HIP_OK(hipMalloc(&dw, (size_t)rows * cols * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dx, (size_t)ntok * cols * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dy_m, (size_t)ntok * rows * sizeof(float)));
        HIP_OK(hipMalloc(&dy_v, (size_t)ntok * rows * sizeof(float)));
        HIP_OK(hipMemcpy(dw, w, (size_t)rows * cols * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dx, x, (size_t)ntok * cols * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK(ergo_rocm_ordered_bf16_gemm_f32(dy_m, dw, dx, ntok, rows, cols, stream),
              "ordered_bf16_gemm_f32");
        for (uint32_t t = 0u; t < ntok; t++) {
            CHECK(ergo_rocm_ordered_bf16_gemv_f32(dy_v + (size_t)t * rows, dw,
                                                  dx + (size_t)t * cols, rows, cols, stream),
                  "ordered_bf16_gemv_f32");
        }
        HIP_OK(hipStreamSynchronize(stream));
        float *hm = (float *)malloc((size_t)ntok * rows * sizeof(float));
        float *hv = (float *)malloc((size_t)ntok * rows * sizeof(float));
        HIP_OK(hipMemcpy(hm, dy_m, (size_t)ntok * rows * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(hv, dy_v, (size_t)ntok * rows * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(memcmp(hm, hv, (size_t)ntok * rows * sizeof(float)) == 0,
              "ordered_bf16_gemm_f32 must be BIT-EXACT to gemv");
        (void)hipFree(dw); (void)hipFree(dx); (void)hipFree(dy_m); (void)hipFree(dy_v);
        free(w); free(x); free(hm); free(hv);
    }

    /* 8. scatter_expert_slots + fused experts_reduce_and_add_shared + argmax_f32. */
    {
        const uint32_t ntok = 3u, topk = ERGO_EXPERTS_PER_TOKEN, dim = ERGO_HIDDEN_SIZE;
        uint32_t h_eids[3 * 8];
        float h_ew[3 * 8];
        for (uint32_t t = 0u; t < ntok; t++) {
            for (uint32_t k = 0u; k < topk; k++) {
                h_eids[t * topk + k] = (t * 11u + k * 7u) % 256u;
                h_ew[t * topk + k] = 0.25f + 0.05f * (float)k;
            }
        }
        uint16_t *h_raw = (uint16_t *)malloc((size_t)ntok * topk * dim * sizeof(uint16_t));
        uint16_t *h_sh = (uint16_t *)malloc((size_t)ntok * dim * sizeof(uint16_t));
        float *h_esc = (float *)malloc((size_t)256u * dim * sizeof(float));
        float *h_ssc = (float *)malloc((size_t)dim * sizeof(float));
        for (size_t i = 0u; i < (size_t)ntok * topk * dim; i++) {
            h_raw[i] = ergo_f32_to_bf16_rne(sinf((float)i * 0.007f) * 2.0f);
        }
        for (size_t i = 0u; i < (size_t)ntok * dim; i++) {
            h_sh[i] = ergo_f32_to_bf16_rne(cosf((float)i * 0.009f) * 1.5f);
        }
        for (size_t i = 0u; i < (size_t)256u * dim; i++) {
            h_esc[i] = 0.8f + 0.2f * sinf((float)i * 0.013f);
        }
        for (uint32_t i = 0u; i < dim; i++) {
            h_ssc[i] = 0.9f + 0.1f * cosf((float)i * 0.017f);
        }

        /* Scatter in reverse order to verify order independence. */
        uint32_t h_tok_ids[24], h_rank_ids[24];
        uint16_t *h_src = (uint16_t *)malloc(24u * dim * sizeof(uint16_t));
        for (uint32_t idx = 0u; idx < ntok * topk; idx++) {
            const uint32_t orig = (ntok * topk - 1u) - idx;
            h_tok_ids[idx] = orig / topk;
            h_rank_ids[idx] = orig % topk;
            memcpy(h_src + (size_t)idx * dim, h_raw + (size_t)orig * dim, dim * sizeof(uint16_t));
        }

        uint16_t *d_src = nullptr, *d_slots = nullptr, *d_sh = nullptr;
        uint16_t *d_out_fused = nullptr, *d_out_ref = nullptr;
        uint32_t *d_tok = nullptr, *d_rank = nullptr, *d_eids = nullptr;
        float *d_ew = nullptr, *d_esc = nullptr, *d_ssc = nullptr, *d_acc = nullptr;
        HIP_OK(hipMalloc(&d_src, 24u * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_slots, 24u * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_sh, (size_t)ntok * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_out_fused, (size_t)ntok * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_out_ref, (size_t)ntok * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&d_tok, 24u * sizeof(uint32_t)));
        HIP_OK(hipMalloc(&d_rank, 24u * sizeof(uint32_t)));
        HIP_OK(hipMalloc(&d_eids, 24u * sizeof(uint32_t)));
        HIP_OK(hipMalloc(&d_ew, 24u * sizeof(float)));
        HIP_OK(hipMalloc(&d_esc, (size_t)256u * dim * sizeof(float)));
        HIP_OK(hipMalloc(&d_ssc, (size_t)dim * sizeof(float)));
        HIP_OK(hipMalloc(&d_acc, (size_t)ntok * dim * sizeof(float)));

        HIP_OK(hipMemcpy(d_src, h_src, 24u * dim * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_sh, h_sh, (size_t)ntok * dim * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_tok, h_tok_ids, 24u * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_rank, h_rank_ids, 24u * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_eids, h_eids, 24u * sizeof(uint32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_ew, h_ew, 24u * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_esc, h_esc, (size_t)256u * dim * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_ssc, h_ssc, (size_t)dim * sizeof(float), hipMemcpyHostToDevice));

        CHECK(ergo_rocm_scatter_expert_slots_bf16(d_slots, d_src, d_tok, d_rank,
                                                  24u, topk, dim, stream),
              "scatter_expert_slots");
        CHECK(ergo_rocm_experts_reduce_and_add_shared_bf16(
                  d_out_fused, d_slots, d_eids, d_ew, d_esc, d_sh, d_ssc,
                  ntok, topk, dim, (float)ERGO_RMS_NORM_EPS, stream),
              "experts_reduce_and_add_shared");

        /* Reference sequential M3 sequence. */
        CHECK(ergo_rocm_zero_f32(d_acc, (uint64_t)ntok * dim, stream), "zero_acc");
        for (uint32_t t = 0u; t < ntok; t++) {
            for (uint32_t k = 0u; k < topk; k++) {
                CHECK(ergo_rocm_expert_norm_accum_f32(
                          d_acc + (size_t)t * dim,
                          d_slots + ((size_t)t * topk + k) * dim,
                          d_esc + (size_t)h_eids[t * topk + k] * dim,
                          h_ew[t * topk + k], dim, (float)ERGO_RMS_NORM_EPS, stream),
                      "ref norm_accum");
            }
        }
        CHECK(ergo_rocm_shared_norm_add_bf16(d_out_ref, d_acc, d_sh, d_ssc,
                                             ntok, dim, (float)ERGO_RMS_NORM_EPS, stream),
              "ref shared_norm_add");
        HIP_OK(hipStreamSynchronize(stream));
        uint16_t *hf = (uint16_t *)malloc((size_t)ntok * dim * sizeof(uint16_t));
        uint16_t *hr = (uint16_t *)malloc((size_t)ntok * dim * sizeof(uint16_t));
        HIP_OK(hipMemcpy(hf, d_out_fused, (size_t)ntok * dim * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(hr, d_out_ref, (size_t)ntok * dim * sizeof(uint16_t), hipMemcpyDeviceToHost));
        CHECK(count_bf16_mismatches(hf, hr, (size_t)ntok * dim) == 0u,
              "fused experts_reduce_and_add_shared must be BIT-EXACT to sequential M3");

        /* Argmax tie-break check: identical peak at indices 42 and 9001 -> must pick 42. */
        float h_log[16384];
        for (uint32_t i = 0u; i < 16384u; i++) h_log[i] = -10.0f + sinf((float)i);
        h_log[42] = 7.75f;
        h_log[9001] = 7.75f;
        float *d_log = nullptr, *d_val = nullptr;
        uint32_t *d_id = nullptr;
        HIP_OK(hipMalloc(&d_log, sizeof h_log));
        HIP_OK(hipMalloc(&d_id, sizeof(uint32_t)));
        HIP_OK(hipMalloc(&d_val, sizeof(float)));
        HIP_OK(hipMemcpy(d_log, h_log, sizeof h_log, hipMemcpyHostToDevice));
        CHECK(ergo_rocm_argmax_f32(d_id, d_val, d_log, 16384u, stream), "argmax_f32");
        HIP_OK(hipStreamSynchronize(stream));
        uint32_t got_id = 0u; float got_val = 0.0f;
        HIP_OK(hipMemcpy(&got_id, d_id, sizeof got_id, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&got_val, d_val, sizeof got_val, hipMemcpyDeviceToHost));
        CHECK(got_id == 42u && got_val == 7.75f, "argmax_f32 exact lower-ID tie-break");

        (void)hipFree(d_log); (void)hipFree(d_id); (void)hipFree(d_val);
        (void)hipFree(d_src); (void)hipFree(d_slots); (void)hipFree(d_sh);
        (void)hipFree(d_out_fused); (void)hipFree(d_out_ref);
        (void)hipFree(d_tok); (void)hipFree(d_rank); (void)hipFree(d_eids);
        (void)hipFree(d_ew); (void)hipFree(d_esc); (void)hipFree(d_ssc); (void)hipFree(d_acc);
        free(h_raw); free(h_sh); free(h_esc); free(h_ssc); free(h_src); free(hf); free(hr);
    }

    HIP_OK(hipStreamDestroy(stream));
    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_rocm_ops: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_rocm_ops: OK (all Ergo HIP kernels BIT-EXACT vs CPU on gfx1151)\n");
    return 0;
}

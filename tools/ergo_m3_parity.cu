#include "ergo_architecture.h"
#include "ergo_kv.h"
#include "ergo_manifest.h"
#include "ergo_ops.h"
#include "ergo_rocm_ops.h"
#include "k3_rocm_ops.h"
#include "k3_safetensors.h"

#include <hip/hip_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * M3 Real-Weight Single-Layer GPU Parity Runner on gfx1151.
 *
 * Loads real tensors from Amazon-FMR/Ergo shards 1, 2, 3, 5 (embeddings,
 * Layer 0 dense SWA, Layer 1 MoE SWA, Layer 3 MoE Global NoPE, norm, first
 * 256 rows of output.weight), runs 4 real tokens through our Moonshine HIP
 * kernels (ergo_rocm_ops + k3_rocm_ops unmodified MXFP4/BF16 GEMVs), and writes
 * binary outputs for exact comparison against tools/ergo_reference_layer.py.
 */

#define DIE(msg)                                                        \
    do {                                                                \
        fprintf(stderr, "FATAL [%s:%d]: %s\n", __FILE__, __LINE__, msg);\
        exit(1);                                                        \
    } while (0)

#define HIP_CHECK(expr)                                                 \
    do {                                                                \
        hipError_t _e = (expr);                                         \
        if (_e != hipSuccess) {                                         \
            fprintf(stderr, "HIP ERROR [%s:%d]: %s (%s)\n",             \
                    __FILE__, __LINE__, #expr, hipGetErrorString(_e));  \
            exit(1);                                                    \
        }                                                               \
    } while (0)

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *read_tensor_host(const k3_st_model *model, const char *name,
                              size_t *bytes_out)
{
    const k3_st_tensor *t = k3_st_find(model, name);
    if (t == NULL) {
        fprintf(stderr, "missing tensor: %s\n", name);
        exit(1);
    }
    k3_st_read rd;
    char err[256];
    if (!k3_st_read_span(model, t->shard, t->physical_offset, t->byte_length,
                         4096u, &rd, err, sizeof err)) {
        fprintf(stderr, "read %s failed: %s\n", name, err);
        exit(1);
    }
    void *copy = malloc(t->byte_length);
    if (copy == NULL) DIE("oom");
    memcpy(copy, rd.data, t->byte_length);
    k3_st_read_release(&rd);
    if (bytes_out != NULL) *bytes_out = t->byte_length;
    return copy;
}

static void *upload_tensor(const k3_st_model *model, const char *name)
{
    size_t bytes = 0u;
    void *h = read_tensor_host(model, name, &bytes);
    void *d = nullptr;
    HIP_CHECK(hipMalloc(&d, bytes));
    HIP_CHECK(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice));
    free(h);
    return d;
}

/* Upload a BF16 [in, out] matrix transposed to [out, in] for k3_rocm_bf16_gemv. */
static void *upload_tensor_bf16_transposed(const k3_st_model *model,
                                           const char *name,
                                           uint32_t in_dim, uint32_t out_dim)
{
    size_t bytes = 0u;
    uint16_t *src = (uint16_t *)read_tensor_host(model, name, &bytes);
    if (bytes != (size_t)in_dim * out_dim * sizeof(uint16_t)) DIE("shape mismatch");
    uint16_t *dst = (uint16_t *)malloc(bytes);
    if (dst == NULL) DIE("oom");
    for (uint32_t i = 0u; i < in_dim; i++) {
        for (uint32_t o = 0u; o < out_dim; o++) {
            dst[(size_t)o * in_dim + i] = src[(size_t)i * out_dim + o];
        }
    }
    free(src);
    void *d = nullptr;
    HIP_CHECK(hipMalloc(&d, bytes));
    HIP_CHECK(hipMemcpy(d, dst, bytes, hipMemcpyHostToDevice));
    free(dst);
    return d;
}

static void prepare_upload_res_gate(const k3_st_model *model, const char *name,
                                    float **d_branch, float **d_resid)
{
    size_t bytes = 0u;
    float *scale = (float *)read_tensor_host(model, name, &bytes);
    if (bytes != ERGO_HIDDEN_SIZE * sizeof(float)) DIE("res gate size");
    float *bc = (float *)malloc(bytes);
    float *rc = (float *)malloc(bytes);
    ergo_residual_gate_prepare(bc, rc, scale, ERGO_HIDDEN_SIZE);
    free(scale);
    HIP_CHECK(hipMalloc(d_branch, bytes));
    HIP_CHECK(hipMalloc(d_resid, bytes));
    HIP_CHECK(hipMemcpy(*d_branch, bc, bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(*d_resid, rc, bytes, hipMemcpyHostToDevice));
    free(bc);
    free(rc);
}

static void run_gpu_layer(const k3_st_model *model, uint32_t layer,
                          float *hidden_host, size_t num_tokens,
                          uint32_t *routes_out, float *weights_out,
                          hipStream_t stream)
{
    const double t0 = now_sec();
    const bool is_global = ergo_layer_is_global(layer);
    const bool is_dense = ergo_layer_is_dense(layer);
    char n[128];

    snprintf(n, sizeof n, "layers.%u.attention_norm.weight", layer);
    float *d_attn_norm = (float *)upload_tensor(model, n);
    snprintf(n, sizeof n, "layers.%u.attention.q_norm.weight", layer);
    float *d_q_norm = (float *)upload_tensor(model, n);
    snprintf(n, sizeof n, "layers.%u.attention.k_norm.weight", layer);
    float *d_k_norm = (float *)upload_tensor(model, n);
    snprintf(n, sizeof n, "layers.%u.attention.wqkv.weight", layer);
    uint16_t *d_wqkv = (uint16_t *)upload_tensor(model, n);
    snprintf(n, sizeof n, "layers.%u.attention.wo.weight", layer);
    uint16_t *d_wo = (uint16_t *)upload_tensor(model, n);
    snprintf(n, sizeof n, "layers.%u.post_attention_norm.weight", layer);
    float *d_post_attn_norm = (float *)upload_tensor(model, n);
    float *d_attn_bc = nullptr, *d_attn_rc = nullptr;
    snprintf(n, sizeof n, "layers.%u.post_attention_residual.scale", layer);
    prepare_upload_res_gate(model, n, &d_attn_bc, &d_attn_rc);

    snprintf(n, sizeof n, "layers.%u.ffn_norm.weight", layer);
    float *d_ffn_norm = (float *)upload_tensor(model, n);
    snprintf(n, sizeof n, "layers.%u.post_ffn_norm.weight", layer);
    float *d_post_ffn_norm = (float *)upload_tensor(model, n);
    float *d_ffn_bc = nullptr, *d_ffn_rc = nullptr;
    snprintf(n, sizeof n, "layers.%u.post_ffn_residual.scale", layer);
    prepare_upload_res_gate(model, n, &d_ffn_bc, &d_ffn_rc);

    /* Optional dense / MoE static weights. */
    uint16_t *d_dense_up = nullptr, *d_dense_dn = nullptr;
    uint16_t *d_gate_T = nullptr, *d_sh_up_T = nullptr, *d_sh_dn_T = nullptr;
    float *d_rbias = nullptr, *d_exp_norm = nullptr, *d_sh_norm = nullptr;
    if (is_dense) {
        snprintf(n, sizeof n, "layers.%u.feed_forward.up.weight", layer);
        d_dense_up = (uint16_t *)upload_tensor(model, n);
        snprintf(n, sizeof n, "layers.%u.feed_forward.down.weight", layer);
        d_dense_dn = (uint16_t *)upload_tensor(model, n);
    } else {
        snprintf(n, sizeof n, "layers.%u.feed_forward.gate_kernel", layer);
        d_gate_T = (uint16_t *)upload_tensor_bf16_transposed(
            model, n, ERGO_HIDDEN_SIZE, ERGO_ROUTED_EXPERTS_PER_LAYER);
        snprintf(n, sizeof n, "layers.%u.feed_forward.router_bias", layer);
        d_rbias = (float *)upload_tensor(model, n);
        snprintf(n, sizeof n, "layers.%u.feed_forward.expert_output_norm.scale", layer);
        d_exp_norm = (float *)upload_tensor(model, n);
        snprintf(n, sizeof n, "layers.%u.feed_forward.shared_up_proj", layer);
        d_sh_up_T = (uint16_t *)upload_tensor_bf16_transposed(
            model, n, ERGO_HIDDEN_SIZE, ERGO_SHARED_INTERMEDIATE_SIZE);
        snprintf(n, sizeof n, "layers.%u.feed_forward.shared_down_proj", layer);
        d_sh_dn_T = (uint16_t *)upload_tensor_bf16_transposed(
            model, n, ERGO_SHARED_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE);
        snprintf(n, sizeof n, "layers.%u.feed_forward.shared_expert_output_norm.scale", layer);
        d_sh_norm = (float *)upload_tensor(model, n);
    }

    /* Scratch + per-layer KV on device. */
    const uint32_t kv_cap = 512u;
    float *d_res = nullptr, *d_scores = nullptr, *d_rlogits = nullptr, *d_rw = nullptr;
    float *d_accum = nullptr, *d_cos = nullptr, *d_sin = nullptr;
    uint16_t *d_x = nullptr, *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_kc = nullptr, *d_vc = nullptr, *d_att = nullptr, *d_proj = nullptr;
    uint16_t *d_mid = nullptr, *d_eout = nullptr, *d_sh_mid = nullptr, *d_sh_out = nullptr;
    uint32_t *d_rids = nullptr;
    uint8_t *d_up_p = nullptr, *d_up_s = nullptr, *d_dn_p = nullptr, *d_dn_s = nullptr;

    HIP_CHECK(hipMalloc(&d_res, ERGO_HIDDEN_SIZE * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_qkv, ERGO_QKV_WIDTH * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_q, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_k, ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_v, ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_kc, kv_cap * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_vc, kv_cap * ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_scores, ERGO_ATTENTION_HEADS * kv_cap * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_att, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_proj, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_mid, ERGO_DENSE_INTERMEDIATE_SIZE * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_cos, (ERGO_HEAD_DIM / 2u) * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sin, (ERGO_HEAD_DIM / 2u) * sizeof(float)));
    if (!is_dense) {
        HIP_CHECK(hipMalloc(&d_rlogits, ERGO_ROUTED_EXPERTS_PER_LAYER * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_rids, ERGO_EXPERTS_PER_TOKEN * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_rw, ERGO_EXPERTS_PER_TOKEN * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_accum, ERGO_HIDDEN_SIZE * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_eout, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_sh_mid, ERGO_SHARED_INTERMEDIATE_SIZE * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_sh_out, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_up_p, ERGO_EXPERT_UP_PACKED_BYTES));
        HIP_CHECK(hipMalloc(&d_up_s, ERGO_EXPERT_UP_SCALE_BYTES));
        HIP_CHECK(hipMalloc(&d_dn_p, ERGO_EXPERT_DOWN_PACKED_BYTES));
        HIP_CHECK(hipMalloc(&d_dn_s, ERGO_EXPERT_DOWN_SCALE_BYTES));
    }

    float inv_freq[ERGO_HEAD_DIM / 2u];
    ergo_rope_inv_freq(inv_freq);

    const double t_load = now_sec();
    for (size_t t = 0u; t < num_tokens; t++) {
        float *h_tok = hidden_host + t * ERGO_HIDDEN_SIZE;
        HIP_CHECK(hipMemcpyAsync(d_res, h_tok, ERGO_HIDDEN_SIZE * sizeof(float),
                                 hipMemcpyHostToDevice, stream));

        /* Attention block */
        if (!ergo_rocm_rmsnorm_f32_to_bf16(d_x, d_res, d_attn_norm, 1u,
                                           ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, stream))
            DIE("attn_norm");
        if (!k3_rocm_bf16_gemv_bf16(d_qkv, d_wqkv, d_x, ERGO_QKV_WIDTH,
                                    ERGO_HIDDEN_SIZE, stream))
            DIE("wqkv");

        float cs[ERGO_HEAD_DIM / 2u], sn[ERGO_HEAD_DIM / 2u];
        if (!is_global) {
            ergo_rope_cos_sin(cs, sn, inv_freq, (uint64_t)t);
            HIP_CHECK(hipMemcpyAsync(d_cos, cs, sizeof cs, hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_sin, sn, sizeof sn, hipMemcpyHostToDevice, stream));
        }
        if (!ergo_rocm_qkv_norm_rope(d_q, d_k, d_v, d_qkv, d_q_norm, d_k_norm,
                                     d_cos, d_sin, !is_global, 1u,
                                     (float)ERGO_RMS_NORM_EPS, stream))
            DIE("qkv_norm_rope");
        if (!ergo_rocm_attention_decode(d_att, d_q, d_kc, d_vc, d_k, d_v,
                                        d_scores, kv_cap, is_global, (uint64_t)t, stream))
            DIE("attention_decode");

        /* Commit K, V for position t into KV buffer */
        HIP_CHECK(hipMemcpyAsync(d_kc + t * ERGO_KV_TOKEN_ELEMS, d_k,
                                 ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_vc + t * ERGO_KV_TOKEN_ELEMS, d_v,
                                 ERGO_KV_TOKEN_ELEMS * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, stream));

        if (!k3_rocm_bf16_gemv_bf16(d_proj, d_wo, d_att, ERGO_HIDDEN_SIZE,
                                    ERGO_HIDDEN_SIZE, stream))
            DIE("wo");
        if (!ergo_rocm_post_norm_residual_blend(d_res, d_proj, d_post_attn_norm,
                                                d_attn_bc, d_attn_rc, 1u,
                                                ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, stream))
            DIE("post_attn_blend");

        /* FFN / MoE block */
        if (!ergo_rocm_rmsnorm_f32_to_bf16(d_x, d_res, d_ffn_norm, 1u,
                                           ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, stream))
            DIE("ffn_norm");

        if (is_dense) {
            if (!k3_rocm_bf16_gemv_bf16(d_mid, d_dense_up, d_x,
                                        ERGO_DENSE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE, stream))
                DIE("dense_up");
            if (!ergo_rocm_relu2_bf16(d_mid, d_mid, ERGO_DENSE_INTERMEDIATE_SIZE, stream))
                DIE("dense_relu2");
            if (!k3_rocm_bf16_gemv_bf16(d_proj, d_dense_dn, d_mid,
                                        ERGO_HIDDEN_SIZE, ERGO_DENSE_INTERMEDIATE_SIZE, stream))
                DIE("dense_dn");
        } else {
            if (!ergo_rocm_ordered_bf16_gemv_f32(d_rlogits, d_gate_T, d_x,
                                                 ERGO_ROUTED_EXPERTS_PER_LAYER,
                                                 ERGO_HIDDEN_SIZE, stream))
                DIE("router_gemv");
            if (!ergo_rocm_router_topk(d_rids, d_rw, d_rlogits, d_rbias, 1u,
                                       ERGO_ROUTED_EXPERTS_PER_LAYER, ERGO_EXPERTS_PER_TOKEN,
                                       (float)ERGO_ROUTED_SCALING_FACTOR, true, stream))
                DIE("router_topk");

            uint32_t h_ids[ERGO_EXPERTS_PER_TOKEN];
            float h_w[ERGO_EXPERTS_PER_TOKEN];
            HIP_CHECK(hipMemcpyAsync(h_ids, d_rids, sizeof h_ids, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipMemcpyAsync(h_w, d_rw, sizeof h_w, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            if (routes_out) memcpy(routes_out + t * ERGO_EXPERTS_PER_TOKEN, h_ids, sizeof h_ids);
            if (weights_out) memcpy(weights_out + t * ERGO_EXPERTS_PER_TOKEN, h_w, sizeof h_w);

            if (!ergo_rocm_zero_f32(d_accum, ERGO_HIDDEN_SIZE, stream)) DIE("zero_accum");

            for (uint32_t k = 0u; k < ERGO_EXPERTS_PER_TOKEN; k++) {
                const uint32_t eid = h_ids[k];
                ergo_expert_spans sp;
                char err[256];
                if (!ergo_resolve_expert_spans(model, layer, eid, &sp, err, sizeof err))
                    DIE(err);

                k3_st_read r_up, r_us, r_dp, r_ds;
                if (!k3_st_read_span(model, sp.shard, sp.up_packed_offset, sp.up_packed_bytes, 4096u, &r_up, err, sizeof err) ||
                    !k3_st_read_span(model, sp.shard, sp.up_scale_offset, sp.up_scale_bytes, 4096u, &r_us, err, sizeof err) ||
                    !k3_st_read_span(model, sp.shard, sp.down_packed_offset, sp.down_packed_bytes, 4096u, &r_dp, err, sizeof err) ||
                    !k3_st_read_span(model, sp.shard, sp.down_scale_offset, sp.down_scale_bytes, 4096u, &r_ds, err, sizeof err))
                    DIE(err);

                HIP_CHECK(hipMemcpyAsync(d_up_p, r_up.data, sp.up_packed_bytes, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_up_s, r_us.data, sp.up_scale_bytes, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_dn_p, r_dp.data, sp.down_packed_bytes, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_dn_s, r_ds.data, sp.down_scale_bytes, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                k3_st_read_release(&r_up);
                k3_st_read_release(&r_us);
                k3_st_read_release(&r_dp);
                k3_st_read_release(&r_ds);

                if (!k3_rocm_mxfp4_gemv_bf16(d_mid, d_up_p, d_up_s, d_x,
                                             ERGO_MOE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE, stream))
                    DIE("mxfp4_up");
                if (!ergo_rocm_relu2_bf16(d_mid, d_mid, ERGO_MOE_INTERMEDIATE_SIZE, stream))
                    DIE("mxfp4_relu2");
                if (!k3_rocm_mxfp4_gemv_bf16(d_eout, d_dn_p, d_dn_s, d_mid,
                                             ERGO_HIDDEN_SIZE, ERGO_MOE_INTERMEDIATE_SIZE, stream))
                    DIE("mxfp4_down");
                if (!ergo_rocm_expert_norm_accum_f32(d_accum, d_eout,
                                                     d_exp_norm + (uint64_t)eid * ERGO_HIDDEN_SIZE,
                                                     h_w[k], ERGO_HIDDEN_SIZE,
                                                     (float)ERGO_RMS_NORM_EPS, stream))
                    DIE("expert_norm_accum");
            }

            /* Shared expert */
            if (!k3_rocm_bf16_gemv_bf16(d_sh_mid, d_sh_up_T, d_x,
                                        ERGO_SHARED_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE, stream))
                DIE("shared_up");
            if (!ergo_rocm_relu2_bf16(d_sh_mid, d_sh_mid, ERGO_SHARED_INTERMEDIATE_SIZE, stream))
                DIE("shared_relu2");
            if (!k3_rocm_bf16_gemv_bf16(d_sh_out, d_sh_dn_T, d_sh_mid,
                                        ERGO_HIDDEN_SIZE, ERGO_SHARED_INTERMEDIATE_SIZE, stream))
                DIE("shared_dn");
            if (!ergo_rocm_shared_norm_add_bf16(d_proj, d_accum, d_sh_out, d_sh_norm,
                                                1u, ERGO_HIDDEN_SIZE,
                                                (float)ERGO_RMS_NORM_EPS, stream))
                DIE("shared_norm_add");
        }

        if (!ergo_rocm_post_norm_residual_blend(d_res, d_proj, d_post_ffn_norm,
                                                d_ffn_bc, d_ffn_rc, 1u,
                                                ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, stream))
            DIE("post_ffn_blend");

        HIP_CHECK(hipMemcpyAsync(h_tok, d_res, ERGO_HIDDEN_SIZE * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    const double t_end = now_sec();
    printf("  GPU layer %u (%s %s): load=%.3fs exec(%zu tok)=%.3fs\n",
           layer, is_dense ? "dense" : "MoE", is_global ? "Global-NoPE" : "SWA-RoPE",
           t_load - t0, num_tokens, t_end - t_load);

    (void)hipFree(d_attn_norm); (void)hipFree(d_q_norm); (void)hipFree(d_k_norm);
    (void)hipFree(d_wqkv); (void)hipFree(d_wo); (void)hipFree(d_post_attn_norm);
    (void)hipFree(d_attn_bc); (void)hipFree(d_attn_rc);
    (void)hipFree(d_ffn_norm); (void)hipFree(d_post_ffn_norm);
    (void)hipFree(d_ffn_bc); (void)hipFree(d_ffn_rc);
    if (d_dense_up) (void)hipFree(d_dense_up);
    if (d_dense_dn) (void)hipFree(d_dense_dn);
    if (d_gate_T) (void)hipFree(d_gate_T);
    if (d_rbias) (void)hipFree(d_rbias);
    if (d_exp_norm) (void)hipFree(d_exp_norm);
    if (d_sh_up_T) (void)hipFree(d_sh_up_T);
    if (d_sh_dn_T) (void)hipFree(d_sh_dn_T);
    if (d_sh_norm) (void)hipFree(d_sh_norm);
    (void)hipFree(d_res); (void)hipFree(d_x); (void)hipFree(d_qkv);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
    (void)hipFree(d_kc); (void)hipFree(d_vc); (void)hipFree(d_scores);
    (void)hipFree(d_att); (void)hipFree(d_proj); (void)hipFree(d_mid);
    (void)hipFree(d_cos); (void)hipFree(d_sin);
    if (d_rlogits) (void)hipFree(d_rlogits);
    if (d_rids) (void)hipFree(d_rids);
    if (d_rw) (void)hipFree(d_rw);
    if (d_accum) (void)hipFree(d_accum);
    if (d_eout) (void)hipFree(d_eout);
    if (d_sh_mid) (void)hipFree(d_sh_mid);
    if (d_sh_out) (void)hipFree(d_sh_out);
    if (d_up_p) (void)hipFree(d_up_p);
    if (d_up_s) (void)hipFree(d_up_s);
    if (d_dn_p) (void)hipFree(d_dn_p);
    if (d_dn_s) (void)hipFree(d_dn_s);
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model_root> <index_json> <out_bin>\n", argv[0]);
        return 2;
    }
    const char *root = argv[1];
    const char *index_path = argv[2];
    const char *out_path = argv[3];

    char err[512];
    ergo_manifest manifest;
    if (!ergo_manifest_load_file(&manifest, index_path, err, sizeof err)) DIE(err);
    k3_st_model model;
    memset(&model, 0, sizeof model);
    if (!ergo_manifest_open_shard_prefix(&manifest, root, 5u, &model, err, sizeof err))
        DIE(err);

    const uint32_t tokens[4] = {4536u, 7u, 3630u, 711u};
    const size_t T = 4u;

    /* Load 4 F32 embedding rows directly from shard 1. */
    const k3_st_tensor *emb = k3_st_find(&model, "tok_embeddings.weight");
    if (emb == NULL) DIE("missing tok_embeddings");
    float *h = (float *)malloc(T * ERGO_HIDDEN_SIZE * sizeof(float));
    for (size_t t = 0u; t < T; t++) {
        k3_st_read rd;
        const uint64_t off = emb->physical_offset +
                             (uint64_t)tokens[t] * ERGO_HIDDEN_SIZE * sizeof(float);
        if (!k3_st_read_span(&model, emb->shard, off,
                             ERGO_HIDDEN_SIZE * sizeof(float), 4096u, &rd, err, sizeof err))
            DIE(err);
        memcpy(h + t * ERGO_HIDDEN_SIZE, rd.data, ERGO_HIDDEN_SIZE * sizeof(float));
        k3_st_read_release(&rd);
    }

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    float *h0 = (float *)malloc(T * ERGO_HIDDEN_SIZE * sizeof(float));
    float *h1 = (float *)malloc(T * ERGO_HIDDEN_SIZE * sizeof(float));
    float *h3 = (float *)malloc(T * ERGO_HIDDEN_SIZE * sizeof(float));
    uint32_t r1_ids[4 * 8], r3_ids[4 * 8];
    float r1_w[4 * 8], r3_w[4 * 8];

    run_gpu_layer(&model, 0u, h, T, nullptr, nullptr, stream);
    memcpy(h0, h, T * ERGO_HIDDEN_SIZE * sizeof(float));

    run_gpu_layer(&model, 1u, h, T, r1_ids, r1_w, stream);
    memcpy(h1, h, T * ERGO_HIDDEN_SIZE * sizeof(float));

    run_gpu_layer(&model, 3u, h, T, r3_ids, r3_w, stream);
    memcpy(h3, h, T * ERGO_HIDDEN_SIZE * sizeof(float));

    /* Final norm + first 256 rows of output.weight -> F32 logits */
    float *d_norm_w = (float *)upload_tensor(&model, "norm.weight");
    const k3_st_tensor *head_t = k3_st_find(&model, "output.weight");
    k3_st_read r_head;
    if (!k3_st_read_span(&model, head_t->shard, head_t->physical_offset,
                         256u * ERGO_HIDDEN_SIZE * sizeof(uint16_t), 4096u,
                         &r_head, err, sizeof err))
        DIE(err);
    uint16_t *d_head256 = nullptr;
    HIP_CHECK(hipMalloc(&d_head256, 256u * ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(d_head256, r_head.data,
                        256u * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                        hipMemcpyHostToDevice));
    k3_st_read_release(&r_head);

    float *d_res = nullptr, *d_logits = nullptr;
    uint16_t *d_x = nullptr;
    HIP_CHECK(hipMalloc(&d_res, ERGO_HIDDEN_SIZE * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, ERGO_HIDDEN_SIZE * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_logits, 256u * sizeof(float)));
    float logits256[4 * 256];
    for (size_t t = 0u; t < T; t++) {
        HIP_CHECK(hipMemcpy(d_res, h3 + t * ERGO_HIDDEN_SIZE,
                            ERGO_HIDDEN_SIZE * sizeof(float), hipMemcpyHostToDevice));
        if (!ergo_rocm_rmsnorm_f32_to_bf16(d_x, d_res, d_norm_w, 1u,
                                           ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, stream))
            DIE("final_norm");
        if (!k3_rocm_bf16_gemv_f32(d_logits, d_head256, d_x, 256u,
                                   ERGO_HIDDEN_SIZE, stream))
            DIE("lm_head");
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(logits256 + t * 256u, d_logits,
                            256u * sizeof(float), hipMemcpyDeviceToHost));
    }

    FILE *f = fopen(out_path, "wb");
    if (f == NULL) DIE("open out_path");
    fwrite(h0, sizeof(float), T * ERGO_HIDDEN_SIZE, f);
    fwrite(h1, sizeof(float), T * ERGO_HIDDEN_SIZE, f);
    fwrite(h3, sizeof(float), T * ERGO_HIDDEN_SIZE, f);
    fwrite(logits256, sizeof(float), T * 256u, f);
    fwrite(r1_ids, sizeof(uint32_t), T * 8u, f);
    fwrite(r1_w, sizeof(float), T * 8u, f);
    fwrite(r3_ids, sizeof(uint32_t), T * 8u, f);
    fwrite(r3_w, sizeof(float), T * 8u, f);
    fclose(f);

    (void)hipFree(d_norm_w); (void)hipFree(d_head256);
    (void)hipFree(d_res); (void)hipFree(d_x); (void)hipFree(d_logits);
    (void)hipStreamDestroy(stream);
    free(h); free(h0); free(h1); free(h3);
    k3_st_model_close(&model);
    ergo_manifest_free(&manifest);
    printf("M3 GPU parity outputs written to %s\n", out_path);
    return 0;
}

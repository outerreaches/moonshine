#include "nc5f_architecture.h"
#include "nc5f_gguf.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float e8m0_to_f32(uint8_t e)
{
    uint32_t bits = (e == 0u) ? UINT32_C(0x00400000) : ((uint32_t)e << 23u);
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static void test_layer_classification(void)
{
    uint32_t n_gdp = 0u, n_dsa = 0u, n_dense = 0u, n_noffn = 0u, n_moe = 0u;
    for (uint32_t l = 0u; l < NC5F_LAYER_COUNT; ++l) {
        if (nc5f_layer_is_gdp(l)) n_gdp++;
        if (nc5f_layer_is_dsa(l)) n_dsa++;
        if (nc5f_layer_is_dense_ffn(l)) n_dense++;
        if (nc5f_layer_is_no_ffn(l)) n_noffn++;
        if (nc5f_layer_is_moe(l)) n_moe++;
        assert(nc5f_layer_is_gdp(l) != nc5f_layer_is_dsa(l));
        assert((int)nc5f_layer_is_dense_ffn(l) + (int)nc5f_layer_is_no_ffn(l) +
               (int)nc5f_layer_is_moe(l) == 1);
    }
    assert(n_gdp == NC5F_GDP_LAYER_COUNT);
    assert(n_dsa == NC5F_DSA_LAYER_COUNT);
    assert(n_dense == NC5F_DENSE_FFN_LAYER_COUNT);
    assert(n_noffn == NC5F_NO_FFN_LAYER_COUNT);
    assert(n_moe == NC5F_MOE_LAYER_COUNT);

    for (uint32_t mi = 0u; mi < NC5F_MOE_LAYER_COUNT; ++mi) {
        uint32_t l = nc5f_moe_index_to_layer(mi);
        assert(l < NC5F_LAYER_COUNT);
        assert(nc5f_layer_is_moe(l));
        assert(nc5f_layer_moe_index(l) == (int32_t)mi);
    }
    assert(nc5f_layer_moe_index(0u) == -1);
    assert(nc5f_layer_moe_index(2u) == -1);
    assert(nc5f_layer_moe_index(NC5F_LAYER_COUNT - 1u) == -1);
    assert(nc5f_layer_classify(NC5F_LAYER_COUNT) == NC5F_LAYER_INVALID);
}

static void test_mxfp4_repack_bit_exact(void)
{
    static const float fp4_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    uint8_t raw[17 * 4];
    for (uint32_t b = 0u; b < 4u; ++b) {
        raw[b * 17u] = (uint8_t)(120u + b * 3u);
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint8_t lo = (uint8_t)((b * 7u + j) & 0x0fu);
            uint8_t hi = (uint8_t)((b * 5u + 15u - j) & 0x0fu);
            raw[b * 17u + 1u + j] = (uint8_t)(lo | (hi << 4u));
        }
    }
    uint8_t packed[16 * 4];
    uint8_t scales[4];
    uint64_t fixed = 0u;
    nc5f_deinterleave_mxfp4_matrix(raw, 4u, packed, scales, &fixed);
    assert(fixed > 0u);

    for (uint32_t b = 0u; b < 4u; ++b) {
        assert(scales[b] == raw[b * 17u]);
        float sc = e8m0_to_f32(scales[b]);
        float ref[32];
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint8_t byte = raw[b * 17u + 1u + j];
            ref[j]       = fp4_lut[byte & 0x0fu] * sc;
            ref[j + 16u] = fp4_lut[byte >> 4u]   * sc;
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t byte = packed[b * 16u + k];
            uint8_t n0 = byte & 0x0fu;
            uint8_t n1 = byte >> 4u;
            assert(n0 != 0x08u && n1 != 0x08u); /* zero-gauge canonicalized */
            float v0 = fp4_lut[n0] * sc;
            float v1 = fp4_lut[n1] * sc;
            assert(v0 == ref[2u * k]);
            assert(v1 == ref[2u * k + 1u]);
        }
    }
}

static void test_negative_contracts(void)
{
    nc5f_gguf_tensor bad;
    memset(&bad, 0, sizeof bad);
    bad.name = (char *)"blk.2.ffn_up.weight"; /* layer 2 has no FFN */
    bad.ggml_type = NC5F_GGML_TYPE_BF16;
    bad.n_dims = 2u;
    bad.ne[0] = NC5F_HIDDEN_SIZE;
    bad.ne[1] = NC5F_DENSE_INTERMEDIATE_SIZE;
    bad.byte_length = nc5f_gguf_tensor_bytes(bad.ggml_type, bad.n_dims, bad.ne);
    assert(!nc5f_architecture_validate_tensor(&bad));

    bad.name = (char *)"blk.3.ffn_up_exps.weight";
    bad.ggml_type = NC5F_GGML_TYPE_BF16; /* wrong dtype, must be MXFP4 */
    bad.n_dims = 3u;
    bad.ne[0] = NC5F_MOE_LATENT_SIZE;
    bad.ne[1] = NC5F_MOE_INTERMEDIATE_SIZE;
    bad.ne[2] = NC5F_ROUTED_EXPERTS_PER_LAYER;
    bad.byte_length = nc5f_gguf_tensor_bytes(bad.ggml_type, bad.n_dims, bad.ne);
    assert(!nc5f_architecture_validate_tensor(&bad));
}

int main(int argc, char **argv)
{
    test_layer_classification();
    test_mxfp4_repack_bit_exact();
    test_negative_contracts();
    printf("test_nc5f_architecture (%s): unit tests OK (%u layers, %u MoE, MXFP4 repack bit-exact)\n",
           NC5F_VARIANT_NAME, NC5F_LAYER_COUNT, NC5F_MOE_LAYER_COUNT);

    const char *model_dir = NULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0) model_dir = argv[i + 1];
    }
    if (model_dir) {
        nc5f_gguf_model model;
        char err[512];
        if (!nc5f_gguf_open_path(&model, model_dir, err, sizeof err)) {
            fprintf(stderr, "FAIL open %s: %s\n", model_dir, err);
            return 1;
        }
        nc5f_architecture_report rep;
        if (!nc5f_architecture_validate(&model, &rep, err, sizeof err)) {
            fprintf(stderr, "FAIL validate %s: %s\n", model_dir, err);
            nc5f_gguf_close(&model);
            return 1;
        }
        if (model.static_only) {
            printf("test_nc5f_architecture: LIVE STATIC-ONLY GGUF OK (%zu shards, %zu tensors, %llu B, "
                   "static=%.3f GiB, sha256=%s)\n",
                   model.shard_count, model.tensor_count,
                   (unsigned long long)rep.total_bytes,
                   (double)rep.static_bytes / (1024.0 * 1024.0 * 1024.0),
                   model.manifest_sha256);
        } else {
            nc5f_expert_spans sp;
            if (!nc5f_resolve_expert_spans(&model, 3u, 0u, &sp, err, sizeof err)) {
                fprintf(stderr, "FAIL spans L3 E0: %s\n", err);
                nc5f_gguf_close(&model);
                return 1;
            }
            printf("test_nc5f_architecture: LIVE GGUF OK (%zu shards, %zu tensors, %llu B, "
                   "static=%.3f GiB, routed=%.3f GiB, sha256=%s, L3.E0 up_off=%llu dn_off=%llu)\n",
                   model.shard_count, model.tensor_count,
                   (unsigned long long)rep.total_bytes,
                   (double)rep.static_bytes / (1024.0 * 1024.0 * 1024.0),
                   (double)rep.routed_bytes / (1024.0 * 1024.0 * 1024.0),
                   model.manifest_sha256,
                   (unsigned long long)sp.up_offset,
                   (unsigned long long)sp.down_offset);
        }
        nc5f_gguf_close(&model);
    }
    return 0;
}

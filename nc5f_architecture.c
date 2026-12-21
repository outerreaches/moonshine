#include "nc5f_architecture.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (!error || error_size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

#ifdef NC5F_VARIANT_NANO
static const uint8_t kDsaLayers[NC5F_DSA_LAYER_COUNT] = {
    3u, 7u, 12u, 17u, 22u, 27u, 32u, 36u
};

static const uint8_t kNoFfnLayers[NC5F_NO_FFN_LAYER_COUNT] = {
    2u, 6u, 11u, 16u, 21u, 26u, 31u, 35u
};

static const uint8_t kMoeLayers[NC5F_MOE_LAYER_COUNT] = {
     3u,  4u,  5u,  7u,  8u,  9u, 10u, 12u, 13u, 14u, 15u, 17u, 18u, 19u,
    20u, 22u, 23u, 24u, 25u, 27u, 28u, 29u, 30u, 32u, 33u, 34u, 36u, 37u
};
#else
static const uint8_t kDsaLayers[NC5F_DSA_LAYER_COUNT] = {
    3u, 7u, 11u, 15u, 19u, 23u, 27u, 32u, 36u, 40u, 44u, 48u
};

static const uint8_t kNoFfnLayers[NC5F_NO_FFN_LAYER_COUNT] = {
    2u, 6u, 10u, 14u, 18u, 22u, 26u, 31u, 35u, 39u, 43u, 47u
};

static const uint8_t kMoeLayers[NC5F_MOE_LAYER_COUNT] = {
     3u,  4u,  5u,  7u,  8u,  9u, 11u, 12u, 13u, 15u, 16u, 17u,
    19u, 20u, 21u, 23u, 24u, 25u, 27u, 28u, 29u, 30u, 32u, 33u,
    34u, 36u, 37u, 38u, 40u, 41u, 42u, 44u, 45u, 46u, 48u, 49u
};
#endif

nc5f_layer_kind nc5f_layer_classify(uint32_t layer)
{
    if (layer >= NC5F_LAYER_COUNT) return NC5F_LAYER_INVALID;
    if (layer == 0u || layer == 1u ||
        layer == (NC5F_LAYER_COUNT - 2u) || layer == (NC5F_LAYER_COUNT - 1u)) {
        return NC5F_LAYER_GDP_DENSE;
    }
    for (uint32_t i = 0u; i < NC5F_NO_FFN_LAYER_COUNT; ++i) {
        if (kNoFfnLayers[i] == layer) return NC5F_LAYER_GDP_ONLY;
    }
    for (uint32_t i = 0u; i < NC5F_DSA_LAYER_COUNT; ++i) {
        if (kDsaLayers[i] == layer) return NC5F_LAYER_DSA_MOE;
    }
    return NC5F_LAYER_GDP_MOE;
}

bool nc5f_layer_is_gdp(uint32_t layer)
{
    nc5f_layer_kind k = nc5f_layer_classify(layer);
    return k == NC5F_LAYER_GDP_DENSE || k == NC5F_LAYER_GDP_ONLY || k == NC5F_LAYER_GDP_MOE;
}

bool nc5f_layer_is_dsa(uint32_t layer)
{
    return nc5f_layer_classify(layer) == NC5F_LAYER_DSA_MOE;
}

bool nc5f_layer_is_dense_ffn(uint32_t layer)
{
    return nc5f_layer_classify(layer) == NC5F_LAYER_GDP_DENSE;
}

bool nc5f_layer_is_no_ffn(uint32_t layer)
{
    return nc5f_layer_classify(layer) == NC5F_LAYER_GDP_ONLY;
}

bool nc5f_layer_is_moe(uint32_t layer)
{
    nc5f_layer_kind k = nc5f_layer_classify(layer);
    return k == NC5F_LAYER_DSA_MOE || k == NC5F_LAYER_GDP_MOE;
}

int32_t nc5f_layer_moe_index(uint32_t layer)
{
    for (uint32_t i = 0u; i < NC5F_MOE_LAYER_COUNT; ++i) {
        if (kMoeLayers[i] == layer) return (int32_t)i;
    }
    return -1;
}

uint32_t nc5f_moe_index_to_layer(uint32_t moe_index)
{
    if (moe_index >= NC5F_MOE_LAYER_COUNT) return UINT32_MAX;
    return kMoeLayers[moe_index];
}

int32_t nc5f_layer_dsa_index(uint32_t layer)
{
    for (uint32_t i = 0u; i < NC5F_DSA_LAYER_COUNT; ++i) {
        if (kDsaLayers[i] == layer) return (int32_t)i;
    }
    return -1;
}

int32_t nc5f_layer_gdp_index(uint32_t layer)
{
    if (!nc5f_layer_is_gdp(layer)) return -1;
    int32_t idx = 0;
    for (uint32_t l = 0u; l < layer; ++l) {
        if (nc5f_layer_is_gdp(l)) idx++;
    }
    return idx;
}

static bool expect_tensor(const nc5f_gguf_tensor *t,
                          uint32_t                type,
                          uint32_t                nd,
                          uint64_t                d0,
                          uint64_t                d1,
                          uint64_t                d2)
{
    if (!t || t->ggml_type != type || t->n_dims != nd) return false;
    if (t->ne[0] != d0) return false;
    if (nd >= 2u && t->ne[1] != d1) return false;
    if (nd >= 3u && t->ne[2] != d2) return false;
    uint64_t expected_bytes = nc5f_gguf_tensor_bytes(type, nd, t->ne);
    return expected_bytes != 0u && t->byte_length == expected_bytes;
}

bool nc5f_architecture_validate_tensor(const nc5f_gguf_tensor *t)
{
    if (!t || !t->name) return false;
    const char *name = t->name;

    if (strcmp(name, "token_embd.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_VOCAB_SIZE, 1u);
    if (strcmp(name, "output.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_VOCAB_SIZE, 1u);
    if (strcmp(name, "output_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HIDDEN_SIZE, 1u, 1u);
    if (strcmp(name, "hc_head_read.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HC_STREAMS, 1u, 1u);

    if (strncmp(name, "blk.", 4u) != 0) return false;
    char *end = NULL;
    unsigned long layer_ul = strtoul(name + 4u, &end, 10);
    if (!end || end == name + 4u || *end != '.' || layer_ul >= NC5F_LAYER_COUNT) return false;
    const uint32_t layer = (uint32_t)layer_ul;
    const char *sub = end + 1u;
    const nc5f_layer_kind kind = nc5f_layer_classify(layer);

    /* Common per-layer attention norm & HC attn weights (all 52 layers). */
    if (strcmp(sub, "attn_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HIDDEN_SIZE, 1u, 1u);
    if (strcmp(sub, "hc_attn_read.weight") == 0 || strcmp(sub, "hc_attn_write.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HC_STREAMS, 1u, 1u);
    if (strcmp(sub, "hc_attn_mix.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 2u, NC5F_HC_STREAMS, NC5F_HC_STREAMS, 1u);

    /* GDP attention block (40 layers). */
    if (nc5f_layer_is_gdp(layer)) {
        if (strcmp(sub, "attn_q.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_GDP_Q_DIM, 1u);
        if (strcmp(sub, "attn_k.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_GDP_K_DIM, 1u);
        if (strcmp(sub, "attn_v.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_GDP_V_DIM, 1u);
        if (strcmp(sub, "attn_output.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_GDP_INNER_SIZE, NC5F_HIDDEN_SIZE, 1u);
        if (strcmp(sub, "attn_gate.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_GDP_INNER_SIZE, 1u);
        if (strcmp(sub, "ssm_conv1d.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 2u, NC5F_GDP_CONV_KERNEL, NC5F_GDP_CONV_CHANNELS, 1u);
        if (strcmp(sub, "ssm_alpha.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_GDP_HEAD_COUNT, 1u);
        if (strcmp(sub, "ssm_beta.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R, 1u);
        if (strcmp(sub, "ssm_a.weight") == 0 || strcmp(sub, "ssm_dt.bias") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_GDP_HEAD_COUNT, 1u, 1u);
        if (strcmp(sub, "ssm_norm.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_GDP_INNER_SIZE, 1u, 1u);
    } else {
        /* DSA attention + Lightning Indexer (12 layers). */
        if (strcmp(sub, "attn_q.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_DSA_Q_DIM, 1u);
        if (strcmp(sub, "attn_k.weight") == 0 || strcmp(sub, "attn_v.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_DSA_HEAD_DIM, 1u);
        if (strcmp(sub, "attn_output.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_DSA_Q_DIM, NC5F_HIDDEN_SIZE, 1u);
        if (strcmp(sub, "indexer.attn_q_b.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE,
                                 NC5F_DSA_INDEXER_HEADS * NC5F_DSA_INDEXER_HEAD_DIM, 1u);
        if (strcmp(sub, "indexer.attn_k.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_DSA_INDEXER_HEAD_DIM, 1u);
        if (strcmp(sub, "indexer.proj.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 2u, NC5F_HIDDEN_SIZE, NC5F_DSA_INDEXER_HEADS, 1u);
        if (strcmp(sub, "indexer.q_norm.weight") == 0 || strcmp(sub, "indexer.q_norm.bias") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HIDDEN_SIZE, 1u, 1u);
        if (strcmp(sub, "indexer.k_norm.weight") == 0 || strcmp(sub, "indexer.k_norm.bias") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_DSA_INDEXER_HEAD_DIM, 1u, 1u);
    }

    if (kind == NC5F_LAYER_GDP_ONLY) return false;

    /* Common FFN norm & HC FFN weights (40 layers: 4 dense + 36 MoE). */
    if (strcmp(sub, "ffn_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HIDDEN_SIZE, 1u, 1u);
    if (strcmp(sub, "hc_ffn_read.weight") == 0 || strcmp(sub, "hc_ffn_write.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HC_STREAMS, 1u, 1u);
    if (strcmp(sub, "hc_ffn_mix.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 2u, NC5F_HC_STREAMS, NC5F_HC_STREAMS, 1u);

    if (kind == NC5F_LAYER_GDP_DENSE) {
        if (strcmp(sub, "ffn_up.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_DENSE_INTERMEDIATE_SIZE, 1u);
        if (strcmp(sub, "ffn_down.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_DENSE_INTERMEDIATE_SIZE, NC5F_HIDDEN_SIZE, 1u);
        return false;
    }

    /* Shortcut Latent ReLU^2 MoE tensors (36 layers). */
    if (strcmp(sub, "hc_moe_read.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HC_STREAMS, 1u, 1u);
    if (strcmp(sub, "ffn_pre_exp_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_HIDDEN_SIZE, 1u, 1u);
    if (strcmp(sub, "ffn_routed_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_MOE_LATENT_SIZE, 1u, 1u);
    if (strcmp(sub, "ffn_gate_inp.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 2u, NC5F_HIDDEN_SIZE, NC5F_ROUTED_EXPERTS_PER_LAYER, 1u);
    if (strcmp(sub, "exp_probs_b.bias") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, NC5F_ROUTED_EXPERTS_PER_LAYER, 1u, 1u);
    if (strcmp(sub, "ffn_latent_down.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_MOE_LATENT_SIZE, 1u);
    if (strcmp(sub, "ffn_latent_up.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_MOE_LATENT_SIZE, NC5F_HIDDEN_SIZE, 1u);
    if (strcmp(sub, "ffn_up_shexp.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_HIDDEN_SIZE, NC5F_SHARED_INTERMEDIATE_SIZE, 1u);
    if (strcmp(sub, "ffn_down_shexp.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, NC5F_SHARED_INTERMEDIATE_SIZE, NC5F_HIDDEN_SIZE, 1u);
    if (strcmp(sub, "ffn_up_exps.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_MXFP4, 3u,
                             NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_ROUTED_EXPERTS_PER_LAYER);
    if (strcmp(sub, "ffn_down_exps.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_MXFP4, 3u,
                             NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE, NC5F_ROUTED_EXPERTS_PER_LAYER);
    return false;
}

bool nc5f_architecture_validate(const nc5f_gguf_model    *model,
                                nc5f_architecture_report *report,
                                char                     *error,
                                size_t                    error_size)
{
    if (!model) {
        set_err(error, error_size, "null model");
        return false;
    }
    nc5f_architecture_report r;
    memset(&r, 0, sizeof r);

    uint32_t per_layer_count[NC5F_LAYER_COUNT];
    memset(per_layer_count, 0, sizeof per_layer_count);

    for (size_t i = 0u; i < model->tensor_count; ++i) {
        const nc5f_gguf_tensor *t = &model->tensors[i];
        if (!nc5f_architecture_validate_tensor(t)) {
            set_err(error, error_size,
                    "contract violation on tensor %s (type=%s dims=%u ne=%llu,%llu,%llu bytes=%llu)",
                    t->name ? t->name : "<null>",
                    nc5f_gguf_type_name(t->ggml_type), t->n_dims,
                    (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                    (unsigned long long)t->ne[2], (unsigned long long)t->byte_length);
            return false;
        }
        r.total_bytes += t->byte_length;
        if (strncmp(t->name, "blk.", 4u) != 0) {
            r.global_count++;
            r.static_bytes += t->byte_length;
        } else {
            uint32_t layer = (uint32_t)strtoul(t->name + 4u, NULL, 10);
            per_layer_count[layer]++;
            if (strstr(t->name, "_exps.weight") != NULL) {
                r.routed_stack_count++;
                r.routed_bytes += t->byte_length;
            } else {
                r.static_layer_count++;
                r.static_bytes += t->byte_length;
            }
        }
    }

    for (uint32_t l = 0u; l < NC5F_LAYER_COUNT; ++l) {
        nc5f_layer_kind k = nc5f_layer_classify(l);
        uint32_t expected = 0u;
        if (k == NC5F_LAYER_GDP_DENSE) {
            expected = NC5F_DENSE_LAYER_TENSOR_COUNT;
            r.gdp_layers++;
            r.dense_ffn_layers++;
        } else if (k == NC5F_LAYER_GDP_ONLY) {
            expected = NC5F_NO_FFN_LAYER_TENSOR_COUNT;
            r.gdp_layers++;
            r.no_ffn_layers++;
        } else if (k == NC5F_LAYER_DSA_MOE) {
            expected = NC5F_MOE_STATIC_TENSOR_COUNT +
                       (model->static_only ? 0u : NC5F_MOE_ROUTED_TENSOR_COUNT);
            r.dsa_layers++;
            r.moe_layers++;
        } else {
            expected = NC5F_MOE_STATIC_TENSOR_COUNT +
                       (model->static_only ? 0u : NC5F_MOE_ROUTED_TENSOR_COUNT);
            r.gdp_layers++;
            r.moe_layers++;
        }
        if (per_layer_count[l] != expected) {
            set_err(error, error_size, "layer %u tensor count mismatch: got %u expected %u",
                    l, per_layer_count[l], expected);
            return false;
        }
    }

    const size_t exp_tensors = model->static_only
        ? (NC5F_TOTAL_TENSOR_COUNT - NC5F_MOE_LAYER_COUNT * NC5F_MOE_ROUTED_TENSOR_COUNT)
        : NC5F_TOTAL_TENSOR_COUNT;
    const uint64_t exp_routed = model->static_only ? 0u : NC5F_ROUTED_TENSOR_BYTES;
    const uint64_t exp_total  = model->static_only ? NC5F_STATIC_TENSOR_BYTES : NC5F_TOTAL_TENSOR_BYTES;

    if (r.global_count != NC5F_GLOBAL_TENSOR_COUNT ||
        model->tensor_count != exp_tensors ||
        r.total_bytes != exp_total ||
        r.routed_bytes != exp_routed ||
        r.static_bytes != NC5F_STATIC_TENSOR_BYTES) {
        set_err(error, error_size,
                "aggregate contract mismatch: tensors=%zu (exp %zu) total=%llu (exp %llu)",
                model->tensor_count, exp_tensors,
                (unsigned long long)r.total_bytes, (unsigned long long)exp_total);
        return false;
    }

    if (report) *report = r;
    return true;
}

bool nc5f_resolve_expert_spans(const nc5f_gguf_model *model,
                               uint32_t               layer,
                               uint32_t               expert,
                               nc5f_expert_spans     *spans,
                               char                  *error,
                               size_t                 error_size)
{
    if (!model || !spans || !nc5f_layer_is_moe(layer) || expert >= NC5F_ROUTED_EXPERTS_PER_LAYER) {
        set_err(error, error_size, "invalid layer (%u) or expert (%u)", layer, expert);
        return false;
    }
    char up_name[64], dn_name[64];
    snprintf(up_name, sizeof up_name, "blk.%u.ffn_up_exps.weight", layer);
    snprintf(dn_name, sizeof dn_name, "blk.%u.ffn_down_exps.weight", layer);
    const nc5f_gguf_tensor *up = nc5f_gguf_find_tensor(model, up_name);
    const nc5f_gguf_tensor *dn = nc5f_gguf_find_tensor(model, dn_name);
    if (!up || !dn) {
        set_err(error, error_size, "missing routed expert tensors for layer %u", layer);
        return false;
    }
    if (up->byte_length != NC5F_EXPERT_UP_RAW_BYTES * NC5F_ROUTED_EXPERTS_PER_LAYER ||
        dn->byte_length != NC5F_EXPERT_DOWN_RAW_BYTES * NC5F_ROUTED_EXPERTS_PER_LAYER) {
        set_err(error, error_size, "unexpected expert stack size for layer %u", layer);
        return false;
    }
    spans->up_shard = up->shard;
    spans->down_shard = dn->shard;
    spans->up_fd = model->shards[up->shard].fd;
    spans->up_direct_fd = model->shards[up->shard].direct_fd;
    spans->down_fd = model->shards[dn->shard].fd;
    spans->down_direct_fd = model->shards[dn->shard].direct_fd;
    spans->up_offset = up->byte_offset + (uint64_t)expert * NC5F_EXPERT_UP_RAW_BYTES;
    spans->up_bytes = NC5F_EXPERT_UP_RAW_BYTES;
    spans->down_offset = dn->byte_offset + (uint64_t)expert * NC5F_EXPERT_DOWN_RAW_BYTES;
    spans->down_bytes = NC5F_EXPERT_DOWN_RAW_BYTES;
    return true;
}

void nc5f_deinterleave_mxfp4_matrix(const uint8_t *gguf_mxfp4,
                                    uint64_t       n_blocks,
                                    uint8_t       *out_packed,
                                    uint8_t       *out_scales,
                                    uint64_t      *out_negzero_fixed)
{
    /* GGUF block_mxfp4 layout: 1 byte E8M0 scale followed by 16 bytes split-half nibbles
     * (qs[j] & 0xf = elem j for j=0..15, qs[j] >> 4 = elem j+16).
     * Repack to standard OCP adjacent-pair layout (dst[k] = elem[2k] | (elem[2k+1] << 4))
     * matching Moonshine ergo_rocm_ops MXFP4 GEMV/WMMA kernels, while canonicalizing
     * -0.0 (0x8) -> +0.0 (0x0) (zero-gauge lossless for FP4 E2M1). */
    uint64_t fixed = 0u;
    for (uint64_t b = 0u; b < n_blocks; ++b) {
        const uint8_t *blk = gguf_mxfp4 + b * 17u;
        out_scales[b] = blk[0];
        const uint8_t *qs = blk + 1u;
        uint8_t *dst = out_packed + b * 16u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint8_t e0 = qs[2u * k]      & 0x0fu;
            uint8_t e1 = qs[2u * k + 1u] & 0x0fu;
            if (e0 == 0x08u) { e0 = 0u; fixed++; }
            if (e1 == 0x08u) { e1 = 0u; fixed++; }
            dst[k] = (uint8_t)(e0 | (e1 << 4u));

            uint8_t h0 = (qs[2u * k]      >> 4u) & 0x0fu;
            uint8_t h1 = (qs[2u * k + 1u] >> 4u) & 0x0fu;
            if (h0 == 0x08u) { h0 = 0u; fixed++; }
            if (h1 == 0x08u) { h1 = 0u; fixed++; }
            dst[8u + k] = (uint8_t)(h0 | (h1 << 4u));
        }
    }
    if (out_negzero_fixed) *out_negzero_fixed = fixed;
}

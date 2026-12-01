#include "ergo_architecture.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const char *suffix;
    k3_st_dtype dtype;
    uint8_t     ndim;
    uint64_t    shape[4];
    bool        is_expert_stack;
} contract;

#define BF  K3_ST_DTYPE_BF16
#define F32 K3_ST_DTYPE_F32
#define U8  K3_ST_DTYPE_U8

#define C1(n, d, a)          {n, d, 1u, {a, 0u, 0u, 0u}, false}
#define C2(n, d, a, b)       {n, d, 2u, {a, b, 0u, 0u}, false}
#define C3E(n, d, a, b, c)   {n, d, 3u, {a, b, c, 0u}, true}
#define COUNT(table)         (sizeof(table) / sizeof *(table))

static const contract globals[] = {
    C1("norm.weight",           F32, ERGO_HIDDEN_SIZE),
    C2("output.weight",         BF,  ERGO_VOCAB_SIZE, ERGO_HIDDEN_SIZE),
    C2("tok_embeddings.weight", F32, ERGO_VOCAB_SIZE, ERGO_HIDDEN_SIZE),
};

/* Present on all 64 layers (attention + sandwich norms + residual gates). */
static const contract common_layer[] = {
    C1("attention.k_norm.weight",       F32, ERGO_HEAD_DIM),
    C1("attention.q_norm.weight",       F32, ERGO_HEAD_DIM),
    C2("attention.wo.weight",           BF,  ERGO_HIDDEN_SIZE, ERGO_HIDDEN_SIZE),
    C2("attention.wqkv.weight",         BF,  ERGO_QKV_WIDTH, ERGO_HIDDEN_SIZE),
    C1("attention_norm.weight",         F32, ERGO_HIDDEN_SIZE),
    C1("ffn_norm.weight",               F32, ERGO_HIDDEN_SIZE),
    C1("post_attention_norm.weight",    F32, ERGO_HIDDEN_SIZE),
    C1("post_attention_residual.scale", F32, ERGO_HIDDEN_SIZE),
    C1("post_ffn_norm.weight",          F32, ERGO_HIDDEN_SIZE),
    C1("post_ffn_residual.scale",       F32, ERGO_HIDDEN_SIZE),
};

/* Layer 0 only: non-gated ReLU^2 dense MLP. */
static const contract dense_ffn[] = {
    C2("feed_forward.down.weight", BF, ERGO_HIDDEN_SIZE, ERGO_DENSE_INTERMEDIATE_SIZE),
    C2("feed_forward.up.weight",   BF, ERGO_DENSE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE),
};

/*
 * Layers 1..63: 256 MXFP4 routed experts + BF16 shared expert + F32 router bias.
 * Note checkpoint storage orientations verified against HF conversion_mapping.py
 * and SGLang ergo.py:
 *   - gate_kernel:      [hidden_size, num_experts] (transposed vs [out, in])
 *   - shared_up_proj:   [in, out] = [8192, 8192]   (transposed vs [out, in])
 *   - shared_down_proj: [in, out] = [8192, 8192]   (transposed vs [out, in])
 *   - up_proj / down_proj: [num_experts, out, in/2] packed MXFP4
 *   - up_proj_scale / down_proj_scale: [num_experts, out, in/32] UE8M0 scales
 */
static const contract moe_ffn[] = {
    C3E("feed_forward.down_proj",
        U8, ERGO_ROUTED_EXPERTS_PER_LAYER, ERGO_HIDDEN_SIZE,
        ERGO_MOE_INTERMEDIATE_SIZE / 2u),
    C3E("feed_forward.down_proj_scale",
        U8, ERGO_ROUTED_EXPERTS_PER_LAYER, ERGO_HIDDEN_SIZE,
        ERGO_MOE_INTERMEDIATE_SIZE / ERGO_MXFP4_GROUP_SIZE),
    C2("feed_forward.expert_output_norm.scale",
       F32, ERGO_ROUTED_EXPERTS_PER_LAYER, ERGO_HIDDEN_SIZE),
    C2("feed_forward.gate_kernel",
       BF, ERGO_HIDDEN_SIZE, ERGO_ROUTED_EXPERTS_PER_LAYER),
    C1("feed_forward.router_bias",
       F32, ERGO_ROUTED_EXPERTS_PER_LAYER),
    C2("feed_forward.shared_down_proj",
       BF, ERGO_SHARED_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE),
    C1("feed_forward.shared_expert_output_norm.scale",
       F32, ERGO_HIDDEN_SIZE),
    C2("feed_forward.shared_up_proj",
       BF, ERGO_HIDDEN_SIZE, ERGO_SHARED_INTERMEDIATE_SIZE),
    C3E("feed_forward.up_proj",
        U8, ERGO_ROUTED_EXPERTS_PER_LAYER, ERGO_MOE_INTERMEDIATE_SIZE,
        ERGO_HIDDEN_SIZE / 2u),
    C3E("feed_forward.up_proj_scale",
        U8, ERGO_ROUTED_EXPERTS_PER_LAYER, ERGO_MOE_INTERMEDIATE_SIZE,
        ERGO_HIDDEN_SIZE / ERGO_MXFP4_GROUP_SIZE),
};

static bool fail(char *error, size_t size, const char *format, ...)
{
    if (error != NULL && size > 0u) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, size, format, args);
        va_end(args);
    }
    return false;
}

static size_t dtype_bytes(k3_st_dtype dtype)
{
    switch (dtype) {
    case K3_ST_DTYPE_U8:
    case K3_ST_DTYPE_F8_E4M3:
        return 1u;
    case K3_ST_DTYPE_BF16:
        return 2u;
    case K3_ST_DTYPE_F32:
        return 4u;
    default:
        return 0u;
    }
}

/* Strict decimal: no sign, no leading zero unless the value is exactly "0". */
static bool parse_index(const char *text, const char **end, uint32_t limit,
                        uint32_t *value)
{
    if (text[0] < '0' || text[0] > '9') {
        return false;
    }
    if (text[0] == '0' && text[1] >= '0' && text[1] <= '9') {
        return false;
    }
    uint64_t parsed = 0u;
    const char *cursor = text;
    while (*cursor >= '0' && *cursor <= '9') {
        parsed = parsed * 10u + (uint64_t)(*cursor - '0');
        if (parsed > limit) {
            return false;
        }
        cursor++;
    }
    *value = (uint32_t)parsed;
    *end = cursor;
    return true;
}

static const contract *lookup(const contract *table, size_t count,
                              const char *suffix)
{
    for (size_t i = 0u; i < count; i++) {
        if (strcmp(table[i].suffix, suffix) == 0) {
            return &table[i];
        }
    }
    return NULL;
}

static bool matches(const k3_st_tensor *tensor, const contract *entry)
{
    if (tensor->dtype != entry->dtype || tensor->ndim != entry->ndim) {
        return false;
    }
    uint64_t expected_bytes = dtype_bytes(entry->dtype);
    if (expected_bytes == 0u) {
        return false;
    }
    for (uint8_t dim = 0u; dim < entry->ndim; dim++) {
        if (tensor->shape[dim] != entry->shape[dim]) {
            return false;
        }
        expected_bytes *= entry->shape[dim];
    }
    for (uint8_t dim = entry->ndim; dim < K3_ST_MAX_DIMS; dim++) {
        if (tensor->shape[dim] != 0u) {
            return false;
        }
    }
    return tensor->byte_length == expected_bytes;
}

static const contract *resolve_tensor(const char *name,
                                      bool       *is_layer,
                                      uint32_t   *layer_out)
{
    if (is_layer != NULL) {
        *is_layer = false;
    }
    if (layer_out != NULL) {
        *layer_out = 0u;
    }
    if (name == NULL) {
        return NULL;
    }
    const contract *entry = lookup(globals, COUNT(globals), name);
    if (entry != NULL) {
        return entry;
    }

    static const char prefix[] = "layers.";
    if (strncmp(name, prefix, sizeof prefix - 1u) != 0) {
        return NULL;
    }
    const char *cursor = name + sizeof prefix - 1u;
    uint32_t layer = 0u;
    if (!parse_index(cursor, &cursor, ERGO_LAYER_COUNT - 1u, &layer) ||
        *cursor != '.') {
        return NULL;
    }
    cursor++;

    if (is_layer != NULL) {
        *is_layer = true;
    }
    if (layer_out != NULL) {
        *layer_out = layer;
    }

    entry = lookup(common_layer, COUNT(common_layer), cursor);
    if (entry != NULL) {
        return entry;
    }
    if (ergo_layer_is_dense(layer)) {
        return lookup(dense_ffn, COUNT(dense_ffn), cursor);
    }
    return lookup(moe_ffn, COUNT(moe_ffn), cursor);
}

bool ergo_layer_is_dense(uint32_t layer)
{
    return layer < ERGO_DENSE_LAYER_COUNT;
}

bool ergo_layer_is_moe(uint32_t layer)
{
    return layer >= ERGO_DENSE_LAYER_COUNT && layer < ERGO_LAYER_COUNT;
}

bool ergo_layer_is_global(uint32_t layer)
{
    return layer < ERGO_LAYER_COUNT &&
           ((layer + 1u) % ERGO_GLOBAL_EVERY_N) == 0u;
}

bool ergo_layer_uses_rope(uint32_t layer)
{
    return layer < ERGO_LAYER_COUNT && !ergo_layer_is_global(layer);
}

uint32_t ergo_layer_window(uint32_t layer)
{
    if (layer >= ERGO_LAYER_COUNT || ergo_layer_is_global(layer)) {
        return 0u;
    }
    return ERGO_LOCAL_WINDOW;
}

bool ergo_architecture_validate_tensor(const k3_st_tensor *tensor)
{
    if (tensor == NULL || tensor->name == NULL) {
        return false;
    }
    const contract *entry = resolve_tensor(tensor->name, NULL, NULL);
    return entry != NULL && matches(tensor, entry);
}

static bool validate_internal(const k3_st_model        *model,
                              bool                      require_complete,
                              ergo_architecture_report *report,
                              char                     *error,
                              size_t                    error_size)
{
    if (report != NULL) {
        memset(report, 0, sizeof *report);
    }
    if (model == NULL || model->tensors == NULL || model->tensor_count == 0u) {
        return fail(error, error_size, "model metadata is empty");
    }

    ergo_architecture_report local;
    memset(&local, 0, sizeof local);
    uint8_t layer_seen[ERGO_LAYER_COUNT];
    memset(layer_seen, 0, sizeof layer_seen);

    for (size_t i = 0u; i < model->tensor_count; i++) {
        const k3_st_tensor *tensor = &model->tensors[i];
        if (tensor->name == NULL) {
            return fail(error, error_size, "tensor %zu has no name", i);
        }
        /* Reject duplicate names even if caller bypassed sorted dedup. */
        if (i > 0u && strcmp(model->tensors[i - 1u].name, tensor->name) == 0) {
            return fail(error, error_size, "duplicate tensor %s", tensor->name);
        }
        bool is_layer = false;
        uint32_t layer = 0u;
        const contract *entry = resolve_tensor(tensor->name, &is_layer, &layer);
        if (entry == NULL || !matches(tensor, entry)) {
            return fail(error, error_size, "unexpected tensor %s", tensor->name);
        }
        if (!is_layer) {
            local.global_count++;
        } else {
            layer_seen[layer]++;
            if (entry->is_expert_stack) {
                local.expert_stack_count++;
            } else {
                local.layer_static_count++;
            }
        }
    }

    if (local.global_count != 0u &&
        local.global_count != ERGO_GLOBAL_TENSOR_COUNT) {
        return fail(error, error_size, "global tensor count %zu, expected %u",
                    local.global_count, ERGO_GLOBAL_TENSOR_COUNT);
    }

    for (uint32_t layer = 0u; layer < ERGO_LAYER_COUNT; layer++) {
        if (layer_seen[layer] == 0u) {
            continue;
        }
        const uint8_t expected = ergo_layer_is_dense(layer)
                                     ? (uint8_t)ERGO_DENSE_LAYER_TENSOR_COUNT
                                     : (uint8_t)(ERGO_MOE_STATIC_TENSOR_COUNT +
                                                 ERGO_MOE_ROUTED_TENSOR_COUNT);
        if (layer_seen[layer] != expected) {
            return fail(error, error_size,
                        "layer %u has %u tensors, expected %u",
                        layer, (unsigned)layer_seen[layer], (unsigned)expected);
        }
        if (ergo_layer_is_dense(layer)) {
            local.dense_layers++;
        } else {
            local.moe_layers++;
        }
        if (ergo_layer_is_global(layer)) {
            local.global_nope_layers++;
        } else {
            local.local_swa_layers++;
        }
    }

    if (require_complete) {
        const struct {
            const char *what;
            size_t      got;
            size_t      want;
        } totals[] = {
            {"global",        local.global_count,       ERGO_GLOBAL_TENSOR_COUNT},
            {"layer static",  local.layer_static_count, ERGO_LAYER_STATIC_TENSOR_COUNT},
            {"expert stack",  local.expert_stack_count, ERGO_EXPERT_STACK_TENSOR_COUNT},
            {"dense layer",   local.dense_layers,       ERGO_DENSE_LAYER_COUNT},
            {"MoE layer",     local.moe_layers,         ERGO_MOE_LAYER_COUNT},
            {"local SWA",     local.local_swa_layers,   48u},
            {"global NoPE",   local.global_nope_layers, 16u},
        };
        for (size_t i = 0u; i < COUNT(totals); i++) {
            if (totals[i].got != totals[i].want) {
                return fail(error, error_size, "%s count %zu, expected %zu",
                            totals[i].what, totals[i].got, totals[i].want);
            }
        }
    }

    if (report != NULL) {
        *report = local;
    }
    return true;
}

bool ergo_architecture_validate(const k3_st_model        *model,
                                ergo_architecture_report *report,
                                char                     *error,
                                size_t                    error_size)
{
    return validate_internal(model, true, report, error, error_size);
}

bool ergo_architecture_validate_partial(const k3_st_model        *model,
                                        ergo_architecture_report *report,
                                        char                     *error,
                                        size_t                    error_size)
{
    return validate_internal(model, false, report, error, error_size);
}

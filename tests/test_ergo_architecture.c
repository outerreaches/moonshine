#include "ergo_architecture.h"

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

typedef struct {
    k3_st_tensor *items;
    size_t        count;
    size_t        capacity;
} tensor_list;

static size_t dtype_sz(k3_st_dtype dtype)
{
    switch (dtype) {
    case K3_ST_DTYPE_U8:
    case K3_ST_DTYPE_F8_E4M3: return 1u;
    case K3_ST_DTYPE_BF16:    return 2u;
    case K3_ST_DTYPE_F32:     return 4u;
    default:                  return 0u;
    }
}

static void list_add(tensor_list *list, const char *name, uint16_t shard,
                     k3_st_dtype dtype, uint8_t ndim,
                     uint64_t d0, uint64_t d1, uint64_t d2)
{
    if (list->count == list->capacity) {
        list->capacity = list->capacity ? list->capacity * 2u : 1500u;
        list->items = realloc(list->items, list->capacity * sizeof *list->items);
        if (list->items == NULL) {
            abort();
        }
    }
    k3_st_tensor *t = &list->items[list->count++];
    memset(t, 0, sizeof *t);
    t->name = strdup(name);
    t->shard = shard;
    t->dtype = dtype;
    t->ndim = ndim;
    t->shape[0] = d0;
    t->shape[1] = d1;
    t->shape[2] = d2;
    uint64_t bytes = dtype_sz(dtype);
    for (uint8_t i = 0u; i < ndim; i++) {
        bytes *= t->shape[i];
    }
    t->byte_length = bytes;
}

static int cmp_tensor_name(const void *a, const void *b)
{
    return strcmp(((const k3_st_tensor *)a)->name,
                  ((const k3_st_tensor *)b)->name);
}

static void list_free(tensor_list *list)
{
    for (size_t i = 0u; i < list->count; i++) {
        free(list->items[i].name);
    }
    free(list->items);
    memset(list, 0, sizeof *list);
}

static void build_valid_model(tensor_list *list, uint32_t max_layers)
{
    list_add(list, "norm.weight", 0u, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
    list_add(list, "output.weight", 0u, K3_ST_DTYPE_BF16, 2u, 262144u, 8192u, 0u);
    list_add(list, "tok_embeddings.weight", 0u, K3_ST_DTYPE_F32, 2u, 262144u, 8192u, 0u);

    for (uint32_t l = 0u; l < max_layers; l++) {
        char buf[128];
        const uint16_t shard = (uint16_t)(l + 1u);
        snprintf(buf, sizeof buf, "layers.%u.attention.k_norm.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 128u, 0u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.attention.q_norm.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 128u, 0u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.attention.wo.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_BF16, 2u, 8192u, 8192u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.attention.wqkv.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_BF16, 2u, 10240u, 8192u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.attention_norm.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.ffn_norm.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.post_attention_norm.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.post_attention_residual.scale", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.post_ffn_norm.weight", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
        snprintf(buf, sizeof buf, "layers.%u.post_ffn_residual.scale", l);
        list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
        if (l == 0u) {
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.up.weight", l);
            list_add(list, buf, shard, K3_ST_DTYPE_BF16, 2u, 32768u, 8192u, 0u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.down.weight", l);
            list_add(list, buf, shard, K3_ST_DTYPE_BF16, 2u, 8192u, 32768u, 0u);
        } else {
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.down_proj", l);
            list_add(list, buf, shard, K3_ST_DTYPE_U8, 3u, 256u, 8192u, 2048u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.down_proj_scale", l);
            list_add(list, buf, shard, K3_ST_DTYPE_U8, 3u, 256u, 8192u, 128u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.expert_output_norm.scale", l);
            list_add(list, buf, shard, K3_ST_DTYPE_F32, 2u, 256u, 8192u, 0u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.gate_kernel", l);
            list_add(list, buf, shard, K3_ST_DTYPE_BF16, 2u, 8192u, 256u, 0u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.router_bias", l);
            list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 256u, 0u, 0u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.shared_down_proj", l);
            list_add(list, buf, shard, K3_ST_DTYPE_BF16, 2u, 8192u, 8192u, 0u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.shared_expert_output_norm.scale", l);
            list_add(list, buf, shard, K3_ST_DTYPE_F32, 1u, 8192u, 0u, 0u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.shared_up_proj", l);
            list_add(list, buf, shard, K3_ST_DTYPE_BF16, 2u, 8192u, 8192u, 0u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.up_proj", l);
            list_add(list, buf, shard, K3_ST_DTYPE_U8, 3u, 256u, 4096u, 4096u);
            snprintf(buf, sizeof buf, "layers.%u.feed_forward.up_proj_scale", l);
            list_add(list, buf, shard, K3_ST_DTYPE_U8, 3u, 256u, 4096u, 256u);
        }
    }
    qsort(list->items, list->count, sizeof *list->items, cmp_tensor_name);
}

int main(void)
{
    /* Verify per-layer schedule invariants. */
    uint32_t global_n = 0u, local_n = 0u, dense_n = 0u, moe_n = 0u;
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        const bool is_glob = ((l + 1u) % 4u) == 0u;
        CHECK(ergo_layer_is_global(l) == is_glob, "global schedule mismatch");
        CHECK(ergo_layer_uses_rope(l) == !is_glob, "rope schedule mismatch");
        CHECK(ergo_layer_window(l) == (is_glob ? 0u : 512u), "window mismatch");
        CHECK(ergo_layer_is_dense(l) == (l == 0u), "dense mismatch");
        CHECK(ergo_layer_is_moe(l) == (l > 0u), "moe mismatch");
        if (is_glob) global_n++; else local_n++;
        if (ergo_layer_is_dense(l)) dense_n++; else moe_n++;
    }
    CHECK(global_n == 16u && local_n == 48u, "16 global / 48 local expected");
    CHECK(dense_n == 1u && moe_n == 63u, "1 dense / 63 moe expected");
    CHECK(!ergo_layer_is_global(64u) && !ergo_layer_uses_rope(64u) &&
              !ergo_layer_is_moe(64u) && ergo_layer_window(64u) == 0u,
          "out-of-range layer must be false/0");

    /* Positive complete model validation + exact byte sum check. */
    tensor_list full = {0};
    build_valid_model(&full, ERGO_LAYER_COUNT);
    CHECK(full.count == ERGO_TOTAL_TENSOR_COUNT, "1275 tensors built");
    uint64_t total_bytes = 0u;
    for (size_t i = 0u; i < full.count; i++) {
        total_bytes += full.items[i].byte_length;
    }
    CHECK(total_bytes == UINT64_C(625993710592),
          "synthetic exact payload sum must match official index metadata.total_size");

    k3_st_model model;
    memset(&model, 0, sizeof model);
    model.tensors = full.items;
    model.tensor_count = full.count;
    ergo_architecture_report report;
    char error[256];
    CHECK(ergo_architecture_validate(&model, &report, error, sizeof error),
          "complete synthetic model must validate");
    CHECK(report.global_count == 3u && report.dense_layers == 1u &&
              report.moe_layers == 63u && report.local_swa_layers == 48u &&
              report.global_nope_layers == 16u &&
              report.expert_stack_count == 252u,
          "complete report counts mismatch");

    /* Partial 4-layer validation (L0..L3, matching shards 1..5). */
    tensor_list partial = {0};
    build_valid_model(&partial, 4u);
    k3_st_model pmodel;
    memset(&pmodel, 0, sizeof pmodel);
    pmodel.tensors = partial.items;
    pmodel.tensor_count = partial.count;
    CHECK(!ergo_architecture_validate(&pmodel, &report, error, sizeof error),
          "full validator must reject partial model");
    CHECK(ergo_architecture_validate_partial(&pmodel, &report, error, sizeof error),
          "partial validator must accept complete L0..L3 subset");
    CHECK(report.dense_layers == 1u && report.moe_layers == 3u &&
              report.local_swa_layers == 3u && report.global_nope_layers == 1u,
          "partial report counts mismatch");

    /* Negative tests: inject one defect at a time. */
    /* 1. Wrong dtype on tok_embeddings */
    for (size_t i = 0u; i < full.count; i++) {
        if (strcmp(full.items[i].name, "tok_embeddings.weight") == 0) {
            full.items[i].dtype = K3_ST_DTYPE_BF16;
            CHECK(!ergo_architecture_validate(&model, NULL, error, sizeof error),
                  "wrong dtype must fail");
            full.items[i].dtype = K3_ST_DTYPE_F32;
            break;
        }
    }
    /* 2. Wrong byte_length despite matching shape */
    full.items[0].byte_length -= 4u;
    CHECK(!ergo_architecture_validate(&model, NULL, error, sizeof error),
          "wrong byte_length must fail");
    full.items[0].byte_length += 4u;

    /* 3. Wrong shape on gate_kernel (untransposed [256, 8192] instead of [8192, 256]) */
    for (size_t i = 0u; i < full.count; i++) {
        if (strcmp(full.items[i].name, "layers.1.feed_forward.gate_kernel") == 0) {
            full.items[i].shape[0] = 256u;
            full.items[i].shape[1] = 8192u;
            CHECK(!ergo_architecture_validate(&model, NULL, error, sizeof error),
                  "swapped gate_kernel shape must fail");
            full.items[i].shape[0] = 8192u;
            full.items[i].shape[1] = 256u;
            break;
        }
    }

    /* 4. Leading-zero layer index */
    k3_st_tensor bad;
    memset(&bad, 0, sizeof bad);
    bad.name = "layers.01.attention.wo.weight";
    bad.dtype = K3_ST_DTYPE_BF16;
    bad.ndim = 2u;
    bad.shape[0] = 8192u;
    bad.shape[1] = 8192u;
    bad.byte_length = 8192u * 8192u * 2u;
    CHECK(!ergo_architecture_validate_tensor(&bad),
          "leading zero layer index must fail");

    /* 5. MoE tensor on dense layer 0 */
    bad.name = "layers.0.feed_forward.router_bias";
    bad.dtype = K3_ST_DTYPE_F32;
    bad.ndim = 1u;
    bad.shape[0] = 256u;
    bad.shape[1] = 0u;
    bad.byte_length = 256u * 4u;
    CHECK(!ergo_architecture_validate_tensor(&bad),
          "MoE tensor on layer 0 must fail");

    /* 6. Dense tensor on MoE layer 1 */
    bad.name = "layers.1.feed_forward.up.weight";
    bad.dtype = K3_ST_DTYPE_BF16;
    bad.ndim = 2u;
    bad.shape[0] = 32768u;
    bad.shape[1] = 8192u;
    bad.byte_length = UINT64_C(32768) * 8192u * 2u;
    CHECK(!ergo_architecture_validate_tensor(&bad),
          "dense tensor on MoE layer must fail");

    /* 7. Missing one global tensor from partial model */
    pmodel.tensor_count = partial.count - 1u;
    CHECK(!ergo_architecture_validate_partial(&pmodel, NULL, error, sizeof error),
          "incomplete global set in partial model must fail");

    /* 8. Missing one layer tensor from partial model */
    pmodel.tensors = partial.items + 1u;
    pmodel.tensor_count = partial.count - 1u;
    CHECK(!ergo_architecture_validate_partial(&pmodel, NULL, error, sizeof error),
          "incomplete layer in partial model must fail");

    list_free(&partial);
    list_free(&full);

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_architecture: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_architecture: OK (1275 tensors, 625993710592 B exact)\n");
    return 0;
}

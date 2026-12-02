#include "ergo_manifest.h"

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

static char *build_synthetic_index(bool bad_shard_name, bool wrong_total)
{
    size_t cap = 1 << 20;
    char *buf = malloc(cap);
    size_t used = 0u;
    used += (size_t)snprintf(buf + used, cap - used,
                             "{\"metadata\":{\"total_size\":%llu},\"weight_map\":{",
                             (unsigned long long)(wrong_total
                                                      ? ERGO_INDEX_TOTAL_BYTES - 1u
                                                      : ERGO_INDEX_TOTAL_BYTES));
    const char *s1 = bad_shard_name ? "../evil.safetensors"
                                    : "model-00001-of-00065.safetensors";
    used += (size_t)snprintf(buf + used, cap - used,
                             "\"norm.weight\":\"%s\","
                             "\"output.weight\":\"model-00001-of-00065.safetensors\","
                             "\"tok_embeddings.weight\":\"model-00001-of-00065.safetensors\"",
                             s1);

    static const char *const common[] = {
        "attention.k_norm.weight", "attention.q_norm.weight",
        "attention.wo.weight", "attention.wqkv.weight",
        "attention_norm.weight", "ffn_norm.weight",
        "post_attention_norm.weight", "post_attention_residual.scale",
        "post_ffn_norm.weight", "post_ffn_residual.scale",
    };
    static const char *const dense[] = {
        "feed_forward.down.weight", "feed_forward.up.weight",
    };
    static const char *const moe[] = {
        "feed_forward.down_proj", "feed_forward.down_proj_scale",
        "feed_forward.expert_output_norm.scale", "feed_forward.gate_kernel",
        "feed_forward.router_bias", "feed_forward.shared_down_proj",
        "feed_forward.shared_expert_output_norm.scale",
        "feed_forward.shared_up_proj", "feed_forward.up_proj",
        "feed_forward.up_proj_scale",
    };

    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        char sname[64];
        snprintf(sname, sizeof sname, "model-%05u-of-00065.safetensors", l + 2u);
        for (size_t i = 0u; i < sizeof common / sizeof *common; i++) {
            used += (size_t)snprintf(buf + used, cap - used,
                                     ",\"layers.%u.%s\":\"%s\"",
                                     l, common[i], sname);
        }
        if (l == 0u) {
            for (size_t i = 0u; i < sizeof dense / sizeof *dense; i++) {
                used += (size_t)snprintf(buf + used, cap - used,
                                         ",\"layers.%u.%s\":\"%s\"",
                                         l, dense[i], sname);
            }
        } else {
            for (size_t i = 0u; i < sizeof moe / sizeof *moe; i++) {
                used += (size_t)snprintf(buf + used, cap - used,
                                         ",\"layers.%u.%s\":\"%s\"",
                                         l, moe[i], sname);
            }
        }
    }
    used += (size_t)snprintf(buf + used, cap - used, "}}");
    return buf;
}

int main(void)
{
    char error[256];

    /* Positive parse. */
    char *good = build_synthetic_index(false, false);
    ergo_manifest m;
    CHECK(ergo_manifest_parse(&m, good, strlen(good), error, sizeof error),
          "valid synthetic index must parse");
    CHECK(m.shard_count == ERGO_SHARD_COUNT &&
              m.entry_count == ERGO_INDEX_TENSOR_COUNT &&
              m.total_size == ERGO_INDEX_TOTAL_BYTES,
          "parsed manifest counts mismatch");
    CHECK(ergo_manifest_shard_of(&m, "tok_embeddings.weight") == 0,
          "tok_embeddings must map to shard 0");
    CHECK(ergo_manifest_shard_of(&m, "layers.0.feed_forward.up.weight") == 1,
          "layer 0 must map to shard 1");
    CHECK(ergo_manifest_shard_of(&m, "layers.63.feed_forward.down_proj") == 64,
          "layer 63 must map to shard 64");
    CHECK(ergo_manifest_shard_of(&m, "nonexistent") == -1,
          "unknown tensor must return -1");
    ergo_manifest_free(&m);
    free(good);

    /* Negative: path traversal in shard name. */
    char *bad_path = build_synthetic_index(true, false);
    CHECK(!ergo_manifest_parse(&m, bad_path, strlen(bad_path), error, sizeof error),
          "path-traversal shard name must be rejected");
    free(bad_path);

    /* Negative: wrong total_size. */
    char *bad_total = build_synthetic_index(false, true);
    CHECK(!ergo_manifest_parse(&m, bad_total, strlen(bad_total), error, sizeof error),
          "wrong total_size must be rejected");
    free(bad_total);

    /* Negative: empty / malformed JSON. */
    CHECK(!ergo_manifest_parse(&m, "{}", 2u, error, sizeof error),
          "empty object must fail");

    /* Expert span arithmetic check on synthetic stacked tensors. */
    k3_st_tensor tensors[4];
    memset(tensors, 0, sizeof tensors);
    tensors[0].name = "layers.1.feed_forward.down_proj";
    tensors[0].shard = 2u; tensors[0].dtype = K3_ST_DTYPE_U8; tensors[0].ndim = 3u;
    tensors[0].shape[0] = 256u; tensors[0].shape[1] = 8192u; tensors[0].shape[2] = 2048u;
    tensors[0].physical_offset = 1000u;
    tensors[0].byte_length = 256u * ERGO_EXPERT_DOWN_PACKED_BYTES;

    tensors[1].name = "layers.1.feed_forward.down_proj_scale";
    tensors[1].shard = 2u; tensors[1].dtype = K3_ST_DTYPE_U8; tensors[1].ndim = 3u;
    tensors[1].shape[0] = 256u; tensors[1].shape[1] = 8192u; tensors[1].shape[2] = 128u;
    tensors[1].physical_offset = 5000000000ULL;
    tensors[1].byte_length = 256u * ERGO_EXPERT_DOWN_SCALE_BYTES;

    tensors[2].name = "layers.1.feed_forward.up_proj";
    tensors[2].shard = 2u; tensors[2].dtype = K3_ST_DTYPE_U8; tensors[2].ndim = 3u;
    tensors[2].shape[0] = 256u; tensors[2].shape[1] = 4096u; tensors[2].shape[2] = 4096u;
    tensors[2].physical_offset = 6000000000ULL;
    tensors[2].byte_length = 256u * ERGO_EXPERT_UP_PACKED_BYTES;

    tensors[3].name = "layers.1.feed_forward.up_proj_scale";
    tensors[3].shard = 2u; tensors[3].dtype = K3_ST_DTYPE_U8; tensors[3].ndim = 3u;
    tensors[3].shape[0] = 256u; tensors[3].shape[1] = 4096u; tensors[3].shape[2] = 256u;
    tensors[3].physical_offset = 11000000000ULL;
    tensors[3].byte_length = 256u * ERGO_EXPERT_UP_SCALE_BYTES;

    /* k3_st_find binary searches sorted tensors: already lexicographic! */
    k3_st_model fake;
    memset(&fake, 0, sizeof fake);
    fake.tensors = tensors;
    fake.tensor_count = 4u;

    ergo_expert_spans sp;
    CHECK(ergo_resolve_expert_spans(&fake, 1u, 17u, &sp, error, sizeof error),
          "resolve layer 1 expert 17 must pass");
    CHECK(sp.shard == 2u &&
              sp.down_packed_offset == 1000u + 17u * ERGO_EXPERT_DOWN_PACKED_BYTES &&
              sp.down_scale_offset == 5000000000ULL + 17u * ERGO_EXPERT_DOWN_SCALE_BYTES &&
              sp.up_packed_offset == 6000000000ULL + 17u * ERGO_EXPERT_UP_PACKED_BYTES &&
              sp.up_scale_offset == 11000000000ULL + 17u * ERGO_EXPERT_UP_SCALE_BYTES &&
              sp.up_packed_bytes + sp.up_scale_bytes + sp.down_packed_bytes +
                  sp.down_scale_bytes == ERGO_EXPERT_TOTAL_BYTES,
          "expert span offsets/sizes mismatch");
    CHECK(!ergo_resolve_expert_spans(&fake, 0u, 0u, &sp, error, sizeof error),
          "dense layer 0 must fail expert span resolve");
    CHECK(!ergo_resolve_expert_spans(&fake, 1u, 256u, &sp, error, sizeof error),
          "expert 256 out of range must fail");

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_manifest: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_manifest: OK\n");
    return 0;
}

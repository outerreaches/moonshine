#include "ergo_config.h"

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

static const char *VALID_CONFIG =
    "{\n"
    "  \"architectures\": [\"ErgoForCausalLM\"],\n"
    "  \"bos_token_id\": 2,\n"
    "  \"eos_token_id\": 1,\n"
    "  \"first_dense_intermediate_size\": 32768,\n"
    "  \"global_attention_every_n_layers\": 4,\n"
    "  \"global_attention_scale\": null,\n"
    "  \"head_dim\": 128,\n"
    "  \"hidden_size\": 8192,\n"
    "  \"intermediate_size\": 4096,\n"
    "  \"local_attention_window\": 512,\n"
    "  \"max_position_embeddings\": 1048576,\n"
    "  \"model_flavor\": \"55b\",\n"
    "  \"model_type\": \"ergo\",\n"
    "  \"moe_expert_output_rms_norm\": true,\n"
    "  \"moe_intermediate_size\": 4096,\n"
    "  \"moe_latent_size\": 0,\n"
    "  \"moe_load_balance_strategy\": \"deepseek\",\n"
    "  \"moe_routed_scaling_factor\": 2.8284271247461903,\n"
    "  \"moe_routing_method\": \"sigmoid_topk\",\n"
    "  \"num_attention_heads\": 64,\n"
    "  \"num_dense_blocks\": 1,\n"
    "  \"num_experts\": 256,\n"
    "  \"num_experts_per_tok\": 8,\n"
    "  \"num_hidden_layers\": 64,\n"
    "  \"num_key_value_heads\": 8,\n"
    "  \"pad_token_id\": 0,\n"
    "  \"quantization_config\": {\"quant_method\": \"mxfp4\"},\n"
    "  \"rms_norm_eps\": 1e-12,\n"
    "  \"rope_theta\": 1000000.0,\n"
    "  \"shared_intermediate_size\": 8192,\n"
    "  \"source_tp_size\": 1,\n"
    "  \"tie_word_embeddings\": false,\n"
    "  \"torch_dtype\": \"bfloat16\",\n"
    "  \"vocab_size\": 262144\n"
    "}\n";

static const char *VALID_GEN =
    "{\n"
    "  \"bos_token_id\": 2,\n"
    "  \"eos_token_id\": [1, 248],\n"
    "  \"max_new_tokens\": 131072,\n"
    "  \"pad_token_id\": 0,\n"
    "  \"temperature\": 1.0,\n"
    "  \"top_p\": 0.99\n"
    "}\n";

static void expect_reject_replaced(const char *needle, const char *replacement,
                                   const char *label)
{
    const char *hit = strstr(VALID_CONFIG, needle);
    CHECK(hit != NULL, label);
    if (hit == NULL) {
        return;
    }
    const size_t prefix = (size_t)(hit - VALID_CONFIG);
    const size_t nlen = strlen(needle);
    const size_t rlen = strlen(replacement);
    const size_t slen = strlen(VALID_CONFIG);
    char *mut = malloc(slen - nlen + rlen + 1u);
    memcpy(mut, VALID_CONFIG, prefix);
    memcpy(mut + prefix, replacement, rlen);
    memcpy(mut + prefix + rlen, hit + nlen, slen - prefix - nlen + 1u);

    char error[256];
    const bool ok = ergo_config_validate(mut, strlen(mut), error, sizeof error);
    CHECK(!ok, label);
    free(mut);
}

int main(void)
{
    char error[256];
    CHECK(ergo_config_validate(VALID_CONFIG, strlen(VALID_CONFIG),
                               error, sizeof error),
          "valid config must pass");
    CHECK(ergo_generation_config_validate(VALID_GEN, strlen(VALID_GEN),
                                          error, sizeof error),
          "valid generation_config must pass");

    /* Single-defect negative tests across every critical contract switch. */
    expect_reject_replaced("\"ErgoForCausalLM\"", "\"LlamaForCausalLM\"",
                           "wrong architecture");
    expect_reject_replaced("\"model_type\": \"ergo\"", "\"model_type\": \"other\"",
                           "wrong model_type");
    expect_reject_replaced("\"num_hidden_layers\": 64", "\"num_hidden_layers\": 63",
                           "wrong num_hidden_layers");
    expect_reject_replaced("\"num_dense_blocks\": 1", "\"num_dense_blocks\": 2",
                           "wrong num_dense_blocks");
    expect_reject_replaced("\"local_attention_window\": 512",
                           "\"local_attention_window\": 256",
                           "wrong local_attention_window");
    expect_reject_replaced("\"global_attention_every_n_layers\": 4",
                           "\"global_attention_every_n_layers\": 8",
                           "wrong global_attention_every_n_layers");
    expect_reject_replaced("\"global_attention_scale\": null",
                           "\"global_attention_scale\": 1.5",
                           "non-null global_attention_scale");
    expect_reject_replaced("\"global_attention_scale\": null,", "",
                           "missing global_attention_scale");
    expect_reject_replaced("\"moe_expert_output_rms_norm\": true",
                           "\"moe_expert_output_rms_norm\": false",
                           "disabled moe_expert_output_rms_norm");
    expect_reject_replaced("\"moe_routing_method\": \"sigmoid_topk\"",
                           "\"moe_routing_method\": \"softmax_topk\"",
                           "wrong routing method");
    expect_reject_replaced("\"quant_method\": \"mxfp4\"",
                           "\"quant_method\": \"mxfp8\"",
                           "wrong quant_method (mxfp8)");
    expect_reject_replaced("\"rms_norm_eps\": 1e-12", "\"rms_norm_eps\": 1e-6",
                           "wrong rms_norm_eps");
    expect_reject_replaced("\"tie_word_embeddings\": false",
                           "\"tie_word_embeddings\": true",
                           "tied embeddings must fail");
    expect_reject_replaced("\"moe_routed_scaling_factor\": 2.8284271247461903",
                           "\"moe_routed_scaling_factor\": 2.5",
                           "wrong routed_scaling_factor");

    /* Generation config negative test. */
    const char *bad_gen = "{\"bos_token_id\":2,\"eos_token_id\":[1,2],\"max_new_tokens\":131072,\"pad_token_id\":0}";
    CHECK(!ergo_generation_config_validate(bad_gen, strlen(bad_gen),
                                           error, sizeof error),
          "wrong eos_token_id array must fail");

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_config: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_config: OK\n");
    return 0;
}

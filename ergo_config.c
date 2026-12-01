#include "ergo_config.h"

#include "ergo_architecture.h"
#include "k3_json.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef struct {
    const k3_json_document *document;
    char                   *error;
    size_t                  error_size;
} context;

static int32_t resolve(const context *ctx, const char *path)
{
    int32_t token = ctx->document->root;
    char key[64];
    while (token >= 0 && *path != '\0') {
        const char *dot = strchr(path, '.');
        const size_t length = dot != NULL ? (size_t)(dot - path) : strlen(path);
        if (length == 0u || length >= sizeof key) {
            return -1;
        }
        memcpy(key, path, length);
        key[length] = '\0';
        if (ctx->document->tokens[token].type != K3_JSON_OBJECT) {
            return -1;
        }
        token = k3_json_object_get(ctx->document, token, key);
        path += length + (dot != NULL ? 1u : 0u);
    }
    return token;
}

static bool expect_u64(const context *ctx, const char *path, uint64_t want)
{
    uint64_t got = 0u;
    const int32_t token = resolve(ctx, path);
    if (token < 0 || !k3_json_u64(ctx->document, token, &got)) {
        return fail(ctx->error, ctx->error_size,
                    "config %s is missing or not an integer", path);
    }
    if (got != want) {
        return fail(ctx->error, ctx->error_size,
                    "config %s is %llu, expected %llu", path,
                    (unsigned long long)got, (unsigned long long)want);
    }
    return true;
}

static bool expect_number(const context *ctx, const char *path, double want)
{
    const int32_t token = resolve(ctx, path);
    if (token < 0 || ctx->document->tokens[token].type != K3_JSON_NUMBER) {
        return fail(ctx->error, ctx->error_size,
                    "config %s is missing or not a number", path);
    }
    const k3_json_token *number = &ctx->document->tokens[token];
    char text[64];
    const size_t length = number->end - number->start;
    if (length == 0u || length >= sizeof text) {
        return fail(ctx->error, ctx->error_size,
                    "config %s has an unreadable number", path);
    }
    memcpy(text, ctx->document->source + number->start, length);
    text[length] = '\0';
    char *end = NULL;
    const double got = strtod(text, &end);
    if (end == text || *end != '\0' || !isfinite(got) || got != want) {
        return fail(ctx->error, ctx->error_size,
                    "config %s is %s, expected %.17g", path, text, want);
    }
    return true;
}

static bool expect_bool(const context *ctx, const char *path, bool want)
{
    bool got = false;
    const int32_t token = resolve(ctx, path);
    if (token < 0 || !k3_json_bool(ctx->document, token, &got)) {
        return fail(ctx->error, ctx->error_size,
                    "config %s is missing or not a boolean", path);
    }
    if (got != want) {
        return fail(ctx->error, ctx->error_size, "config %s is %s, expected %s",
                    path, got ? "true" : "false", want ? "true" : "false");
    }
    return true;
}

static bool expect_null(const context *ctx, const char *path)
{
    const int32_t token = resolve(ctx, path);
    if (token < 0 || ctx->document->tokens[token].type != K3_JSON_NULL) {
        return fail(ctx->error, ctx->error_size,
                    "config %s must be present and null", path);
    }
    return true;
}

static bool expect_string(const context *ctx, const char *path,
                          const char *want)
{
    const int32_t token = resolve(ctx, path);
    if (token < 0 || ctx->document->tokens[token].type != K3_JSON_STRING) {
        return fail(ctx->error, ctx->error_size,
                    "config %s is missing or not a string", path);
    }
    if (!k3_json_string_equal(ctx->document, token, want)) {
        return fail(ctx->error, ctx->error_size,
                    "config %s does not match expected \"%s\"", path, want);
    }
    return true;
}

static bool expect_singleton_string_array(const context *ctx, const char *path,
                                          const char *want)
{
    const int32_t token = resolve(ctx, path);
    if (token < 0 || ctx->document->tokens[token].type != K3_JSON_ARRAY ||
        ctx->document->tokens[token].size != 1u) {
        return fail(ctx->error, ctx->error_size,
                    "config %s must be a 1-element string array", path);
    }
    const int32_t elem = k3_json_array_get(ctx->document, token, 0u);
    if (elem < 0 || ctx->document->tokens[elem].type != K3_JSON_STRING ||
        !k3_json_string_equal(ctx->document, elem, want)) {
        return fail(ctx->error, ctx->error_size,
                    "config %s[0] does not match \"%s\"", path, want);
    }
    return true;
}

bool ergo_config_validate(const char *config_json, size_t config_size,
                          char *error, size_t error_size)
{
    if (config_json == NULL) {
        return fail(error, error_size, "invalid config arguments");
    }
    k3_json_document document;
    memset(&document, 0, sizeof document);
    if (!k3_json_parse(&document, config_json, config_size, error, error_size)) {
        return false;
    }
    const context ctx = {&document, error, error_size};
    bool ok = document.root >= 0 &&
              document.tokens[document.root].type == K3_JSON_OBJECT;
    if (!ok) {
        fail(error, error_size, "config is not a JSON object");
    }

    ok = ok &&
         expect_singleton_string_array(&ctx, "architectures", "ErgoForCausalLM") &&
         expect_string(&ctx, "model_type", "ergo") &&
         expect_string(&ctx, "model_flavor", "55b") &&
         expect_string(&ctx, "torch_dtype", "bfloat16") &&
         expect_u64(&ctx, "bos_token_id", ERGO_BOS_TOKEN_ID) &&
         expect_u64(&ctx, "eos_token_id", ERGO_EOS_TOKEN_ID) &&
         expect_u64(&ctx, "pad_token_id", ERGO_PAD_TOKEN_ID) &&
         expect_u64(&ctx, "vocab_size", ERGO_VOCAB_SIZE) &&
         expect_u64(&ctx, "hidden_size", ERGO_HIDDEN_SIZE) &&
         expect_u64(&ctx, "num_hidden_layers", ERGO_LAYER_COUNT) &&
         expect_u64(&ctx, "num_dense_blocks", ERGO_DENSE_LAYER_COUNT) &&
         expect_u64(&ctx, "first_dense_intermediate_size",
                    ERGO_DENSE_INTERMEDIATE_SIZE) &&
         expect_u64(&ctx, "intermediate_size", ERGO_MOE_INTERMEDIATE_SIZE) &&
         expect_u64(&ctx, "moe_intermediate_size", ERGO_MOE_INTERMEDIATE_SIZE) &&
         expect_u64(&ctx, "shared_intermediate_size",
                    ERGO_SHARED_INTERMEDIATE_SIZE) &&
         expect_u64(&ctx, "num_attention_heads", ERGO_ATTENTION_HEADS) &&
         expect_u64(&ctx, "num_key_value_heads", ERGO_KV_HEADS) &&
         expect_u64(&ctx, "head_dim", ERGO_HEAD_DIM) &&
         expect_u64(&ctx, "global_attention_every_n_layers",
                    ERGO_GLOBAL_EVERY_N) &&
         expect_u64(&ctx, "local_attention_window", ERGO_LOCAL_WINDOW) &&
         expect_null(&ctx, "global_attention_scale") &&
         expect_u64(&ctx, "max_position_embeddings",
                    ERGO_MAX_POSITION_EMBEDDINGS) &&
         expect_u64(&ctx, "num_experts", ERGO_ROUTED_EXPERTS_PER_LAYER) &&
         expect_u64(&ctx, "num_experts_per_tok", ERGO_EXPERTS_PER_TOKEN) &&
         expect_u64(&ctx, "moe_latent_size", 0u) &&
         expect_bool(&ctx, "moe_expert_output_rms_norm", true) &&
         expect_string(&ctx, "moe_load_balance_strategy", "deepseek") &&
         expect_string(&ctx, "moe_routing_method", "sigmoid_topk") &&
         expect_number(&ctx, "moe_routed_scaling_factor",
                       ERGO_ROUTED_SCALING_FACTOR) &&
         expect_number(&ctx, "rms_norm_eps", ERGO_RMS_NORM_EPS) &&
         expect_number(&ctx, "rope_theta", ERGO_ROPE_THETA) &&
         expect_u64(&ctx, "source_tp_size", 1u) &&
         expect_bool(&ctx, "tie_word_embeddings", false) &&
         expect_string(&ctx, "quantization_config.quant_method", "mxfp4");

    k3_json_document_free(&document);
    return ok;
}

bool ergo_generation_config_validate(const char *gen_json, size_t gen_size,
                                     char *error, size_t error_size)
{
    if (gen_json == NULL) {
        return fail(error, error_size, "invalid generation_config arguments");
    }
    k3_json_document document;
    memset(&document, 0, sizeof document);
    if (!k3_json_parse(&document, gen_json, gen_size, error, error_size)) {
        return false;
    }
    const context ctx = {&document, error, error_size};
    bool ok = document.root >= 0 &&
              document.tokens[document.root].type == K3_JSON_OBJECT;
    if (!ok) {
        fail(error, error_size, "generation_config is not a JSON object");
    }

    ok = ok &&
         expect_u64(&ctx, "bos_token_id", ERGO_BOS_TOKEN_ID) &&
         expect_u64(&ctx, "pad_token_id", ERGO_PAD_TOKEN_ID) &&
         expect_u64(&ctx, "max_new_tokens", ERGO_MAX_NEW_TOKENS);

    if (ok) {
        const int32_t eos = resolve(&ctx, "eos_token_id");
        uint64_t e0 = 0u, e1 = 0u;
        if (eos < 0 || document.tokens[eos].type != K3_JSON_ARRAY ||
            document.tokens[eos].size != 2u ||
            !k3_json_u64(&document, k3_json_array_get(&document, eos, 0u), &e0) ||
            !k3_json_u64(&document, k3_json_array_get(&document, eos, 1u), &e1) ||
            e0 != ERGO_EOS_TOKEN_ID || e1 != ERGO_TURN_EOS_TOKEN_ID) {
            ok = fail(error, error_size,
                      "generation_config eos_token_id must be [%u, %u]",
                      ERGO_EOS_TOKEN_ID, ERGO_TURN_EOS_TOKEN_ID);
        }
    }

    k3_json_document_free(&document);
    return ok;
}

static bool read_small_file(const char *root, const char *filename,
                            char **data, size_t *size,
                            char *error, size_t error_size)
{
    *data = NULL;
    *size = 0u;
    if (root == NULL || filename == NULL) {
        return fail(error, error_size, "invalid config file arguments");
    }
    char path[4096];
    if ((size_t)snprintf(path, sizeof path, "%s/%s", root, filename) >=
        sizeof path) {
        return fail(error, error_size, "checkpoint path is too long");
    }
    FILE *handle = fopen(path, "rb");
    if (handle == NULL) {
        return fail(error, error_size, "cannot open %s", path);
    }
    enum { limit = 1 << 20 };
    char *buffer = malloc((size_t)limit + 1u);
    if (buffer == NULL) {
        fclose(handle);
        return fail(error, error_size, "out of memory reading %s", path);
    }
    const size_t n = fread(buffer, 1u, (size_t)limit + 1u, handle);
    const bool ok = !ferror(handle) && n <= (size_t)limit;
    fclose(handle);
    if (!ok) {
        free(buffer);
        return fail(error, error_size, "cannot read %s", path);
    }
    buffer[n] = '\0';
    *data = buffer;
    *size = n;
    return true;
}

bool ergo_config_validate_file(const char *root, char *error, size_t error_size)
{
    char *buffer = NULL;
    size_t size = 0u;
    if (!read_small_file(root, ERGO_CONFIG_FILE_NAME, &buffer, &size,
                         error, error_size)) {
        return false;
    }
    const bool ok = ergo_config_validate(buffer, size, error, error_size);
    free(buffer);
    return ok;
}

bool ergo_generation_config_validate_file(const char *root,
                                          char *error, size_t error_size)
{
    char *buffer = NULL;
    size_t size = 0u;
    if (!read_small_file(root, ERGO_GENERATION_CONFIG_FILE_NAME, &buffer, &size,
                         error, error_size)) {
        return false;
    }
    const bool ok = ergo_generation_config_validate(buffer, size, error,
                                                    error_size);
    free(buffer);
    return ok;
}

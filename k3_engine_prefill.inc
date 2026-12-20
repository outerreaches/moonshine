/*
 * Layer-major K3 prefill implementation.
 *
 * This file is included at the end of k3_engine.cu so it can share the
 * engine's private state and locked model constants without exposing them as
 * a second ABI. Keep k3_engine_forward_token independent as the decode
 * regression path.
 */

static const uint64_t K3_ENGINE_KDA_DEQUANT_WORKSPACE_BYTES =
    (uint64_t)K3_ENGINE_KDA_INNER *
    K3_ENGINE_HIDDEN * sizeof(uint16_t);

typedef struct {
    void *allocation;
    uint64_t allocation_bytes;
    bool owns_allocation;
    void *hidden[2];
    void *scratch[K3_ENGINE_SCRATCH_COUNT];
    void *moe_scratch[K3_ENGINE_MOE_SCRATCH_COUNT];
    void *mla_scratch[K3_ENGINE_MLA_SCRATCH_COUNT];
    void *dsa_query;
    void *dsa_raw_keys;
    void *dsa_head_weights;
    void *attn_res_blocks;
    void *auxiliary_workspace;

    uint32_t *route_ids_host;
    uint32_t *route_ids_device;
    float *route_weights_host;
    float *route_weights_device;

    uint32_t *expert_tokens_host;
    uint32_t *expert_tokens_device;
    uint32_t *expert_outputs_host;
    uint32_t *expert_outputs_device;

    uint32_t token_count;
} k3_prefill_workspace;

typedef struct {
    k3_engine_expert_layout layout;
    uint16_t expert;
} k3_prefill_expert_layout;

static bool prefill_finish_default_subphase(
        double *accumulator,
        struct timespec start,
        uint32_t layer,
        const char *label,
        char *error,
        size_t error_size) {
    const hipError_t status = hipStreamSynchronize(NULL);
    if (status != hipSuccess) {
        engine_error(
            error, error_size,
            "layer-%u K3 prefill %s sync failed: %s",
            layer, label, hipGetErrorString(status));
        return false;
    }
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    *accumulator += elapsed_seconds(start, end);
    return true;
}

static void prefill_add_host_subphase(
        double *accumulator,
        struct timespec start) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    *accumulator += elapsed_seconds(start, end);
}

static uint64_t prefill_monotonic_nanoseconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) +
        (uint64_t)now.tv_nsec;
}

static bool prefill_diagnostic_event_elapsed(
        k3_engine *engine,
        uint32_t start,
        uint32_t end,
        double *milliseconds,
        char *error,
        size_t error_size) {
    float measured = 0.0f;
    const hipError_t status = hipEventElapsedTime(
        &measured, engine->prefill_event[start],
        engine->prefill_event[end]);
    if (status != hipSuccess) {
        engine_error(
            error, error_size,
            "K3 prefill diagnostic event timing failed: %s",
            hipGetErrorString(status));
        return false;
    }
    *milliseconds = measured;
    return true;
}

static void *prefill_slice(void *base,
                           uint32_t row,
                           uint64_t elements_per_row) {
    return (uint8_t *)base +
        (uint64_t)row * elements_per_row * sizeof(uint16_t);
}

static const void *prefill_const_slice(
        const void *base,
        uint32_t row,
        uint64_t elements_per_row) {
    return (const uint8_t *)base +
        (uint64_t)row * elements_per_row * sizeof(uint16_t);
}

static void *prefill_take(uint8_t **cursor,
                          uint64_t *remaining,
                          uint64_t bytes) {
    if (bytes > *remaining) return NULL;
    void *result = *cursor;
    *cursor += bytes;
    *remaining -= bytes;
    return result;
}

static void prefill_workspace_destroy(
        k3_prefill_workspace *workspace) {
    if (!workspace) return;
    free(workspace->expert_outputs_host);
    free(workspace->expert_tokens_host);
    free(workspace->route_weights_host);
    free(workspace->route_ids_host);
    if (workspace->allocation &&
        workspace->owns_allocation) {
        (void)hipFree(workspace->allocation);
    }
    memset(workspace, 0, sizeof(*workspace));
}

static bool prefill_workspace_create(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        const k3_prefill_plan *plan,
        k3_prefill_cache_lease lease,
        char *error,
        size_t error_size) {
    memset(workspace, 0, sizeof(*workspace));
    workspace->token_count = plan->chunk_tokens;

    workspace->allocation_bytes =
        plan->batch_workspace_bytes;
    hipError_t status = hipSuccess;
    if (lease != K3_PREFILL_CACHE_RETAIN) {
        if (!engine || !engine->cache ||
            plan->borrowed_cache_bytes <
                workspace->allocation_bytes) {
            engine_error(
                error, error_size,
                "K3 prefill cache lease is too small");
            return false;
        }
        workspace->allocation = engine->cache +
            (lease == K3_PREFILL_CACHE_BORROW_WARM_WORKSPACE ?
                plan->retained_cache_bytes : 0u);
        workspace->owns_allocation = false;
    } else {
        uint64_t available = 0u;
        uint64_t cma_free = 0u;
        if (!host_memory_bytes(&available, &cma_free) ||
            plan->new_device_bytes >
                UINT64_MAX - cma_free -
                K3_ENGINE_HOST_GUARD_BYTES ||
            available <
                plan->new_device_bytes + cma_free +
                K3_ENGINE_HOST_GUARD_BYTES) {
            engine_error(
                error, error_size,
                "K3 prefill workspace rejected: "
                "MemAvailable %.3f GiB, workspace %.3f GiB, "
                "CMA reserve %.3f GiB, guard %.3f GiB",
                (double)available / 1073741824.0,
                (double)plan->new_device_bytes /
                    1073741824.0,
                (double)cma_free / 1073741824.0,
                (double)K3_ENGINE_HOST_GUARD_BYTES /
                    1073741824.0);
            return false;
        }
        status = hipMalloc(
            &workspace->allocation,
            workspace->allocation_bytes);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "K3 prefill device workspace failed: %s",
                         hipGetErrorString(status));
            return false;
        }
        workspace->owns_allocation = true;
    }
    uint8_t *cursor = (uint8_t *)workspace->allocation;
    uint64_t remaining = workspace->allocation_bytes;
    const uint32_t tokens = workspace->token_count;
    const uint64_t hidden_bytes =
        (uint64_t)tokens * K3_ENGINE_HIDDEN *
        sizeof(uint16_t);
    const uint64_t inner_bytes =
        (uint64_t)tokens * K3_ENGINE_KDA_INNER *
        sizeof(uint16_t);
    const uint64_t dense_bytes =
        (uint64_t)tokens * K3_ENGINE_DENSE_INTERMEDIATE *
        sizeof(uint16_t);
    const uint64_t scratch_sizes[K3_ENGINE_SCRATCH_COUNT] = {
        hidden_bytes, hidden_bytes, hidden_bytes,
        hidden_bytes, hidden_bytes,
        inner_bytes, inner_bytes, inner_bytes,
        inner_bytes, inner_bytes, inner_bytes,
        inner_bytes, inner_bytes, inner_bytes, inner_bytes,
        (uint64_t)tokens * K3_ENGINE_KDA_HEAD_DIM *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_HEADS *
            sizeof(uint16_t),
        dense_bytes, dense_bytes, dense_bytes,
    };
    for (uint32_t index = 0u;
         index < K3_ENGINE_SCRATCH_COUNT; index++) {
        workspace->scratch[index] = prefill_take(
            &cursor, &remaining, scratch_sizes[index]);
    }
    for (uint32_t index = 0u; index < 2u; index++) {
        workspace->hidden[index] = prefill_take(
            &cursor, &remaining, hidden_bytes);
    }
    workspace->attn_res_blocks = prefill_take(
        &cursor, &remaining,
        (uint64_t)tokens * 8u * K3_ENGINE_HIDDEN *
            sizeof(uint16_t));

    const uint64_t moe_sizes[K3_ENGINE_MOE_SCRATCH_COUNT] = {
        (uint64_t)tokens * K3_ENGINE_EXPERTS *
            sizeof(float),
        (uint64_t)tokens * K3_ENGINE_LATENT *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_EXPERT_HIDDEN *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_EXPERT_HIDDEN *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_EXPERT_HIDDEN *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_TOP_K *
            K3_ENGINE_LATENT * sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_LATENT *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_LATENT *
            sizeof(uint16_t),
        hidden_bytes,
        (uint64_t)tokens * K3_ENGINE_SHARED_HIDDEN *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_SHARED_HIDDEN *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_SHARED_HIDDEN *
            sizeof(uint16_t),
        hidden_bytes,
    };
    for (uint32_t index = 0u;
         index < K3_ENGINE_MOE_SCRATCH_COUNT; index++) {
        workspace->moe_scratch[index] = prefill_take(
            &cursor, &remaining, moe_sizes[index]);
    }

    const uint64_t mla_sizes[K3_ENGINE_MLA_SCRATCH_COUNT] = {
        (uint64_t)tokens * K3_ENGINE_MLA_Q_LORA *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_MLA_Q_LORA *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_MLA_Q *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_MLA_CACHE_DIM *
            sizeof(uint16_t),
        (uint64_t)tokens * K3_ENGINE_HEADS *
            K3_ENGINE_MLA_CACHE_DIM * sizeof(uint16_t),
        inner_bytes, inner_bytes, inner_bytes,
    };
    for (uint32_t index = 0u;
         index < K3_ENGINE_MLA_SCRATCH_COUNT; index++) {
        workspace->mla_scratch[index] = prefill_take(
            &cursor, &remaining, mla_sizes[index]);
    }
    workspace->dsa_query = prefill_take(
        &cursor, &remaining,
        (uint64_t)tokens * engine->model_profile.dsa.index_num_heads *
            engine->model_profile.dsa.index_head_dim * sizeof(uint16_t));
    workspace->dsa_raw_keys = prefill_take(
        &cursor, &remaining,
        (uint64_t)tokens * engine->model_profile.dsa.index_head_dim *
            sizeof(uint16_t));
    workspace->dsa_head_weights = prefill_take(
        &cursor, &remaining,
        (uint64_t)tokens * engine->model_profile.dsa.index_num_heads *
            sizeof(uint16_t));
    const uint64_t route_count =
        (uint64_t)tokens * K3_ENGINE_TOP_K;
    workspace->route_ids_device =
        (uint32_t *)prefill_take(
            &cursor, &remaining,
            route_count * sizeof(uint32_t));
    workspace->route_weights_device =
        (float *)prefill_take(
            &cursor, &remaining,
            route_count * sizeof(float));
    workspace->expert_tokens_device =
        (uint32_t *)prefill_take(
            &cursor, &remaining,
            (uint64_t)tokens * sizeof(uint32_t));
    workspace->expert_outputs_device =
        (uint32_t *)prefill_take(
            &cursor, &remaining,
            (uint64_t)tokens * sizeof(uint32_t));
    workspace->auxiliary_workspace = prefill_take(
        &cursor, &remaining,
        plan->auxiliary_workspace_bytes);
    if (remaining != 0u) {
        engine_error(
            error, error_size,
            "K3 prefill workspace ledger mismatch: "
            "%llu unassigned bytes",
            (unsigned long long)remaining);
        prefill_workspace_destroy(workspace);
        return false;
    }

    workspace->route_ids_host = (uint32_t *)malloc(
        (size_t)route_count * sizeof(uint32_t));
    workspace->route_weights_host = (float *)malloc(
        (size_t)route_count * sizeof(float));
    workspace->expert_tokens_host = (uint32_t *)malloc(
        (size_t)tokens * sizeof(uint32_t));
    workspace->expert_outputs_host = (uint32_t *)malloc(
        (size_t)tokens * sizeof(uint32_t));
    if (!workspace->route_ids_host ||
        !workspace->route_weights_host ||
        !workspace->expert_tokens_host ||
        !workspace->expert_outputs_host) {
        engine_error(error, error_size,
                     "K3 prefill host scheduler workspace failed");
        prefill_workspace_destroy(workspace);
        return false;
    }
    return true;
}

static bool prefill_kda_projection(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        const k3_static_weight *weight,
        void *output,
        const void *input,
        k3_prefill_projection_backend backend,
        k3_engine_prefill_stats *stats,
        uint32_t layer,
        char *error,
        size_t error_size) {
    if (backend == K3_PREFILL_PROJECTION_DEFAULT) {
        return k3_static_weight_gemm_bf16(
            weight, output, input,
            workspace->token_count, NULL);
    }
    if (backend !=
            K3_PREFILL_PROJECTION_KDA_DEQUANT_BLAS_EXPERIMENT ||
        !weight || !weight->tensor ||
        weight->kind != K3_STATIC_WEIGHT_Q8_128 ||
        weight->tensor->ndim != 2u ||
        weight->tensor->shape[0] > UINT32_MAX ||
        weight->tensor->shape[1] > UINT32_MAX ||
        !workspace->auxiliary_workspace) {
        engine_error(
            error, error_size,
            "layer-%u KDA dequant/BLAS projection is not eligible",
            layer);
        return false;
    }
    const uint32_t rows =
        (uint32_t)weight->tensor->shape[0];
    const uint32_t columns =
        (uint32_t)weight->tensor->shape[1];
    const uint64_t weight_bytes =
        (uint64_t)rows * columns * sizeof(uint16_t);
    if (weight_bytes >
        K3_ENGINE_KDA_DEQUANT_WORKSPACE_BYTES) {
        engine_error(
            error, error_size,
            "layer-%u KDA dequant/BLAS weight exceeds scratch",
            layer);
        return false;
    }

    struct timespec start;
    if (stats) clock_gettime(CLOCK_MONOTONIC, &start);
    if (!k3_rocm_q8_128_dequantize_bf16(
            workspace->auxiliary_workspace,
            weight->data, weight->scales,
            rows, columns, NULL)) {
        engine_error(
            error, error_size,
            "layer-%u KDA weight dequantization failed",
            layer);
        return false;
    }
    if (stats && !prefill_finish_default_subphase(
            &stats->kda_dequantize_seconds,
            start, layer, "KDA weight dequantization",
            error, error_size)) {
        return false;
    }

    if (stats) clock_gettime(CLOCK_MONOTONIC, &start);
    if (!k3_rocm_blas_bf16_gemm_bf16(
            engine->blas, output,
            workspace->auxiliary_workspace, input,
            workspace->token_count,
            rows, columns, NULL)) {
        engine_error(
            error, error_size,
            "layer-%u KDA hipBLAS projection failed",
            layer);
        return false;
    }
    return !stats || prefill_finish_default_subphase(
        &stats->kda_blas_seconds,
        start, layer, "KDA hipBLAS projection",
        error, error_size);
}

static bool prefill_kda_attention(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint32_t layer,
        uint32_t position,
        const void *normalized,
        void *attention,
        k3_prefill_projection_backend backend,
        k3_engine_prefill_stats *stats,
        char *error,
        size_t error_size) {
    (void)position;
#define PREFILL_KDA_WEIGHT(variable, suffix)                                \
    const k3_static_weight *variable = required_layer_weight(               \
        engine, layer, suffix, error, error_size);                           \
    if (!variable) return false
    PREFILL_KDA_WEIGHT(q_proj, "self_attn.q_proj.weight");
    PREFILL_KDA_WEIGHT(k_proj, "self_attn.k_proj.weight");
    PREFILL_KDA_WEIGHT(v_proj, "self_attn.v_proj.weight");
    PREFILL_KDA_WEIGHT(q_conv, "self_attn.q_conv1d.weight");
    PREFILL_KDA_WEIGHT(k_conv, "self_attn.k_conv1d.weight");
    PREFILL_KDA_WEIGHT(v_conv, "self_attn.v_conv1d.weight");
    PREFILL_KDA_WEIGHT(f_a, "self_attn.f_a_proj.weight");
    PREFILL_KDA_WEIGHT(f_b, "self_attn.f_b_proj.weight");
    PREFILL_KDA_WEIGHT(b_proj, "self_attn.b_proj.weight");
    PREFILL_KDA_WEIGHT(a_log, "self_attn.A_log");
    PREFILL_KDA_WEIGHT(dt_bias, "self_attn.dt_bias");
    PREFILL_KDA_WEIGHT(g_proj, "self_attn.g_proj.weight");
    PREFILL_KDA_WEIGHT(o_norm, "self_attn.o_norm.weight");
    PREFILL_KDA_WEIGHT(o_proj, "self_attn.o_proj.weight");
#undef PREFILL_KDA_WEIGHT
    const uint32_t tokens = workspace->token_count;
    const uint32_t kda_index = layer - layer / 4u;
    const uint64_t conv_vector_bytes =
        (uint64_t)K3_ENGINE_KDA_INNER * 4u *
        sizeof(uint16_t);
    const uint64_t conv_layer_bytes =
        3u * conv_vector_bytes;
    const uint64_t state_layer_bytes =
        (uint64_t)K3_ENGINE_HEADS *
        K3_ENGINE_KDA_HEAD_DIM *
        K3_ENGINE_KDA_HEAD_DIM * sizeof(float);
    uint8_t *conv = (uint8_t *)engine->kda_conv +
        (uint64_t)kda_index * conv_layer_bytes;
    uint8_t *state = (uint8_t *)engine->kda_state +
        (uint64_t)kda_index * state_layer_bytes;

    struct timespec subphase_start;
    if (stats) {
        clock_gettime(CLOCK_MONOTONIC, &subphase_start);
    }
    if (!prefill_kda_projection(
            engine, workspace, q_proj,
            workspace->scratch[S_Q_PROJECTION],
            normalized, backend, stats, layer,
            error, error_size) ||
        !prefill_kda_projection(
            engine, workspace, k_proj,
            workspace->scratch[S_K_PROJECTION],
            normalized, backend, stats, layer,
            error, error_size) ||
        !prefill_kda_projection(
            engine, workspace, v_proj,
            workspace->scratch[S_V_PROJECTION],
            normalized, backend, stats, layer,
            error, error_size) ||
        !prefill_kda_projection(
            engine, workspace, f_a,
            workspace->scratch[S_F_A],
            normalized, backend, stats, layer,
            error, error_size) ||
        !prefill_kda_projection(
            engine, workspace, f_b,
            workspace->scratch[S_RAW_GATE],
            workspace->scratch[S_F_A],
            backend, stats, layer, error, error_size) ||
        !prefill_kda_projection(
            engine, workspace, b_proj,
            workspace->scratch[S_RAW_BETA],
            normalized, backend, stats, layer,
            error, error_size) ||
        !prefill_kda_projection(
            engine, workspace, g_proj,
            workspace->scratch[S_OUTPUT_GATE],
            normalized, backend, stats, layer,
            error, error_size)) {
        engine_error(error, error_size,
                     "layer-%u KDA batch projection failed",
                     layer);
        return false;
    }
    if (stats && !prefill_finish_default_subphase(
            &stats->kda_projection_seconds,
            subphase_start, layer, "KDA projection",
            error, error_size)) {
        return false;
    }

    if (stats) {
        clock_gettime(CLOCK_MONOTONIC, &subphase_start);
    }
    if (!k3_rocm_short_conv4_silu_sequence_bf16_f32_weight(
            workspace->scratch[S_Q], conv,
            workspace->scratch[S_Q_PROJECTION],
            q_conv->data, tokens, K3_ENGINE_KDA_INNER,
            NULL) ||
        !k3_rocm_short_conv4_silu_sequence_bf16_f32_weight(
            workspace->scratch[S_K],
            conv + conv_vector_bytes,
            workspace->scratch[S_K_PROJECTION],
            k_conv->data, tokens, K3_ENGINE_KDA_INNER,
            NULL) ||
        !k3_rocm_short_conv4_silu_sequence_bf16_f32_weight(
            workspace->scratch[S_V],
            conv + 2u * conv_vector_bytes,
            workspace->scratch[S_V_PROJECTION],
            v_conv->data, tokens, K3_ENGINE_KDA_INNER,
            NULL)) {
        engine_error(
            error, error_size,
            "layer-%u KDA convolution scan failed",
            layer);
        return false;
    }
    if (stats && !prefill_finish_default_subphase(
            &stats->kda_convolution_seconds,
            subphase_start, layer, "KDA convolution",
            error, error_size)) {
        return false;
    }

    if (stats) {
        clock_gettime(CLOCK_MONOTONIC, &subphase_start);
    }
    if (!k3_rocm_kda_recurrent_sequence_bf16_f32_state(
            workspace->scratch[S_KDA],
            state,
            workspace->scratch[S_Q],
            workspace->scratch[S_K],
            workspace->scratch[S_V],
            workspace->scratch[S_RAW_GATE],
            workspace->scratch[S_RAW_BETA],
            a_log->data, dt_bias->data,
            tokens, K3_ENGINE_HEADS, K3_ENGINE_KDA_HEAD_DIM,
            -5.0f, NULL)) {
        engine_error(
            error, error_size,
            "layer-%u KDA causal sequence scan failed",
            layer);
        return false;
    }
    if (stats && !prefill_finish_default_subphase(
            &stats->kda_recurrent_seconds,
            subphase_start, layer, "KDA recurrent scan",
            error, error_size)) {
        return false;
    }

    if (stats) {
        clock_gettime(CLOCK_MONOTONIC, &subphase_start);
    }
    if (!k3_rocm_rms_norm_sigmoid_gate_bf16_f32_weight(
            workspace->scratch[S_GATED],
            workspace->scratch[S_KDA],
            workspace->scratch[S_OUTPUT_GATE],
            o_norm->data, tokens * K3_ENGINE_HEADS,
            K3_ENGINE_KDA_HEAD_DIM, 1e-5f, NULL)) {
        engine_error(error, error_size,
                     "layer-%u KDA batch gate/norm failed", layer);
        return false;
    }
    if (stats && !prefill_finish_default_subphase(
            &stats->kda_gate_norm_seconds,
            subphase_start, layer, "KDA gate/norm",
            error, error_size)) {
        return false;
    }

    if (stats) {
        clock_gettime(CLOCK_MONOTONIC, &subphase_start);
    }
    if (!prefill_kda_projection(
            engine, workspace, o_proj, attention,
            workspace->scratch[S_GATED],
            backend, stats, layer, error, error_size)) {
        engine_error(error, error_size,
                     "layer-%u KDA output projection failed", layer);
        return false;
    }
    if (stats && !prefill_finish_default_subphase(
            &stats->kda_output_projection_seconds,
            subphase_start, layer, "KDA output projection",
            error, error_size)) {
        return false;
    }
    return true;
}

static bool prefill_mla_attention(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint32_t layer,
        uint32_t position,
        const void *normalized,
        void *attention,
        char *error,
        size_t error_size) {
#define PREFILL_MLA_WEIGHT(variable, suffix)                                \
    const k3_static_weight *variable = required_layer_weight(               \
        engine, layer, suffix, error, error_size);                           \
    if (!variable) return false
    PREFILL_MLA_WEIGHT(q_a, "self_attn.q_a_proj.weight");
    PREFILL_MLA_WEIGHT(q_a_norm, "self_attn.q_a_layernorm.weight");
    PREFILL_MLA_WEIGHT(q_b, "self_attn.q_b_proj.weight");
    PREFILL_MLA_WEIGHT(kv_a, "self_attn.kv_a_proj_with_mqa.weight");
    PREFILL_MLA_WEIGHT(kv_a_norm, "self_attn.kv_a_layernorm.weight");
    PREFILL_MLA_WEIGHT(kv_b, "self_attn.kv_b_proj.weight");
    PREFILL_MLA_WEIGHT(gate, "self_attn.g_proj.weight");
    PREFILL_MLA_WEIGHT(o_proj, "self_attn.o_proj.weight");
    PREFILL_MLA_WEIGHT(index_q, "self_attn.indexer.wq_b.weight");
    PREFILL_MLA_WEIGHT(index_key, "self_attn.indexer.wk.weight");
    PREFILL_MLA_WEIGHT(index_weights, "self_attn.indexer.weights_proj.weight");
    PREFILL_MLA_WEIGHT(index_norm, "self_attn.indexer.k_norm.weight");
    PREFILL_MLA_WEIGHT(index_bias, "self_attn.indexer.k_norm.bias");
#undef PREFILL_MLA_WEIGHT
    const uint32_t tokens = workspace->token_count;
    const uint32_t mla_index =
        layer == 92u ? 23u : layer / 4u;
    uint64_t mla_offset = 0u;
    uint64_t index_offset = 0u;
    if (tokens == 0u || tokens > engine->context ||
        position > engine->context - tokens ||
        !k31_dsa_cache_offsets(
            &engine->dsa_memory, mla_index, position + tokens - 1u,
            &mla_offset, &index_offset)) {
        engine_error(error, error_size,
                     "layer-%u DSA prefill cache addressing failed", layer);
        return false;
    }
    uint8_t *cache = (uint8_t *)engine->mla_cache +
        (uint64_t)mla_index * engine->dsa_memory.mla_layer_bytes;
    uint8_t *index_cache = (uint8_t *)engine->index_key_cache +
        (uint64_t)mla_index * engine->dsa_memory.index_layer_bytes;
    uint16_t *index_rows = (uint16_t *)index_cache +
        (uint64_t)position * engine->model_profile.dsa.index_head_dim;
    uint8_t *packed_key =
        engine->mla_packed_keys +
        (uint64_t)mla_index *
            K3_ENGINE_MLA_PACKED_ELEMENTS *
            sizeof(uint16_t);
    uint8_t *attention_workspace = (uint8_t *)engine->workspace;
    void *index_scores = attention_workspace;
    void *selected_ids = attention_workspace +
        (uint64_t)engine->context * sizeof(float);
    void *scores = (uint8_t *)selected_ids +
        (uint64_t)engine->model_profile.dsa.index_topk * sizeof(uint32_t);
    void *probabilities = (uint8_t *)scores +
        (uint64_t)K3_ENGINE_HEADS *
            engine->model_profile.dsa.index_topk * sizeof(float);
    void *latent = (uint8_t *)probabilities +
        (uint64_t)K3_ENGINE_HEADS *
            engine->model_profile.dsa.index_topk * sizeof(uint16_t);
    void *gathered = (uint8_t *)latent +
        (uint64_t)K3_ENGINE_HEADS * K3_ENGINE_MLA_LATENT * sizeof(uint16_t);
    void *index_dots = (uint8_t *)gathered +
        (uint64_t)engine->model_profile.dsa.index_topk *
            K3_ENGINE_MLA_CACHE_DIM * sizeof(uint16_t);
    const bool needs_topk =
        position + tokens > engine->model_profile.dsa.index_topk;

#define PREFILL_DSA_STEP(label, expression)                                 \
    do {                                                                    \
        if (!(expression)) {                                                \
            const hipError_t step_status = hipStreamSynchronize(NULL);       \
            engine_error(error, error_size,                                 \
                         "layer-%u DSA %s projection failed: %s",           \
                         layer, label, hipGetErrorString(step_status));       \
            return false;                                                   \
        }                                                                   \
    } while (0)
    PREFILL_DSA_STEP("q_a", k3_static_weight_gemm_bf16(
        q_a, workspace->mla_scratch[A_MLA_Q_A], normalized, tokens, NULL));
    PREFILL_DSA_STEP("q_a_norm", k3_rocm_rms_norm_bf16(
        workspace->mla_scratch[A_MLA_Q_A_NORM],
        workspace->mla_scratch[A_MLA_Q_A], q_a_norm->data, tokens,
        K3_ENGINE_MLA_Q_LORA, 1e-5f, NULL));
    PREFILL_DSA_STEP("q_b", k3_static_weight_gemm_bf16(
        q_b, workspace->mla_scratch[A_MLA_Q],
        workspace->mla_scratch[A_MLA_Q_A_NORM], tokens, NULL));
    PREFILL_DSA_STEP("kv_a", k3_static_weight_gemm_bf16(
        kv_a, workspace->mla_scratch[A_MLA_KV], normalized, tokens, NULL));
    if (needs_topk) {
        PREFILL_DSA_STEP("index_q", k3_static_weight_gemm_bf16(
            index_q, workspace->dsa_query,
            workspace->mla_scratch[A_MLA_Q_A_NORM], tokens, NULL));
    }
    PREFILL_DSA_STEP("index_key", k3_static_weight_gemm_bf16(
        index_key, workspace->dsa_raw_keys, normalized, tokens, NULL));
    if (needs_topk) {
        PREFILL_DSA_STEP("index_weights", k3_static_weight_gemm_bf16(
            index_weights, workspace->dsa_head_weights,
            normalized, tokens, NULL));
    }
    PREFILL_DSA_STEP("index_layernorm", k31_dsa_layer_norm_bf16(
        index_rows, workspace->dsa_raw_keys, index_norm->data,
        index_bias->data, tokens, engine->model_profile.dsa.index_head_dim,
        1e-5f, NULL));
    PREFILL_DSA_STEP("gate", k3_static_weight_gemm_bf16(
        gate, workspace->mla_scratch[A_MLA_GATE], normalized, tokens, NULL));
    PREFILL_DSA_STEP("cache_write", k3_rocm_mla_cache_write_batch_bf16(
        (uint16_t *)cache + (uint64_t)position * K3_ENGINE_MLA_CACHE_DIM,
        workspace->mla_scratch[A_MLA_KV], kv_a_norm->data,
        tokens, 1e-5f, NULL));
    PREFILL_DSA_STEP("absorb_q", k3_rocm_mla_absorb_q_batch_bf16(
        workspace->mla_scratch[A_MLA_ABSORBED_Q],
        workspace->mla_scratch[A_MLA_Q],
        packed_key, K3_ENGINE_HEADS, tokens, NULL));
#undef PREFILL_DSA_STEP
    /*
     * A_MLA_Q (tokens * 96 * 192 BF16) is dead once absorb_q completes, so
     * reuse it as a zero-allocation multi-token buffer for [batch, 96, 512]
     * attention latents and launch decompress_v in weight-reusing batches.
     */
    uint32_t decompress_batch_cap =
        (uint32_t)(((uint64_t)tokens * K3_ENGINE_MLA_Q_HEAD) /
                   K3_ENGINE_MLA_LATENT);
    if (decompress_batch_cap > 512u) decompress_batch_cap = 512u;
    if (decompress_batch_cap == 0u) {
        for (uint32_t token = 0u; token < tokens; token++) {
            const uint32_t visible_tokens = position + token + 1u;
            const uint32_t selected_count =
                visible_tokens < engine->model_profile.dsa.index_topk ?
                    visible_tokens : engine->model_profile.dsa.index_topk;
            const bool token_needs_topk =
                visible_tokens > engine->model_profile.dsa.index_topk;
#define PREFILL_DSA_CAUSAL_STEP(label, expression)                          \
    do {                                                                    \
        if (!(expression)) {                                                \
            const hipError_t step_status = hipStreamSynchronize(NULL);       \
            engine_error(error, error_size,                                 \
                         "layer-%u DSA %s failed at token %u: %s",          \
                         layer, label, token, hipGetErrorString(step_status)); \
            return false;                                                   \
        }                                                                   \
    } while (0)
            if (token_needs_topk) {
                PREFILL_DSA_CAUSAL_STEP("index_scores", launch_dsa_index_scores(
                    engine, index_scores, index_dots,
                    prefill_const_slice(
                        workspace->dsa_query, token,
                        (uint64_t)engine->model_profile.dsa.index_num_heads *
                            engine->model_profile.dsa.index_head_dim),
                    index_cache,
                    prefill_const_slice(
                        workspace->dsa_head_weights, token,
                        engine->model_profile.dsa.index_num_heads),
                    visible_tokens));
                PREFILL_DSA_CAUSAL_STEP("topk", k31_dsa_topk_f32(
                    selected_ids, index_scores, visible_tokens,
                    engine->model_profile.dsa.index_topk,
                    engine->dsa_topk_workspace,
                    engine->dsa_topk_workspace_bytes, NULL));
            }
            PREFILL_DSA_CAUSAL_STEP("attention", launch_dsa_value_attention(
                engine, latent, scores, probabilities, gathered,
                prefill_const_slice(
                    workspace->mla_scratch[A_MLA_ABSORBED_Q], token,
                    (uint64_t)K3_ENGINE_HEADS * K3_ENGINE_MLA_CACHE_DIM),
                cache, token_needs_topk ? selected_ids : NULL, selected_count));
            PREFILL_DSA_CAUSAL_STEP("decompress_v", k3_rocm_mla_decompress_v_bf16(
                prefill_slice(
                    workspace->mla_scratch[A_MLA_VALUE], token,
                    K3_ENGINE_KDA_INNER),
                latent, kv_b->data, K3_ENGINE_HEADS, NULL));
#undef PREFILL_DSA_CAUSAL_STEP
        }
    } else {
        void *latent_batch = workspace->mla_scratch[A_MLA_Q];
        const uint64_t temp_bytes =
            (uint64_t)tokens * K3_ENGINE_TOP_K *
            K3_ENGINE_LATENT * sizeof(uint16_t);
        const char *dsa_batch_env = getenv("MOONSHINE_DSA_BATCH");
        const bool dsa_batch_enabled =
            (!dsa_batch_env || strcmp(dsa_batch_env, "0") != 0);
        const uint32_t index_heads = engine->model_profile.dsa.index_num_heads;
        const uint32_t index_dim = engine->model_profile.dsa.index_head_dim;
        const uint32_t index_topk = engine->model_profile.dsa.index_topk;
        auto align256_u64 = [](uint64_t v) -> uint64_t {
            return (v + 255u) & ~UINT64_C(255);
        };
        uint32_t batch_start = 0u;
        while (batch_start < tokens) {
            uint32_t batch_len =
                (tokens - batch_start > decompress_batch_cap) ?
                    decompress_batch_cap : (tokens - batch_start);
            const uint32_t first_visible = position + batch_start + 1u;
            /*
             * Fast batched causal sparse path for contiguous prefix queries
             * below K31_DSA_DENSE_MIN_ROWS (where selected_ids is NULL).
             * Reuses dead M_EXPERT_OUTPUTS (zeroed after attention) for
             * batched score/probability scratch with zero extra allocation.
             */
            const uint32_t sparse_limit =
                (K31_DSA_DENSE_MIN_ROWS < index_topk) ?
                    K31_DSA_DENSE_MIN_ROWS : index_topk;
            if (first_visible < sparse_limit) {
                uint32_t avail_sparse = sparse_limit - first_visible;
                if (avail_sparse > batch_len) avail_sparse = batch_len;
                const uint32_t max_vis = first_visible + avail_sparse - 1u;
                const uint64_t per_q_scores =
                    (uint64_t)K3_ENGINE_HEADS * max_vis * sizeof(float);
                const uint64_t per_q_probs =
                    (uint64_t)K3_ENGINE_HEADS * max_vis * sizeof(uint16_t);
                const uint64_t per_q_total =
                    align256_u64(per_q_scores) + align256_u64(per_q_probs);
                uint32_t fit_q = (per_q_total > 0u) ?
                    (uint32_t)(temp_bytes / per_q_total) : 0u;
                if (fit_q > avail_sparse) fit_q = avail_sparse;
                if (fit_q >= 2u) {
                    const uint32_t eff_max_vis = first_visible + fit_q - 1u;
                    const uint64_t score_bytes =
                        align256_u64((uint64_t)fit_q * K3_ENGINE_HEADS *
                                     eff_max_vis * sizeof(float));
                    uint8_t *scratch_base =
                        (uint8_t *)workspace->moe_scratch[M_EXPERT_OUTPUTS];
                    void *scores_batch = scratch_base;
                    void *probs_batch = scratch_base + score_bytes;
                    if (!k31_dsa_causal_sparse_attention_batch_bf16(
                            latent_batch, scores_batch, probs_batch,
                            prefill_const_slice(
                                workspace->mla_scratch[A_MLA_ABSORBED_Q],
                                batch_start,
                                (uint64_t)K3_ENGINE_HEADS *
                                    K3_ENGINE_MLA_CACHE_DIM),
                            cache, first_visible, fit_q,
                            K3_ENGINE_HEADS, K3_ENGINE_MLA_CACHE_DIM,
                            K3_ENGINE_MLA_LATENT,
                            0.07216878364870322f, NULL) ||
                        !k3_rocm_mla_decompress_v_batch_bf16(
                            prefill_slice(
                                workspace->mla_scratch[A_MLA_VALUE],
                                batch_start, K3_ENGINE_KDA_INNER),
                            latent_batch, kv_b->data,
                            K3_ENGINE_HEADS, fit_q, NULL)) {
                        const hipError_t step_status = hipStreamSynchronize(NULL);
                        engine_error(
                            error, error_size,
                            "layer-%u DSA batched causal sparse attention "
                            "failed at %u: %s",
                            layer, batch_start,
                            hipGetErrorString(step_status));
                        return false;
                    }
                    batch_start += fit_q;
                    continue;
                }
            }
            /*
             * Case 2 (768 <= visible <= index_topk): strictly bit-exact hybrid
             * dense causal MLA batch (strided-batched Q@K^T + causal batch
             * compact softmax + exact-K V-GEMMs) reusing dead M_EXPERT_OUTPUTS.
             */
            if (dsa_batch_enabled && first_visible >= sparse_limit &&
                first_visible <= index_topk) {
                uint32_t avail_hybrid = index_topk - first_visible + 1u;
                if (avail_hybrid > batch_len) avail_hybrid = batch_len;
                if (avail_hybrid > 64u) avail_hybrid = 64u;
                uint32_t fit_q = avail_hybrid;
                uint64_t score_bytes = 0u;
                while (fit_q >= 2u) {
                    const uint32_t eff_max_vis = first_visible + fit_q - 1u;
                    score_bytes = align256_u64(
                        (uint64_t)fit_q * K3_ENGINE_HEADS *
                        eff_max_vis * sizeof(float));
                    const uint64_t prob_bytes = align256_u64(
                        (uint64_t)fit_q * K3_ENGINE_HEADS *
                        eff_max_vis * sizeof(uint16_t));
                    if (score_bytes + prob_bytes <= temp_bytes) break;
                    fit_q /= 2u;
                }
                if (fit_q >= 2u) {
                    uint8_t *scratch_base =
                        (uint8_t *)workspace->moe_scratch[M_EXPERT_OUTPUTS];
                    void *scores_batch = scratch_base;
                    void *probs_batch = scratch_base + score_bytes;
                    if (!k3_rocm_blas_mla_attention_hybrid_batch_bf16(
                            engine->blas, latent_batch,
                            scores_batch, probs_batch,
                            prefill_const_slice(
                                workspace->mla_scratch[A_MLA_ABSORBED_Q],
                                batch_start,
                                (uint64_t)K3_ENGINE_HEADS *
                                    K3_ENGINE_MLA_CACHE_DIM),
                            cache, K3_ENGINE_HEADS, first_visible, fit_q, NULL) ||
                        !k3_rocm_mla_decompress_v_batch_bf16(
                            prefill_slice(
                                workspace->mla_scratch[A_MLA_VALUE],
                                batch_start, K3_ENGINE_KDA_INNER),
                            latent_batch, kv_b->data,
                            K3_ENGINE_HEADS, fit_q, NULL)) {
                        const hipError_t step_status = hipStreamSynchronize(NULL);
                        engine_error(
                            error, error_size,
                            "layer-%u DSA hybrid causal batch attention "
                            "failed at %u: %s",
                            layer, batch_start,
                            hipGetErrorString(step_status));
                        return false;
                    }
                    batch_start += fit_q;
                    continue;
                }
            }
            /*
             * Case 3 (visible > index_topk): batched indexer GEMM + Wave32
             * causal reduce + segmented radix top-k + single flat gather +
             * constant-K (2048) strided-batched MLA attention, reusing dead
             * M_EXPERT_OUTPUTS across Phase 1 (indexer+topk) and Phase 2
             * (gather+attention) with zero extra VRAM allocation.
             */
            if (dsa_batch_enabled && first_visible > index_topk) {
                uint32_t fit_q = batch_len > 64u ? 64u : batch_len;
                uint64_t sel_bytes = 0u;
                uint64_t idx_scores_bytes = 0u;
                uint64_t gathered_bytes = 0u;
                uint64_t scores_bytes = 0u;
                size_t topk_ws_bytes = 0u;
                bool fits = false;
                while (fit_q >= 2u) {
                    const uint32_t eff_max_vis = first_visible + fit_q - 1u;
                    sel_bytes = align256_u64(
                        (uint64_t)fit_q * index_topk * sizeof(uint32_t));
                    idx_scores_bytes = align256_u64(
                        (uint64_t)fit_q * eff_max_vis * sizeof(float));
                    const uint64_t idx_dots_bytes = align256_u64(
                        (uint64_t)fit_q * index_heads *
                        eff_max_vis * sizeof(float));
                    gathered_bytes = align256_u64(
                        (uint64_t)fit_q * index_topk *
                        K3_ENGINE_MLA_CACHE_DIM * sizeof(uint16_t));
                    scores_bytes = align256_u64(
                        (uint64_t)fit_q * K3_ENGINE_HEADS *
                        index_topk * sizeof(float));
                    const uint64_t probs_bytes = align256_u64(
                        (uint64_t)fit_q * K3_ENGINE_HEADS *
                        index_topk * sizeof(uint16_t));
                    const uint64_t p2_total =
                        sel_bytes + gathered_bytes + scores_bytes + probs_bytes;
                    if (p2_total <= temp_bytes &&
                        sel_bytes + idx_scores_bytes + idx_dots_bytes <= temp_bytes &&
                        k31_dsa_topk_batch_workspace_bytes(
                            fit_q, eff_max_vis, NULL, &topk_ws_bytes)) {
                        const uint64_t topk_aligned = align256_u64((uint64_t)topk_ws_bytes);
                        const uint64_t p1_union =
                            idx_dots_bytes > topk_aligned ? idx_dots_bytes : topk_aligned;
                        if (sel_bytes + idx_scores_bytes + p1_union <= temp_bytes) {
                            fits = true;
                            break;
                        }
                    }
                    fit_q /= 2u;
                }
                if (fits && fit_q >= 2u) {
                    const uint32_t eff_max_vis = first_visible + fit_q - 1u;
                    uint8_t *scratch_base =
                        (uint8_t *)workspace->moe_scratch[M_EXPERT_OUTPUTS];
                    void *sel_ids_batch = scratch_base;
                    void *idx_scores_batch = scratch_base + sel_bytes;
                    void *idx_dots_batch =
                        scratch_base + sel_bytes + idx_scores_bytes;
                    void *topk_ws_batch = idx_dots_batch;
                    void *gathered_batch = scratch_base + sel_bytes;
                    void *scores_batch =
                        scratch_base + sel_bytes + gathered_bytes;
                    void *probs_batch =
                        scratch_base + sel_bytes + gathered_bytes + scores_bytes;
                    if (!k3_rocm_blas_bf16_gemm_f32_strided_batched(
                            engine->blas, idx_dots_batch, index_cache,
                            prefill_const_slice(
                                workspace->dsa_query, batch_start,
                                (uint64_t)index_heads * index_dim),
                            fit_q, index_heads, eff_max_vis, index_dim, NULL) ||
                        !k31_dsa_index_reduce_batch_f32(
                            idx_scores_batch, idx_dots_batch,
                            prefill_const_slice(
                                workspace->dsa_head_weights, batch_start,
                                index_heads),
                            NULL, NULL, first_visible, fit_q, eff_max_vis,
                            index_heads, index_dim, NULL) ||
                        !k31_dsa_topk_batch_f32(
                            sel_ids_batch, idx_scores_batch,
                            first_visible, fit_q, eff_max_vis, index_topk,
                            topk_ws_batch, topk_ws_bytes, NULL) ||
                        !k3_rocm_gather_rows_bf16(
                            gathered_batch, cache, sel_ids_batch,
                            fit_q * index_topk, K3_ENGINE_MLA_CACHE_DIM, NULL) ||
                        !k3_rocm_blas_mla_attention_gathered_batch_bf16(
                            engine->blas, latent_batch,
                            scores_batch, probs_batch,
                            prefill_const_slice(
                                workspace->mla_scratch[A_MLA_ABSORBED_Q],
                                batch_start,
                                (uint64_t)K3_ENGINE_HEADS *
                                    K3_ENGINE_MLA_CACHE_DIM),
                            gathered_batch, K3_ENGINE_HEADS, index_topk,
                            fit_q, NULL) ||
                        !k3_rocm_mla_decompress_v_batch_bf16(
                            prefill_slice(
                                workspace->mla_scratch[A_MLA_VALUE],
                                batch_start, K3_ENGINE_KDA_INNER),
                            latent_batch, kv_b->data,
                            K3_ENGINE_HEADS, fit_q, NULL)) {
                        const hipError_t step_status = hipStreamSynchronize(NULL);
                        engine_error(
                            error, error_size,
                            "layer-%u DSA batched topk+gathered attention "
                            "failed at %u: %s",
                            layer, batch_start,
                            hipGetErrorString(step_status));
                        return false;
                    }
                    batch_start += fit_q;
                    continue;
                }
            }
            for (uint32_t bt = 0u; bt < batch_len; bt++) {
                const uint32_t token = batch_start + bt;
                const uint32_t visible_tokens = position + token + 1u;
                const uint32_t selected_count =
                    visible_tokens < engine->model_profile.dsa.index_topk ?
                        visible_tokens : engine->model_profile.dsa.index_topk;
                const bool token_needs_topk =
                    visible_tokens > engine->model_profile.dsa.index_topk;
#define PREFILL_DSA_CAUSAL_STEP(label, expression)                          \
    do {                                                                    \
        if (!(expression)) {                                                \
            const hipError_t step_status = hipStreamSynchronize(NULL);       \
            engine_error(error, error_size,                                 \
                         "layer-%u DSA %s failed at token %u: %s",          \
                         layer, label, token, hipGetErrorString(step_status)); \
            return false;                                                   \
        }                                                                   \
    } while (0)
                if (token_needs_topk) {
                    PREFILL_DSA_CAUSAL_STEP("index_scores", launch_dsa_index_scores(
                        engine, index_scores, index_dots,
                        prefill_const_slice(
                            workspace->dsa_query, token,
                            (uint64_t)engine->model_profile.dsa.index_num_heads *
                                engine->model_profile.dsa.index_head_dim),
                        index_cache,
                        prefill_const_slice(
                            workspace->dsa_head_weights, token,
                            engine->model_profile.dsa.index_num_heads),
                        visible_tokens));
                    PREFILL_DSA_CAUSAL_STEP("topk", k31_dsa_topk_f32(
                        selected_ids, index_scores, visible_tokens,
                        engine->model_profile.dsa.index_topk,
                        engine->dsa_topk_workspace,
                        engine->dsa_topk_workspace_bytes, NULL));
                }
                void *latent_dst = prefill_slice(
                    latent_batch, bt,
                    (uint64_t)K3_ENGINE_HEADS * K3_ENGINE_MLA_LATENT);
                PREFILL_DSA_CAUSAL_STEP("attention", launch_dsa_value_attention(
                    engine, latent_dst, scores, probabilities, gathered,
                    prefill_const_slice(
                        workspace->mla_scratch[A_MLA_ABSORBED_Q], token,
                        (uint64_t)K3_ENGINE_HEADS * K3_ENGINE_MLA_CACHE_DIM),
                    cache, token_needs_topk ? selected_ids : NULL, selected_count));
#undef PREFILL_DSA_CAUSAL_STEP
            }
            if (!k3_rocm_mla_decompress_v_batch_bf16(
                    prefill_slice(
                        workspace->mla_scratch[A_MLA_VALUE], batch_start,
                        K3_ENGINE_KDA_INNER),
                    latent_batch, kv_b->data,
                    K3_ENGINE_HEADS, batch_len, NULL)) {
                const hipError_t step_status = hipStreamSynchronize(NULL);
                engine_error(error, error_size,
                             "layer-%u DSA batched decompress_v failed at %u: %s",
                             layer, batch_start,
                             hipGetErrorString(step_status));
                return false;
            }
            batch_start += batch_len;
        }
    }
    if (!k3_rocm_sigmoid_mul_bf16(
            workspace->mla_scratch[A_MLA_GATED],
            workspace->mla_scratch[A_MLA_VALUE],
            workspace->mla_scratch[A_MLA_GATE],
            (uint64_t)tokens * K3_ENGINE_KDA_INNER,
            NULL) ||
        !k3_static_weight_gemm_bf16(
            o_proj, attention,
            workspace->mla_scratch[A_MLA_GATED],
            tokens, NULL)) {
        engine_error(error, error_size,
                     "layer-%u DSA batch output failed", layer);
        return false;
    }
    return true;
}

static bool prefill_attention(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint32_t layer,
        uint32_t position,
        const void *normalized,
        void *attention,
        k3_prefill_projection_backend backend,
        k3_engine_prefill_stats *stats,
        char *error,
        size_t error_size) {
    const bool is_dsa =
        engine->model_profile.attention_by_layer[layer] == K31_ATTENTION_DSA;
    if (!is_dsa) {
        return prefill_kda_attention(
            engine, workspace, layer, position,
            normalized, attention, backend, stats,
            error, error_size);
    }
    const bool ok = prefill_mla_attention(
        engine, workspace, layer, position,
        normalized, attention, error, error_size);
    if (ok && stats) {
        for (uint32_t token = 0u; token < workspace->token_count; token++) {
            const uint32_t visible = position + token + 1u;
            if (visible <= engine->model_profile.dsa.index_topk) continue;
            stats->dsa_indexer_calls++;
            stats->dsa_topk_calls++;
            stats->dsa_selected_rows += engine->model_profile.dsa.index_topk;
        }
    }
    return ok;
}

static bool prefill_layer0(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint32_t position,
        const uint32_t *input_tokens,
        char *error,
        size_t error_size,
        uint64_t *embedding_physical_bytes) {
#define PREFILL_LAYER0_WEIGHT(variable, suffix)                             \
    const k3_static_weight *variable = required_weight(                     \
        engine, "language_model.model.layers.0." suffix,                    \
        error, error_size);                                                 \
    if (!variable) return false
    PREFILL_LAYER0_WEIGHT(input_norm, "input_layernorm.weight");
    PREFILL_LAYER0_WEIGHT(mlp_res_norm, "mlp_res_norm.weight");
    PREFILL_LAYER0_WEIGHT(mlp_res_proj, "mlp_res_proj.weight");
    PREFILL_LAYER0_WEIGHT(post_norm, "post_attention_layernorm.weight");
    PREFILL_LAYER0_WEIGHT(dense_gate, "mlp.gate_proj.weight");
    PREFILL_LAYER0_WEIGHT(dense_up, "mlp.up_proj.weight");
    PREFILL_LAYER0_WEIGHT(dense_down, "mlp.down_proj.weight");
#undef PREFILL_LAYER0_WEIGHT
    const uint32_t tokens = workspace->token_count;
    const uint64_t hidden_bytes =
        (uint64_t)K3_ENGINE_HIDDEN * sizeof(uint16_t);
    const k3_st_tensor *embedding = k3_st_find(
        &engine->model,
        "language_model.model.embed_tokens.weight");
    if (!embedding || embedding->ndim != 2u ||
        embedding->shape[0] != K3_ENGINE_VOCAB ||
        embedding->shape[1] != K3_ENGINE_HIDDEN) {
        engine_error(error, error_size,
                     "invalid K3 embedding tensor");
        return false;
    }
    for (uint32_t token = 0u; token < tokens; token++) {
        if (input_tokens[token] >= K3_ENGINE_VOCAB) {
            engine_error(error, error_size,
                         "invalid K3 prefill token %u at row %u",
                         input_tokens[token], token);
            return false;
        }
        k3_st_read_view view;
        if (!k3_st_read_span_into(
                &engine->model, embedding->shard,
                embedding->physical_offset +
                    (uint64_t)input_tokens[token] *
                        hidden_bytes,
                hidden_bytes, 4096u,
                engine->staging_host[0],
                K3_ENGINE_STAGING_BYTES,
                &view, error, error_size)) {
            return false;
        }
        const uint64_t source_offset =
            (uint64_t)(view.data -
                       (uint8_t *)engine->staging_host[0]);
        hipError_t status = hipMemcpyAsync(
            prefill_slice(
                workspace->hidden[0], token,
                K3_ENGINE_HIDDEN),
            (uint8_t *)engine->staging_device[0] +
                source_offset,
            hidden_bytes, hipMemcpyDeviceToDevice, NULL);
        if (status != hipSuccess ||
            hipStreamSynchronize(NULL) != hipSuccess) {
            engine_error(error, error_size,
                         "embedding row %u upload failed: %s",
                         token, hipGetErrorString(status));
            return false;
        }
        *embedding_physical_bytes +=
            view.allocation_bytes;
        status = hipMemcpyAsync(
            prefill_slice(
                workspace->attn_res_blocks,
                token * 8u, K3_ENGINE_HIDDEN),
            prefill_const_slice(
                workspace->hidden[0], token,
                K3_ENGINE_HIDDEN),
            hidden_bytes, hipMemcpyDeviceToDevice, NULL);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "layer-0 AttnRes row save failed: %s",
                         hipGetErrorString(status));
            return false;
        }
    }

    if (!k3_rocm_rms_norm_bf16(
            workspace->scratch[S_NORM],
            workspace->hidden[0], input_norm->data,
            tokens, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !prefill_kda_attention(
            engine, workspace, 0u, position,
            workspace->scratch[S_NORM],
            workspace->scratch[S_ATTENTION],
            K3_PREFILL_PROJECTION_DEFAULT,
            NULL, error, error_size) ||
        !k3_rocm_attn_res_bf16(
            workspace->scratch[S_MLP_INPUT],
            workspace->scratch[S_ATTENTION],
            workspace->attn_res_blocks,
            mlp_res_norm->data, mlp_res_proj->data,
            tokens, 8u, 1u,
            K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_rocm_rms_norm_bf16(
            workspace->scratch[S_POST_NORM],
            workspace->scratch[S_MLP_INPUT],
            post_norm->data, tokens,
            K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_static_weight_gemm_bf16(
            dense_gate, workspace->scratch[S_DENSE_GATE],
            workspace->scratch[S_POST_NORM],
            tokens, NULL) ||
        !k3_static_weight_gemm_bf16(
            dense_up, workspace->scratch[S_DENSE_UP],
            workspace->scratch[S_POST_NORM],
            tokens, NULL) ||
        !k3_rocm_situ_bf16(
            workspace->scratch[S_DENSE_ACTIVATION],
            workspace->scratch[S_DENSE_GATE],
            workspace->scratch[S_DENSE_UP],
            (uint64_t)tokens *
                K3_ENGINE_DENSE_INTERMEDIATE,
            4.0f, 25.0f, NULL) ||
        !k3_static_weight_gemm_bf16(
            dense_down, workspace->scratch[S_MLP_OUTPUT],
            workspace->scratch[S_DENSE_ACTIVATION],
            tokens, NULL) ||
        !k3_rocm_add_bf16(
            workspace->hidden[1],
            workspace->scratch[S_ATTENTION],
            workspace->scratch[S_MLP_OUTPUT],
            (uint64_t)tokens * K3_ENGINE_HIDDEN, NULL)) {
        if (!error || !error[0]) {
            engine_error(error, error_size,
                         "layer-0 K3 prefill failed");
        }
        return false;
    }
    return true;
}

static int compare_prefill_expert_layout(
        const void *left, const void *right) {
    const k3_prefill_expert_layout *a =
        (const k3_prefill_expert_layout *)left;
    const k3_prefill_expert_layout *b =
        (const k3_prefill_expert_layout *)right;
    if (a->layout.shard != b->layout.shard) {
        return a->layout.shard < b->layout.shard ?
            -1 : 1;
    }
    if (a->layout.physical_start ==
        b->layout.physical_start) {
        return 0;
    }
    return a->layout.physical_start <
           b->layout.physical_start ? -1 : 1;
}

typedef struct {
    int     fd;
    void   *buf;
    size_t  bytes;
    bool    ok;
    char    err[256];
} ep_prefill_recv_args;

static void *ep_prefill_recv_main(void *arg) {
    ep_prefill_recv_args *a = (ep_prefill_recv_args *)arg;
    a->err[0] = '\0';
    a->ok = k3_tp_recv_all(a->fd, a->buf, a->bytes, a->err, sizeof(a->err));
    return NULL;
}

static void abort_prefill_io(k3_engine *engine) {
    k3_striped_io_drain_ignore(engine->staging_ring);
    (void)hipStreamSynchronize(engine->expert_stream);
    (void)hipStreamSynchronize(engine->shared_stream);
    if (engine->ep_enabled && engine->ep_tiered_cache) {
        ergo_expert_cache_abort(engine->ep_tiered_cache);
    }
}

static bool prefill_ensure_csr_buffers(
        k3_engine *engine,
        uint64_t route_count,
        char *error,
        size_t error_size) {
    if (route_count <= engine->prefill_csr_capacity &&
        engine->prefill_csr_tokens_dev &&
        engine->prefill_csr_outputs_dev) {
        return true;
    }
    uint64_t new_cap = engine->prefill_csr_capacity == 0u ?
        4096u : engine->prefill_csr_capacity;
    while (new_cap < route_count) new_cap *= 2u;
    uint32_t *tok_h = NULL, *tok_d = NULL;
    uint32_t *out_h = NULL, *out_d = NULL;
    const size_t bytes = (size_t)new_cap * sizeof(uint32_t);
    if (hipHostMalloc(&tok_h, bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&tok_d, tok_h, 0) != hipSuccess ||
        hipHostMalloc(&out_h, bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&out_d, out_h, 0) != hipSuccess) {
        if (tok_h) (void)hipHostFree(tok_h);
        if (out_h) (void)hipHostFree(out_h);
        engine_error(error, error_size,
                     "K3 prefill CSR mapped buffer allocation failed");
        return false;
    }
    if (engine->prefill_csr_tokens_host) {
        (void)hipHostFree(engine->prefill_csr_tokens_host);
    }
    if (engine->prefill_csr_outputs_host) {
        (void)hipHostFree(engine->prefill_csr_outputs_host);
    }
    engine->prefill_csr_tokens_host = tok_h;
    engine->prefill_csr_tokens_dev = tok_d;
    engine->prefill_csr_outputs_host = out_h;
    engine->prefill_csr_outputs_dev = out_d;
    engine->prefill_csr_capacity = new_cap;
    return true;
}

static bool launch_prefill_expert_indexed(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint8_t *base,
        const k3_engine_expert_layout *layout,
        const uint32_t *tokens_device,
        const uint32_t *outputs_device,
        uint32_t selected_count) {
    return k3_rocm_gather_rows_bf16(
               workspace->moe_scratch[M_ROUTED_NORM],
               workspace->moe_scratch[M_LATENT],
               tokens_device,
               selected_count, K3_ENGINE_LATENT,
               engine->expert_stream) &&
           k3_rocm_mxfp4_gemm_bf16(
               workspace->moe_scratch[M_EXPERT_GATE],
               base + layout->relative[0],
               base + layout->relative[1],
               workspace->moe_scratch[M_ROUTED_NORM],
               selected_count, K3_ENGINE_EXPERT_HIDDEN,
               K3_ENGINE_LATENT, engine->expert_stream) &&
           k3_rocm_mxfp4_gemm_bf16(
               workspace->moe_scratch[M_EXPERT_UP],
               base + layout->relative[4],
               base + layout->relative[5],
               workspace->moe_scratch[M_ROUTED_NORM],
               selected_count, K3_ENGINE_EXPERT_HIDDEN,
               K3_ENGINE_LATENT, engine->expert_stream) &&
           k3_rocm_situ_bf16(
               workspace->moe_scratch[M_EXPERT_ACTIVATION],
               workspace->moe_scratch[M_EXPERT_GATE],
               workspace->moe_scratch[M_EXPERT_UP],
               (uint64_t)selected_count *
                   K3_ENGINE_EXPERT_HIDDEN,
               4.0f, 25.0f, engine->expert_stream) &&
           k3_rocm_mxfp4_gemm_bf16(
               workspace->moe_scratch[M_ROUTED],
               base + layout->relative[2],
               base + layout->relative[3],
               workspace->moe_scratch[M_EXPERT_ACTIVATION],
               selected_count, K3_ENGINE_LATENT,
               K3_ENGINE_EXPERT_HIDDEN,
               engine->expert_stream) &&
           k3_rocm_scatter_rows_bf16(
               workspace->moe_scratch[M_EXPERT_OUTPUTS],
               workspace->moe_scratch[M_ROUTED],
               outputs_device,
               selected_count, K3_ENGINE_LATENT,
               engine->expert_stream);
}

static bool launch_prefill_expert(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint8_t *base,
        const k3_engine_expert_layout *layout,
        uint32_t selected_count) {
    const uint64_t index_bytes =
        (uint64_t)selected_count * sizeof(uint32_t);
    return hipMemcpyAsync(
               workspace->expert_tokens_device,
               workspace->expert_tokens_host,
               index_bytes, hipMemcpyHostToDevice,
               engine->expert_stream) == hipSuccess &&
           hipMemcpyAsync(
               workspace->expert_outputs_device,
               workspace->expert_outputs_host,
               index_bytes, hipMemcpyHostToDevice,
               engine->expert_stream) == hipSuccess &&
           launch_prefill_expert_indexed(
               engine, workspace, base, layout,
               workspace->expert_tokens_device,
               workspace->expert_outputs_device,
               selected_count);
}

static bool prefill_stream_routed_layer(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint32_t layer,
        k3_engine_prefill_stats *stats,
        k3_prefill_layer_diagnostics *diagnostics,
        char *error,
        size_t error_size) {
    if (engine->ep_enabled && engine->ep_link_desynced) {
        engine_error(error, error_size,
                     "layer-%u EP=2 peer link desynced after prior failure; reset or recreate engine",
                     layer);
        return false;
    }
    bool selected_experts[K3_ENGINE_EXPERTS] = { false };
    const uint64_t route_count =
        (uint64_t)workspace->token_count * K3_ENGINE_TOP_K;
    for (uint64_t route = 0u; route < route_count; route++) {
        const uint32_t expert = workspace->route_ids_host[route];
        if (expert >= K3_ENGINE_EXPERTS) {
            engine_error(error, error_size,
                         "layer-%u selected expert %u is invalid",
                         layer, expert);
            return false;
        }
        selected_experts[expert] = true;
    }

    struct timespec idx_start;
    clock_gettime(CLOCK_MONOTONIC, &idx_start);
    if (!prefill_ensure_csr_buffers(engine, route_count, error, error_size) ||
        !k3_prefill_route_index_build(
            engine->prefill_route_index,
            workspace->route_ids_host,
            workspace->token_count,
            K3_ENGINE_TOP_K)) {
        engine_error(error, error_size,
                     "layer-%u prefill CSR route index build failed", layer);
        return false;
    }
    uint32_t csr_off[K3_ENGINE_EXPERTS];
    uint32_t csr_cnt[K3_ENGINE_EXPERTS];
    uint32_t csr_cursor = 0u;
    for (uint32_t e = 0u; e < K3_ENGINE_EXPERTS; ++e) {
        k3_prefill_route_slice sl;
        if (!k3_prefill_route_index_slice(engine->prefill_route_index, e, &sl)) {
            engine_error(error, error_size,
                         "layer-%u prefill CSR slice %u failed", layer, e);
            return false;
        }
        csr_off[e] = csr_cursor;
        csr_cnt[e] = sl.count;
        if (sl.count > 0u) {
            memcpy(engine->prefill_csr_tokens_host + csr_cursor,
                   sl.tokens, (size_t)sl.count * sizeof(uint32_t));
            memcpy(engine->prefill_csr_outputs_host + csr_cursor,
                   sl.outputs, (size_t)sl.count * sizeof(uint32_t));
            csr_cursor += sl.count;
        }
    }
    prefill_add_host_subphase(&stats->routed_index_seconds, idx_start);

    k3_prefill_expert_layout layouts[K3_ENGINE_EXPERTS];
    for (uint32_t expert = 0u;
         expert < K3_ENGINE_EXPERTS; expert++) {
        layouts[expert].expert = (uint16_t)expert;
        if (!find_expert_layout(
                engine, layer, expert,
                &layouts[expert].layout,
                error, error_size)) {
            return false;
        }
    }
    qsort(layouts, K3_ENGINE_EXPERTS,
          sizeof(layouts[0]),
          compare_prefill_expert_layout);
    for (uint32_t index = 1u;
         index < K3_ENGINE_EXPERTS; index++) {
        const k3_engine_expert_layout *previous =
            &layouts[index - 1u].layout;
        const k3_engine_expert_layout *current =
            &layouts[index].layout;
        if (previous->shard != current->shard ||
            previous->physical_start +
                K3_ENGINE_EXPERT_BYTES !=
                    current->physical_start) {
            engine_error(
                error, error_size,
                "layer-%u is not one contiguous physical "
                "expert sweep at index %u",
                layer, index);
            return false;
        }
    }

    uint32_t layout_count = 0u;
    for (uint32_t index = 0u;
         index < K3_ENGINE_EXPERTS; index++) {
        if (selected_experts[layouts[index].expert]) {
            layouts[layout_count++] = layouts[index];
        }
    }
    if (layout_count == 0u) {
        engine_error(error, error_size,
                     "layer-%u prefill selected no experts", layer);
        return false;
    }

    /* Optional EP=2 wave-batched prefill dispatch (supports up to 8,192 tokens):
     *  - Rank-0 L1 hits execute directly from Gorgon cache (zero NVMe read!)
     *  - Rank-1 L2 hits execute directly from Sparky cache (zero NVMe read!)
     *  - Prefill-to-decode warming decodes top recency-weighted uncached
     *    experts directly into L1 (Gorgon) and L2 (Sparky, ADMIT_L2) slots!
     *  - Remaining uncached misses are dynamically balanced 50/50 across NVMe.
     *  - For prompts > 512 tokens, Rank-1 tasks are partitioned into <=16,384-row
     *    waves matched proportionally with Rank-0 NVMe batches; M_LATENT is sent
     *    once on wave 0 and reused on subsequent waves (zero duplicate reads). */
    const uint32_t kEpMaxWaveRows =
        (engine->ep_enabled && engine->ep_max_prefill_rows > 0u) ?
            engine->ep_max_prefill_rows :
            (1024u * K3_ENGINE_TOP_K); /* 16,384 rows */
    k3_tp_moe_task ep_r1_tasks[K3_ENGINE_EXPERTS];
    uint32_t ep_r1_task_count = 0u;
    k3_prefill_expert_layout ep_r0_hits[K3_ENGINE_EXPERTS];
    uint32_t ep_r0_hit_slots[K3_ENGINE_EXPERTS];
    uint32_t ep_r0_hit_count = 0u;
    uint32_t ep_admit_slot[K3_ENGINE_EXPERTS];
    uint8_t ep_r1_admit_queued[K3_ENGINE_EXPERTS];
    bool ep_warm_planned = false;
    for (uint32_t e = 0u; e < K3_ENGINE_EXPERTS; ++e) {
        ep_admit_slot[e] = ERGO_EXPERT_CACHE_NO_SLOT;
        ep_r1_admit_queued[e] = 0u;
    }

    const uint32_t layer_unique_experts = layout_count;
    uint32_t layer_l2_hits = 0u;
    uint32_t layer_r1_reads = 0u;
    uint64_t layer_r1_bytes = 0u;

    if (engine->ep_enabled) {
        const uint32_t ep_max_tok =
            engine->ep_max_prefill_tokens ? engine->ep_max_prefill_tokens : 8192u;
        if (workspace->token_count > ep_max_tok) {
            engine_error(error, error_size,
                         "layer-%u EP=2 prefill chunk %u exceeds negotiated max %u tokens",
                         layer, workspace->token_count, ep_max_tok);
            return false;
        }
        ep_drain_fill_acks(engine);
        const uint16_t cache_layer = (uint16_t)(layer - 1u);
        const bool allow_l1_cache = workspace->owns_allocation;
        if (layer == 1u && engine->ep_r1_has_mzg2 && allow_l1_cache) {
            ergo_expert_cache_advance_prefill_epoch(
                engine->ep_tiered_cache, workspace->token_count);
        }

        double expert_scores[K3_ENGINE_EXPERTS];
        uint8_t protect_mask[K3_ENGINE_EXPERTS];
        memset(expert_scores, 0, sizeof(expert_scores));
        memset(protect_mask, 0, sizeof(protect_mask));
        if (engine->ep_r1_has_mzg2 && allow_l1_cache) {
            /* Match recency weighting to active EP=2 Global DLFU half-life. */
            const double hl = ergo_expert_cache_get_half_life(engine->ep_tiered_cache);
            const double step_decay = pow(2.0, -1.0 / (hl > 0.0 ? hl : 16.0));
            double w = 1.0;
            for (uint32_t t_rev = 0u; t_rev < workspace->token_count; ++t_rev) {
                const uint32_t token = workspace->token_count - 1u - t_rev;
                const uint32_t *routes =
                    workspace->route_ids_host + (size_t)token * K3_ENGINE_TOP_K;
                for (uint32_t rank = 0u; rank < K3_ENGINE_TOP_K; ++rank) {
                    const uint32_t eid = routes[rank];
                    if (eid < K3_ENGINE_EXPERTS) expert_scores[eid] += w;
                }
                w *= step_decay;
            }
            for (uint32_t idx = 0u; idx < layout_count; ++idx) {
                const uint16_t eid = layouts[idx].expert;
                if (ergo_expert_cache_lookup(
                        engine->ep_tiered_cache, cache_layer, eid) !=
                    ERGO_EXPERT_CACHE_NO_SLOT) {
                    protect_mask[eid] = 1u;
                }
            }
            if (!ergo_expert_cache_plan_prefill_warm(
                    engine->ep_tiered_cache, cache_layer,
                    expert_scores, K3_ENGINE_EXPERTS,
                    protect_mask, ep_admit_slot,
                    error, error_size)) {
                return false;
            }
            ep_warm_planned = true;
        }

        auto append_r1_task = [&](uint16_t eid, uint32_t r1_slot, uint32_t flags) {
            const uint32_t rows_for_expert = csr_cnt[eid];
            if (rows_for_expert > 0u) {
                ep_r1_tasks[ep_r1_task_count].r1_slot = r1_slot;
                ep_r1_tasks[ep_r1_task_count].row_count = rows_for_expert;
                ep_r1_tasks[ep_r1_task_count].expert_id = eid;
                ep_r1_tasks[ep_r1_task_count].flags = flags;
                ep_r1_task_count++;
                if (flags & K3_TP_MOE_TASK_ADMIT_L2) {
                    ep_r1_admit_queued[eid] = 1u;
                }
            }
        };

        k3_prefill_expert_layout uncached_unadmitted[K3_ENGINE_EXPERTS];
        uint32_t uncached_unadmitted_count = 0u;
        uint32_t r0_count = 0u;
        uint32_t r0_nvme = 0u;
        uint32_t r1_nvme = 0u;
        uint64_t r0_nvme_bytes = 0u;

        /* Pass 1: resident hits (L1/L2) + planned warm admissions (L1/L2). */
        for (uint32_t idx = 0u; idx < layout_count; ++idx) {
            const uint16_t eid = layouts[idx].expert;
            const uint32_t slot = ergo_expert_cache_lookup(
                engine->ep_tiered_cache, cache_layer, eid);
            if (slot != ERGO_EXPERT_CACHE_NO_SLOT) {
                if (slot < engine->ep_local_slots) {
                    if (allow_l1_cache) {
                        ep_r0_hits[ep_r0_hit_count] = layouts[idx];
                        ep_r0_hit_slots[ep_r0_hit_count] = slot;
                        ep_r0_hit_count++;
                    } else {
                        uncached_unadmitted[uncached_unadmitted_count++] = layouts[idx];
                    }
                } else {
                    append_r1_task(eid, slot - engine->ep_local_slots,
                                   K3_TP_MOE_TASK_CACHE_HIT);
                    layer_l2_hits++;
                }
            } else if (ep_warm_planned &&
                       ep_admit_slot[eid] != ERGO_EXPERT_CACHE_NO_SLOT &&
                       layouts[idx].layout.codec == K3_ENGINE_EXPERT_MZG2) {
                if (ep_admit_slot[eid] < engine->ep_local_slots) {
                    layouts[r0_count++] = layouts[idx];
                    r0_nvme++;
                    r0_nvme_bytes += layouts[idx].layout.read_bytes;
                } else {
                    append_r1_task(eid, ep_admit_slot[eid] - engine->ep_local_slots,
                                   K3_TP_MOE_TASK_LOCAL_NVME | K3_TP_MOE_TASK_ADMIT_L2);
                    r1_nvme++;
                    layer_r1_bytes += layouts[idx].layout.read_bytes;
                }
            } else {
                uncached_unadmitted[uncached_unadmitted_count++] = layouts[idx];
            }
        }
        /* Pass 2: balance remaining uncached misses across Gorgon & Sparky NVMe.
         * Default ("byte_row"): assign lightest-row MZG2 misses to Rank 1 up to
         * ~49% of total compressed NVMe bytes and heaviest-row misses to Rank 0,
         * then re-sort both lists to sequential disk order. Cuts USB4 activation
         * return volume and EP=2 wave count by ~40-50% while keeping SSD bytes
         * balanced ~50/50. Set MOONSHINE_EP_SPLIT_MODE=legacy for A/B control. */
        const char *split_env = getenv("MOONSHINE_EP_SPLIT_MODE");
        const bool use_legacy_split =
            (split_env && strcmp(split_env, "legacy") == 0);
        if (use_legacy_split || !engine->ep_r1_has_mzg2) {
            const uint32_t r1_pct =
                (workspace->token_count >= 1024u) ? 88u :
                (workspace->token_count >= 512u)  ? 95u : 100u;
            for (uint32_t idx = 0u; idx < uncached_unadmitted_count; ++idx) {
                const uint16_t eid = uncached_unadmitted[idx].expert;
                if (engine->ep_r1_has_mzg2 &&
                    uncached_unadmitted[idx].layout.codec == K3_ENGINE_EXPERT_MZG2 &&
                    r1_nvme * 100u < r0_nvme * r1_pct) {
                    append_r1_task(eid, 0u, K3_TP_MOE_TASK_LOCAL_NVME);
                    r1_nvme++;
                    layer_r1_bytes += uncached_unadmitted[idx].layout.read_bytes;
                } else {
                    layouts[r0_count++] = uncached_unadmitted[idx];
                    r0_nvme++;
                    r0_nvme_bytes += uncached_unadmitted[idx].layout.read_bytes;
                }
            }
        } else {
            struct EpMissRowItem {
                k3_prefill_expert_layout item;
                uint32_t                 rows;
            };
            EpMissRowItem mzg2_items[K3_ENGINE_EXPERTS];
            uint32_t mzg2_count = 0u;
            uint64_t unadmitted_mzg2_bytes = 0u;
            for (uint32_t idx = 0u; idx < uncached_unadmitted_count; ++idx) {
                if (uncached_unadmitted[idx].layout.codec == K3_ENGINE_EXPERT_MZG2) {
                    mzg2_items[mzg2_count].item = uncached_unadmitted[idx];
                    mzg2_items[mzg2_count].rows = csr_cnt[uncached_unadmitted[idx].expert];
                    unadmitted_mzg2_bytes += uncached_unadmitted[idx].layout.read_bytes;
                    mzg2_count++;
                } else {
                    layouts[r0_count++] = uncached_unadmitted[idx];
                    r0_nvme++;
                    r0_nvme_bytes += uncached_unadmitted[idx].layout.read_bytes;
                }
            }
            /* Insertion-sort by ascending routed row count (tie-break by physical offset). */
            for (uint32_t i = 1u; i < mzg2_count; ++i) {
                const EpMissRowItem key = mzg2_items[i];
                uint32_t j = i;
                while (j > 0u &&
                       (mzg2_items[j - 1u].rows > key.rows ||
                        (mzg2_items[j - 1u].rows == key.rows &&
                         mzg2_items[j - 1u].item.layout.physical_start >
                             key.item.layout.physical_start))) {
                    mzg2_items[j] = mzg2_items[j - 1u];
                    j--;
                }
                mzg2_items[j] = key;
            }
            uint32_t r1_byte_pct = 49u;
            const char *pct_env = getenv("MOONSHINE_EP_R1_PCT");
            if (pct_env && pct_env[0]) {
                const unsigned long v = strtoul(pct_env, NULL, 10);
                if (v >= 1ul && v <= 99ul) r1_byte_pct = (uint32_t)v;
            }
            const uint64_t total_nvme_bytes =
                r0_nvme_bytes + layer_r1_bytes + unadmitted_mzg2_bytes;
            const uint64_t r1_byte_target =
                (total_nvme_bytes * (uint64_t)r1_byte_pct) / UINT64_C(100);
            for (uint32_t i = 0u; i < mzg2_count; ++i) {
                const uint64_t rb = mzg2_items[i].item.layout.read_bytes;
                if (layer_r1_bytes < r1_byte_target) {
                    append_r1_task(mzg2_items[i].item.expert, 0u,
                                   K3_TP_MOE_TASK_LOCAL_NVME);
                    r1_nvme++;
                    layer_r1_bytes += rb;
                } else {
                    layouts[r0_count++] = mzg2_items[i].item;
                    r0_nvme++;
                    r0_nvme_bytes += rb;
                }
            }
            /* Re-sort Rank-0 layouts to sequential physical offset order and
             * Rank-1 tasks to ascending expert_id (sequential MZG2 file order). */
            if (r0_count > 1u) {
                qsort(layouts, r0_count, sizeof(layouts[0]),
                      compare_prefill_expert_layout);
            }
            for (uint32_t i = 1u; i < ep_r1_task_count; ++i) {
                const k3_tp_moe_task key = ep_r1_tasks[i];
                uint32_t j = i;
                while (j > 0u && ep_r1_tasks[j - 1u].expert_id > key.expert_id) {
                    ep_r1_tasks[j] = ep_r1_tasks[j - 1u];
                    j--;
                }
                ep_r1_tasks[j] = key;
            }
        }
        layout_count = r0_count;
        layer_r1_reads = r1_nvme;
    }

    const uint32_t requests_before = stats->expert_read_requests;
    const uint64_t bytes_before = stats->routed_physical_read_bytes;
    uint64_t expected_physical_bytes = 0u;
    for (uint32_t index = 0u; index < layout_count; index++) {
        const k3_engine_expert_layout *layout =
            &layouts[index].layout;
        uint64_t physical_bytes = layout->read_bytes;
        if (layout->codec == K3_ENGINE_EXPERT_RAW) {
            if (layout->aligned_start >
                UINT64_MAX - layout->aligned_bytes) {
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                engine_error(
                    error, error_size,
                    "layer-%u selected request end overflow", layer);
                return false;
            }
            const uint64_t request_end =
                layout->aligned_start + layout->aligned_bytes;
            const uint64_t physical_end =
                request_end > engine->model.shards[layout->shard].file_bytes ?
                    engine->model.shards[layout->shard].file_bytes :
                    request_end;
            if (physical_end < layout->aligned_start) {
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                engine_error(
                    error, error_size,
                    "layer-%u selected request bounds invalid", layer);
                return false;
            }
            physical_bytes = physical_end - layout->aligned_start;
        }
        if (expected_physical_bytes >
            UINT64_MAX - physical_bytes) {
            if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
            engine_error(error, error_size,
                         "layer-%u selected-read ledger overflow", layer);
            return false;
        }
        expected_physical_bytes += physical_bytes;
    }
    if (diagnostics &&
        !k3_prefill_ring_timeline_begin(
            &diagnostics->ring,
            prefill_monotonic_nanoseconds(), 0u)) {
        if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
        engine_error(error, error_size,
                     "layer-%u prefill ring timeline init failed",
                     layer);
        return false;
    }

    /* Partition Rank-1 tasks into waves of <= 16,384 rows and match Rank-0 NVMe
     * slices proportionally so Gorgon and Sparky stay load-balanced per wave. */
    uint32_t r1_wave_beg[K3_ENGINE_EXPERTS];
    uint32_t r1_wave_end[K3_ENGINE_EXPERTS];
    uint32_t r1_wave_nvme[K3_ENGINE_EXPERTS];
    uint32_t r0_wave_beg[K3_ENGINE_EXPERTS];
    uint32_t r0_wave_end[K3_ENGINE_EXPERTS];
    uint32_t hit_wave_beg[K3_ENGINE_EXPERTS];
    uint32_t hit_wave_end[K3_ENGINE_EXPERTS];
    uint32_t wave_count = 0u;
    if (ep_r1_task_count == 0u) {
        wave_count = 1u;
        r1_wave_beg[0] = 0u;
        r1_wave_end[0] = 0u;
        r0_wave_beg[0] = 0u;
        r0_wave_end[0] = layout_count;
        hit_wave_beg[0] = 0u;
        hit_wave_end[0] = ep_r0_hit_count;
    } else {
        uint32_t ti = 0u;
        uint32_t total_r1_nvme = 0u;
        while (ti < ep_r1_task_count) {
            const uint32_t w = wave_count++;
            r1_wave_beg[w] = ti;
            uint32_t rows_in_wave = 0u;
            uint32_t nvme_in_wave = 0u;
            while (ti < ep_r1_task_count) {
                const uint32_t rc = ep_r1_tasks[ti].row_count;
                if (rows_in_wave > 0u && rows_in_wave + rc > kEpMaxWaveRows) {
                    break;
                }
                rows_in_wave += rc;
                if (ep_r1_tasks[ti].flags & K3_TP_MOE_TASK_LOCAL_NVME) {
                    nvme_in_wave++;
                }
                ti++;
            }
            if (rows_in_wave == 0u || rows_in_wave > kEpMaxWaveRows) {
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                engine_error(error, error_size,
                             "layer-%u EP=2 wave-%u row count %u exceeds max %u",
                             layer, w, rows_in_wave, kEpMaxWaveRows);
                return false;
            }
            r1_wave_end[w] = ti;
            r1_wave_nvme[w] = nvme_in_wave;
            total_r1_nvme += nvme_in_wave;
        }
        uint32_t r0_cur = 0u;
        uint32_t r1_nvme_acc = 0u;
        for (uint32_t w = 0u; w < wave_count; ++w) {
            r0_wave_beg[w] = r0_cur;
            if (w + 1u == wave_count) {
                r0_cur = layout_count;
            } else if (total_r1_nvme > 0u) {
                r1_nvme_acc += r1_wave_nvme[w];
                r0_cur = (uint32_t)(((uint64_t)layout_count * r1_nvme_acc) /
                                    total_r1_nvme);
            } else {
                r0_cur = (uint32_t)(((uint64_t)layout_count * (w + 1u)) /
                                    wave_count);
            }
            r0_wave_end[w] = r0_cur;
            hit_wave_beg[w] = (uint32_t)(((uint64_t)ep_r0_hit_count * w) /
                                         wave_count);
            hit_wave_end[w] = (uint32_t)(((uint64_t)ep_r0_hit_count * (w + 1u)) /
                                         wave_count);
        }
    }

    if (ep_r1_task_count > 0u) {
        const size_t latent_bytes =
            (size_t)workspace->token_count * K3_ENGINE_LATENT * sizeof(uint16_t);
        if (hipMemcpyAsync(engine->ep_latent_host,
                           workspace->moe_scratch[M_LATENT],
                           latent_bytes, hipMemcpyDeviceToHost,
                           engine->expert_stream) != hipSuccess ||
            hipStreamSynchronize(engine->expert_stream) != hipSuccess) {
            if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
            engine_error(error, error_size,
                         "layer-%u EP=2 prefill latent copy failed", layer);
            return false;
        }
    }

    const uint32_t num_slots =
        (diagnostics == NULL && engine->staging_slots >= K3_ENGINE_PREFILL_SLOTS) ?
            K3_ENGINE_PREFILL_SLOTS : K3_ENGINE_STREAM_QD;
    const uint32_t qd =
        (num_slots < K3_ENGINE_STREAM_QD) ? num_slots : K3_ENGINE_STREAM_QD;
    const bool async_pipeline = (diagnostics == NULL);

    for (uint32_t w = 0u; w < wave_count; ++w) {
        const uint32_t r1_beg = r1_wave_beg[w];
        const uint32_t r1_cnt = r1_wave_end[w] - r1_beg;
        uint32_t wave_r1_rows = 0u;
        struct EpRecvGuard {
            k3_engine *engine;
            pthread_t th;
            bool thread_active;
            bool reply_pending;
            EpRecvGuard(k3_engine *e)
                : engine(e), thread_active(false), reply_pending(false) {}
            ~EpRecvGuard() {
                if (reply_pending) {
                    ep_mark_link_desynced(engine);
                }
                if (thread_active) {
                    (void)pthread_join(th, NULL);
                }
            }
        } recv_guard(engine);
        ep_prefill_recv_args recv_args;
        memset(&recv_args, 0, sizeof(recv_args));
        bool wave_has_l2_admit = false;
        if (r1_cnt > 0u) {
            for (uint32_t ti = r1_beg; ti < r1_wave_end[w]; ++ti) {
                if (ep_r1_tasks[ti].flags & K3_TP_MOE_TASK_ADMIT_L2) {
                    wave_has_l2_admit = true;
                }
                const uint16_t eid = (uint16_t)ep_r1_tasks[ti].expert_id;
                const uint32_t cnt = csr_cnt[eid];
                const uint32_t off = csr_off[eid];
                memcpy(engine->ep_row_ids_host + wave_r1_rows,
                       engine->prefill_csr_tokens_host + off,
                       (size_t)cnt * sizeof(uint32_t));
                memcpy(engine->ep_out_ids_host + wave_r1_rows,
                       engine->prefill_csr_outputs_host + off,
                       (size_t)cnt * sizeof(uint32_t));
                wave_r1_rows += cnt;
            }
            const size_t latent_bytes =
                (size_t)workspace->token_count * K3_ENGINE_LATENT * sizeof(uint16_t);
            const size_t row_id_bytes =
                (size_t)wave_r1_rows * sizeof(uint32_t);
            k3_tp_msg_hdr hdr;
            hdr.cmd = K3_TP_CMD_MOE_PREFILL;
            hdr.flags = (w > 0u) ? K3_TP_PREFILL_FLAG_REUSE_LATENT : 0u;
            hdr.arg0 = layer;
            hdr.arg1 = r1_cnt;
            hdr.arg2 = workspace->token_count;
            /* Arm reply_pending BEFORE writing to fd0 so any partial send or
             * subsequent local error before a complete receive marks desync,
             * even when pthread_create falls back to synchronous receive. */
            recv_guard.reply_pending = true;
            if (w == 0u) {
                if (!k3_tp_send_two(engine->ep_conn.fd0, &hdr, sizeof(hdr),
                                    ep_r1_tasks + r1_beg,
                                    r1_cnt * sizeof(k3_tp_moe_task),
                                    error, error_size) ||
                    !k3_tp_send_two(engine->ep_conn.fd0,
                                    engine->ep_latent_host, latent_bytes,
                                    engine->ep_row_ids_host, row_id_bytes,
                                    error, error_size)) {
                    if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                    return false;
                }
            } else {
                if (!k3_tp_send_two(engine->ep_conn.fd0, &hdr, sizeof(hdr),
                                    ep_r1_tasks + r1_beg,
                                    r1_cnt * sizeof(k3_tp_moe_task),
                                    error, error_size) ||
                    !k3_tp_send_all(engine->ep_conn.fd0,
                                    engine->ep_row_ids_host, row_id_bytes,
                                    error, error_size)) {
                    if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                    return false;
                }
            }
            /* Drain Sparky's bulk activation return concurrently with Rank 0's
             * local NVMe reads so TCP send-window backpressure never stalls. */
            recv_args.fd = engine->ep_conn.fd0;
            recv_args.buf = engine->ep_out_host;
            recv_args.bytes =
                (size_t)wave_r1_rows * K3_ENGINE_LATENT * sizeof(uint16_t);
            bool skip_recv_thread = false;
#ifdef MOONSHINE_ENABLE_FAULT_INJECT
            {
                const char *fi = getenv("MOONSHINE_EP_TEST_FAULT");
                if (fi && (strcmp(fi, "pthread_eagain_ok") == 0 ||
                           (strcmp(fi, "pthread_eagain_after_l1") == 0 && wave_has_l2_admit))) {
                    skip_recv_thread = true;
                }
            }
#endif
            if (!skip_recv_thread &&
                pthread_create(&recv_guard.th, NULL, ep_prefill_recv_main, &recv_args) == 0) {
                recv_guard.thread_active = true;
            }
        }
        (void)wave_has_l2_admit;

        const double t_prof_pf_r0 = engine->k3_profile ? ep_now_s() : 0.0;
        const uint32_t r0_beg = r0_wave_beg[w];
        const uint32_t r0_end = r0_wave_end[w];
        const uint32_t r0_batch_count = r0_end - r0_beg;
        uint32_t ep_r0_hit_next = hit_wave_beg[w];
        const uint32_t ep_r0_hit_limit = hit_wave_end[w];

        auto run_one_r0_hit = [&]() -> bool {
            const uint32_t hi = ep_r0_hit_next++;
            const k3_prefill_expert_layout *hit = &ep_r0_hits[hi];
            uint8_t *base = (uint8_t *)k3_engine_cache_slot(engine, ep_r0_hit_slots[hi]);
            const uint32_t selected_count = csr_cnt[hit->expert];
            if (!base || selected_count == 0u ||
                !launch_prefill_expert_indexed(
                    engine, workspace, base, &hit->layout,
                    engine->prefill_csr_tokens_dev + csr_off[hit->expert],
                    engine->prefill_csr_outputs_dev + csr_off[hit->expert],
                    selected_count) ||
                (!async_pipeline &&
                 hipStreamSynchronize(engine->expert_stream) != hipSuccess)) {
                engine_error(error, error_size,
                             "layer-%u prefill L1 hit expert %u failed", layer, hit->expert);
                abort_prefill_io(engine);
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                return false;
            }
            return true;
        };

        if (async_pipeline) {
            bool slot_has_event[K3_ENGINE_PREFILL_SLOTS];
            bool slot_is_mzg2[K3_ENGINE_PREFILL_SLOTS];
            uint16_t free_q[K3_ENGINE_PREFILL_SLOTS];
            uint32_t fq_head = 0u, fq_tail = 0u;
            for (uint32_t s = 0u; s < num_slots; ++s) {
                slot_has_event[s] = false;
                slot_is_mzg2[s] = false;
                free_q[fq_tail++ % num_slots] = (uint16_t)s;
            }
            uint32_t next = r0_beg;
            uint32_t completed = 0u;
            uint32_t inflight = 0u;

            auto submit_one_async = [&]() -> bool {
                const uint16_t s = free_q[fq_head++ % num_slots];
                if (slot_has_event[s]) {
                    struct timespec wait_gpu_start;
                    clock_gettime(CLOCK_MONOTONIC, &wait_gpu_start);
                    if (hipEventSynchronize(engine->prefill_slot_done[s]) != hipSuccess) {
                        engine_error(error, error_size,
                                     "layer-%u prefill slot %u sync failed", layer, s);
                        return false;
                    }
                    prefill_add_host_subphase(
                        &stats->routed_expert_pipeline_seconds, wait_gpu_start);
                    if (slot_is_mzg2[s] && engine->mzg2_errors_host[s] != 0u) {
                        engine_error(error, error_size,
                                     "layer-%u MZG2 prefill integrity failure 0x%x",
                                     layer, engine->mzg2_errors_host[s]);
                        return false;
                    }
                    slot_has_event[s] = false;
                    slot_is_mzg2[s] = false;
                }
                k3_striped_io_req req =
                    make_expert_request(engine, s, &layouts[next].layout);
                req.user_data = next;
                next++;
                struct timespec sub_start;
                clock_gettime(CLOCK_MONOTONIC, &sub_start);
                if (!k3_striped_io_submit(engine->staging_ring, &req,
                                          error, error_size)) {
                    return false;
                }
                prefill_add_host_subphase(&stats->routed_submit_seconds, sub_start);
                inflight++;
                return true;
            };

            while (next < r0_end && inflight < qd) {
                if (!submit_one_async()) {
                    abort_prefill_io(engine);
                    if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                    return false;
                }
            }
            while (ep_r0_hit_next < ep_r0_hit_limit &&
                   (r0_batch_count == 0u || ep_r0_hit_next < hit_wave_beg[w] + 2u)) {
                if (!run_one_r0_hit()) return false;
            }

            while (completed < r0_batch_count) {
                k3_striped_io_done completions[K3_ENGINE_PREFILL_SLOTS];
                uint16_t completion_count = 0u;
                struct timespec wait_start;
                clock_gettime(CLOCK_MONOTONIC, &wait_start);
                if (!k3_striped_io_wait(
                        engine->staging_ring, completions,
                        (uint16_t)num_slots, &completion_count,
                        error, error_size)) {
                    abort_prefill_io(engine);
                    if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                    return false;
                }
                prefill_add_host_subphase(&stats->routed_read_wait_seconds, wait_start);
                for (uint16_t ci = 0u; ci < completion_count; ++ci) {
                    const uint32_t index = (uint32_t)completions[ci].user_data;
                    const uint16_t buffer = completions[ci].slot;
                    if (index < r0_beg || index >= r0_end || buffer >= num_slots) {
                        engine_error(error, error_size,
                                     "layer-%u prefill completion invalid idx=%u buf=%u",
                                     layer, index, buffer);
                        abort_prefill_io(engine);
                        if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                        return false;
                    }
                    const k3_prefill_expert_layout *selected = &layouts[index];
                    const uint64_t required =
                        expert_required_read_bytes(&selected->layout);
                    if (completions[ci].result < 0 ||
                        (uint64_t)completions[ci].result < required) {
                        engine_error(
                            error, error_size,
                            "layer-%u prefill expert %u read failed: buf=%u res=%d req=%llu",
                            layer, selected->expert, buffer,
                            completions[ci].result,
                            (unsigned long long)required);
                        abort_prefill_io(engine);
                        if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                        return false;
                    }
                    stats->routed_physical_read_bytes +=
                        (uint64_t)completions[ci].result;
                    stats->expert_read_requests++;
                    inflight--;
                    completed++;

                    const uint32_t selected_count = csr_cnt[selected->expert];
                    if (selected_count == 0u) {
                        engine_error(error, error_size,
                                     "layer-%u selected expert %u has no routes",
                                     layer, selected->expert);
                        abort_prefill_io(engine);
                        if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                        return false;
                    }

                    struct timespec pipe_start;
                    clock_gettime(CLOCK_MONOTONIC, &pipe_start);
                    uint8_t *base = NULL;
                    bool is_mzg2 = false;
                    if (selected->layout.codec == K3_ENGINE_EXPERT_MZG1) {
                        if (!decode_mzg_expert(
                                engine, &selected->layout, layer,
                                selected->expert, buffer,
                                engine->staging_host[buffer],
                                error, error_size)) {
                            abort_prefill_io(engine);
                            if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                            return false;
                        }
                        base = (uint8_t *)engine->staging_device[buffer];
                    } else if (selected->layout.codec == K3_ENGINE_EXPERT_MZG2) {
                        is_mzg2 = true;
                        engine->mzg2_errors_host[buffer] = 0u;
                        void *mzg2_dest =
                            (ep_warm_planned &&
                             ep_admit_slot[selected->expert] != ERGO_EXPERT_CACHE_NO_SLOT &&
                             ep_admit_slot[selected->expert] < engine->ep_local_slots) ?
                                k3_engine_cache_slot(engine, ep_admit_slot[selected->expert]) :
                                engine->mzg2_prefill_output[buffer];
                        if (!mzg2_dest ||
                            !k3_mzg2_store_launch(
                                engine->mzg2_store, layer,
                                selected->expert,
                                engine->staging_host[buffer],
                                engine->staging_device[buffer],
                                selected->layout.read_bytes,
                                mzg2_dest,
                                engine->mzg2_errors_device + buffer,
                                engine->expert_stream,
                                error, error_size)) {
                            abort_prefill_io(engine);
                            if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                            return false;
                        }
                        base = (uint8_t *)mzg2_dest;
#ifdef MOONSHINE_ENABLE_FAULT_INJECT
                        if (ep_warm_planned &&
                            ep_admit_slot[selected->expert] != ERGO_EXPERT_CACHE_NO_SLOT &&
                            ep_admit_slot[selected->expert] < engine->ep_local_slots) {
                            const char *fi = getenv("MOONSHINE_EP_TEST_FAULT");
                            if (fi && strcmp(fi, "after_l1_write") == 0) {
                                (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                                (void)hipStreamSynchronize(engine->expert_stream);
                                engine_error(error, error_size,
                                             "injected fault after L1 write layer=%u expert=%u",
                                             layer, selected->expert);
                                abort_prefill_io(engine);
                                return false;
                            }
                            if (fi && strcmp(fi, "mid_wave_desync") == 0 && recv_guard.thread_active) {
                                (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                                (void)hipStreamSynchronize(engine->expert_stream);
                                engine_error(error, error_size,
                                             "injected fault mid-wave while recv active layer=%u wave=%u",
                                             layer, w);
                                abort_prefill_io(engine);
                                return false;
                            }
                            if (fi && strcmp(fi, "pthread_eagain_after_l1") == 0 &&
                                recv_guard.reply_pending && !recv_guard.thread_active &&
                                wave_has_l2_admit) {
                                (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                                (void)hipStreamSynchronize(engine->expert_stream);
                                engine_error(error, error_size,
                                             "injected fault after L1 write during sync fallback layer=%u wave=%u",
                                             layer, w);
                                abort_prefill_io(engine);
                                return false;
                            }
                        }
#endif
                    } else {
                        base =
                            (uint8_t *)engine->staging_device[buffer] +
                            (selected->layout.physical_start -
                             selected->layout.aligned_start);
                    }
                    if (!launch_prefill_expert_indexed(
                            engine, workspace, base, &selected->layout,
                            engine->prefill_csr_tokens_dev + csr_off[selected->expert],
                            engine->prefill_csr_outputs_dev + csr_off[selected->expert],
                            selected_count) ||
                        hipEventRecord(engine->prefill_slot_done[buffer],
                                       engine->expert_stream) != hipSuccess) {
                        engine_error(error, error_size,
                                     "layer-%u prefill expert %u launch failed",
                                     layer, selected->expert);
                        abort_prefill_io(engine);
                        if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                        return false;
                    }
                    prefill_add_host_subphase(
                        &stats->routed_expert_pipeline_seconds, pipe_start);
                    slot_has_event[buffer] = true;
                    slot_is_mzg2[buffer] = is_mzg2;
                    free_q[fq_tail++ % num_slots] = buffer;

                    if (next < r0_end) {
                        if (!submit_one_async()) {
                            abort_prefill_io(engine);
                            if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                            return false;
                        }
                    }
                    if (ep_r0_hit_next < ep_r0_hit_limit) {
                        if (!run_one_r0_hit()) return false;
                    }
                }
            }
            while (ep_r0_hit_next < ep_r0_hit_limit) {
                if (!run_one_r0_hit()) return false;
            }
            struct timespec tail_sync_start;
            clock_gettime(CLOCK_MONOTONIC, &tail_sync_start);
            if (hipStreamSynchronize(engine->expert_stream) != hipSuccess) {
                engine_error(error, error_size,
                             "layer-%u prefill async stream sync failed", layer);
                abort_prefill_io(engine);
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                return false;
            }
            prefill_add_host_subphase(
                &stats->routed_expert_pipeline_seconds, tail_sync_start);
            for (uint32_t s = 0u; s < num_slots; ++s) {
                if (slot_has_event[s] && slot_is_mzg2[s] &&
                    engine->mzg2_errors_host[s] != 0u) {
                    engine_error(error, error_size,
                                 "layer-%u MZG2 prefill integrity failure 0x%x",
                                 layer, engine->mzg2_errors_host[s]);
                    abort_prefill_io(engine);
                    if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                    return false;
                }
            }
        } else {
            /* Synchronous diagnostic path: preserves per-expert GPU event timing. */
            uint32_t next = r0_beg;
            k3_striped_io_req requests[K3_ENGINE_STREAM_QD];
            uint16_t initial = 0u;
            while (next < r0_end && initial < K3_ENGINE_STREAM_QD) {
                const k3_engine_expert_layout *layout = &layouts[next].layout;
                requests[initial] = make_expert_request(engine, initial, layout);
                requests[initial].user_data = next;
                next++;
                initial++;
            }
            struct timespec subphase_start;
            clock_gettime(CLOCK_MONOTONIC, &subphase_start);
            if (initial > 0u &&
                !k3_striped_io_submit_batch(
                    engine->staging_ring, requests, initial,
                    error, error_size)) {
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                return false;
            }
            while (ep_r0_hit_next < ep_r0_hit_limit &&
                   (r0_batch_count == 0u || ep_r0_hit_next < hit_wave_beg[w] + 2u)) {
                if (!run_one_r0_hit()) return false;
            }
            if (!k3_prefill_ring_timeline_update(
                    &diagnostics->ring,
                    prefill_monotonic_nanoseconds(),
                    k3_striped_io_inflight(engine->staging_ring))) {
                engine_error(error, error_size,
                             "layer-%u prefill ring submit timeline failed", layer);
                abort_prefill_io(engine);
                return false;
            }
            prefill_add_host_subphase(&stats->routed_submit_seconds, subphase_start);

            uint32_t completed = 0u;
            while (completed < r0_batch_count) {
                k3_striped_io_done completions[K3_ENGINE_STREAM_QD];
                uint16_t completion_count = 0u;
                clock_gettime(CLOCK_MONOTONIC, &subphase_start);
                if (!k3_striped_io_wait(
                        engine->staging_ring, completions,
                        K3_ENGINE_STREAM_QD, &completion_count,
                        error, error_size)) {
                    abort_prefill_io(engine);
                    return false;
                }
                if (!k3_prefill_ring_timeline_update(
                        &diagnostics->ring,
                        prefill_monotonic_nanoseconds(),
                        k3_striped_io_inflight(engine->staging_ring))) {
                    engine_error(error, error_size,
                                 "layer-%u prefill ring completion timeline failed", layer);
                    abort_prefill_io(engine);
                    return false;
                }
                prefill_add_host_subphase(&stats->routed_read_wait_seconds, subphase_start);
                k3_striped_io_req refills[K3_ENGINE_STREAM_QD];
                uint16_t refill_count = 0u;
                for (uint16_t completion = 0u;
                     completion < completion_count; completion++) {
                    const uint32_t index =
                        (uint32_t)completions[completion].user_data;
                    if (index < r0_beg || index >= r0_end) {
                        engine_error(error, error_size,
                                     "layer-%u prefill completion index %u is invalid",
                                     layer, index);
                        abort_prefill_io(engine);
                        return false;
                    }
                    const k3_prefill_expert_layout *selected = &layouts[index];
                    const uint16_t buffer = completions[completion].slot;
                    const uint64_t required =
                        expert_required_read_bytes(&selected->layout);
                    if (buffer >= K3_ENGINE_STREAM_QD ||
                        completions[completion].result < 0 ||
                        (uint64_t)completions[completion].result < required) {
                        engine_error(
                            error, error_size,
                            "layer-%u prefill expert %u read failed: buffer=%u result=%d required=%llu",
                            layer, selected->expert, buffer,
                            completions[completion].result,
                            (unsigned long long)required);
                        abort_prefill_io(engine);
                        return false;
                    }
                    stats->routed_physical_read_bytes +=
                        (uint64_t)completions[completion].result;
                    stats->expert_read_requests++;
                    const uint32_t selected_count = csr_cnt[selected->expert];
                    if (selected_count == 0u) {
                        engine_error(error, error_size,
                                     "layer-%u selected expert %u has no routes",
                                     layer, selected->expert);
                        abort_prefill_io(engine);
                        return false;
                    }
                    memcpy(workspace->expert_tokens_host,
                           engine->prefill_csr_tokens_host + csr_off[selected->expert],
                           (size_t)selected_count * sizeof(uint32_t));
                    memcpy(workspace->expert_outputs_host,
                           engine->prefill_csr_outputs_host + csr_off[selected->expert],
                           (size_t)selected_count * sizeof(uint32_t));
                    uint8_t *base = NULL;
                    if (selected->layout.codec == K3_ENGINE_EXPERT_MZG1) {
                        if (!decode_mzg_expert(
                                engine, &selected->layout, layer,
                                selected->expert, buffer,
                                engine->staging_host[buffer],
                                error, error_size)) {
                            abort_prefill_io(engine);
                            return false;
                        }
                        base = (uint8_t *)engine->staging_device[buffer];
                    } else if (selected->layout.codec == K3_ENGINE_EXPERT_MZG2) {
                        if (hipEventRecord(
                                engine->prefill_event[K3_PREFILL_EVENT_DECODER_START],
                                engine->expert_stream) != hipSuccess) {
                            engine_error(error, error_size,
                                         "layer-%u MZG2 prefill decoder-start event failed", layer);
                            abort_prefill_io(engine);
                            return false;
                        }
                        void *mzg2_dest =
                            (ep_warm_planned &&
                             ep_admit_slot[selected->expert] != ERGO_EXPERT_CACHE_NO_SLOT &&
                             ep_admit_slot[selected->expert] < engine->ep_local_slots) ?
                                k3_engine_cache_slot(engine, ep_admit_slot[selected->expert]) :
                                engine->mzg2_prefill_output[buffer];
                        const bool launched =
                            mzg2_dest &&
                            k3_mzg2_store_launch(
                                engine->mzg2_store, layer,
                                selected->expert,
                                engine->staging_host[buffer],
                                engine->staging_device[buffer],
                                selected->layout.read_bytes,
                                mzg2_dest,
                                engine->mzg2_errors_device + buffer,
                                engine->expert_stream,
                                error, error_size);
                        if (!launched ||
                            hipEventRecord(
                                engine->prefill_event[K3_PREFILL_EVENT_DECODER_END],
                                engine->expert_stream) != hipSuccess) {
                            abort_prefill_io(engine);
                            if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                            return false;
                        }
                        diagnostics->mzg2_launches++;
                        diagnostics->integrity_clears++;
                        base = (uint8_t *)mzg2_dest;
#ifdef MOONSHINE_ENABLE_FAULT_INJECT
                        if (ep_warm_planned &&
                            ep_admit_slot[selected->expert] != ERGO_EXPERT_CACHE_NO_SLOT &&
                            ep_admit_slot[selected->expert] < engine->ep_local_slots) {
                            const char *fi = getenv("MOONSHINE_EP_TEST_FAULT");
                            if (fi && strcmp(fi, "after_l1_write") == 0) {
                                (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                                (void)hipStreamSynchronize(engine->expert_stream);
                                engine_error(error, error_size,
                                             "injected fault after L1 write layer=%u expert=%u",
                                             layer, selected->expert);
                                abort_prefill_io(engine);
                                return false;
                            }
                            if (fi && strcmp(fi, "mid_wave_desync") == 0 && recv_guard.thread_active) {
                                (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                                (void)hipStreamSynchronize(engine->expert_stream);
                                engine_error(error, error_size,
                                             "injected fault mid-wave while recv active layer=%u wave=%u",
                                             layer, w);
                                abort_prefill_io(engine);
                                return false;
                            }
                            if (fi && strcmp(fi, "pthread_eagain_after_l1") == 0 &&
                                recv_guard.reply_pending && !recv_guard.thread_active &&
                                wave_has_l2_admit) {
                                (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                                (void)hipStreamSynchronize(engine->expert_stream);
                                engine_error(error, error_size,
                                             "injected fault after L1 write during sync fallback layer=%u wave=%u",
                                             layer, w);
                                abort_prefill_io(engine);
                                return false;
                            }
                        }
#endif
                    } else {
                        base =
                            (uint8_t *)engine->staging_device[buffer] +
                            (selected->layout.physical_start -
                             selected->layout.aligned_start);
                    }
                    clock_gettime(CLOCK_MONOTONIC, &subphase_start);
                    diagnostics->index_h2d_copies += 2u;
                    diagnostics->gathers++;
                    diagnostics->expert_gemms += 3u;
                    diagnostics->scatters++;
                    const bool expert_launched = launch_prefill_expert(
                        engine, workspace, base, &selected->layout, selected_count);
                    hipError_t synchronize_status = hipSuccess;
                    if (expert_launched) {
                        synchronize_status = hipStreamSynchronize(engine->expert_stream);
                        diagnostics->stream_synchronizes++;
                    }
                    if (!expert_launched || synchronize_status != hipSuccess) {
                        engine_error(error, error_size,
                                     "layer-%u prefill expert %u batch failed",
                                     layer, selected->expert);
                        abort_prefill_io(engine);
                        return false;
                    }
                    if (selected->layout.codec == K3_ENGINE_EXPERT_MZG2) {
                        double decoder_ms = 0.0;
                        if (!prefill_diagnostic_event_elapsed(
                                engine,
                                K3_PREFILL_EVENT_DECODER_START,
                                K3_PREFILL_EVENT_DECODER_END,
                                &decoder_ms, error, error_size)) {
                            abort_prefill_io(engine);
                            return false;
                        }
                        diagnostics->mzg2_decoder_gpu_ms += decoder_ms;
                        if (engine->mzg2_errors_host[buffer] != 0u) {
                            engine_error(error, error_size,
                                         "layer-%u MZG2 prefill expert %u integrity failure 0x%x",
                                         layer, selected->expert,
                                         engine->mzg2_errors_host[buffer]);
                            abort_prefill_io(engine);
                            return false;
                        }
                    }
                    prefill_add_host_subphase(
                        &stats->routed_expert_pipeline_seconds, subphase_start);
                    completed++;
                    if (next < r0_end) {
                        const k3_engine_expert_layout *layout = &layouts[next].layout;
                        refills[refill_count] = make_expert_request(engine, buffer, layout);
                        refills[refill_count].user_data = next;
                        next++;
                        refill_count++;
                    }
                }
                if (refill_count != 0u) {
                    clock_gettime(CLOCK_MONOTONIC, &subphase_start);
                    if (!k3_striped_io_submit_batch(
                            engine->staging_ring, refills, refill_count,
                            error, error_size)) {
                        abort_prefill_io(engine);
                        return false;
                    }
                    if (!k3_prefill_ring_timeline_update(
                            &diagnostics->ring,
                            prefill_monotonic_nanoseconds(),
                            k3_striped_io_inflight(engine->staging_ring))) {
                        engine_error(error, error_size,
                                     "layer-%u prefill ring refill timeline failed", layer);
                        abort_prefill_io(engine);
                        return false;
                    }
                    prefill_add_host_subphase(&stats->routed_submit_seconds, subphase_start);
                }
                if (ep_r0_hit_next < ep_r0_hit_limit) {
                    if (!run_one_r0_hit()) return false;
                }
            }
            while (ep_r0_hit_next < ep_r0_hit_limit) {
                if (!run_one_r0_hit()) return false;
            }
        }
        if (engine->k3_profile) engine->prof_prefill_r0_s += ep_now_s() - t_prof_pf_r0;

        if (r1_cnt > 0u) {
            const size_t out_bytes =
                (size_t)wave_r1_rows * K3_ENGINE_LATENT * sizeof(uint16_t);
            const double t_prof_pf_w = engine->k3_profile ? ep_now_s() : 0.0;
            bool recv_ok = false;
            if (recv_guard.thread_active) {
                (void)pthread_join(recv_guard.th, NULL);
                recv_guard.thread_active = false;
                recv_ok = recv_args.ok;
                if (!recv_ok && error && error_size) {
                    snprintf(error, error_size, "%s", recv_args.err);
                }
            } else {
                stats->ep_prefill_sync_fallbacks++;
                recv_ok = k3_tp_recv_all(engine->ep_conn.fd0, engine->ep_out_host,
                                         out_bytes, error, error_size);
            }
            if (!recv_ok) {
                /* Leave recv_guard.reply_pending=true so ~EpRecvGuard marks link desynced. */
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                return false;
            }
            recv_guard.reply_pending = false;
            if (engine->k3_profile) engine->prof_prefill_r1_wire_s += ep_now_s() - t_prof_pf_w;
            if (!k3_rocm_scatter_rows_bf16(
                    workspace->moe_scratch[M_EXPERT_OUTPUTS],
                    engine->ep_out_dev, engine->ep_out_ids_dev,
                    wave_r1_rows, K3_ENGINE_LATENT,
                    engine->expert_stream) ||
                (w + 1u < wave_count &&
                 hipStreamSynchronize(engine->expert_stream) != hipSuccess)) {
                engine_error(error, error_size,
                             "layer-%u EP=2 prefill wave-%u scatter failed", layer, w);
                if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
                return false;
            }
#ifdef MOONSHINE_ENABLE_FAULT_INJECT
            {
                const char *fi = getenv("MOONSHINE_EP_TEST_FAULT");
                if (fi && strcmp(fi, "after_l2_wave") == 0 && ep_warm_planned) {
                    bool had_l2_admit = false;
                    for (uint32_t ti = r1_beg; ti < r1_wave_end[w]; ++ti) {
                        if (ep_r1_tasks[ti].flags & K3_TP_MOE_TASK_ADMIT_L2) {
                            had_l2_admit = true;
                            break;
                        }
                    }
                    if (had_l2_admit) {
                        (void)unsetenv("MOONSHINE_EP_TEST_FAULT");
                        (void)hipStreamSynchronize(engine->expert_stream);
                        engine_error(error, error_size,
                                     "injected fault after completed L2 wave layer=%u wave=%u",
                                     layer, w);
                        ergo_expert_cache_abort(engine->ep_tiered_cache);
                        return false;
                    }
                }
            }
#endif
        }
    }

    if (diagnostics &&
        !k3_prefill_ring_timeline_finish(
            &diagnostics->ring,
            prefill_monotonic_nanoseconds())) {
        engine_error(error, error_size,
                     "layer-%u prefill ring timeline finish failed",
                     layer);
        abort_prefill_io(engine);
        return false;
    }
    if (k3_striped_io_inflight(
            engine->staging_ring) != 0u) {
        engine_error(error, error_size,
                     "layer-%u retained prefill reads",
                     layer);
        abort_prefill_io(engine);
        return false;
    }
    const uint32_t layer_r0_reads = stats->expert_read_requests - requests_before;
    if (layer_r0_reads != layout_count ||
        stats->routed_physical_read_bytes - bytes_before !=
            expected_physical_bytes ||
        ep_r0_hit_count + layer_l2_hits + layer_r0_reads + layer_r1_reads !=
            layer_unique_experts) {
        if (ep_warm_planned) ergo_expert_cache_abort(engine->ep_tiered_cache);
        engine_error(
            error, error_size,
            "layer-%u selected-read ledger mismatch: "
            "r0=%u/%u bytes=%llu/%llu ledger=%u+%u+%u+%u/%u",
            layer,
            layer_r0_reads,
            layout_count,
            (unsigned long long)(
                stats->routed_physical_read_bytes - bytes_before),
            (unsigned long long)expected_physical_bytes,
            ep_r0_hit_count, layer_l2_hits, layer_r0_reads, layer_r1_reads,
            layer_unique_experts);
        return false;
    }
    stats->ep_l1_hit_experts += ep_r0_hit_count;
    stats->ep_l2_hit_experts += layer_l2_hits;
    stats->ep_r1_read_requests += layer_r1_reads;
    stats->ep_r1_physical_read_bytes += layer_r1_bytes;
    if (ep_r1_task_count > 0u) {
        stats->ep_wave_count += wave_count;
    }
    if (ep_warm_planned) {
        const uint16_t cache_layer = (uint16_t)(layer - 1u);
        if (!ergo_expert_cache_commit(engine->ep_tiered_cache, error, error_size)) {
            return false;
        }
        /* Rank-1 ADMIT_L2 tasks already completed synchronously before fd0 returned! */
        for (uint32_t e = 0u; e < K3_ENGINE_EXPERTS; ++e) {
            if (ep_admit_slot[e] != ERGO_EXPERT_CACHE_NO_SLOT &&
                ep_admit_slot[e] >= engine->ep_local_slots) {
                if (ep_r1_admit_queued[e]) {
                    ergo_expert_cache_complete_remote_fill(
                        engine->ep_tiered_cache, ep_admit_slot[e],
                        cache_layer, (uint16_t)e);
                } else {
                    ergo_expert_cache_cancel_remote_fill(
                        engine->ep_tiered_cache, ep_admit_slot[e]);
                }
            }
        }
    }
    return true;
}

static bool prefill_routed_layer(
        k3_engine *engine,
        k3_prefill_workspace *workspace,
        uint32_t layer,
        uint32_t position,
        const void *input,
        void *output,
        k3_prefill_projection_backend backend,
        k3_engine_prefill_stats *stats,
        char *error,
        size_t error_size) {
#define PREFILL_LAYER_WEIGHT(variable, suffix)                              \
    const k3_static_weight *variable = required_layer_weight(               \
        engine, layer, suffix, error, error_size);                           \
    if (!variable) return false
    PREFILL_LAYER_WEIGHT(
        self_res_norm, "self_attention_res_norm.weight");
    PREFILL_LAYER_WEIGHT(
        self_res_proj, "self_attention_res_proj.weight");
    PREFILL_LAYER_WEIGHT(input_norm, "input_layernorm.weight");
    PREFILL_LAYER_WEIGHT(mlp_res_norm, "mlp_res_norm.weight");
    PREFILL_LAYER_WEIGHT(mlp_res_proj, "mlp_res_proj.weight");
    PREFILL_LAYER_WEIGHT(
        post_norm, "post_attention_layernorm.weight");
    PREFILL_LAYER_WEIGHT(
        router_bias,
        "block_sparse_moe.gate.e_score_correction_bias");
    PREFILL_LAYER_WEIGHT(
        router_weight, "block_sparse_moe.gate.weight");
    PREFILL_LAYER_WEIGHT(
        routed_down,
        "block_sparse_moe.routed_expert_down_proj.weight");
    PREFILL_LAYER_WEIGHT(
        routed_norm,
        "block_sparse_moe.routed_expert_norm.weight");
    PREFILL_LAYER_WEIGHT(
        routed_up,
        "block_sparse_moe.routed_expert_up_proj.weight");
    PREFILL_LAYER_WEIGHT(
        shared_down,
        "block_sparse_moe.shared_experts.down_proj.weight");
    PREFILL_LAYER_WEIGHT(
        shared_gate,
        "block_sparse_moe.shared_experts.gate_proj.weight");
    PREFILL_LAYER_WEIGHT(
        shared_up,
        "block_sparse_moe.shared_experts.up_proj.weight");
#undef PREFILL_LAYER_WEIGHT
    const uint32_t tokens = workspace->token_count;
    const bool diagnostics_enabled =
        engine->prefill_diagnostics_active;
    k3_engine_prefill_stats diagnostics_before;
    k3_prefill_layer_diagnostics diagnostics;
    if (diagnostics_enabled) {
        diagnostics_before = *stats;
        memset(&diagnostics, 0, sizeof(diagnostics));
        diagnostics.layer = layer;
        diagnostics.tokens = tokens;
        if (hipEventRecord(
                engine->prefill_event[
                    K3_PREFILL_EVENT_DEFAULT_START],
                NULL) != hipSuccess) {
            engine_error(
                error, error_size,
                "layer-%u prefill default-start event failed",
                layer);
            return false;
        }
    }
    const uint32_t pre_attention_blocks =
        (layer + 11u) / 12u;
    const bool block_boundary = layer % 12u == 0u;
    const uint64_t hidden_bytes =
        (uint64_t)K3_ENGINE_HIDDEN * sizeof(uint16_t);
    struct timespec phase_start;
    struct timespec phase_end;
    clock_gettime(CLOCK_MONOTONIC, &phase_start);

    if (!k3_rocm_attn_res_bf16(
            workspace->scratch[S_MLP_INPUT], input,
            workspace->attn_res_blocks,
            self_res_norm->data, self_res_proj->data,
            tokens, 8u, pre_attention_blocks,
            K3_ENGINE_HIDDEN, 1e-5f, NULL)) {
        engine_error(error, error_size,
                     "layer-%u prefill pre-attention "
                     "AttnRes failed", layer);
        return false;
    }
    if (block_boundary) {
        for (uint32_t token = 0u;
             token < tokens; token++) {
            hipError_t status = hipMemcpyAsync(
                prefill_slice(
                    workspace->attn_res_blocks,
                    token * 8u + pre_attention_blocks,
                    K3_ENGINE_HIDDEN),
                prefill_const_slice(
                    input, token, K3_ENGINE_HIDDEN),
                hidden_bytes,
                hipMemcpyDeviceToDevice, NULL);
            if (status != hipSuccess) {
                engine_error(
                    error, error_size,
                    "layer-%u prefill block save failed: %s",
                    layer, hipGetErrorString(status));
                return false;
            }
        }
    }
    if (!k3_rocm_rms_norm_bf16(
            workspace->scratch[S_NORM],
            workspace->scratch[S_MLP_INPUT],
            input_norm->data, tokens,
            K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !prefill_attention(
            engine, workspace, layer, position,
            workspace->scratch[S_NORM],
            workspace->scratch[S_ATTENTION],
            backend, stats, error, error_size)) {
        return false;
    }
    if (block_boundary) {
        hipError_t status = hipMemcpyAsync(
            workspace->scratch[S_MLP_OUTPUT],
            workspace->scratch[S_ATTENTION],
            (uint64_t)tokens * hidden_bytes,
            hipMemcpyDeviceToDevice, NULL);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "layer-%u prefill boundary copy "
                         "failed: %s", layer,
                         hipGetErrorString(status));
            return false;
        }
    } else if (!k3_rocm_add_bf16(
                   workspace->scratch[S_MLP_OUTPUT],
                   input,
                   workspace->scratch[S_ATTENTION],
                   (uint64_t)tokens *
                       K3_ENGINE_HIDDEN, NULL)) {
        engine_error(error, error_size,
                     "layer-%u prefill attention residual "
                     "failed", layer);
        return false;
    }
    hipError_t status = hipStreamSynchronize(NULL);
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "layer-%u prefill attention timing "
                     "sync failed: %s", layer,
                     hipGetErrorString(status));
        return false;
    }
    if (diagnostics_enabled) {
        diagnostics.stream_synchronizes++;
    }
    clock_gettime(CLOCK_MONOTONIC, &phase_end);
    const double attention_seconds =
        elapsed_seconds(phase_start, phase_end);
    stats->attention_seconds += attention_seconds;
    if (layer % 4u == 3u || layer == 92u) {
        stats->mla_attention_seconds +=
            attention_seconds;
    } else {
        stats->kda_attention_seconds +=
            attention_seconds;
    }
    clock_gettime(CLOCK_MONOTONIC, &phase_start);

    if (!k3_rocm_attn_res_bf16(
            workspace->scratch[S_MLP_INPUT],
            workspace->scratch[S_MLP_OUTPUT],
            workspace->attn_res_blocks,
            mlp_res_norm->data, mlp_res_proj->data,
            tokens, 8u,
            pre_attention_blocks +
                (block_boundary ? 1u : 0u),
            K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_rocm_rms_norm_bf16(
            workspace->scratch[S_POST_NORM],
            workspace->scratch[S_MLP_INPUT],
            post_norm->data, tokens,
            K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_rocm_bf16_gemm_f32(
            workspace->moe_scratch[M_LOGITS],
            router_weight->data,
            workspace->scratch[S_POST_NORM],
            tokens, K3_ENGINE_EXPERTS,
            K3_ENGINE_HIDDEN, NULL) ||
        !k3_rocm_router_topk_f32_batch(
            workspace->route_ids_device,
            workspace->route_weights_device,
            workspace->moe_scratch[M_LOGITS],
            router_bias->data, tokens,
            K3_ENGINE_EXPERTS, K3_ENGINE_TOP_K,
            1.0f, NULL)) {
        engine_error(error, error_size,
                     "layer-%u prefill router failed", layer);
        return false;
    }
    status = hipStreamSynchronize(NULL);
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "layer-%u prefill router sync failed: %s",
                     layer, hipGetErrorString(status));
        return false;
    }
    if (diagnostics_enabled) {
        diagnostics.stream_synchronizes++;
    }
    const uint64_t route_count =
        (uint64_t)tokens * K3_ENGINE_TOP_K;
    status = hipMemcpy(
        workspace->route_ids_host,
        workspace->route_ids_device,
        route_count * sizeof(uint32_t),
        hipMemcpyDeviceToHost);
    if (status == hipSuccess) {
        status = hipMemcpy(
            workspace->route_weights_host,
            workspace->route_weights_device,
            route_count * sizeof(float),
            hipMemcpyDeviceToHost);
    }
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "layer-%u prefill route copy failed: %s",
                     layer, hipGetErrorString(status));
        return false;
    }
    if (engine->ep_enabled && engine->ep_link_desynced) {
        engine_error(error, error_size,
                     "layer-%u EP=2 peer link desynced after prior failure; reset or recreate engine",
                     layer);
        return false;
    }
    bool selected_experts[K3_ENGINE_EXPERTS] = { false };
    uint32_t unique_experts = 0u;
    for (uint32_t route = 0u;
         route < tokens * K3_ENGINE_TOP_K; route++) {
        if (workspace->route_ids_host[route] >=
            K3_ENGINE_EXPERTS) {
            engine_error(error, error_size,
                         "layer-%u prefill route %u is invalid",
                         layer,
                         workspace->route_ids_host[route]);
            return false;
        }
        const uint32_t expert = workspace->route_ids_host[route];
        if (!selected_experts[expert]) {
            selected_experts[expert] = true;
            unique_experts++;
        }
    }
    stats->selected_expert_routes +=
        (uint64_t)tokens * K3_ENGINE_TOP_K;
    if (stats->unique_experts_across_layers == 0u ||
        unique_experts < stats->min_unique_experts_per_layer) {
        stats->min_unique_experts_per_layer = unique_experts;
    }
    if (unique_experts > stats->max_unique_experts_per_layer) {
        stats->max_unique_experts_per_layer = unique_experts;
    }
    stats->unique_experts_across_layers += unique_experts;
    if (diagnostics_enabled) {
        diagnostics.unique_experts = unique_experts;
    }
    clock_gettime(CLOCK_MONOTONIC, &phase_end);
    stats->router_seconds +=
        elapsed_seconds(phase_start, phase_end);
    clock_gettime(CLOCK_MONOTONIC, &phase_start);
    if (diagnostics_enabled &&
        (hipEventRecord(
             engine->prefill_event[
                 K3_PREFILL_EVENT_EXPERT_START],
             engine->expert_stream) != hipSuccess ||
         hipEventRecord(
             engine->prefill_event[
                 K3_PREFILL_EVENT_SHARED_START],
             engine->shared_stream) != hipSuccess)) {
        engine_error(
            error, error_size,
            "layer-%u prefill stream-start event failed",
            layer);
        return false;
    }

    if (!k3_static_weight_gemm_bf16(
            routed_down,
            workspace->moe_scratch[M_LATENT],
            workspace->scratch[S_POST_NORM],
            tokens, engine->expert_stream) ||
        !k3_static_weight_gemm_bf16(
            shared_gate,
            workspace->moe_scratch[M_SHARED_GATE],
            workspace->scratch[S_POST_NORM],
            tokens, engine->shared_stream) ||
        !k3_static_weight_gemm_bf16(
            shared_up,
            workspace->moe_scratch[M_SHARED_UP],
            workspace->scratch[S_POST_NORM],
            tokens, engine->shared_stream) ||
        !k3_rocm_situ_bf16(
            workspace->moe_scratch[M_SHARED_ACTIVATION],
            workspace->moe_scratch[M_SHARED_GATE],
            workspace->moe_scratch[M_SHARED_UP],
            (uint64_t)tokens *
                K3_ENGINE_SHARED_HIDDEN,
            4.0f, 25.0f, engine->shared_stream) ||
        !k3_static_weight_gemm_bf16(
            shared_down,
            workspace->moe_scratch[M_SHARED_OUTPUT],
            workspace->moe_scratch[M_SHARED_ACTIVATION],
            tokens, engine->shared_stream)) {
        engine_error(error, error_size,
                     "layer-%u prefill static MoE failed",
                     layer);
        return false;
    }
    if (diagnostics_enabled &&
        hipEventRecord(
            engine->prefill_event[
                K3_PREFILL_EVENT_SHARED_END],
            engine->shared_stream) != hipSuccess) {
        engine_error(
            error, error_size,
            "layer-%u prefill shared-end event failed",
            layer);
        return false;
    }
    status = hipMemsetAsync(
        workspace->moe_scratch[M_EXPERT_OUTPUTS], 0,
        (uint64_t)tokens * K3_ENGINE_TOP_K *
            K3_ENGINE_LATENT * sizeof(uint16_t),
        engine->expert_stream);
    if (status != hipSuccess ||
        !prefill_stream_routed_layer(
            engine, workspace, layer, stats,
            diagnostics_enabled ? &diagnostics : NULL,
            error, error_size)) {
        return false;
    }
    if (diagnostics_enabled &&
        hipEventRecord(
            engine->prefill_event[
                K3_PREFILL_EVENT_EXPERT_END],
            engine->expert_stream) != hipSuccess) {
        engine_error(
            error, error_size,
            "layer-%u prefill expert-end event failed",
            layer);
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &phase_end);
    stats->routed_stream_seconds +=
        elapsed_seconds(phase_start, phase_end);
    clock_gettime(CLOCK_MONOTONIC, &phase_start);

    status = hipStreamSynchronize(engine->expert_stream);
    if (status != hipSuccess ||
        !k3_rocm_weighted_sum_bf16_batch(
            workspace->moe_scratch[M_ROUTED],
            workspace->moe_scratch[M_EXPERT_OUTPUTS],
            workspace->route_weights_device,
            tokens, K3_ENGINE_TOP_K,
            K3_ENGINE_LATENT, NULL) ||
        !k3_rocm_rms_norm_bf16(
            workspace->moe_scratch[M_ROUTED_NORM],
            workspace->moe_scratch[M_ROUTED],
            routed_norm->data, tokens,
            K3_ENGINE_LATENT, 1e-5f, NULL) ||
        !k3_static_weight_gemm_bf16(
            routed_up,
            workspace->moe_scratch[M_ROUTED_FULL],
            workspace->moe_scratch[M_ROUTED_NORM],
            tokens, NULL)) {
        engine_error(error, error_size,
                     "layer-%u prefill routed MoE tail failed",
                     layer);
        return false;
    }
    if (diagnostics_enabled) {
        diagnostics.stream_synchronizes++;
        if (!prefill_diagnostic_event_elapsed(
                engine,
                K3_PREFILL_EVENT_EXPERT_START,
                K3_PREFILL_EVENT_EXPERT_END,
                &diagnostics.expert_span_ms,
                error, error_size)) {
            return false;
        }
    }
    status = hipStreamSynchronize(engine->shared_stream);
    if (status != hipSuccess ||
        !k3_rocm_add_bf16(
            workspace->scratch[S_ATTENTION],
            workspace->moe_scratch[M_ROUTED_FULL],
            workspace->moe_scratch[M_SHARED_OUTPUT],
            (uint64_t)tokens * K3_ENGINE_HIDDEN,
            NULL) ||
        !k3_rocm_add_bf16(
            output,
            workspace->scratch[S_MLP_OUTPUT],
            workspace->scratch[S_ATTENTION],
            (uint64_t)tokens * K3_ENGINE_HIDDEN,
            NULL)) {
        engine_error(error, error_size,
                     "layer-%u prefill final residual failed",
                     layer);
        return false;
    }
    if (diagnostics_enabled) {
        diagnostics.stream_synchronizes++;
        if (!prefill_diagnostic_event_elapsed(
                engine,
                K3_PREFILL_EVENT_SHARED_START,
                K3_PREFILL_EVENT_SHARED_END,
                &diagnostics.shared_span_ms,
                error, error_size)) {
            return false;
        }
        if (hipEventRecord(
                engine->prefill_event[
                    K3_PREFILL_EVENT_DEFAULT_END],
                NULL) != hipSuccess) {
            engine_error(
                error, error_size,
                "layer-%u prefill default-end event failed",
                layer);
            return false;
        }
    }
    status = hipStreamSynchronize(NULL);
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "layer-%u prefill MoE-tail timing "
                     "sync failed: %s", layer,
                     hipGetErrorString(status));
        return false;
    }
    if (diagnostics_enabled) {
        diagnostics.stream_synchronizes++;
        if (!prefill_diagnostic_event_elapsed(
                engine,
                K3_PREFILL_EVENT_DEFAULT_START,
                K3_PREFILL_EVENT_DEFAULT_END,
                &diagnostics.default_span_ms,
                error, error_size)) {
            return false;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &phase_end);
    stats->moe_tail_seconds +=
        elapsed_seconds(phase_start, phase_end);
    if (diagnostics_enabled) {
        diagnostics.read_requests =
            stats->expert_read_requests -
                diagnostics_before.expert_read_requests;
        diagnostics.physical_read_bytes =
            stats->routed_physical_read_bytes -
                diagnostics_before.routed_physical_read_bytes;
        diagnostics.attention_seconds =
            stats->attention_seconds -
                diagnostics_before.attention_seconds;
        diagnostics.router_seconds =
            stats->router_seconds -
                diagnostics_before.router_seconds;
        diagnostics.routed_stream_seconds =
            stats->routed_stream_seconds -
                diagnostics_before.routed_stream_seconds;
        diagnostics.read_wait_seconds =
            stats->routed_read_wait_seconds -
                diagnostics_before.routed_read_wait_seconds;
        diagnostics.submit_seconds =
            stats->routed_submit_seconds -
                diagnostics_before.routed_submit_seconds;
        diagnostics.index_seconds =
            stats->routed_index_seconds -
                diagnostics_before.routed_index_seconds;
        diagnostics.expert_pipeline_seconds =
            stats->routed_expert_pipeline_seconds -
                diagnostics_before.routed_expert_pipeline_seconds;
        diagnostics.moe_tail_seconds =
            stats->moe_tail_seconds -
                diagnostics_before.moe_tail_seconds;
        if (!write_prefill_diagnostics_layer(
                engine, &diagnostics, error, error_size)) {
            return false;
        }
    }
    return true;
}

static bool k3_engine_plan_prefill_for_remaining(
        const k3_engine *engine,
        uint32_t token_count,
        uint32_t context_remaining,
        k3_prefill_cache_lease lease,
        k3_prefill_projection_backend backend,
        k3_prefill_plan *plan,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !engine->causal_state_valid || !plan ||
        engine->decoded_layers != 0u ||
        context_remaining > engine->context ||
        (backend != K3_PREFILL_PROJECTION_DEFAULT &&
         backend !=
             K3_PREFILL_PROJECTION_KDA_DEQUANT_BLAS_EXPERIMENT)) {
        engine_error(error, error_size,
                     "invalid K3 engine prefill-plan request");
        return false;
    }
    uint64_t auxiliary_workspace_bytes = 0u;
    if (backend ==
        K3_PREFILL_PROJECTION_KDA_DEQUANT_BLAS_EXPERIMENT) {
        const k3_static_weight *probe =
            k3_static_store_find(
                engine->static_store,
                "language_model.model.layers.1."
                "self_attn.q_proj.weight");
        if (!probe ||
            probe->kind != K3_STATIC_WEIGHT_Q8_128) {
            engine_error(
                error, error_size,
                "KDA dequant/BLAS prefill experiment "
                "requires Q8 static projections");
            return false;
        }
        auxiliary_workspace_bytes =
            K3_ENGINE_KDA_DEQUANT_WORKSPACE_BYTES;
    }
    if (engine->ep_enabled) {
        /* EP=2 never borrows L1 expert-cache storage for prefill scratch and
         * caps each range chunk to the negotiated peer token limit. Plan the
         * exact dedicated workspace + host reserve checked at runtime. */
        lease = K3_PREFILL_CACHE_RETAIN;
        const uint32_t ep_max_tok =
            engine->ep_max_prefill_tokens ? engine->ep_max_prefill_tokens : 8192u;
        if (token_count > ep_max_tok) {
            engine_error(error, error_size,
                         "K3 EP=2 prefill chunk %u exceeds negotiated max %u tokens",
                         token_count, ep_max_tok);
            return false;
        }
    }
    if (!k3_prefill_plan_build_with_aux_workspace(
            &engine->model, token_count,
            context_remaining,
            engine->experts_per_layer,
            engine->staging_slots, lease,
            auxiliary_workspace_bytes,
            plan, error, error_size)) {
        return false;
    }
    if (engine->ep_enabled) {
        uint64_t available = 0u;
        uint64_t cma_free = 0u;
        const bool memory_known = host_memory_bytes(&available, &cma_free);
        const bool reserve_fits =
            cma_free <= UINT64_MAX - K3_ENGINE_HOST_GUARD_BYTES;
        const uint64_t reserve = reserve_fits ?
            cma_free + K3_ENGINE_HOST_GUARD_BYTES :
            UINT64_MAX;
        const bool retain_fits =
            memory_known && reserve_fits &&
            plan->new_device_bytes <= UINT64_MAX - reserve &&
            available >= plan->new_device_bytes + reserve;
        if (!retain_fits) {
            engine_error(
                error, error_size,
                "K3 EP=2 prefill requires dedicated workspace "
                "(MemAvailable %.3f GiB, needed %.3f GiB + reserve %.3f GiB)",
                (double)available / 1073741824.0,
                (double)plan->new_device_bytes / 1073741824.0,
                (double)reserve / 1073741824.0);
            return false;
        }
    }
    return true;
}

extern "C" bool k3_engine_plan_prefill_with_projection_backend(
        const k3_engine *engine,
        uint32_t token_count,
        k3_prefill_cache_lease lease,
        k3_prefill_projection_backend backend,
        k3_prefill_plan *plan,
        char *error,
        size_t error_size) {
    if (!engine || engine->token_position > engine->context) {
        if (error && error_size) {
            engine_error(error, error_size,
                         "invalid K3 engine prefill-plan request");
        }
        return false;
    }
    return k3_engine_plan_prefill_for_remaining(
        engine, token_count,
        engine->context - engine->token_position,
        lease, backend, plan, error, error_size);
}

extern "C" bool k3_engine_plan_prefill(
        const k3_engine *engine,
        uint32_t token_count,
        k3_prefill_cache_lease lease,
        k3_prefill_plan *plan,
        char *error,
        size_t error_size) {
    return k3_engine_plan_prefill_with_projection_backend(
        engine, token_count, lease,
        K3_PREFILL_PROJECTION_DEFAULT,
        plan, error, error_size);
}

extern "C" bool k3_engine_plan_reset_prefill(
        const k3_engine *engine,
        uint32_t token_count,
        bool clear_expert_cache,
        k3_prefill_projection_backend backend,
        k3_prefill_plan *plan,
        char *error,
        size_t error_size) {
    if (!engine) {
        if (error && error_size) {
            engine_error(error, error_size,
                         "invalid K3 reset-prefill plan request");
        }
        return false;
    }
    return k3_engine_plan_prefill_for_remaining(
        engine, token_count, engine->context,
        clear_expert_cache ?
            K3_PREFILL_CACHE_BORROW_COLD_WORKSPACE :
            K3_PREFILL_CACHE_BORROW_WARM_WORKSPACE,
        backend, plan, error, error_size);
}

static bool k3_engine_forward_range_impl(
        k3_engine *engine,
        const uint32_t *input_tokens,
        uint32_t token_count,
        k3_prefill_projection_backend backend,
        uint32_t *next_token,
        float *token_value,
        k3_engine_prefill_stats *stats,
        k3_engine_prefill_progress_callback progress_callback,
        void *progress_data,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (stats) memset(stats, 0, sizeof(*stats));
    if (!engine || !input_tokens || !next_token ||
        token_count < 2u ||
        engine->staging_slots < K3_ENGINE_TOP_K ||
        (backend != K3_PREFILL_PROJECTION_DEFAULT &&
         backend !=
             K3_PREFILL_PROJECTION_KDA_DEQUANT_BLAS_EXPERIMENT)) {
        engine_error(error, error_size,
                     "invalid K3 token-range request");
        return false;
    }
    if (engine->ep_enabled && engine->ep_link_desynced) {
        engine_error(error, error_size,
                     "EP=2 peer link desynced after prior failure; reset or recreate engine");
        return false;
    }
    if (!engine->causal_state_valid ||
        engine->decoded_layers != 0u ||
        engine->token_position > engine->context ||
        token_count >
            engine->context - engine->token_position) {
        engine_error(error, error_size,
                     "invalid K3 token-range request");
        return false;
    }
    k3_expert_cache_stats cache_stats;
    k3_expert_cache_get_stats(
        engine->cache_policy, &cache_stats);
    k3_prefill_cache_lease lease =
        (!engine->ep_enabled &&
         engine->token_position == 0u &&
         cache_stats.accesses == 0u) ?
            K3_PREFILL_CACHE_BORROW_COLD_WORKSPACE :
            K3_PREFILL_CACHE_RETAIN;
    k3_prefill_plan plan;
    if (!k3_engine_plan_prefill_with_projection_backend(
            engine, token_count, lease, backend,
            &plan, error, error_size)) {
        return false;
    }
    if (lease == K3_PREFILL_CACHE_RETAIN) {
        uint64_t available = 0u;
        uint64_t cma_free = 0u;
        const bool memory_known =
            host_memory_bytes(&available, &cma_free);
        const bool reserve_fits =
            cma_free <= UINT64_MAX -
                K3_ENGINE_HOST_GUARD_BYTES;
        const uint64_t reserve = reserve_fits ?
            cma_free + K3_ENGINE_HOST_GUARD_BYTES :
            UINT64_MAX;
        const bool retain_fits =
            memory_known && reserve_fits &&
            plan.new_device_bytes <= UINT64_MAX - reserve &&
            available >= plan.new_device_bytes + reserve;
        if (!retain_fits) {
            if (engine->ep_enabled) {
                engine_error(
                    error, error_size,
                    "K3 EP=2 prefill requires dedicated workspace "
                    "(MemAvailable %.3f GiB, needed %.3f GiB + reserve %.3f GiB)",
                    (double)available / 1073741824.0,
                    (double)plan.new_device_bytes / 1073741824.0,
                    (double)reserve / 1073741824.0);
                return false;
            }
            lease = K3_PREFILL_CACHE_BORROW_WARM_WORKSPACE;
            if (!k3_engine_plan_prefill_with_projection_backend(
                    engine, token_count, lease, backend,
                    &plan, error, error_size)) {
                return false;
            }
            const uint32_t first_slot = (uint32_t)(
                plan.retained_cache_bytes /
                    K3_ENGINE_EXPERT_BYTES);
            const uint32_t borrowed_slots = (uint32_t)(
                plan.borrowed_cache_bytes /
                    K3_ENGINE_EXPERT_BYTES);
            /*
             * Range prefill streams routed weights directly and never plans
             * decode-cache admissions. The workspace is destroyed before
             * token decode resumes, so invalidating these mappings makes the
             * borrowed physical range exclusive for the complete loan.
             */
            if (!k3_expert_cache_invalidate_slots(
                    engine->cache_policy,
                    first_slot, borrowed_slots,
                    error, error_size)) {
                return false;
            }
        }
    }
    k3_prefill_workspace workspace;
    if (!prefill_workspace_create(
            engine, &workspace, &plan, lease,
            error, error_size)) {
        return false;
    }
    if (!begin_prefill_diagnostics_capture(
            engine, error, error_size)) {
        prefill_workspace_destroy(&workspace);
        return false;
    }
    k3_engine_prefill_stats measured;
    memset(&measured, 0, sizeof(measured));
    if (lease == K3_PREFILL_CACHE_BORROW_WARM_WORKSPACE) {
        measured.warm_cache_workspace_bytes =
            plan.borrowed_cache_bytes;
    }
    struct timespec start;
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    const uint32_t position = engine->token_position;
    struct timespec phase_start;
    struct timespec phase_end;
    clock_gettime(CLOCK_MONOTONIC, &phase_start);
    bool ok = prefill_layer0(
        engine, &workspace, position,
        input_tokens, error, error_size,
        &measured.embedding_physical_read_bytes);
    if (ok) {
        const hipError_t status = hipStreamSynchronize(NULL);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "K3 prefill layer-0 timing sync "
                         "failed: %s",
                         hipGetErrorString(status));
            ok = false;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &phase_end);
    measured.layer0_seconds =
        elapsed_seconds(phase_start, phase_end);
    if (ok && progress_callback &&
        !progress_callback(1u, K3_ENGINE_LAYERS, progress_data)) {
        engine_error(
            error, error_size,
            "K3 prefill stopped after completed layer 1");
        ok = false;
    }
    void *input = workspace.hidden[1];
    void *output = workspace.hidden[0];
    for (uint32_t layer = 1u;
         ok && layer < K3_ENGINE_LAYERS; layer++) {
        ok = prefill_routed_layer(
            engine, &workspace, layer, position,
            input, output, backend, &measured,
            error, error_size);
        if (ok) {
            measured.routed_layer_sweeps++;
            void *swap = input;
            input = output;
            output = swap;
            if (progress_callback &&
                !progress_callback(
                    layer + 1u, K3_ENGINE_LAYERS,
                    progress_data)) {
                engine_error(
                    error, error_size,
                    "K3 prefill stopped after completed layer %u",
                    layer + 1u);
                ok = false;
            }
        }
    }
    if (ok &&
        (measured.routed_layer_sweeps !=
             plan.routed_layer_sweeps ||
         measured.expert_read_requests >
             plan.expert_read_requests ||
         measured.routed_physical_read_bytes >
             plan.routed_store_physical_read_bytes ||
         (uint64_t)measured.ep_l1_hit_experts +
             (uint64_t)measured.ep_l2_hit_experts +
             (uint64_t)measured.expert_read_requests +
             (uint64_t)measured.ep_r1_read_requests !=
             measured.unique_experts_across_layers)) {
        engine_error(
            error, error_size,
            "K3 prefill I/O ledger violation: "
            "sweeps %u/%u requests %u/%u bytes %llu/%llu "
            "reconcile=%llu/%llu (l1=%u l2=%u r0=%u r1=%u)",
            measured.routed_layer_sweeps,
            plan.routed_layer_sweeps,
            measured.expert_read_requests,
            plan.expert_read_requests,
            (unsigned long long)
                measured.routed_physical_read_bytes,
            (unsigned long long)
                plan.routed_store_physical_read_bytes,
            (unsigned long long)((uint64_t)measured.ep_l1_hit_experts +
                                 (uint64_t)measured.ep_l2_hit_experts +
                                 (uint64_t)measured.expert_read_requests +
                                 (uint64_t)measured.ep_r1_read_requests),
            (unsigned long long)measured.unique_experts_across_layers,
            measured.ep_l1_hit_experts,
            measured.ep_l2_hit_experts,
            measured.expert_read_requests,
            measured.ep_r1_read_requests);
        ok = false;
    }
    if (ok && engine->ep_enabled && engine->k3_profile) {
        fprintf(stderr,
                "[k3-ep2-prefill] tokens=%u waves=%u unique=%llu "
                "(l1=%u l2=%u r0_nvme=%u r1_nvme=%u) "
                "bytes=(r0=%.2fGiB r1=%.2fGiB)\n",
                token_count, measured.ep_wave_count,
                (unsigned long long)measured.unique_experts_across_layers,
                measured.ep_l1_hit_experts, measured.ep_l2_hit_experts,
                measured.expert_read_requests, measured.ep_r1_read_requests,
                (double)measured.routed_physical_read_bytes / 1073741824.0,
                (double)measured.ep_r1_physical_read_bytes / 1073741824.0);
    }
    const uint32_t last = token_count - 1u;
    clock_gettime(CLOCK_MONOTONIC, &phase_start);
    if (ok) {
        hipError_t status = hipMemcpyAsync(
            engine->token_buffer[0],
            prefill_const_slice(
                input, last, K3_ENGINE_HIDDEN),
            (uint64_t)K3_ENGINE_HIDDEN *
                sizeof(uint16_t),
            hipMemcpyDeviceToDevice, NULL);
        for (uint32_t block = 0u;
             status == hipSuccess && block < 8u; block++) {
            status = hipMemcpyAsync(
                prefill_slice(
                    engine->attn_res_blocks,
                    block, K3_ENGINE_HIDDEN),
                prefill_const_slice(
                    workspace.attn_res_blocks,
                    last * 8u + block,
                    K3_ENGINE_HIDDEN),
                (uint64_t)K3_ENGINE_HIDDEN *
                    sizeof(uint16_t),
                hipMemcpyDeviceToDevice, NULL);
        }
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "K3 prefill final state copy failed: %s",
                         hipGetErrorString(status));
            ok = false;
        }
    }
    if (ok) {
        engine->decoded_layers = K3_ENGINE_LAYERS;
        engine->token_position += token_count - 1u;
        ok = k3_engine_decode_greedy(
            engine, engine->token_buffer[0],
            next_token, token_value, error, error_size);
    }
    clock_gettime(CLOCK_MONOTONIC, &phase_end);
    measured.output_seconds =
        elapsed_seconds(phase_start, phase_end);
    clock_gettime(CLOCK_MONOTONIC, &end);
    measured.wall_seconds = elapsed_seconds(start, end);
    if (ok) {
        ok = end_prefill_diagnostics_capture(
            engine, error, error_size);
    } else {
        abort_prefill_diagnostics_capture(engine);
    }
    if (stats) *stats = measured;
    prefill_workspace_destroy(&workspace);
    return ok;
}

extern "C" bool k3_engine_forward_range_with_projection_backend(
        k3_engine *engine,
        const uint32_t *input_tokens,
        uint32_t token_count,
        k3_prefill_projection_backend backend,
        uint32_t *next_token,
        float *token_value,
        k3_engine_prefill_stats *stats,
        char *error,
        size_t error_size) {
    return k3_engine_forward_range_impl(
        engine, input_tokens, token_count, backend,
        next_token, token_value, stats,
        NULL, NULL, error, error_size);
}

extern "C" bool
k3_engine_forward_range_with_projection_backend_and_progress(
        k3_engine *engine,
        const uint32_t *input_tokens,
        uint32_t token_count,
        k3_prefill_projection_backend backend,
        uint32_t *next_token,
        float *token_value,
        k3_engine_prefill_stats *stats,
        k3_engine_prefill_progress_callback progress_callback,
        void *progress_data,
        char *error,
        size_t error_size) {
    return k3_engine_forward_range_impl(
        engine, input_tokens, token_count, backend,
        next_token, token_value, stats,
        progress_callback, progress_data,
        error, error_size);
}

extern "C" bool k3_engine_forward_range_with_progress(
        k3_engine *engine,
        const uint32_t *input_tokens,
        uint32_t token_count,
        uint32_t *next_token,
        float *token_value,
        k3_engine_prefill_stats *stats,
        k3_engine_prefill_progress_callback progress_callback,
        void *progress_data,
        char *error,
        size_t error_size) {
    return k3_engine_forward_range_impl(
        engine, input_tokens, token_count,
        K3_PREFILL_PROJECTION_DEFAULT,
        next_token, token_value, stats,
        progress_callback, progress_data,
        error, error_size);
}

extern "C" bool k3_engine_forward_range(
        k3_engine *engine,
        const uint32_t *input_tokens,
        uint32_t token_count,
        uint32_t *next_token,
        float *token_value,
        k3_engine_prefill_stats *stats,
        char *error,
        size_t error_size) {
    return k3_engine_forward_range_impl(
        engine, input_tokens, token_count,
        K3_PREFILL_PROJECTION_DEFAULT,
        next_token, token_value, stats,
        NULL, NULL, error, error_size);
}

static bool prefill_hash_device_bytes(
        const void *device,
        uint64_t bytes,
        uint64_t *hash,
        char *error,
        size_t error_size) {
    const uint64_t chunk_bytes =
        UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024);
    uint8_t *host = (uint8_t *)malloc((size_t)chunk_bytes);
    if (!host) {
        engine_error(error, error_size,
                     "K3 state-digest host allocation failed");
        return false;
    }
    uint64_t value = UINT64_C(1469598103934665603);
    for (uint64_t offset = 0u; offset < bytes;) {
        const uint64_t remaining = bytes - offset;
        const uint64_t count =
            remaining < chunk_bytes ? remaining : chunk_bytes;
        hipError_t status = hipMemcpy(
            host, (const uint8_t *)device + offset,
            count, hipMemcpyDeviceToHost);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "K3 state-digest copy failed at %llu: %s",
                         (unsigned long long)offset,
                         hipGetErrorString(status));
            free(host);
            return false;
        }
        for (uint64_t index = 0u; index < count; index++) {
            value ^= host[index];
            value *= UINT64_C(1099511628211);
        }
        offset += count;
    }
    free(host);
    *hash = value;
    return true;
}

extern "C" bool k3_engine_get_state_digest(
        const k3_engine *engine,
        k3_engine_state_digest *digest,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (digest) memset(digest, 0, sizeof(*digest));
    if (!engine || !engine->causal_state_valid || !digest ||
        engine->decoded_layers != 0u) {
        engine_error(error, error_size,
                     "invalid K3 state-digest request");
        return false;
    }
    hipError_t status = hipDeviceSynchronize();
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "K3 state-digest synchronization failed: %s",
                     hipGetErrorString(status));
        return false;
    }
    if (!prefill_hash_device_bytes(
            engine->kda_state, K3_ENGINE_KDA_STATE_BYTES,
            &digest->kda_state_hash, error, error_size) ||
        !prefill_hash_device_bytes(
            engine->kda_conv, K3_ENGINE_KDA_CONV_BYTES,
            &digest->kda_conv_hash, error, error_size) ||
        !prefill_hash_device_bytes(
            engine->mla_cache, engine->mla_cache_bytes,
            &digest->mla_cache_hash, error, error_size) ||
        !prefill_hash_device_bytes(
            engine->index_key_cache, engine->index_key_cache_bytes,
            &digest->dsa_index_cache_hash, error, error_size) ||
        !prefill_hash_device_bytes(
            engine->attn_res_blocks,
            8u * K3_ENGINE_HIDDEN * sizeof(uint16_t),
            &digest->attn_res_hash, error, error_size)) {
        return false;
    }
    digest->token_position = engine->token_position;
    return true;
}

#include "k3_engine.h"
#include "k3_rlens_math.h"
#include <math.h>
typedef struct k3_rlens_state k3_rlens_state;
static void rlens_destroy(k3_engine *engine);
static void rlens_drain_all(k3_engine *engine);
static bool rlens_init_from_env(k3_engine *engine, char *error, size_t error_size);
#include "k3_bundle.h"

#include "k3_expert_cache.h"
#include "ergo_expert_cache.h"
#include "k3_striped_io.h"
#include "k3_tp.h"
#include "k3_mzg.h"
#include "k3_mzg2.h"
#include "k3_prefill.h"
#include "k3_prefill_route_index.h"
#include "k3_rocm_ops.h"
#include "k3_safetensors.h"

#include "k31_dsa_memory.h"
#include "k31_dsa_rocm.h"
#include "k31_identity.h"
#include "k31_model.h"

#include <hip/hip_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

enum {
    K3_ENGINE_MIN_CONTEXT = 64,
    K3_ENGINE_MAX_CONTEXT = 1048576,
    K3_ENGINE_SHARDS = 96,
    K3_ENGINE_LAYERS = 93,
    K3_ENGINE_MOE_LAYERS = 92,
    K3_ENGINE_EXPERTS = 896,
    K3_ENGINE_HEADS = 96,
    K3_ENGINE_MLA_LAYERS = 24,
    K3_ENGINE_MLA_PACKED_ELEMENTS = 96 * 512 * 128,
    K3_ENGINE_STAGING_BYTES = 17551360,
    K3_ENGINE_HIDDEN = 7168,
    K3_ENGINE_KDA_INNER = 12288,
    K3_ENGINE_KDA_HEAD_DIM = 128,
    K3_ENGINE_DENSE_INTERMEDIATE = 33792,
    K3_ENGINE_SCRATCH_COUNT = 20,
    K3_ENGINE_LATENT = 3584,
    K3_ENGINE_EXPERT_HIDDEN = 3072,
    K3_ENGINE_SHARED_HIDDEN = 6144,
    K3_ENGINE_TOP_K = 16,
    K3_ENGINE_EXPERT_TENSOR_COUNT = 6,
    K3_ENGINE_STREAM_QD = 4,
    K3_ENGINE_PREFILL_SLOTS = 8,
    K3_ENGINE_MOE_SCRATCH_COUNT = 13,
    K3_ENGINE_MLA_Q_LORA = 1536,
    K3_ENGINE_MLA_Q_HEAD = 192,
    K3_ENGINE_MLA_Q = 96 * 192,
    K3_ENGINE_MLA_LATENT = 512,
    K3_ENGINE_MLA_CACHE_DIM = 576,
    K3_ENGINE_MLA_SCRATCH_COUNT = 8,
    K3_ENGINE_DSA_SCRATCH_COUNT = 3,
    K31_DSA_DENSE_MIN_ROWS = 768,
    K3_ENGINE_VOCAB = 163840,
};

enum {
    K3_ENGINE_EXPERT_RAW = 0,
    K3_ENGINE_EXPERT_MZG1 = 1,
    K3_ENGINE_EXPERT_MZG2 = 2,
};

enum {
    S_NORM,
    S_ATTENTION,
    S_MLP_INPUT,
    S_POST_NORM,
    S_MLP_OUTPUT,
    S_Q_PROJECTION,
    S_K_PROJECTION,
    S_V_PROJECTION,
    S_Q,
    S_K,
    S_V,
    S_RAW_GATE,
    S_KDA,
    S_OUTPUT_GATE,
    S_GATED,
    S_F_A,
    S_RAW_BETA,
    S_DENSE_GATE,
    S_DENSE_UP,
    S_DENSE_ACTIVATION,
};

enum {
    M_LOGITS,
    M_LATENT,
    M_EXPERT_GATE,
    M_EXPERT_UP,
    M_EXPERT_ACTIVATION,
    M_EXPERT_OUTPUTS,
    M_ROUTED,
    M_ROUTED_NORM,
    M_ROUTED_FULL,
    M_SHARED_GATE,
    M_SHARED_UP,
    M_SHARED_ACTIVATION,
    M_SHARED_OUTPUT,
};

enum {
    A_MLA_Q_A,
    A_MLA_Q_A_NORM,
    A_MLA_Q,
    A_MLA_KV,
    A_MLA_ABSORBED_Q,
    A_MLA_VALUE,
    A_MLA_GATE,
    A_MLA_GATED,
};

enum {
    A_DSA_QUERY,
    A_DSA_RAW_KEY,
    A_DSA_HEAD_WEIGHTS,
};

typedef struct {
    uint64_t relative[K3_ENGINE_EXPERT_TENSOR_COUNT];
    uint64_t physical_start;
    uint64_t aligned_start;
    uint64_t read_offset;
    uint32_t aligned_bytes;
    uint32_t read_bytes;
    uint32_t split_bytes;
    int read_fd;
    int mirror_fd;
    uint16_t shard;
    uint8_t codec;
} k3_engine_expert_layout;

static const uint64_t K3_ENGINE_EXPERT_BYTES =
    UINT64_C(17547264);
static const uint64_t K3_ENGINE_KDA_STATE_BYTES =
    UINT64_C(434110464);
static const uint64_t K3_ENGINE_KDA_CONV_BYTES =
    UINT64_C(20348928);
static const uint64_t K3_ENGINE_MLA_PACKED_BYTES =
    UINT64_C(301989888);
static const uint64_t K3_ENGINE_HOST_GUARD_BYTES =
    UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024) *
    UINT64_C(1024);
static const uint64_t K3_ENGINE_BF16_EXTRA_GUARD_BYTES =
    UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024) *
    UINT64_C(1024);


enum {
    K3_PREFILL_EVENT_DEFAULT_START = 0,
    K3_PREFILL_EVENT_DEFAULT_END,
    K3_PREFILL_EVENT_EXPERT_START,
    K3_PREFILL_EVENT_EXPERT_END,
    K3_PREFILL_EVENT_SHARED_START,
    K3_PREFILL_EVENT_SHARED_END,
    K3_PREFILL_EVENT_DECODER_START,
    K3_PREFILL_EVENT_DECODER_END,
    K3_PREFILL_EVENT_COUNT,
};

typedef struct {
    uint32_t layer;
    uint32_t tokens;
    uint32_t unique_experts;
    uint32_t read_requests;
    uint64_t physical_read_bytes;
    k3_prefill_ring_timeline ring;
    uint64_t mzg2_launches;
    uint64_t integrity_clears;
    uint64_t index_h2d_copies;
    uint64_t gathers;
    uint64_t expert_gemms;
    uint64_t scatters;
    uint64_t stream_synchronizes;
    uint64_t event_waits;
    double attention_seconds;
    double router_seconds;
    double routed_stream_seconds;
    double read_wait_seconds;
    double submit_seconds;
    double index_seconds;
    double expert_pipeline_seconds;
    double moe_tail_seconds;
    double default_span_ms;
    double expert_span_ms;
    double shared_span_ms;
    double mzg2_decoder_gpu_ms;
} k3_prefill_layer_diagnostics;
struct k3_engine {
    k3_st_model model;
    k3_bundle bundle;
    bool bundle_mode;
    bool model_open;
    k3_mzg_store *mzg_store;
    k3_mzg2_store *mzg2_store;
    k3_static_store *static_store;
    k3_expert_cache *cache_policy;
    k3_striped_io *staging_ring;
    void **staging_host;
    void **staging_device;
    void **mzg_staging_host;
    uint32_t *mzg2_errors_host;
    uint32_t *mzg2_errors_device;
    void *mzg2_prefill_output[K3_ENGINE_PREFILL_SLOTS];
    hipEvent_t prefill_slot_done[K3_ENGINE_PREFILL_SLOTS];
    k3_prefill_route_index *prefill_route_index;
    uint32_t *prefill_csr_tokens_host;
    uint32_t *prefill_csr_tokens_dev;
    uint32_t *prefill_csr_outputs_host;
    uint32_t *prefill_csr_outputs_dev;
    uint64_t prefill_csr_capacity;
    struct iovec *staging_iov;
    uint16_t staging_slots;
    uint16_t experts_per_layer;
    uint8_t *cache;
    uint64_t cache_bytes;
    void *kda_state;
    void *kda_conv;
    void *mla_cache;
    uint64_t mla_cache_bytes;
    void *index_key_cache;
    uint64_t index_key_cache_bytes;
    void *dsa_topk_workspace;
    size_t dsa_topk_workspace_bytes;
    k31_model_profile model_profile;
    k31_dsa_memory_plan dsa_memory;
    uint8_t *mla_packed_keys;
    void *workspace;
    uint64_t workspace_bytes;
    void *scratch[K3_ENGINE_SCRATCH_COUNT];
    void *moe_scratch[K3_ENGINE_MOE_SCRATCH_COUNT];
    void *mla_scratch[K3_ENGINE_MLA_SCRATCH_COUNT];
    void *dsa_scratch[K3_ENGINE_DSA_SCRATCH_COUNT];
    void *attn_res_blocks;
    void *token_buffer[2];
    uint32_t *route_ids_host;
    uint32_t *route_ids_device;
    float *route_weights_host;
    float *route_weights_device;
    void *logits;
    uint32_t *token_id_host;
    uint32_t *token_id_device;
    float *token_value_host;
    float *token_value_device;
    hipStream_t expert_stream;
    hipStream_t shared_stream;
    hipEvent_t expert_done_event;
    hipEvent_t shared_done_event;
    bool zero_bubble_tail;
    uint32_t demand_stream_qd;
    k3_rlens_state *rlens;
    k3_rocm_blas_context *blas;
    uint32_t decoded_layers;
    uint32_t token_position;
    uint32_t context;
    uint64_t model_layout_crc64;
    bool q8_projections;
    bool causal_state_valid;
    FILE *decode_ledger;
    /* Optional EP=2 (exclusive 2-tier L1+L2 global DLFU + dual/quad-NVMe) */
    bool ep_enabled;
    bool ep_r1_has_mzg2;
    bool ep_r1_has_prefetch;
    bool ep_r1_has_stats;
    bool ep_link_desynced;
    bool ep_has_peer1;
    double ep_default_dlfu_hl;
    char ep_peer0_host[128];
    char ep_peer1_host[128];
    uint16_t ep_peer0_port;
    uint16_t ep_peer1_port;
    uint32_t ep_max_prefill_tokens;
    uint32_t ep_max_prefill_rows;
    bool k3_profile;
    double prof_attn_router_s;
    double prof_rdown_s;
    double prof_r0_io_s;
    double prof_r1_wire_s;
    double prof_exp_sync_s;
    double prof_tail_s;
    double prof_prefill_r0_s;
    double prof_prefill_r1_wire_s;
    uint64_t prof_decode_layers;
    uint64_t prof_r0_hits;
    uint64_t prof_r1_hits;
    uint64_t prof_r0_misses;
    uint64_t prof_r1_misses;
    k3_tp_conn ep_conn;
    ergo_expert_cache *ep_tiered_cache;
    uint32_t ep_local_slots;
    uint32_t ep_remote_slots;
    uint16_t *ep_latent_host;
    uint16_t *ep_out_host;
    uint16_t *ep_out_dev;
    uint32_t *ep_out_ids_dev;
    uint32_t *ep_row_ids_host;
    uint32_t *ep_out_ids_host;
    void     *ep_demote_host;
    uint64_t  ep_fill_seq;
    uint32_t  ep_pending_fills;
    struct {
        bool     active;
        uint64_t seq;
        uint32_t remote_slot;
        uint16_t layer;
        uint16_t expert_id;
    } ep_fill_slots[64];
    FILE *decode_routes;
    FILE *decode_cache;
    /* Content-free per-step router-logits capture (qualification tap). */
    FILE *decode_router_logits;
    k3_engine_decode_stats decode_stats;
    uint64_t decode_capture;
    off_t decode_ledger_offset;
    off_t decode_routes_offset;
    off_t decode_cache_offset;
    off_t decode_router_logits_offset;
    bool decode_diagnostics_active;
    FILE *prefill_diagnostics;
    uint64_t prefill_diagnostics_capture;
    off_t prefill_diagnostics_offset;
    bool prefill_diagnostics_active;
    hipEvent_t prefill_event[K3_PREFILL_EVENT_COUNT];
};

static uint64_t engine_model_layout_crc64(
    const k3_st_model *model,
    const k31_model_profile *profile);
static bool rollback_decode_diagnostics_capture(k3_engine *engine);
static bool rollback_prefill_diagnostics_capture(k3_engine *engine);
static void ep_destroy(k3_engine *engine);
static void ep_mark_link_desynced(k3_engine *engine);
static bool ep_reconnect(k3_engine *engine, char *error, size_t error_size);
static bool ep_init_optional(k3_engine *engine,
                             uint16_t local_slots_per_layer,
                             char *error,
                             size_t error_size);

static void engine_error(char *error,
                         size_t error_size,
                         const char *format,
                         ...) {
    if (!error || error_size == 0) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static bool validate_bundle_static_model(
        const k3_engine *engine,
        char *error,
        size_t error_size) {
    if (!engine || engine->model.shard_count != 1u ||
        engine->model.tensor_count != engine->bundle.static_tensor_count ||
        engine->model.shards[0].file_bytes !=
            engine->bundle.static_file_bytes) {
        engine_error(error, error_size,
                     "standalone bundle static model dimensions mismatch");
        return false;
    }
    uint64_t payload_bytes = 0u;
    uint32_t embeddings = 0u;
    for (size_t index = 0u;
         index < engine->model.tensor_count; index++) {
        const k3_st_tensor *tensor = &engine->model.tensors[index];
        const bool embedding = strcmp(
            tensor->name,
            "language_model.model.embed_tokens.weight") == 0;
        if (!embedding && !k3_static_weight_is_text_tensor(tensor)) {
            engine_error(error, error_size,
                         "standalone bundle contains invalid tensor %s",
                         tensor->name);
            return false;
        }
        if (embedding) embeddings++;
        if (payload_bytes > UINT64_MAX - tensor->byte_length) {
            engine_error(error, error_size,
                         "standalone bundle payload overflow");
            return false;
        }
        payload_bytes += tensor->byte_length;
    }
    if (embeddings != 1u ||
        payload_bytes != engine->bundle.static_payload_bytes) {
        engine_error(error, error_size,
                     "standalone bundle static payload mismatch");
        return false;
    }
    return true;
}
static bool bundle_prefill_routed_span(
        const void *context,
        uint32_t layer,
        uint32_t expert,
        uint16_t *shard,
        uint64_t *start,
        uint64_t *end,
        uint64_t *file_bytes) {
    const auto *store =
        static_cast<const k3_mzg2_store *>(context);
    k3_mzg2_span span;
    if (!store || layer == 0u || layer > K3_ENGINE_MOE_LAYERS ||
        expert >= K3_ENGINE_EXPERTS ||
        !k3_mzg2_store_span(store, layer, expert, &span) ||
        span.offset > UINT64_MAX - span.bytes) {
        return false;
    }
    *shard = static_cast<uint16_t>(layer - 1u);
    *start = span.offset;
    *end = span.offset + span.bytes;
    *file_bytes = *end;
    return true;
}

static double elapsed_seconds(struct timespec start,
                              struct timespec end) {
    return (double)(end.tv_sec - start.tv_sec) +
           (double)(end.tv_nsec - start.tv_nsec) / 1e9;
}

static bool host_memory_bytes(uint64_t *available,
                              uint64_t *cma_free) {
    *available = 0;
    *cma_free = 0;
    FILE *source = fopen("/proc/meminfo", "r");
    if (!source) return false;
    char key[64];
    unsigned long long value = 0;
    char unit[32];
    while (fscanf(
               source, "%63s %llu %31s",
               key, &value, unit) == 3) {
        const uint64_t bytes =
            value > UINT64_MAX / 1024u ?
                UINT64_MAX : (uint64_t)value * 1024u;
        if (strcmp(key, "MemAvailable:") == 0) {
            *available = bytes;
        } else if (strcmp(key, "CmaFree:") == 0) {
            *cma_free = bytes;
        }
    }
    fclose(source);
    return *available != 0u;
}

static bool add_memory_bytes(uint64_t *total,
                             uint64_t bytes) {
    if (*total > UINT64_MAX - bytes) return false;
    *total += bytes;
    return true;
}

static bool context_memory_bytes(
        uint32_t context,
        uint64_t *mla_cache_bytes,
        uint64_t *workspace_bytes) {
    if (context < K3_ENGINE_MIN_CONTEXT ||
        context > K3_ENGINE_MAX_CONTEXT) {
        return false;
    }
    const uint64_t per_token_cache =
        (uint64_t)K3_ENGINE_MLA_LAYERS *
        K3_ENGINE_MLA_CACHE_DIM * sizeof(uint16_t);
    const uint64_t per_token_workspace =
        (uint64_t)K3_ENGINE_HEADS *
        (sizeof(float) + sizeof(uint16_t));
    const uint64_t latent_workspace =
        (uint64_t)K3_ENGINE_HEADS *
        K3_ENGINE_MLA_LATENT * sizeof(uint16_t);
    if ((uint64_t)context >
            UINT64_MAX / per_token_cache ||
        (uint64_t)context >
            (UINT64_MAX - latent_workspace) /
                per_token_workspace) {
        return false;
    }
    *mla_cache_bytes =
        (uint64_t)context * per_token_cache;
    *workspace_bytes =
        (uint64_t)context * per_token_workspace +
        latent_workspace;
    return true;
}

static bool residency_preflight(
        const k3_st_model *model,
        bool q8_projections,
        uint64_t extra_staging_bytes,
        uint64_t cache_bytes,
        uint64_t mla_cache_bytes,
        uint64_t index_key_cache_bytes,
        size_t dsa_topk_workspace_bytes,
        uint64_t workspace_bytes,
        uint16_t staging_slots,
        char *error,
        size_t error_size) {
    k3_static_store_stats static_plan;
    if (!k3_static_store_plan(
            model, q8_projections, &static_plan,
            error, error_size)) {
        return false;
    }
    uint64_t available = 0;
    uint64_t cma_free = 0;
    if (!host_memory_bytes(&available, &cma_free)) {
        engine_error(
            error, error_size,
            "cannot read /proc/meminfo for K3 residency preflight");
        return false;
    }
    const uint64_t state_bytes =
        K3_ENGINE_KDA_STATE_BYTES +
        K3_ENGINE_KDA_CONV_BYTES +
        mla_cache_bytes +
        index_key_cache_bytes +
        dsa_topk_workspace_bytes +
        K3_ENGINE_MLA_PACKED_BYTES +
        workspace_bytes;
    const uint64_t mapped_staging_bytes =
        (uint64_t)staging_slots * K3_ENGINE_STAGING_BYTES;
    if (mapped_staging_bytes > UINT64_MAX - extra_staging_bytes) {
        engine_error(error, error_size,
                     "K3 staging residency overflow");
        return false;
    }
    const uint64_t staging_bytes =
        mapped_staging_bytes + extra_staging_bytes;
    const uint64_t guard_bytes =
        K3_ENGINE_HOST_GUARD_BYTES +
        (q8_projections ?
            0u : K3_ENGINE_BF16_EXTRA_GUARD_BYTES);
    uint64_t load_required = static_plan.resident_bytes;
    uint64_t runtime_required = static_plan.resident_bytes;
    if (!add_memory_bytes(
            &load_required, static_plan.peak_transient_bytes) ||
        !add_memory_bytes(&load_required, cma_free) ||
        !add_memory_bytes(&load_required, guard_bytes) ||
        !add_memory_bytes(&runtime_required, cache_bytes) ||
        !add_memory_bytes(&runtime_required, state_bytes) ||
        !add_memory_bytes(&runtime_required, staging_bytes) ||
        !add_memory_bytes(&runtime_required, cma_free) ||
        !add_memory_bytes(&runtime_required, guard_bytes)) {
        engine_error(error, error_size,
                     "K3 residency preflight byte count overflow");
        return false;
    }
    const uint64_t required =
        load_required > runtime_required ?
            load_required : runtime_required;
    if (available < required) {
        engine_error(
            error, error_size,
            "K3 %s residency preflight rejected: "
            "MemAvailable %.3f GiB < required %.3f GiB "
            "(load %.3f, runtime %.3f; "
            "static %.3f + peak transient %.3f + cache %.3f + "
            "runtime %.3f + CMA reserve %.3f + guard %.3f GiB)",
            q8_projections ? "Q8" : "BF16",
            (double)available / 1073741824.0,
            (double)required / 1073741824.0,
            (double)load_required / 1073741824.0,
            (double)runtime_required / 1073741824.0,
            (double)static_plan.resident_bytes / 1073741824.0,
            (double)static_plan.peak_transient_bytes / 1073741824.0,
            (double)cache_bytes / 1073741824.0,
            (double)(state_bytes + staging_bytes) / 1073741824.0,
            (double)cma_free / 1073741824.0,
            (double)guard_bytes / 1073741824.0);
        return false;
    }
    return true;
}

static bool hip_allocate_zero(void **pointer,
                              uint64_t bytes,
                              const char *label,
                              char *error,
                              size_t error_size) {
    hipError_t status = hipMalloc(pointer, bytes);
    if (status == hipSuccess) {
        status = hipMemset(*pointer, 0, bytes);
    }
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "%s allocation failed: %s",
                     label, hipGetErrorString(status));
        if (*pointer) {
            (void)hipFree(*pointer);
            *pointer = NULL;
        }
        return false;
    }
    return true;
}

extern "C" void k3_engine_destroy(k3_engine *engine) {
    if (!engine) return;
    if (engine->decode_diagnostics_active &&
        engine->decode_cache && engine->decode_routes &&
        engine->decode_ledger) {
        (void)rollback_decode_diagnostics_capture(engine);
        engine->decode_diagnostics_active = false;
    }
    if (engine->prefill_diagnostics_active &&
        engine->prefill_diagnostics) {
        (void)rollback_prefill_diagnostics_capture(engine);
        engine->prefill_diagnostics_active = false;
    }
    if (engine->prefill_diagnostics) {
        (void)fclose(engine->prefill_diagnostics);
    }
    for (uint32_t index = 0u;
         index < K3_PREFILL_EVENT_COUNT; index++) {
        if (engine->prefill_event[index]) {
            (void)hipEventDestroy(engine->prefill_event[index]);
        }
    }
    if (engine->decode_cache) {
        (void)fclose(engine->decode_cache);
    }
    if (engine->decode_routes) {
        (void)fclose(engine->decode_routes);
    }
    if (engine->decode_ledger) {
        (void)fclose(engine->decode_ledger);
    }
    if (engine->decode_router_logits) {
        (void)fclose(engine->decode_router_logits);
    }
    rlens_destroy(engine);
    if (engine->expert_done_event) {
        (void)hipEventDestroy(engine->expert_done_event);
    }
    if (engine->shared_done_event) {
        (void)hipEventDestroy(engine->shared_done_event);
    }
    if (engine->expert_stream) {
        (void)hipStreamDestroy(engine->expert_stream);
    }
    if (engine->shared_stream) {
        (void)hipStreamDestroy(engine->shared_stream);
    }
    if (engine->mzg2_errors_host) {
        (void)hipHostFree(engine->mzg2_errors_host);
    }
    for (uint32_t i = 0u; i < K3_ENGINE_PREFILL_SLOTS; i++) {
        if (engine->prefill_slot_done[i]) {
            (void)hipEventDestroy(engine->prefill_slot_done[i]);
        }
        if (engine->mzg2_prefill_output[i]) {
            (void)hipFree(engine->mzg2_prefill_output[i]);
        }
    }
    k3_prefill_route_index_destroy(engine->prefill_route_index);
    if (engine->prefill_csr_tokens_host) {
        (void)hipHostFree(engine->prefill_csr_tokens_host);
    }
    if (engine->prefill_csr_outputs_host) {
        (void)hipHostFree(engine->prefill_csr_outputs_host);
    }
    if (engine->route_weights_host) {
        (void)hipHostFree(engine->route_weights_host);
    }
    if (engine->route_ids_host) {
        (void)hipHostFree(engine->route_ids_host);
    }
    if (engine->token_value_host) {
        (void)hipHostFree(engine->token_value_host);
    }
    if (engine->token_id_host) {
        (void)hipHostFree(engine->token_id_host);
    }
    if (engine->logits) (void)hipFree(engine->logits);
    k3_rocm_blas_context_destroy(engine->blas);
    ep_destroy(engine);
    if (engine->staging_ring) {
        k3_striped_io_destroy(engine->staging_ring);
    }
    if (engine->staging_host) {
        for (uint16_t i = 0; i < engine->staging_slots; i++) {
            if (engine->staging_host[i]) {
                (void)hipHostFree(engine->staging_host[i]);
            }
            free(engine->mzg_staging_host ?
                 engine->mzg_staging_host[i] : NULL);
        }
    }
    free(engine->mzg_staging_host);
    free(engine->staging_iov);
    free(engine->staging_device);
    free(engine->staging_host);
    if (engine->workspace) (void)hipFree(engine->workspace);
    if (engine->dsa_topk_workspace) {
        (void)hipFree(engine->dsa_topk_workspace);
    }
    if (engine->index_key_cache) (void)hipFree(engine->index_key_cache);
    for (uint32_t i = 0; i < K3_ENGINE_DSA_SCRATCH_COUNT; i++) {
        if (engine->dsa_scratch[i]) (void)hipFree(engine->dsa_scratch[i]);
    }
    for (uint32_t i = 0; i < 2u; i++) {
        if (engine->token_buffer[i]) {
            (void)hipFree(engine->token_buffer[i]);
        }
    }
    if (engine->attn_res_blocks) {
        (void)hipFree(engine->attn_res_blocks);
    }
    for (uint32_t i = 0; i < K3_ENGINE_SCRATCH_COUNT; i++) {
        if (engine->scratch[i]) (void)hipFree(engine->scratch[i]);
    }
    for (uint32_t i = 0; i < K3_ENGINE_MOE_SCRATCH_COUNT; i++) {
        if (engine->moe_scratch[i]) {
            (void)hipFree(engine->moe_scratch[i]);
        }
    }
    for (uint32_t i = 0; i < K3_ENGINE_MLA_SCRATCH_COUNT; i++) {
        if (engine->mla_scratch[i]) {
            (void)hipFree(engine->mla_scratch[i]);
        }
    }
    if (engine->mla_packed_keys) {
        (void)hipFree(engine->mla_packed_keys);
    }
    if (engine->mla_cache) (void)hipFree(engine->mla_cache);
    if (engine->kda_conv) (void)hipFree(engine->kda_conv);
    if (engine->kda_state) (void)hipFree(engine->kda_state);
    if (engine->cache) (void)hipFree(engine->cache);
    k3_mzg_store_destroy(engine->mzg_store);
    k3_mzg2_store_destroy(engine->mzg2_store);
    k3_expert_cache_destroy(engine->cache_policy);
    k3_static_store_destroy(engine->static_store);
    if (engine->model_open) k3_st_model_close(&engine->model);
    free(engine);
}

static bool pack_mla_keys(k3_engine *engine,
                          double *seconds,
                          char *error,
                          size_t error_size) {
    struct timespec start;
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    uint32_t packed_index = 0;
    for (uint32_t layer = 3u;
         layer < K3_ENGINE_LAYERS; layer += 4u) {
        char name[256];
        snprintf(name, sizeof(name),
                 "language_model.model.layers.%u."
                 "self_attn.kv_b_proj.weight", layer);
        const k3_static_weight *weight =
            k3_static_store_find(engine->static_store, name);
        if (!weight ||
            weight->kind != K3_STATIC_WEIGHT_BF16) {
            engine_error(error, error_size,
                         "missing BF16 MLA kv_b for layer %u",
                         layer);
            return false;
        }
        void *destination =
            engine->mla_packed_keys +
            (uint64_t)packed_index *
                K3_ENGINE_MLA_PACKED_ELEMENTS *
                sizeof(uint16_t);
        if (!k3_rocm_mla_pack_k_weight_bf16(
                destination, weight->data,
                K3_ENGINE_HEADS, NULL)) {
            engine_error(error, error_size,
                         "MLA key pack launch failed at layer %u",
                         layer);
            return false;
        }
        packed_index++;
    }
    if (packed_index != 23u) {
        engine_error(error, error_size,
                     "expected 23 stride-4 MLA layers, got %u",
                     packed_index);
        return false;
    }
    const uint32_t final_layer = 92u;
    const k3_static_weight *final_weight =
        k3_static_store_find(
            engine->static_store,
            "language_model.model.layers.92."
            "self_attn.kv_b_proj.weight");
    if (!final_weight ||
        final_weight->kind != K3_STATIC_WEIGHT_BF16 ||
        !k3_rocm_mla_pack_k_weight_bf16(
            engine->mla_packed_keys +
                (uint64_t)packed_index *
                    K3_ENGINE_MLA_PACKED_ELEMENTS *
                    sizeof(uint16_t),
            final_weight->data, K3_ENGINE_HEADS, NULL)) {
        engine_error(error, error_size,
                     "MLA key pack launch failed at layer %u",
                     final_layer);
        return false;
    }
    packed_index++;
    hipError_t status = hipDeviceSynchronize();
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "MLA key pack synchronization failed: %s",
                     hipGetErrorString(status));
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    if (seconds) *seconds = elapsed_seconds(start, end);
    return packed_index == K3_ENGINE_MLA_LAYERS;
}

static bool allocate_decode_scratch(k3_engine *engine,
                                    char *error,
                                    size_t error_size) {
    const uint64_t hidden_bytes =
        (uint64_t)K3_ENGINE_HIDDEN * sizeof(uint16_t);
    const uint64_t inner_bytes =
        (uint64_t)K3_ENGINE_KDA_INNER * sizeof(uint16_t);
    const uint64_t dense_bytes =
        (uint64_t)K3_ENGINE_DENSE_INTERMEDIATE * sizeof(uint16_t);
    const uint64_t sizes[K3_ENGINE_SCRATCH_COUNT] = {
        hidden_bytes, hidden_bytes, hidden_bytes,
        hidden_bytes, hidden_bytes,
        inner_bytes, inner_bytes, inner_bytes,
        inner_bytes, inner_bytes, inner_bytes,
        inner_bytes, inner_bytes, inner_bytes, inner_bytes,
        (uint64_t)K3_ENGINE_KDA_HEAD_DIM * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_HEADS * sizeof(uint16_t),
        dense_bytes, dense_bytes, dense_bytes,
    };
    hipError_t status = hipSuccess;
    for (uint32_t i = 0; i < K3_ENGINE_SCRATCH_COUNT; i++) {
        status = hipMalloc(&engine->scratch[i], sizes[i]);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "decode scratch %u allocation failed: %s",
                         i, hipGetErrorString(status));
            return false;
        }
    }
    for (uint32_t i = 0; i < 2u; i++) {
        status = hipMalloc(
            &engine->token_buffer[i],
            (uint64_t)K3_ENGINE_HIDDEN * sizeof(uint16_t));
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "token buffer %u allocation failed: %s",
                         i, hipGetErrorString(status));
            return false;
        }
    }
    status = hipMalloc(
        &engine->attn_res_blocks, 8u * hidden_bytes);
    if (status == hipSuccess) {
        status = hipMemset(
            engine->attn_res_blocks, 0, 8u * hidden_bytes);
    }
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "AttnRes block allocation failed: %s",
                     hipGetErrorString(status));
        return false;
    }
    const uint64_t moe_sizes[K3_ENGINE_MOE_SCRATCH_COUNT] = {
        (uint64_t)K3_ENGINE_EXPERTS * sizeof(float),
        (uint64_t)K3_ENGINE_LATENT * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_EXPERT_HIDDEN * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_EXPERT_HIDDEN * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_EXPERT_HIDDEN * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_TOP_K * K3_ENGINE_LATENT * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_LATENT * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_LATENT * sizeof(uint16_t),
        hidden_bytes,
        (uint64_t)K3_ENGINE_SHARED_HIDDEN * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_SHARED_HIDDEN * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_SHARED_HIDDEN * sizeof(uint16_t),
        hidden_bytes,
    };
    for (uint32_t i = 0; i < K3_ENGINE_MOE_SCRATCH_COUNT; i++) {
        status = hipMalloc(&engine->moe_scratch[i], moe_sizes[i]);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "MoE scratch %u allocation failed: %s",
                         i, hipGetErrorString(status));
            return false;
        }
    }
    const uint64_t mla_sizes[K3_ENGINE_MLA_SCRATCH_COUNT] = {
        (uint64_t)K3_ENGINE_MLA_Q_LORA * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_MLA_Q_LORA * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_MLA_Q * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_MLA_CACHE_DIM * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_HEADS *
            K3_ENGINE_MLA_CACHE_DIM * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_KDA_INNER * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_KDA_INNER * sizeof(uint16_t),
        (uint64_t)K3_ENGINE_KDA_INNER * sizeof(uint16_t),
    };
    for (uint32_t i = 0; i < K3_ENGINE_MLA_SCRATCH_COUNT; i++) {
        status = hipMalloc(&engine->mla_scratch[i], mla_sizes[i]);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "MLA scratch %u allocation failed: %s",
                         i, hipGetErrorString(status));
            return false;
        }
    }
    const uint64_t dsa_sizes[K3_ENGINE_DSA_SCRATCH_COUNT] = {
        (uint64_t)engine->model_profile.dsa.index_num_heads *
            engine->model_profile.dsa.index_head_dim * sizeof(uint16_t),
        (uint64_t)engine->model_profile.dsa.index_head_dim *
            sizeof(uint16_t),
        (uint64_t)engine->model_profile.dsa.index_num_heads *
            sizeof(uint16_t),
    };
    for (uint32_t i = 0; i < K3_ENGINE_DSA_SCRATCH_COUNT; i++) {
        status = hipMalloc(&engine->dsa_scratch[i], dsa_sizes[i]);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "DSA scratch %u allocation failed: %s",
                         i, hipGetErrorString(status));
            return false;
        }
    }
    status = hipHostMalloc(
        (void **)&engine->route_ids_host,
        K3_ENGINE_TOP_K * sizeof(*engine->route_ids_host),
        hipHostMallocMapped);
    if (status == hipSuccess) {
        status = hipHostGetDevicePointer(
            (void **)&engine->route_ids_device,
            engine->route_ids_host, 0);
    }
    if (status == hipSuccess) {
        status = hipHostMalloc(
            (void **)&engine->route_weights_host,
            K3_ENGINE_TOP_K * sizeof(*engine->route_weights_host),
            hipHostMallocMapped);
    }
    if (status == hipSuccess) {
        status = hipHostGetDevicePointer(
            (void **)&engine->route_weights_device,
            engine->route_weights_host, 0);
    }
    if (status == hipSuccess) {
        status = hipMalloc(
            &engine->logits,
            (uint64_t)K3_ENGINE_VOCAB * sizeof(uint16_t));
    }
    if (status == hipSuccess) {
        status = hipHostMalloc(
            (void **)&engine->token_id_host,
            sizeof(*engine->token_id_host), hipHostMallocMapped);
    }
    if (status == hipSuccess) {
        status = hipHostGetDevicePointer(
            (void **)&engine->token_id_device,
            engine->token_id_host, 0);
    }
    if (status == hipSuccess) {
        status = hipHostMalloc(
            (void **)&engine->token_value_host,
            sizeof(*engine->token_value_host), hipHostMallocMapped);
    }
    if (status == hipSuccess) {
        status = hipHostGetDevicePointer(
            (void **)&engine->token_value_device,
            engine->token_value_host, 0);
    }
    if (status == hipSuccess) {
        status = hipStreamCreateWithFlags(
            &engine->expert_stream, hipStreamNonBlocking);
    }
    if (status == hipSuccess) {
        status = hipStreamCreateWithFlags(
            &engine->shared_stream, hipStreamNonBlocking);
    }
    if (status == hipSuccess &&
        !k3_rocm_blas_context_create(&engine->blas)) {
        status = hipErrorUnknown;
    }
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "MoE scheduler allocation failed: %s",
                     hipGetErrorString(status));
        return false;
    }
    return true;
}

extern "C" bool k3_engine_create(
        k3_engine       **out,
        const char       *model_root,
        uint32_t          context,
        uint16_t          experts_per_layer,
        uint16_t          staging_slots,
        bool              q8_projections,
        k3_engine_stats  *stats,
        char             *error,
        size_t            error_size) {
    if (error && error_size) error[0] = '\0';
    if (out) *out = NULL;
    if (stats) memset(stats, 0, sizeof(*stats));
    uint64_t mla_cache_bytes = 0u;
    uint64_t workspace_bytes = 0u;
    k31_model_profile model_profile;
    k31_dsa_memory_plan dsa_memory;
    size_t dsa_topk_workspace_bytes = 0u;
    char config_path[4096];
    const int config_path_length = snprintf(
        config_path, sizeof(config_path), "%s/config.json",
        model_root ? model_root : "");
    if (!out || !model_root || config_path_length < 0 ||
        (size_t)config_path_length >= sizeof(config_path)) {
        engine_error(error, error_size,
                     "invalid K3.1 engine model path");
        return false;
    }
    if (!k31_model_profile_load(
            &model_profile, config_path, error, error_size)) {
        return false;
    }
    if (!context_memory_bytes(
            context, &mla_cache_bytes, &workspace_bytes) ||
        !k31_dsa_memory_plan_build(
            context, model_profile.dsa_layer_count,
            K3_ENGINE_MLA_CACHE_DIM, model_profile.dsa.index_head_dim,
            model_profile.dsa.index_num_heads,
            K3_ENGINE_HEADS, K3_ENGINE_MLA_LATENT,
            model_profile.dsa.index_topk, &dsa_memory) ||
        !k31_dsa_topk_workspace_bytes(
            context, NULL, &dsa_topk_workspace_bytes) ||
        experts_per_layer == 0u || staging_slots == 0u ||
        staging_slots > UINT16_MAX) {
        engine_error(error, error_size,
                     "invalid K3.1 engine configuration or model profile");
        return false;
    }
    if (workspace_bytes < dsa_memory.attention_workspace_bytes) {
        workspace_bytes = dsa_memory.attention_workspace_bytes;
    }
    struct timespec startup_start;
    struct timespec startup_end;
    clock_gettime(CLOCK_MONOTONIC, &startup_start);
    k3_engine *engine =
        (k3_engine *)calloc(1, sizeof(*engine));
    if (!engine) {
        engine_error(error, error_size,
                     "K3 engine allocation failed");
        return false;
    }
    engine->experts_per_layer = experts_per_layer;
    engine->staging_slots = staging_slots;
    engine->context = context;
    engine->model_profile = model_profile;
    engine->dsa_memory = dsa_memory;
    engine->mla_cache_bytes = mla_cache_bytes;
    engine->index_key_cache_bytes = dsa_memory.index_cache_bytes;
    engine->dsa_topk_workspace_bytes = dsa_topk_workspace_bytes;
    engine->workspace_bytes = workspace_bytes;
    engine->q8_projections = q8_projections;
    bool bundle_present = false;
    if (!k3_bundle_detect(
            model_root, &bundle_present, error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }
    if (bundle_present) {
        if (!k3_bundle_load(
                &engine->bundle, model_root, error, error_size)) {
            k3_engine_destroy(engine);
            return false;
        }
        if (engine->bundle.layers != K3_ENGINE_MOE_LAYERS ||
            engine->bundle.experts_per_layer != K3_ENGINE_EXPERTS ||
            engine->bundle.experts !=
                K3_ENGINE_MOE_LAYERS * K3_ENGINE_EXPERTS) {
            engine_error(error, error_size,
                         "standalone bundle routed geometry is not K3.1");
            k3_engine_destroy(engine);
            return false;
        }
        const char *legacy = getenv("MOONSHINE_EXPERT_STORE");
        const char *override = getenv("MOONSHINE_MZG2_STORE");
        if ((legacy && legacy[0] != '\0' &&
             strcmp(legacy, "off") != 0) ||
            (override && override[0] != '\0' &&
             strcmp(override, "off") != 0)) {
            engine_error(
                error, error_size,
                "standalone bundle forbids external expert-store selectors");
            k3_engine_destroy(engine);
            return false;
        }
        int static_fd = -1;
        if (!k3_bundle_open_verified_static(
                &engine->bundle, &static_fd, error, error_size) ||
            !k3_st_model_open_file_fd(
                &engine->model, engine->bundle.static_path, static_fd,
                error, error_size)) {
            k3_engine_destroy(engine);
            return false;
        }
        engine->model_open = true;
        if (!validate_bundle_static_model(engine, error, error_size)) {
            k3_engine_destroy(engine);
            return false;
        }
        engine->bundle_mode = true;
        engine->model_layout_crc64 =
            engine->bundle.source_model_layout_crc64;
        if (!k3_mzg2_store_open_path(
                &engine->mzg2_store, engine->bundle.mzg2_path,
                engine->bundle.source_manifest_sha256,
                error, error_size)) {
            k3_engine_destroy(engine);
            return false;
        }
        {
            const char *mzg2_mirror = getenv("MOONSHINE_MZG2_MIRROR");
            if (mzg2_mirror && mzg2_mirror[0] != '\0' &&
                strcmp(mzg2_mirror, "off") != 0) {
                uint32_t split_pct = 62u;
                const char *split_env = getenv("MOONSHINE_MZG2_SPLIT_PCT");
                if (split_env && split_env[0] != '\0') {
                    unsigned long v = strtoul(split_env, NULL, 10);
                    if (v > 0u && v < 100u) split_pct = (uint32_t)v;
                }
                if (!k3_mzg2_store_attach_mirror(
                        engine->mzg2_store, mzg2_mirror, split_pct,
                        error, error_size)) {
                    k3_engine_destroy(engine);
                    return false;
                }
            }
        }
        engine->model.routed_span = bundle_prefill_routed_span;
        engine->model.routed_span_context = engine->mzg2_store;
    } else {
        if (!k3_st_model_open(
                &engine->model, model_root, K3_ENGINE_SHARDS,
                error, error_size)) {
            k3_engine_destroy(engine);
            return false;
        }
        engine->model_open = true;
        engine->model_layout_crc64 =
            k31_model_layout_crc64(
                &engine->model, &engine->model_profile);
        if (!k3_mzg_store_open_optional(
                &engine->mzg_store, model_root,
                K3_ENGINE_MOE_LAYERS, K3_ENGINE_EXPERTS,
                error, error_size) ||
            !k3_mzg2_store_open_optional(
                &engine->mzg2_store, error, error_size)) {
            k3_engine_destroy(engine);
            return false;
        }
        {
            const char *st_mirror = getenv("MOONSHINE_ST_MIRROR");
            if (!engine->mzg2_store && !engine->mzg_store &&
                st_mirror && st_mirror[0] != '\0' &&
                strcmp(st_mirror, "off") != 0) {
                uint32_t split_pct = 62u;
                const char *split_env = getenv("MOONSHINE_MZG2_SPLIT_PCT");
                if (!split_env || split_env[0] == '\0') {
                    split_env = getenv("MOONSHINE_ST_SPLIT_PCT");
                }
                if (split_env && split_env[0] != '\0') {
                    unsigned long v = strtoul(split_env, NULL, 10);
                    if (v > 0u && v < 100u) split_pct = (uint32_t)v;
                }
                if (!k3_st_model_attach_mirror(
                        &engine->model, st_mirror, split_pct,
                        error, error_size)) {
                    k3_engine_destroy(engine);
                    return false;
                }
            }
        }
    }
    if (engine->mzg_store && engine->mzg2_store) {
        engine_error(error, error_size,
                     "MZG1 and MZG2 stores are mutually exclusive");
        k3_engine_destroy(engine);
        return false;
    }
    if ((engine->mzg_store &&
         k3_mzg_store_max_block_bytes(engine->mzg_store) >
             K3_ENGINE_STAGING_BYTES) ||
        (engine->mzg2_store &&
         k3_mzg2_store_max_block_bytes(engine->mzg2_store) >
             K3_ENGINE_STAGING_BYTES)) {
        engine_error(error, error_size,
                     "compressed expert block exceeds K3 staging capacity");
        k3_engine_destroy(engine);
        return false;
    }
    if (engine->mzg2_store && experts_per_layer < K3_ENGINE_TOP_K) {
        engine_error(error, error_size,
                     "MZG2 requires at least top-k cache slots");
        k3_engine_destroy(engine);
        return false;
    }

    const uint64_t cache_slots =
        (uint64_t)K3_ENGINE_MOE_LAYERS *
        experts_per_layer;
    if (cache_slots > UINT32_MAX ||
        cache_slots > UINT64_MAX / K3_ENGINE_EXPERT_BYTES) {
        engine_error(error, error_size,
                     "K3 expert cache dimensions overflow");
        k3_engine_destroy(engine);
        return false;
    }
    engine->cache_bytes =
        cache_slots * K3_ENGINE_EXPERT_BYTES;
    if (!residency_preflight(
            &engine->model, q8_projections,
            engine->mzg_store ?
                (uint64_t)staging_slots *
                    K3_ENGINE_STAGING_BYTES :
                engine->mzg2_store ?
                    (uint64_t)K3_ENGINE_PREFILL_SLOTS *
                        K3_ENGINE_EXPERT_BYTES :
                    0u,
            engine->cache_bytes, engine->mla_cache_bytes,
            engine->index_key_cache_bytes,
            engine->dsa_topk_workspace_bytes,
            engine->workspace_bytes, staging_slots,
            error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }

    k3_engine_stats measured;
    memset(&measured, 0, sizeof(measured));
    if (!k3_static_store_load(
            &engine->static_store, &engine->model,
            q8_projections, &measured.static_store,
            error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }

    hipError_t status =
        hipMalloc(&engine->cache, engine->cache_bytes);
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "K3 device cache allocation failed: %s",
                     hipGetErrorString(status));
        k3_engine_destroy(engine);
        return false;
    }
    if (!k3_expert_cache_create(
            &engine->cache_policy,
            K3_ENGINE_MOE_LAYERS,
            experts_per_layer,
            error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }
    {
        const char *dlfu_env = getenv("MOONSHINE_K3_CACHE_DLFU_HL");
        if (dlfu_env && dlfu_env[0]) {
            char *end = NULL;
            const float hl = strtof(dlfu_env, &end);
            if (end == dlfu_env || *end != '\0' || !isfinite(hl) || hl < 0.0f) {
                engine_error(error, error_size, "invalid MOONSHINE_K3_CACHE_DLFU_HL value");
                k3_engine_destroy(engine);
                return false;
            }
            if (hl > 0.0f && !k3_expert_cache_set_dlfu(engine->cache_policy, hl)) {
                engine_error(error, error_size, "failed enabling K3 DLFU cache policy");
                k3_engine_destroy(engine);
                return false;
            }
        }
    }

    if (!hip_allocate_zero(
            &engine->kda_state, K3_ENGINE_KDA_STATE_BYTES,
            "KDA state", error, error_size) ||
        !hip_allocate_zero(
            &engine->kda_conv, K3_ENGINE_KDA_CONV_BYTES,
            "KDA convolution state", error, error_size) ||
        !hip_allocate_zero(
            &engine->mla_cache, engine->mla_cache_bytes,
            "MLA token cache", error, error_size) ||
        !hip_allocate_zero(
            &engine->index_key_cache, engine->index_key_cache_bytes,
            "DSA index-key cache", error, error_size) ||
        !hip_allocate_zero(
            &engine->dsa_topk_workspace, engine->dsa_topk_workspace_bytes,
            "DSA top-k workspace", error, error_size) ||
        !hip_allocate_zero(
            (void **)&engine->mla_packed_keys,
            K3_ENGINE_MLA_PACKED_BYTES,
            "MLA packed keys", error, error_size) ||
        !hip_allocate_zero(
            &engine->workspace, engine->workspace_bytes,
            "K3 workspace", error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }

    engine->staging_host = (void **)calloc(
        staging_slots, sizeof(*engine->staging_host));
    engine->staging_device = (void **)calloc(
        staging_slots, sizeof(*engine->staging_device));
    engine->mzg_staging_host = engine->mzg_store ?
        (void **)calloc(
            staging_slots, sizeof(*engine->mzg_staging_host)) :
        NULL;
    engine->staging_iov = (struct iovec *)calloc(
        staging_slots, sizeof(*engine->staging_iov));
    if (!engine->staging_host ||
        !engine->staging_device ||
        (engine->mzg_store && !engine->mzg_staging_host) ||
        !engine->staging_iov) {
        engine_error(error, error_size,
                     "K3 staging table allocation failed");
        k3_engine_destroy(engine);
        return false;
    }
    if (engine->mzg2_store) {
        status = hipHostMalloc(
            (void **)&engine->mzg2_errors_host,
            (size_t)staging_slots * sizeof(*engine->mzg2_errors_host),
            hipHostMallocMapped);
        if (status == hipSuccess) {
            status = hipHostGetDevicePointer(
                (void **)&engine->mzg2_errors_device,
                engine->mzg2_errors_host, 0);
        }
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "MZG2 error flags failed: %s",
                         hipGetErrorString(status));
            k3_engine_destroy(engine);
            return false;
        }
        memset(
            engine->mzg2_errors_host, 0,
            (size_t)staging_slots *
                sizeof(*engine->mzg2_errors_host));
        for (uint32_t buffer = 0u;
             buffer < K3_ENGINE_PREFILL_SLOTS; buffer++) {
            status = hipMalloc(
                &engine->mzg2_prefill_output[buffer],
                K3_ENGINE_EXPERT_BYTES);
            if (status != hipSuccess) {
                engine_error(
                    error, error_size,
                    "MZG2 prefill output %u failed: %s",
                    buffer, hipGetErrorString(status));
                k3_engine_destroy(engine);
                return false;
            }
        }
    }
    for (uint32_t slot = 0u; slot < K3_ENGINE_PREFILL_SLOTS; slot++) {
        if (hipEventCreateWithFlags(
                &engine->prefill_slot_done[slot],
                hipEventDisableTiming) != hipSuccess) {
            engine_error(error, error_size,
                         "K3 prefill slot event creation failed");
            k3_engine_destroy(engine);
            return false;
        }
    }
    if (!k3_prefill_route_index_create(
            &engine->prefill_route_index, K3_ENGINE_EXPERTS)) {
        engine_error(error, error_size,
                     "K3 prefill route index creation failed");
        k3_engine_destroy(engine);
        return false;
    }
    for (uint16_t slot = 0; slot < staging_slots; slot++) {
        status = hipHostMalloc(
            &engine->staging_host[slot],
            K3_ENGINE_STAGING_BYTES,
            hipHostMallocMapped);
        if (status == hipSuccess) {
            status = hipHostGetDevicePointer(
                &engine->staging_device[slot],
                engine->staging_host[slot], 0);
        }
        if (status != hipSuccess ||
            (uintptr_t)engine->staging_host[slot] % 4096u != 0u) {
            engine_error(error, error_size,
                         "K3 staging slot %u failed: %s",
                         slot, hipGetErrorString(status));
            k3_engine_destroy(engine);
            return false;
        }
        if (engine->mzg_store) {
            const int allocation_status = posix_memalign(
                &engine->mzg_staging_host[slot], 4096u,
                K3_ENGINE_STAGING_BYTES);
            if (allocation_status != 0) {
                engine_error(
                    error, error_size,
                    "K3 MZG input slot %u failed: %s",
                    slot, strerror(allocation_status));
                k3_engine_destroy(engine);
                return false;
            }
        }
        engine->staging_iov[slot].iov_base =
            engine->mzg_store ?
                engine->mzg_staging_host[slot] :
                engine->staging_host[slot];
        engine->staging_iov[slot].iov_len =
            K3_ENGINE_STAGING_BYTES;
    }
    const bool dual_drive =
        k3_mzg2_store_has_mirror(engine->mzg2_store) ||
        k3_st_model_has_mirror(&engine->model);
    if (!k3_striped_io_create(
            &engine->staging_ring,
            engine->staging_iov, staging_slots, dual_drive,
            error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }
    if (!pack_mla_keys(
            engine, &measured.mla_pack_seconds,
            error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }
    if (!allocate_decode_scratch(
            engine, error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }
    engine->zero_bubble_tail = true;
    {
        const char *sync_env = getenv("MOONSHINE_K3_SYNC_TAIL");
        if (sync_env && strcmp(sync_env, "1") == 0) engine->zero_bubble_tail = false;
        engine->demand_stream_qd = K3_ENGINE_STREAM_QD;
        const char *qd_env = getenv("MOONSHINE_K3_STREAM_QD");
        if (qd_env && qd_env[0]) {
            unsigned long q = strtoul(qd_env, NULL, 10);
            if (q >= 1ul && q <= K3_ENGINE_TOP_K) engine->demand_stream_qd = (uint32_t)q;
        }
    }
    if (hipEventCreateWithFlags(&engine->expert_done_event, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&engine->shared_done_event, hipEventDisableTiming) != hipSuccess) {
        engine_error(error, error_size, "K3 decode tail event creation failed");
        k3_engine_destroy(engine);
        return false;
    }
    if (!ep_init_optional(engine, engine->experts_per_layer, error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }
    if (!rlens_init_from_env(engine, error, error_size)) {
        k3_engine_destroy(engine);
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &startup_end);
    measured.cache_slots = (uint32_t)cache_slots;
    measured.cache_bytes = engine->cache_bytes;
    measured.index_cache_bytes = engine->index_key_cache_bytes;
    measured.dsa_workspace_bytes =
        engine->dsa_topk_workspace_bytes +
        engine->dsa_memory.attention_workspace_bytes;
    measured.state_bytes =
        K3_ENGINE_KDA_STATE_BYTES +
        K3_ENGINE_KDA_CONV_BYTES +
        engine->mla_cache_bytes +
        engine->index_key_cache_bytes +
        engine->dsa_topk_workspace_bytes +
        K3_ENGINE_MLA_PACKED_BYTES +
        engine->workspace_bytes;
    measured.staging_slots = staging_slots;
    measured.staging_bytes =
        (uint64_t)staging_slots * K3_ENGINE_STAGING_BYTES *
            (engine->mzg_store ? 2u : 1u) +
        (engine->mzg2_store ?
            (uint64_t)K3_ENGINE_PREFILL_SLOTS *
                K3_ENGINE_EXPERT_BYTES :
            0u);
    measured.mzg_expert_store = engine->mzg_store != NULL;
    measured.mzg2_store = engine->mzg2_store != NULL;
    measured.standalone_bundle = engine->bundle_mode;
    measured.startup_seconds =
        elapsed_seconds(startup_start, startup_end);
    engine->causal_state_valid = true;
    if (stats) *stats = measured;
    *out = engine;
    return true;
}

extern "C" const k3_static_weight *k3_engine_find_weight(
        const k3_engine *engine,
        const char *name) {
    return engine ?
        k3_static_store_find(engine->static_store, name) :
        NULL;
}

extern "C" void *k3_engine_cache_slot(
        k3_engine *engine,
        uint32_t global_slot) {
    if (!engine ||
        global_slot >=
            (uint32_t)K3_ENGINE_MOE_LAYERS *
                engine->experts_per_layer) {
        return NULL;
    }
    return engine->cache +
        (uint64_t)global_slot * K3_ENGINE_EXPERT_BYTES;
}

extern "C" void *k3_engine_staging_host(
        k3_engine *engine,
        uint16_t slot) {
    return engine && slot < engine->staging_slots ?
        engine->staging_host[slot] : NULL;
}

extern "C" void *k3_engine_staging_device(
        k3_engine *engine,
        uint16_t slot) {
    return engine && slot < engine->staging_slots ?
        engine->staging_device[slot] : NULL;
}

static const k3_static_weight *required_weight(
        k3_engine *engine,
        const char *name,
        char *error,
        size_t error_size) {
    const k3_static_weight *weight =
        k3_static_store_find(engine->static_store, name);
    if (!weight) {
        engine_error(error, error_size,
                     "missing engine weight %s", name);
    }
    return weight;
}

static const k3_static_weight *required_layer_weight(
        k3_engine *engine,
        uint32_t layer,
        const char *suffix,
        char *error,
        size_t error_size) {
    char name[256];
    int length = snprintf(
        name, sizeof(name),
        "language_model.model.layers.%u.%s", layer, suffix);
    if (length < 0 || (size_t)length >= sizeof(name)) {
        engine_error(error, error_size,
                     "layer-%u weight name overflow", layer);
        return NULL;
    }
    return required_weight(engine, name, error, error_size);
}

static bool find_expert_layout(
        k3_engine *engine,
        uint32_t layer,
        uint32_t expert,
        k3_engine_expert_layout *layout,
        char *error,
        size_t error_size) {
    static const char *suffix[K3_ENGINE_EXPERT_TENSOR_COUNT] = {
        "w1.weight_packed", "w1.weight_scale",
        "w2.weight_packed", "w2.weight_scale",
        "w3.weight_packed", "w3.weight_scale",
    };
    static const uint64_t bundle_relative[K3_ENGINE_EXPERT_TENSOR_COUNT] = {
        UINT64_C(0), UINT64_C(5505024), UINT64_C(5849088),
        UINT64_C(11354112), UINT64_C(11698176), UINT64_C(17203200),
    };
    if (engine->bundle_mode) {
        if (!engine->mzg2_store) {
            engine_error(error, error_size,
                         "standalone bundle requires MZG2");
            return false;
        }
        k3_mzg2_span span;
        if (!k3_mzg2_store_span(
                engine->mzg2_store, layer, expert, &span) ||
            span.bytes > K3_ENGINE_STAGING_BYTES) {
            engine_error(error, error_size,
                         "missing/oversized bundle MZG2 layer-%u expert-%u",
                         layer, expert);
            return false;
        }
        memset(layout, 0, sizeof(*layout));
        layout->codec = K3_ENGINE_EXPERT_MZG2;
        layout->read_fd = span.direct_fd;
        layout->mirror_fd = span.mirror_direct_fd;
        layout->read_offset = span.offset;
        layout->read_bytes = span.bytes;
        layout->split_bytes = span.split_bytes;
        layout->shard = (uint16_t)(layer - 1u);
        layout->physical_start =
            (uint64_t)expert * K3_ENGINE_EXPERT_BYTES;
        layout->aligned_start = span.offset;
        layout->aligned_bytes = span.bytes;
        for (uint32_t index = 0u;
             index < K3_ENGINE_EXPERT_TENSOR_COUNT; index++) {
            layout->relative[index] = bundle_relative[index];
        }
        return true;
    }
    const k3_st_tensor *tensor[K3_ENGINE_EXPERT_TENSOR_COUNT];
    char name[256];
    memset(layout, 0, sizeof(*layout));
    for (uint32_t i = 0;
         i < K3_ENGINE_EXPERT_TENSOR_COUNT; i++) {
        int length = snprintf(
            name, sizeof(name),
            "language_model.model.layers.%u.block_sparse_moe."
            "experts.%u.%s", layer, expert, suffix[i]);
        if (length < 0 || (size_t)length >= sizeof(name)) {
            engine_error(error, error_size,
                         "layer-%u expert-%u name overflow",
                         layer, expert);
            return false;
        }
        tensor[i] = k3_st_find(&engine->model, name);
        if (!tensor[i]) {
            engine_error(error, error_size,
                         "missing layer-%u expert-%u tensor %s",
                         layer, expert, suffix[i]);
            return false;
        }
        if (i > 0u && tensor[i]->shard != tensor[0]->shard) {
            engine_error(error, error_size,
                         "layer-%u expert-%u crosses shards",
                         layer, expert);
            return false;
        }
    }
    const uint64_t start = tensor[0]->physical_offset;
    const uint64_t end =
        tensor[K3_ENGINE_EXPERT_TENSOR_COUNT - 1u]->physical_offset +
        tensor[K3_ENGINE_EXPERT_TENSOR_COUNT - 1u]->byte_length;
    if (end < start || end - start != K3_ENGINE_EXPERT_BYTES) {
        engine_error(error, error_size,
                     "layer-%u expert-%u has invalid physical span",
                     layer, expert);
        return false;
    }
    layout->physical_start = start;
    layout->aligned_start = start & ~UINT64_C(4095);
    const uint64_t aligned_end =
        (end + UINT64_C(4095)) & ~UINT64_C(4095);
    if (aligned_end < layout->aligned_start ||
        aligned_end - layout->aligned_start >
            K3_ENGINE_STAGING_BYTES) {
        engine_error(error, error_size,
                     "layer-%u expert-%u exceeds staging slot",
                     layer, expert);
        return false;
    }
    layout->aligned_bytes =
        (uint32_t)(aligned_end - layout->aligned_start);
    layout->shard = tensor[0]->shard;
    layout->read_fd =
        engine->model.shards[layout->shard].direct_fd;
    layout->mirror_fd =
        engine->model.shards[layout->shard].mirror_direct_fd;
    layout->read_offset = layout->aligned_start;
    layout->read_bytes = layout->aligned_bytes;
    layout->split_bytes = (layout->mirror_fd >= 0) ?
        (uint32_t)k3_striped_io_compute_split(
            layout->read_bytes,
            k3_st_model_mirror_split_pct(&engine->model),
            4096u) :
        0u;
    if (engine->mzg2_store) {
        k3_mzg2_span span;
        if (k3_mzg2_store_span(
                engine->mzg2_store, layer, expert, &span)) {
            if (span.bytes > K3_ENGINE_STAGING_BYTES) {
                engine_error(
                    error, error_size,
                    "oversized MZG2 layer-%u expert-%u",
                    layer, expert);
                return false;
            }
            layout->codec = K3_ENGINE_EXPERT_MZG2;
            layout->read_fd = span.direct_fd;
            layout->mirror_fd = span.mirror_direct_fd;
            layout->read_offset = span.offset;
            layout->read_bytes = span.bytes;
            layout->split_bytes = span.split_bytes;
        }
    } else if (engine->mzg_store) {
        k3_mzg_span span;
        if (!k3_mzg_store_span(
                engine->mzg_store, layer, expert, &span) ||
            span.bytes > K3_ENGINE_STAGING_BYTES) {
            engine_error(
                error, error_size,
                "missing/oversized MZG layer-%u expert-%u",
                layer, expert);
            return false;
        }
        layout->codec = K3_ENGINE_EXPERT_MZG1;
        layout->read_fd = span.direct_fd;
        layout->mirror_fd = -1;
        layout->read_offset = span.offset;
        layout->read_bytes = span.bytes;
        layout->split_bytes = 0u;
    }
    for (uint32_t i = 0;
         i < K3_ENGINE_EXPERT_TENSOR_COUNT; i++) {
        if (tensor[i]->physical_offset < start ||
            tensor[i]->physical_offset + tensor[i]->byte_length > end) {
            engine_error(error, error_size,
                         "layer-%u expert-%u tensor span is invalid",
                         layer, expert);
            return false;
        }
        layout->relative[i] =
            tensor[i]->physical_offset - start;
    }
    return true;
}

static bool launch_expert(
        k3_engine *engine,
        uint32_t rank,
        uint8_t *base,
        const k3_engine_expert_layout *layout) {
    return
        k3_rocm_mxfp4_gemv_bf16(
            engine->moe_scratch[M_EXPERT_GATE],
            base + layout->relative[0],
            base + layout->relative[1],
            engine->moe_scratch[M_LATENT],
            K3_ENGINE_EXPERT_HIDDEN, K3_ENGINE_LATENT,
            engine->expert_stream) &&
        k3_rocm_mxfp4_gemv_bf16(
            engine->moe_scratch[M_EXPERT_UP],
            base + layout->relative[4],
            base + layout->relative[5],
            engine->moe_scratch[M_LATENT],
            K3_ENGINE_EXPERT_HIDDEN, K3_ENGINE_LATENT,
            engine->expert_stream) &&
        k3_rocm_situ_bf16(
            engine->moe_scratch[M_EXPERT_ACTIVATION],
            engine->moe_scratch[M_EXPERT_GATE],
            engine->moe_scratch[M_EXPERT_UP],
            K3_ENGINE_EXPERT_HIDDEN, 4.0f, 25.0f,
            engine->expert_stream) &&
        k3_rocm_mxfp4_gemv_bf16(
            (uint8_t *)engine->moe_scratch[M_EXPERT_OUTPUTS] +
                (uint64_t)rank * K3_ENGINE_LATENT * sizeof(uint16_t),
            base + layout->relative[2],
            base + layout->relative[3],
            engine->moe_scratch[M_EXPERT_ACTIVATION],
            K3_ENGINE_LATENT, K3_ENGINE_EXPERT_HIDDEN,
            engine->expert_stream);
}

static uint64_t expert_required_read_bytes(
        const k3_engine_expert_layout *layout) {
    return layout->codec != K3_ENGINE_EXPERT_RAW ?
        layout->read_bytes :
        layout->physical_start - layout->aligned_start +
            K3_ENGINE_EXPERT_BYTES;
}

static k3_striped_io_req make_expert_request(
        const k3_engine *engine,
        uint32_t rank,
        const k3_engine_expert_layout *layout) {
    (void)engine;
    k3_striped_io_req request;
    request.fd0 = layout->read_fd;
    request.fd1 = layout->mirror_fd;
    request.offset = layout->read_offset;
    request.bytes = layout->read_bytes;
    request.min_bytes = (uint32_t)expert_required_read_bytes(layout);
    request.split_bytes = layout->split_bytes;
    request.slot = (uint16_t)rank;
    request.user_data = rank;
    return request;
}

static bool decode_mzg_expert(
        k3_engine *engine,
        const k3_engine_expert_layout *layout,
        uint32_t layer,
        uint32_t expert,
        uint16_t buffer,
        void *destination,
        char *error,
        size_t error_size) {
    if (layout->codec != K3_ENGINE_EXPERT_MZG1) return true;
    if (!engine->mzg_store || !engine->mzg_staging_host ||
        buffer >= engine->staging_slots ||
        !destination) {
        engine_error(error, error_size,
                     "invalid MZG decode destination");
        return false;
    }
    return k3_mzg_store_decode(
        engine->mzg_store, layer, expert,
        engine->mzg_staging_host[buffer],
        layout->read_bytes, destination,
        error, error_size);
}

#include "k3_engine_rlens.inc"

static void abort_layer_moe(k3_engine *engine, uint16_t cache_layer) {
    k3_striped_io_drain_ignore(engine->staging_ring);
    rlens_drain_all(engine);
    (void)hipStreamSynchronize(engine->expert_stream);
    (void)hipStreamSynchronize(engine->shared_stream);
    k3_expert_cache_abort(engine->cache_policy, cache_layer);
}

#include "k3_engine_ep.inc"

static bool launch_kda_attention(
        k3_engine *engine,
        uint32_t layer,
        const void *normalized,
        void *attention,
        char *error,
        size_t error_size) {
#define KDA_WEIGHT(variable, suffix)                                        \
    const k3_static_weight *variable = required_layer_weight(               \
        engine, layer, suffix, error, error_size);                           \
    if (!variable) return false
    KDA_WEIGHT(q_proj, "self_attn.q_proj.weight");
    KDA_WEIGHT(k_proj, "self_attn.k_proj.weight");
    KDA_WEIGHT(v_proj, "self_attn.v_proj.weight");
    KDA_WEIGHT(q_conv, "self_attn.q_conv1d.weight");
    KDA_WEIGHT(k_conv, "self_attn.k_conv1d.weight");
    KDA_WEIGHT(v_conv, "self_attn.v_conv1d.weight");
    KDA_WEIGHT(f_a, "self_attn.f_a_proj.weight");
    KDA_WEIGHT(f_b, "self_attn.f_b_proj.weight");
    KDA_WEIGHT(b_proj, "self_attn.b_proj.weight");
    KDA_WEIGHT(a_log, "self_attn.A_log");
    KDA_WEIGHT(dt_bias, "self_attn.dt_bias");
    KDA_WEIGHT(g_proj, "self_attn.g_proj.weight");
    KDA_WEIGHT(o_norm, "self_attn.o_norm.weight");
    KDA_WEIGHT(o_proj, "self_attn.o_proj.weight");
#undef KDA_WEIGHT
    const uint32_t kda_index = layer - layer / 4u;
    const uint64_t conv_vector_bytes =
        (uint64_t)K3_ENGINE_KDA_INNER * 4u * sizeof(uint16_t);
    const uint64_t conv_layer_bytes = 3u * conv_vector_bytes;
    const uint64_t state_layer_bytes =
        (uint64_t)K3_ENGINE_HEADS *
        K3_ENGINE_KDA_HEAD_DIM *
        K3_ENGINE_KDA_HEAD_DIM * sizeof(float);
    uint8_t *conv = (uint8_t *)engine->kda_conv +
        (uint64_t)kda_index * conv_layer_bytes;
    uint8_t *state = (uint8_t *)engine->kda_state +
        (uint64_t)kda_index * state_layer_bytes;
    if (!k3_static_weight_gemv_bf16(
            q_proj, engine->scratch[S_Q_PROJECTION],
            normalized, NULL) ||
        !k3_static_weight_gemv_bf16(
            k_proj, engine->scratch[S_K_PROJECTION],
            normalized, NULL) ||
        !k3_static_weight_gemv_bf16(
            v_proj, engine->scratch[S_V_PROJECTION],
            normalized, NULL) ||
        !k3_rocm_short_conv4_silu_bf16_f32_weight(
            engine->scratch[S_Q], conv,
            engine->scratch[S_Q_PROJECTION],
            q_conv->data, K3_ENGINE_KDA_INNER, NULL) ||
        !k3_rocm_short_conv4_silu_bf16_f32_weight(
            engine->scratch[S_K], conv + conv_vector_bytes,
            engine->scratch[S_K_PROJECTION],
            k_conv->data, K3_ENGINE_KDA_INNER, NULL) ||
        !k3_rocm_short_conv4_silu_bf16_f32_weight(
            engine->scratch[S_V], conv + 2u * conv_vector_bytes,
            engine->scratch[S_V_PROJECTION],
            v_conv->data, K3_ENGINE_KDA_INNER, NULL) ||
        !k3_static_weight_gemv_bf16(
            f_a, engine->scratch[S_F_A], normalized, NULL) ||
        !k3_static_weight_gemv_bf16(
            f_b, engine->scratch[S_RAW_GATE],
            engine->scratch[S_F_A], NULL) ||
        !k3_static_weight_gemv_bf16(
            b_proj, engine->scratch[S_RAW_BETA],
            normalized, NULL) ||
        !k3_rocm_kda_recurrent_bf16_f32_state(
            engine->scratch[S_KDA], state,
            engine->scratch[S_Q], engine->scratch[S_K],
            engine->scratch[S_V], engine->scratch[S_RAW_GATE],
            engine->scratch[S_RAW_BETA], a_log->data, dt_bias->data,
            K3_ENGINE_HEADS, K3_ENGINE_KDA_HEAD_DIM,
            -5.0f, NULL) ||
        !k3_static_weight_gemv_bf16(
            g_proj, engine->scratch[S_OUTPUT_GATE],
            normalized, NULL) ||
        !k3_rocm_rms_norm_sigmoid_gate_bf16_f32_weight(
            engine->scratch[S_GATED], engine->scratch[S_KDA],
            engine->scratch[S_OUTPUT_GATE], o_norm->data,
            K3_ENGINE_HEADS, K3_ENGINE_KDA_HEAD_DIM,
            1e-5f, NULL) ||
        !k3_static_weight_gemv_bf16(
            o_proj, attention, engine->scratch[S_GATED], NULL)) {
        engine_error(error, error_size,
                     "layer-%u KDA launch failed", layer);
        return false;
    }
    return true;
}

static bool launch_dsa_index_scores(
        k3_engine *engine,
        void *scores,
        void *dot_products,
        const void *index_q,
        const void *index_cache,
        const void *head_weights,
        uint32_t visible_tokens) {
    const uint32_t index_heads = engine->model_profile.dsa.index_num_heads;
    const uint32_t index_dim = engine->model_profile.dsa.index_head_dim;
    if (visible_tokens < K31_DSA_DENSE_MIN_ROWS) {
        return k31_dsa_index_scores_f32(
            scores, index_q, index_cache, head_weights, NULL, NULL,
            1u, visible_tokens, index_heads, index_dim, NULL);
    }
    return k3_rocm_blas_bf16_gemm_f32(
               engine->blas, dot_products, index_cache, index_q,
               index_heads, visible_tokens, index_dim, NULL) &&
           k31_dsa_index_reduce_f32(
               scores, dot_products, head_weights, NULL, NULL,
               visible_tokens, index_heads, index_dim, NULL);
}

static bool launch_dsa_value_attention(
        k3_engine *engine,
        void *latent,
        void *scores,
        void *probabilities,
        void *gathered,
        const void *absorbed_q,
        const void *cache,
        const void *selected_ids,
        uint32_t selected_count) {
    if (selected_count < K31_DSA_DENSE_MIN_ROWS) {
        return k31_dsa_sparse_attention_bf16(
            latent, scores, probabilities, absorbed_q, cache, selected_ids,
            selected_count, K3_ENGINE_HEADS, K3_ENGINE_MLA_CACHE_DIM,
            K3_ENGINE_MLA_LATENT, 0.07216878364870322f, NULL);
    }
    if (selected_ids &&
        !k3_rocm_gather_rows_bf16(
            gathered, cache, selected_ids, selected_count,
            K3_ENGINE_MLA_CACHE_DIM, NULL)) {
        return false;
    }
    return k3_rocm_blas_mla_attention_bf16(
        engine->blas, latent, scores, probabilities, absorbed_q,
        selected_ids ? gathered : cache,
        K3_ENGINE_HEADS, selected_count, NULL);
}

static bool launch_mla_attention(
        k3_engine *engine,
        uint32_t layer,
        const void *normalized,
        void *attention,
        char *error,
        size_t error_size) {
#define MLA_WEIGHT(variable, suffix)                                        \
    const k3_static_weight *variable = required_layer_weight(               \
        engine, layer, suffix, error, error_size);                           \
    if (!variable) return false
    MLA_WEIGHT(q_a, "self_attn.q_a_proj.weight");
    MLA_WEIGHT(q_a_norm, "self_attn.q_a_layernorm.weight");
    MLA_WEIGHT(q_b, "self_attn.q_b_proj.weight");
    MLA_WEIGHT(kv_a, "self_attn.kv_a_proj_with_mqa.weight");
    MLA_WEIGHT(kv_a_norm, "self_attn.kv_a_layernorm.weight");
    MLA_WEIGHT(kv_b, "self_attn.kv_b_proj.weight");
    MLA_WEIGHT(gate, "self_attn.g_proj.weight");
    MLA_WEIGHT(o_proj, "self_attn.o_proj.weight");
    MLA_WEIGHT(index_q, "self_attn.indexer.wq_b.weight");
    MLA_WEIGHT(index_key, "self_attn.indexer.wk.weight");
    MLA_WEIGHT(index_weights, "self_attn.indexer.weights_proj.weight");
    MLA_WEIGHT(index_norm, "self_attn.indexer.k_norm.weight");
    MLA_WEIGHT(index_bias, "self_attn.indexer.k_norm.bias");
#undef MLA_WEIGHT
    const uint32_t mla_index =
        layer == 92u ? 23u : layer / 4u;
    uint64_t mla_offset = 0u;
    uint64_t index_offset = 0u;
    if (!k31_dsa_cache_offsets(
            &engine->dsa_memory, mla_index, engine->token_position,
            &mla_offset, &index_offset)) {
        engine_error(error, error_size,
                     "layer-%u DSA cache addressing failed", layer);
        return false;
    }
    uint8_t *cache = (uint8_t *)engine->mla_cache +
        (uint64_t)mla_index * engine->dsa_memory.mla_layer_bytes;
    uint16_t *cache_row = (uint16_t *)(
        (uint8_t *)engine->mla_cache + mla_offset);
    uint8_t *index_cache = (uint8_t *)engine->index_key_cache +
        (uint64_t)mla_index * engine->dsa_memory.index_layer_bytes;
    uint16_t *index_row = (uint16_t *)(
        (uint8_t *)engine->index_key_cache + index_offset);
    uint8_t *packed_key =
        engine->mla_packed_keys +
        (uint64_t)mla_index *
            K3_ENGINE_MLA_PACKED_ELEMENTS *
            sizeof(uint16_t);
    uint8_t *workspace = (uint8_t *)engine->workspace;
    void *index_scores = workspace;
    void *selected_ids = workspace +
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
    const uint32_t selected_count =
        engine->token_position + 1u < engine->model_profile.dsa.index_topk ?
            engine->token_position + 1u : engine->model_profile.dsa.index_topk;
    const bool needs_topk =
        engine->token_position + 1u > engine->model_profile.dsa.index_topk;
#define DSA_DECODE_STEP(label, expression)                                  \
    do {                                                                    \
        if (!(expression)) {                                                \
            const hipError_t step_status = hipStreamSynchronize(NULL);       \
            engine_error(error, error_size,                                 \
                         "layer-%u DSA %s failed: %s",                      \
                         layer, label, hipGetErrorString(step_status));       \
            return false;                                                   \
        }                                                                   \
    } while (0)
    DSA_DECODE_STEP("q_a", k3_static_weight_gemv_bf16(
        q_a, engine->mla_scratch[A_MLA_Q_A], normalized, NULL));
    DSA_DECODE_STEP("q_a_norm", k3_rocm_rms_norm_bf16(
        engine->mla_scratch[A_MLA_Q_A_NORM], engine->mla_scratch[A_MLA_Q_A],
        q_a_norm->data, 1u, K3_ENGINE_MLA_Q_LORA, 1e-5f, NULL));
    DSA_DECODE_STEP("q_b", k3_static_weight_gemv_bf16(
        q_b, engine->mla_scratch[A_MLA_Q], engine->mla_scratch[A_MLA_Q_A_NORM],
        NULL));
    DSA_DECODE_STEP("kv_a", k3_static_weight_gemv_bf16(
        kv_a, engine->mla_scratch[A_MLA_KV], normalized, NULL));
    DSA_DECODE_STEP("cache_norm", k3_rocm_rms_norm_bf16(
        cache_row, engine->mla_scratch[A_MLA_KV], kv_a_norm->data,
        1u, K3_ENGINE_MLA_LATENT, 1e-5f, NULL));
    DSA_DECODE_STEP("cache_tail", hipMemcpyAsync(
        cache_row + K3_ENGINE_MLA_LATENT,
        (const uint16_t *)engine->mla_scratch[A_MLA_KV] + K3_ENGINE_MLA_LATENT,
        64u * sizeof(uint16_t), hipMemcpyDeviceToDevice, NULL) == hipSuccess);
    if (needs_topk) {
        DSA_DECODE_STEP("index_q", k3_static_weight_gemv_bf16(
            index_q, engine->dsa_scratch[A_DSA_QUERY],
            engine->mla_scratch[A_MLA_Q_A_NORM], NULL));
    }
    DSA_DECODE_STEP("index_key", k3_static_weight_gemv_bf16(
        index_key, engine->dsa_scratch[A_DSA_RAW_KEY], normalized, NULL));
    if (needs_topk) {
        DSA_DECODE_STEP("index_weights", k3_static_weight_gemv_bf16(
            index_weights, engine->dsa_scratch[A_DSA_HEAD_WEIGHTS],
            normalized, NULL));
    }
    DSA_DECODE_STEP("index_layernorm", k31_dsa_layer_norm_bf16(
        index_row, engine->dsa_scratch[A_DSA_RAW_KEY], index_norm->data,
        index_bias->data, 1u, engine->model_profile.dsa.index_head_dim,
        1e-5f, NULL));
    DSA_DECODE_STEP("absorb_q", k3_rocm_mla_absorb_q_bf16(
        engine->mla_scratch[A_MLA_ABSORBED_Q], engine->mla_scratch[A_MLA_Q],
        packed_key, K3_ENGINE_HEADS, NULL));
    if (needs_topk) {
        DSA_DECODE_STEP("index_scores", launch_dsa_index_scores(
            engine, index_scores, index_dots,
            engine->dsa_scratch[A_DSA_QUERY], index_cache,
            engine->dsa_scratch[A_DSA_HEAD_WEIGHTS],
            engine->token_position + 1u));
        DSA_DECODE_STEP("topk", k31_dsa_topk_f32(
            selected_ids, index_scores, engine->token_position + 1u,
            engine->model_profile.dsa.index_topk,
            engine->dsa_topk_workspace, engine->dsa_topk_workspace_bytes,
            NULL));
    }
    DSA_DECODE_STEP("attention", launch_dsa_value_attention(
        engine, latent, scores, probabilities, gathered,
        engine->mla_scratch[A_MLA_ABSORBED_Q], cache,
        needs_topk ? selected_ids : NULL, selected_count));
    DSA_DECODE_STEP("decompress_v", k3_rocm_mla_decompress_v_bf16(
        engine->mla_scratch[A_MLA_VALUE], latent, kv_b->data,
        K3_ENGINE_HEADS, NULL));
    DSA_DECODE_STEP("gate", k3_static_weight_gemv_bf16(
        gate, engine->mla_scratch[A_MLA_GATE], normalized, NULL));
    DSA_DECODE_STEP("output_gate", k3_rocm_sigmoid_mul_bf16(
        engine->mla_scratch[A_MLA_GATED], engine->mla_scratch[A_MLA_VALUE],
        engine->mla_scratch[A_MLA_GATE], K3_ENGINE_KDA_INNER, NULL));
    DSA_DECODE_STEP("o_proj", k3_static_weight_gemv_bf16(
        o_proj, attention, engine->mla_scratch[A_MLA_GATED], NULL));
#undef DSA_DECODE_STEP
    return true;
}

extern "C" bool k3_engine_decode_layer0(
        k3_engine *engine,
        const void *input,
        void *output,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !input || !output ||
        !engine->causal_state_valid ||
        engine->decoded_layers != 0u) {
        engine_error(error, error_size,
                     "invalid or out-of-sequence layer-0 decode");
        return false;
    }
#define WEIGHT(variable, suffix)                                            \
    const k3_static_weight *variable = required_weight(                     \
        engine, "language_model.model.layers.0." suffix,                    \
        error, error_size);                                                 \
    if (!variable) return false
    WEIGHT(input_norm, "input_layernorm.weight");
    WEIGHT(q_proj, "self_attn.q_proj.weight");
    WEIGHT(k_proj, "self_attn.k_proj.weight");
    WEIGHT(v_proj, "self_attn.v_proj.weight");
    WEIGHT(q_conv, "self_attn.q_conv1d.weight");
    WEIGHT(k_conv, "self_attn.k_conv1d.weight");
    WEIGHT(v_conv, "self_attn.v_conv1d.weight");
    WEIGHT(f_a, "self_attn.f_a_proj.weight");
    WEIGHT(f_b, "self_attn.f_b_proj.weight");
    WEIGHT(b_proj, "self_attn.b_proj.weight");
    WEIGHT(a_log, "self_attn.A_log");
    WEIGHT(dt_bias, "self_attn.dt_bias");
    WEIGHT(g_proj, "self_attn.g_proj.weight");
    WEIGHT(o_norm, "self_attn.o_norm.weight");
    WEIGHT(o_proj, "self_attn.o_proj.weight");
    WEIGHT(mlp_res_norm, "mlp_res_norm.weight");
    WEIGHT(mlp_res_proj, "mlp_res_proj.weight");
    WEIGHT(post_norm, "post_attention_layernorm.weight");
    WEIGHT(dense_gate, "mlp.gate_proj.weight");
    WEIGHT(dense_up, "mlp.up_proj.weight");
    WEIGHT(dense_down, "mlp.down_proj.weight");
#undef WEIGHT

    const uint64_t hidden_bytes =
        (uint64_t)K3_ENGINE_HIDDEN * sizeof(uint16_t);
    const uint64_t conv_bytes =
        (uint64_t)K3_ENGINE_KDA_INNER * 4u * sizeof(uint16_t);
    uint8_t *conv = (uint8_t *)engine->kda_conv;
    if (hipMemcpyAsync(
            engine->attn_res_blocks, input, hidden_bytes,
            hipMemcpyDeviceToDevice, NULL) != hipSuccess ||
        !k3_rocm_rms_norm_bf16(
            engine->scratch[S_NORM], input, input_norm->data,
            1u, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_static_weight_gemv_bf16(
            q_proj, engine->scratch[S_Q_PROJECTION],
            engine->scratch[S_NORM], NULL) ||
        !k3_static_weight_gemv_bf16(
            k_proj, engine->scratch[S_K_PROJECTION],
            engine->scratch[S_NORM], NULL) ||
        !k3_static_weight_gemv_bf16(
            v_proj, engine->scratch[S_V_PROJECTION],
            engine->scratch[S_NORM], NULL) ||
        !k3_rocm_short_conv4_silu_bf16_f32_weight(
            engine->scratch[S_Q], conv,
            engine->scratch[S_Q_PROJECTION],
            q_conv->data, K3_ENGINE_KDA_INNER, NULL) ||
        !k3_rocm_short_conv4_silu_bf16_f32_weight(
            engine->scratch[S_K], conv + conv_bytes,
            engine->scratch[S_K_PROJECTION],
            k_conv->data, K3_ENGINE_KDA_INNER, NULL) ||
        !k3_rocm_short_conv4_silu_bf16_f32_weight(
            engine->scratch[S_V], conv + 2u * conv_bytes,
            engine->scratch[S_V_PROJECTION],
            v_conv->data, K3_ENGINE_KDA_INNER, NULL) ||
        !k3_static_weight_gemv_bf16(
            f_a, engine->scratch[S_F_A],
            engine->scratch[S_NORM], NULL) ||
        !k3_static_weight_gemv_bf16(
            f_b, engine->scratch[S_RAW_GATE],
            engine->scratch[S_F_A], NULL) ||
        !k3_static_weight_gemv_bf16(
            b_proj, engine->scratch[S_RAW_BETA],
            engine->scratch[S_NORM], NULL) ||
        !k3_rocm_kda_recurrent_bf16_f32_state(
            engine->scratch[S_KDA], engine->kda_state,
            engine->scratch[S_Q], engine->scratch[S_K],
            engine->scratch[S_V], engine->scratch[S_RAW_GATE],
            engine->scratch[S_RAW_BETA], a_log->data, dt_bias->data,
            K3_ENGINE_HEADS, K3_ENGINE_KDA_HEAD_DIM,
            -5.0f, NULL) ||
        !k3_static_weight_gemv_bf16(
            g_proj, engine->scratch[S_OUTPUT_GATE],
            engine->scratch[S_NORM], NULL) ||
        !k3_rocm_rms_norm_sigmoid_gate_bf16_f32_weight(
            engine->scratch[S_GATED], engine->scratch[S_KDA],
            engine->scratch[S_OUTPUT_GATE], o_norm->data,
            K3_ENGINE_HEADS, K3_ENGINE_KDA_HEAD_DIM,
            1e-5f, NULL) ||
        !k3_static_weight_gemv_bf16(
            o_proj, engine->scratch[S_ATTENTION],
            engine->scratch[S_GATED], NULL) ||
        !k3_rocm_attn_res_bf16(
            engine->scratch[S_MLP_INPUT],
            engine->scratch[S_ATTENTION],
            engine->attn_res_blocks,
            mlp_res_norm->data, mlp_res_proj->data,
            1u, 8u, 1u, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_rocm_rms_norm_bf16(
            engine->scratch[S_POST_NORM],
            engine->scratch[S_MLP_INPUT], post_norm->data,
            1u, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_static_weight_gemv_bf16(
            dense_gate, engine->scratch[S_DENSE_GATE],
            engine->scratch[S_POST_NORM], NULL) ||
        !k3_static_weight_gemv_bf16(
            dense_up, engine->scratch[S_DENSE_UP],
            engine->scratch[S_POST_NORM], NULL) ||
        !k3_rocm_situ_bf16(
            engine->scratch[S_DENSE_ACTIVATION],
            engine->scratch[S_DENSE_GATE],
            engine->scratch[S_DENSE_UP],
            K3_ENGINE_DENSE_INTERMEDIATE,
            4.0f, 25.0f, NULL) ||
        !k3_static_weight_gemv_bf16(
            dense_down, engine->scratch[S_MLP_OUTPUT],
            engine->scratch[S_DENSE_ACTIVATION], NULL) ||
        !k3_rocm_add_bf16(
            output, engine->scratch[S_ATTENTION],
            engine->scratch[S_MLP_OUTPUT],
            K3_ENGINE_HIDDEN, NULL)) {
        engine_error(error, error_size,
                     "layer-0 decode launch failed");
        return false;
    }
    engine->decoded_layers = 1u;
    return true;
}

static bool decode_routed_layer(
        k3_engine *engine,
        uint32_t layer,
        const void *input,
        void *output,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !input || !output ||
        !engine->causal_state_valid ||
        layer == 0u || layer >= K3_ENGINE_LAYERS ||
        engine->decoded_layers != layer ||
        engine->staging_slots < K3_ENGINE_TOP_K) {
        engine_error(error, error_size,
                     "invalid or out-of-sequence layer-%u decode",
                     layer);
        return false;
    }
    const bool diagnostics = engine->decode_diagnostics_active;
    struct timespec layer_start;
    struct timespec pre_moe_end;
    struct timespec pipeline_start;
    struct timespec pipeline_end;
    double io_wait_seconds = 0.0;
    double expert_sync_seconds = 0.0;
    double shared_sync_seconds = 0.0;
    uint64_t wait_calls = 0u;
    uint64_t completion_total = 0u;
    uint32_t max_inflight = 0u;
    uint32_t inflight = 0u;
    if (diagnostics) {
        clock_gettime(CLOCK_MONOTONIC, &layer_start);
    }
#define LAYER_WEIGHT(variable, suffix)                                      \
    const k3_static_weight *variable = required_layer_weight(               \
        engine, layer, suffix, error, error_size);                           \
    if (!variable) return false
    LAYER_WEIGHT(
        self_res_norm, "self_attention_res_norm.weight");
    LAYER_WEIGHT(
        self_res_proj, "self_attention_res_proj.weight");
    LAYER_WEIGHT(input_norm, "input_layernorm.weight");
    LAYER_WEIGHT(mlp_res_norm, "mlp_res_norm.weight");
    LAYER_WEIGHT(mlp_res_proj, "mlp_res_proj.weight");
    LAYER_WEIGHT(post_norm, "post_attention_layernorm.weight");
    LAYER_WEIGHT(
        router_bias,
        "block_sparse_moe.gate.e_score_correction_bias");
    LAYER_WEIGHT(
        router_weight, "block_sparse_moe.gate.weight");
    LAYER_WEIGHT(
        routed_down,
        "block_sparse_moe.routed_expert_down_proj.weight");
    LAYER_WEIGHT(
        routed_norm,
        "block_sparse_moe.routed_expert_norm.weight");
    LAYER_WEIGHT(
        routed_up,
        "block_sparse_moe.routed_expert_up_proj.weight");
    LAYER_WEIGHT(
        shared_down,
        "block_sparse_moe.shared_experts.down_proj.weight");
    LAYER_WEIGHT(
        shared_gate,
        "block_sparse_moe.shared_experts.gate_proj.weight");
    LAYER_WEIGHT(
        shared_up,
        "block_sparse_moe.shared_experts.up_proj.weight");
#undef LAYER_WEIGHT

    k3_rlens_state *const rl = engine->rlens;
    const double rl_layer_t0 = rl ? rlens_now_s() : 0.0;
    bool rl_d05_launched = false;
    uint32_t rl_d05_qd_override = 0u;
    float rl_d05_tau_override = 0.0f;
    bool rl_d05_use_tau_override = false;
    bool rl_d1_gemv_launched = false;
    bool rl_d1_prepared = false;
    bool rl_d1_submitted = false;
    const double t_prof_layer0 = engine->k3_profile ? ep_now_s() : 0.0;
    const uint32_t pre_attention_blocks =
        (layer + 11u) / 12u;
    const bool block_boundary = layer % 12u == 0u;
    const uint64_t hidden_bytes =
        (uint64_t)K3_ENGINE_HIDDEN * sizeof(uint16_t);
    if (!k3_rocm_attn_res_bf16(
            engine->scratch[S_MLP_INPUT], input,
            engine->attn_res_blocks,
            self_res_norm->data, self_res_proj->data,
            1u, 8u, pre_attention_blocks,
            K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        (block_boundary &&
         hipMemcpyAsync(
             (uint8_t *)engine->attn_res_blocks +
                 (uint64_t)pre_attention_blocks * hidden_bytes,
             input, hidden_bytes,
             hipMemcpyDeviceToDevice, NULL) != hipSuccess) ||
        !k3_rocm_rms_norm_bf16(
            engine->scratch[S_NORM],
            engine->scratch[S_MLP_INPUT], input_norm->data,
            1u, K3_ENGINE_HIDDEN, 1e-5f, NULL)) {
        engine_error(error, error_size,
                     "layer-%u pre-attention residual launch failed",
                     layer);
        return false;
    }
    const bool is_dsa =
        engine->model_profile.attention_by_layer[layer] == K31_ATTENTION_DSA;
    if (rl) {
        bool want_d05 = false;
        if (rl->cfg.mode == K3_RLENS_CALIB_R0) {
            want_d05 = true;
        } else if (rl->cfg.mode == K3_RLENS_B1A_D05 || rl->cfg.mode == K3_RLENS_R0_D05) {
            want_d05 = !(rl->cfg.skip_attnres_boundary && block_boundary) &&
                       !(rl->cfg.skip_layer1 && layer == 1u);
        } else if (rl->cfg.mode == K3_RLENS_R0_D1 || rl->cfg.mode == K3_RLENS_B1B_D1) {
            if (layer == 1u && rl->cfg.d05_layer1_fallback) {
                want_d05 = true;
                rl_d05_qd_override = 1u;
            } else if (block_boundary && rl->cfg.d05_boundary_tau < 10.0f) {
                want_d05 = true;
                rl_d05_qd_override = 1u;
                rl_d05_tau_override = rl->cfg.d05_boundary_tau;
                rl_d05_use_tau_override = true;
            }
        }
        if (want_d05) {
            if (!k3_rocm_rms_norm_bf16(
                    rl->norm_dev, engine->scratch[S_MLP_INPUT], post_norm->data,
                    1u, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
                !k3_rocm_bf16_gemv_f32(
                    rl->logits_dev, router_weight->data, rl->norm_dev,
                    K3_ENGINE_EXPERTS, K3_ENGINE_HIDDEN, NULL) ||
                hipEventRecord(rl->ev_hint, NULL) != hipSuccess) {
                engine_error(error, error_size, "layer-%u R-Lens d05 hint launch failed", layer);
                return false;
            }
            rl_d05_launched = true;
        }
    }
    if (!(is_dsa ?
          launch_mla_attention(
              engine, layer, engine->scratch[S_NORM],
              engine->scratch[S_ATTENTION],
              error, error_size) :
          launch_kda_attention(
              engine, layer, engine->scratch[S_NORM],
              engine->scratch[S_ATTENTION],
              error, error_size))) {
        return false;
    }
    if (is_dsa && diagnostics &&
        engine->token_position + 1u > engine->model_profile.dsa.index_topk) {
        const uint32_t visible = engine->token_position + 1u;
        engine->decode_stats.dsa_indexer_calls++;
        engine->decode_stats.dsa_topk_calls++;
        engine->decode_stats.dsa_selected_rows +=
            visible < engine->model_profile.dsa.index_topk ?
                visible : engine->model_profile.dsa.index_topk;
    }
    if ((block_boundary ?
         hipMemcpyAsync(
             engine->scratch[S_MLP_OUTPUT],
             engine->scratch[S_ATTENTION], hidden_bytes,
             hipMemcpyDeviceToDevice, NULL) == hipSuccess :
         k3_rocm_add_bf16(
             engine->scratch[S_MLP_OUTPUT], input,
             engine->scratch[S_ATTENTION],
             K3_ENGINE_HIDDEN, NULL)) == false ||
        !k3_rocm_attn_res_bf16(
            engine->scratch[S_MLP_INPUT],
            engine->scratch[S_MLP_OUTPUT],
            engine->attn_res_blocks,
            mlp_res_norm->data, mlp_res_proj->data,
            1u, 8u,
            pre_attention_blocks + (block_boundary ? 1u : 0u),
            K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_rocm_rms_norm_bf16(
            engine->scratch[S_POST_NORM],
            engine->scratch[S_MLP_INPUT], post_norm->data,
            1u, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_rocm_bf16_gemv_f32(
            engine->moe_scratch[M_LOGITS],
            router_weight->data, engine->scratch[S_POST_NORM],
            K3_ENGINE_EXPERTS, K3_ENGINE_HIDDEN, NULL) ||
        !k3_rocm_router_topk_f32(
            engine->route_ids_device,
            engine->route_weights_device,
            engine->moe_scratch[M_LOGITS],
            router_bias->data,
            K3_ENGINE_EXPERTS, K3_ENGINE_TOP_K, 1.0f, NULL)) {
        engine_error(error, error_size,
                     "layer-%u attention/router launch failed",
                     layer);
        return false;
    }
    if (engine->ep_enabled) {
        if (!k3_static_weight_gemv_bf16(
                routed_down, engine->moe_scratch[M_LATENT],
                engine->scratch[S_POST_NORM], NULL) ||
            hipMemcpyAsync(
                engine->ep_latent_host, engine->moe_scratch[M_LATENT],
                (size_t)K3_ENGINE_LATENT * sizeof(uint16_t),
                hipMemcpyDeviceToHost, NULL) != hipSuccess) {
            engine_error(error, error_size,
                         "layer-%u EP=2 routed_down launch failed", layer);
            return false;
        }
    }
    if (rl_d05_launched) {
        if (hipEventSynchronize(rl->ev_hint) != hipSuccess) {
            engine_error(error, error_size, "layer-%u R-Lens d05 hint sync failed", layer);
            return false;
        }
        if (rl->cfg.mode == K3_RLENS_CALIB_R0) {
            memcpy(rl->cal_d05_tmp, rl->logits_host, (size_t)K3_ENGINE_EXPERTS * sizeof(float));
        } else {
            if (!rlens_prepare_target(engine, layer, false,
                                      rl_d05_qd_override, rl_d05_tau_override, rl_d05_use_tau_override,
                                      error, error_size) ||
                !rlens_submit_prepared(engine, error, error_size)) {
                return false;
            }
        }
    }
    hipError_t status = hipStreamSynchronize(NULL);
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "layer-%u attention/router failed: %s",
                     layer, hipGetErrorString(status));
        return false;
    }
    if (engine->k3_profile) {
        engine->prof_attn_router_s += ep_now_s() - t_prof_layer0;
        engine->prof_decode_layers++;
    }
    if (diagnostics) {
        clock_gettime(CLOCK_MONOTONIC, &pre_moe_end);
    }

    const uint16_t cache_layer = (uint16_t)(layer - 1u);
    if (rl) {
        const double pre_s = rlens_now_s() - rl_layer_t0;
        if (is_dsa) { rl->stats.dsa_pre_moe_s += pre_s; rl->stats.dsa_layers++; }
        else        { rl->stats.kda_pre_moe_s += pre_s; rl->stats.kda_layers++; }
        if (rl->cfg.mode == K3_RLENS_CALIB_R0 && rl->accum) {
            float true_logits[K3_ENGINE_EXPERTS];
            if (hipMemcpy(true_logits, engine->moe_scratch[M_LOGITS],
                          sizeof(true_logits), hipMemcpyDeviceToHost) != hipSuccess) {
                engine_error(error, error_size, "layer-%u R-Lens calib logits copy failed", layer);
                return false;
            }
            k3_rlens_calib_accum_add(rl->accum, 0u, cache_layer, rl->cal_d05_tmp, true_logits);
            if (layer >= 2u && rl->cal_d1_valid) {
                k3_rlens_calib_accum_add(rl->accum, 1u, cache_layer, rl->cal_d1_tmp, true_logits);
            }
            if (layer + 1u < K3_ENGINE_LAYERS) {
                if (!k3_rocm_bf16_gemv_f32(
                        rl->logits_dev, rl->router_weight_dev[layer],
                        engine->scratch[S_POST_NORM],
                        K3_ENGINE_EXPERTS, K3_ENGINE_HIDDEN, NULL) ||
                    hipStreamSynchronize(NULL) != hipSuccess) {
                    engine_error(error, error_size, "layer-%u R-Lens calib d1 gemv failed", layer);
                    return false;
                }
                memcpy(rl->cal_d1_tmp, rl->logits_host, sizeof(rl->cal_d1_tmp));
                rl->cal_d1_valid = true;
            } else {
                rl->cal_d1_valid = false;
            }
        }
    }
    uint16_t expert_ids[K3_ENGINE_TOP_K];
    k3_engine_expert_layout layouts[K3_ENGINE_TOP_K];
    for (uint32_t rank = 0; rank < K3_ENGINE_TOP_K; rank++) {
        if (engine->route_ids_host[rank] >= K3_ENGINE_EXPERTS) {
            engine_error(error, error_size,
                         "layer-%u router returned invalid expert %u",
                         layer,
                         engine->route_ids_host[rank]);
            return false;
        }
        expert_ids[rank] =
            (uint16_t)engine->route_ids_host[rank];
        if (!find_expert_layout(
                engine, layer, expert_ids[rank], &layouts[rank],
                error, error_size)) {
            return false;
        }
    }

    uint32_t miss_count = 0u;
    uint32_t hit_mask = 0u;
    uint64_t physical_read_bytes = 0u;

    if (engine->ep_enabled) {
        if (!ep_decode_moe_layer(
                engine, layer, routed_down, shared_gate, shared_up, shared_down,
                expert_ids, layouts, &hit_mask, &physical_read_bytes,
                error, error_size)) {
            return false;
        }
        miss_count = K3_ENGINE_TOP_K - (uint32_t)__builtin_popcount(hit_mask);
    } else {

    k3_expert_cache_access accesses[K3_ENGINE_TOP_K];
    if (!k3_expert_cache_plan(
            engine->cache_policy, cache_layer, expert_ids,
            K3_ENGINE_TOP_K, accesses, error, error_size)) {
        return false;
    }
    uint32_t miss_ranks[K3_ENGINE_TOP_K];
    for (uint32_t rank = 0; rank < K3_ENGINE_TOP_K; rank++) {
        if (!accesses[rank].hit) {
            miss_ranks[miss_count++] = rank;
        }
    }
    for (uint32_t rank = 0u; rank < K3_ENGINE_TOP_K; rank++) {
        if (accesses[rank].hit) {
            hit_mask |= UINT32_C(1) << rank;
        } else {
            physical_read_bytes += layouts[rank].read_bytes;
        }
    }
    if (engine->decode_diagnostics_active &&
        engine->decode_router_logits) {
        float router_logits_snapshot[K3_ENGINE_EXPERTS];
        if (hipMemcpy(
                router_logits_snapshot,
                engine->moe_scratch[M_LOGITS],
                sizeof(router_logits_snapshot),
                hipMemcpyDeviceToHost) != hipSuccess ||
            fwrite(router_logits_snapshot,
                   sizeof(float), K3_ENGINE_EXPERTS,
                   engine->decode_router_logits)
                != K3_ENGINE_EXPERTS) {
            engine_error(error, error_size,
                         "layer-%u router logits capture failed", layer);
            abort_layer_moe(engine, cache_layer);
            return false;
        }
    }
    if (diagnostics) {
        if (fprintf(
                engine->decode_routes,
                "%llu,%llu,%u,%u,%u,"
                "%u,%u,%u,%u,%u,%u,%u,%u,"
                "%u,%u,%u,%u,%u,%u,%u,%u\n",
                (unsigned long long)engine->decode_stats.capture,
                (unsigned long long)engine->decode_stats.steps,
                engine->token_position, layer, hit_mask,
                expert_ids[0], expert_ids[1],
                expert_ids[2], expert_ids[3],
                expert_ids[4], expert_ids[5],
                expert_ids[6], expert_ids[7],
                expert_ids[8], expert_ids[9],
                expert_ids[10], expert_ids[11],
                expert_ids[12], expert_ids[13],
                expert_ids[14], expert_ids[15]) < 0) {
            engine_error(error, error_size,
                         "writing layer-%u decode route failed", layer);
            abort_layer_moe(engine, cache_layer);
            return false;
        }
        engine->decode_stats.trace_rows++;
        clock_gettime(CLOCK_MONOTONIC, &pipeline_start);
    }
    int32_t pf_slot_rank[2u * K3_RLENS_MAX_QD];
    uint8_t pf_slot_issuer[2u * K3_RLENS_MAX_QD];
    for (uint32_t s = 0u; s < 2u * K3_RLENS_MAX_QD; s++) {
        pf_slot_rank[s] = -1;
        pf_slot_issuer[s] = 0u;
    }
    uint32_t pf_matched_remaining = 0u;
    uint32_t unmatched_miss_ranks[K3_ENGINE_TOP_K];
    uint32_t unmatched_count = 0u;

    if (rl) {
        rl->stats.layers_decoded++;
        rl->stats.demand_accesses += K3_ENGINE_TOP_K;
        rl->stats.demand_hits += (K3_ENGINE_TOP_K - miss_count);
        rl->stats.demand_misses += miss_count;
        rl->stats.demand_read_bytes += physical_read_bytes;
        if (rl->cfg.parity_hash) {
            rl->stats.route_ids_fnv64 = rlens_fnv64_update(
                rl->stats.route_ids_fnv64, expert_ids, sizeof(expert_ids));
            rl->stats.route_fnv64 = rlens_fnv64_update(
                rl->stats.route_fnv64, expert_ids, sizeof(expert_ids));
            rl->stats.route_fnv64 = rlens_fnv64_update(
                rl->stats.route_fnv64, &hit_mask, sizeof(hit_mask));
            rl->stats.weight_fnv64 = rlens_fnv64_update(
                rl->stats.weight_fnv64, engine->route_weights_host,
                K3_ENGINE_TOP_K * sizeof(float));
            uint32_t cache_rec[K3_ENGINE_TOP_K * 2u];
            for (uint32_t rk = 0u; rk < K3_ENGINE_TOP_K; rk++) {
                cache_rec[rk * 2u + 0u] = ((uint32_t)accesses[rk].hit << 16) |
                                          (uint32_t)accesses[rk].source_slot;
                cache_rec[rk * 2u + 1u] = ((uint32_t)accesses[rk].admit << 16) |
                                          (uint32_t)accesses[rk].destination_slot;
            }
            rl->stats.cache_fnv64 = rlens_fnv64_update(
                rl->stats.cache_fnv64, cache_rec, sizeof(cache_rec));
        }
    }

    if (rl && rl->pending_layer == layer && rl->pending_count > 0u) {
        rl->stats.pf_lead_s += (rlens_now_s() - rl->pending_submit_s);
        rl->stats.pf_lead_count++;
        bool rank_covered[K3_ENGINE_TOP_K];
        memset(rank_covered, 0, sizeof(rank_covered));
        for (uint32_t j = 0u; j < rl->pending_count; j++) {
            const uint16_t slot = rl->pending_slots[j];
            const uint16_t eid = rl->pending_experts[j];
            bool found = false;
            for (uint32_t mi = 0u; mi < miss_count; mi++) {
                const uint32_t rank = miss_ranks[mi];
                if (!rank_covered[rank] && expert_ids[rank] == eid) {
                    rank_covered[rank] = true;
                    pf_slot_rank[slot] = (int32_t)rank;
                    pf_slot_issuer[slot] = rl->pending_issuer_rank[j];
                    pf_matched_remaining++;
                    rl->stats.pf_matched++;
                    rl->stats.r0_pf_matched++;
                    if (rl->pending_issuer_rank[j] < 3u) {
                        rl->stats.pf_rank_matched[rl->pending_issuer_rank[j]]++;
                    }
                    if (rl->pending_is_dsa) rl->stats.pf_dsa_matched++;
                    else rl->stats.pf_kda_matched++;
                    found = true;
                    break;
                }
            }
            if (!found) {
                rl->stats.pf_false_bytes += rl->pending_bytes[j];
                rl->stats.r0_pf_false_bytes += rl->pending_bytes[j];
            }
        }
        for (uint32_t mi = 0u; mi < miss_count; mi++) {
            const uint32_t rank = miss_ranks[mi];
            if (!rank_covered[rank]) {
                unmatched_miss_ranks[unmatched_count++] = rank;
            }
        }
        rl->pending_layer = 0u;
        rl->pending_count = 0u;
    } else {
        for (uint32_t mi = 0u; mi < miss_count; mi++) {
            unmatched_miss_ranks[unmatched_count++] = miss_ranks[mi];
        }
    }

    const uint32_t stream_qd = engine->demand_stream_qd;
    uint32_t next_miss = 0u;
    k3_striped_io_req requests[K3_ENGINE_TOP_K];
    uint16_t initial_count = 0u;
    while (next_miss < unmatched_count &&
           initial_count < stream_qd) {
        const uint32_t rank = unmatched_miss_ranks[next_miss++];
        requests[initial_count++] =
            make_expert_request(engine, rank, &layouts[rank]);
    }
    if (initial_count &&
        !k3_striped_io_submit_batch(
            engine->staging_ring, requests, initial_count,
            error, error_size)) {
        abort_layer_moe(engine, cache_layer);
        return false;
    }
    if (diagnostics) {
        inflight = initial_count;
        max_inflight = inflight;
    }

    if (!k3_static_weight_gemv_bf16(
            routed_down, engine->moe_scratch[M_LATENT],
            engine->scratch[S_POST_NORM],
            engine->expert_stream) ||
        !k3_static_weight_gemv_bf16(
            shared_gate, engine->moe_scratch[M_SHARED_GATE],
            engine->scratch[S_POST_NORM],
            engine->shared_stream) ||
        !k3_static_weight_gemv_bf16(
            shared_up, engine->moe_scratch[M_SHARED_UP],
            engine->scratch[S_POST_NORM],
            engine->shared_stream) ||
        !k3_rocm_situ_bf16(
            engine->moe_scratch[M_SHARED_ACTIVATION],
            engine->moe_scratch[M_SHARED_GATE],
            engine->moe_scratch[M_SHARED_UP],
            K3_ENGINE_SHARED_HIDDEN, 4.0f, 25.0f,
            engine->shared_stream) ||
        !k3_static_weight_gemv_bf16(
            shared_down, engine->moe_scratch[M_SHARED_OUTPUT],
            engine->moe_scratch[M_SHARED_ACTIVATION],
            engine->shared_stream)) {
        engine_error(error, error_size,
                     "layer-%u static MoE launch failed",
                     layer);
        abort_layer_moe(engine, cache_layer);
        return false;
    }
    if (rl && (rl->cfg.mode == K3_RLENS_R0_D1 || rl->cfg.mode == K3_RLENS_B1B_D1) &&
        layer + 1u < K3_ENGINE_LAYERS &&
        !(rl->cfg.skip_attnres_boundary && ((layer + 1u) % 12u == 0u))) {
        if (!k3_rocm_bf16_gemv_f32(
                rl->logits_dev, rl->router_weight_dev[layer],
                engine->scratch[S_POST_NORM],
                K3_ENGINE_EXPERTS, K3_ENGINE_HIDDEN, engine->shared_stream) ||
            hipEventRecord(rl->ev_d1, engine->shared_stream) != hipSuccess) {
            engine_error(error, error_size, "layer-%u R-Lens d1 gemv launch failed", layer);
            abort_layer_moe(engine, cache_layer);
            return false;
        }
        rl_d1_gemv_launched = true;
    }

    /* Enqueue all cache-hit experts BEFORE any miss decompress (preserves 2-phase LRU contract) */
    for (uint32_t rank = 0; rank < K3_ENGINE_TOP_K; rank++) {
        if (!accesses[rank].hit) continue;
        uint8_t *base = (uint8_t *)k3_engine_cache_slot(
            engine, accesses[rank].source_slot);
        if (!base ||
            !launch_expert(engine, rank, base, &layouts[rank])) {
            engine_error(error, error_size,
                         "layer-%u cache-hit expert %u launch failed",
                         layer,
                         expert_ids[rank]);
            abort_layer_moe(engine, cache_layer);
            return false;
        }
    }

    uint32_t completed_misses = 0u;
    if (pf_matched_remaining > 0u) {
        const double t_match_start = rlens_now_s();
        const uint32_t pf_total_slots = 2u * rl->alloc_qd;
        bool did_initial_peek = false;
        while (pf_matched_remaining > 0u) {
            k3_striped_io_done pf_comps[2u * K3_RLENS_MAX_QD];
            uint16_t pf_got = 0u;
            bool from_peek = false;
            const double tw0 = rlens_now_s();
            if (!did_initial_peek) {
                did_initial_peek = true;
                if (!k3_striped_io_peek(rl->ring, pf_comps, (uint16_t)pf_total_slots,
                                        &pf_got, error, error_size)) {
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
                if (pf_got > 0u) {
                    from_peek = true;
                }
            }
            if (!from_peek) {
                if (!k3_striped_io_wait(rl->ring, pf_comps, (uint16_t)pf_total_slots,
                                        &pf_got, error, error_size)) {
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
            }
            const double tw1 = rlens_now_s();
            if (!from_peek) {
                rl->stats.pf_wait_s += (tw1 - tw0);
            }
            for (uint16_t i = 0u; i < pf_got; i++) {
                const uint16_t slot = pf_comps[i].slot;
                const uint32_t comp_layer = (uint32_t)(pf_comps[i].user_data >> 8);
                if (slot < pf_total_slots) rl->slot_inflight[slot] = false;
                if (comp_layer != layer || slot >= pf_total_slots || pf_slot_rank[slot] < 0) {
                    continue;
                }
                const uint32_t rank = (uint32_t)pf_slot_rank[slot];
                pf_slot_rank[slot] = -1;
                const uint64_t required_bytes = expert_required_read_bytes(&layouts[rank]);
                if (pf_comps[i].result < 0 || (uint64_t)pf_comps[i].result < required_bytes) {
                    engine_error(error, error_size,
                                 "layer-%u R-Lens completion slot=%u rank=%u result=%d required=%llu",
                                 layer, slot, rank, pf_comps[i].result,
                                 (unsigned long long)required_bytes);
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
                const uint8_t ir = pf_slot_issuer[slot];
                if (from_peek) {
                    rl->stats.pf_ready_at_route++;
                    rl->stats.r0_pf_ready_at_first_check++;
                } else {
                    rl->stats.r0_pf_wait_count++;
                }
                if (from_peek || (tw1 - t_match_start) < 0.00015) {
                    rl->stats.pf_done_before_demand++;
                    if (ir < 3u) rl->stats.pf_rank_done[ir]++;
                } else {
                    rl->stats.pf_joined++;
                    if (ir < 3u) rl->stats.pf_rank_joined[ir]++;
                }

                void *cache_destination = accesses[rank].admit ?
                    k3_engine_cache_slot(engine, accesses[rank].destination_slot) : NULL;
                uint8_t *base = NULL;
                if (layouts[rank].codec == K3_ENGINE_EXPERT_MZG2) {
                    if (!accesses[rank].admit || !cache_destination ||
                        !engine->mzg2_errors_device ||
                        !k3_mzg2_store_launch(
                            engine->mzg2_store, layer, expert_ids[rank],
                            rl->host[slot], rl->dev[slot],
                            layouts[rank].read_bytes,
                            cache_destination,
                            engine->mzg2_errors_device + rank,
                            engine->expert_stream, error, error_size)) {
                        abort_layer_moe(engine, cache_layer);
                        return false;
                    }
                    base = (uint8_t *)cache_destination;
                } else {
                    base = (uint8_t *)rl->dev[slot] +
                        (layouts[rank].physical_start - layouts[rank].aligned_start);
                }
                if (!launch_expert(engine, rank, base, &layouts[rank])) {
                    engine_error(error, error_size,
                                 "layer-%u R-Lens expert %u launch failed",
                                 layer, expert_ids[rank]);
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
                if (accesses[rank].admit &&
                    layouts[rank].codec != K3_ENGINE_EXPERT_MZG2) {
                    status = cache_destination ?
                        hipMemcpyAsync(cache_destination, base, K3_ENGINE_EXPERT_BYTES,
                                       hipMemcpyDeviceToDevice, engine->expert_stream) :
                        hipErrorInvalidValue;
                    if (status != hipSuccess) {
                        abort_layer_moe(engine, cache_layer);
                        return false;
                    }
                }
                completed_misses++;
                pf_matched_remaining--;
            }
        }
    }

    while (completed_misses < miss_count) {
        /* If all demand misses are already submitted and inflight <= fire_at_inflight, backfill L+1 now! */
        if (rl_d1_gemv_launched && !rl_d1_submitted &&
            next_miss == unmatched_count &&
            rl->cfg.fire_at_inflight > 0u &&
            k3_striped_io_inflight(engine->staging_ring) <= rl->cfg.fire_at_inflight) {
            if (!rl_d1_prepared) {
                if (hipEventSynchronize(rl->ev_d1) != hipSuccess ||
                    !rlens_prepare_target(engine, layer + 1u, true, 0u, 0.0f, false, error, error_size)) {
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
                rl_d1_prepared = true;
            }
            if (!rlens_submit_prepared(engine, error, error_size)) {
                abort_layer_moe(engine, cache_layer);
                return false;
            }
            rl_d1_submitted = true;
        }

        k3_striped_io_done completions[K3_ENGINE_TOP_K];
        uint16_t completion_count = 0u;
        struct timespec wait_start;
        struct timespec wait_end;
        const double rl_dw0 = rl ? rlens_now_s() : 0.0;
        if (diagnostics) {
            clock_gettime(CLOCK_MONOTONIC, &wait_start);
        }
        bool wait_ok = k3_striped_io_wait(
            engine->staging_ring, completions,
            (uint16_t)stream_qd, &completion_count,
            error, error_size);
        if (rl) {
            rl->stats.io_wait_demand_s += (rlens_now_s() - rl_dw0);
        }
        if (diagnostics) {
            clock_gettime(CLOCK_MONOTONIC, &wait_end);
            io_wait_seconds += elapsed_seconds(wait_start, wait_end);
        }
        if (!wait_ok) {
            abort_layer_moe(engine, cache_layer);
            return false;
        }
        if (diagnostics) {
            wait_calls++;
            completion_total += completion_count;
        }
        uint16_t refill_count = 0u;
        while (next_miss < unmatched_count &&
               refill_count < completion_count) {
            const uint32_t rank = unmatched_miss_ranks[next_miss++];
            requests[refill_count++] =
                make_expert_request(engine, rank, &layouts[rank]);
        }
        if (refill_count &&
            !k3_striped_io_submit_batch(
                engine->staging_ring, requests, refill_count,
                error, error_size)) {
            abort_layer_moe(engine, cache_layer);
            return false;
        }
        if (diagnostics) {
            if (completion_count > inflight) {
                engine_error(
                    error, error_size,
                    "layer-%u decode ledger queue underflow", layer);
                abort_layer_moe(engine, cache_layer);
                return false;
            }
            inflight -= completion_count;
            inflight += refill_count;
            if (inflight > max_inflight) max_inflight = inflight;
        }
        /* Pre-compute layer L+1 requests for FREE while demand I/O is still running! */
        if (rl_d1_gemv_launched && !rl_d1_prepared &&
            hipEventQuery(rl->ev_d1) == hipSuccess) {
            if (!rlens_prepare_target(engine, layer + 1u, true, 0u, 0.0f, false, error, error_size)) {
                abort_layer_moe(engine, cache_layer);
                return false;
            }
            rl_d1_prepared = true;
        }

        for (uint16_t i = 0; i < completion_count; i++) {
            const uint32_t rank =
                (uint32_t)completions[i].user_data;
            const uint64_t required_bytes =
                rank < K3_ENGINE_TOP_K ?
                    expert_required_read_bytes(&layouts[rank]) :
                    UINT64_MAX;
            if (rank >= K3_ENGINE_TOP_K ||
                completions[i].slot != rank ||
                completions[i].result < 0 ||
                (uint64_t)completions[i].result < required_bytes) {
                engine_error(error, error_size,
                             "layer-%u expert completion rank=%u "
                             "buffer=%u result=%d required=%llu "
                             "requested=%u",
                             layer, rank,
                             completions[i].slot,
                             completions[i].result,
                             (unsigned long long)required_bytes,
                             rank < K3_ENGINE_TOP_K ?
                                 layouts[rank].read_bytes : 0u);
                abort_layer_moe(engine, cache_layer);
                return false;
            }

            void *cache_destination = accesses[rank].admit ?
                k3_engine_cache_slot(
                    engine, accesses[rank].destination_slot) :
                NULL;
            uint8_t *base = NULL;
            if (layouts[rank].codec == K3_ENGINE_EXPERT_MZG1) {
                if (!decode_mzg_expert(
                        engine, &layouts[rank], layer,
                        expert_ids[rank], (uint16_t)rank,
                        engine->staging_host[rank],
                        error, error_size)) {
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
                base = (uint8_t *)engine->staging_device[rank];
            } else if (layouts[rank].codec == K3_ENGINE_EXPERT_MZG2) {
                if (!accesses[rank].admit || !cache_destination ||
                    !engine->mzg2_errors_device ||
                    !k3_mzg2_store_launch(
                        engine->mzg2_store, layer,
                        expert_ids[rank],
                        engine->staging_host[rank],
                        engine->staging_device[rank],
                        layouts[rank].read_bytes,
                        cache_destination,
                        engine->mzg2_errors_device + rank,
                        engine->expert_stream,
                        error, error_size)) {
                    if (!error || !error[0]) {
                        engine_error(
                            error, error_size,
                            "layer-%u MZG2 expert %u cannot be admitted",
                            layer, expert_ids[rank]);
                    }
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
                base = (uint8_t *)cache_destination;
            } else {
                base = (uint8_t *)engine->staging_device[rank] +
                    (layouts[rank].physical_start -
                     layouts[rank].aligned_start);
            }
            if (!launch_expert(
                    engine, rank, base, &layouts[rank])) {
                engine_error(error, error_size,
                             "layer-%u streamed expert %u launch failed",
                             layer,
                             expert_ids[rank]);
                abort_layer_moe(engine, cache_layer);
                return false;
            }
            if (accesses[rank].admit &&
                layouts[rank].codec != K3_ENGINE_EXPERT_MZG2) {
                status = cache_destination ?
                    hipMemcpyAsync(
                        cache_destination, base, K3_ENGINE_EXPERT_BYTES,
                        hipMemcpyDeviceToDevice,
                        engine->expert_stream) :
                    hipErrorInvalidValue;
                if (status != hipSuccess) {
                    engine_error(
                        error, error_size,
                        "layer-%u cache admission failed: %s",
                        layer,
                        hipGetErrorString(status));
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
            }
            completed_misses++;
        }
    }
    if (k3_striped_io_inflight(engine->staging_ring) != 0u) {
        engine_error(error, error_size,
                     "layer-%u retained outstanding expert reads",
                     layer);
        abort_layer_moe(engine, cache_layer);
        return false;
    }

    if (rl_d1_gemv_launched && !rl_d1_submitted) {
        if (!rl_d1_prepared) {
            if (hipEventSynchronize(rl->ev_d1) != hipSuccess ||
                !rlens_prepare_target(engine, layer + 1u, true, 0u, 0.0f, false, error, error_size)) {
                abort_layer_moe(engine, cache_layer);
                return false;
            }
            rl_d1_prepared = true;
        }
        if (!rlens_submit_prepared(engine, error, error_size)) {
            abort_layer_moe(engine, cache_layer);
            return false;
        }
        rl_d1_submitted = true;
    }

    const bool use_zb_tail = engine->zero_bubble_tail && !diagnostics && !engine->k3_profile;
    if (!use_zb_tail) {
        struct timespec expert_sync_start;
        struct timespec expert_sync_end;
        const double rl_es0 = rl ? rlens_now_s() : 0.0;
        if (diagnostics) {
            clock_gettime(CLOCK_MONOTONIC, &expert_sync_start);
        }
        status = hipStreamSynchronize(engine->expert_stream);
        if (rl) rl->stats.expert_sync_s += (rlens_now_s() - rl_es0);
        if (diagnostics) {
            clock_gettime(CLOCK_MONOTONIC, &expert_sync_end);
            expert_sync_seconds =
                elapsed_seconds(expert_sync_start, expert_sync_end);
            pipeline_end = expert_sync_end;
        }
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "layer-%u expert stream failed: %s",
                         layer,
                         hipGetErrorString(status));
            abort_layer_moe(engine, cache_layer);
            return false;
        }
        if (engine->mzg2_store) {
            for (uint32_t rank = 0u; rank < K3_ENGINE_TOP_K; rank++) {
                if (layouts[rank].codec == K3_ENGINE_EXPERT_MZG2 &&
                    engine->mzg2_errors_host[rank] != 0u) {
                    engine_error(
                        error, error_size,
                        "layer-%u MZG2 expert %u integrity failure 0x%x",
                        layer, expert_ids[rank],
                        engine->mzg2_errors_host[rank]);
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
            }
        }
    } else {
        if (hipEventRecord(engine->expert_done_event, engine->expert_stream) != hipSuccess ||
            hipEventRecord(engine->shared_done_event, engine->shared_stream) != hipSuccess ||
            hipStreamWaitEvent(NULL, engine->expert_done_event, 0u) != hipSuccess) {
            engine_error(error, error_size, "layer-%u tail event enqueue failed", layer);
            abort_layer_moe(engine, cache_layer);
            return false;
        }
    }

    }

    const double t_prof_tail0 = engine->k3_profile ? ep_now_s() : 0.0;
    const bool zb_active = engine->zero_bubble_tail && !diagnostics && !engine->ep_enabled && !engine->k3_profile;
    if (!k3_rocm_weighted_sum_bf16(
            engine->moe_scratch[M_ROUTED],
            engine->moe_scratch[M_EXPERT_OUTPUTS],
            engine->route_weights_device,
            K3_ENGINE_TOP_K, K3_ENGINE_LATENT, NULL) ||
        !k3_rocm_rms_norm_bf16(
            engine->moe_scratch[M_ROUTED_NORM],
            engine->moe_scratch[M_ROUTED],
            routed_norm->data, 1u, K3_ENGINE_LATENT,
            1e-5f, NULL) ||
        !k3_static_weight_gemv_bf16(
            routed_up, engine->moe_scratch[M_ROUTED_FULL],
            engine->moe_scratch[M_ROUTED_NORM], NULL)) {
        engine_error(error, error_size,
                     "layer-%u routed MoE tail launch failed",
                     layer);
        abort_layer_moe(engine, cache_layer);
        return false;
    }
    if (!zb_active) {
        struct timespec shared_sync_start;
        struct timespec shared_sync_end;
        if (diagnostics) {
            clock_gettime(CLOCK_MONOTONIC, &shared_sync_start);
        }
        status = hipStreamSynchronize(engine->shared_stream);
        if (diagnostics) {
            clock_gettime(CLOCK_MONOTONIC, &shared_sync_end);
            shared_sync_seconds =
                elapsed_seconds(shared_sync_start, shared_sync_end);
        }
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "layer-%u shared MoE stream failed: %s",
                         layer,
                         hipGetErrorString(status));
            abort_layer_moe(engine, cache_layer);
            return false;
        }
    } else {
        if (hipStreamWaitEvent(NULL, engine->shared_done_event, 0u) != hipSuccess) {
            engine_error(error, error_size, "layer-%u shared event wait failed", layer);
            abort_layer_moe(engine, cache_layer);
            return false;
        }
    }
    if (!k3_rocm_add_bf16(
            engine->scratch[S_ATTENTION],
            engine->moe_scratch[M_ROUTED_FULL],
            engine->moe_scratch[M_SHARED_OUTPUT],
            K3_ENGINE_HIDDEN, NULL) ||
        !k3_rocm_add_bf16(
            output, engine->scratch[S_MLP_OUTPUT],
            engine->scratch[S_ATTENTION],
            K3_ENGINE_HIDDEN, NULL)) {
        engine_error(error, error_size,
                     "layer-%u final residual launch failed",
                     layer);
        abort_layer_moe(engine, cache_layer);
        return false;
    }
    if (zb_active) {
        const double rl_es0 = rl ? rlens_now_s() : 0.0;
        status = hipEventSynchronize(engine->expert_done_event);
        if (rl) rl->stats.expert_sync_s += (rlens_now_s() - rl_es0);
        if (status != hipSuccess) {
            engine_error(error, error_size,
                         "layer-%u expert stream failed: %s",
                         layer, hipGetErrorString(status));
            abort_layer_moe(engine, cache_layer);
            return false;
        }
        if (engine->mzg2_store) {
            for (uint32_t rank = 0u; rank < K3_ENGINE_TOP_K; rank++) {
                if (layouts[rank].codec == K3_ENGINE_EXPERT_MZG2 &&
                    engine->mzg2_errors_host[rank] != 0u) {
                    engine_error(
                        error, error_size,
                        "layer-%u MZG2 expert %u integrity failure 0x%x",
                        layer, expert_ids[rank],
                        engine->mzg2_errors_host[rank]);
                    abort_layer_moe(engine, cache_layer);
                    return false;
                }
            }
        }
    }
    if (!engine->ep_enabled &&
        !k3_expert_cache_commit(
            engine->cache_policy, cache_layer,
            error, error_size)) {
        abort_layer_moe(engine, cache_layer);
        return false;
    }
    if (rl && layer == K3_ENGINE_LAYERS - 1u) {
        rlens_drain_all(engine);
    }
    if (diagnostics) {
        struct timespec layer_end;
        clock_gettime(CLOCK_MONOTONIC, &layer_end);
        k3_engine_decode_layer_stats *row =
            &engine->decode_stats.layer[cache_layer];
        row->steps++;
        row->accesses += K3_ENGINE_TOP_K;
        row->hits += K3_ENGINE_TOP_K - miss_count;
        row->misses += miss_count;
        row->read_requests += miss_count;
        row->logical_expert_bytes +=
            (uint64_t)miss_count * K3_ENGINE_EXPERT_BYTES;
        row->physical_read_bytes += physical_read_bytes;
        row->wait_calls += wait_calls;
        row->completions += completion_total;
        if (max_inflight > row->max_inflight) {
            row->max_inflight = max_inflight;
        }
        row->pre_moe_seconds +=
            elapsed_seconds(layer_start, pre_moe_end);
        row->io_wait_seconds += io_wait_seconds;
        row->expert_pipeline_seconds +=
            elapsed_seconds(pipeline_start, pipeline_end);
        row->expert_sync_seconds += expert_sync_seconds;
        row->shared_sync_seconds += shared_sync_seconds;
        row->host_interval_seconds += elapsed_seconds(layer_start, layer_end);
    }
    if (engine->k3_profile) {
        engine->prof_tail_s += ep_now_s() - t_prof_tail0;
    }
    engine->decoded_layers = layer + 1u;
    return true;
}

extern "C" bool k3_engine_decode_layer1(
        k3_engine *engine,
        const void *input,
        void *output,
        char *error,
        size_t error_size) {
    return decode_routed_layer(
        engine, 1u, input, output, error, error_size);
}

extern "C" bool k3_engine_decode_next_layer(
        k3_engine *engine,
        const void *input,
        void *output,
        char *error,
        size_t error_size) {
    if (!engine || !engine->causal_state_valid ||
        engine->decoded_layers < 2u ||
        engine->decoded_layers >= K3_ENGINE_LAYERS) {
        if (error && error_size) error[0] = '\0';
        engine_error(error, error_size,
                     "no routed K3 layer is ready to decode");
        return false;
    }
    return decode_routed_layer(
        engine, engine->decoded_layers,
        input, output, error, error_size);
}

extern "C" bool k3_engine_load_embedding(
        k3_engine *engine,
        uint32_t token_id,
        void *output,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !output ||
        !engine->causal_state_valid ||
        engine->decoded_layers != 0u ||
        engine->token_position >= engine->context ||
        token_id >= K3_ENGINE_VOCAB) {
        engine_error(error, error_size,
                     "invalid embedding request");
        return false;
    }
    const k3_st_tensor *embedding = k3_st_find(
        &engine->model,
        "language_model.model.embed_tokens.weight");
    const uint64_t hidden_bytes =
        (uint64_t)K3_ENGINE_HIDDEN * sizeof(uint16_t);
    if (!embedding || embedding->ndim != 2u ||
        embedding->shape[0] != K3_ENGINE_VOCAB ||
        embedding->shape[1] != K3_ENGINE_HIDDEN) {
        engine_error(error, error_size,
                     "invalid K3 embedding tensor");
        return false;
    }
    k3_st_read_view view;
    if (!k3_st_read_span_into(
            &engine->model, embedding->shard,
            embedding->physical_offset +
                (uint64_t)token_id * hidden_bytes,
            hidden_bytes, 4096u,
            engine->staging_host[0],
            K3_ENGINE_STAGING_BYTES,
            &view, error, error_size)) {
        return false;
    }
    const uint64_t data_offset =
        (uint64_t)(view.data -
                   (uint8_t *)engine->staging_host[0]);
    hipError_t status = hipMemcpyAsync(
        output,
        (uint8_t *)engine->staging_device[0] + data_offset,
        hidden_bytes, hipMemcpyDeviceToDevice, NULL);
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "embedding upload failed: %s",
                     hipGetErrorString(status));
        return false;
    }
    return true;
}

extern "C" bool k3_engine_decode_greedy(
        k3_engine *engine,
        const void *input,
        uint32_t *token_id,
        float *token_value,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !input || !token_id ||
        !engine->causal_state_valid ||
        engine->decoded_layers != K3_ENGINE_LAYERS) {
        engine_error(error, error_size,
                     "invalid or out-of-sequence output decode");
        return false;
    }
    const k3_static_weight *output_res_norm = required_weight(
        engine, "language_model.model.output_attn_res_norm.weight",
        error, error_size);
    const k3_static_weight *output_res_proj = required_weight(
        engine, "language_model.model.output_attn_res_proj.weight",
        error, error_size);
    const k3_static_weight *final_norm = required_weight(
        engine, "language_model.model.norm.weight",
        error, error_size);
    const k3_static_weight *head = required_weight(
        engine, "language_model.lm_head.weight",
        error, error_size);
    if (!output_res_norm || !output_res_proj ||
        !final_norm || !head) {
        return false;
    }
    if (!k3_rocm_attn_res_bf16(
            engine->scratch[S_MLP_INPUT], input,
            engine->attn_res_blocks,
            output_res_norm->data, output_res_proj->data,
            1u, 8u, 8u, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_rocm_rms_norm_bf16(
            engine->scratch[S_NORM],
            engine->scratch[S_MLP_INPUT], final_norm->data,
            1u, K3_ENGINE_HIDDEN, 1e-5f, NULL) ||
        !k3_static_weight_gemv_bf16(
            head, engine->logits,
            engine->scratch[S_NORM], NULL) ||
        !k3_rocm_argmax_bf16(
            engine->token_id_device,
            engine->token_value_device,
            engine->logits, K3_ENGINE_VOCAB, NULL)) {
        engine_error(error, error_size,
                     "K3 output-head launch failed");
        return false;
    }
    hipError_t status = hipStreamSynchronize(NULL);
    if (status == hipSuccess && engine->rlens && engine->rlens->cfg.parity_hash) {
        if (!engine->rlens->parity_logits_host) {
            engine_error(error, error_size,
                         "K3 parity logits host buffer is not allocated");
            return false;
        }
        status = hipMemcpy(engine->rlens->parity_logits_host, engine->logits,
                           (size_t)K3_ENGINE_VOCAB * sizeof(uint16_t),
                           hipMemcpyDeviceToHost);
        if (status == hipSuccess) {
            engine->rlens->stats.logit_fnv64 = rlens_fnv64_update(
                engine->rlens->stats.logit_fnv64,
                engine->rlens->parity_logits_host,
                (size_t)K3_ENGINE_VOCAB * sizeof(uint16_t));
            engine->rlens->stats.logit_hash_count++;
        }
    }
    if (status != hipSuccess) {
        engine_error(error, error_size,
                     "K3 output-head decode failed: %s",
                     hipGetErrorString(status));
        return false;
    }
    *token_id = *engine->token_id_host;
    if (token_value) *token_value = *engine->token_value_host;
    engine->token_position++;
    engine->decoded_layers = 0u;
    return true;
}

extern "C" void k3_engine_get_cache_stats(
        const k3_engine *engine,
        k3_engine_cache_stats *stats) {
    if (!stats) return;
    memset(stats, 0, sizeof(*stats));
    if (!engine) return;
    if (engine->ep_enabled && engine->ep_tiered_cache) {
        ergo_expert_cache_stats internal;
        ergo_expert_cache_get_stats(engine->ep_tiered_cache, &internal);
        stats->batches = internal.batches;
        stats->accesses = internal.accesses;
        stats->hits = internal.hits;
        stats->misses = internal.misses;
        stats->admissions = internal.admissions;
        stats->evictions = internal.evictions;
        return;
    }
    k3_expert_cache_stats internal;
    k3_expert_cache_get_stats(
        engine->cache_policy, &internal);
    stats->batches = internal.batches;
    stats->accesses = internal.accesses;
    stats->hits = internal.hits;
    stats->misses = internal.misses;
    stats->admissions = internal.admissions;
    stats->evictions = internal.evictions;
}

static FILE *open_private_decode_diagnostics_file(const char *path) {
    int fd;
    do {
        fd = open(
            path,
            O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
            S_IRUSR | S_IWUSR);
    } while (fd < 0 && errno == EINTR);

    if (fd < 0) return NULL;
    if (fchmod(fd, S_IRUSR | S_IWUSR) != 0) {
        const int saved_errno = errno;
        (void)close(fd);
        errno = saved_errno;
        return NULL;
    }
    FILE *stream = fdopen(fd, "w");
    if (!stream) {
        const int saved_errno = errno;
        (void)close(fd);
        errno = saved_errno;
        return NULL;
    }
    return stream;
}

static bool capture_decode_diagnostics_offsets(
        k3_engine *engine,
        char *error,
        size_t error_size) {
    if (fflush(engine->decode_ledger) != 0 ||
        fflush(engine->decode_routes) != 0 ||
        fflush(engine->decode_cache) != 0 ||
        (engine->decode_router_logits &&
         fflush(engine->decode_router_logits) != 0)) {
        engine_error(error, error_size,
                     "flushing decode diagnostics before capture failed: %s",
                     strerror(errno));
        return false;
    }
    engine->decode_ledger_offset = ftello(engine->decode_ledger);
    engine->decode_routes_offset = ftello(engine->decode_routes);
    engine->decode_cache_offset = ftello(engine->decode_cache);
    if (engine->decode_router_logits) {
        engine->decode_router_logits_offset =
            ftello(engine->decode_router_logits);
    }
    if (engine->decode_ledger_offset < 0 ||
        engine->decode_routes_offset < 0 ||
        engine->decode_cache_offset < 0 ||
        (engine->decode_router_logits &&
         engine->decode_router_logits_offset < 0)) {
        engine_error(error, error_size,
                     "recording decode diagnostics offsets failed");
        return false;
    }
    return true;
}

static bool rollback_decode_diagnostics_stream(
        FILE *stream,
        off_t offset) {
    bool ok = true;
    if (fflush(stream) != 0) ok = false;
    clearerr(stream);
    if (ftruncate(fileno(stream), offset) != 0) ok = false;
    if (fseeko(stream, offset, SEEK_SET) != 0) ok = false;
    clearerr(stream);
    return ok;
}

static bool rollback_decode_diagnostics_capture(k3_engine *engine) {
    const bool ledger_ok = rollback_decode_diagnostics_stream(
        engine->decode_ledger, engine->decode_ledger_offset);
    const bool routes_ok = rollback_decode_diagnostics_stream(
        engine->decode_routes, engine->decode_routes_offset);
    const bool cache_ok = rollback_decode_diagnostics_stream(
        engine->decode_cache, engine->decode_cache_offset);
    const bool logits_ok = !engine->decode_router_logits ||
        rollback_decode_diagnostics_stream(
            engine->decode_router_logits,
            engine->decode_router_logits_offset);
    return ledger_ok && routes_ok && cache_ok && logits_ok;
}
extern "C" bool k3_engine_configure_prefill_diagnostics(
        k3_engine *engine,
        const char *prefix,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !prefix || prefix[0] == '\0' ||
        engine->prefill_diagnostics ||
        engine->prefill_diagnostics_active) {
        engine_error(error, error_size,
                     "invalid prefill diagnostics configuration");
        return false;
    }
    char path[4096];
    const int length = snprintf(
        path, sizeof(path), "%s.prefill.csv", prefix);
    if (length < 0 || (size_t)length >= sizeof(path)) {
        engine_error(error, error_size,
                     "prefill diagnostics prefix is too long");
        return false;
    }
    FILE *stream = open_private_decode_diagnostics_file(path);
    if (!stream) {
        engine_error(
            error, error_size,
            "opening prefill diagnostics %s failed: %s",
            path, strerror(errno));
        return false;
    }
    if (fprintf(
            stream,
            "capture,layer,tokens,unique_experts,read_requests,"
            "physical_read_bytes,attention_seconds,router_seconds,"
            "routed_stream_seconds,read_wait_seconds,submit_seconds,"
            "index_seconds,expert_pipeline_seconds,moe_tail_seconds,"
            "default_span_ms,expert_span_ms,shared_span_ms,"
            "mzg2_decoder_gpu_ms,ring_depth0_seconds,"
            "ring_depth1_seconds,ring_depth2_seconds,ring_transitions,"
            "ring_max_depth,mzg2_launches,integrity_clears,"
            "index_h2d_copies,gathers,expert_gemms,scatters,"
            "stream_synchronizes,event_waits\n") < 0 ||
        fflush(stream) != 0) {
        engine_error(
            error, error_size,
            "writing prefill diagnostics header failed: %s",
            strerror(errno));
        (void)fclose(stream);
        (void)unlink(path);
        return false;
    }
    for (uint32_t index = 0u;
         index < K3_PREFILL_EVENT_COUNT; index++) {
        const hipError_t status =
            hipEventCreate(&engine->prefill_event[index]);
        if (status != hipSuccess) {
            engine_error(
                error, error_size,
                "creating prefill diagnostic event %u failed: %s",
                index, hipGetErrorString(status));
            for (uint32_t created = 0u;
                 created <= index; created++) {
                if (engine->prefill_event[created]) {
                    (void)hipEventDestroy(
                        engine->prefill_event[created]);
                    engine->prefill_event[created] = NULL;
                }
            }
            (void)fclose(stream);
            (void)unlink(path);
            return false;
        }
    }
    engine->prefill_diagnostics = stream;
    return true;
}

static bool begin_prefill_diagnostics_capture(
        k3_engine *engine,
        char *error,
        size_t error_size) {
    if (!engine->prefill_diagnostics) return true;
    if (engine->prefill_diagnostics_active ||
        fflush(engine->prefill_diagnostics) != 0) {
        engine_error(
            error, error_size,
            "starting prefill diagnostics capture failed: %s",
            strerror(errno));
        return false;
    }
    engine->prefill_diagnostics_offset =
        ftello(engine->prefill_diagnostics);
    if (engine->prefill_diagnostics_offset < 0) {
        engine_error(error, error_size,
                     "recording prefill diagnostics offset failed");
        return false;
    }
    engine->prefill_diagnostics_capture++;
    engine->prefill_diagnostics_active = true;
    return true;
}

static bool rollback_prefill_diagnostics_capture(k3_engine *engine) {
    return engine && engine->prefill_diagnostics &&
        rollback_decode_diagnostics_stream(
            engine->prefill_diagnostics,
            engine->prefill_diagnostics_offset);
}

static void abort_prefill_diagnostics_capture(k3_engine *engine) {
    if (!engine || !engine->prefill_diagnostics_active) return;
    (void)rollback_prefill_diagnostics_capture(engine);
    engine->prefill_diagnostics_active = false;
}

static bool end_prefill_diagnostics_capture(
        k3_engine *engine,
        char *error,
        size_t error_size) {
    if (!engine->prefill_diagnostics) return true;
    if (!engine->prefill_diagnostics_active ||
        fflush(engine->prefill_diagnostics) != 0) {
        engine_error(
            error, error_size,
            "finishing prefill diagnostics capture failed: %s",
            strerror(errno));
        abort_prefill_diagnostics_capture(engine);
        return false;
    }
    engine->prefill_diagnostics_active = false;
    return true;
}

static bool write_prefill_diagnostics_layer(
        k3_engine *engine,
        const k3_prefill_layer_diagnostics *layer,
        char *error,
        size_t error_size) {
    if (!engine->prefill_diagnostics_active) return true;
    const double ns_to_seconds = 1e-9;
    if (fprintf(
            engine->prefill_diagnostics,
            "%llu,%u,%u,%u,%u,%llu,"
            "%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,"
            "%.6f,%.6f,%.6f,%.6f,%.9f,%.9f,%.9f,"
            "%llu,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
            (unsigned long long)
                engine->prefill_diagnostics_capture,
            layer->layer, layer->tokens, layer->unique_experts,
            layer->read_requests,
            (unsigned long long)layer->physical_read_bytes,
            layer->attention_seconds, layer->router_seconds,
            layer->routed_stream_seconds,
            layer->read_wait_seconds, layer->submit_seconds,
            layer->index_seconds, layer->expert_pipeline_seconds,
            layer->moe_tail_seconds,
            layer->default_span_ms, layer->expert_span_ms,
            layer->shared_span_ms, layer->mzg2_decoder_gpu_ms,
            layer->ring.depth_nanoseconds[0] * ns_to_seconds,
            layer->ring.depth_nanoseconds[1] * ns_to_seconds,
            layer->ring.depth_nanoseconds[2] * ns_to_seconds,
            (unsigned long long)layer->ring.transitions,
            layer->ring.max_depth,
            (unsigned long long)layer->mzg2_launches,
            (unsigned long long)layer->integrity_clears,
            (unsigned long long)layer->index_h2d_copies,
            (unsigned long long)layer->gathers,
            (unsigned long long)layer->expert_gemms,
            (unsigned long long)layer->scatters,
            (unsigned long long)layer->stream_synchronizes,
            (unsigned long long)layer->event_waits) < 0) {
        engine_error(
            error, error_size,
            "writing prefill diagnostics layer failed: %s",
            strerror(errno));
        return false;
    }
    return true;
}

extern "C" bool k3_engine_configure_decode_diagnostics(
        k3_engine *engine,
        const char *prefix,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !prefix || prefix[0] == '\0' ||
        engine->decode_ledger || engine->decode_routes ||
        engine->decode_cache || engine->decode_diagnostics_active) {
        engine_error(error, error_size,
                     "invalid decode diagnostics configuration");
        return false;
    }
    char ledger_path[4096];
    char routes_path[4096];
    char cache_path[4096];
    int ledger_length = snprintf(
        ledger_path, sizeof(ledger_path), "%s.ledger.csv", prefix);
    int routes_length = snprintf(
        routes_path, sizeof(routes_path), "%s.routes.csv", prefix);
    int cache_length = snprintf(
        cache_path, sizeof(cache_path), "%s.cache.csv", prefix);
    if (ledger_length < 0 ||
        (size_t)ledger_length >= sizeof(ledger_path) ||
        routes_length < 0 ||
        (size_t)routes_length >= sizeof(routes_path) ||
        cache_length < 0 ||
        (size_t)cache_length >= sizeof(cache_path)) {
        engine_error(error, error_size,
                     "decode diagnostics prefix is too long");
        return false;
    }
    FILE *ledger = open_private_decode_diagnostics_file(ledger_path);
    if (!ledger) {
        engine_error(error, error_size,
                     "opening decode ledger %s failed: %s",
                     ledger_path, strerror(errno));
        return false;
    }
    FILE *routes = open_private_decode_diagnostics_file(routes_path);
    if (!routes) {
        engine_error(error, error_size,
                     "opening decode routes %s failed: %s",
                     routes_path, strerror(errno));
        (void)fclose(ledger);
        (void)unlink(ledger_path);
        return false;
    }
    FILE *cache = open_private_decode_diagnostics_file(cache_path);
    if (!cache) {
        engine_error(error, error_size,
                     "opening decode cache snapshot %s failed: %s",
                     cache_path, strerror(errno));
        (void)fclose(routes);
        (void)fclose(ledger);
        (void)unlink(routes_path);
        (void)unlink(ledger_path);
        return false;
    }
    if (fprintf(
            ledger,
            "capture,scope,layer,steps,accesses,hits,misses,"
            "read_requests,logical_expert_bytes,physical_read_bytes,"
            "wait_calls,completions,max_inflight,pre_moe_seconds,"
            "io_wait_seconds,expert_pipeline_seconds,"
            "expert_sync_seconds,shared_sync_seconds,host_interval_seconds\n") < 0 ||
        fprintf(
            routes,
            "capture,step,position,layer,observed_hit_mask,"
            "expert_0,expert_1,expert_2,expert_3,expert_4,expert_5,"
            "expert_6,expert_7,expert_8,expert_9,expert_10,expert_11,"
            "expert_12,expert_13,expert_14,expert_15\n") < 0 ||
        fprintf(cache, "capture,layer,lru_rank,expert_id\n") < 0 ||
        fflush(ledger) != 0 || fflush(routes) != 0 ||
        fflush(cache) != 0) {
        engine_error(error, error_size,
                     "writing decode diagnostics headers failed");
        (void)fclose(cache);
        (void)fclose(routes);
        (void)fclose(ledger);
        (void)unlink(cache_path);
        (void)unlink(routes_path);
        (void)unlink(ledger_path);
        return false;
    }
    engine->decode_ledger = ledger;
    engine->decode_routes = routes;
    engine->decode_cache = cache;
    return true;
}

extern "C" bool k3_engine_configure_router_logits_tap(
        k3_engine *engine,
        const char *prefix,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !prefix || prefix[0] == '\0' ||
        !engine->decode_ledger ||
        engine->decode_router_logits) {
        engine_error(error, error_size,
                     "invalid router logits tap configuration");
        return false;
    }
    char logits_path[4096];
    int logits_length = snprintf(
        logits_path, sizeof(logits_path), "%s.router_logits.f32", prefix);
    if (logits_length < 0 ||
        (size_t)logits_length >= sizeof(logits_path)) {
        engine_error(error, error_size,
                     "router logits prefix is too long");
        return false;
    }
    FILE *logits = open_private_decode_diagnostics_file(logits_path);
    if (!logits) {
        engine_error(error, error_size,
                     "opening router logits %s failed: %s",
                     logits_path, strerror(errno));
        return false;
    }
    if (fprintf(
            logits,
            "# moonshine-router-logits-v1 layers=92 experts=896 "
            "dtype=float32 order=step-major-layer-minor\n") < 0 ||
        fflush(logits) != 0) {
        engine_error(error, error_size,
                     "writing router logits header failed");
        (void)fclose(logits);
        (void)unlink(logits_path);
        return false;
    }
    engine->decode_router_logits = logits;
    return true;
}

extern "C" bool k3_engine_begin_decode_diagnostics(
        k3_engine *engine,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || engine->decode_diagnostics_active) {
        engine_error(error, error_size,
                     "invalid decode diagnostics begin");
        return false;
    }
    memset(&engine->decode_stats, 0, sizeof(engine->decode_stats));
    if (!engine->decode_ledger && !engine->decode_routes &&
        !engine->decode_cache) {
        return true;
    }
    if (!engine->decode_ledger || !engine->decode_routes ||
        !engine->decode_cache) {
        engine_error(error, error_size,
                     "decode diagnostics files are incomplete");
        return false;
    }
    if (!capture_decode_diagnostics_offsets(
            engine, error, error_size)) {
        return false;
    }
    engine->decode_capture++;
    engine->decode_stats.capture = engine->decode_capture;
    engine->decode_diagnostics_active = true;
    uint16_t expert_ids[K3_ENGINE_EXPERTS];
    for (uint16_t layer = 0u;
         layer < K3_ENGINE_MOE_LAYERS; layer++) {
        uint16_t count = 0u;
        if (!k3_expert_cache_snapshot_layer(
                engine->cache_policy, layer, expert_ids,
                K3_ENGINE_EXPERTS, &count, error, error_size)) {
            goto rollback;
        }
        for (uint16_t rank = 0u; rank < count; rank++) {
            if (fprintf(
                    engine->decode_cache, "%llu,%u,%u,%u\n",
                    (unsigned long long)engine->decode_stats.capture,
                    layer + 1u, rank, expert_ids[rank]) < 0) {
                engine_error(
                    error, error_size,
                    "writing decode cache snapshot layer %u failed",
                    layer + 1u);
                goto rollback;
            }
        }
    }
    return true;

rollback:
    if (!rollback_decode_diagnostics_capture(engine) &&
        (!error || error_size == 0u || error[0] == '\0')) {
        engine_error(error, error_size,
                     "rolling back decode diagnostics capture failed: %s",
                     strerror(errno));
    }
    engine->decode_diagnostics_active = false;
    return false;
}

static bool write_decode_ledger(
        k3_engine *engine,
        char *error,
        size_t error_size) {
    k3_engine_decode_layer_stats total;
    memset(&total, 0, sizeof(total));
    for (uint32_t i = 0u;
         i < K3_ENGINE_DECODE_LAYER_COUNT; i++) {
        const k3_engine_decode_layer_stats *layer =
            &engine->decode_stats.layer[i];
        total.accesses += layer->accesses;
        total.hits += layer->hits;
        total.misses += layer->misses;
        total.read_requests += layer->read_requests;
        total.logical_expert_bytes += layer->logical_expert_bytes;
        total.physical_read_bytes += layer->physical_read_bytes;
        total.wait_calls += layer->wait_calls;
        total.completions += layer->completions;
        if (layer->max_inflight > total.max_inflight) {
            total.max_inflight = layer->max_inflight;
        }
        total.pre_moe_seconds += layer->pre_moe_seconds;
        total.io_wait_seconds += layer->io_wait_seconds;
        total.expert_pipeline_seconds +=
            layer->expert_pipeline_seconds;
        total.expert_sync_seconds += layer->expert_sync_seconds;
        total.shared_sync_seconds += layer->shared_sync_seconds;
        total.host_interval_seconds += layer->host_interval_seconds;
    }
    total.steps = engine->decode_stats.steps;
#define WRITE_LEDGER_ROW(scope_value, layer_value, row)                     \
    fprintf(                                                                \
        engine->decode_ledger,                                              \
        "%llu,%s,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"                  \
        "%llu,%llu,%u,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",                  \
        (unsigned long long)engine->decode_stats.capture,                   \
        scope_value, layer_value,                                           \
        (unsigned long long)(row).steps,                                    \
        (unsigned long long)(row).accesses,                                 \
        (unsigned long long)(row).hits,                                     \
        (unsigned long long)(row).misses,                                   \
        (unsigned long long)(row).read_requests,                            \
        (unsigned long long)(row).logical_expert_bytes,                     \
        (unsigned long long)(row).physical_read_bytes,                      \
        (unsigned long long)(row).wait_calls,                               \
        (unsigned long long)(row).completions,                              \
        (row).max_inflight,                                                 \
        (row).pre_moe_seconds, (row).io_wait_seconds,                       \
        (row).expert_pipeline_seconds, (row).expert_sync_seconds,           \
        (row).shared_sync_seconds, (row).host_interval_seconds)
    if (WRITE_LEDGER_ROW("summary", 0u, total) < 0) {
        engine_error(error, error_size,
                     "writing decode ledger summary failed");
        return false;
    }
    for (uint32_t i = 0u;
         i < K3_ENGINE_DECODE_LAYER_COUNT; i++) {
        if (WRITE_LEDGER_ROW(
                "layer", i + 1u,
                engine->decode_stats.layer[i]) < 0) {
            engine_error(error, error_size,
                         "writing decode ledger layer %u failed", i + 1u);
            return false;
        }
    }
#undef WRITE_LEDGER_ROW
    return true;
}

extern "C" bool k3_engine_end_decode_diagnostics(
        k3_engine *engine,
        double wall_seconds,
        k3_engine_decode_stats *stats,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (stats) memset(stats, 0, sizeof(*stats));
    if (!engine) {
        engine_error(error, error_size,
                     "invalid decode diagnostics end");
        return false;
    }
    if (!engine->decode_diagnostics_active) {
        if (stats) *stats = engine->decode_stats;
        return true;
    }
    if (!(wall_seconds >= 0.0)) {
        engine_error(error, error_size,
                     "invalid decode diagnostics wall time");
        (void)rollback_decode_diagnostics_capture(engine);
        engine->decode_diagnostics_active = false;
        return false;
    }
    engine->decode_stats.wall_seconds = wall_seconds;
    if (!write_decode_ledger(engine, error, error_size) ||
        fflush(engine->decode_ledger) != 0 ||
        fflush(engine->decode_routes) != 0 ||
        fflush(engine->decode_cache) != 0 ||
        (engine->decode_router_logits &&
         fflush(engine->decode_router_logits) != 0)) {
        if (!error || error_size == 0u || error[0] == '\0') {
            engine_error(error, error_size,
                         "flushing decode diagnostics failed: %s",
                         strerror(errno));
        }
        (void)rollback_decode_diagnostics_capture(engine);
        engine->decode_diagnostics_active = false;
        return false;
    }
    engine->decode_diagnostics_active = false;
    if (stats) *stats = engine->decode_stats;
    return true;
}

extern "C" void k3_engine_abort_decode_diagnostics(
        k3_engine *engine) {
    if (!engine || !engine->decode_diagnostics_active) return;
    (void)rollback_decode_diagnostics_capture(engine);
    engine->decode_diagnostics_active = false;
}

extern "C" bool k3_engine_forward_token(
        k3_engine *engine,
        uint32_t input_token,
        uint32_t *next_token,
        float *token_value,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine || !next_token) {
        engine_error(error, error_size,
                     "invalid K3 token-forward request");
        return false;
    }
    if (engine->ep_enabled && engine->ep_link_desynced) {
        engine_error(error, error_size,
                     "EP=2 peer link desynced after prior failure; reset or recreate engine");
        return false;
    }
    if (!engine->causal_state_valid || engine->decoded_layers != 0u) {
        engine_error(error, error_size,
                     "invalid K3 token-forward request");
        return false;
    }
    if (!k3_engine_load_embedding(
            engine, input_token, engine->token_buffer[0],
            error, error_size) ||
        !k3_engine_decode_layer0(
            engine, engine->token_buffer[0],
            engine->token_buffer[1], error, error_size) ||
        !k3_engine_decode_layer1(
            engine, engine->token_buffer[1],
            engine->token_buffer[0], error, error_size)) {
        return false;
    }
    void *input = engine->token_buffer[0];
    void *output = engine->token_buffer[1];
    for (uint32_t layer = 2u;
         layer < K3_ENGINE_LAYERS; layer++) {
        if (!k3_engine_decode_next_layer(
                engine, input, output, error, error_size)) {
            return false;
        }
        void *swap = input;
        input = output;
        output = swap;
    }
    bool ok = k3_engine_decode_greedy(
        engine, input, next_token, token_value,
        error, error_size);
    if (ok && engine->decode_diagnostics_active) {
        engine->decode_stats.steps++;
    }
    return ok;
}

extern "C" bool k3_engine_set_cache_dlfu(k3_engine *engine, float half_life) {
    if (!engine || !engine->cache_policy) return false;
    if (!k3_expert_cache_set_dlfu(engine->cache_policy, half_life)) {
        return false;
    }
    if (engine->ep_tiered_cache) {
        const double eff_hl =
            (half_life > 0.0f) ? (double)half_life :
            (engine->ep_default_dlfu_hl > 0.0 ? engine->ep_default_dlfu_hl : 16.0);
        if (!ergo_expert_cache_set_half_life(engine->ep_tiered_cache, eff_hl)) {
            return false;
        }
    }
    return true;
}

extern "C" bool k3_engine_reset_state(
        k3_engine *engine,
        bool clear_expert_cache,
        char *error,
        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!engine) {
        engine_error(error, error_size,
                     "invalid K3 state-reset request");
        return false;
    }
    rlens_drain_all(engine);
    engine->causal_state_valid = false;
    hipError_t status = hipDeviceSynchronize();
    if (status == hipSuccess) {
        status = hipMemset(
            engine->kda_state, 0,
            K3_ENGINE_KDA_STATE_BYTES);
    }
    if (status == hipSuccess) {
        status = hipMemset(
            engine->kda_conv, 0,
            K3_ENGINE_KDA_CONV_BYTES);
    }
    if (status == hipSuccess) {
        status = hipMemset(
            engine->mla_cache, 0,
            engine->mla_cache_bytes);
    }
    if (status == hipSuccess) {
        status = hipMemset(
            engine->index_key_cache, 0,
            engine->index_key_cache_bytes);
    }
    if (status == hipSuccess) {
        status = hipMemset(
            engine->attn_res_blocks, 0,
            UINT64_C(8) * K3_ENGINE_HIDDEN *
                sizeof(uint16_t));
    }
    if (status != hipSuccess) {
        engine_error(
            error, error_size,
            "zeroing K3 causal state failed: %s",
            hipGetErrorString(status));
        return false;
    }
    if (engine->ep_enabled && engine->ep_link_desynced) {
        /* A prior EP=2 RPC or receive aborted mid-flight; reconnect cleanly and
         * reset both tiers before allowing reuse so stale wire bytes or L2 slots
         * can never leak into a subsequent request. */
        if (!ep_reconnect(engine, error, error_size)) {
            return false;
        }
        clear_expert_cache = true;
    }
    if (clear_expert_cache) {
        for (uint16_t layer = 0u;
             layer < K3_ENGINE_MOE_LAYERS; layer++) {
            k3_expert_cache_abort(
                engine->cache_policy, layer);
        }
        if (!k3_expert_cache_reset(
                engine->cache_policy,
                error, error_size)) {
            return false;
        }
        if (engine->ep_enabled && engine->ep_tiered_cache) {
            ep_drain_fill_acks(engine);
            ergo_expert_cache_abort(engine->ep_tiered_cache);
            if (!ergo_expert_cache_reset(engine->ep_tiered_cache, error, error_size)) {
                return false;
            }
            engine->ep_pending_fills = 0u;
            memset(engine->ep_fill_slots, 0, sizeof(engine->ep_fill_slots));
            k3_tp_msg_hdr mh;
            memset(&mh, 0, sizeof(mh));
            mh.cmd = K3_TP_CMD_RESET_CACHE;
            uint32_t ack = 0u;
            if (!k3_tp_send_all(engine->ep_conn.fd0, &mh, sizeof(mh), error, error_size) ||
                !k3_tp_recv_all(engine->ep_conn.fd0, &ack, sizeof(ack), error, error_size) ||
                ack != K3_TP_ACK_OK) {
                if (ack != K3_TP_ACK_OK && (!error || error[0] == '\0')) {
                    engine_error(error, error_size,
                                 "EP=2 RESET_CACHE invalid acknowledgement %u (expected %u)",
                                 ack, K3_TP_ACK_OK);
                }
                ep_mark_link_desynced(engine);
                return false;
            }
        }
    } else if (engine->ep_enabled && engine->ep_r1_has_prefetch) {
        k3_tp_msg_hdr mh;
        memset(&mh, 0, sizeof(mh));
        mh.cmd = K3_TP_CMD_PING;
        uint32_t ack = 0u;
        if (!k3_tp_send_all(engine->ep_conn.fd0, &mh, sizeof(mh), error, error_size) ||
            !k3_tp_recv_all(engine->ep_conn.fd0, &ack, sizeof(ack), error, error_size) ||
            ack != K3_TP_ACK_OK) {
            if (ack != K3_TP_ACK_OK && (!error || error[0] == '\0')) {
                engine_error(error, error_size,
                             "EP=2 PING invalid acknowledgement %u (expected %u)",
                             ack, K3_TP_ACK_OK);
            }
            ep_mark_link_desynced(engine);
            return false;
        }
    }
    engine->decoded_layers = 0u;
    engine->token_position = 0u;
    engine->causal_state_valid = true;
    return true;
}

#include "k3_engine_state.inc"
#include "k3_engine_prefill.inc"

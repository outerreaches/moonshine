#include "nc5f_worker.h"
#include "k3_io_uring.h"
#include "k3_rocm_ops.h"
#include "nc5f_gguf.h"
#include "nc5f_mzg2.h"
#include "nc5f_rocm_ops.h"

#include <hip/hip_runtime.h>

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

namespace {

constexpr uint32_t kStagingSlots = NC5F_EXPERTS_PER_TOKEN; /* 10 slots -> zero mid-layer reuse */
constexpr uint64_t kRawSubCap = ((NC5F_EXPERT_UP_RAW_BYTES + 8192u + 4095u) / 4096u) * 4096u;

static inline uint64_t align_up(uint64_t v, uint64_t a)
{
    return (v + a - 1u) / a * a;
}

static inline double elapsed_ms(struct timespec a, struct timespec b)
{
    return (static_cast<double>(b.tv_sec - a.tv_sec) * 1e3) +
           (static_cast<double>(b.tv_nsec - a.tv_nsec) * 1e-6);
}

static void set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (!error || error_size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

struct StaticMat {
    bool     is_q8 = false;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    void    *data = nullptr;   /* BF16 [rows, cols] or int8_t [rows, cols] */
    float   *scales = nullptr; /* float [rows * (cols / 128)] if is_q8 */
};

struct LayerWeights {
    nc5f_layer_kind kind = NC5F_LAYER_INVALID;
    /* Common attn norm + HC */
    float *attn_norm = nullptr;
    float *hc_attn_read = nullptr;
    float *hc_attn_write = nullptr;
    float *hc_attn_mix = nullptr;

    /* Attention / GDP projections */
    StaticMat attn_q;
    StaticMat attn_k;
    StaticMat attn_v;
    StaticMat attn_output;

    /* GDP-only */
    StaticMat attn_gate;
    StaticMat ssm_alpha;
    StaticMat ssm_beta;
    float    *ssm_conv1d = nullptr;
    float    *ssm_a = nullptr;
    float    *ssm_dt_bias = nullptr;
    float    *ssm_norm = nullptr;

    /* DSA-only */
    StaticMat indexer_q_b;
    StaticMat indexer_k;
    float    *indexer_proj = nullptr; /* F32 [8, 5632] */
    float    *indexer_q_norm_w = nullptr;
    float    *indexer_q_norm_b = nullptr;
    float    *indexer_k_norm_w = nullptr;
    float    *indexer_k_norm_b = nullptr;

    /* FFN common (dense & MoE) */
    float *ffn_norm = nullptr;
    float *hc_ffn_read = nullptr;
    float *hc_ffn_write = nullptr;
    float *hc_ffn_mix = nullptr;

    /* Dense FFN (4 layers) */
    StaticMat ffn_up;
    StaticMat ffn_down;

    /* Shortcut MoE static (36 layers) */
    float    *hc_moe_read = nullptr;
    float    *ffn_pre_exp_norm = nullptr;
    float    *ffn_routed_norm = nullptr;
    float    *ffn_gate_inp = nullptr;  /* F32 [512, 5632] */
    float    *exp_probs_b = nullptr;   /* F32 [512] */
    StaticMat ffn_latent_down;
    StaticMat ffn_latent_up;
    StaticMat ffn_up_shexp;
    StaticMat ffn_down_shexp;
};

struct PendingMiss {
    uint32_t k_idx;          /* 0..9 index in top10 */
    uint32_t expert_id;
    uint32_t dst_slot;       /* cache slot, or total_slots (scratch) */
    uint32_t staging_idx;    /* 0..9 */
    bool     is_mzg2;
    uint32_t expected_sqes;  /* 1 or 2 */
    uint32_t done_sqes;
    uint32_t mzg2_bytes;
    uint64_t raw_up_pad;
    uint64_t raw_dn_pad;
    bool     launched;
};

static void free_static_mat(StaticMat &m)
{
    if (m.data) { (void)hipFree(m.data); m.data = nullptr; }
    if (m.scales) { (void)hipFree(m.scales); m.scales = nullptr; }
}

static bool static_gemv_bf16(const StaticMat &m,
                             uint16_t        *out_bf16,
                             const uint16_t  *in_bf16,
                             hipStream_t      stream)
{
    if (m.is_q8) {
        return k3_rocm_q8_128_gemv_bf16(out_bf16, m.data, m.scales, in_bf16,
                                        m.rows, m.cols, stream);
    }
    return k3_rocm_bf16_gemv_bf16(out_bf16, m.data, in_bf16, m.rows, m.cols, stream);
}

static bool static_gemv_f32(const StaticMat &m,
                            float           *out_f32,
                            const uint16_t  *in_bf16,
                            hipStream_t      stream)
{
    if (m.is_q8) {
        return nc5f_rocm_fast_q8_128_gemv_f32(out_f32, static_cast<const int8_t *>(m.data),
                                              m.scales, in_bf16, m.rows, m.cols, stream);
    }
    return nc5f_rocm_fast_bf16_gemv_f32(out_f32, static_cast<const uint16_t *>(m.data),
                                        in_bf16, m.rows, m.cols, stream);
}

static bool load_f32_tensor(const nc5f_gguf_model *gguf,
                            const char            *name,
                            float                **out_dev,
                            void                  *host_scratch,
                            size_t                 scratch_cap,
                            char                  *error,
                            size_t                 error_size)
{
    const nc5f_gguf_tensor *t = nc5f_gguf_find_tensor(gguf, name);
    if (!t || t->ggml_type != NC5F_GGML_TYPE_F32) {
        set_err(error, error_size, "missing/bad F32 tensor: %s", name);
        return false;
    }
    if (t->byte_length > scratch_cap) {
        set_err(error, error_size, "F32 tensor %s exceeds scratch", name);
        return false;
    }
    if (!nc5f_gguf_read_tensor(gguf, t, host_scratch, (size_t)t->byte_length, error, error_size)) {
        return false;
    }
    float *dev = nullptr;
    if (hipMalloc(&dev, (size_t)t->byte_length) != hipSuccess ||
        hipMemcpy(dev, host_scratch, (size_t)t->byte_length, hipMemcpyHostToDevice) != hipSuccess) {
        if (dev) (void)hipFree(dev);
        set_err(error, error_size, "hipMalloc/copy failed for %s", name);
        return false;
    }
    *out_dev = dev;
    return true;
}

static bool load_static_mat(const nc5f_gguf_model *gguf,
                            const char            *name,
                            bool                   use_q8,
                            StaticMat             *out,
                            void                  *host_scratch,
                            void                  *dev_scratch,
                            size_t                 scratch_cap,
                            hipStream_t            stream,
                            char                  *error,
                            size_t                 error_size)
{
    const nc5f_gguf_tensor *t = nc5f_gguf_find_tensor(gguf, name);
    if (!t || t->ggml_type != NC5F_GGML_TYPE_BF16 || t->n_dims != 2u) {
        set_err(error, error_size, "missing/bad BF16 matrix: %s", name);
        return false;
    }
    const uint32_t cols = static_cast<uint32_t>(t->ne[0]);
    const uint32_t rows = static_cast<uint32_t>(t->ne[1]);
    out->rows = rows;
    out->cols = cols;
    out->is_q8 = use_q8 && ((cols % 128u) == 0u);

    const uint64_t row_bytes = static_cast<uint64_t>(cols) * 2u;
    const uint32_t max_chunk_rows = static_cast<uint32_t>(scratch_cap / row_bytes);
    if (max_chunk_rows == 0u) {
        set_err(error, error_size, "scratch too small for %s", name);
        return false;
    }

    if (!out->is_q8) {
        if (hipMalloc(&out->data, static_cast<size_t>(t->byte_length)) != hipSuccess) {
            set_err(error, error_size, "hipMalloc BF16 failed for %s (%llu B)",
                    name, (unsigned long long)t->byte_length);
            return false;
        }
        uint32_t r0 = 0u;
        while (r0 < rows) {
            uint32_t chunk = rows - r0;
            if (chunk > max_chunk_rows) chunk = max_chunk_rows;
            uint64_t bytes = static_cast<uint64_t>(chunk) * row_bytes;
            uint64_t off = t->byte_offset + static_cast<uint64_t>(r0) * row_bytes;
            if (!nc5f_gguf_pread_shard(gguf, t->shard, off, host_scratch, (size_t)bytes, error, error_size)) {
                return false;
            }
            if (hipMemcpy(static_cast<uint8_t *>(out->data) + static_cast<uint64_t>(r0) * row_bytes,
                          host_scratch, (size_t)bytes, hipMemcpyHostToDevice) != hipSuccess) {
                set_err(error, error_size, "H2D copy failed for %s", name);
                return false;
            }
            r0 += chunk;
        }
        return true;
    }

    /* Streaming Q8_128 quantization on GPU in <=256 MiB chunks (zero peak RAM spike!). */
    const uint64_t q_bytes = static_cast<uint64_t>(rows) * cols;
    const uint64_t s_bytes = static_cast<uint64_t>(rows) * (cols / 128u) * sizeof(float);
    if (hipMalloc(&out->data, (size_t)q_bytes) != hipSuccess ||
        hipMalloc(&out->scales, (size_t)s_bytes) != hipSuccess) {
        set_err(error, error_size, "hipMalloc Q8_128 failed for %s", name);
        return false;
    }
    uint32_t r0 = 0u;
    while (r0 < rows) {
        uint32_t chunk = rows - r0;
        if (chunk > max_chunk_rows) chunk = max_chunk_rows;
        uint64_t bytes = static_cast<uint64_t>(chunk) * row_bytes;
        uint64_t off = t->byte_offset + static_cast<uint64_t>(r0) * row_bytes;
        if (!nc5f_gguf_pread_shard(gguf, t->shard, off, host_scratch, (size_t)bytes, error, error_size)) {
            return false;
        }
        if (hipMemcpyAsync(dev_scratch, host_scratch, (size_t)bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            !k3_rocm_bf16_quantize_q8_128(
                static_cast<int8_t *>(out->data) + static_cast<uint64_t>(r0) * cols,
                out->scales + static_cast<uint64_t>(r0) * (cols / 128u),
                dev_scratch, chunk, cols, stream) ||
            hipStreamSynchronize(stream) != hipSuccess) {
            set_err(error, error_size, "Q8_128 quantize failed for %s", name);
            return false;
        }
        r0 += chunk;
    }
    return true;
}

static uint64_t read_proc_status_kib(const char *key)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0u;
    char line[256];
    uint64_t val = 0u;
    size_t klen = strlen(key);
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, klen) == 0) {
            (void)sscanf(line + klen, "%llu", (unsigned long long *)&val);
            break;
        }
    }
    fclose(f);
    return val;
}

} // namespace

struct nc5f_worker {
    nc5f_gguf_model    gguf{};
    nc5f_mzg2_store   *mzg2 = nullptr;
    ergo_expert_cache *cache = nullptr;
    k3_io_uring       *ring = nullptr;
    hipStream_t        stream = nullptr;
    hipEvent_t         router_ev = nullptr;

    bool     static_q8 = false;
    bool     shortcut_prefetch = true;
    bool     force_raw_gguf = false;
    uint32_t max_context = 8192u;
    uint32_t seq_pos = 0u;
    uint32_t total_cache_slots = 0u;

    /* Global static weights */
    uint16_t *token_embd_bf16 = nullptr;
    float    *output_norm_f32 = nullptr;
    float    *hc_head_read_f32 = nullptr;
    StaticMat output_head;

    /* Per-layer static weights */
    LayerWeights layers[NC5F_LAYER_COUNT];

    /* Expert cache VRAM pool: (total_cache_slots + 1) * NC5F_EXPERT_TOTAL_BYTES
     * Last slot (index total_cache_slots) is scratch for non-admitted misses. */
    uint8_t *expert_pool = nullptr;

    /* io_uring registered HIP-mapped staging buffers (10 slots, 20 iovecs). */
    void     *stage_host[kStagingSlots]{};
    void     *stage_dev[kStagingSlots]{};
    uint64_t  stage_slot_bytes = 0u;
    uint32_t *mzg2_err_h = nullptr;
    uint32_t *mzg2_err_d = nullptr;

    /* Mapped host/device buffers for router top-10 & argmax. */
    uint16_t *top10_ids_h = nullptr;
    uint16_t *top10_ids_d = nullptr;
    float    *top10_w_h = nullptr;
    float    *top10_w_d = nullptr;
    uint32_t *argmax_idx_h = nullptr;
    uint32_t *argmax_idx_d = nullptr;
    float    *argmax_val_h = nullptr;
    float    *argmax_val_d = nullptr;

    /* Recurrent GDP state (40 layers) & DSA KV cache (12 layers). */
    float    *gdp_conv_state[NC5F_GDP_LAYER_COUNT]{}; /* [3, 28160] F32 each */
    float    *gdp_ssm_state[NC5F_GDP_LAYER_COUNT]{};  /* [40, 64, 128] F32 each */
    uint16_t *dsa_k_cache[NC5F_DSA_LAYER_COUNT]{};    /* [max_ctx, 256] BF16 */
    uint16_t *dsa_v_cache[NC5F_DSA_LAYER_COUNT]{};    /* [max_ctx, 256] BF16 */
    uint16_t *dsa_idx_k[NC5F_DSA_LAYER_COUNT]{};      /* [max_ctx, 128] BF16 */

    /* Activation scratch buffers (single-token decode). */
    float    *streams_f32 = nullptr;      /* [3, 5632] */
    uint16_t *x_bf16 = nullptr;           /* [5632] */
    uint16_t *shortcut_bf16 = nullptr;    /* [5632] */
    uint16_t *latent_in_bf16 = nullptr;   /* [1536] */
    uint16_t *latent_norm_bf16 = nullptr; /* [1536] */
    float    *latent_accum_f32 = nullptr; /* [1536] */
    uint16_t *exp_inter_bf16 = nullptr;   /* [7168] */
    uint16_t *dense_inter_bf16 = nullptr; /* [22528] */
    uint16_t *shared_out_bf16 = nullptr;  /* [5632] */
    uint16_t *ffn_out_bf16 = nullptr;     /* [5632] */
    uint16_t *attn_out_bf16 = nullptr;    /* [5632] */
    float    *router_logits_f32 = nullptr;/* [512] */
    float    *logits_f32 = nullptr;       /* [262144] */

    /* GDP scratch */
    uint16_t *gdp_q = nullptr;     /* [5120] */
    uint16_t *gdp_k = nullptr;     /* [15360] */
    uint16_t *gdp_v = nullptr;     /* [7680] */
    uint16_t *gdp_gate = nullptr;  /* [2560] */
    uint16_t *gdp_alpha = nullptr; /* [40] */
    uint16_t *gdp_beta = nullptr;  /* [120] */
    float    *gdp_conv_out = nullptr; /* [28160] */
    uint16_t *gdp_out = nullptr;   /* [2560] */

    /* DSA scratch */
    uint16_t *dsa_q = nullptr;         /* [8192] */
    uint16_t *dsa_k = nullptr;         /* [256] */
    uint16_t *dsa_v = nullptr;         /* [256] */
    uint16_t *dsa_attn_val = nullptr;  /* [8192] */
    uint16_t *dsa_q_ln = nullptr;      /* [5632] */
    uint16_t *dsa_idx_q = nullptr;     /* [1024] */
    uint16_t *dsa_idx_k_raw = nullptr; /* [128] */
    float    *dsa_idx_w = nullptr;     /* [8] */
    float    *dsa_idx_scores = nullptr;/* [max_context] */
    int32_t  *dsa_topk_idx = nullptr;  /* [2048] */
};

extern "C" uint64_t nc5f_worker_vm_swap_kib(void) { return read_proc_status_kib("VmSwap:"); }
extern "C" uint64_t nc5f_worker_vm_rss_kib(void)  { return read_proc_status_kib("VmRSS:"); }

extern "C" void nc5f_worker_destroy(nc5f_worker *w)
{
    if (!w) return;
    if (w->stream) (void)hipStreamSynchronize(w->stream);
    k3_io_uring_destroy(w->ring);
    ergo_expert_cache_destroy(w->cache);
    nc5f_mzg2_store_destroy(w->mzg2);
    nc5f_gguf_close(&w->gguf);

    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        if (w->stage_host[s]) (void)hipHostFree(w->stage_host[s]);
    }
    if (w->mzg2_err_h) (void)hipHostFree(w->mzg2_err_h);
    if (w->top10_ids_h) (void)hipHostFree(w->top10_ids_h);
    if (w->top10_w_h) (void)hipHostFree(w->top10_w_h);
    if (w->argmax_idx_h) (void)hipHostFree(w->argmax_idx_h);
    if (w->argmax_val_h) (void)hipHostFree(w->argmax_val_h);

    if (w->expert_pool) (void)hipFree(w->expert_pool);
    if (w->token_embd_bf16) (void)hipFree(w->token_embd_bf16);
    if (w->output_norm_f32) (void)hipFree(w->output_norm_f32);
    if (w->hc_head_read_f32) (void)hipFree(w->hc_head_read_f32);
    free_static_mat(w->output_head);

    for (uint32_t l = 0u; l < NC5F_LAYER_COUNT; ++l) {
        LayerWeights &lw = w->layers[l];
        if (lw.attn_norm) (void)hipFree(lw.attn_norm);
        if (lw.hc_attn_read) (void)hipFree(lw.hc_attn_read);
        if (lw.hc_attn_write) (void)hipFree(lw.hc_attn_write);
        if (lw.hc_attn_mix) (void)hipFree(lw.hc_attn_mix);
        free_static_mat(lw.attn_q);
        free_static_mat(lw.attn_k);
        free_static_mat(lw.attn_v);
        free_static_mat(lw.attn_output);
        free_static_mat(lw.attn_gate);
        free_static_mat(lw.ssm_alpha);
        free_static_mat(lw.ssm_beta);
        if (lw.ssm_conv1d) (void)hipFree(lw.ssm_conv1d);
        if (lw.ssm_a) (void)hipFree(lw.ssm_a);
        if (lw.ssm_dt_bias) (void)hipFree(lw.ssm_dt_bias);
        if (lw.ssm_norm) (void)hipFree(lw.ssm_norm);
        free_static_mat(lw.indexer_q_b);
        free_static_mat(lw.indexer_k);
        if (lw.indexer_proj) (void)hipFree(lw.indexer_proj);
        if (lw.indexer_q_norm_w) (void)hipFree(lw.indexer_q_norm_w);
        if (lw.indexer_q_norm_b) (void)hipFree(lw.indexer_q_norm_b);
        if (lw.indexer_k_norm_w) (void)hipFree(lw.indexer_k_norm_w);
        if (lw.indexer_k_norm_b) (void)hipFree(lw.indexer_k_norm_b);
        if (lw.ffn_norm) (void)hipFree(lw.ffn_norm);
        if (lw.hc_ffn_read) (void)hipFree(lw.hc_ffn_read);
        if (lw.hc_ffn_write) (void)hipFree(lw.hc_ffn_write);
        if (lw.hc_ffn_mix) (void)hipFree(lw.hc_ffn_mix);
        free_static_mat(lw.ffn_up);
        free_static_mat(lw.ffn_down);
        if (lw.hc_moe_read) (void)hipFree(lw.hc_moe_read);
        if (lw.ffn_pre_exp_norm) (void)hipFree(lw.ffn_pre_exp_norm);
        if (lw.ffn_routed_norm) (void)hipFree(lw.ffn_routed_norm);
        if (lw.ffn_gate_inp) (void)hipFree(lw.ffn_gate_inp);
        if (lw.exp_probs_b) (void)hipFree(lw.exp_probs_b);
        free_static_mat(lw.ffn_latent_down);
        free_static_mat(lw.ffn_latent_up);
        free_static_mat(lw.ffn_up_shexp);
        free_static_mat(lw.ffn_down_shexp);
    }

    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        if (w->gdp_conv_state[i]) (void)hipFree(w->gdp_conv_state[i]);
        if (w->gdp_ssm_state[i]) (void)hipFree(w->gdp_ssm_state[i]);
    }
    for (uint32_t i = 0u; i < NC5F_DSA_LAYER_COUNT; ++i) {
        if (w->dsa_k_cache[i]) (void)hipFree(w->dsa_k_cache[i]);
        if (w->dsa_v_cache[i]) (void)hipFree(w->dsa_v_cache[i]);
        if (w->dsa_idx_k[i]) (void)hipFree(w->dsa_idx_k[i]);
    }

    (void)hipFree(w->streams_f32);
    (void)hipFree(w->x_bf16);
    (void)hipFree(w->shortcut_bf16);
    (void)hipFree(w->latent_in_bf16);
    (void)hipFree(w->latent_norm_bf16);
    (void)hipFree(w->latent_accum_f32);
    (void)hipFree(w->exp_inter_bf16);
    (void)hipFree(w->dense_inter_bf16);
    (void)hipFree(w->shared_out_bf16);
    (void)hipFree(w->ffn_out_bf16);
    (void)hipFree(w->attn_out_bf16);
    (void)hipFree(w->router_logits_f32);
    (void)hipFree(w->logits_f32);
    (void)hipFree(w->gdp_q);
    (void)hipFree(w->gdp_k);
    (void)hipFree(w->gdp_v);
    (void)hipFree(w->gdp_gate);
    (void)hipFree(w->gdp_alpha);
    (void)hipFree(w->gdp_beta);
    (void)hipFree(w->gdp_conv_out);
    (void)hipFree(w->gdp_out);
    (void)hipFree(w->dsa_q);
    (void)hipFree(w->dsa_k);
    (void)hipFree(w->dsa_v);
    (void)hipFree(w->dsa_attn_val);
    (void)hipFree(w->dsa_q_ln);
    (void)hipFree(w->dsa_idx_q);
    (void)hipFree(w->dsa_idx_k_raw);
    (void)hipFree(w->dsa_idx_w);
    (void)hipFree(w->dsa_idx_scores);
    (void)hipFree(w->dsa_topk_idx);

    if (w->router_ev) (void)hipEventDestroy(w->router_ev);
    if (w->stream) (void)hipStreamDestroy(w->stream);
    delete w;
}

extern "C" bool nc5f_worker_create(nc5f_worker             **out,
                                   const nc5f_worker_config *cfg,
                                   char                     *error,
                                   size_t                    error_size)
{
    if (out) *out = nullptr;
    if (!out || !cfg || !cfg->model_dir || cfg->slots_per_layer == 0u ||
        cfg->slots_per_layer > NC5F_ROUTED_EXPERTS_PER_LAYER || cfg->max_context == 0u) {
        set_err(error, error_size, "invalid nc5f_worker_config");
        return false;
    }

    nc5f_worker *w = new nc5f_worker();
    w->static_q8 = cfg->static_q8;
    w->shortcut_prefetch = cfg->shortcut_prefetch;
    w->force_raw_gguf = cfg->force_raw_gguf;
    w->max_context = cfg->max_context;
    w->total_cache_slots = NC5F_MOE_LAYER_COUNT * cfg->slots_per_layer;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    if (!nc5f_gguf_open_path(&w->gguf, cfg->model_dir, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }
    nc5f_architecture_report rep{};
    if (!nc5f_architecture_validate(&w->gguf, &rep, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }

    if (cfg->mzg2_dir && cfg->mzg2_dir[0]) {
        if (!nc5f_mzg2_store_open_path(&w->mzg2, cfg->mzg2_dir, w->gguf.manifest_sha256,
                                       false, error, error_size)) {
            nc5f_worker_destroy(w);
            return false;
        }
        if (cfg->mzg2_dir2 && cfg->mzg2_dir2[0]) {
            if (cfg->mzg2_dir2_is_mirror) {
                uint32_t pct = cfg->drive0_pct ? cfg->drive0_pct : 50u;
                if (!nc5f_mzg2_store_attach_mirror(w->mzg2, cfg->mzg2_dir2, pct,
                                                   error, error_size)) {
                    nc5f_worker_destroy(w);
                    return false;
                }
            } else {
                if (!nc5f_mzg2_store_add_dir(w->mzg2, cfg->mzg2_dir2, w->gguf.manifest_sha256,
                                             error, error_size)) {
                    nc5f_worker_destroy(w);
                    return false;
                }
            }
        }
    }

    if (hipStreamCreate(&w->stream) != hipSuccess ||
        hipEventCreateWithFlags(&w->router_ev, hipEventDisableTiming) != hipSuccess) {
        set_err(error, error_size, "hipStream/Event create failed");
        nc5f_worker_destroy(w);
        return false;
    }

    /* 1. Load static weights using a reusable 256 MiB host + dev scratch buffer. */
    const size_t kScratchCap = 256u * 1024u * 1024u;
    void *host_scratch = malloc(kScratchCap);
    void *dev_scratch = nullptr;
    if (!host_scratch || hipMalloc(&dev_scratch, kScratchCap) != hipSuccess) {
        free(host_scratch);
        if (dev_scratch) (void)hipFree(dev_scratch);
        set_err(error, error_size, "load scratch alloc failed");
        nc5f_worker_destroy(w);
        return false;
    }

    bool ok = true;
    /* Global tensors: keep token_embd BF16, output_norm/hc_head_read F32, output_head BF16 or Q8. */
    {
        StaticMat emb_tmp{};
        ok = load_static_mat(&w->gguf, "token_embd.weight", false, &emb_tmp,
                             host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
        w->token_embd_bf16 = static_cast<uint16_t *>(emb_tmp.data);
    }
    if (ok) ok = load_f32_tensor(&w->gguf, "output_norm.weight", &w->output_norm_f32, host_scratch, kScratchCap, error, error_size);
    if (ok) ok = load_f32_tensor(&w->gguf, "hc_head_read.weight", &w->hc_head_read_f32, host_scratch, kScratchCap, error, error_size);
    if (ok) ok = load_static_mat(&w->gguf, "output.weight", w->static_q8, &w->output_head,
                                 host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);

    char tname[128];
    auto load_mat = [&](uint32_t l, const char *sub, StaticMat *dst) -> bool {
        snprintf(tname, sizeof tname, "blk.%u.%s", l, sub);
        return load_static_mat(&w->gguf, tname, w->static_q8, dst,
                               host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
    };
    auto load_f32 = [&](uint32_t l, const char *sub, float **dst) -> bool {
        snprintf(tname, sizeof tname, "blk.%u.%s", l, sub);
        return load_f32_tensor(&w->gguf, tname, dst, host_scratch, kScratchCap, error, error_size);
    };

    for (uint32_t l = 0u; ok && l < NC5F_LAYER_COUNT; ++l) {
        LayerWeights &lw = w->layers[l];
        lw.kind = nc5f_layer_classify(l);
        ok = load_f32(l, "attn_norm.weight", &lw.attn_norm) &&
             load_f32(l, "hc_attn_read.weight", &lw.hc_attn_read) &&
             load_f32(l, "hc_attn_write.weight", &lw.hc_attn_write) &&
             load_f32(l, "hc_attn_mix.weight", &lw.hc_attn_mix) &&
             load_mat(l, "attn_q.weight", &lw.attn_q) &&
             load_mat(l, "attn_k.weight", &lw.attn_k) &&
             load_mat(l, "attn_v.weight", &lw.attn_v) &&
             load_mat(l, "attn_output.weight", &lw.attn_output);
        if (!ok) break;

        if (nc5f_layer_is_gdp(l)) {
            ok = load_mat(l, "attn_gate.weight", &lw.attn_gate) &&
                 load_mat(l, "ssm_alpha.weight", &lw.ssm_alpha) &&
                 load_mat(l, "ssm_beta.weight", &lw.ssm_beta) &&
                 load_f32(l, "ssm_conv1d.weight", &lw.ssm_conv1d) &&
                 load_f32(l, "ssm_a.weight", &lw.ssm_a) &&
                 load_f32(l, "ssm_dt.bias", &lw.ssm_dt_bias) &&
                 load_f32(l, "ssm_norm.weight", &lw.ssm_norm);
        } else {
            ok = load_mat(l, "indexer.attn_q_b.weight", &lw.indexer_q_b) &&
                 load_mat(l, "indexer.attn_k.weight", &lw.indexer_k) &&
                 load_f32(l, "indexer.proj.weight", &lw.indexer_proj) &&
                 load_f32(l, "indexer.q_norm.weight", &lw.indexer_q_norm_w) &&
                 load_f32(l, "indexer.q_norm.bias", &lw.indexer_q_norm_b) &&
                 load_f32(l, "indexer.k_norm.weight", &lw.indexer_k_norm_w) &&
                 load_f32(l, "indexer.k_norm.bias", &lw.indexer_k_norm_b);
        }
        if (!ok) break;

        if (lw.kind == NC5F_LAYER_GDP_ONLY) continue;

        ok = load_f32(l, "ffn_norm.weight", &lw.ffn_norm) &&
             load_f32(l, "hc_ffn_read.weight", &lw.hc_ffn_read) &&
             load_f32(l, "hc_ffn_write.weight", &lw.hc_ffn_write) &&
             load_f32(l, "hc_ffn_mix.weight", &lw.hc_ffn_mix);
        if (!ok) break;

        if (lw.kind == NC5F_LAYER_GDP_DENSE) {
            ok = load_mat(l, "ffn_up.weight", &lw.ffn_up) &&
                 load_mat(l, "ffn_down.weight", &lw.ffn_down);
        } else {
            ok = load_f32(l, "hc_moe_read.weight", &lw.hc_moe_read) &&
                 load_f32(l, "ffn_pre_exp_norm.weight", &lw.ffn_pre_exp_norm) &&
                 load_f32(l, "ffn_routed_norm.weight", &lw.ffn_routed_norm) &&
                 load_f32(l, "ffn_gate_inp.weight", &lw.ffn_gate_inp) &&
                 load_f32(l, "exp_probs_b.bias", &lw.exp_probs_b) &&
                 load_mat(l, "ffn_latent_down.weight", &lw.ffn_latent_down) &&
                 load_mat(l, "ffn_latent_up.weight", &lw.ffn_latent_up) &&
                 load_mat(l, "ffn_up_shexp.weight", &lw.ffn_up_shexp) &&
                 load_mat(l, "ffn_down_shexp.weight", &lw.ffn_down_shexp);
        }
    }
    free(host_scratch);
    (void)hipFree(dev_scratch);
    if (!ok) {
        nc5f_worker_destroy(w);
        return false;
    }

    /* 2. Allocate expert cache pool + Global-DLFU controller. */
    const uint64_t pool_bytes =
        static_cast<uint64_t>(w->total_cache_slots + 1u) * NC5F_EXPERT_TOTAL_BYTES;
    if (hipMalloc(&w->expert_pool, static_cast<size_t>(pool_bytes)) != hipSuccess) {
        set_err(error, error_size, "hipMalloc expert_pool failed (%.2f GiB)",
                (double)pool_bytes / (1024.0 * 1024.0 * 1024.0));
        nc5f_worker_destroy(w);
        return false;
    }
    double hl = cfg->dlfu_half_life > 0.0 ? cfg->dlfu_half_life : 32.0;
    if (!ergo_expert_cache_create(&w->cache, NC5F_MOE_LAYER_COUNT, NC5F_ROUTED_EXPERTS_PER_LAYER,
                                  static_cast<uint16_t>(cfg->slots_per_layer),
                                  cfg->cache_policy, hl, false, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }

    /* 3. Allocate io_uring registered staging slots (20 fixed buffers for up to 10 dual-span misses). */
    const uint64_t mzg2_max = w->mzg2 ? align_up(nc5f_mzg2_store_max_block_bytes(w->mzg2), 4096u) : 0u;
    w->stage_slot_bytes = (mzg2_max > 2u * kRawSubCap) ? mzg2_max : (2u * kRawSubCap);
    struct iovec iovs[kStagingSlots * 2u];
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        if (hipHostMalloc(&w->stage_host[s], (size_t)w->stage_slot_bytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&w->stage_dev[s], w->stage_host[s], 0) != hipSuccess) {
            set_err(error, error_size, "staging buffer alloc failed");
            nc5f_worker_destroy(w);
            return false;
        }
        /* Both iovecs map the full staging slot so submit_batch_at can address any 4K offset! */
        iovs[s * 2u + 0u].iov_base = w->stage_host[s];
        iovs[s * 2u + 0u].iov_len = (size_t)w->stage_slot_bytes;
        iovs[s * 2u + 1u].iov_base = w->stage_host[s];
        iovs[s * 2u + 1u].iov_len = (size_t)w->stage_slot_bytes;
    }
    if (!k3_io_uring_create(&w->ring, iovs, kStagingSlots * 2u, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }

    /* 4. Allocate mapped host/dev small control buffers + KV/GDP states + activations. */
    if (hipHostMalloc(&w->mzg2_err_h, NC5F_MOE_LAYER_COUNT * kStagingSlots * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->mzg2_err_d, w->mzg2_err_h, 0) != hipSuccess ||
        hipHostMalloc(&w->top10_ids_h, NC5F_EXPERTS_PER_TOKEN * sizeof(uint16_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->top10_ids_d, w->top10_ids_h, 0) != hipSuccess ||
        hipHostMalloc(&w->top10_w_h, NC5F_EXPERTS_PER_TOKEN * sizeof(float), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->top10_w_d, w->top10_w_h, 0) != hipSuccess ||
        hipHostMalloc(&w->argmax_idx_h, sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->argmax_idx_d, w->argmax_idx_h, 0) != hipSuccess ||
        hipHostMalloc(&w->argmax_val_h, sizeof(float), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->argmax_val_d, w->argmax_val_h, 0) != hipSuccess) {
        set_err(error, error_size, "mapped control alloc failed");
        nc5f_worker_destroy(w);
        return false;
    }

    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        if (hipMalloc(&w->gdp_conv_state[i], 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float)) != hipSuccess ||
            hipMalloc(&w->gdp_ssm_state[i], NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float)) != hipSuccess) {
            set_err(error, error_size, "GDP state alloc failed");
            nc5f_worker_destroy(w);
            return false;
        }
    }
    for (uint32_t i = 0u; i < NC5F_DSA_LAYER_COUNT; ++i) {
        if (hipMalloc(&w->dsa_k_cache[i], (size_t)w->max_context * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&w->dsa_v_cache[i], (size_t)w->max_context * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&w->dsa_idx_k[i], (size_t)w->max_context * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t)) != hipSuccess) {
            set_err(error, error_size, "DSA KV cache alloc failed");
            nc5f_worker_destroy(w);
            return false;
        }
    }

    bool aok =
        hipMalloc(&w->streams_f32, NC5F_HC_STREAMS * NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->x_bf16, NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->shortcut_bf16, NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->latent_in_bf16, NC5F_MOE_LATENT_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->latent_norm_bf16, NC5F_MOE_LATENT_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->latent_accum_f32, NC5F_EXPERTS_PER_TOKEN * NC5F_MOE_LATENT_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->exp_inter_bf16, NC5F_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dense_inter_bf16, NC5F_DENSE_INTERMEDIATE_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->shared_out_bf16, NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->ffn_out_bf16, NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->attn_out_bf16, NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->router_logits_f32, NC5F_ROUTED_EXPERTS_PER_LAYER * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->logits_f32, NC5F_VOCAB_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->gdp_q, NC5F_GDP_Q_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_k, NC5F_GDP_K_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_v, NC5F_GDP_V_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_gate, NC5F_GDP_INNER_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_alpha, NC5F_GDP_HEAD_COUNT * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_beta, NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_conv_out, NC5F_GDP_CONV_CHANNELS * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->gdp_out, NC5F_GDP_INNER_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_q, NC5F_DSA_Q_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_k, NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_v, NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_attn_val, NC5F_DSA_Q_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_q_ln, NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_q, NC5F_DSA_INDEXER_HEADS * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_k_raw, NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_w, NC5F_DSA_INDEXER_HEADS * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_scores, (size_t)w->max_context * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->dsa_topk_idx, NC5F_DSA_INDEXER_TOP_K * sizeof(int32_t)) == hipSuccess;
    if (!aok) {
        set_err(error, error_size, "activation scratch alloc failed");
        nc5f_worker_destroy(w);
        return false;
    }

    if (!nc5f_worker_reset_state(w, false, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("nc5f_worker ready in %.2fs: static=%s slots=%u/L (%.2f GiB cache) mzg2_experts=%llu "
           "shortcut_prefetch=%s VmRSS=%.2f GiB VmSwap=%llu KiB\n",
           elapsed_ms(t0, t1) / 1000.0,
           w->static_q8 ? "Q8_128" : "BF16",
           cfg->slots_per_layer,
           (double)pool_bytes / (1024.0 * 1024.0 * 1024.0),
           (unsigned long long)(w->mzg2 ? nc5f_mzg2_store_expert_count(w->mzg2) : 0u),
           w->shortcut_prefetch ? "ON" : "OFF",
           (double)nc5f_worker_vm_rss_kib() / (1024.0 * 1024.0),
           (unsigned long long)nc5f_worker_vm_swap_kib());
    fflush(stdout);

    *out = w;
    return true;
}

extern "C" void nc5f_worker_set_shortcut_prefetch(nc5f_worker *w, bool enabled)
{
    if (w) w->shortcut_prefetch = enabled;
}

extern "C" void nc5f_worker_set_force_raw(nc5f_worker *w, bool force_raw)
{
    if (w) w->force_raw_gguf = force_raw;
}

extern "C" void nc5f_worker_cache_stats(const nc5f_worker *w, ergo_expert_cache_stats *out)
{
    if (w && w->cache && out) ergo_expert_cache_get_stats(w->cache, out);
}

extern "C" bool nc5f_worker_reset_state(nc5f_worker *w, bool reset_cache, char *error, size_t error_size)
{
    if (!w) { set_err(error, error_size, "null worker"); return false; }
    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        if (hipMemsetAsync(w->gdp_conv_state[i], 0, 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float), w->stream) != hipSuccess ||
            hipMemsetAsync(w->gdp_ssm_state[i], 0, NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float), w->stream) != hipSuccess) {
            set_err(error, error_size, "GDP state memset failed");
            return false;
        }
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "reset sync failed");
        return false;
    }
    w->seq_pos = 0u;
    if (reset_cache) {
        if (!ergo_expert_cache_reset(w->cache, error, error_size)) return false;
    }
    return true;
}

static bool run_attention_block(nc5f_worker *w, uint32_t layer, char *error, size_t error_size)
{
    const LayerWeights &lw = w->layers[layer];
    hipStream_t s = w->stream;

    if (!nc5f_rocm_hc_read_rmsnorm(w->x_bf16, nullptr, w->streams_f32,
                                   lw.hc_attn_read, lw.attn_norm,
                                   NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)) {
        set_err(error, error_size, "attn hc_read_rmsnorm failed L%u", layer);
        return false;
    }

    if (nc5f_layer_is_gdp(layer)) {
        const int32_t gi = nc5f_layer_gdp_index(layer);
        if (!static_gemv_bf16(lw.attn_q, w->gdp_q, w->x_bf16, s) ||
            !static_gemv_bf16(lw.attn_k, w->gdp_k, w->x_bf16, s) ||
            !static_gemv_bf16(lw.attn_v, w->gdp_v, w->x_bf16, s) ||
            !static_gemv_bf16(lw.attn_gate, w->gdp_gate, w->x_bf16, s) ||
            !static_gemv_bf16(lw.ssm_alpha, w->gdp_alpha, w->x_bf16, s) ||
            !static_gemv_bf16(lw.ssm_beta, w->gdp_beta, w->x_bf16, s) ||
            !nc5f_rocm_gdp_conv1d_silu_f32(w->gdp_conv_out, w->gdp_conv_state[gi],
                                           w->gdp_q, w->gdp_k, w->gdp_v, lw.ssm_conv1d, s) ||
            !nc5f_rocm_gdp_delta_step_bf16(w->gdp_out, w->gdp_ssm_state[gi],
                                           w->gdp_conv_out, w->gdp_alpha, w->gdp_beta,
                                           w->gdp_gate, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                           NC5F_GDP_DECAY_MIN, NC5F_RMS_NORM_EPS, s) ||
            !static_gemv_bf16(lw.attn_output, w->attn_out_bf16, w->gdp_out, s)) {
            set_err(error, error_size, "GDP block failed L%u", layer);
            return false;
        }
    } else {
        const int32_t di = nc5f_layer_dsa_index(layer);
        const uint32_t n_kv = w->seq_pos + 1u;
        if (!static_gemv_bf16(lw.attn_q, w->dsa_q, w->x_bf16, s) ||
            !static_gemv_bf16(lw.attn_k, w->dsa_k, w->x_bf16, s) ||
            !static_gemv_bf16(lw.attn_v, w->dsa_v, w->x_bf16, s) ||
            !static_gemv_bf16(lw.indexer_k, w->dsa_idx_k_raw, w->x_bf16, s) ||
            !nc5f_rocm_dsa_kv_append(w->dsa_k_cache[di], w->dsa_v_cache[di], w->dsa_idx_k[di],
                                     w->dsa_k, w->dsa_v, w->dsa_idx_k_raw,
                                     lw.indexer_k_norm_w, lw.indexer_k_norm_b,
                                     w->seq_pos, NC5F_LAYER_NORM_EPS, s)) {
            set_err(error, error_size, "DSA proj/kv failed L%u", layer);
            return false;
        }
        const int32_t *idx_ptr = nullptr;
        uint32_t n_active = n_kv;
        if (n_kv > NC5F_DSA_INDEXER_TOP_K) {
            if (!nc5f_rocm_layernorm_bf16_to_bf16(w->dsa_q_ln, w->x_bf16,
                                                  lw.indexer_q_norm_w, lw.indexer_q_norm_b,
                                                  NC5F_HIDDEN_SIZE, NC5F_LAYER_NORM_EPS, s) ||
                !static_gemv_bf16(lw.indexer_q_b, w->dsa_idx_q, w->dsa_q_ln, s) ||
                !nc5f_rocm_f32_gemv_bf16_in(w->dsa_idx_w, lw.indexer_proj, w->x_bf16,
                                            NC5F_DSA_INDEXER_HEADS, NC5F_HIDDEN_SIZE, s) ||
                !nc5f_rocm_dsa_indexer_top_k(w->dsa_topk_idx, w->dsa_idx_scores,
                                             w->dsa_idx_q, w->dsa_idx_k[di], w->dsa_idx_w,
                                             n_kv, NC5F_DSA_INDEXER_TOP_K, s)) {
                set_err(error, error_size, "DSA indexer failed L%u", layer);
                return false;
            }
            idx_ptr = w->dsa_topk_idx;
            n_active = NC5F_DSA_INDEXER_TOP_K;
        }
        if (!nc5f_rocm_dsa_mqa_decode_bf16(w->dsa_attn_val, w->dsa_q,
                                           w->dsa_k_cache[di], w->dsa_v_cache[di],
                                           idx_ptr, n_active, s) ||
            !static_gemv_bf16(lw.attn_output, w->attn_out_bf16, w->dsa_attn_val, s)) {
            set_err(error, error_size, "DSA MQA decode failed L%u", layer);
            return false;
        }
    }

    if (!nc5f_rocm_hc_write_bf16(w->streams_f32, lw.hc_attn_mix, lw.hc_attn_write,
                                 w->attn_out_bf16, NC5F_HIDDEN_SIZE, s)) {
        set_err(error, error_size, "attn hc_write failed L%u", layer);
        return false;
    }
    return true;
}

static bool run_expert_gemv(nc5f_worker *w, uint32_t slot, uint32_t k_idx, float weight)
{
    const uint8_t *base = w->expert_pool + static_cast<uint64_t>(slot) * NC5F_EXPERT_TOTAL_BYTES;
    const uint8_t *up_pk = base;
    const uint8_t *up_sc = base + NC5F_EXPERT_UP_PACKED_BYTES;
    const uint8_t *dn_pk = up_sc + NC5F_EXPERT_UP_SCALE_BYTES;
    const uint8_t *dn_sc = dn_pk + NC5F_EXPERT_DOWN_PACKED_BYTES;
    float *dst = w->latent_accum_f32 + static_cast<uint64_t>(k_idx) * NC5F_MOE_LATENT_SIZE;
    return nc5f_rocm_fast_mxfp4_gemv_bf16(w->exp_inter_bf16, up_pk, up_sc, w->latent_in_bf16,
                                          NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE,
                                          true, w->stream) &&
           nc5f_rocm_fast_mxfp4_gemv_write_f32(dst, dn_pk, dn_sc, w->exp_inter_bf16,
                                               NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE,
                                               weight, w->stream);
}

static bool submit_layer_misses(nc5f_worker              *w,
                                uint32_t                  layer,
                                const ergo_expert_cache_access *acc,
                                PendingMiss              *misses,
                                uint32_t                 *out_miss_count,
                                uint32_t                 *out_sqe_count,
                                nc5f_step_stats          *stats,
                                char                     *error,
                                size_t                    error_size)
{
    k3_io_request reqs[kStagingSlots * 2u];
    uint64_t boffs[kStagingSlots * 2u];
    uint16_t n_req = 0u;
    uint32_t n_miss = 0u;

    for (uint32_t k = 0u; k < NC5F_EXPERTS_PER_TOKEN; ++k) {
        if (acc[k].hit) {
            stats->cache_hits++;
            continue;
        }
        stats->cache_misses++;
        PendingMiss &pm = misses[n_miss];
        pm = {};
        pm.k_idx = k;
        pm.expert_id = w->top10_ids_h[k];
        pm.dst_slot = acc[k].admit ? acc[k].destination_slot : w->total_cache_slots;
        pm.staging_idx = n_miss;

        nc5f_mzg2_span msp{};
        if (!w->force_raw_gguf && w->mzg2 &&
            nc5f_mzg2_store_span(w->mzg2, layer, pm.expert_id, &msp)) {
            pm.is_mzg2 = true;
            pm.mzg2_bytes = msp.bytes;
            stats->mzg2_misses++;
            if (msp.mirror_fd >= 0 && msp.split_bytes > 0u) {
                pm.expected_sqes = 2u;
                reqs[n_req].fd = msp.direct_fd;
                reqs[n_req].offset = msp.offset;
                reqs[n_req].bytes = msp.split_bytes;
                reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 0u);
                reqs[n_req].user_data = n_miss;
                boffs[n_req] = 0u;
                n_req++;

                reqs[n_req].fd = msp.mirror_fd;
                reqs[n_req].offset = msp.offset + msp.split_bytes;
                reqs[n_req].bytes = msp.bytes - msp.split_bytes;
                reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 1u);
                reqs[n_req].user_data = n_miss;
                boffs[n_req] = msp.split_bytes;
                n_req++;
            } else {
                pm.expected_sqes = 1u;
                reqs[n_req].fd = msp.direct_fd;
                reqs[n_req].offset = msp.offset;
                reqs[n_req].bytes = msp.bytes;
                reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 0u);
                reqs[n_req].user_data = n_miss;
                boffs[n_req] = 0u;
                n_req++;
            }
        } else {
            nc5f_expert_spans esp{};
            if (!nc5f_resolve_expert_spans(&w->gguf, layer, pm.expert_id, &esp, error, error_size)) {
                return false;
            }
            pm.is_mzg2 = false;
            pm.expected_sqes = 2u;
            stats->raw_misses++;

            const uint64_t up_al = esp.up_offset & ~UINT64_C(4095);
            pm.raw_up_pad = esp.up_offset - up_al;
            const uint64_t up_len = align_up(pm.raw_up_pad + esp.up_bytes, 4096u);

            const uint64_t dn_al = esp.down_offset & ~UINT64_C(4095);
            pm.raw_dn_pad = esp.down_offset - dn_al;
            const uint64_t dn_len = align_up(pm.raw_dn_pad + esp.down_bytes, 4096u);

            reqs[n_req].fd = (esp.up_direct_fd >= 0) ? esp.up_direct_fd : esp.up_fd;
            reqs[n_req].offset = up_al;
            reqs[n_req].bytes = static_cast<uint32_t>(up_len);
            reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 0u);
            reqs[n_req].user_data = n_miss;
            boffs[n_req] = 0u;
            n_req++;

            reqs[n_req].fd = (esp.down_direct_fd >= 0) ? esp.down_direct_fd : esp.down_fd;
            reqs[n_req].offset = dn_al;
            reqs[n_req].bytes = static_cast<uint32_t>(dn_len);
            reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 1u);
            reqs[n_req].user_data = n_miss;
            boffs[n_req] = kRawSubCap;
            n_req++;
        }
        n_miss++;
    }

    if (n_req > 0u) {
        if (!k3_io_uring_submit_batch_at(w->ring, reqs, boffs, n_req, error, error_size)) {
            return false;
        }
    }
    *out_miss_count = n_miss;
    *out_sqe_count = n_req;
    return true;
}

static bool drain_misses_and_compute_pass2(nc5f_worker     *w,
                                           uint32_t         layer,
                                           PendingMiss     *misses,
                                           uint32_t         n_miss,
                                           uint32_t         total_sqes,
                                           nc5f_step_stats *stats,
                                           char            *error,
                                           size_t           error_size)
{
    uint32_t done_sqes = 0u;
    bool had_mzg2 = false;
    while (done_sqes < total_sqes) {
        k3_io_completion comps[kStagingSlots * 2u];
        uint16_t got = 0u;
        struct timespec io0, io1;
        clock_gettime(CLOCK_MONOTONIC, &io0);
        if (!k3_io_uring_wait(w->ring, comps, kStagingSlots * 2u, &got, error, error_size)) {
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &io1);
        stats->io_wait_ms += elapsed_ms(io0, io1);
        done_sqes += got;

        for (uint16_t c = 0u; c < got; ++c) {
            if (comps[c].result <= 0) {
                set_err(error, error_size, "io_uring read failed L%u res=%d", layer, comps[c].result);
                return false;
            }
            const uint32_t mi = static_cast<uint32_t>(comps[c].user_data);
            PendingMiss &pm = misses[mi];
            pm.done_sqes++;
            if (pm.done_sqes == pm.expected_sqes && !pm.launched) {
                pm.launched = true;
                uint8_t *dst = w->expert_pool + static_cast<uint64_t>(pm.dst_slot) * NC5F_EXPERT_TOTAL_BYTES;
                if (pm.is_mzg2) {
                    had_mzg2 = true;
                    if (!nc5f_mzg2_store_launch(w->mzg2, layer, pm.expert_id,
                                                w->stage_host[pm.staging_idx],
                                                w->stage_dev[pm.staging_idx],
                                                pm.mzg2_bytes, dst,
                                                w->mzg2_err_d + static_cast<uint32_t>(nc5f_layer_moe_index(layer)) * kStagingSlots + pm.staging_idx,
                                                w->stream, error, error_size)) {
                        return false;
                    }
                } else {
                    const uint8_t *dev_base = static_cast<const uint8_t *>(w->stage_dev[pm.staging_idx]);
                    if (!nc5f_rocm_gguf_mxfp4_unpack_ocp(dst,
                                                         dev_base + pm.raw_up_pad,
                                                         dev_base + kRawSubCap + pm.raw_dn_pad,
                                                         w->stream)) {
                        set_err(error, error_size, "raw GGUF unpack failed L%u E%u", layer, pm.expert_id);
                        return false;
                    }
                }
                if (!run_expert_gemv(w, pm.dst_slot, pm.k_idx, w->top10_w_h[pm.k_idx])) {
                    set_err(error, error_size, "pass-2 expert GEMV failed L%u E%u", layer, pm.expert_id);
                    return false;
                }
            }
        }
    }
    (void)had_mzg2; (void)n_miss;
    return true;
}

extern "C" bool nc5f_worker_step_token(nc5f_worker     *w,
                                       uint32_t         token_id,
                                       bool             compute_logits,
                                       float           *out_logits_f32_opt,
                                       nc5f_step_stats *stats_out,
                                       char            *error,
                                       size_t           error_size)
{
    if (!w || token_id >= NC5F_VOCAB_SIZE || w->seq_pos >= w->max_context) {
        set_err(error, error_size, "invalid token_id (%u) or context full (%u/%u)",
                token_id, w ? w->seq_pos : 0u, w ? w->max_context : 0u);
        return false;
    }

    nc5f_step_stats st{};
    memset(w->mzg2_err_h, 0, NC5F_MOE_LAYER_COUNT * kStagingSlots * sizeof(uint32_t));
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    hipStream_t s = w->stream;
    if (!nc5f_rocm_embed_init_hc(w->streams_f32, w->token_embd_bf16, token_id,
                                 NC5F_HIDDEN_SIZE, s)) {
        set_err(error, error_size, "embed_init_hc failed");
        return false;
    }

    for (uint32_t l = 0u; l < NC5F_LAYER_COUNT; ++l) {
        const LayerWeights &lw = w->layers[l];

        if (lw.kind == NC5F_LAYER_GDP_ONLY) {
            if (!run_attention_block(w, l, error, error_size)) return false;
            continue;
        }

        if (lw.kind == NC5F_LAYER_GDP_DENSE) {
            if (!run_attention_block(w, l, error, error_size)) return false;
            if (!nc5f_rocm_hc_read_rmsnorm(w->x_bf16, nullptr, w->streams_f32,
                                           lw.hc_ffn_read, lw.ffn_norm,
                                           NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
                !static_gemv_bf16(lw.ffn_up, w->dense_inter_bf16, w->x_bf16, s) ||
                !nc5f_rocm_relu2_clamp16_bf16(w->dense_inter_bf16, NC5F_DENSE_INTERMEDIATE_SIZE,
                                              NC5F_RELU_CLAMP, s) ||
                !static_gemv_bf16(lw.ffn_down, w->ffn_out_bf16, w->dense_inter_bf16, s) ||
                !nc5f_rocm_hc_write_bf16(w->streams_f32, lw.hc_ffn_mix, lw.hc_ffn_write,
                                         w->ffn_out_bf16, NC5F_HIDDEN_SIZE, s)) {
                set_err(error, error_size, "dense FFN failed L%u", l);
                return false;
            }
            continue;
        }

        /* Shortcut Latent ReLU^2 MoE layer (DSA+MoE or GDP+MoE). */
        const uint16_t moe_idx = static_cast<uint16_t>(nc5f_layer_moe_index(l));
        ergo_expert_cache_access acc[NC5F_EXPERTS_PER_TOKEN]{};
        PendingMiss misses[NC5F_EXPERTS_PER_TOKEN]{};
        uint32_t n_miss = 0u, total_sqes = 0u;

        /* 1. Compute pre-attention shortcut = RMSNorm(hc_moe_read . streams, ffn_pre_exp_norm). */
        if (!nc5f_rocm_hc_read_rmsnorm(w->shortcut_bf16, nullptr, w->streams_f32,
                                       lw.hc_moe_read, lw.ffn_pre_exp_norm,
                                       NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)) {
            set_err(error, error_size, "shortcut hc_read_rmsnorm failed L%u", l);
            return false;
        }

        if (w->shortcut_prefetch) {
            /* EARLY-ROUTER SHORTCUT PREFETCH PATH:
             * Run router + latent_down BEFORE attention, submit io_uring reads immediately,
             * then hide NVMe latency under GDP/DSA + shared expert + pass-1 cache hits! */
            if (!nc5f_rocm_f32_gemv_bf16_in(w->router_logits_f32, lw.ffn_gate_inp,
                                            w->shortcut_bf16, NC5F_ROUTED_EXPERTS_PER_LAYER,
                                            NC5F_HIDDEN_SIZE, s) ||
                !nc5f_rocm_router_top10_f32(w->top10_ids_d, w->top10_w_d,
                                            w->router_logits_f32, lw.exp_probs_b,
                                            NC5F_ROUTED_EXPERTS_PER_LAYER,
                                            NC5F_EXPERTS_PER_TOKEN, NC5F_EXPERT_WEIGHTS_SCALE, s) ||
                hipEventRecord(w->router_ev, s) != hipSuccess) {
                set_err(error, error_size, "early router failed L%u", l);
                return false;
            }
            /* Enqueue latent_down + attention + shared expert AFTER router_ev?
             * Sync router_ev immediately (it finishes in ~0.12 ms after previous layer completes!)
             * so NVMe SQEs enter the kernel queue BEFORE GDP/DSA starts! */
            struct timespec r0, r1;
            clock_gettime(CLOCK_MONOTONIC, &r0);
            if (hipEventSynchronize(w->router_ev) != hipSuccess) {
                set_err(error, error_size, "router_ev sync failed L%u", l);
                return false;
            }
            clock_gettime(CLOCK_MONOTONIC, &r1);
            st.router_sync_ms += elapsed_ms(r0, r1);

            if (!ergo_expert_cache_plan(w->cache, moe_idx, w->top10_ids_h,
                                        NC5F_EXPERTS_PER_TOKEN, acc, error, error_size) ||
                !submit_layer_misses(w, l, acc, misses, &n_miss, &total_sqes, &st, error, error_size)) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }

            /* WHILE NVMe DMA STREAMS MISSES: run latent_down + GDP/DSA + shared expert + Pass-1 hits! */
            if (!static_gemv_bf16(lw.ffn_latent_down, w->latent_in_bf16, w->shortcut_bf16, s) ||
                !run_attention_block(w, l, error, error_size) ||
                !nc5f_rocm_hc_read_rmsnorm(w->x_bf16, nullptr, w->streams_f32,
                                           lw.hc_ffn_read, lw.ffn_norm,
                                           NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
                !static_gemv_bf16(lw.ffn_up_shexp, w->exp_inter_bf16, w->x_bf16, s) ||
                !nc5f_rocm_relu2_clamp16_bf16(w->exp_inter_bf16, NC5F_SHARED_INTERMEDIATE_SIZE,
                                              NC5F_RELU_CLAMP, s) ||
                !static_gemv_bf16(lw.ffn_down_shexp, w->shared_out_bf16, w->exp_inter_bf16, s) ||
                false) {
                ergo_expert_cache_abort(w->cache);
                set_err(error, error_size, "overlap work failed L%u", l);
                return false;
            }
            for (uint32_t k = 0u; k < NC5F_EXPERTS_PER_TOKEN; ++k) {
                if (acc[k].hit) {
                    if (!run_expert_gemv(w, acc[k].source_slot, k, w->top10_w_h[k])) {
                        ergo_expert_cache_abort(w->cache);
                        set_err(error, error_size, "pass-1 hit GEMV failed L%u", l);
                        return false;
                    }
                }
            }
            if (total_sqes > 0u) {
                if (!drain_misses_and_compute_pass2(w, l, misses, n_miss, total_sqes, &st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
            }
            if (!ergo_expert_cache_commit(w->cache, error, error_size)) return false;
        } else {
            /* NO-PREFETCH A/B BASELINE:
             * Run attention + shared expert FIRST, then router + blocking io_uring reads! */
            if (!run_attention_block(w, l, error, error_size) ||
                !nc5f_rocm_hc_read_rmsnorm(w->x_bf16, nullptr, w->streams_f32,
                                           lw.hc_ffn_read, lw.ffn_norm,
                                           NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
                !static_gemv_bf16(lw.ffn_up_shexp, w->exp_inter_bf16, w->x_bf16, s) ||
                !nc5f_rocm_relu2_clamp16_bf16(w->exp_inter_bf16, NC5F_SHARED_INTERMEDIATE_SIZE,
                                              NC5F_RELU_CLAMP, s) ||
                !static_gemv_bf16(lw.ffn_down_shexp, w->shared_out_bf16, w->exp_inter_bf16, s) ||
                !static_gemv_bf16(lw.ffn_latent_down, w->latent_in_bf16, w->shortcut_bf16, s) ||
                !nc5f_rocm_f32_gemv_bf16_in(w->router_logits_f32, lw.ffn_gate_inp,
                                            w->shortcut_bf16, NC5F_ROUTED_EXPERTS_PER_LAYER,
                                            NC5F_HIDDEN_SIZE, s) ||
                !nc5f_rocm_router_top10_f32(w->top10_ids_d, w->top10_w_d,
                                            w->router_logits_f32, lw.exp_probs_b,
                                            NC5F_ROUTED_EXPERTS_PER_LAYER,
                                            NC5F_EXPERTS_PER_TOKEN, NC5F_EXPERT_WEIGHTS_SCALE, s) ||
                hipEventRecord(w->router_ev, s) != hipSuccess ||
                hipEventSynchronize(w->router_ev) != hipSuccess) {
                set_err(error, error_size, "baseline attn/router failed L%u", l);
                return false;
            }
            if (!ergo_expert_cache_plan(w->cache, moe_idx, w->top10_ids_h,
                                        NC5F_EXPERTS_PER_TOKEN, acc, error, error_size) ||
                !submit_layer_misses(w, l, acc, misses, &n_miss, &total_sqes, &st, error, error_size) ||
                false) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            for (uint32_t k = 0u; k < NC5F_EXPERTS_PER_TOKEN; ++k) {
                if (acc[k].hit) {
                    if (!run_expert_gemv(w, acc[k].source_slot, k, w->top10_w_h[k])) {
                        ergo_expert_cache_abort(w->cache);
                        set_err(error, error_size, "pass-1 hit GEMV failed L%u", l);
                        return false;
                    }
                }
            }
            if (total_sqes > 0u) {
                if (!drain_misses_and_compute_pass2(w, l, misses, n_miss, total_sqes, &st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
            }
            if (!ergo_expert_cache_commit(w->cache, error, error_size)) return false;
        }

        /* Latent RMSNorm + latent_up + shared merge + HC FFN write. */
        if (!nc5f_rocm_sum10_rmsnorm_f32_to_bf16(w->latent_norm_bf16, w->latent_accum_f32,
                                                lw.ffn_routed_norm, NC5F_MOE_LATENT_SIZE,
                                                NC5F_EXPERTS_PER_TOKEN, NC5F_RMS_NORM_EPS, s) ||
            !static_gemv_bf16(lw.ffn_latent_up, w->ffn_out_bf16, w->latent_norm_bf16, s) ||
            !nc5f_rocm_add_bf16(w->ffn_out_bf16, w->ffn_out_bf16, w->shared_out_bf16,
                                NC5F_HIDDEN_SIZE, s) ||
            !nc5f_rocm_hc_write_bf16(w->streams_f32, lw.hc_ffn_mix, lw.hc_ffn_write,
                                     w->ffn_out_bf16, NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "MoE merge/hc_write failed L%u", l);
            return false;
        }
    }

    if (compute_logits) {
        if (!nc5f_rocm_hc_read_rmsnorm(w->x_bf16, nullptr, w->streams_f32,
                                       w->hc_head_read_f32, w->output_norm_f32,
                                       NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
            !static_gemv_f32(w->output_head, w->logits_f32, w->x_bf16, s) ||
            !nc5f_rocm_argmax_f32(w->argmax_idx_d, w->argmax_val_d, w->logits_f32,
                                  NC5F_VOCAB_SIZE, s) ||
            hipStreamSynchronize(s) != hipSuccess) {
            set_err(error, error_size, "lm_head/argmax failed");
            return false;
        }
        st.next_token_id = *w->argmax_idx_h;
        st.next_token_logit = *w->argmax_val_h;
        if (out_logits_f32_opt) {
            if (hipMemcpy(out_logits_f32_opt, w->logits_f32,
                          NC5F_VOCAB_SIZE * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                set_err(error, error_size, "logits D2H failed");
                return false;
            }
        }
    } else {
        if (hipStreamSynchronize(s) != hipSuccess) {
            set_err(error, error_size, "prefill step sync failed");
            return false;
        }
    }

    if (st.mzg2_misses > 0u) {
        for (uint32_t ei = 0u; ei < NC5F_MOE_LAYER_COUNT * kStagingSlots; ++ei) {
            if (w->mzg2_err_h[ei] != 0u) {
                set_err(error, error_size, "MZG2 GPU decode error_flags=0x%x slot=%u", w->mzg2_err_h[ei], ei);
                return false;
            }
        }
    }
    w->seq_pos++;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    st.total_ms = elapsed_ms(t0, t1);
    if (stats_out) *stats_out = st;
    return true;
}

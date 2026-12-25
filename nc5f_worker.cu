#include "nc5f_worker.h"
#include "k3_io_uring.h"
#include "ergo_rocm_ops.h"
#include "k3_rocm_ops.h"
#include "nc5f_batch_ops.h"
#include "nc5f_prefill_ops.h"
#include "nc5f_gguf.h"
#include "nc5f_mzg2.h"
#include "nc5f_rocm_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vector>

namespace {

constexpr uint32_t kStagingSlots = 16u; /* 16 slots = 100% steady-state B=1..4 misses in 1 wave */
constexpr uint32_t kScratchExpertSlots = kStagingSlots; /* 1 dedicated scratch slot per staging slot (zero serial fallback) */
constexpr uint32_t kMaxBatch = NC5F_MAX_VERIFY_BATCH;
constexpr uint32_t kMaxChunk = NC5F_MAX_PREFILL_CHUNK; /* 1024 */
constexpr uint32_t kMaxUnique = kMaxBatch * NC5F_EXPERTS_PER_TOKEN; /* 40 */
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

struct MtpLayer {
    bool      loaded = false;
    uint32_t  kv_pos = 0u;

    /* blk.52 nextn projection & norms */
    float    *enorm = nullptr;            /* F32 [5632] */
    float    *hnorm = nullptr;            /* F32 [5632] */
    float    *shared_head_norm = nullptr; /* F32 [5632] */
    StaticMat eh_proj;                    /* [5632, 11264] */

    /* blk.52 DSA attention */
    float    *attn_norm = nullptr;
    StaticMat attn_q;
    StaticMat attn_k;
    StaticMat attn_v;
    StaticMat attn_output;
    StaticMat indexer_q_b;
    StaticMat indexer_k;
    float    *indexer_proj = nullptr;
    float    *indexer_q_norm_w = nullptr;
    float    *indexer_q_norm_b = nullptr;
    float    *indexer_k_norm_w = nullptr;
    float    *indexer_k_norm_b = nullptr;

    /* MTP MoE (512 resident OCP MXFP4 experts + shared FFN) */
    float    *ffn_norm = nullptr;
    float    *ffn_pre_exp_norm = nullptr; /* Optional (present in Nano blk.40, absent in Flash blk.52) */
    float    *ffn_routed_norm = nullptr;
    float    *ffn_gate_inp = nullptr;     /* F32 [512, 5632] */
    float    *exp_probs_b = nullptr;      /* F32 [512] */
    StaticMat ffn_latent_down;
    StaticMat ffn_latent_up;
    StaticMat ffn_up_shexp;
    StaticMat ffn_down_shexp;
    uint8_t  *experts = nullptr;          /* 512 * NC5F_EXPERT_TOTAL_BYTES (5.578 GiB) */

    /* blk.52 KV cache & scratch */
    uint16_t *k_cache = nullptr;          /* [max_ctx, 256] BF16 */
    uint16_t *v_cache = nullptr;          /* [max_ctx, 256] BF16 */
    uint16_t *idx_k = nullptr;            /* [max_ctx, 128] BF16 */
    uint16_t *eh_bf16 = nullptr;          /* [11264] BF16 */
    float    *x_f32 = nullptr;            /* [5632] F32 */
    float    *res_f32 = nullptr;          /* [5632] F32 */
    float    *cur_out_f32 = nullptr;      /* [5632] F32 */
    float    *pending_h_f32 = nullptr;    /* [5632] F32 (exact trunk h at kv_pos - 1) */
    float    *draft_h_a_f32 = nullptr;    /* [5632] F32 ping-pong draft hidden */
    float    *draft_h_b_f32 = nullptr;    /* [5632] F32 ping-pong draft hidden */
};

struct UniqueExpert {
    uint16_t          expert_id;
    nc5f_expert_group grp;
};

struct ChunkExpert {
    uint16_t expert_id;
    uint32_t offset;
    uint32_t count;
};

static int cmp_chunk_expert_desc(const void *a, const void *b)
{
    const ChunkExpert *ca = static_cast<const ChunkExpert *>(a);
    const ChunkExpert *cb = static_cast<const ChunkExpert *>(b);
    if (cb->count != ca->count) return (cb->count > ca->count) ? 1 : -1;
    return (ca->expert_id < cb->expert_id) ? -1 : 1;
}

struct PendingMiss {
    uint32_t uniq_idx;       /* index into uniq[0..n_uniq-1] */
    uint32_t miss_global_idx;/* index in [0..kMaxUnique-1] for mzg2_err_d */
    uint32_t expert_id;
    uint32_t dst_slot;       /* cache slot, or total_slots (scratch) */
    uint32_t staging_idx;    /* 0..kStagingSlots-1 */
    bool     is_mzg2;
    uint32_t expected_sqes;  /* 1 or 2 */
    uint32_t done_sqes;
    uint32_t mzg2_bytes;
    uint32_t min_bytes[2];   /* exact bytes (MZG2) or pad + payload bytes (aligned raw) per SQE part */
    uint64_t raw_up_pad;
    uint64_t raw_dn_pad;
    bool     launched;
};

struct GdpLane {
    int32_t bound_slot = -1; /* -1 = unbound, else slot_id [0..num_kv_slots-1] */
    float  *conv_state[NC5F_GDP_LAYER_COUNT]{};
    float  *ssm_state[NC5F_GDP_LAYER_COUNT]{};
    float  *mtp_pending_h_f32 = nullptr;
};

struct SessionSlot {
    uint32_t                       slot_id = 0u;
    nc5f_slot_state                state = NC5F_SLOT_EMPTY;
    int32_t                        gdp_lane = -1; /* >=0 if live GDP state is resident in w->gdp_lanes[gdp_lane] */
    uint64_t                       last_used_seq = 0u;
    uint32_t                       seq_pos = 0u;
    uint32_t                       mtp_kv_pos = 0u;
    bool                           live_has_vision = false;
    bool                           live_vision_untracked = false;
    bool                           gdp_blob_valid = false;
    uint8_t                       *live_gdp_blob = nullptr;
    std::vector<uint32_t>          live_tokens;
    std::vector<nc5f_vision_span>  registered_vision_spans;
    std::vector<nc5f_vision_span>  live_vision_spans;
    std::vector<nc5f_kv_page_hash> page_hashes;

    bool                           prefix_snap_valid = false;
    uint8_t                       *prefix_snap_blob = nullptr;
    std::vector<uint32_t>          prefix_snap_tokens;
    std::vector<nc5f_vision_span>  prefix_snap_vision_spans;

    std::vector<int32_t>           block_table_h;
    uint32_t                       pages_held = 0u;
    int32_t                       *block_table_d = nullptr;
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
        return nc5f_rocm_fast_q8_128_gemv_bf16(out_bf16, static_cast<const int8_t *>(m.data),
                                               m.scales, in_bf16, m.rows, m.cols, stream);
    }
    return nc5f_rocm_fast_bf16_gemv_bf16(out_bf16, static_cast<const uint16_t *>(m.data),
                                         in_bf16, m.rows, m.cols, stream);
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

static bool static_gemm_bf16(const StaticMat &m,
                             uint16_t        *out_bf16,
                             const uint16_t  *in_bf16,
                             uint32_t         B,
                             hipStream_t      stream)
{
    if (m.is_q8) {
        return nc5f_rocm_q8_128_gemm_b_bf16(out_bf16, static_cast<const int8_t *>(m.data),
                                            m.scales, in_bf16, B, m.rows, m.cols, stream);
    }
    return nc5f_rocm_bf16_gemm_b_bf16(out_bf16, static_cast<const uint16_t *>(m.data),
                                      in_bf16, B, m.rows, m.cols, stream);
}

static bool static_gemm_bf16_relu2(const StaticMat &m,
                                   uint16_t        *out_bf16,
                                   const uint16_t  *in_bf16,
                                   uint32_t         B,
                                   hipStream_t      stream)
{
    if (m.is_q8) {
        return nc5f_rocm_q8_128_gemm_b_bf16_relu2(out_bf16, static_cast<const int8_t *>(m.data),
                                                  m.scales, in_bf16, B, m.rows, m.cols, stream);
    }
    return nc5f_rocm_bf16_gemm_b_bf16(out_bf16, static_cast<const uint16_t *>(m.data),
                                      in_bf16, B, m.rows, m.cols, stream) &&
           nc5f_rocm_relu2_clamp16_bf16(out_bf16, B * m.rows, NC5F_RELU_CLAMP, stream);
}

static bool static_gemm_f32(const StaticMat &m,
                            float           *out_f32,
                            const uint16_t  *in_bf16,
                            uint32_t         B,
                            hipStream_t      stream)
{
    if (m.is_q8) {
        return nc5f_rocm_q8_128_gemm_b_f32(out_f32, static_cast<const int8_t *>(m.data),
                                           m.scales, in_bf16, B, m.rows, m.cols, stream);
    }
    return nc5f_rocm_bf16_gemm_b_f32(out_f32, static_cast<const uint16_t *>(m.data),
                                     in_bf16, B, m.rows, m.cols, stream);
}

static bool f32_gemm_bf16_in(float          *out_f32,
                             const float    *weights_f32,
                             const uint16_t *in_bf16,
                             uint32_t        B,
                             uint32_t        rows,
                             uint32_t        cols,
                             hipStream_t     stream)
{
    return nc5f_rocm_f32_gemm_b_bf16_in(out_f32, weights_f32, in_bf16, B, rows, cols, stream);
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
        set_err(error, error_size, "missing/bad BF16 matrix tensor: %s", name);
        return false;
    }
    const uint32_t cols = static_cast<uint32_t>(t->ne[0]);
    const uint32_t rows = static_cast<uint32_t>(t->ne[1]);
    if (use_q8 && (cols % 128u != 0u)) use_q8 = false;

    out->is_q8 = use_q8;
    out->rows = rows;
    out->cols = cols;

    const uint64_t row_bytes = static_cast<uint64_t>(cols) * 2u;
    const uint32_t max_chunk_rows = static_cast<uint32_t>(scratch_cap / row_bytes);
    if (max_chunk_rows == 0u) {
        set_err(error, error_size, "scratch too small for row of %s", name);
        return false;
    }

    if (!use_q8) {
        if (hipMalloc(&out->data, (size_t)t->byte_length) != hipSuccess) {
            set_err(error, error_size, "hipMalloc BF16 failed for %s", name);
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
                set_err(error, error_size, "hipMemcpy BF16 failed for %s", name);
                return false;
            }
            r0 += chunk;
        }
        return true;
    }

    const size_t q8_bytes = static_cast<size_t>(rows) * cols;
    const size_t sc_bytes = static_cast<size_t>(rows) * (cols / 128u) * sizeof(float);
    if (hipMalloc(&out->data, q8_bytes) != hipSuccess ||
        hipMalloc(&out->scales, sc_bytes) != hipSuccess) {
        free_static_mat(*out);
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

static void free_mtp_layer(MtpLayer &m)
{
    if (m.enorm) (void)hipFree(m.enorm);
    if (m.hnorm) (void)hipFree(m.hnorm);
    if (m.shared_head_norm) (void)hipFree(m.shared_head_norm);
    free_static_mat(m.eh_proj);
    if (m.attn_norm) (void)hipFree(m.attn_norm);
    free_static_mat(m.attn_q);
    free_static_mat(m.attn_k);
    free_static_mat(m.attn_v);
    free_static_mat(m.attn_output);
    free_static_mat(m.indexer_q_b);
    free_static_mat(m.indexer_k);
    if (m.indexer_proj) (void)hipFree(m.indexer_proj);
    if (m.indexer_q_norm_w) (void)hipFree(m.indexer_q_norm_w);
    if (m.indexer_q_norm_b) (void)hipFree(m.indexer_q_norm_b);
    if (m.indexer_k_norm_w) (void)hipFree(m.indexer_k_norm_w);
    if (m.indexer_k_norm_b) (void)hipFree(m.indexer_k_norm_b);
    if (m.ffn_norm) (void)hipFree(m.ffn_norm);
    if (m.ffn_pre_exp_norm) (void)hipFree(m.ffn_pre_exp_norm);
    if (m.ffn_routed_norm) (void)hipFree(m.ffn_routed_norm);
    if (m.ffn_gate_inp) (void)hipFree(m.ffn_gate_inp);
    if (m.exp_probs_b) (void)hipFree(m.exp_probs_b);
    free_static_mat(m.ffn_latent_down);
    free_static_mat(m.ffn_latent_up);
    free_static_mat(m.ffn_up_shexp);
    free_static_mat(m.ffn_down_shexp);
    if (m.experts) (void)hipFree(m.experts);
    if (m.k_cache) (void)hipFree(m.k_cache);
    if (m.v_cache) (void)hipFree(m.v_cache);
    if (m.idx_k) (void)hipFree(m.idx_k);
    if (m.eh_bf16) (void)hipFree(m.eh_bf16);
    if (m.x_f32) (void)hipFree(m.x_f32);
    if (m.res_f32) (void)hipFree(m.res_f32);
    if (m.cur_out_f32) (void)hipFree(m.cur_out_f32);
    if (m.pending_h_f32) (void)hipFree(m.pending_h_f32);
    if (m.draft_h_a_f32) (void)hipFree(m.draft_h_a_f32);
    if (m.draft_h_b_f32) (void)hipFree(m.draft_h_b_f32);
    m = {};
}

static bool load_mtp_layer(MtpLayer    &m,
                           const char  *mtp_path,
                           bool         static_q8,
                           uint32_t     max_context,
                           uint32_t     chunk_cap,
                           void        *host_scratch,
                           void        *dev_scratch,
                           size_t       scratch_cap,
                           hipStream_t  stream,
                           char        *error,
                           size_t       error_size)
{
    nc5f_gguf_model mg{};
    if (!nc5f_gguf_open_path(&mg, mtp_path, error, error_size)) {
        return false;
    }

    auto mtp_tn = [](char *buf, size_t sz, const char *sub) -> const char * {
        snprintf(buf, sz, "blk.%u.%s", NC5F_LAYER_COUNT, sub);
        return buf;
    };
    char tn[128];
    bool ok =
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "nextn.enorm.weight"), &m.enorm, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "nextn.hnorm.weight"), &m.hnorm, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "nextn.shared_head_norm.weight"), &m.shared_head_norm, host_scratch, scratch_cap, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "nextn.eh_proj.weight"), static_q8, &m.eh_proj, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "attn_norm.weight"), &m.attn_norm, host_scratch, scratch_cap, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "attn_q.weight"), static_q8, &m.attn_q, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "attn_k.weight"), static_q8, &m.attn_k, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "attn_v.weight"), static_q8, &m.attn_v, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "attn_output.weight"), static_q8, &m.attn_output, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "indexer.attn_q_b.weight"), static_q8, &m.indexer_q_b, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "indexer.attn_k.weight"), static_q8, &m.indexer_k, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "indexer.proj.weight"), &m.indexer_proj, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "indexer.q_norm.weight"), &m.indexer_q_norm_w, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "indexer.q_norm.bias"), &m.indexer_q_norm_b, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "indexer.k_norm.weight"), &m.indexer_k_norm_w, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "indexer.k_norm.bias"), &m.indexer_k_norm_b, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "ffn_norm.weight"), &m.ffn_norm, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "ffn_routed_norm.weight"), &m.ffn_routed_norm, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "ffn_gate_inp.weight"), &m.ffn_gate_inp, host_scratch, scratch_cap, error, error_size) &&
        load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "exp_probs_b.bias"), &m.exp_probs_b, host_scratch, scratch_cap, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "ffn_latent_down.weight"), static_q8, &m.ffn_latent_down, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "ffn_latent_up.weight"), static_q8, &m.ffn_latent_up, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "ffn_up_shexp.weight"), static_q8, &m.ffn_up_shexp, host_scratch, dev_scratch, scratch_cap, stream, error, error_size) &&
        load_static_mat(&mg, mtp_tn(tn, sizeof tn, "ffn_down_shexp.weight"), static_q8, &m.ffn_down_shexp, host_scratch, dev_scratch, scratch_cap, stream, error, error_size);

    /* Optional pre-attention Shortcut-MoE norm (present in Nano blk.40, absent in Flash blk.52). */
    if (ok && nc5f_gguf_find_tensor(&mg, mtp_tn(tn, sizeof tn, "ffn_pre_exp_norm.weight")) != nullptr) {
        ok = load_f32_tensor(&mg, mtp_tn(tn, sizeof tn, "ffn_pre_exp_norm.weight"),
                             &m.ffn_pre_exp_norm, host_scratch, scratch_cap, error, error_size);
    }

    if (!ok) {
        nc5f_gguf_close(&mg);
        return false;
    }

    /* Load and OCP-repack all 512 MTP routed MXFP4 experts (resident in VRAM). */
    const nc5f_gguf_tensor *t_up = nc5f_gguf_find_tensor(&mg, mtp_tn(tn, sizeof tn, "ffn_up_exps.weight"));
    const nc5f_gguf_tensor *t_dn = nc5f_gguf_find_tensor(&mg, mtp_tn(tn, sizeof tn, "ffn_down_exps.weight"));
    if (!t_up || !t_dn || t_up->ggml_type != NC5F_GGML_TYPE_MXFP4 || t_dn->ggml_type != NC5F_GGML_TYPE_MXFP4 ||
        t_up->byte_length != static_cast<uint64_t>(NC5F_ROUTED_EXPERTS_PER_LAYER) * NC5F_EXPERT_UP_RAW_BYTES ||
        t_dn->byte_length != static_cast<uint64_t>(NC5F_ROUTED_EXPERTS_PER_LAYER) * NC5F_EXPERT_DOWN_RAW_BYTES) {
        nc5f_gguf_close(&mg);
        set_err(error, error_size, "invalid blk.%u routed MXFP4 tensors", NC5F_LAYER_COUNT);
        return false;
    }

    const size_t exp_pool_bytes = static_cast<size_t>(NC5F_ROUTED_EXPERTS_PER_LAYER) * NC5F_EXPERT_TOTAL_BYTES;
    if (hipMalloc(&m.experts, exp_pool_bytes) != hipSuccess) {
        nc5f_gguf_close(&mg);
        set_err(error, error_size, "hipMalloc MTP experts (%.2f GiB) failed",
                (double)exp_pool_bytes / (1024.0 * 1024.0 * 1024.0));
        return false;
    }

    const uint32_t pair_bytes = NC5F_EXPERT_UP_RAW_BYTES + NC5F_EXPERT_DOWN_RAW_BYTES;
    uint32_t batch_e = static_cast<uint32_t>(scratch_cap / pair_bytes);
    if (batch_e == 0u) batch_e = 1u;
    if (batch_e > 16u) batch_e = 16u;

    uint32_t e0 = 0u;
    while (e0 < NC5F_ROUTED_EXPERTS_PER_LAYER) {
        uint32_t cnt = NC5F_ROUTED_EXPERTS_PER_LAYER - e0;
        if (cnt > batch_e) cnt = batch_e;
        const size_t up_chunk = static_cast<size_t>(cnt) * NC5F_EXPERT_UP_RAW_BYTES;
        const size_t dn_chunk = static_cast<size_t>(cnt) * NC5F_EXPERT_DOWN_RAW_BYTES;
        uint8_t *h_up = static_cast<uint8_t *>(host_scratch);
        uint8_t *h_dn = h_up + up_chunk;
        uint8_t *d_up = static_cast<uint8_t *>(dev_scratch);
        uint8_t *d_dn = d_up + up_chunk;

        if (!nc5f_gguf_pread_shard(&mg, t_up->shard,
                                   t_up->byte_offset + static_cast<uint64_t>(e0) * NC5F_EXPERT_UP_RAW_BYTES,
                                   h_up, up_chunk, error, error_size) ||
            !nc5f_gguf_pread_shard(&mg, t_dn->shard,
                                   t_dn->byte_offset + static_cast<uint64_t>(e0) * NC5F_EXPERT_DOWN_RAW_BYTES,
                                   h_dn, dn_chunk, error, error_size)) {
            nc5f_gguf_close(&mg);
            return false;
        }
        if (hipMemcpyAsync(d_up, h_up, up_chunk + dn_chunk, hipMemcpyHostToDevice, stream) != hipSuccess) {
            nc5f_gguf_close(&mg);
            set_err(error, error_size, "hipMemcpy MTP experts failed");
            return false;
        }
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint8_t *dst = m.experts + static_cast<uint64_t>(e0 + j) * NC5F_EXPERT_TOTAL_BYTES;
            if (!nc5f_rocm_gguf_mxfp4_unpack_ocp(dst,
                                                 d_up + static_cast<uint64_t>(j) * NC5F_EXPERT_UP_RAW_BYTES,
                                                 d_dn + static_cast<uint64_t>(j) * NC5F_EXPERT_DOWN_RAW_BYTES,
                                                 stream)) {
                nc5f_gguf_close(&mg);
                set_err(error, error_size, "MTP MXFP4 unpack failed E%u", e0 + j);
                return false;
            }
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            nc5f_gguf_close(&mg);
            set_err(error, error_size, "MTP unpack sync failed");
            return false;
        }
        e0 += cnt;
    }

    nc5f_gguf_close(&mg);

    const bool aok =
        hipMalloc(&m.k_cache, static_cast<size_t>(max_context) * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&m.v_cache, static_cast<size_t>(max_context) * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&m.idx_k, static_cast<size_t>(max_context) * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&m.eh_bf16, static_cast<size_t>(chunk_cap) * 2u * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&m.x_f32, static_cast<size_t>(chunk_cap) * NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&m.res_f32, NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&m.cur_out_f32, NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&m.pending_h_f32, NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&m.draft_h_a_f32, NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&m.draft_h_b_f32, NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess;
    if (!aok) {
        set_err(error, error_size, "MTP KV/scratch alloc failed");
        return false;
    }
    m.loaded = true;
    m.kv_pos = 0u;
    return true;
}

} // namespace

struct nc5f_worker {
    nc5f_gguf_model    gguf{};
    nc5f_mzg2_store   *mzg2 = nullptr;
    ergo_expert_cache *cache = nullptr;
    k3_io_uring          *ring = nullptr;
    k3_rocm_blas_context *blas = nullptr;
    hipStream_t        stream = nullptr;
    hipEvent_t         router_ev = nullptr;

    bool     static_q8 = false;
    bool     disk_embed = false;
    bool     shortcut_prefetch = true;
    bool     force_raw_gguf = false;
    bool     has_snapshots = false;
    uint32_t max_context = 8192u;
    uint32_t seq_pos = 0u;
    uint32_t last_batch_B = 0u;
    uint32_t total_cache_slots = 0u;
    uint32_t prefill_chunk_size = 64u;
    uint32_t chunk_cap = 64u;
    uint32_t exp_inter_cap = 256u;
    uint32_t last_logits_row = 0u;

    /* Global static weights */
    uint16_t *token_embd_bf16 = nullptr;
    uint32_t  token_embd_shard = 0u;
    uint64_t  token_embd_offset = 0u;
    uint16_t *disk_embd_h = nullptr;
    uint16_t *disk_embd_d = nullptr;
    float    *output_norm_f32 = nullptr;
    float    *hc_head_read_f32 = nullptr;
    StaticMat output_head;
    uint8_t  *mtp_head_q4_pk = nullptr; /* Optional draft-only Q4_32 shadow of output_head */
    uint16_t *mtp_head_q4_sc = nullptr;

    /* Per-layer static weights */
    LayerWeights layers[NC5F_LAYER_COUNT];

    /* Optional native blk.52 MTP drafter */
    MtpLayer mtp;

    /* Expert cache VRAM pool: (total_cache_slots + 1) * NC5F_EXPERT_TOTAL_BYTES */
    uint8_t *expert_pool = nullptr;

    /* io_uring registered HIP-mapped staging buffers (16 slots, 32 iovecs). */
    void      *stage_host[kStagingSlots]{};
    void      *stage_dev[kStagingSlots]{};
    hipEvent_t stage_ev[kStagingSlots]{};
    bool       stage_ev_armed[kStagingSlots]{};
    uint64_t   stage_slot_bytes = 0u;
    uint32_t *mzg2_err_h = nullptr;
    uint32_t *mzg2_err_d = nullptr;

    /* Optional prefill phase profiler (NC5F_PREFILL_PROFILE=1 summary, =2 sync per kernel group). */
    bool     pf_prof_enabled = false;
    bool     pf_prof_detail = false;
    uint64_t pf_prof_chunks = 0u;
    uint64_t pf_prof_tokens = 0u;
    uint64_t pf_prof_hits = 0u;
    uint64_t pf_prof_misses = 0u;
    uint64_t pf_prof_admits = 0u;
    double   pf_prof_total_ms = 0.0;
    double   pf_prof_router_sync_ms = 0.0;
    double   pf_prof_plan_cpu_ms = 0.0;
    double   pf_prof_io_wait_ms = 0.0;
    double   pf_prof_ev_wait_ms = 0.0;
    double   pf_prof_end_sync_ms = 0.0;
    enum PfCat : uint8_t {
        PF_EMBED = 0, PF_ROUTER, PF_LATENT_DN, PF_GDP_GEMM, PF_GDP_SSM,
        PF_DSA_GEMM, PF_DSA_CORE, PF_DENSE_FFN, PF_SHARED_FFN,
        PF_MZG2_DEC, PF_MOE_MULTI, PF_MOE_WMMA, PF_MOE_MERGE, PF_MTP_KV,
        PF_CAT_COUNT
    };
    double   pf_cat_ms[PF_CAT_COUNT]{};
    uint64_t pf_wmma_experts = 0u;
    uint64_t pf_multi_experts = 0u;

    /* Optional per-phase profiler (enabled only when NC5F_PROFILE=1; syncs per phase for exact timing). */
    bool     prof_enabled = false;
    enum ProfCat : uint8_t {
        PROF_EMBED = 0, PROF_ATTN_GDP, PROF_ATTN_DSA, PROF_DENSE_FFN,
        PROF_ROUTER, PROF_LATENT_DN, PROF_SHARED_FFN,
        PROF_MOE_HITS, PROF_MOE_MISS, PROF_MOE_MERGE, PROF_LM_HEAD,
        PROF_MTP_PRE, PROF_MTP_EXP, PROF_MTP_HEAD, PROF_CAT_COUNT
    };
    double   prof_ms[5][PROF_CAT_COUNT]{}; /* index 1..4 = step_batch B, 0 = MTP */
    uint64_t prof_cnt[5]{};

    /* Mapped host/device buffers for batched router top-10 (B*10) & argmax (B). */
    uint16_t *top10_ids_h = nullptr;
    uint16_t *top10_ids_d = nullptr;
    float    *top10_w_h = nullptr;
    float    *top10_w_d = nullptr;
    uint32_t *argmax_idx_h = nullptr;
    uint32_t *argmax_idx_d = nullptr;
    float    *argmax_val_h = nullptr;
    float    *argmax_val_d = nullptr;
    float    last_logits_max = 0.0f;

    /* GPU top-logit compaction staging for fast lossless speculative sampling (T > 0). */
    nc5f_logit_cand *compact_cands_h = nullptr;
    nc5f_logit_cand *compact_cands_d = nullptr;
    uint32_t        *compact_count_h = nullptr;
    uint32_t        *compact_count_d = nullptr;
    float           *host_logits_fallback = nullptr;

    /* Optional BF16 [kMaxChunk, H] scratch for multimodal vision embedding overrides. */
    uint16_t *vision_chunk_embd_bf16 = nullptr;

    /* Multi-slot paged DSA KV pool + per-slot session state + host-RAM GDP parking + GPU GDP lanes. */
    bool                     gdp_host_park = false;
    uint32_t                 kv_pool_pages = 0u;
    uint32_t                 kv_pool_capacity = 0u;
    uint32_t                 num_kv_slots = 1u;
    uint32_t                 max_batch = 1u;
    uint32_t                 active_slot_id = 0u;
    uint32_t                 protect_min_tokens = 2048u;
    uint64_t                 slot_use_seq = 0u;
    uint64_t                 slot_evictions = 0u;
    bool                     last_err_kv_exhausted = false;
    nc5f_kv_pool             kv_pool{};
    std::vector<SessionSlot> slots;
    GdpLane                  gdp_lanes[kMaxBatch]{};
    uint32_t *prefill_tids_h = nullptr;
    uint32_t *prefill_tids_d = nullptr;
    uint32_t *prefill_tok_idx_h = nullptr;
    uint32_t *prefill_tok_idx_d = nullptr;
    uint32_t *prefill_dst_slot_h = nullptr;
    uint32_t *prefill_dst_slot_d = nullptr;
    float    *prefill_wt_h = nullptr;
    float    *prefill_wt_d = nullptr;

    /* Recurrent GDP state (40 layers) + optional 3 rollback snapshots + DSA KV cache (12 layers). */
    float    *gdp_conv_state[NC5F_GDP_LAYER_COUNT]{};
    float    *gdp_ssm_state[NC5F_GDP_LAYER_COUNT]{};
    float    *gdp_conv_snap[kMaxBatch - 1u][NC5F_GDP_LAYER_COUNT]{};
    float    *gdp_ssm_snap[kMaxBatch - 1u][NC5F_GDP_LAYER_COUNT]{};
    uint16_t *dsa_k_cache[NC5F_DSA_LAYER_COUNT]{};
    uint16_t *dsa_v_cache[NC5F_DSA_LAYER_COUNT]{};
    uint16_t *dsa_idx_k[NC5F_DSA_LAYER_COUNT]{};

    /* Batched activation scratch buffers (sized for B <= 4). */
    float    *streams_f32 = nullptr;      /* [B, 3, 5632] */
    uint16_t *x_bf16 = nullptr;           /* [B, 5632] */
    float    *h_final_f32 = nullptr;      /* [B, 5632] post-output_norm F32 for MTP */
    uint16_t *shortcut_bf16 = nullptr;    /* [B, 5632] */
    uint16_t *latent_in_bf16 = nullptr;   /* [B, 1536] */
    uint16_t *latent_norm_bf16 = nullptr; /* [B, 1536] */
    float    *latent_accum_f32 = nullptr; /* [B, 10, 1536] */
    uint16_t *exp_inter_bf16 = nullptr;   /* [B, 7168] */
    uint16_t *dense_inter_bf16 = nullptr; /* [B, 19456] */
    uint16_t *shared_out_bf16 = nullptr;  /* [B, 5632] */
    uint16_t *ffn_out_bf16 = nullptr;     /* [B, 5632] */
    uint16_t *attn_out_bf16 = nullptr;    /* [B, 5632] */
    float    *router_logits_f32 = nullptr;/* [B, 512] */
    float    *logits_f32 = nullptr;       /* [B, 262144] */

    /* GDP scratch (sized for B <= 4) */
    uint16_t *gdp_q = nullptr;            /* [B, 5120] */
    uint16_t *gdp_k = nullptr;            /* [B, 15360] */
    uint16_t *gdp_v = nullptr;            /* [B, 7680] */
    uint16_t *gdp_gate = nullptr;         /* [B, 2560] */
    uint16_t *gdp_alpha = nullptr;        /* [B, 40] */
    uint16_t *gdp_beta = nullptr;         /* [B, 120] */
    float    *gdp_conv_out = nullptr;     /* [28160] (reused per b) */
    uint16_t *gdp_out = nullptr;          /* [B, 2560] */

    /* DSA scratch (sized for B <= 4) */
    uint16_t *dsa_q = nullptr;            /* [B, 8192] */
    uint16_t *dsa_k = nullptr;            /* [B, 256] */
    uint16_t *dsa_v = nullptr;            /* [B, 256] */
    uint16_t *dsa_attn_val = nullptr;     /* [B, 8192] */
    uint16_t *dsa_q_ln = nullptr;         /* [B, 5632] */
    uint16_t *dsa_idx_q = nullptr;        /* [B, 1024] */
    uint16_t *dsa_idx_k_raw = nullptr;    /* [B, 128] */
    float    *dsa_idx_w = nullptr;        /* [kMaxChunk, H] */
    float    *dsa_idx_scores = nullptr;   /* [dsa_idx_score_batch, max_context] */
    uint32_t  dsa_idx_score_batch = 1u;
    int32_t  *dsa_topk_idx = nullptr;     /* [kMaxChunk, 2048] */
    float    *dsa_splitk_buf = nullptr;   /* [kMaxBatch * 8 * Q_HEADS * 258] */
    nc5f_dsa_trace_cb    dsa_trace_cb = nullptr;
    void                *dsa_trace_user = nullptr;
    std::vector<int32_t> dsa_trace_host;
};

static inline size_t gdp_blob_total_bytes(void)
{
    const size_t conv_bytes = 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float);
    const size_t ssm_bytes  = NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float);
    return static_cast<size_t>(NC5F_GDP_LAYER_COUNT) * (conv_bytes + ssm_bytes) +
           static_cast<size_t>(NC5F_HIDDEN_SIZE) * sizeof(float);
}

static void free_gdp_blob(const nc5f_worker *w, uint8_t *&blob)
{
    if (!blob) return;
    if (w->gdp_host_park) free(blob);
    else (void)hipFree(blob);
    blob = nullptr;
}

enum LaneLoadMode : uint8_t {
    LANE_LOAD_RESTORE = 0,
    LANE_LOAD_ZERO,
    LANE_LOAD_UNINIT,
};

static inline void sync_active_slot_meta(nc5f_worker *w)
{
    if (!w || w->slots.empty()) return;
    SessionSlot &sl = w->slots[w->active_slot_id];
    sl.seq_pos = w->seq_pos;
    sl.mtp_kv_pos = w->mtp.kv_pos;
}

static inline void bind_active_pointers_to_lane(nc5f_worker *w, uint32_t lane)
{
    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        w->gdp_conv_state[i] = w->gdp_lanes[lane].conv_state[i];
        w->gdp_ssm_state[i]  = w->gdp_lanes[lane].ssm_state[i];
    }
    if (w->mtp.loaded) {
        w->mtp.pending_h_f32 = w->gdp_lanes[lane].mtp_pending_h_f32;
    }
}

static bool save_gdp_lane_to_blob(nc5f_worker *w, uint32_t lane, uint8_t **blob_ptr, char *error, size_t error_size)
{
    const GdpLane &gl = w->gdp_lanes[lane];
    const size_t conv_bytes = 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float);
    const size_t ssm_bytes  = NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float);
    const size_t total = gdp_blob_total_bytes();
    if (!*blob_ptr) {
        if (w->gdp_host_park) {
            *blob_ptr = static_cast<uint8_t *>(malloc(total));
            if (!*blob_ptr) { set_err(error, error_size, "host GDP blob malloc failed"); return false; }
        } else {
            if (hipMalloc(blob_ptr, total) != hipSuccess) {
                set_err(error, error_size, "GPU GDP blob hipMalloc failed");
                return false;
            }
        }
    }
    const hipMemcpyKind kind = w->gdp_host_park ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice;
    size_t off = 0u;
    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        if (hipMemcpyAsync(*blob_ptr + off, gl.conv_state[i], conv_bytes, kind, w->stream) != hipSuccess) {
            set_err(error, error_size, "GDP conv save copy failed L%u", i);
            return false;
        }
        off += conv_bytes;
        if (hipMemcpyAsync(*blob_ptr + off, gl.ssm_state[i], ssm_bytes, kind, w->stream) != hipSuccess) {
            set_err(error, error_size, "GDP ssm save copy failed L%u", i);
            return false;
        }
        off += ssm_bytes;
    }
    if (w->mtp.loaded && gl.mtp_pending_h_f32) {
        if (hipMemcpyAsync(*blob_ptr + off, gl.mtp_pending_h_f32,
                           NC5F_HIDDEN_SIZE * sizeof(float), kind, w->stream) != hipSuccess) {
            set_err(error, error_size, "MTP pending_h save copy failed");
            return false;
        }
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "GDP save sync failed");
        return false;
    }
    return true;
}

static bool restore_blob_to_gdp_lane(nc5f_worker *w, uint32_t lane, const uint8_t *blob, char *error, size_t error_size)
{
    if (!blob) { set_err(error, error_size, "null GDP blob"); return false; }
    const GdpLane &gl = w->gdp_lanes[lane];
    const size_t conv_bytes = 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float);
    const size_t ssm_bytes  = NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float);
    const hipMemcpyKind kind = w->gdp_host_park ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;
    size_t off = 0u;
    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        if (hipMemcpyAsync(gl.conv_state[i], blob + off, conv_bytes, kind, w->stream) != hipSuccess) {
            set_err(error, error_size, "GDP conv restore copy failed L%u", i);
            return false;
        }
        off += conv_bytes;
        if (hipMemcpyAsync(gl.ssm_state[i], blob + off, ssm_bytes, kind, w->stream) != hipSuccess) {
            set_err(error, error_size, "GDP ssm restore copy failed L%u", i);
            return false;
        }
        off += ssm_bytes;
    }
    if (w->mtp.loaded && gl.mtp_pending_h_f32) {
        if (hipMemcpyAsync(gl.mtp_pending_h_f32, blob + off,
                           NC5F_HIDDEN_SIZE * sizeof(float), kind, w->stream) != hipSuccess) {
            set_err(error, error_size, "MTP pending_h restore copy failed");
            return false;
        }
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "GDP restore sync failed");
        return false;
    }
    return true;
}

static bool zero_gdp_lane(nc5f_worker *w, uint32_t lane, char *error, size_t error_size)
{
    const GdpLane &gl = w->gdp_lanes[lane];
    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        if (hipMemsetAsync(gl.conv_state[i], 0, 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float), w->stream) != hipSuccess ||
            hipMemsetAsync(gl.ssm_state[i], 0, NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float), w->stream) != hipSuccess) {
            set_err(error, error_size, "GDP state memset failed");
            return false;
        }
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "GDP zero sync failed");
        return false;
    }
    return true;
}

static bool save_gpu_gdp_to_blob(nc5f_worker *w, uint8_t **blob_ptr, char *error, size_t error_size)
{
    const int32_t lane = w->slots[w->active_slot_id].gdp_lane;
    if (lane < 0) { set_err(error, error_size, "active slot %u not bound to GDP lane", w->active_slot_id); return false; }
    return save_gdp_lane_to_blob(w, static_cast<uint32_t>(lane), blob_ptr, error, error_size);
}

static bool restore_blob_to_gpu_gdp(nc5f_worker *w, const uint8_t *blob, char *error, size_t error_size)
{
    const int32_t lane = w->slots[w->active_slot_id].gdp_lane;
    if (lane < 0) { set_err(error, error_size, "active slot %u not bound to GDP lane", w->active_slot_id); return false; }
    return restore_blob_to_gdp_lane(w, static_cast<uint32_t>(lane), blob, error, error_size);
}

static bool zero_gpu_gdp_state(nc5f_worker *w, char *error, size_t error_size)
{
    const int32_t lane = w->slots[w->active_slot_id].gdp_lane;
    if (lane < 0) { set_err(error, error_size, "active slot %u not bound to GDP lane", w->active_slot_id); return false; }
    return zero_gdp_lane(w, static_cast<uint32_t>(lane), error, error_size);
}

static bool park_gdp_lane(nc5f_worker *w, uint32_t lane, bool save_if_nonempty, char *error, size_t error_size)
{
    GdpLane &gl = w->gdp_lanes[lane];
    if (gl.bound_slot < 0) return true;
    const uint32_t sid = static_cast<uint32_t>(gl.bound_slot);
    SessionSlot &sl = w->slots[sid];
    if (sid == w->active_slot_id) sync_active_slot_meta(w);
    if (save_if_nonempty && sl.seq_pos > 0u) {
        if (!save_gdp_lane_to_blob(w, lane, &sl.live_gdp_blob, error, error_size)) return false;
        sl.gdp_blob_valid = true;
    } else if (!save_if_nonempty || sl.seq_pos == 0u) {
        sl.gdp_blob_valid = false;
    }
    sl.gdp_lane = -1;
    gl.bound_slot = -1;
    return true;
}

static bool ensure_slot_in_gdp_lane(nc5f_worker  *w,
                                    uint32_t      slot_id,
                                    uint32_t      pinned_lane_mask,
                                    LaneLoadMode  mode,
                                    uint32_t     *out_lane,
                                    char         *error,
                                    size_t        error_size)
{
    SessionSlot &sl = w->slots[slot_id];
    if (sl.gdp_lane >= 0) {
        const uint32_t lane = static_cast<uint32_t>(sl.gdp_lane);
        if (mode == LANE_LOAD_ZERO) {
            if (!zero_gdp_lane(w, lane, error, error_size)) return false;
        }
        *out_lane = lane;
        return true;
    }

    int32_t chosen = -1;
    /* 1. Prefer an unbound lane. */
    for (uint32_t l = 0u; l < w->max_batch; ++l) {
        if ((pinned_lane_mask & (1u << l)) != 0u) continue;
        if (w->gdp_lanes[l].bound_slot < 0) { chosen = static_cast<int32_t>(l); break; }
    }
    /* 2. Prefer a lane holding an EMPTY slot. */
    if (chosen < 0) {
        for (uint32_t l = 0u; l < w->max_batch; ++l) {
            if ((pinned_lane_mask & (1u << l)) != 0u) continue;
            const SessionSlot &occ = w->slots[static_cast<uint32_t>(w->gdp_lanes[l].bound_slot)];
            if (occ.state == NC5F_SLOT_EMPTY || occ.seq_pos == 0u) {
                chosen = static_cast<int32_t>(l);
                break;
            }
        }
    }
    /* 3. Prefer a lane holding a PARKED slot (oldest first). */
    if (chosen < 0) {
        for (uint32_t l = 0u; l < w->max_batch; ++l) {
            if ((pinned_lane_mask & (1u << l)) != 0u) continue;
            const SessionSlot &occ = w->slots[static_cast<uint32_t>(w->gdp_lanes[l].bound_slot)];
            if (occ.state != NC5F_SLOT_PARKED) continue;
            if (chosen < 0 ||
                occ.last_used_seq < w->slots[static_cast<uint32_t>(w->gdp_lanes[chosen].bound_slot)].last_used_seq) {
                chosen = static_cast<int32_t>(l);
            }
        }
    }
    /* 4. Otherwise pick the oldest non-pinned lane (e.g. paused prefill). */
    if (chosen < 0) {
        for (uint32_t l = 0u; l < w->max_batch; ++l) {
            if ((pinned_lane_mask & (1u << l)) != 0u) continue;
            const SessionSlot &occ = w->slots[static_cast<uint32_t>(w->gdp_lanes[l].bound_slot)];
            if (chosen < 0 ||
                occ.last_used_seq < w->slots[static_cast<uint32_t>(w->gdp_lanes[chosen].bound_slot)].last_used_seq) {
                chosen = static_cast<int32_t>(l);
            }
        }
    }
    if (chosen < 0) {
        set_err(error, error_size, "no unpinned GDP lane available (max_batch=%u, mask=0x%x)",
                w->max_batch, pinned_lane_mask);
        return false;
    }

    const uint32_t lane = static_cast<uint32_t>(chosen);
    if (!park_gdp_lane(w, lane, true, error, error_size)) return false;

    if (mode == LANE_LOAD_ZERO || (mode == LANE_LOAD_RESTORE && sl.seq_pos == 0u)) {
        if (!zero_gdp_lane(w, lane, error, error_size)) return false;
    } else if (mode == LANE_LOAD_RESTORE) {
        if (!sl.gdp_blob_valid || !sl.live_gdp_blob) {
            set_err(error, error_size, "slot %u has seq_pos=%u but missing parked GDP blob", slot_id, sl.seq_pos);
            return false;
        }
        if (!restore_blob_to_gdp_lane(w, lane, sl.live_gdp_blob, error, error_size)) return false;
    }

    w->gdp_lanes[lane].bound_slot = static_cast<int32_t>(slot_id);
    sl.gdp_lane = static_cast<int32_t>(lane);
    *out_lane = lane;
    return true;
}

static inline SessionSlot &active_slot(nc5f_worker *w) { return w->slots[w->active_slot_id]; }
static inline const SessionSlot &active_slot_c(const nc5f_worker *w) { return w->slots[w->active_slot_id]; }
static inline const int32_t *active_bt_d(const nc5f_worker *w) { return w->slots[w->active_slot_id].block_table_d; }

static void clear_session_slot_meta(nc5f_worker *w, uint32_t slot_id, bool free_blobs)
{
    SessionSlot &sl = w->slots[slot_id];
    nc5f_kv_pool_release_all(&w->kv_pool, sl.block_table_h.data(), &sl.pages_held);
    sl.seq_pos = 0u;
    sl.mtp_kv_pos = 0u;
    sl.live_has_vision = false;
    sl.live_vision_untracked = false;
    sl.live_tokens.clear();
    sl.registered_vision_spans.clear();
    sl.live_vision_spans.clear();
    sl.page_hashes.clear();
    sl.gdp_blob_valid = false;
    sl.prefix_snap_valid = false;
    sl.prefix_snap_tokens.clear();
    sl.prefix_snap_vision_spans.clear();
    if (sl.gdp_lane >= 0 && slot_id != w->active_slot_id) {
        w->gdp_lanes[sl.gdp_lane].bound_slot = -1;
        sl.gdp_lane = -1;
    }
    if (free_blobs) {
        free_gdp_blob(w, sl.live_gdp_blob);
        free_gdp_blob(w, sl.prefix_snap_blob);
    }
    if (sl.state != NC5F_SLOT_ACTIVE) sl.state = NC5F_SLOT_EMPTY;
}

static bool slot_has_straddling_vision_span(const SessionSlot &sl, uint32_t seq_pos)
{
    for (const auto &sp : sl.registered_vision_spans) {
        if (sp.n_tokens > 0u && sp.start_pos < seq_pos && sp.start_pos + sp.n_tokens > seq_pos) {
            return true;
        }
    }
    return false;
}

static bool vision_spans_match_prefix(const std::vector<nc5f_vision_span> &cand_spans,
                                      uint32_t                             cand_len,
                                      const nc5f_vision_span              *req_spans,
                                      size_t                               req_n)
{
    size_t matched = 0u;
    for (size_t i = 0u; i < req_n; ++i) {
        const uint32_t s_lo = req_spans[i].start_pos;
        const uint32_t s_hi = s_lo + req_spans[i].n_tokens;
        if (req_spans[i].n_tokens == 0u || s_lo >= cand_len) continue;
        if (s_hi > cand_len) return false; /* Request image straddles cached boundary */
        if (matched >= cand_spans.size()) return false;
        const nc5f_vision_span &cs = cand_spans[matched++];
        if (cs.start_pos != s_lo || cs.n_tokens != req_spans[i].n_tokens ||
            memcmp(cs.sha256, req_spans[i].sha256, 32u) != 0) {
            return false;
        }
    }
    return matched == cand_spans.size();
}

static void build_slot_infos_mm(const nc5f_worker      *w,
                                const uint32_t         *prompt_ids_opt,
                                size_t                  n_prompt,
                                const nc5f_vision_span *vision_spans_opt,
                                size_t                  n_vision_spans,
                                bool                    allow_prefix_reuse,
                                nc5f_slot_info         *out_infos,
                                bool                   *out_use_snap_opt)
{
    for (uint32_t i = 0u; i < w->num_kv_slots; ++i) {
        const SessionSlot &sl = w->slots[i];
        const uint32_t cur_seq = (i == w->active_slot_id) ? w->seq_pos : sl.seq_pos;
        const uint32_t cur_mtp = (i == w->active_slot_id) ? w->mtp.kv_pos : sl.mtp_kv_pos;
        nc5f_slot_info &inf = out_infos[i];
        memset(&inf, 0, sizeof inf);
        inf.slot_id = i;
        inf.state = sl.state;
        inf.last_used_seq = sl.last_used_seq;
        inf.seq_pos = cur_seq;
        /* Use exclusive page count for PARKED eviction planning so shared CoW pages are never double-counted. */
        inf.pages_held = (sl.state == NC5F_SLOT_PARKED)
            ? nc5f_kv_pool_exclusive_pages(&w->kv_pool, sl.block_table_h.data(), sl.pages_held)
            : sl.pages_held;
        inf.has_vision = sl.live_has_vision;
        if (out_use_snap_opt) out_use_snap_opt[i] = false;

        if (!allow_prefix_reuse || !prompt_ids_opt || n_prompt == 0u || sl.state != NC5F_SLOT_PARKED) {
            continue;
        }
        uint32_t live_len = 0u;
        if (!sl.live_vision_untracked && !slot_has_straddling_vision_span(sl, cur_seq) &&
            cur_seq > 0u && sl.live_tokens.size() == cur_seq &&
            (!w->mtp.loaded || cur_mtp == cur_seq) &&
            cur_seq < n_prompt &&
            memcmp(sl.live_tokens.data(), prompt_ids_opt, static_cast<size_t>(cur_seq) * sizeof(uint32_t)) == 0 &&
            vision_spans_match_prefix(sl.live_vision_spans, cur_seq, vision_spans_opt, n_vision_spans)) {
            live_len = cur_seq;
        }
        uint32_t snap_len = 0u;
        if (sl.prefix_snap_valid && sl.prefix_snap_blob != nullptr && !sl.prefix_snap_tokens.empty() &&
            sl.prefix_snap_tokens.size() < n_prompt &&
            memcmp(sl.prefix_snap_tokens.data(), prompt_ids_opt,
                   sl.prefix_snap_tokens.size() * sizeof(uint32_t)) == 0 &&
            vision_spans_match_prefix(sl.prefix_snap_vision_spans,
                                      static_cast<uint32_t>(sl.prefix_snap_tokens.size()),
                                      vision_spans_opt, n_vision_spans)) {
            snap_len = static_cast<uint32_t>(sl.prefix_snap_tokens.size());
        }
        if (live_len > 0u && live_len >= snap_len) {
            inf.match_len = live_len;
            if (out_use_snap_opt) out_use_snap_opt[i] = false;
        } else if (snap_len > 0u) {
            inf.match_len = snap_len;
            if (out_use_snap_opt) out_use_snap_opt[i] = true;
        }
    }
}

static void build_slot_infos(const nc5f_worker *w,
                             const uint32_t    *prompt_ids_opt,
                             size_t             n_prompt,
                             bool               allow_prefix_reuse,
                             nc5f_slot_info    *out_infos,
                             bool              *out_use_snap_opt)
{
    build_slot_infos_mm(w, prompt_ids_opt, n_prompt, nullptr, 0u,
                        allow_prefix_reuse, out_infos, out_use_snap_opt);
}

static bool copy_kv_page_d2d(nc5f_worker *w,
                             int32_t      src_phys,
                             int32_t      dst_phys,
                             uint32_t     n_rows,
                             char        *error,
                             size_t       error_size);

/*
 * Unified atomic physical-refcount dry-run for growth + CoW detach across B in [1..kMaxBatch] slots.
 * Simulates releasing PARKED victims over true physical refcounts (crediting shared pages when their
 * last owner is evicted and recalculating remaining CoW copies after each simulated eviction), commits
 * evictions ONLY once guaranteed satisfiable, allocates new pages, and detaches/unpublishes any shared
 * or radix-indexed pages in [start_pos[b]..end_pos[b]). Emits canonical "KV page pool exhausted" on
 * genuine capacity exhaustion with zero mutation to pool or slot state.
 */
static bool ensure_multislot_pages_and_writable_atomic(nc5f_worker    *w,
                                                       const uint32_t *slot_ids,
                                                       const uint32_t *start_pos,
                                                       const uint32_t *end_pos,
                                                       uint32_t        B,
                                                       uint64_t        extra_exclude_mask,
                                                       char           *error,
                                                       size_t          error_size)
{
    w->last_err_kv_exhausted = false;
    if (B == 0u || B > kMaxBatch) {
        set_err(error, error_size, "invalid atomic page reservation B=%u", B);
        return false;
    }

    uint32_t need_pages[kMaxBatch]{};
    uint32_t old_pages[kMaxBatch]{};
    uint32_t delta[kMaxBatch]{};
    uint32_t total_delta = 0u;
    uint64_t excl = extra_exclude_mask;

    const int32_t *cow_bts[kMaxBatch]{};
    uint32_t       cow_cur[kMaxBatch]{};
    uint32_t       cow_lp0[kMaxBatch]{};
    uint32_t       cow_lp1[kMaxBatch]{};
    uint32_t       n_cow_ranges = 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        if (end_pos[b] > w->max_context) {
            set_err(error, error_size, "need_tokens=%u exceeds max_context=%u",
                    end_pos[b], w->max_context);
            return false;
        }
        const uint32_t sid = slot_ids[b];
        const SessionSlot &sl = w->slots[sid];
        need_pages[b] = nc5f_kv_pages_for_tokens(end_pos[b]);
        old_pages[b] = sl.pages_held;
        delta[b] = (need_pages[b] > old_pages[b]) ? (need_pages[b] - old_pages[b]) : 0u;
        total_delta += delta[b];
        excl |= (UINT64_C(1) << sid);

        if (end_pos[b] > start_pos[b] && old_pages[b] > 0u) {
            const uint32_t lp0 = start_pos[b] >> NC5F_KV_PAGE_SHIFT;
            const uint32_t lp1 = (end_pos[b] - 1u) >> NC5F_KV_PAGE_SHIFT;
            if (lp0 < old_pages[b]) {
                cow_bts[n_cow_ranges] = sl.block_table_h.data();
                cow_cur[n_cow_ranges] = old_pages[b];
                cow_lp0[n_cow_ranges] = lp0;
                cow_lp1[n_cow_ranges] = (lp1 < old_pages[b]) ? lp1 : (old_pages[b] - 1u);
                n_cow_ranges++;
            }
        }
    }

    /* Fast path: zero new pages and zero shared CoW pages in planned write ranges -> no dry-run malloc! */
    bool any_shared_write = false;
    for (uint32_t r = 0u; r < n_cow_ranges && !any_shared_write; ++r) {
        for (uint32_t lp = cow_lp0[r]; lp <= cow_lp1[r]; ++lp) {
            const int32_t phys = cow_bts[r][lp];
            if (phys >= 0 && static_cast<uint32_t>(phys) < w->kv_pool.total_pages &&
                w->kv_pool.refcount[phys] > 1u) {
                any_shared_write = true;
                break;
            }
        }
    }

    /* Phase 1: Physical-refcount dry-run (zero mutation until total_delta + need_cow is satisfiable!). */
    uint32_t evict_list[NC5F_SCHED_MAX_SLOTS];
    uint32_t evict_count = 0u;
    if (total_delta > 0u || any_shared_write) {
        nc5f_kv_refsim sim{};
        if (!nc5f_kv_refsim_init(&sim, &w->kv_pool)) {
            set_err(error, error_size, "OOM initializing KV refsim");
            return false;
        }
        uint32_t need_cow = nc5f_kv_refsim_count_cow_needed(&sim, cow_bts, cow_cur, cow_lp0, cow_lp1, n_cow_ranges);
        if (sim.sim_free < total_delta + need_cow) {
            nc5f_slot_info infos[NC5F_SCHED_MAX_SLOTS];
            build_slot_infos(w, nullptr, 0u, false, infos, nullptr);
            while (sim.sim_free < total_delta + need_cow) {
                const int32_t vic = nc5f_slot_pick_victim(infos, w->num_kv_slots, w->slot_use_seq + 1u,
                                                          w->protect_min_tokens, excl);
                if (vic < 0) {
                    nc5f_kv_refsim_free(&sim);
                    w->last_err_kv_exhausted = true;
                    set_err(error, error_size,
                            "KV page pool exhausted (need %u new + %u cow, free=%u/%u)",
                            total_delta, need_cow, nc5f_kv_pool_free_pages(&w->kv_pool), w->kv_pool_pages);
                    return false;
                }
                const uint32_t uvid = static_cast<uint32_t>(vic);
                excl |= (UINT64_C(1) << uvid);
                infos[uvid].state = NC5F_SLOT_EMPTY;
                infos[uvid].pages_held = 0u;
                nc5f_kv_refsim_release_tail(&sim, w->slots[uvid].block_table_h.data(),
                                            w->slots[uvid].pages_held, 0u);
                need_cow = nc5f_kv_refsim_count_cow_needed(&sim, cow_bts, cow_cur, cow_lp0, cow_lp1, n_cow_ranges);
                evict_list[evict_count++] = uvid;
            }
        }
        nc5f_kv_refsim_free(&sim);
    }

    /* Phase 2: Commit planned PARKED victim evictions. */
    for (uint32_t i = 0u; i < evict_count; ++i) {
        const uint32_t vid = evict_list[i];
        if (vid == w->active_slot_id) {
            w->seq_pos = 0u;
            w->mtp.kv_pos = 0u;
            w->last_batch_B = 0u;
        }
        clear_session_slot_meta(w, vid, true);
        w->slot_evictions++;
    }

    /* Phase 3: Allocate new physical pages and sync H2D block tables (rolling back on error). */
    for (uint32_t b = 0u; b < B; ++b) {
        if (delta[b] == 0u) continue;
        SessionSlot &sl = w->slots[slot_ids[b]];
        if (!nc5f_kv_pool_ensure_pages(&w->kv_pool, sl.block_table_h.data(), w->kv_pool_pages,
                                       &sl.pages_held, need_pages[b])) {
            for (uint32_t k = 0u; k <= b; ++k) {
                SessionSlot &rk = w->slots[slot_ids[k]];
                nc5f_kv_pool_truncate_pages(&w->kv_pool, rk.block_table_h.data(),
                                            &rk.pages_held, old_pages[k]);
            }
            set_err(error, error_size, "kv_pool_ensure_pages failed (need=%u)", need_pages[b]);
            return false;
        }
        if (hipMemcpyAsync(sl.block_table_d + old_pages[b], sl.block_table_h.data() + old_pages[b],
                           static_cast<size_t>(delta[b]) * sizeof(int32_t),
                           hipMemcpyHostToDevice, w->stream) != hipSuccess) {
            for (uint32_t k = 0u; k <= b; ++k) {
                SessionSlot &rk = w->slots[slot_ids[k]];
                nc5f_kv_pool_truncate_pages(&w->kv_pool, rk.block_table_h.data(),
                                            &rk.pages_held, old_pages[k]);
            }
            set_err(error, error_size, "block_table H2D sync failed");
            return false;
        }
    }

    /* Phase 4: Detach any remaining shared CoW pages & unpublish radix-indexed pages before writing. */
    for (uint32_t b = 0u; b < B; ++b) {
        if (end_pos[b] <= start_pos[b]) continue;
        SessionSlot &sl = w->slots[slot_ids[b]];
        const uint32_t lp0 = start_pos[b] >> NC5F_KV_PAGE_SHIFT;
        const uint32_t lp1 = (end_pos[b] - 1u) >> NC5F_KV_PAGE_SHIFT;
        for (uint32_t lp = lp0; lp <= lp1; ++lp) {
            const int32_t phys = sl.block_table_h[lp];
            if (phys < 0 || static_cast<uint32_t>(phys) >= w->kv_pool.total_pages) {
                set_err(error, error_size, "invalid block_table[%u]=%d", lp, phys);
                return false;
            }
            if (w->kv_pool.refcount[phys] > 1u || w->kv_pool.has_hash[phys]) {
                int32_t src_p = -1, dst_p = -1;
                if (!nc5f_kv_pool_cow_detach_page(&w->kv_pool, sl.block_table_h.data(), sl.pages_held,
                                                  lp, &src_p, &dst_p)) {
                    w->last_err_kv_exhausted = true;
                    set_err(error, error_size, "KV page pool exhausted during CoW detach lp=%u", lp);
                    return false;
                }
                if (src_p != dst_p) {
                    const uint32_t keep_rows = (lp == lp0) ? (start_pos[b] & NC5F_KV_PAGE_MASK) : 0u;
                    if (keep_rows > 0u) {
                        if (!copy_kv_page_d2d(w, src_p, dst_p, keep_rows, error, error_size)) {
                            return false;
                        }
                    }
                    if (hipMemcpyAsync(sl.block_table_d + lp, sl.block_table_h.data() + lp,
                                       sizeof(int32_t), hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                        set_err(error, error_size, "CoW block_table H2D sync failed lp=%u", lp);
                        return false;
                    }
                }
                if (sl.page_hashes.size() > lp) sl.page_hashes.resize(lp);
            }
        }
    }
    return true;
}

static bool ensure_active_slot_writable(nc5f_worker *w,
                                        uint32_t     start_pos,
                                        uint32_t     end_pos,
                                        char        *error,
                                        size_t       error_size)
{
    const uint32_t sid = w->active_slot_id;
    return ensure_multislot_pages_and_writable_atomic(w, &sid, &start_pos, &end_pos, 1u, 0u,
                                                      error, error_size);
}

extern "C" bool nc5f_worker_slot_can_grow_tokens(const nc5f_worker *w,
                                                 uint32_t           slot_id,
                                                 uint32_t           extra_tokens)
{
    if (!w || slot_id >= w->num_kv_slots || extra_tokens == 0u) return false;
    const SessionSlot &sl = w->slots[slot_id];
    if (sl.state == NC5F_SLOT_EMPTY) return false;
    const uint32_t start_pos = (slot_id == w->active_slot_id) ? w->seq_pos : sl.seq_pos;
    if (extra_tokens > w->max_context || start_pos > w->max_context - extra_tokens) return false;
    const uint32_t end_pos = start_pos + extra_tokens;
    const uint32_t need_pages = nc5f_kv_pages_for_tokens(end_pos);
    const uint32_t old_pages = sl.pages_held;
    const uint32_t delta = (need_pages > old_pages) ? (need_pages - old_pages) : 0u;

    const int32_t *cow_bts[1]{};
    uint32_t       cow_cur[1]{};
    uint32_t       cow_lp0[1]{};
    uint32_t       cow_lp1[1]{};
    uint32_t       n_cow_ranges = 0u;
    bool           any_shared_write = false;
    if (old_pages > 0u) {
        const uint32_t lp0 = start_pos >> NC5F_KV_PAGE_SHIFT;
        const uint32_t lp1 = (end_pos - 1u) >> NC5F_KV_PAGE_SHIFT;
        if (lp0 < old_pages) {
            cow_bts[0] = sl.block_table_h.data();
            cow_cur[0] = old_pages;
            cow_lp0[0] = lp0;
            cow_lp1[0] = (lp1 < old_pages) ? lp1 : (old_pages - 1u);
            n_cow_ranges = 1u;
            for (uint32_t lp = cow_lp0[0]; lp <= cow_lp1[0]; ++lp) {
                const int32_t phys = cow_bts[0][lp];
                if (phys >= 0 && static_cast<uint32_t>(phys) < w->kv_pool.total_pages &&
                    w->kv_pool.refcount[phys] > 1u) {
                    any_shared_write = true;
                    break;
                }
            }
        }
    }
    if (delta == 0u && !any_shared_write) return true;

    nc5f_kv_refsim sim{};
    if (!nc5f_kv_refsim_init(&sim, &w->kv_pool)) return false;
    uint32_t need_cow = nc5f_kv_refsim_count_cow_needed(&sim, cow_bts, cow_cur, cow_lp0, cow_lp1, n_cow_ranges);
    if (sim.sim_free < delta + need_cow) {
        uint64_t excl = (UINT64_C(1) << slot_id);
        nc5f_slot_info infos[NC5F_SCHED_MAX_SLOTS];
        build_slot_infos(w, nullptr, 0u, false, infos, nullptr);
        while (sim.sim_free < delta + need_cow) {
            const int32_t vic = nc5f_slot_pick_victim(infos, w->num_kv_slots, w->slot_use_seq + 1u,
                                                      w->protect_min_tokens, excl);
            if (vic < 0) {
                nc5f_kv_refsim_free(&sim);
                return false;
            }
            const uint32_t uvid = static_cast<uint32_t>(vic);
            excl |= (UINT64_C(1) << uvid);
            infos[uvid].state = NC5F_SLOT_EMPTY;
            infos[uvid].pages_held = 0u;
            nc5f_kv_refsim_release_tail(&sim, w->slots[uvid].block_table_h.data(),
                                        w->slots[uvid].pages_held, 0u);
            need_cow = nc5f_kv_refsim_count_cow_needed(&sim, cow_bts, cow_cur, cow_lp0, cow_lp1, n_cow_ranges);
        }
    }
    nc5f_kv_refsim_free(&sim);
    return true;
}

extern "C" bool nc5f_worker_last_error_kv_exhausted(const nc5f_worker *w)
{
    return w ? w->last_err_kv_exhausted : false;
}

static void truncate_active_slot_pages(nc5f_worker *w, uint32_t keep_tokens)
{
    SessionSlot &sl = active_slot(w);
    nc5f_kv_pool_truncate_pages(&w->kv_pool, sl.block_table_h.data(), &sl.pages_held,
                                nc5f_kv_pages_for_tokens(keep_tokens));
    const uint32_t full_pages = keep_tokens >> NC5F_KV_PAGE_SHIFT;
    if (sl.page_hashes.size() > full_pages) sl.page_hashes.resize(full_pages);
}

static bool copy_kv_page_d2d(nc5f_worker *w,
                             int32_t      src_phys,
                             int32_t      dst_phys,
                             uint32_t     n_rows,
                             char        *error,
                             size_t       error_size)
{
    if (n_rows == 0u || src_phys == dst_phys) return true;
    const uint64_t p_src = static_cast<uint64_t>(src_phys) << NC5F_KV_PAGE_SHIFT;
    const uint64_t p_dst = static_cast<uint64_t>(dst_phys) << NC5F_KV_PAGE_SHIFT;
    const size_t kv_bytes  = static_cast<size_t>(n_rows) * NC5F_DSA_HEAD_DIM * sizeof(uint16_t);
    const size_t idx_bytes = static_cast<size_t>(n_rows) * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t);
    for (uint32_t di = 0u; di < NC5F_DSA_LAYER_COUNT; ++di) {
        if (hipMemcpyAsync(w->dsa_k_cache[di] + p_dst * NC5F_DSA_HEAD_DIM,
                           w->dsa_k_cache[di] + p_src * NC5F_DSA_HEAD_DIM,
                           kv_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
            hipMemcpyAsync(w->dsa_v_cache[di] + p_dst * NC5F_DSA_HEAD_DIM,
                           w->dsa_v_cache[di] + p_src * NC5F_DSA_HEAD_DIM,
                           kv_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
            hipMemcpyAsync(w->dsa_idx_k[di] + p_dst * NC5F_DSA_INDEXER_HEAD_DIM,
                           w->dsa_idx_k[di] + p_src * NC5F_DSA_INDEXER_HEAD_DIM,
                           idx_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
            set_err(error, error_size, "CoW KV page D2D copy failed DSA L%u", di);
            return false;
        }
    }
    if (w->mtp.loaded) {
        if (hipMemcpyAsync(w->mtp.k_cache + p_dst * NC5F_DSA_HEAD_DIM,
                           w->mtp.k_cache + p_src * NC5F_DSA_HEAD_DIM,
                           kv_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
            hipMemcpyAsync(w->mtp.v_cache + p_dst * NC5F_DSA_HEAD_DIM,
                           w->mtp.v_cache + p_src * NC5F_DSA_HEAD_DIM,
                           kv_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
            hipMemcpyAsync(w->mtp.idx_k + p_dst * NC5F_DSA_INDEXER_HEAD_DIM,
                           w->mtp.idx_k + p_src * NC5F_DSA_INDEXER_HEAD_DIM,
                           idx_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
            set_err(error, error_size, "CoW KV page D2D copy failed MTP");
            return false;
        }
    }
    return true;
}

static void sync_slot_live_vision_spans(SessionSlot &sl, uint32_t seq_pos)
{
    sl.live_vision_spans.clear();
    for (const auto &sp : sl.registered_vision_spans) {
        if (sp.n_tokens > 0u && sp.start_pos + sp.n_tokens <= seq_pos) {
            sl.live_vision_spans.push_back(sp);
        }
    }
}

static bool publish_completed_radix_pages(nc5f_worker *w,
                                          uint32_t     slot_id,
                                          char        *error,
                                          size_t       error_size)
{
    SessionSlot &sl = w->slots[slot_id];
    if (sl.live_vision_untracked || sl.live_tokens.size() != sl.seq_pos) return true;
    if (w->mtp.loaded && sl.mtp_kv_pos != sl.seq_pos) return true;
    const uint32_t full_pages = sl.seq_pos >> NC5F_KV_PAGE_SHIFT;
    if (full_pages <= sl.page_hashes.size()) return true;

    sync_slot_live_vision_spans(sl, sl.seq_pos);
    /* Hash with registered_vision_spans (not only completed live_vision_spans!) so any
     * full 256-token page overlapping an in-progress image ALWAYS encodes its image SHA-256! */
    const nc5f_vision_span *hash_spans = !sl.registered_vision_spans.empty()
        ? sl.registered_vision_spans.data()
        : (sl.live_vision_spans.empty() ? nullptr : sl.live_vision_spans.data());
    const size_t hash_span_count = !sl.registered_vision_spans.empty()
        ? sl.registered_vision_spans.size()
        : sl.live_vision_spans.size();

    for (uint32_t lp = static_cast<uint32_t>(sl.page_hashes.size()); lp < full_pages; ++lp) {
        if (lp >= sl.pages_held) break;
        nc5f_kv_page_hash h{};
        const nc5f_kv_page_hash *parent = (lp > 0u) ? &sl.page_hashes[lp - 1u] : nullptr;
        nc5f_kv_page_compute_hash(parent,
                                  sl.live_tokens.data() + (static_cast<size_t>(lp) << NC5F_KV_PAGE_SHIFT),
                                  lp,
                                  hash_spans,
                                  hash_span_count,
                                  &h);
        bool deduped = false;
        if (!nc5f_kv_pool_radix_publish_or_dedup(&w->kv_pool, sl.block_table_h.data(),
                                                 sl.pages_held, lp, &h, &deduped)) {
            set_err(error, error_size, "radix publish failed slot=%u lp=%u", slot_id, lp);
            return false;
        }
        sl.page_hashes.push_back(h);
        if (deduped) {
            if (hipMemcpyAsync(sl.block_table_d + lp, sl.block_table_h.data() + lp,
                               sizeof(int32_t), hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                set_err(error, error_size, "radix dedup block_table H2D sync failed lp=%u", lp);
                return false;
            }
        }
    }
    return true;
}

/*
 * Exact physical-refcount admission dry-run over live `w->kv_pool` and `nc5f_slot_pick_victim()`.
 * Guarantees progress whenever reclaimable physical pages >= required pages, even when parked slots
 * share CoW pages with each other or with active slots.
 */
static void plan_admission_refsim(const nc5f_worker    *w,
                                  const nc5f_slot_info *infos,
                                  uint32_t              need_total_pages,
                                  bool                  allow_prefix_hit,
                                  nc5f_slot_plan       *out_plan,
                                  uint32_t             *out_net_pages_opt = nullptr)
{
    memset(out_plan, 0, sizeof *out_plan);
    out_plan->status = NC5F_SELECT_DEFER_SLOTS;
    if (out_net_pages_opt) *out_net_pages_opt = need_total_pages;
    const uint32_t n_slots = w->num_kv_slots;
    if (n_slots == 0u) return;

    int32_t best_match = -1;
    if (allow_prefix_hit) {
        for (uint32_t i = 0u; i < n_slots; ++i) {
            if (infos[i].state != NC5F_SLOT_PARKED || infos[i].match_len == 0u) continue;
            if (best_match < 0 ||
                infos[i].match_len > infos[best_match].match_len ||
                (infos[i].match_len == infos[best_match].match_len &&
                 infos[i].last_used_seq > infos[best_match].last_used_seq)) {
                best_match = static_cast<int32_t>(i);
            }
        }
    }

    int32_t chosen = -1;
    bool is_hit = false;
    bool reset_chosen = false;
    uint32_t reused_len = 0u;
    uint32_t kept_pages = 0u;

    if (best_match >= 0) {
        chosen = best_match;
        is_hit = true;
        reused_len = infos[chosen].match_len;
        kept_pages = nc5f_kv_pages_for_tokens(reused_len);
    } else {
        for (uint32_t i = 0u; i < n_slots; ++i) {
            if (infos[i].state == NC5F_SLOT_EMPTY) {
                chosen = static_cast<int32_t>(i);
                break;
            }
        }
        if (chosen < 0) {
            chosen = nc5f_slot_pick_victim(infos, n_slots, w->slot_use_seq + 1u,
                                           w->protect_min_tokens, 0u);
            if (chosen < 0) {
                out_plan->status = NC5F_SELECT_DEFER_SLOTS;
                return;
            }
            reset_chosen = true;
        }
    }

    nc5f_kv_refsim sim{};
    if (!nc5f_kv_refsim_init(&sim, &w->kv_pool)) {
        out_plan->status = NC5F_SELECT_DEFER_PAGES;
        return;
    }

    if (is_hit) {
        const SessionSlot &csl = w->slots[static_cast<uint32_t>(chosen)];
        if (csl.pages_held > kept_pages) {
            nc5f_kv_refsim_release_tail(&sim, csl.block_table_h.data(), csl.pages_held, kept_pages);
        }
    } else if (reset_chosen) {
        const SessionSlot &csl = w->slots[static_cast<uint32_t>(chosen)];
        nc5f_kv_refsim_release_tail(&sim, csl.block_table_h.data(), csl.pages_held, 0u);
    }

    const uint32_t extra_new = (need_total_pages > kept_pages) ? (need_total_pages - kept_pages) : 0u;
    const bool has_boundary_cow = is_hit && ((reused_len & NC5F_KV_PAGE_MASK) != 0u) && (kept_pages > 0u);
    const int32_t *cb_bt = has_boundary_cow ? w->slots[static_cast<uint32_t>(chosen)].block_table_h.data() : nullptr;
    const uint32_t cb_cur = kept_pages;
    const uint32_t cb_lp = has_boundary_cow ? (reused_len >> NC5F_KV_PAGE_SHIFT) : 0u;

    auto calc_cow = [&]() -> uint32_t {
        if (!has_boundary_cow) return 0u;
        return nc5f_kv_refsim_count_cow_needed(&sim, &cb_bt, &cb_cur, &cb_lp, &cb_lp, 1u);
    };

    uint32_t need_cow = calc_cow();
    uint64_t exclude_mask = UINT64_C(1) << static_cast<uint32_t>(chosen);
    uint32_t evict_n = 0u;

    while (sim.sim_free < extra_new + need_cow) {
        const int32_t vic = nc5f_slot_pick_victim(infos, n_slots, w->slot_use_seq + 1u,
                                                  w->protect_min_tokens, exclude_mask);
        if (vic < 0) {
            nc5f_kv_refsim_free(&sim);
            out_plan->status = NC5F_SELECT_DEFER_PAGES;
            return;
        }
        const uint32_t uvid = static_cast<uint32_t>(vic);
        exclude_mask |= (UINT64_C(1) << uvid);
        out_plan->evict_slots[evict_n++] = uvid;
        nc5f_kv_refsim_release_tail(&sim, w->slots[uvid].block_table_h.data(),
                                    w->slots[uvid].pages_held, 0u);
        need_cow = calc_cow();
    }

    nc5f_kv_refsim_free(&sim);
    out_plan->status = NC5F_SELECT_OK;
    out_plan->chosen_slot = static_cast<uint32_t>(chosen);
    out_plan->is_prefix_hit = is_hit;
    out_plan->reset_chosen = reset_chosen;
    out_plan->reused_len = reused_len;
    out_plan->evict_count = evict_n;
    if (out_net_pages_opt) *out_net_pages_opt = extra_new + need_cow;
}

/* Shared read-only admission planner used by BOTH nc5f_worker_estimate_admission_mm()
 * and nc5f_worker_acquire_slot_for_prompt_mm() so scheduler feasibility matches worker
 * admission identically (active-slot CoW fork, parked prefix reuse, vision span identity,
 * and partial-page CoW copies). */
static void compute_admission_plan_mm(const nc5f_worker      *w,
                                      const uint32_t         *prompt_ids,
                                      size_t                  n_prompt,
                                      const nc5f_vision_span *vision_spans_opt,
                                      size_t                  n_vision_spans,
                                      bool                    allow_prefix_reuse,
                                      nc5f_slot_info         *infos_out,
                                      bool                   *use_snap_out,
                                      int32_t                *out_active_fork_src,
                                      uint32_t               *out_active_fork_len,
                                      nc5f_slot_plan         *out_plan,
                                      uint32_t               *out_net_pages)
{
    *out_active_fork_src = -1;
    *out_active_fork_len = 0u;
    const uint32_t need_pages = nc5f_kv_pages_for_tokens(static_cast<uint32_t>(n_prompt));
    *out_net_pages = need_pages;

    build_slot_infos_mm(w, prompt_ids, n_prompt, vision_spans_opt, n_vision_spans,
                        allow_prefix_reuse, infos_out, use_snap_out);

    uint32_t best_parked_match = 0u;
    for (uint32_t i = 0u; i < w->num_kv_slots; ++i) {
        if (infos_out[i].state == NC5F_SLOT_PARKED && infos_out[i].match_len > best_parked_match) {
            best_parked_match = infos_out[i].match_len;
        }
    }

    int32_t active_fork_src = -1;
    uint32_t active_fork_len = 0u;
    if (allow_prefix_reuse) {
        for (uint32_t i = 0u; i < w->num_kv_slots; ++i) {
            const SessionSlot &sl = w->slots[i];
            if (sl.state != NC5F_SLOT_ACTIVE) continue;
            if (!sl.prefix_snap_valid || sl.prefix_snap_blob == nullptr || sl.prefix_snap_tokens.empty()) continue;
            const uint32_t slen = static_cast<uint32_t>(sl.prefix_snap_tokens.size());
            if (slen <= best_parked_match || slen <= active_fork_len || slen >= n_prompt) continue;
            const uint32_t cur_seq = (i == w->active_slot_id) ? w->seq_pos : sl.seq_pos;
            const uint32_t cur_mtp = (i == w->active_slot_id) ? w->mtp.kv_pos : sl.mtp_kv_pos;
            if (cur_seq < slen || (w->mtp.loaded && cur_mtp < slen)) continue;
            if (sl.pages_held < nc5f_kv_pages_for_tokens(slen)) continue;
            if (memcmp(sl.prefix_snap_tokens.data(), prompt_ids, static_cast<size_t>(slen) * sizeof(uint32_t)) == 0 &&
                vision_spans_match_prefix(sl.prefix_snap_vision_spans, slen, vision_spans_opt, n_vision_spans)) {
                active_fork_src = static_cast<int32_t>(i);
                active_fork_len = slen;
            }
        }
    }

    if (active_fork_src >= 0) {
        const uint32_t shared_full = active_fork_len >> NC5F_KV_PAGE_SHIFT;
        const uint32_t fork_need_new = (need_pages > shared_full) ? (need_pages - shared_full) : 0u;
        nc5f_slot_plan fplan{};
        uint32_t fnet = fork_need_new;
        plan_admission_refsim(w, infos_out, fork_need_new, false, &fplan, &fnet);
        if (fplan.status == NC5F_SELECT_OK) {
            *out_active_fork_src = active_fork_src;
            *out_active_fork_len = active_fork_len;
            *out_plan = fplan;
            *out_net_pages = fnet;
            return;
        }
    }

    uint32_t pnet = need_pages;
    plan_admission_refsim(w, infos_out, need_pages, true, out_plan, &pnet);
    *out_net_pages = (out_plan->status == NC5F_SELECT_OK) ? pnet : need_pages;
}

extern "C" uint64_t nc5f_worker_vm_swap_kib(void) { return read_proc_status_kib("VmSwap:"); }
extern "C" uint64_t nc5f_worker_vm_rss_kib(void)  { return read_proc_status_kib("VmRSS:"); }
extern "C" bool     nc5f_worker_has_mtp(const nc5f_worker *w) { return w && w->mtp.loaded; }

extern "C" void nc5f_worker_destroy(nc5f_worker *w)
{
    if (!w) return;
    if (w->stream) (void)hipStreamSynchronize(w->stream);
    k3_io_uring_destroy(w->ring);
    k3_rocm_blas_context_destroy(w->blas);
    ergo_expert_cache_destroy(w->cache);
    nc5f_mzg2_store_destroy(w->mzg2);
    nc5f_gguf_close(&w->gguf);

    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        if (w->stage_ev[s]) (void)hipEventDestroy(w->stage_ev[s]);
        if (w->stage_host[s]) (void)hipHostFree(w->stage_host[s]);
    }
    if (w->pf_prof_enabled && w->pf_prof_chunks > 0u) {
        printf("\n=== NC5F_PREFILL_PROFILE (%llu chunks, %llu tok, %.2f t/s) ===\n"
               "  total=%.1fms router_sync=%.1fms plan_cpu=%.1fms io_wait=%.1fms ev_wait=%.1fms end_sync=%.1fms\n"
               "  hits=%llu misses=%llu (admits=%llu scratch=%llu)\n",
               (unsigned long long)w->pf_prof_chunks, (unsigned long long)w->pf_prof_tokens,
               w->pf_prof_total_ms > 0.0 ? (1000.0 * (double)w->pf_prof_tokens / w->pf_prof_total_ms) : 0.0,
               w->pf_prof_total_ms, w->pf_prof_router_sync_ms, w->pf_prof_plan_cpu_ms,
               w->pf_prof_io_wait_ms, w->pf_prof_ev_wait_ms, w->pf_prof_end_sync_ms,
               (unsigned long long)w->pf_prof_hits, (unsigned long long)w->pf_prof_misses,
               (unsigned long long)w->pf_prof_admits,
               (unsigned long long)(w->pf_prof_misses - w->pf_prof_admits));
        if (w->pf_prof_detail) {
            static const char *const kPfNames[nc5f_worker::PF_CAT_COUNT] = {
                "embed", "router", "latent_dn", "gdp_gemm", "gdp_ssm",
                "dsa_gemm", "dsa_core", "dense_ffn", "shared_ffn",
                "mzg2_dec", "moe_multi", "moe_wmma", "moe_merge", "mtp_kv"
            };
            double gsum = 0.0;
            printf("  GPU breakdown (sync per phase, multi_exp=%llu wmma_exp=%llu):\n   ",
                   (unsigned long long)w->pf_multi_experts, (unsigned long long)w->pf_wmma_experts);
            for (int c = 0; c < nc5f_worker::PF_CAT_COUNT; ++c) {
                gsum += w->pf_cat_ms[c];
                printf(" %s=%.1f", kPfNames[c], w->pf_cat_ms[c]);
            }
            printf(" | gpu_sum=%.1fms\n", gsum);
        }
        fflush(stdout);
    }
    if (w->prof_enabled) {
        static const char *const kProfNames[nc5f_worker::PROF_CAT_COUNT] = {
            "embed", "attn_gdp", "attn_dsa", "dense_ffn",
            "router", "latent_dn", "shared_ffn",
            "moe_hits", "moe_miss", "moe_merge", "lm_head",
            "mtp_pre", "mtp_exp", "mtp_head"
        };
        printf("\n=== NC5F_PROFILE GPU BREAKDOWN (ms/step) ===\n");
        for (uint32_t b = 1u; b <= 4u; ++b) {
            if (w->prof_cnt[b] == 0u) continue;
            double sum = 0.0;
            printf("  B=%u (%llu steps):", b, (unsigned long long)w->prof_cnt[b]);
            for (uint32_t c = 0u; c <= nc5f_worker::PROF_LM_HEAD; ++c) {
                const double avg = w->prof_ms[b][c] / static_cast<double>(w->prof_cnt[b]);
                sum += avg;
                printf(" %s=%.2f", kProfNames[c], avg);
            }
            printf(" | gpu_sum=%.2f ms\n", sum);
        }
        if (w->prof_cnt[0] > 0u) {
            const double n = static_cast<double>(w->prof_cnt[0]);
            const double a = w->prof_ms[0][nc5f_worker::PROF_MTP_PRE] / n;
            const double e = w->prof_ms[0][nc5f_worker::PROF_MTP_EXP] / n;
            const double h = w->prof_ms[0][nc5f_worker::PROF_MTP_HEAD] / n;
            printf("  MTP (%llu drafts): pre=%.2f exp=%.2f head=%.2f | gpu_sum=%.2f ms\n",
                   (unsigned long long)w->prof_cnt[0], a, e, h, a + e + h);
        }
        fflush(stdout);
    }
    if (w->mzg2_err_h) (void)hipHostFree(w->mzg2_err_h);
    if (w->top10_ids_h) (void)hipHostFree(w->top10_ids_h);
    if (w->top10_w_h) (void)hipHostFree(w->top10_w_h);
    if (w->argmax_idx_h) (void)hipHostFree(w->argmax_idx_h);
    if (w->argmax_val_h) (void)hipHostFree(w->argmax_val_h);
    if (w->compact_cands_h) (void)hipHostFree(w->compact_cands_h);
    if (w->compact_count_h) (void)hipHostFree(w->compact_count_h);
    free(w->host_logits_fallback);
    if (w->vision_chunk_embd_bf16) (void)hipFree(w->vision_chunk_embd_bf16);
    for (auto &sl : w->slots) {
        free_gdp_blob(w, sl.live_gdp_blob);
        free_gdp_blob(w, sl.prefix_snap_blob);
        if (sl.block_table_d) { (void)hipFree(sl.block_table_d); sl.block_table_d = nullptr; }
    }
    w->slots.clear();
    nc5f_kv_pool_free(&w->kv_pool);
    if (w->prefill_tids_h) (void)hipHostFree(w->prefill_tids_h);
    if (w->prefill_tok_idx_h) (void)hipHostFree(w->prefill_tok_idx_h);
    if (w->prefill_dst_slot_h) (void)hipHostFree(w->prefill_dst_slot_h);
    if (w->prefill_wt_h) (void)hipHostFree(w->prefill_wt_h);

    if (w->expert_pool) (void)hipFree(w->expert_pool);
    if (w->token_embd_bf16) (void)hipFree(w->token_embd_bf16);
    if (w->disk_embd_h) (void)hipHostFree(w->disk_embd_h);
    if (w->output_norm_f32) (void)hipFree(w->output_norm_f32);
    if (w->hc_head_read_f32) (void)hipFree(w->hc_head_read_f32);
    free_static_mat(w->output_head);
    if (w->mtp_head_q4_pk) (void)hipFree(w->mtp_head_q4_pk);
    if (w->mtp_head_q4_sc) (void)hipFree(w->mtp_head_q4_sc);
    if (w->gdp_lanes[0].mtp_pending_h_f32) w->mtp.pending_h_f32 = nullptr; /* owned by gdp_lanes */
    free_mtp_layer(w->mtp);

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

    for (uint32_t lane = 0u; lane < kMaxBatch; ++lane) {
        for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
            if (w->gdp_lanes[lane].conv_state[i]) (void)hipFree(w->gdp_lanes[lane].conv_state[i]);
            if (w->gdp_lanes[lane].ssm_state[i]) (void)hipFree(w->gdp_lanes[lane].ssm_state[i]);
        }
        if (w->gdp_lanes[lane].mtp_pending_h_f32) (void)hipFree(w->gdp_lanes[lane].mtp_pending_h_f32);
    }
    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        for (uint32_t s = 0u; s < kMaxBatch - 1u; ++s) {
            if (w->gdp_conv_snap[s][i]) (void)hipFree(w->gdp_conv_snap[s][i]);
            if (w->gdp_ssm_snap[s][i]) (void)hipFree(w->gdp_ssm_snap[s][i]);
        }
    }
    for (uint32_t i = 0u; i < NC5F_DSA_LAYER_COUNT; ++i) {
        if (w->dsa_k_cache[i]) (void)hipFree(w->dsa_k_cache[i]);
        if (w->dsa_v_cache[i]) (void)hipFree(w->dsa_v_cache[i]);
        if (w->dsa_idx_k[i]) (void)hipFree(w->dsa_idx_k[i]);
    }

    (void)hipFree(w->streams_f32);
    (void)hipFree(w->x_bf16);
    (void)hipFree(w->h_final_f32);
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
    (void)hipFree(w->dsa_splitk_buf);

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
    w->disk_embed = cfg->disk_embed;
    w->shortcut_prefetch = cfg->shortcut_prefetch;
    w->force_raw_gguf = cfg->force_raw_gguf;
    w->max_context = cfg->max_context;
    w->kv_pool_pages = nc5f_kv_pages_for_tokens(w->max_context);
    w->kv_pool_capacity = w->kv_pool_pages * NC5F_KV_PAGE_SIZE;
    w->num_kv_slots = (cfg->kv_slots == 0u) ? 1u : cfg->kv_slots;
    if (w->num_kv_slots > NC5F_SCHED_MAX_SLOTS) w->num_kv_slots = NC5F_SCHED_MAX_SLOTS;
    w->max_batch = (cfg->max_batch == 0u) ? 1u : cfg->max_batch;
    if (w->max_batch > kMaxBatch) w->max_batch = kMaxBatch;
    if (w->max_batch > w->num_kv_slots) w->max_batch = w->num_kv_slots;
    w->gdp_host_park = cfg->gdp_host_park;
    w->protect_min_tokens = (cfg->protect_min_tokens == 0u) ? 2048u : cfg->protect_min_tokens;
    w->active_slot_id = 0u;
    w->total_cache_slots = NC5F_MOE_LAYER_COUNT * cfg->slots_per_layer;
    w->prefill_chunk_size = (cfg->prefill_chunk_size == 0u) ? 64u : cfg->prefill_chunk_size;
    if (w->prefill_chunk_size > kMaxChunk) w->prefill_chunk_size = kMaxChunk;
    w->chunk_cap = (w->prefill_chunk_size > 64u) ? w->prefill_chunk_size : 64u;
    w->exp_inter_cap = (w->chunk_cap * 2u > 256u) ? (w->chunk_cap * 2u) : 256u;
    w->has_snapshots = cfg->enable_rollback || (cfg->mtp_gguf_path && cfg->mtp_gguf_path[0]);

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

    if (w->gguf.static_only) {
        const uint64_t need_exps = static_cast<uint64_t>(NC5F_MOE_LAYER_COUNT) * NC5F_ROUTED_EXPERTS_PER_LAYER;
        const uint64_t have_exps = (w->mzg2 && !w->force_raw_gguf)
            ? nc5f_mzg2_store_expert_count(w->mzg2) : 0u;
        if (have_exps != need_exps) {
            set_err(error, error_size,
                    "static-only GGUF requires full %llu-expert --mzg2-dir (got %llu, force_raw=%d)",
                    (unsigned long long)need_exps, (unsigned long long)have_exps,
                    w->force_raw_gguf ? 1 : 0);
            nc5f_worker_destroy(w);
            return false;
        }
    }

    if (hipStreamCreate(&w->stream) != hipSuccess ||
        hipEventCreateWithFlags(&w->router_ev, hipEventDisableTiming) != hipSuccess ||
        !k3_rocm_blas_context_create(&w->blas)) {
        set_err(error, error_size, "hipStream/Event create failed");
        nc5f_worker_destroy(w);
        return false;
    }
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        if (hipEventCreateWithFlags(&w->stage_ev[s], hipEventDisableTiming) != hipSuccess) {
            set_err(error, error_size, "stage hipEvent create failed");
            nc5f_worker_destroy(w);
            return false;
        }
    }

    /* 1. Load trunk static weights + optional MTP blk.52 using reusable 256 MiB host+dev scratch. */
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
    /* token_embd stays BF16 (lookup only); optional --disk-embed streams rows via pread. */
    if (w->disk_embed) {
        const nc5f_gguf_tensor *te = nc5f_gguf_find_tensor(&w->gguf, "token_embd.weight");
        if (!te || te->ggml_type != NC5F_GGML_TYPE_BF16 || te->n_dims != 2u ||
            te->ne[0] != NC5F_HIDDEN_SIZE || te->ne[1] != NC5F_VOCAB_SIZE) {
            set_err(error, error_size, "invalid token_embd.weight for --disk-embed");
            ok = false;
        } else {
            w->token_embd_shard = te->shard;
            w->token_embd_offset = te->byte_offset;
            const size_t stage_bytes = static_cast<size_t>(w->chunk_cap) * NC5F_HIDDEN_SIZE * sizeof(uint16_t);
            if (hipHostMalloc(&w->disk_embd_h, stage_bytes, hipHostMallocMapped) != hipSuccess ||
                hipHostGetDevicePointer(reinterpret_cast<void **>(&w->disk_embd_d), w->disk_embd_h, 0) != hipSuccess) {
                set_err(error, error_size, "disk_embed mapped staging alloc failed");
                ok = false;
            }
        }
    } else {
        StaticMat embd_tmp{};
        ok = ok && load_static_mat(&w->gguf, "token_embd.weight", false, &embd_tmp,
                                   host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
        w->token_embd_bf16 = static_cast<uint16_t *>(embd_tmp.data);
    }
    ok = ok && load_f32_tensor(&w->gguf, "output_norm.weight", &w->output_norm_f32,
                               host_scratch, kScratchCap, error, error_size);
    ok = ok && load_f32_tensor(&w->gguf, "hc_head_read.weight", &w->hc_head_read_f32,
                               host_scratch, kScratchCap, error, error_size);
    ok = ok && load_static_mat(&w->gguf, "output.weight", w->static_q8, &w->output_head,
                               host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);

    char tname[128];
    for (uint32_t l = 0u; ok && l < NC5F_LAYER_COUNT; ++l) {
        LayerWeights &lw = w->layers[l];
        lw.kind = nc5f_layer_classify(l);
        snprintf(tname, sizeof tname, "blk.%u.attn_norm.weight", l);
        ok = ok && load_f32_tensor(&w->gguf, tname, &lw.attn_norm, host_scratch, kScratchCap, error, error_size);
        snprintf(tname, sizeof tname, "blk.%u.hc_attn_read.weight", l);
        ok = ok && load_f32_tensor(&w->gguf, tname, &lw.hc_attn_read, host_scratch, kScratchCap, error, error_size);
        snprintf(tname, sizeof tname, "blk.%u.hc_attn_write.weight", l);
        ok = ok && load_f32_tensor(&w->gguf, tname, &lw.hc_attn_write, host_scratch, kScratchCap, error, error_size);
        snprintf(tname, sizeof tname, "blk.%u.hc_attn_mix.weight", l);
        ok = ok && load_f32_tensor(&w->gguf, tname, &lw.hc_attn_mix, host_scratch, kScratchCap, error, error_size);

        snprintf(tname, sizeof tname, "blk.%u.attn_q.weight", l);
        ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.attn_q, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
        snprintf(tname, sizeof tname, "blk.%u.attn_k.weight", l);
        ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.attn_k, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
        snprintf(tname, sizeof tname, "blk.%u.attn_v.weight", l);
        ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.attn_v, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
        snprintf(tname, sizeof tname, "blk.%u.attn_output.weight", l);
        ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.attn_output, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);

        if (nc5f_layer_is_gdp(l)) {
            snprintf(tname, sizeof tname, "blk.%u.attn_gate.weight", l);
            ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.attn_gate, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.ssm_alpha.weight", l);
            ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ssm_alpha, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.ssm_beta.weight", l);
            ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ssm_beta, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.ssm_conv1d.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ssm_conv1d, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.ssm_a.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ssm_a, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.ssm_dt.bias", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ssm_dt_bias, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.ssm_norm.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ssm_norm, host_scratch, kScratchCap, error, error_size);
        } else {
            snprintf(tname, sizeof tname, "blk.%u.indexer.attn_q_b.weight", l);
            ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.indexer_q_b, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.indexer.attn_k.weight", l);
            ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.indexer_k, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.indexer.proj.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.indexer_proj, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.indexer.q_norm.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.indexer_q_norm_w, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.indexer.q_norm.bias", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.indexer_q_norm_b, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.indexer.k_norm.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.indexer_k_norm_w, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.indexer.k_norm.bias", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.indexer_k_norm_b, host_scratch, kScratchCap, error, error_size);
        }

        if (!nc5f_layer_is_no_ffn(l)) {
            snprintf(tname, sizeof tname, "blk.%u.ffn_norm.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ffn_norm, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.hc_ffn_read.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.hc_ffn_read, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.hc_ffn_write.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.hc_ffn_write, host_scratch, kScratchCap, error, error_size);
            snprintf(tname, sizeof tname, "blk.%u.hc_ffn_mix.weight", l);
            ok = ok && load_f32_tensor(&w->gguf, tname, &lw.hc_ffn_mix, host_scratch, kScratchCap, error, error_size);

            if (nc5f_layer_is_dense_ffn(l)) {
                snprintf(tname, sizeof tname, "blk.%u.ffn_up.weight", l);
                ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ffn_up, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_down.weight", l);
                ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ffn_down, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
            } else {
                snprintf(tname, sizeof tname, "blk.%u.hc_moe_read.weight", l);
                ok = ok && load_f32_tensor(&w->gguf, tname, &lw.hc_moe_read, host_scratch, kScratchCap, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_pre_exp_norm.weight", l);
                ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ffn_pre_exp_norm, host_scratch, kScratchCap, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_routed_norm.weight", l);
                ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ffn_routed_norm, host_scratch, kScratchCap, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_gate_inp.weight", l);
                ok = ok && load_f32_tensor(&w->gguf, tname, &lw.ffn_gate_inp, host_scratch, kScratchCap, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.exp_probs_b.bias", l);
                ok = ok && load_f32_tensor(&w->gguf, tname, &lw.exp_probs_b, host_scratch, kScratchCap, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_latent_down.weight", l);
                ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ffn_latent_down, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_latent_up.weight", l);
                ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ffn_latent_up, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_up_shexp.weight", l);
                ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ffn_up_shexp, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
                snprintf(tname, sizeof tname, "blk.%u.ffn_down_shexp.weight", l);
                ok = ok && load_static_mat(&w->gguf, tname, w->static_q8, &lw.ffn_down_shexp, host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
            }
        }
    }

    if (ok && cfg->mtp_gguf_path && cfg->mtp_gguf_path[0]) {
        ok = load_mtp_layer(w->mtp, cfg->mtp_gguf_path, w->static_q8, w->kv_pool_capacity, w->chunk_cap,
                            host_scratch, dev_scratch, kScratchCap, w->stream, error, error_size);
    }

    free(host_scratch);
    (void)hipFree(dev_scratch);
    if (!ok) {
        nc5f_worker_destroy(w);
        return false;
    }

    /* Optional draft-only Q4_32 shadow of output_head (allocated AFTER freeing 256 MiB load scratch!). */
    if (cfg->mtp_draft_q4 && w->mtp.loaded) {
        const size_t pk_bytes = static_cast<size_t>(NC5F_VOCAB_SIZE) * (NC5F_HIDDEN_SIZE >> 1);
        const size_t sc_bytes = static_cast<size_t>(NC5F_VOCAB_SIZE) * (NC5F_HIDDEN_SIZE >> 5) * sizeof(uint16_t);
        if (hipMalloc(&w->mtp_head_q4_pk, pk_bytes) != hipSuccess ||
            hipMalloc(&w->mtp_head_q4_sc, sc_bytes) != hipSuccess) {
            set_err(error, error_size, "hipMalloc mtp_draft_q4 (%.2f MiB) failed",
                    (double)(pk_bytes + sc_bytes) / (1024.0 * 1024.0));
            nc5f_worker_destroy(w);
            return false;
        }
        const bool qok = w->output_head.is_q8
            ? nc5f_rocm_q8_128_to_q4_32(w->mtp_head_q4_pk, w->mtp_head_q4_sc,
                                        static_cast<const int8_t *>(w->output_head.data),
                                        w->output_head.scales, NC5F_VOCAB_SIZE, NC5F_HIDDEN_SIZE, w->stream)
            : nc5f_rocm_bf16_to_q4_32(w->mtp_head_q4_pk, w->mtp_head_q4_sc,
                                      static_cast<const uint16_t *>(w->output_head.data),
                                      NC5F_VOCAB_SIZE, NC5F_HIDDEN_SIZE, w->stream);
        if (!qok || hipStreamSynchronize(w->stream) != hipSuccess) {
            set_err(error, error_size, "mtp_draft_q4 quantization failed");
            nc5f_worker_destroy(w);
            return false;
        }
    }

    /* 2. Allocate Global-DLFU expert cache controller + VRAM pool (+1 scratch slot). */
    const double hl = (cfg->dlfu_half_life > 0.0) ? cfg->dlfu_half_life : 32.0;
    if (!ergo_expert_cache_create(&w->cache, NC5F_MOE_LAYER_COUNT, NC5F_ROUTED_EXPERTS_PER_LAYER,
                                  static_cast<uint16_t>(cfg->slots_per_layer), cfg->cache_policy,
                                  hl, true, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }
    const size_t pool_bytes = static_cast<size_t>(w->total_cache_slots + kScratchExpertSlots) * NC5F_EXPERT_TOTAL_BYTES;
    if (hipMalloc(&w->expert_pool, pool_bytes) != hipSuccess) {
        set_err(error, error_size, "hipMalloc expert_pool (%.2f GiB) failed",
                (double)pool_bytes / (1024.0 * 1024.0 * 1024.0));
        nc5f_worker_destroy(w);
        return false;
    }

    /* 3. Allocate io_uring registered staging slots (16 slots, 32 fixed buffers). */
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
        iovs[s * 2u + 0u].iov_base = w->stage_host[s];
        iovs[s * 2u + 0u].iov_len = (size_t)w->stage_slot_bytes;
        iovs[s * 2u + 1u].iov_base = w->stage_host[s];
        iovs[s * 2u + 1u].iov_len = (size_t)w->stage_slot_bytes;
    }
    if (!k3_io_uring_create(&w->ring, iovs, kStagingSlots * 2u, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }

    /* 4. Allocate mapped control buffers + KV/GDP states (+ rollback snapshots) + batched activations. */
    const size_t cc = w->chunk_cap;
    const size_t cc_assign = cc * NC5F_EXPERTS_PER_TOKEN;
    if (hipHostMalloc(&w->mzg2_err_h, NC5F_MOE_LAYER_COUNT * NC5F_ROUTED_EXPERTS_PER_LAYER * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->mzg2_err_d, w->mzg2_err_h, 0) != hipSuccess ||
        hipHostMalloc(&w->top10_ids_h, cc_assign * sizeof(uint16_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->top10_ids_d, w->top10_ids_h, 0) != hipSuccess ||
        hipHostMalloc(&w->top10_w_h, cc_assign * sizeof(float), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->top10_w_d, w->top10_w_h, 0) != hipSuccess ||
        hipHostMalloc(&w->argmax_idx_h, kMaxBatch * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->argmax_idx_d, w->argmax_idx_h, 0) != hipSuccess ||
        hipHostMalloc(&w->argmax_val_h, kMaxBatch * sizeof(float), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->argmax_val_d, w->argmax_val_h, 0) != hipSuccess ||
        hipHostMalloc(&w->compact_cands_h, NC5F_SPEC_MAX_COMPACT * sizeof(nc5f_logit_cand), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->compact_cands_d, w->compact_cands_h, 0) != hipSuccess ||
        hipHostMalloc(&w->compact_count_h, sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->compact_count_d, w->compact_count_h, 0) != hipSuccess ||
        hipHostMalloc(&w->prefill_tids_h, cc * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->prefill_tids_d, w->prefill_tids_h, 0) != hipSuccess ||
        hipHostMalloc(&w->prefill_tok_idx_h, cc_assign * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->prefill_tok_idx_d, w->prefill_tok_idx_h, 0) != hipSuccess ||
        hipHostMalloc(&w->prefill_dst_slot_h, cc_assign * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->prefill_dst_slot_d, w->prefill_dst_slot_h, 0) != hipSuccess ||
        hipHostMalloc(&w->prefill_wt_h, cc_assign * sizeof(float), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->prefill_wt_d, w->prefill_wt_h, 0) != hipSuccess) {
        set_err(error, error_size, "mapped control alloc failed");
        nc5f_worker_destroy(w);
        return false;
    }
    memset(w->mzg2_err_h, 0, NC5F_MOE_LAYER_COUNT * NC5F_ROUTED_EXPERTS_PER_LAYER * sizeof(uint32_t));

    const size_t conv_bytes = 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float);
    const size_t ssm_bytes = NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float);
    for (uint32_t lane = 0u; lane < w->max_batch; ++lane) {
        w->gdp_lanes[lane].bound_slot = -1;
        for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
            if (hipMalloc(&w->gdp_lanes[lane].conv_state[i], conv_bytes) != hipSuccess ||
                hipMalloc(&w->gdp_lanes[lane].ssm_state[i], ssm_bytes) != hipSuccess) {
                set_err(error, error_size, "GDP lane %u state alloc failed", lane);
                nc5f_worker_destroy(w);
                return false;
            }
        }
        if (w->mtp.loaded) {
            if (lane == 0u) {
                w->gdp_lanes[0].mtp_pending_h_f32 = w->mtp.pending_h_f32;
            } else if (hipMalloc(&w->gdp_lanes[lane].mtp_pending_h_f32, NC5F_HIDDEN_SIZE * sizeof(float)) != hipSuccess) {
                set_err(error, error_size, "MTP lane %u pending_h alloc failed", lane);
                nc5f_worker_destroy(w);
                return false;
            }
        }
    }
    if (w->has_snapshots) {
        for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
            for (uint32_t s = 0u; s < kMaxBatch - 1u; ++s) {
                if (hipMalloc(&w->gdp_conv_snap[s][i], conv_bytes) != hipSuccess ||
                    hipMalloc(&w->gdp_ssm_snap[s][i], ssm_bytes) != hipSuccess) {
                    set_err(error, error_size, "GDP rollback snapshot alloc failed");
                    nc5f_worker_destroy(w);
                    return false;
                }
            }
        }
    }
    if (!nc5f_kv_pool_init(&w->kv_pool, w->kv_pool_pages)) {
        set_err(error, error_size, "KV page pool init failed (%u pages)", w->kv_pool_pages);
        nc5f_worker_destroy(w);
        return false;
    }
    w->slots.resize(w->num_kv_slots);
    for (uint32_t s = 0u; s < w->num_kv_slots; ++s) {
        SessionSlot &sl = w->slots[s];
        sl.slot_id = s;
        sl.state = NC5F_SLOT_EMPTY;
        sl.gdp_lane = -1;
        sl.block_table_h.assign(w->kv_pool_pages, -1);
        if (hipMalloc(&sl.block_table_d, static_cast<size_t>(w->kv_pool_pages) * sizeof(int32_t)) != hipSuccess) {
            set_err(error, error_size, "slot %u block_table alloc failed", s);
            nc5f_worker_destroy(w);
            return false;
        }
    }
    w->gdp_lanes[0].bound_slot = 0;
    w->slots[0].gdp_lane = 0;
    bind_active_pointers_to_lane(w, 0u);
    for (uint32_t i = 0u; i < NC5F_DSA_LAYER_COUNT; ++i) {
        if (hipMalloc(&w->dsa_k_cache[i], (size_t)w->kv_pool_capacity * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&w->dsa_v_cache[i], (size_t)w->kv_pool_capacity * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&w->dsa_idx_k[i], (size_t)w->kv_pool_capacity * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t)) != hipSuccess) {
            set_err(error, error_size, "DSA KV cache alloc failed");
            nc5f_worker_destroy(w);
            return false;
        }
    }

    uint32_t idx_sb = static_cast<uint32_t>(
        (16ULL * 1024ULL * 1024ULL) / (static_cast<uint64_t>(w->max_context) * sizeof(float)));
    if (idx_sb > 16u) idx_sb = 16u;
    if (idx_sb < kMaxBatch) idx_sb = kMaxBatch;
    w->dsa_idx_score_batch = idx_sb;

    const bool aok =
        hipMalloc(&w->streams_f32, cc * NC5F_HC_STREAMS * NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->x_bf16, cc * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->h_final_f32, cc * NC5F_HIDDEN_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->shortcut_bf16, cc * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->latent_in_bf16, cc * NC5F_MOE_LATENT_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->latent_norm_bf16, cc * NC5F_MOE_LATENT_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->latent_accum_f32, cc_assign * NC5F_MOE_LATENT_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->exp_inter_bf16, static_cast<size_t>(w->exp_inter_cap) * NC5F_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dense_inter_bf16, cc * NC5F_DENSE_INTERMEDIATE_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->shared_out_bf16, cc * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->ffn_out_bf16, cc * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->attn_out_bf16, cc * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->router_logits_f32, cc * NC5F_ROUTED_EXPERTS_PER_LAYER * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->logits_f32, kMaxBatch * NC5F_VOCAB_SIZE * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->gdp_q, cc * NC5F_GDP_Q_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_k, cc * NC5F_GDP_K_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_v, cc * NC5F_GDP_V_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_gate, cc * NC5F_GDP_INNER_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_alpha, cc * NC5F_GDP_HEAD_COUNT * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_beta, cc * NC5F_GDP_HEAD_COUNT * NC5F_GDP_HOUSEHOLDER_R * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->gdp_conv_out, cc * NC5F_GDP_CONV_CHANNELS * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->gdp_out, cc * NC5F_GDP_INNER_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_q, cc * NC5F_DSA_Q_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_k, cc * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_v, cc * NC5F_DSA_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_attn_val, cc * NC5F_DSA_Q_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_q_ln, cc * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_q, cc * NC5F_DSA_INDEXER_HEADS * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_k_raw, cc * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_w, cc * NC5F_DSA_INDEXER_HEADS * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->dsa_idx_scores, static_cast<size_t>(w->dsa_idx_score_batch) * w->max_context * sizeof(float)) == hipSuccess &&
        hipMalloc(&w->dsa_topk_idx, cc * NC5F_DSA_INDEXER_TOP_K * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&w->dsa_splitk_buf, static_cast<size_t>(kMaxBatch) * 8u * NC5F_DSA_Q_HEADS * 258u * sizeof(float)) == hipSuccess;
    if (!aok) {
        set_err(error, error_size, "activation scratch alloc failed");
        nc5f_worker_destroy(w);
        return false;
    }

    if (!nc5f_worker_reset_state(w, false, error, error_size)) {
        nc5f_worker_destroy(w);
        return false;
    }

    if (const char *pe = getenv("NC5F_PROFILE"); pe && pe[0] == '1') {
        w->prof_enabled = true;
    }
    if (const char *pe = getenv("NC5F_PREFILL_PROFILE"); pe && (pe[0] == '1' || pe[0] == '2')) {
        w->pf_prof_enabled = true;
        if (pe[0] == '2') w->pf_prof_detail = true;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    char mtp_lbl[48];
    if (w->mtp.loaded) {
        snprintf(mtp_lbl, sizeof mtp_lbl, "ON(blk.%u%s%s)", NC5F_LAYER_COUNT,
                 w->mtp.ffn_pre_exp_norm ? "+pre_exp" : "",
                 w->mtp_head_q4_pk ? "+q4_head" : "");
    } else {
        snprintf(mtp_lbl, sizeof mtp_lbl, "OFF");
    }
    printf("nc5f_worker (%s) ready in %.2fs: static=%s disk_embed=%s slots=%u/L (%.2f GiB cache) mzg2_experts=%llu "
           "mtp=%s shortcut_prefetch=%s VmRSS=%.2f GiB VmSwap=%llu KiB\n",
           NC5F_VARIANT_NAME,
           elapsed_ms(t0, t1) / 1000.0,
           w->static_q8 ? "Q8_128" : "BF16",
           w->disk_embed ? "ON" : "OFF",
           cfg->slots_per_layer,
           (double)pool_bytes / (1024.0 * 1024.0 * 1024.0),
           (unsigned long long)(w->mzg2 ? nc5f_mzg2_store_expert_count(w->mzg2) : 0u),
           mtp_lbl,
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
    if (!zero_gpu_gdp_state(w, error, error_size)) return false;
    memset(w->stage_ev_armed, 0, sizeof w->stage_ev_armed);
    clear_session_slot_meta(w, w->active_slot_id, false);
    w->seq_pos = 0u;
    w->last_batch_B = 0u;
    w->mtp.kv_pos = 0u;
    if (reset_cache) {
        if (!ergo_expert_cache_reset(w->cache, error, error_size)) return false;
    }
    return true;
}

static bool hc_read_norm_dispatch(uint16_t *out_bf16, float *out_f32_opt,
                                  const float *streams, const float *hc_read, const float *norm_w,
                                  uint32_t B, hipStream_t s)
{
    return nc5f_rocm_hc_read_rmsnorm_batch(out_bf16, out_f32_opt, streams, hc_read, norm_w,
                                           B, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s);
}

static bool hc_write_dispatch(float *streams, const float *hc_mix, const float *hc_write,
                              const uint16_t *update_bf16, uint32_t B, hipStream_t s)
{
    return nc5f_rocm_hc_write_bf16_batch(streams, hc_mix, hc_write, update_bf16, B, NC5F_HIDDEN_SIZE, s);
}

static bool run_attention_block_batch(nc5f_worker *w,
                                      uint32_t     layer,
                                      uint32_t     B,
                                      bool         save_snapshots,
                                      char        *error,
                                      size_t       error_size)
{
    const LayerWeights &lw = w->layers[layer];
    hipStream_t s = w->stream;

    if (!hc_read_norm_dispatch(w->x_bf16, nullptr, w->streams_f32, lw.hc_attn_read, lw.attn_norm, B, s)) {
        set_err(error, error_size, "attn hc_read_rmsnorm failed L%u", layer);
        return false;
    }

    if (nc5f_layer_is_gdp(layer)) {
        const int32_t gi = nc5f_layer_gdp_index(layer);
        bool proj_ok = false;
        if (lw.attn_q.is_q8 && lw.attn_k.is_q8 && lw.attn_v.is_q8 &&
            lw.attn_gate.is_q8 && lw.ssm_alpha.is_q8 && lw.ssm_beta.is_q8) {
            nc5f_gdp6_q8_desc g6{};
            g6.q8[0] = static_cast<const int8_t *>(lw.attn_q.data);     g6.scales[0] = lw.attn_q.scales;     g6.out[0] = w->gdp_q;     g6.rows[0] = lw.attn_q.rows;
            g6.q8[1] = static_cast<const int8_t *>(lw.attn_k.data);     g6.scales[1] = lw.attn_k.scales;     g6.out[1] = w->gdp_k;     g6.rows[1] = lw.attn_k.rows;
            g6.q8[2] = static_cast<const int8_t *>(lw.attn_v.data);     g6.scales[2] = lw.attn_v.scales;     g6.out[2] = w->gdp_v;     g6.rows[2] = lw.attn_v.rows;
            g6.q8[3] = static_cast<const int8_t *>(lw.attn_gate.data);  g6.scales[3] = lw.attn_gate.scales;  g6.out[3] = w->gdp_gate;  g6.rows[3] = lw.attn_gate.rows;
            g6.q8[4] = static_cast<const int8_t *>(lw.ssm_alpha.data);  g6.scales[4] = lw.ssm_alpha.scales;  g6.out[4] = w->gdp_alpha; g6.rows[4] = lw.ssm_alpha.rows;
            g6.q8[5] = static_cast<const int8_t *>(lw.ssm_beta.data);   g6.scales[5] = lw.ssm_beta.scales;   g6.out[5] = w->gdp_beta;  g6.rows[5] = lw.ssm_beta.rows;
            proj_ok = nc5f_rocm_q8_128_gemm_gdp6_bf16(&g6, w->x_bf16, B, NC5F_HIDDEN_SIZE, s);
        } else {
            proj_ok = static_gemm_bf16(lw.attn_q, w->gdp_q, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.attn_k, w->gdp_k, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.attn_v, w->gdp_v, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.attn_gate, w->gdp_gate, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.ssm_alpha, w->gdp_alpha, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.ssm_beta, w->gdp_beta, w->x_bf16, B, s);
        }
        if (!proj_ok) {
            set_err(error, error_size, "GDP projections failed L%u", layer);
            return false;
        }
        float *cs0 = (save_snapshots && B > 1u) ? w->gdp_conv_snap[0][gi] : nullptr;
        float *cs1 = (save_snapshots && B > 2u) ? w->gdp_conv_snap[1][gi] : nullptr;
        float *cs2 = (save_snapshots && B > 3u) ? w->gdp_conv_snap[2][gi] : nullptr;
        float *ss0 = (save_snapshots && B > 1u) ? w->gdp_ssm_snap[0][gi] : nullptr;
        float *ss1 = (save_snapshots && B > 2u) ? w->gdp_ssm_snap[1][gi] : nullptr;
        float *ss2 = (save_snapshots && B > 3u) ? w->gdp_ssm_snap[2][gi] : nullptr;
        if (!nc5f_rocm_gdp_conv1d_silu_batch_snap(w->gdp_conv_out, w->gdp_conv_state[gi],
                                                  cs0, cs1, cs2,
                                                  w->gdp_q, w->gdp_k, w->gdp_v,
                                                  lw.ssm_conv1d, B, s) ||
            !nc5f_rocm_gdp_delta_batch_snap(w->gdp_out, w->gdp_ssm_state[gi],
                                            ss0, ss1, ss2,
                                            w->gdp_conv_out, w->gdp_alpha, w->gdp_beta, w->gdp_gate,
                                            lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                            B, NC5F_GDP_DECAY_MIN, NC5F_RMS_NORM_EPS, s)) {
            set_err(error, error_size, "GDP fused batch recurrence failed L%u B=%u", layer, B);
            return false;
        }
        if (!static_gemm_bf16(lw.attn_output, w->attn_out_bf16, w->gdp_out, B, s)) {
            set_err(error, error_size, "GDP attn_output failed L%u", layer);
            return false;
        }
    } else {
        const int32_t di = nc5f_layer_dsa_index(layer);
        if (!static_gemm_bf16(lw.attn_q, w->dsa_q, w->x_bf16, B, s) ||
            !static_gemm_bf16(lw.attn_k, w->dsa_k, w->x_bf16, B, s) ||
            !static_gemm_bf16(lw.attn_v, w->dsa_v, w->x_bf16, B, s) ||
            !static_gemm_bf16(lw.indexer_k, w->dsa_idx_k_raw, w->x_bf16, B, s)) {
            set_err(error, error_size, "DSA proj failed L%u", layer);
            return false;
        }
        const bool need_indexer = (w->seq_pos + B > NC5F_DSA_INDEXER_TOP_K);
        if (need_indexer) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (!nc5f_rocm_layernorm_bf16_to_bf16(
                        w->dsa_q_ln + static_cast<uint64_t>(b) * NC5F_HIDDEN_SIZE,
                        w->x_bf16 + static_cast<uint64_t>(b) * NC5F_HIDDEN_SIZE,
                        lw.indexer_q_norm_w, lw.indexer_q_norm_b,
                        NC5F_HIDDEN_SIZE, NC5F_LAYER_NORM_EPS, s)) {
                    set_err(error, error_size, "DSA indexer layernorm failed L%u", layer);
                    return false;
                }
            }
            if (!static_gemm_bf16(lw.indexer_q_b, w->dsa_idx_q, w->dsa_q_ln, B, s) ||
                !f32_gemm_bf16_in(w->dsa_idx_w, lw.indexer_proj, w->x_bf16, B,
                                  NC5F_DSA_INDEXER_HEADS, NC5F_HIDDEN_SIZE, s)) {
                set_err(error, error_size, "DSA indexer proj failed L%u", layer);
                return false;
            }
        }
        const int32_t *bt_d = active_bt_d(w);
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t pos_b = w->seq_pos + b;
            if (!nc5f_rocm_dsa_kv_append_paged(w->dsa_k_cache[di], w->dsa_v_cache[di], w->dsa_idx_k[di],
                                               w->dsa_k + static_cast<uint64_t>(b) * NC5F_DSA_HEAD_DIM,
                                               w->dsa_v + static_cast<uint64_t>(b) * NC5F_DSA_HEAD_DIM,
                                               w->dsa_idx_k_raw + static_cast<uint64_t>(b) * NC5F_DSA_INDEXER_HEAD_DIM,
                                               lw.indexer_k_norm_w, lw.indexer_k_norm_b,
                                               pos_b, NC5F_LAYER_NORM_EPS, bt_d, s)) {
                set_err(error, error_size, "DSA kv_append failed L%u b=%u", layer, b);
                return false;
            }
        }
        if (need_indexer) {
            if (!nc5f_rocm_dsa_indexer_top_k_batch_paged(
                    w->dsa_topk_idx, w->dsa_idx_scores, w->max_context, w->dsa_idx_score_batch,
                    w->dsa_idx_q, w->dsa_idx_k[di], w->dsa_idx_w,
                    w->seq_pos, B, NC5F_DSA_INDEXER_TOP_K, bt_d, s)) {
                set_err(error, error_size, "DSA indexer top_k_batch failed L%u", layer);
                return false;
            }
            if (w->dsa_trace_cb) {
                const size_t n_elems = static_cast<size_t>(B) * NC5F_DSA_INDEXER_TOP_K;
                if (w->dsa_trace_host.size() < n_elems) w->dsa_trace_host.resize(n_elems);
                if (hipMemcpyAsync(w->dsa_trace_host.data(), w->dsa_topk_idx,
                                   n_elems * sizeof(int32_t), hipMemcpyDeviceToHost, s) == hipSuccess &&
                    hipStreamSynchronize(s) == hipSuccess) {
                    w->dsa_trace_cb(w->dsa_trace_user, 0u, di, w->seq_pos, B,
                                    w->dsa_trace_host.data(), NC5F_DSA_INDEXER_TOP_K);
                }
            }
        }
        if (!nc5f_rocm_dsa_mqa_decode_batch_paged_bf16(
                w->dsa_attn_val, w->dsa_splitk_buf, w->dsa_q,
                w->dsa_k_cache[di], w->dsa_v_cache[di],
                need_indexer ? w->dsa_topk_idx : nullptr,
                w->seq_pos, B, NC5F_DSA_INDEXER_TOP_K, bt_d, s)) {
            set_err(error, error_size, "DSA MQA decode batch failed L%u", layer);
            return false;
        }
        if (!static_gemm_bf16(lw.attn_output, w->attn_out_bf16, w->dsa_attn_val, B, s)) {
            set_err(error, error_size, "DSA attn_output failed L%u", layer);
            return false;
        }
    }

    if (!hc_write_dispatch(w->streams_f32, lw.hc_attn_mix, lw.hc_attn_write, w->attn_out_bf16, B, s)) {
        set_err(error, error_size, "attn hc_write failed L%u", layer);
        return false;
    }
    return true;
}

static bool run_attention_block_multislot(nc5f_worker                   *w,
                                          uint32_t                       layer,
                                          uint32_t                       B,
                                          const uint32_t                *lanes,
                                          const nc5f_multislot_dsa_desc *dsa_desc,
                                          bool                           any_need_indexer,
                                          char                          *error,
                                          size_t                         error_size)
{
    const LayerWeights &lw = w->layers[layer];
    hipStream_t s = w->stream;

    if (!hc_read_norm_dispatch(w->x_bf16, nullptr, w->streams_f32, lw.hc_attn_read, lw.attn_norm, B, s)) {
        set_err(error, error_size, "multislot attn hc_read_rmsnorm failed L%u", layer);
        return false;
    }

    if (nc5f_layer_is_gdp(layer)) {
        const int32_t gi = nc5f_layer_gdp_index(layer);
        bool proj_ok = false;
        if (lw.attn_q.is_q8 && lw.attn_k.is_q8 && lw.attn_v.is_q8 &&
            lw.attn_gate.is_q8 && lw.ssm_alpha.is_q8 && lw.ssm_beta.is_q8) {
            nc5f_gdp6_q8_desc g6{};
            g6.q8[0] = static_cast<const int8_t *>(lw.attn_q.data);     g6.scales[0] = lw.attn_q.scales;     g6.out[0] = w->gdp_q;     g6.rows[0] = lw.attn_q.rows;
            g6.q8[1] = static_cast<const int8_t *>(lw.attn_k.data);     g6.scales[1] = lw.attn_k.scales;     g6.out[1] = w->gdp_k;     g6.rows[1] = lw.attn_k.rows;
            g6.q8[2] = static_cast<const int8_t *>(lw.attn_v.data);     g6.scales[2] = lw.attn_v.scales;     g6.out[2] = w->gdp_v;     g6.rows[2] = lw.attn_v.rows;
            g6.q8[3] = static_cast<const int8_t *>(lw.attn_gate.data);  g6.scales[3] = lw.attn_gate.scales;  g6.out[3] = w->gdp_gate;  g6.rows[3] = lw.attn_gate.rows;
            g6.q8[4] = static_cast<const int8_t *>(lw.ssm_alpha.data);  g6.scales[4] = lw.ssm_alpha.scales;  g6.out[4] = w->gdp_alpha; g6.rows[4] = lw.ssm_alpha.rows;
            g6.q8[5] = static_cast<const int8_t *>(lw.ssm_beta.data);   g6.scales[5] = lw.ssm_beta.scales;   g6.out[5] = w->gdp_beta;  g6.rows[5] = lw.ssm_beta.rows;
            proj_ok = nc5f_rocm_q8_128_gemm_gdp6_bf16(&g6, w->x_bf16, B, NC5F_HIDDEN_SIZE, s);
        } else {
            proj_ok = static_gemm_bf16(lw.attn_q, w->gdp_q, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.attn_k, w->gdp_k, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.attn_v, w->gdp_v, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.attn_gate, w->gdp_gate, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.ssm_alpha, w->gdp_alpha, w->x_bf16, B, s) &&
                      static_gemm_bf16(lw.ssm_beta, w->gdp_beta, w->x_bf16, B, s);
        }
        if (!proj_ok) {
            set_err(error, error_size, "multislot GDP projections failed L%u", layer);
            return false;
        }
        nc5f_multislot_gdp_desc gd{};
        gd.B = B;
        for (uint32_t b = 0u; b < B; ++b) {
            gd.conv_state[b] = w->gdp_lanes[lanes[b]].conv_state[gi];
            gd.ssm_state[b]  = w->gdp_lanes[lanes[b]].ssm_state[gi];
        }
        if (!nc5f_rocm_gdp_conv1d_silu_multislot(w->gdp_conv_out, &gd,
                                                 w->gdp_q, w->gdp_k, w->gdp_v,
                                                 lw.ssm_conv1d, s) ||
            !nc5f_rocm_gdp_delta_multislot(w->gdp_out, &gd,
                                           w->gdp_conv_out, w->gdp_alpha, w->gdp_beta, w->gdp_gate,
                                           lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                           NC5F_GDP_DECAY_MIN, NC5F_RMS_NORM_EPS, s)) {
            set_err(error, error_size, "multislot GDP recurrence failed L%u B=%u", layer, B);
            return false;
        }
        if (!static_gemm_bf16(lw.attn_output, w->attn_out_bf16, w->gdp_out, B, s)) {
            set_err(error, error_size, "multislot GDP attn_output failed L%u", layer);
            return false;
        }
    } else {
        const int32_t di = nc5f_layer_dsa_index(layer);
        if (!static_gemm_bf16(lw.attn_q, w->dsa_q, w->x_bf16, B, s) ||
            !static_gemm_bf16(lw.attn_k, w->dsa_k, w->x_bf16, B, s) ||
            !static_gemm_bf16(lw.attn_v, w->dsa_v, w->x_bf16, B, s) ||
            !static_gemm_bf16(lw.indexer_k, w->dsa_idx_k_raw, w->x_bf16, B, s)) {
            set_err(error, error_size, "multislot DSA proj failed L%u", layer);
            return false;
        }
        if (any_need_indexer) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (!nc5f_rocm_layernorm_bf16_to_bf16(
                        w->dsa_q_ln + static_cast<uint64_t>(b) * NC5F_HIDDEN_SIZE,
                        w->x_bf16 + static_cast<uint64_t>(b) * NC5F_HIDDEN_SIZE,
                        lw.indexer_q_norm_w, lw.indexer_q_norm_b,
                        NC5F_HIDDEN_SIZE, NC5F_LAYER_NORM_EPS, s)) {
                    set_err(error, error_size, "multislot DSA indexer layernorm failed L%u", layer);
                    return false;
                }
            }
            if (!static_gemm_bf16(lw.indexer_q_b, w->dsa_idx_q, w->dsa_q_ln, B, s) ||
                !f32_gemm_bf16_in(w->dsa_idx_w, lw.indexer_proj, w->x_bf16, B,
                                  NC5F_DSA_INDEXER_HEADS, NC5F_HIDDEN_SIZE, s)) {
                set_err(error, error_size, "multislot DSA indexer proj failed L%u", layer);
                return false;
            }
        }
        if (!nc5f_rocm_dsa_kv_append_multislot(w->dsa_k_cache[di], w->dsa_v_cache[di], w->dsa_idx_k[di],
                                               w->dsa_k, w->dsa_v, w->dsa_idx_k_raw,
                                               lw.indexer_k_norm_w, lw.indexer_k_norm_b,
                                               NC5F_LAYER_NORM_EPS, dsa_desc, s)) {
            set_err(error, error_size, "multislot DSA kv_append failed L%u", layer);
            return false;
        }
        if (any_need_indexer) {
            if (!nc5f_rocm_dsa_indexer_top_k_multislot(
                    w->dsa_topk_idx, w->dsa_idx_scores, w->max_context,
                    w->dsa_idx_q, w->dsa_idx_k[di], w->dsa_idx_w,
                    NC5F_DSA_INDEXER_TOP_K, dsa_desc, s)) {
                set_err(error, error_size, "multislot DSA indexer top_k failed L%u", layer);
                return false;
            }
        }
        if (!nc5f_rocm_dsa_mqa_decode_multislot_bf16(
                w->dsa_attn_val, w->dsa_splitk_buf, w->dsa_q,
                w->dsa_k_cache[di], w->dsa_v_cache[di],
                any_need_indexer ? w->dsa_topk_idx : nullptr,
                NC5F_DSA_INDEXER_TOP_K, dsa_desc, s)) {
            set_err(error, error_size, "multislot DSA MQA decode failed L%u", layer);
            return false;
        }
        if (!static_gemm_bf16(lw.attn_output, w->attn_out_bf16, w->dsa_attn_val, B, s)) {
            set_err(error, error_size, "multislot DSA attn_output failed L%u", layer);
            return false;
        }
    }

    if (!hc_write_dispatch(w->streams_f32, lw.hc_attn_mix, lw.hc_attn_write, w->attn_out_bf16, B, s)) {
        set_err(error, error_size, "multislot attn hc_write failed L%u", layer);
        return false;
    }
    return true;
}

static bool run_unique_expert(nc5f_worker *w, uint32_t slot, const UniqueExpert &ue)
{
    const uint8_t *base = w->expert_pool + static_cast<uint64_t>(slot) * NC5F_EXPERT_TOTAL_BYTES;
    return nc5f_rocm_mxfp4_expert_grouped(w->exp_inter_bf16, w->latent_accum_f32, base,
                                          w->latent_in_bf16, &ue.grp, w->stream);
}

static uint32_t build_unique_experts(const uint16_t *top10_ids_Bx10,
                                     const float    *top10_w_Bx10,
                                     uint32_t        B,
                                     UniqueExpert   *uniq,
                                     uint16_t       *uniq_ids)
{
    uint32_t n_uniq = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t k = 0u; k < NC5F_EXPERTS_PER_TOKEN; ++k) {
            const uint16_t eid = top10_ids_Bx10[b * NC5F_EXPERTS_PER_TOKEN + k];
            const float wt = top10_w_Bx10[b * NC5F_EXPERTS_PER_TOKEN + k];
            uint32_t found = n_uniq;
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                if (uniq[u].expert_id == eid) { found = u; break; }
            }
            if (found == n_uniq) {
                uniq[n_uniq].expert_id = eid;
                uniq[n_uniq].grp.count = 0u;
                uniq_ids[n_uniq] = eid;
                n_uniq++;
            }
            nc5f_expert_group &g = uniq[found].grp;
            const uint32_t idx = g.count++;
            g.tok_idx[idx] = b;
            g.k_idx[idx] = k;
            g.weight[idx] = wt;
        }
    }
    return n_uniq;
}

static bool submit_miss_wave(nc5f_worker                    *w,
                             uint32_t                        layer,
                             const UniqueExpert             *uniq,
                             const ergo_expert_cache_access *acc,
                             const uint32_t                 *miss_uniq_indices,
                             uint32_t                        wave_offset,
                             uint32_t                        wave_count,
                             PendingMiss                    *misses,
                             uint32_t                       *out_sqe_count,
                             nc5f_step_stats                *stats,
                             char                           *error,
                             size_t                          error_size)
{
    k3_io_request reqs[kStagingSlots * 2u];
    uint64_t boffs[kStagingSlots * 2u];
    uint16_t n_req = 0u;

    for (uint32_t wi = 0u; wi < wave_count; ++wi) {
        const uint32_t u = miss_uniq_indices[wave_offset + wi];
        PendingMiss &pm = misses[wi];
        pm = {};
        pm.uniq_idx = u;
        pm.miss_global_idx = wave_offset + wi;
        pm.expert_id = uniq[u].expert_id;
        pm.dst_slot = acc[u].admit ? acc[u].destination_slot : w->total_cache_slots;
        pm.staging_idx = wi;

        nc5f_mzg2_span msp{};
        if (!w->force_raw_gguf && w->mzg2 &&
            nc5f_mzg2_store_span(w->mzg2, layer, pm.expert_id, &msp)) {
            pm.is_mzg2 = true;
            pm.mzg2_bytes = msp.bytes;
            stats->mzg2_misses++;
            if (msp.mirror_fd >= 0 && msp.split_bytes > 0u && msp.split_bytes < msp.bytes) {
                pm.expected_sqes = 2u;
                pm.min_bytes[0] = msp.split_bytes;
                pm.min_bytes[1] = msp.bytes - msp.split_bytes;
                reqs[n_req].fd = msp.direct_fd;
                reqs[n_req].offset = msp.offset;
                reqs[n_req].bytes = msp.split_bytes;
                reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 0u);
                reqs[n_req].user_data = (static_cast<uint64_t>(wi) << 1) | 0u;
                boffs[n_req] = 0u;
                n_req++;

                reqs[n_req].fd = msp.mirror_fd;
                reqs[n_req].offset = msp.offset + msp.split_bytes;
                reqs[n_req].bytes = msp.bytes - msp.split_bytes;
                reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 1u);
                reqs[n_req].user_data = (static_cast<uint64_t>(wi) << 1) | 1u;
                boffs[n_req] = msp.split_bytes;
                n_req++;
            } else {
                pm.expected_sqes = 1u;
                pm.min_bytes[0] = msp.bytes;
                pm.min_bytes[1] = 0u;
                reqs[n_req].fd = msp.direct_fd;
                reqs[n_req].offset = msp.offset;
                reqs[n_req].bytes = msp.bytes;
                reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 0u);
                reqs[n_req].user_data = (static_cast<uint64_t>(wi) << 1) | 0u;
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
            pm.min_bytes[0] = static_cast<uint32_t>(pm.raw_up_pad + esp.up_bytes);

            const uint64_t dn_al = esp.down_offset & ~UINT64_C(4095);
            pm.raw_dn_pad = esp.down_offset - dn_al;
            const uint64_t dn_len = align_up(pm.raw_dn_pad + esp.down_bytes, 4096u);
            pm.min_bytes[1] = static_cast<uint32_t>(pm.raw_dn_pad + esp.down_bytes);

            reqs[n_req].fd = (esp.up_direct_fd >= 0) ? esp.up_direct_fd : esp.up_fd;
            reqs[n_req].offset = up_al;
            reqs[n_req].bytes = static_cast<uint32_t>(up_len);
            reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 0u);
            reqs[n_req].user_data = (static_cast<uint64_t>(wi) << 1) | 0u;
            boffs[n_req] = 0u;
            n_req++;

            reqs[n_req].fd = (esp.down_direct_fd >= 0) ? esp.down_direct_fd : esp.down_fd;
            reqs[n_req].offset = dn_al;
            reqs[n_req].bytes = static_cast<uint32_t>(dn_len);
            reqs[n_req].buffer_index = static_cast<uint16_t>(pm.staging_idx * 2u + 1u);
            reqs[n_req].user_data = (static_cast<uint64_t>(wi) << 1) | 1u;
            boffs[n_req] = kRawSubCap;
            n_req++;
        }
    }

    if (n_req > 0u) {
        if (!k3_io_uring_submit_batch_at(w->ring, reqs, boffs, n_req, error, error_size)) {
            return false;
        }
    }
    *out_sqe_count = n_req;
    return true;
}

static void drain_remaining_ring_sqes(nc5f_worker *w, uint32_t io_inflight_sqes);

static bool drain_miss_wave(nc5f_worker        *w,
                            uint32_t            layer,
                            const UniqueExpert *uniq,
                            PendingMiss        *misses,
                            uint32_t            wave_count,
                            uint32_t            total_sqes,
                            nc5f_step_stats    *stats,
                            char               *error,
                            size_t              error_size)
{
    (void)wave_count;
    uint32_t done_sqes = 0u;
    const uint32_t moe_idx = static_cast<uint32_t>(nc5f_layer_moe_index(layer));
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

        nc5f_mzg2_batch_item mzg2_batch[kStagingSlots];
        uint32_t n_mzg2_batch = 0u;
        uint32_t adm_wi[kStagingSlots];
        uint32_t n_adm = 0u;
        uint32_t seq_wi[kStagingSlots];
        uint32_t n_seq = 0u;

        for (uint16_t c = 0u; c < got; ++c) {
            const uint32_t wi = static_cast<uint32_t>(comps[c].user_data >> 1);
            const uint32_t part = static_cast<uint32_t>(comps[c].user_data & 1u);
            PendingMiss &pm = misses[wi];
            const uint32_t req_min = pm.min_bytes[part];
            const bool short_or_err = (comps[c].result <= 0) ||
                                      (pm.is_mzg2 ? (static_cast<uint32_t>(comps[c].result) != req_min)
                                                  : (static_cast<uint32_t>(comps[c].result) < req_min));
            if (short_or_err) {
                drain_remaining_ring_sqes(w, (done_sqes >= total_sqes) ? 0u : (total_sqes - done_sqes));
                set_err(error, error_size,
                        "short/failed io_uring read L%u E%u part=%u res=%d need=%u",
                        layer, pm.expert_id, part, comps[c].result, req_min);
                return false;
            }
            pm.done_sqes++;
            if (pm.done_sqes == pm.expected_sqes && !pm.launched) {
                pm.launched = true;
                if (pm.dst_slot != w->total_cache_slots) {
                    if (pm.is_mzg2) {
                        uint8_t *dst = w->expert_pool + static_cast<uint64_t>(pm.dst_slot) * NC5F_EXPERT_TOTAL_BYTES;
                        nc5f_mzg2_batch_item &bi = mzg2_batch[n_mzg2_batch++];
                        bi.layer = layer;
                        bi.expert = pm.expert_id;
                        bi.block_host = w->stage_host[pm.staging_idx];
                        bi.block_device = w->stage_dev[pm.staging_idx];
                        bi.block_bytes = pm.mzg2_bytes;
                        bi.destination = dst;
                        bi.error_device = w->mzg2_err_d + moe_idx * kMaxUnique + pm.miss_global_idx;
                    } else {
                        uint8_t *dst = w->expert_pool + static_cast<uint64_t>(pm.dst_slot) * NC5F_EXPERT_TOTAL_BYTES;
                        const uint8_t *dev_base = static_cast<const uint8_t *>(w->stage_dev[pm.staging_idx]);
                        if (!nc5f_rocm_gguf_mxfp4_unpack_ocp(dst, dev_base + pm.raw_up_pad,
                                                             dev_base + kRawSubCap + pm.raw_dn_pad, w->stream)) {
                            set_err(error, error_size, "raw GGUF unpack failed L%u E%u", layer, pm.expert_id);
                            return false;
                        }
                    }
                    adm_wi[n_adm++] = wi;
                } else {
                    seq_wi[n_seq++] = wi;
                }
            }
        }
        if (n_mzg2_batch > 0u) {
            if (!nc5f_mzg2_store_launch_batch(w->mzg2, mzg2_batch, n_mzg2_batch, w->stream, error, error_size)) {
                return false;
            }
        }
        if (n_adm > 0u) {
            nc5f_hit_expert_desc mp[kStagingSlots];
            for (uint32_t b_cnt = 1u; b_cnt <= kMaxBatch; ++b_cnt) {
                uint32_t n_b = 0u, inter_off = 0u;
                for (uint32_t r = 0u; r < n_adm; ++r) {
                    const PendingMiss &pm = misses[adm_wi[r]];
                    const UniqueExpert &ue = uniq[pm.uniq_idx];
                    if (ue.grp.count != b_cnt) continue;
                    nc5f_hit_expert_desc &hd = mp[n_b++];
                    hd.slot = pm.dst_slot;
                    hd.inter_offset = inter_off;
                    hd.count = b_cnt;
                    hd.pad0 = 0u;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        hd.tok_idx[j]  = (j < b_cnt) ? ue.grp.tok_idx[j] : 0u;
                        hd.dst_slot[j] = (j < b_cnt) ? (ue.grp.tok_idx[j] * NC5F_EXPERTS_PER_TOKEN + ue.grp.k_idx[j]) : 0u;
                        hd.weight[j]   = (j < b_cnt) ? ue.grp.weight[j] : 0.0f;
                    }
                    inter_off += b_cnt;
                }
                if (n_b > 0u && !nc5f_rocm_mxfp4_multi_hit(w->exp_inter_bf16, w->latent_accum_f32, w->expert_pool,
                                                           w->latent_in_bf16, mp, b_cnt, n_b, w->stream)) {
                    set_err(error, error_size, "pass-2 multi-hit failed L%u Bexp=%u", layer, b_cnt);
                    return false;
                }
            }
        }
        /* Scratch-slot (un-admitted) misses must run sequentially to avoid aliasing w->total_cache_slots. */
        for (uint32_t r = 0u; r < n_seq; ++r) {
            const PendingMiss &pm = misses[seq_wi[r]];
            uint8_t *dst = w->expert_pool + static_cast<uint64_t>(pm.dst_slot) * NC5F_EXPERT_TOTAL_BYTES;
            if (pm.is_mzg2) {
                if (!nc5f_mzg2_store_launch(w->mzg2, layer, pm.expert_id,
                                            w->stage_host[pm.staging_idx], w->stage_dev[pm.staging_idx],
                                            pm.mzg2_bytes, dst,
                                            w->mzg2_err_d + moe_idx * kMaxUnique + pm.miss_global_idx,
                                            w->stream, error, error_size)) {
                    return false;
                }
            } else {
                const uint8_t *dev_base = static_cast<const uint8_t *>(w->stage_dev[pm.staging_idx]);
                if (!nc5f_rocm_gguf_mxfp4_unpack_ocp(dst, dev_base + pm.raw_up_pad,
                                                     dev_base + kRawSubCap + pm.raw_dn_pad, w->stream)) {
                    set_err(error, error_size, "raw GGUF unpack failed L%u E%u", layer, pm.expert_id);
                    return false;
                }
            }
            if (!run_unique_expert(w, pm.dst_slot, uniq[pm.uniq_idx])) {
                set_err(error, error_size, "pass-2 expert GEMM failed L%u E%u", layer, pm.expert_id);
                return false;
            }
        }
    }
    return true;
}

static bool run_trunk_batch_internal(nc5f_worker                   *w,
                                     const uint32_t                *token_ids,
                                     uint32_t                       B,
                                     bool                           compute_logits,
                                     bool                           save_snapshots,
                                     const uint32_t                *multislot_lanes,
                                     const nc5f_multislot_dsa_desc *multislot_dsa,
                                     bool                           multislot_any_indexer,
                                     uint32_t                      *out_next_ids,
                                     float                         *out_next_logits,
                                     float                         *out_logits_f32_opt,
                                     bool                           copy_all_logits,
                                     nc5f_step_stats               *stats_out,
                                     char                          *error,
                                     size_t                         error_size)
{
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    nc5f_step_stats st{};
    hipStream_t s = w->stream;

    auto stage_disk_rows = [&](const uint32_t *tids, uint32_t cnt) -> bool {
        const size_t row_bytes = static_cast<size_t>(NC5F_HIDDEN_SIZE) * sizeof(uint16_t);
        for (uint32_t b = 0u; b < cnt; ++b) {
            uint8_t *dst = reinterpret_cast<uint8_t *>(w->disk_embd_h + static_cast<uint64_t>(b) * NC5F_HIDDEN_SIZE);
            const uint64_t off = w->token_embd_offset + static_cast<uint64_t>(tids[b]) * row_bytes;
            if (!nc5f_gguf_pread_shard(&w->gguf, w->token_embd_shard, off, dst, row_bytes, error, error_size)) {
                return false;
            }
        }
        return true;
    };

    const bool prof = w->prof_enabled && compute_logits;
    struct timespec p_prev{};
    if (prof) {
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &p_prev);
    }
    auto prof_mark = [&](nc5f_worker::ProfCat cat) {
        if (prof) {
            (void)hipStreamSynchronize(s);
            struct timespec p_now;
            clock_gettime(CLOCK_MONOTONIC, &p_now);
            w->prof_ms[B][cat] += elapsed_ms(p_prev, p_now);
            p_prev = p_now;
        }
    };

    auto run_attn = [&](uint32_t layer) -> bool {
        if (multislot_lanes && multislot_dsa) {
            return run_attention_block_multislot(w, layer, B, multislot_lanes, multislot_dsa,
                                                 multislot_any_indexer, error, error_size);
        }
        return run_attention_block_batch(w, layer, B, save_snapshots, error, error_size);
    };

    if (w->disk_embed) {
        if (!stage_disk_rows(token_ids, B) ||
            !nc5f_rocm_embed_init_hc_from_embd(w->streams_f32, w->disk_embd_d, B, NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "disk_embed init_hc failed");
            return false;
        }
    } else if (B == 1u) {
        if (!nc5f_rocm_embed_init_hc(w->streams_f32, w->token_embd_bf16, token_ids[0], NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "embed_init_hc failed");
            return false;
        }
    } else {
        if (!nc5f_rocm_embed_init_hc_batch(w->streams_f32, w->token_embd_bf16, token_ids, B, NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "embed_init_hc_batch failed");
            return false;
        }
    }
    prof_mark(nc5f_worker::PROF_EMBED);

    for (uint32_t l = 0u; l < NC5F_LAYER_COUNT; ++l) {
        const LayerWeights &lw = w->layers[l];
        const auto attn_cat = nc5f_layer_is_gdp(l) ? nc5f_worker::PROF_ATTN_GDP : nc5f_worker::PROF_ATTN_DSA;

        if (nc5f_layer_is_no_ffn(l)) {
            if (!run_attn(l)) return false;
            prof_mark(attn_cat);
            continue;
        }

        if (nc5f_layer_is_dense_ffn(l)) {
            if (!run_attn(l)) return false;
            prof_mark(attn_cat);
            if (!hc_read_norm_dispatch(w->x_bf16, nullptr, w->streams_f32, lw.hc_ffn_read, lw.ffn_norm, B, s) ||
                !static_gemm_bf16_relu2(lw.ffn_up, w->dense_inter_bf16, w->x_bf16, B, s) ||
                !static_gemm_bf16(lw.ffn_down, w->ffn_out_bf16, w->dense_inter_bf16, B, s) ||
                !hc_write_dispatch(w->streams_f32, lw.hc_ffn_mix, lw.hc_ffn_write, w->ffn_out_bf16, B, s)) {
                set_err(error, error_size, "dense FFN failed L%u", l);
                return false;
            }
            prof_mark(nc5f_worker::PROF_DENSE_FFN);
            continue;
        }

        /* Shortcut-MoE layer (36 layers) */
        const uint16_t moe_idx = static_cast<uint16_t>(nc5f_layer_moe_index(l));
        if (!hc_read_norm_dispatch(w->shortcut_bf16, nullptr, w->streams_f32,
                                   lw.hc_moe_read, lw.ffn_pre_exp_norm, B, s)) {
            set_err(error, error_size, "shortcut hc_read failed L%u", l);
            return false;
        }

        UniqueExpert uniq[kMaxUnique];
        uint16_t uniq_ids[kMaxUnique];
        ergo_expert_cache_access acc[kMaxUnique];
        uint32_t miss_uniq[kMaxUnique];
        PendingMiss misses[kStagingSlots];
        uint32_t n_uniq = 0u, n_miss = 0u, wave0_count = 0u, wave0_sqes = 0u;

        auto launch_router_async = [&]() -> bool {
            if (!f32_gemm_bf16_in(w->router_logits_f32, lw.ffn_gate_inp, w->shortcut_bf16,
                                  B, NC5F_ROUTED_EXPERTS_PER_LAYER, NC5F_HIDDEN_SIZE, s)) {
                set_err(error, error_size, "router gemm failed L%u", l);
                return false;
            }
            const bool rt_ok = nc5f_rocm_router_top10_batch(
                w->top10_ids_d, w->top10_w_d, w->router_logits_f32,
                lw.exp_probs_b, B, NC5F_ROUTED_EXPERTS_PER_LAYER,
                NC5F_EXPERTS_PER_TOKEN, NC5F_EXPERT_WEIGHTS_SCALE, s);
            if (!rt_ok || hipEventRecord(w->router_ev, s) != hipSuccess) {
                set_err(error, error_size, "router top10/event failed L%u", l);
                return false;
            }
            return true;
        };

        auto sync_router_ev = [&]() -> bool {
            struct timespec r0, r1;
            clock_gettime(CLOCK_MONOTONIC, &r0);
            if (hipEventSynchronize(w->router_ev) != hipSuccess) {
                set_err(error, error_size, "router_ev sync failed L%u", l);
                return false;
            }
            clock_gettime(CLOCK_MONOTONIC, &r1);
            st.router_sync_ms += elapsed_ms(r0, r1);
            return true;
        };

        auto launch_multi_hits = [&]() -> bool {
            nc5f_hit_expert_desc hp[kMaxUnique];
            for (uint32_t b_cnt = 1u; b_cnt <= B; ++b_cnt) {
                uint32_t n_b = 0u;
                uint32_t inter_off = 0u;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    if (acc[u].hit && uniq[u].grp.count == b_cnt) {
                        nc5f_hit_expert_desc &hd = hp[n_b++];
                        hd.slot = acc[u].source_slot;
                        hd.inter_offset = inter_off;
                        hd.count = b_cnt;
                        hd.pad0 = 0u;
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            hd.tok_idx[j]  = (j < b_cnt) ? uniq[u].grp.tok_idx[j] : 0u;
                            hd.dst_slot[j] = (j < b_cnt) ? (uniq[u].grp.tok_idx[j] * NC5F_EXPERTS_PER_TOKEN + uniq[u].grp.k_idx[j]) : 0u;
                            hd.weight[j]   = (j < b_cnt) ? uniq[u].grp.weight[j] : 0.0f;
                        }
                        inter_off += b_cnt;
                    }
                }
                if (n_b > 0u) {
                    if (!nc5f_rocm_mxfp4_multi_hit(w->exp_inter_bf16, w->latent_accum_f32, w->expert_pool,
                                                   w->latent_in_bf16, hp, b_cnt, n_b, s)) {
                        set_err(error, error_size, "pass-1 multi-hit expert failed L%u Bexp=%u", l, b_cnt);
                        return false;
                    }
                }
            }
            return true;
        };

        auto plan_cache_and_collect_misses = [&]() -> bool {
            n_uniq = build_unique_experts(w->top10_ids_h, w->top10_w_h, B, uniq, uniq_ids);
            st.unique_experts += n_uniq;
            if (!ergo_expert_cache_plan(w->cache, moe_idx, uniq_ids, static_cast<uint16_t>(n_uniq),
                                        acc, error, error_size)) {
                return false;
            }
            n_miss = 0u;
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                if (acc[u].hit) {
                    st.cache_hits++;
                } else {
                    st.cache_misses++;
                    miss_uniq[n_miss++] = u;
                }
            }
            return true;
        };

        if (w->shortcut_prefetch) {
            /* Zero-bubble schedule: enqueue independent latent_down + attn + shared FFN BEFORE
             * waiting on router_ev so the GPU never drains while CPU plans cache & submits NVMe! */
            if (!launch_router_async()) return false;
            prof_mark(nc5f_worker::PROF_ROUTER);
            if (!static_gemm_bf16(lw.ffn_latent_down, w->latent_in_bf16, w->shortcut_bf16, B, s)) {
                set_err(error, error_size, "overlap latent_down failed L%u", l);
                return false;
            }
            prof_mark(nc5f_worker::PROF_LATENT_DN);
            if (!run_attn(l)) return false;
            prof_mark(attn_cat);
            if (!hc_read_norm_dispatch(w->x_bf16, nullptr, w->streams_f32, lw.hc_ffn_read, lw.ffn_norm, B, s) ||
                !static_gemm_bf16_relu2(lw.ffn_up_shexp, w->exp_inter_bf16, w->x_bf16, B, s) ||
                !static_gemm_bf16(lw.ffn_down_shexp, w->shared_out_bf16, w->exp_inter_bf16, B, s)) {
                set_err(error, error_size, "overlap shared FFN failed L%u", l);
                return false;
            }
            prof_mark(nc5f_worker::PROF_SHARED_FFN);
            if (!sync_router_ev()) return false;
            if (!plan_cache_and_collect_misses()) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            wave0_count = (n_miss > kStagingSlots) ? kStagingSlots : n_miss;
            if (n_miss > 0u) {
                memset(w->mzg2_err_h + static_cast<size_t>(moe_idx) * kMaxUnique, 0,
                       static_cast<size_t>(n_miss) * sizeof(uint32_t));
            }
            if (wave0_count > 0u) {
                if (!submit_miss_wave(w, l, uniq, acc, miss_uniq, 0u, wave0_count,
                                      misses, &wave0_sqes, &st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
            }

            if (!launch_multi_hits()) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            prof_mark(nc5f_worker::PROF_MOE_HITS);
            if (wave0_sqes > 0u) {
                if (!drain_miss_wave(w, l, uniq, misses, wave0_count, wave0_sqes, &st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
            }
            /* Rare cold-cache overflow waves (> 16 unique misses in one layer). */
            for (uint32_t off = wave0_count; off < n_miss; off += kStagingSlots) {
                if (hipStreamSynchronize(s) != hipSuccess) {
                    ergo_expert_cache_abort(w->cache);
                    set_err(error, error_size, "overflow wave sync failed L%u", l);
                    return false;
                }
                const uint32_t wcnt = (n_miss - off > kStagingSlots) ? kStagingSlots : (n_miss - off);
                uint32_t wsqes = 0u;
                if (!submit_miss_wave(w, l, uniq, acc, miss_uniq, off, wcnt, misses, &wsqes, &st, error, error_size) ||
                    !drain_miss_wave(w, l, uniq, misses, wcnt, wsqes, &st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
            }
            prof_mark(nc5f_worker::PROF_MOE_MISS);
            if (!ergo_expert_cache_commit(w->cache, error, error_size)) return false;
        } else {
            /* NO-PREFETCH A/B BASELINE */
            if (!run_attn(l) ||
                !hc_read_norm_dispatch(w->x_bf16, nullptr, w->streams_f32, lw.hc_ffn_read, lw.ffn_norm, B, s) ||
                !static_gemm_bf16_relu2(lw.ffn_up_shexp, w->exp_inter_bf16, w->x_bf16, B, s) ||
                !static_gemm_bf16(lw.ffn_down_shexp, w->shared_out_bf16, w->exp_inter_bf16, B, s) ||
                !static_gemm_bf16(lw.ffn_latent_down, w->latent_in_bf16, w->shortcut_bf16, B, s)) {
                set_err(error, error_size, "baseline attn/shared failed L%u", l);
                return false;
            }
            if (!launch_router_async() || !sync_router_ev()) return false;
            if (!plan_cache_and_collect_misses()) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            if (!launch_multi_hits()) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            for (uint32_t off = 0u; off < n_miss; off += kStagingSlots) {
                if (off == 0u && n_miss > 0u) {
                    memset(w->mzg2_err_h + static_cast<size_t>(moe_idx) * kMaxUnique, 0,
                           static_cast<size_t>(n_miss) * sizeof(uint32_t));
                }
                if (off > 0u && hipStreamSynchronize(s) != hipSuccess) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                const uint32_t wcnt = (n_miss - off > kStagingSlots) ? kStagingSlots : (n_miss - off);
                uint32_t wsqes = 0u;
                if (!submit_miss_wave(w, l, uniq, acc, miss_uniq, off, wcnt, misses, &wsqes, &st, error, error_size) ||
                    !drain_miss_wave(w, l, uniq, misses, wcnt, wsqes, &st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
            }
            if (!ergo_expert_cache_commit(w->cache, error, error_size)) return false;
        }

        const bool sum_ok = nc5f_rocm_sum10_rmsnorm_batch(
            w->latent_norm_bf16, w->latent_accum_f32,
            lw.ffn_routed_norm, B, NC5F_MOE_LATENT_SIZE,
            NC5F_EXPERTS_PER_TOKEN, NC5F_RMS_NORM_EPS, s);
        if (!sum_ok ||
            !static_gemm_bf16(lw.ffn_latent_up, w->ffn_out_bf16, w->latent_norm_bf16, B, s) ||
            !nc5f_rocm_hc_write_add2_bf16_batch(w->streams_f32, lw.hc_ffn_mix, lw.hc_ffn_write,
                                                w->ffn_out_bf16, w->shared_out_bf16, B, NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "MoE merge/hc_write failed L%u", l);
            return false;
        }
        prof_mark(nc5f_worker::PROF_MOE_MERGE);
    }

    if (compute_logits || w->mtp.loaded) {
        if (!hc_read_norm_dispatch(w->x_bf16, w->mtp.loaded ? w->h_final_f32 : nullptr,
                                   w->streams_f32, w->hc_head_read_f32, w->output_norm_f32, B, s)) {
            set_err(error, error_size, "final hc_read_rmsnorm failed");
            return false;
        }
    }

    if (compute_logits) {
        const bool lm_ok = static_gemm_f32(w->output_head, w->logits_f32, w->x_bf16, B, s);
        const bool am_ok = (B == 1u)
            ? nc5f_rocm_argmax_f32(w->argmax_idx_d, w->argmax_val_d, w->logits_f32, NC5F_VOCAB_SIZE, s)
            : nc5f_rocm_argmax_f32_batch(w->argmax_idx_d, w->argmax_val_d, w->logits_f32, B, NC5F_VOCAB_SIZE, s);
        prof_mark(nc5f_worker::PROF_LM_HEAD);
        if (!lm_ok || !am_ok || hipStreamSynchronize(s) != hipSuccess) {
            set_err(error, error_size, "lm_head/argmax failed");
            return false;
        }
        if (prof) {
            w->prof_cnt[B]++;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            if (out_next_ids) out_next_ids[b] = w->argmax_idx_h[b];
            if (out_next_logits) out_next_logits[b] = w->argmax_val_h[b];
        }
        w->last_logits_row = B - 1u;
        w->last_logits_max = w->argmax_val_h[B - 1u];
        st.next_token_id = w->argmax_idx_h[B - 1u];
        st.next_token_logit = w->argmax_val_h[B - 1u];
        if (out_logits_f32_opt) {
            const size_t copy_rows = copy_all_logits ? static_cast<size_t>(B) : 1u;
            const size_t src_off = copy_all_logits ? 0u : (static_cast<size_t>(B - 1u) * NC5F_VOCAB_SIZE);
            if (hipMemcpy(out_logits_f32_opt,
                          w->logits_f32 + src_off,
                          copy_rows * NC5F_VOCAB_SIZE * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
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
        for (uint32_t ei = 0u; ei < NC5F_MOE_LAYER_COUNT * kMaxUnique; ++ei) {
            if (w->mzg2_err_h[ei] != 0u) {
                const uint32_t flags = w->mzg2_err_h[ei];
                w->mzg2_err_h[ei] = 0u;
                set_err(error, error_size, "MZG2 GPU decode error_flags=0x%x slot=%u", flags, ei);
                return false;
            }
        }
    }

    if (const char *pe = getenv("NC5F_PROFILE"); pe && pe[0] == '1') {
        w->prof_enabled = true;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    st.total_ms = elapsed_ms(t0, t1);
    if (stats_out) *stats_out = st;
    return true;
}

extern "C" bool nc5f_worker_step_batch(nc5f_worker     *w,
                                       const uint32_t  *token_ids,
                                       uint32_t         B,
                                       bool             compute_logits,
                                       bool             save_snapshots,
                                       uint32_t        *out_next_ids,
                                       float           *out_next_logits,
                                       float           *out_last_logits_f32_opt,
                                       nc5f_step_stats *stats_out,
                                       char            *error,
                                       size_t           error_size)
{
    if (!w || !token_ids || B == 0u || B > kMaxBatch) {
        set_err(error, error_size, "invalid nc5f_worker_step_batch args (B=%u)", B);
        return false;
    }
    if (w->seq_pos + B > w->max_context) {
        set_err(error, error_size, "seq_pos=%u + B=%u exceeds max_context=%u", w->seq_pos, B, w->max_context);
        return false;
    }
    if (!ensure_active_slot_writable(w, w->seq_pos, w->seq_pos + B, error, error_size)) {
        return false;
    }
    if (save_snapshots && B > 1u && !w->has_snapshots) {
        set_err(error, error_size, "rollback snapshots not allocated (enable_rollback or mtp_gguf_path required)");
        return false;
    }
    for (uint32_t b = 0u; b < B; ++b) {
        if (token_ids[b] >= NC5F_VOCAB_SIZE) {
            set_err(error, error_size, "invalid token_id[%u]=%u", b, token_ids[b]);
            return false;
        }
    }

    if (!run_trunk_batch_internal(w, token_ids, B, compute_logits, save_snapshots,
                                  nullptr, nullptr, false,
                                  out_next_ids, out_next_logits,
                                  out_last_logits_f32_opt, false,
                                  stats_out, error, error_size)) {
        return false;
    }

    w->seq_pos += B;
    w->last_batch_B = B;
    SessionSlot &sl = active_slot(w);
    sl.seq_pos = w->seq_pos;
    if (!sl.live_vision_untracked) {
        for (uint32_t b = 0u; b < B; ++b) sl.live_tokens.push_back(token_ids[b]);
    }
    return true;
}

static bool run_mtp_kv_only_multislot(nc5f_worker    *w,
                                      const uint32_t *slot_ids,
                                      const uint32_t *lanes,
                                      const uint32_t *token_ids,
                                      const uint32_t *pre_pos,
                                      uint32_t        B,
                                      char           *error,
                                      size_t          error_size)
{
    MtpLayer &m = w->mtp;
    hipStream_t s = w->stream;

    uint32_t rows[kMaxBatch]{};
    nc5f_multislot_dsa_desc mtp_dsa{};
    uint32_t m_cnt = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const SessionSlot &sl = w->slots[slot_ids[b]];
        if (sl.mtp_kv_pos == pre_pos[b]) {
            rows[m_cnt] = b;
            mtp_dsa.block_table[m_cnt] = sl.block_table_d;
            mtp_dsa.pos[m_cnt] = pre_pos[b];
            m_cnt++;
        }
    }
    if (m_cnt == 0u) return true;
    mtp_dsa.B = m_cnt;

    for (uint32_t j = 0u; j < m_cnt; ++j) {
        const uint32_t b = rows[j];
        const float *h_prev = (pre_pos[b] == 0u) ? nullptr : w->gdp_lanes[lanes[b]].mtp_pending_h_f32;
        uint16_t *eh_dst = m.eh_bf16 + static_cast<uint64_t>(j) * 2u * NC5F_HIDDEN_SIZE;
        bool cok = false;
        if (w->disk_embed) {
            const uint16_t *d_row = w->disk_embd_d + static_cast<uint64_t>(b) * NC5F_HIDDEN_SIZE;
            cok = nc5f_rocm_mtp_concat_enorm_hnorm_from_embd(eh_dst, d_row, h_prev, nullptr,
                                                             m.enorm, m.hnorm, 1u,
                                                             NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s);
        } else {
            cok = nc5f_rocm_mtp_concat_enorm_hnorm_bf16(eh_dst, w->token_embd_bf16, token_ids[b],
                                                        h_prev, m.enorm, m.hnorm,
                                                        NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s);
        }
        if (!cok) {
            set_err(error, error_size, "multislot MTP concat failed j=%u", j);
            return false;
        }
    }

    if (!static_gemm_f32(m.eh_proj, m.x_f32, m.eh_bf16, m_cnt, s)) {
        set_err(error, error_size, "multislot MTP eh_proj failed");
        return false;
    }
    for (uint32_t j = 0u; j < m_cnt; ++j) {
        if (!nc5f_rocm_rmsnorm_f32_dual(w->x_bf16 + static_cast<uint64_t>(j) * NC5F_HIDDEN_SIZE,
                                        nullptr,
                                        m.x_f32 + static_cast<uint64_t>(j) * NC5F_HIDDEN_SIZE,
                                        m.attn_norm, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)) {
            set_err(error, error_size, "multislot MTP attn_norm failed j=%u", j);
            return false;
        }
    }
    if (!static_gemm_bf16(m.attn_k, w->dsa_k, w->x_bf16, m_cnt, s) ||
        !static_gemm_bf16(m.attn_v, w->dsa_v, w->x_bf16, m_cnt, s) ||
        !static_gemm_bf16(m.indexer_k, w->dsa_idx_k_raw, w->x_bf16, m_cnt, s) ||
        !nc5f_rocm_dsa_kv_append_multislot(m.k_cache, m.v_cache, m.idx_k,
                                           w->dsa_k, w->dsa_v, w->dsa_idx_k_raw,
                                           m.indexer_k_norm_w, m.indexer_k_norm_b,
                                           NC5F_LAYER_NORM_EPS, &mtp_dsa, s)) {
        set_err(error, error_size, "multislot MTP KV append failed");
        return false;
    }
    for (uint32_t j = 0u; j < m_cnt; ++j) {
        const uint32_t b = rows[j];
        if (hipMemcpyAsync(w->gdp_lanes[lanes[b]].mtp_pending_h_f32,
                           w->h_final_f32 + static_cast<uint64_t>(b) * NC5F_HIDDEN_SIZE,
                           NC5F_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToDevice, s) != hipSuccess) {
            set_err(error, error_size, "multislot MTP pending_h copy failed b=%u", b);
            return false;
        }
    }
    if (hipStreamSynchronize(s) != hipSuccess) {
        set_err(error, error_size, "multislot MTP catch-up sync failed");
        return false;
    }
    for (uint32_t j = 0u; j < m_cnt; ++j) {
        const uint32_t b = rows[j];
        w->slots[slot_ids[b]].mtp_kv_pos = pre_pos[b] + 1u;
    }
    return true;
}

extern "C" bool nc5f_worker_step_multislot(nc5f_worker     *w,
                                           const uint32_t  *slot_ids,
                                           const uint32_t  *token_ids,
                                           uint32_t         B,
                                           uint32_t        *out_next_ids,
                                           float           *out_next_logits,
                                           float           *out_all_logits_f32_opt,
                                           nc5f_step_stats *stats_out,
                                           char            *error,
                                           size_t           error_size)
{
    if (w) w->last_err_kv_exhausted = false;
    if (!w || !slot_ids || !token_ids || B == 0u || B > w->max_batch || B > kMaxBatch) {
        set_err(error, error_size, "invalid nc5f_worker_step_multislot args (B=%u max_batch=%u)",
                B, w ? w->max_batch : 0u);
        return false;
    }
    sync_active_slot_meta(w);

    uint64_t batch_slot_mask = 0u;
    uint32_t pre_pos[kMaxBatch]{};
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t sid = slot_ids[b];
        if (sid >= w->num_kv_slots) {
            set_err(error, error_size, "invalid multislot slot_id[%u]=%u (num_kv_slots=%u)", b, sid, w->num_kv_slots);
            return false;
        }
        if ((batch_slot_mask & (UINT64_C(1) << sid)) != 0u) {
            set_err(error, error_size, "duplicate slot_id=%u in multislot batch", sid);
            return false;
        }
        batch_slot_mask |= (UINT64_C(1) << sid);
        if (token_ids[b] >= NC5F_VOCAB_SIZE) {
            set_err(error, error_size, "invalid multislot token_id[%u]=%u", b, token_ids[b]);
            return false;
        }
        pre_pos[b] = w->slots[sid].seq_pos;
        if (pre_pos[b] + 1u > w->max_context) {
            set_err(error, error_size, "slot %u seq_pos=%u + 1 exceeds max_context=%u",
                    sid, pre_pos[b], w->max_context);
            return false;
        }
    }

    /* Pre-reserve physical KV pages for all B slots atomically before mutating any state. */
    uint32_t need_toks[kMaxBatch]{};
    for (uint32_t b = 0u; b < B; ++b) need_toks[b] = pre_pos[b] + 1u;
    if (!ensure_multislot_pages_and_writable_atomic(w, slot_ids, pre_pos, need_toks, B,
                                                    batch_slot_mask, error, error_size)) {
        return false;
    }

    /* Bind all B slots to distinct GPU GDP lanes without evicting any batch peer. */
    uint32_t pinned_lanes = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const int32_t cur_lane = w->slots[slot_ids[b]].gdp_lane;
        if (cur_lane >= 0) pinned_lanes |= (1u << static_cast<uint32_t>(cur_lane));
    }
    uint32_t lanes[kMaxBatch]{};
    for (uint32_t b = 0u; b < B; ++b) {
        if (!ensure_slot_in_gdp_lane(w, slot_ids[b], pinned_lanes, LANE_LOAD_RESTORE, &lanes[b], error, error_size)) {
            return false;
        }
        pinned_lanes |= (1u << lanes[b]);
    }

    /* Keep active_slot_id invariant aligned with slot_ids[0] / lanes[0]. */
    w->active_slot_id = slot_ids[0];
    bind_active_pointers_to_lane(w, lanes[0]);
    w->seq_pos = w->slots[slot_ids[0]].seq_pos;
    w->mtp.kv_pos = w->slots[slot_ids[0]].mtp_kv_pos;
    w->last_batch_B = 0u;
    memset(w->stage_ev_armed, 0, sizeof w->stage_ev_armed);

    nc5f_multislot_dsa_desc dsa_desc{};
    dsa_desc.B = B;
    bool any_need_indexer = false;
    for (uint32_t b = 0u; b < B; ++b) {
        dsa_desc.block_table[b] = w->slots[slot_ids[b]].block_table_d;
        dsa_desc.pos[b] = pre_pos[b];
        if (pre_pos[b] + 1u > NC5F_DSA_INDEXER_TOP_K) any_need_indexer = true;
    }

    struct timespec mt0, mt1;
    clock_gettime(CLOCK_MONOTONIC, &mt0);
    nc5f_step_stats st{};
    if (!run_trunk_batch_internal(w, token_ids, B, true, false,
                                  lanes, &dsa_desc, any_need_indexer,
                                  out_next_ids, out_next_logits,
                                  out_all_logits_f32_opt, true,
                                  &st, error, error_size)) {
        return false;
    }

    if (w->mtp.loaded) {
        if (!run_mtp_kv_only_multislot(w, slot_ids, lanes, token_ids, pre_pos, B, error, error_size)) {
            return false;
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        SessionSlot &sl = w->slots[slot_ids[b]];
        sl.seq_pos = pre_pos[b] + 1u;
        sl.last_used_seq = ++w->slot_use_seq;
        if (!sl.live_vision_untracked) {
            sl.live_tokens.push_back(token_ids[b]);
        }
        if (!publish_completed_radix_pages(w, slot_ids[b], error, error_size)) {
            return false;
        }
    }
    w->seq_pos = w->slots[slot_ids[0]].seq_pos;
    w->mtp.kv_pos = w->slots[slot_ids[0]].mtp_kv_pos;

    clock_gettime(CLOCK_MONOTONIC, &mt1);
    st.total_ms = elapsed_ms(mt0, mt1);
    if (stats_out) *stats_out = st;
    return true;
}

static bool run_mtp_step_internal(nc5f_worker *w, uint32_t token_id, const float *h_in_f32_or_null,
                                  uint32_t pos, bool kv_only, float *out_h_f32,
                                  uint32_t *out_next_id, float *out_next_logit,
                                  char *error, size_t error_size);

extern "C" bool nc5f_worker_step_token(nc5f_worker     *w,
                                       uint32_t         token_id,
                                       bool             compute_logits,
                                       float           *out_logits_f32_opt,
                                       nc5f_step_stats *stats_out,
                                       char            *error,
                                       size_t           error_size)
{
    if (w) w->last_err_kv_exhausted = false;
    const uint32_t pre_pos = w ? w->seq_pos : 0u;
    uint32_t nid = 0u;
    float nlog = 0.0f;
    if (!nc5f_worker_step_batch(w, &token_id, 1u, compute_logits, false,
                                &nid, &nlog, out_logits_f32_opt, stats_out, error, error_size)) {
        return false;
    }
    if (w->mtp.loaded && w->mtp.kv_pos == pre_pos) {
        const float *h_prev = (pre_pos == 0u) ? nullptr : w->mtp.pending_h_f32;
        if (!run_mtp_step_internal(w, token_id, h_prev, pre_pos, true,
                                   nullptr, nullptr, nullptr, error, error_size)) {
            return false;
        }
        if (hipMemcpyAsync(w->mtp.pending_h_f32, w->h_final_f32,
                           NC5F_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
            hipStreamSynchronize(w->stream) != hipSuccess) {
            set_err(error, error_size, "step_token MTP pending_h sync failed");
            return false;
        }
        w->mtp.kv_pos = pre_pos + 1u;
        active_slot(w).mtp_kv_pos = w->mtp.kv_pos;
    }
    if (!publish_completed_radix_pages(w, w->active_slot_id, error, error_size)) {
        return false;
    }
    return true;
}

extern "C" bool nc5f_worker_rollback(nc5f_worker *w,
                                     uint32_t     keep_count,
                                     char        *error,
                                     size_t       error_size)
{
    if (!w || !w->has_snapshots || keep_count == 0u || keep_count >= w->last_batch_B) {
        set_err(error, error_size, "invalid rollback keep_count=%u (last_batch_B=%u)",
                keep_count, w ? w->last_batch_B : 0u);
        return false;
    }
    const uint32_t snap_idx = keep_count - 1u;
    const size_t conv_bytes = 3u * NC5F_GDP_CONV_CHANNELS * sizeof(float);
    const size_t ssm_bytes = NC5F_GDP_HEAD_COUNT * NC5F_GDP_V_HEAD_DIM * NC5F_GDP_STATE_SIZE * sizeof(float);
    for (uint32_t i = 0u; i < NC5F_GDP_LAYER_COUNT; ++i) {
        if (hipMemcpyAsync(w->gdp_conv_state[i], w->gdp_conv_snap[snap_idx][i], conv_bytes,
                           hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
            hipMemcpyAsync(w->gdp_ssm_state[i], w->gdp_ssm_snap[snap_idx][i], ssm_bytes,
                           hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
            set_err(error, error_size, "GDP rollback copy failed");
            return false;
        }
    }
    const uint32_t discard = w->last_batch_B - keep_count;
    w->seq_pos -= discard;
    w->last_batch_B = keep_count;
    SessionSlot &sl = active_slot(w);
    sl.seq_pos = w->seq_pos;
    if (!sl.live_vision_untracked && sl.live_tokens.size() >= discard) {
        sl.live_tokens.resize(sl.live_tokens.size() - discard);
    }
    sync_slot_live_vision_spans(sl, w->seq_pos);
    truncate_active_slot_pages(w, w->seq_pos);
    return true;
}

static bool run_mtp_step_internal(nc5f_worker *w,
                                  uint32_t     token_id,
                                  const float *h_in_f32_or_null,
                                  uint32_t     pos,
                                  bool         kv_only,
                                  float       *out_h_f32,
                                  uint32_t    *out_next_id,
                                  float       *out_next_logit,
                                  char        *error,
                                  size_t       error_size)
{
    MtpLayer &m = w->mtp;
    hipStream_t s = w->stream;
    if (pos >= w->max_context) {
        set_err(error, error_size, "MTP pos=%u >= max_context=%u", pos, w->max_context);
        return false;
    }
    const bool mprof = w->prof_enabled && !kv_only;
    struct timespec mp0{}, mp1{}, mp2{}, mp3{};
    if (mprof) {
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &mp0);
    }
    bool concat_ok = false;
    if (w->disk_embed) {
        const size_t row_bytes = static_cast<size_t>(NC5F_HIDDEN_SIZE) * sizeof(uint16_t);
        const uint32_t slot = pos % w->chunk_cap;
        uint16_t *h_row = w->disk_embd_h + static_cast<uint64_t>(slot) * NC5F_HIDDEN_SIZE;
        const uint16_t *d_row = w->disk_embd_d + static_cast<uint64_t>(slot) * NC5F_HIDDEN_SIZE;
        const uint64_t off = w->token_embd_offset + static_cast<uint64_t>(token_id) * row_bytes;
        if (!nc5f_gguf_pread_shard(&w->gguf, w->token_embd_shard, off, h_row, row_bytes, error, error_size)) {
            set_err(error, error_size, "MTP disk_embed read failed pos=%u", pos);
            return false;
        }
        concat_ok = nc5f_rocm_mtp_concat_enorm_hnorm_from_embd(m.eh_bf16, d_row,
                                                               h_in_f32_or_null, nullptr, m.enorm, m.hnorm,
                                                               1u, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s);
    } else {
        concat_ok = nc5f_rocm_mtp_concat_enorm_hnorm_bf16(m.eh_bf16, w->token_embd_bf16, token_id,
                                                          h_in_f32_or_null, m.enorm, m.hnorm,
                                                          NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s);
    }
    const int32_t *bt_d = active_bt_d(w);
    if (!concat_ok ||
        !static_gemv_f32(m.eh_proj, m.x_f32, m.eh_bf16, s) ||
        !nc5f_rocm_rmsnorm_f32_dual(w->x_bf16, nullptr, m.x_f32, m.attn_norm,
                                    NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
        !static_gemv_bf16(m.attn_k, w->dsa_k, w->x_bf16, s) ||
        !static_gemv_bf16(m.attn_v, w->dsa_v, w->x_bf16, s) ||
        !static_gemv_bf16(m.indexer_k, w->dsa_idx_k_raw, w->x_bf16, s) ||
        !nc5f_rocm_dsa_kv_append_paged(m.k_cache, m.v_cache, m.idx_k,
                                       w->dsa_k, w->dsa_v, w->dsa_idx_k_raw,
                                       m.indexer_k_norm_w, m.indexer_k_norm_b,
                                       pos, NC5F_LAYER_NORM_EPS, bt_d, s)) {
        set_err(error, error_size, "MTP eh/kv_append failed pos=%u", pos);
        return false;
    }

    if (kv_only) return true;

    const uint32_t n_kv = pos + 1u;
    if (!static_gemv_bf16(m.attn_q, w->dsa_q, w->x_bf16, s)) {
        set_err(error, error_size, "MTP attn_q failed");
        return false;
    }
    const int32_t *idx_ptr = nullptr;
    if (n_kv > NC5F_DSA_INDEXER_TOP_K) {
        if (!nc5f_rocm_layernorm_bf16_to_bf16(w->dsa_q_ln, w->x_bf16,
                                              m.indexer_q_norm_w, m.indexer_q_norm_b,
                                              NC5F_HIDDEN_SIZE, NC5F_LAYER_NORM_EPS, s) ||
            !static_gemv_bf16(m.indexer_q_b, w->dsa_idx_q, w->dsa_q_ln, s) ||
            !nc5f_rocm_f32_gemv_bf16_in(w->dsa_idx_w, m.indexer_proj, w->x_bf16,
                                        NC5F_DSA_INDEXER_HEADS, NC5F_HIDDEN_SIZE, s) ||
            !nc5f_rocm_dsa_indexer_top_k_paged(w->dsa_topk_idx, w->dsa_idx_scores,
                                               w->dsa_idx_q, m.idx_k, w->dsa_idx_w,
                                               n_kv, NC5F_DSA_INDEXER_TOP_K, bt_d, s)) {
            set_err(error, error_size, "MTP DSA indexer failed");
            return false;
        }
        idx_ptr = w->dsa_topk_idx;
        if (w->dsa_trace_cb) {
            const size_t n_elems = NC5F_DSA_INDEXER_TOP_K;
            if (w->dsa_trace_host.size() < n_elems) w->dsa_trace_host.resize(n_elems);
            if (hipMemcpyAsync(w->dsa_trace_host.data(), w->dsa_topk_idx,
                               n_elems * sizeof(int32_t), hipMemcpyDeviceToHost, s) == hipSuccess &&
                hipStreamSynchronize(s) == hipSuccess) {
                w->dsa_trace_cb(w->dsa_trace_user, 2u, NC5F_DSA_LAYER_COUNT, pos, 1u,
                                w->dsa_trace_host.data(), NC5F_DSA_INDEXER_TOP_K);
            }
        }
    }

    if (!nc5f_rocm_dsa_mqa_decode_batch_paged_bf16(w->dsa_attn_val, w->dsa_splitk_buf, w->dsa_q,
                                                   m.k_cache, m.v_cache, idx_ptr, pos, 1u,
                                                   NC5F_DSA_INDEXER_TOP_K, bt_d, s) ||
        !static_gemv_bf16(m.attn_output, w->attn_out_bf16, w->dsa_attn_val, s) ||
        !nc5f_rocm_add_f32_bf16(m.res_f32, m.x_f32, w->attn_out_bf16, NC5F_HIDDEN_SIZE, s) ||
        !nc5f_rocm_rmsnorm_f32_dual(w->x_bf16, nullptr, m.res_f32, m.ffn_norm,
                                    NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)) {
        set_err(error, error_size, "MTP attn/ffn_norm failed");
        return false;
    }

    /* Shared FFN + router + latent_down.
     * Flash blk.52 has no ffn_pre_exp_norm (routed = cur = w->x_bf16).
     * Nano blk.40 has ffn_pre_exp_norm (routed = RMSNorm(x_pre_attn, ffn_pre_exp_norm)). */
    const uint16_t *mtp_routed_in = w->x_bf16;
    if (m.ffn_pre_exp_norm) {
        if (!nc5f_rocm_rmsnorm_f32_dual(w->shortcut_bf16, nullptr, m.x_f32, m.ffn_pre_exp_norm,
                                        NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)) {
            set_err(error, error_size, "MTP ffn_pre_exp_norm failed");
            return false;
        }
        mtp_routed_in = w->shortcut_bf16;
    }
    if (!static_gemv_bf16(m.ffn_up_shexp, w->exp_inter_bf16, w->x_bf16, s) ||
        !nc5f_rocm_relu2_clamp16_bf16(w->exp_inter_bf16, NC5F_SHARED_INTERMEDIATE_SIZE, NC5F_RELU_CLAMP, s) ||
        !static_gemv_bf16(m.ffn_down_shexp, w->shared_out_bf16, w->exp_inter_bf16, s) ||
        !static_gemv_bf16(m.ffn_latent_down, w->latent_in_bf16, mtp_routed_in, s) ||
        !nc5f_rocm_f32_gemv_bf16_in(w->router_logits_f32, m.ffn_gate_inp, mtp_routed_in,
                                    NC5F_ROUTED_EXPERTS_PER_LAYER, NC5F_HIDDEN_SIZE, s) ||
        !nc5f_rocm_router_top10_f32(w->top10_ids_d, w->top10_w_d, w->router_logits_f32,
                                    m.exp_probs_b, NC5F_ROUTED_EXPERTS_PER_LAYER,
                                    NC5F_EXPERTS_PER_TOKEN, NC5F_EXPERT_WEIGHTS_SCALE, s) ||
        hipEventRecord(w->router_ev, s) != hipSuccess ||
        hipEventSynchronize(w->router_ev) != hipSuccess) {
        set_err(error, error_size, "MTP shared/router failed");
        return false;
    }

    /* Run all 10 resident MXFP4 experts in 2 fused multi-expert kernel launches (zero SSD I/O!). */
    if (mprof) {
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &mp1);
    }
    nc5f_hit_expert_desc mtp_hp[NC5F_EXPERTS_PER_TOKEN];
    for (uint32_t k = 0u; k < NC5F_EXPERTS_PER_TOKEN; ++k) {
        nc5f_hit_expert_desc &hd = mtp_hp[k];
        hd.slot = w->top10_ids_h[k];
        hd.inter_offset = k;
        hd.count = 1u;
        hd.pad0 = 0u;
        hd.tok_idx[0] = 0u;  hd.tok_idx[1] = 0u;  hd.tok_idx[2] = 0u;  hd.tok_idx[3] = 0u;
        hd.dst_slot[0] = k;  hd.dst_slot[1] = 0u; hd.dst_slot[2] = 0u; hd.dst_slot[3] = 0u;
        hd.weight[0] = w->top10_w_h[k]; hd.weight[1] = 0.0f; hd.weight[2] = 0.0f; hd.weight[3] = 0.0f;
    }
    if (!nc5f_rocm_mxfp4_multi_hit(w->exp_inter_bf16, w->latent_accum_f32, m.experts,
                                   w->latent_in_bf16, mtp_hp, 1u, NC5F_EXPERTS_PER_TOKEN, s)) {
        set_err(error, error_size, "MTP routed multi-expert GEMM failed");
        return false;
    }
    if (mprof) {
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &mp2);
    }

    if (!nc5f_rocm_sum10_rmsnorm_f32_to_bf16(w->latent_norm_bf16, w->latent_accum_f32,
                                            m.ffn_routed_norm, NC5F_MOE_LATENT_SIZE,
                                            NC5F_EXPERTS_PER_TOKEN, NC5F_RMS_NORM_EPS, s) ||
        !static_gemv_bf16(m.ffn_latent_up, w->ffn_out_bf16, w->latent_norm_bf16, s) ||
        !nc5f_rocm_add3_f32_bf16(m.cur_out_f32, m.res_f32, w->shared_out_bf16, w->ffn_out_bf16,
                                 NC5F_HIDDEN_SIZE, s) ||
        !nc5f_rocm_rmsnorm_f32_dual(w->x_bf16, out_h_f32, m.cur_out_f32, m.shared_head_norm,
                                    NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
        !((w->mtp_head_q4_pk && w->mtp_head_q4_sc)
              ? nc5f_rocm_fast_q4_32_gemv_f32(w->logits_f32, w->mtp_head_q4_pk, w->mtp_head_q4_sc,
                                              w->x_bf16, NC5F_VOCAB_SIZE, NC5F_HIDDEN_SIZE, s)
              : static_gemv_f32(w->output_head, w->logits_f32, w->x_bf16, s)) ||
        !nc5f_rocm_argmax_f32(w->argmax_idx_d, w->argmax_val_d, w->logits_f32, NC5F_VOCAB_SIZE, s)) {
        set_err(error, error_size, "MTP head/argmax failed");
        return false;
    }
    if (hipStreamSynchronize(s) != hipSuccess) {
        set_err(error, error_size, "MTP sync failed");
        return false;
    }
    if (mprof) {
        clock_gettime(CLOCK_MONOTONIC, &mp3);
        w->prof_ms[0][nc5f_worker::PROF_MTP_PRE] += elapsed_ms(mp0, mp1);
        w->prof_ms[0][nc5f_worker::PROF_MTP_EXP] += elapsed_ms(mp1, mp2);
        w->prof_ms[0][nc5f_worker::PROF_MTP_HEAD] += elapsed_ms(mp2, mp3);
        w->prof_cnt[0]++;
    }

    if (out_next_id) *out_next_id = w->argmax_idx_h[0];
    if (out_next_logit) *out_next_logit = w->argmax_val_h[0];
    return true;
}


extern "C" bool nc5f_worker_copy_last_logits_f32(const nc5f_worker *w,
                                                 float             *out_logits_f32,
                                                 char              *error,
                                                 size_t             error_size)
{
    if (!w || !out_logits_f32) {
        set_err(error, error_size, "invalid copy_last_logits_f32 args");
        return false;
    }
    if (hipMemcpy(out_logits_f32,
                  w->logits_f32 + static_cast<uint64_t>(w->last_logits_row) * NC5F_VOCAB_SIZE,
                  NC5F_VOCAB_SIZE * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        set_err(error, error_size, "copy_last_logits_f32 D2H failed");
        return false;
    }
    return true;
}

static bool static_gemm_chunk_bf16(nc5f_worker     *w,
                                   const StaticMat &m,
                                   uint16_t        *out_bf16,
                                   const uint16_t  *in_bf16,
                                   uint32_t         T,
                                   hipStream_t      s)
{
    if (T <= kMaxBatch) {
        return static_gemm_bf16(m, out_bf16, in_bf16, T, s);
    }
    if (m.is_q8) {
        if (T >= 16u && (m.cols % 128u) == 0u) {
            return ergo_rocm_q8_128_gemm_wmma_bf16(out_bf16, m.data, m.scales, in_bf16, T, m.rows, m.cols, s);
        }
        return k3_rocm_q8_128_gemm_bf16(out_bf16, m.data, m.scales, in_bf16, T, m.rows, m.cols, s);
    }
    return k3_rocm_blas_bf16_gemm_bf16(w->blas, out_bf16, m.data, in_bf16, T, m.rows, m.cols, s);
}

static inline void pf_prof_begin(nc5f_worker *w, struct timespec *ts)
{
    if (__builtin_expect(w->pf_prof_detail, 0)) {
        (void)hipStreamSynchronize(w->stream);
        clock_gettime(CLOCK_MONOTONIC, ts);
    }
}

static inline void pf_prof_end(nc5f_worker *w, nc5f_worker::PfCat cat, const struct timespec *ts)
{
    if (__builtin_expect(w->pf_prof_detail, 0)) {
        (void)hipStreamSynchronize(w->stream);
        struct timespec t1;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        w->pf_cat_ms[cat] += elapsed_ms(*ts, t1);
    }
}

static bool run_attention_block_chunk(nc5f_worker *w,
                                      uint32_t     layer,
                                      uint32_t     T,
                                      char        *error,
                                      size_t       error_size)
{
    const LayerWeights &lw = w->layers[layer];
    hipStream_t s = w->stream;
    struct timespec pt;

    pf_prof_begin(w, &pt);
    if (!nc5f_rocm_hc_read_rmsnorm_batch(w->x_bf16, nullptr, w->streams_f32,
                                         lw.hc_attn_read, lw.attn_norm,
                                         T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)) {
        set_err(error, error_size, "prefill attn hc_read failed L%u", layer);
        return false;
    }

    if (nc5f_layer_is_gdp(layer)) {
        const int32_t gi = nc5f_layer_gdp_index(layer);
        if (!static_gemm_chunk_bf16(w, lw.attn_q, w->gdp_q, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.attn_k, w->gdp_k, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.attn_v, w->gdp_v, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.attn_gate, w->gdp_gate, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.ssm_alpha, w->gdp_alpha, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.ssm_beta, w->gdp_beta, w->x_bf16, T, s)) {
            set_err(error, error_size, "prefill GDP proj failed L%u", layer);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_GDP_GEMM, &pt);
        pf_prof_begin(w, &pt);
        if (!nc5f_rocm_gdp_conv1d_silu_chunk_f32(w->gdp_conv_out, w->gdp_conv_state[gi],
                                                w->gdp_q, w->gdp_k, w->gdp_v, lw.ssm_conv1d, T, s) ||
            !nc5f_rocm_gdp_delta_chunk_bf16(w->gdp_out, w->gdp_ssm_state[gi], w->gdp_conv_out,
                                            w->gdp_alpha, w->gdp_beta, w->gdp_gate,
                                            lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                            T, NC5F_GDP_DECAY_MIN, NC5F_RMS_NORM_EPS, s)) {
            set_err(error, error_size, "prefill GDP ssm failed L%u", layer);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_GDP_SSM, &pt);
        pf_prof_begin(w, &pt);
        if (!static_gemm_chunk_bf16(w, lw.attn_output, w->attn_out_bf16, w->gdp_out, T, s)) {
            set_err(error, error_size, "prefill GDP out failed L%u", layer);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_GDP_GEMM, &pt);
    } else {
        const int32_t di = nc5f_layer_dsa_index(layer);
        if (!static_gemm_chunk_bf16(w, lw.attn_q, w->dsa_q, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.attn_k, w->dsa_k, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.attn_v, w->dsa_v, w->x_bf16, T, s) ||
            !static_gemm_chunk_bf16(w, lw.indexer_k, w->dsa_idx_k_raw, w->x_bf16, T, s)) {
            set_err(error, error_size, "prefill DSA proj failed L%u", layer);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_DSA_GEMM, &pt);
        pf_prof_begin(w, &pt);
        const int32_t *bt_d = active_bt_d(w);
        if (!nc5f_rocm_dsa_kv_append_chunk_paged(w->dsa_k_cache[di], w->dsa_v_cache[di], w->dsa_idx_k[di],
                                                 w->dsa_k, w->dsa_v, w->dsa_idx_k_raw,
                                                 lw.indexer_k_norm_w, lw.indexer_k_norm_b,
                                                 w->seq_pos, T, NC5F_LAYER_NORM_EPS, bt_d, s)) {
            set_err(error, error_size, "prefill DSA kv failed L%u", layer);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_DSA_CORE, &pt);
        const bool need_indexer = (w->seq_pos + T > NC5F_DSA_INDEXER_TOP_K);
        if (need_indexer) {
            pf_prof_begin(w, &pt);
            if (!nc5f_rocm_layernorm_bf16_chunk(w->dsa_q_ln, w->x_bf16,
                                                lw.indexer_q_norm_w, lw.indexer_q_norm_b,
                                                T, NC5F_HIDDEN_SIZE, NC5F_LAYER_NORM_EPS, s)) {
                set_err(error, error_size, "prefill DSA idx ln failed L%u", layer);
                return false;
            }
            pf_prof_end(w, nc5f_worker::PF_DSA_CORE, &pt);
            pf_prof_begin(w, &pt);
            if (!static_gemm_chunk_bf16(w, lw.indexer_q_b, w->dsa_idx_q, w->dsa_q_ln, T, s) ||
                !nc5f_rocm_f32_gemm_chunk_bf16_in(w->dsa_idx_w, lw.indexer_proj, w->x_bf16, T,
                                                  NC5F_DSA_INDEXER_HEADS, NC5F_HIDDEN_SIZE, s)) {
                set_err(error, error_size, "prefill DSA indexer proj failed L%u", layer);
                return false;
            }
            pf_prof_end(w, nc5f_worker::PF_DSA_GEMM, &pt);
            pf_prof_begin(w, &pt);
            if (!nc5f_rocm_dsa_indexer_top_k_batch_paged(
                    w->dsa_topk_idx, w->dsa_idx_scores, w->max_context, w->dsa_idx_score_batch,
                    w->dsa_idx_q, w->dsa_idx_k[di], w->dsa_idx_w,
                    w->seq_pos, T, NC5F_DSA_INDEXER_TOP_K, bt_d, s)) {
                set_err(error, error_size, "prefill DSA indexer topk_batch failed L%u", layer);
                return false;
            }
            if (w->dsa_trace_cb) {
                const size_t n_elems = static_cast<size_t>(T) * NC5F_DSA_INDEXER_TOP_K;
                if (w->dsa_trace_host.size() < n_elems) w->dsa_trace_host.resize(n_elems);
                if (hipMemcpyAsync(w->dsa_trace_host.data(), w->dsa_topk_idx,
                                   n_elems * sizeof(int32_t), hipMemcpyDeviceToHost, s) == hipSuccess &&
                    hipStreamSynchronize(s) == hipSuccess) {
                    w->dsa_trace_cb(w->dsa_trace_user, 1u, di, w->seq_pos, T,
                                    w->dsa_trace_host.data(), NC5F_DSA_INDEXER_TOP_K);
                }
            }
            pf_prof_end(w, nc5f_worker::PF_DSA_CORE, &pt);
        }
        pf_prof_begin(w, &pt);
        if (!nc5f_rocm_dsa_mqa_prefill_paged_bf16(w->dsa_attn_val, w->dsa_q,
                                                  w->dsa_k_cache[di], w->dsa_v_cache[di],
                                                  need_indexer ? w->dsa_topk_idx : nullptr,
                                                  w->seq_pos, T, NC5F_DSA_INDEXER_TOP_K, bt_d, s)) {
            set_err(error, error_size, "prefill DSA MQA failed L%u", layer);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_DSA_CORE, &pt);
        pf_prof_begin(w, &pt);
        if (!static_gemm_chunk_bf16(w, lw.attn_output, w->attn_out_bf16, w->dsa_attn_val, T, s)) {
            set_err(error, error_size, "prefill DSA out failed L%u", layer);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_DSA_GEMM, &pt);
    }

    pf_prof_begin(w, &pt);
    if (!nc5f_rocm_hc_write_bf16_batch(w->streams_f32, lw.hc_attn_mix, lw.hc_attn_write,
                                       w->attn_out_bf16, T, NC5F_HIDDEN_SIZE, s)) {
        set_err(error, error_size, "prefill attn hc_write failed L%u", layer);
        return false;
    }
    pf_prof_end(w, nc5f_layer_is_gdp(layer) ? nc5f_worker::PF_GDP_GEMM : nc5f_worker::PF_DSA_GEMM, &pt);
    return true;
}

static bool run_wmma_moe_batch(nc5f_worker              *w,
                               const ergo_wmma_moe_item *items,
                               uint32_t                  n_exp,
                               uint32_t                  max_m)
{
    if (n_exp == 0u) return true;
    return ergo_rocm_mxfp4_wmma_moe_batch(
        w->exp_inter_bf16, w->latent_accum_f32, w->expert_pool, w->latent_in_bf16,
        w->prefill_tok_idx_d, w->prefill_dst_slot_d, w->prefill_wt_d,
        items, n_exp, max_m,
        NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE,
        NC5F_EXPERT_TOTAL_BYTES,
        NC5F_EXPERT_UP_PACKED_BYTES,
        NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES,
        NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES + NC5F_EXPERT_DOWN_PACKED_BYTES,
        NC5F_RELU_CLAMP, w->stream);
}

static uint32_t build_chunk_experts(nc5f_worker *w,
                                    uint32_t     T,
                                    ChunkExpert *uniq,
                                    uint16_t    *uniq_ids)
{
    uint32_t counts[NC5F_ROUTED_EXPERTS_PER_LAYER]{};
    for (uint32_t i = 0u; i < T * NC5F_EXPERTS_PER_TOKEN; ++i) {
        counts[w->top10_ids_h[i]]++;
    }
    uint32_t n_uniq = 0u;
    for (uint32_t e = 0u; e < NC5F_ROUTED_EXPERTS_PER_LAYER; ++e) {
        if (counts[e] > 0u) {
            uniq[n_uniq].expert_id = static_cast<uint16_t>(e);
            uniq[n_uniq].count = counts[e];
            uniq[n_uniq].offset = 0u;
            n_uniq++;
        }
    }
    qsort(uniq, n_uniq, sizeof(ChunkExpert), cmp_chunk_expert_desc);

    uint32_t exp_to_u[NC5F_ROUTED_EXPERTS_PER_LAYER];
    uint32_t cursor[NC5F_ROUTED_EXPERTS_PER_LAYER];
    uint32_t off = 0u;
    for (uint32_t u = 0u; u < n_uniq; ++u) {
        uniq[u].offset = off;
        uniq_ids[u] = uniq[u].expert_id;
        exp_to_u[uniq[u].expert_id] = u;
        cursor[u] = off;
        off += uniq[u].count;
    }

    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < NC5F_EXPERTS_PER_TOKEN; ++k) {
            const uint32_t flat = t * NC5F_EXPERTS_PER_TOKEN + k;
            const uint32_t u = exp_to_u[w->top10_ids_h[flat]];
            const uint32_t dst = cursor[u]++;
            w->prefill_tok_idx_h[dst] = t;
            w->prefill_dst_slot_h[dst] = flat;
            w->prefill_wt_h[dst] = w->top10_w_h[flat];
        }
    }
    return n_uniq;
}

struct PrefillMissItem {
    uint32_t          uniq_idx;
    uint32_t          admit_slot;  /* ERGO_EXPERT_CACHE_NO_SLOT -> use dedicated scratch slot */
    bool              is_mzg2;
    nc5f_mzg2_span    msp;
    nc5f_expert_spans esp;
    uint64_t          sort_key;
};

static int cmp_prefill_miss_lba(const void *a, const void *b)
{
    const PrefillMissItem *ma = static_cast<const PrefillMissItem *>(a);
    const PrefillMissItem *mb = static_cast<const PrefillMissItem *>(b);
    if (ma->sort_key < mb->sort_key) return -1;
    if (ma->sort_key > mb->sort_key) return 1;
    return (ma->uniq_idx < mb->uniq_idx) ? -1 : 1;
}

static bool submit_prefill_miss_ring(nc5f_worker           *w,
                                     const ChunkExpert     *uniq,
                                     const PrefillMissItem *items,
                                     uint32_t              *next_miss_io,
                                     uint32_t               n_miss,
                                     const uint32_t        *free_slots,
                                     uint32_t               n_free,
                                     PendingMiss           *misses,
                                     uint8_t               *slot_state,
                                     uint32_t              *io_inflight_sqes,
                                     nc5f_step_stats       *stats,
                                     char                  *error,
                                     size_t                 error_size)
{
    k3_io_request reqs[kStagingSlots * 2u];
    uint64_t boffs[kStagingSlots * 2u];
    uint16_t n_req = 0u;

    for (uint32_t i = 0u; i < n_free && *next_miss_io < n_miss; ++i) {
        const uint32_t sl = free_slots[i];
        const uint32_t mi = (*next_miss_io)++;
        const PrefillMissItem &it = items[mi];
        PendingMiss &pm = misses[sl];
        pm = {};
        pm.uniq_idx = it.uniq_idx;
        pm.miss_global_idx = mi;
        pm.expert_id = uniq[it.uniq_idx].expert_id;
        pm.dst_slot = (it.admit_slot != ERGO_EXPERT_CACHE_NO_SLOT)
                          ? it.admit_slot
                          : (w->total_cache_slots + sl);
        pm.staging_idx = sl;
        pm.is_mzg2 = it.is_mzg2;

        if (it.is_mzg2) {
            pm.mzg2_bytes = it.msp.bytes;
            stats->mzg2_misses++;
            if (it.msp.mirror_fd >= 0 && it.msp.split_bytes > 0u && it.msp.split_bytes < it.msp.bytes) {
                pm.expected_sqes = 2u;
                pm.min_bytes[0] = it.msp.split_bytes;
                pm.min_bytes[1] = it.msp.bytes - it.msp.split_bytes;
                reqs[n_req] = { it.msp.direct_fd, it.msp.offset, it.msp.split_bytes,
                                static_cast<uint16_t>(sl * 2u), (static_cast<uint64_t>(sl) << 1) | 0u };
                boffs[n_req++] = 0u;
                reqs[n_req] = { it.msp.mirror_fd, it.msp.offset + it.msp.split_bytes, it.msp.bytes - it.msp.split_bytes,
                                static_cast<uint16_t>(sl * 2u + 1u), (static_cast<uint64_t>(sl) << 1) | 1u };
                boffs[n_req++] = it.msp.split_bytes;
            } else {
                pm.expected_sqes = 1u;
                pm.min_bytes[0] = it.msp.bytes;
                pm.min_bytes[1] = 0u;
                reqs[n_req] = { it.msp.direct_fd, it.msp.offset, it.msp.bytes,
                                static_cast<uint16_t>(sl * 2u), (static_cast<uint64_t>(sl) << 1) | 0u };
                boffs[n_req++] = 0u;
            }
        } else {
            pm.expected_sqes = 2u;
            stats->raw_misses++;
            const uint64_t up_al = it.esp.up_offset & ~UINT64_C(4095);
            pm.raw_up_pad = it.esp.up_offset - up_al;
            const uint64_t up_len = align_up(pm.raw_up_pad + it.esp.up_bytes, 4096u);
            pm.min_bytes[0] = static_cast<uint32_t>(pm.raw_up_pad + it.esp.up_bytes);
            const uint64_t dn_al = it.esp.down_offset & ~UINT64_C(4095);
            pm.raw_dn_pad = it.esp.down_offset - dn_al;
            const uint64_t dn_len = align_up(pm.raw_dn_pad + it.esp.down_bytes, 4096u);
            pm.min_bytes[1] = static_cast<uint32_t>(pm.raw_dn_pad + it.esp.down_bytes);

            reqs[n_req] = { (it.esp.up_direct_fd >= 0) ? it.esp.up_direct_fd : it.esp.up_fd, up_al,
                            static_cast<uint32_t>(up_len), static_cast<uint16_t>(sl * 2u),
                            (static_cast<uint64_t>(sl) << 1) | 0u };
            boffs[n_req++] = 0u;
            reqs[n_req] = { (it.esp.down_direct_fd >= 0) ? it.esp.down_direct_fd : it.esp.down_fd, dn_al,
                            static_cast<uint32_t>(dn_len), static_cast<uint16_t>(sl * 2u + 1u),
                            (static_cast<uint64_t>(sl) << 1) | 1u };
            boffs[n_req++] = kRawSubCap;
        }
        slot_state[sl] = 1u; /* IO_INFLIGHT */
        *io_inflight_sqes += pm.expected_sqes;
    }
    if (n_req > 0u) {
        if (!k3_io_uring_submit_batch_at(w->ring, reqs, boffs, n_req, error, error_size)) return false;
    }
    return true;
}

static bool launch_chunk_miss_slots_gpu_ring(nc5f_worker       *w,
                                             uint32_t           layer,
                                             const ChunkExpert *uniq,
                                             const PendingMiss *misses,
                                             const uint32_t    *slots,
                                             uint32_t           count,
                                             char              *error,
                                             size_t             error_size)
{
    const uint32_t moe_idx = static_cast<uint32_t>(nc5f_layer_moe_index(layer));
    nc5f_mzg2_batch_item mzg2_batch[kStagingSlots];
    uint32_t n_mzg2 = 0u;

    /* Every slot (admitted OR dedicated scratch total_cache_slots + sl) has a unique
     * destination address -> decode ALL ready misses in ONE 2D MZG2 batch! */
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t sl = slots[i];
        const PendingMiss &pm = misses[sl];
        uint8_t *dst = w->expert_pool + static_cast<uint64_t>(pm.dst_slot) * NC5F_EXPERT_TOTAL_BYTES;
        if (pm.is_mzg2) {
            nc5f_mzg2_batch_item &bi = mzg2_batch[n_mzg2++];
            bi.layer = layer;
            bi.expert = pm.expert_id;
            bi.block_host = w->stage_host[sl];
            bi.block_device = w->stage_dev[sl];
            bi.block_bytes = pm.mzg2_bytes;
            bi.destination = dst;
            bi.error_device = w->mzg2_err_d + moe_idx * NC5F_ROUTED_EXPERTS_PER_LAYER + pm.miss_global_idx;
        } else {
            const uint8_t *dev_base = static_cast<const uint8_t *>(w->stage_dev[sl]);
            if (!nc5f_rocm_gguf_mxfp4_unpack_ocp(dst, dev_base + pm.raw_up_pad,
                                                 dev_base + kRawSubCap + pm.raw_dn_pad, w->stream)) {
                set_err(error, error_size, "prefill raw unpack failed L%u E%u", layer, pm.expert_id);
                return false;
            }
        }
    }

    if (n_mzg2 > 0u) {
        struct timespec pt;
        pf_prof_begin(w, &pt);
        if (!nc5f_mzg2_store_launch_batch(w->mzg2, mzg2_batch, n_mzg2, w->stream, error, error_size)) {
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_MZG2_DEC, &pt);
    }

    /* Admitted misses are done reading stage_host[sl] as soon as MZG2/raw decode finishes:
     * record stage_ev[sl] EARLY (before MoE compute) so NVMe staging slots recycle 5x faster! */
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t sl = slots[i];
        if (misses[sl].dst_slot < w->total_cache_slots) {
            if (hipEventRecord(w->stage_ev[sl], w->stream) != hipSuccess) {
                set_err(error, error_size, "prefill early stage_ev record failed L%u", layer);
                return false;
            }
        }
    }

    /* Execute count=1..4 misses in fused mxfp4_multi_hit batches, then count>=5 via WMMA. */
    nc5f_hit_expert_desc mp[kStagingSlots];
    for (uint32_t b_cnt = 1u; b_cnt <= kMaxBatch; ++b_cnt) {
        uint32_t n_b = 0u, inter_off = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const PendingMiss &pm = misses[slots[i]];
            const ChunkExpert &ce = uniq[pm.uniq_idx];
            if (ce.count != b_cnt) continue;
            nc5f_hit_expert_desc &hd = mp[n_b++];
            hd.slot = pm.dst_slot;
            hd.inter_offset = inter_off;
            hd.count = b_cnt;
            hd.pad0 = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < b_cnt) {
                    const uint32_t sf = w->prefill_dst_slot_h[ce.offset + j];
                    hd.tok_idx[j]  = sf / NC5F_EXPERTS_PER_TOKEN;
                    hd.dst_slot[j] = sf;
                    hd.weight[j]   = w->prefill_wt_h[ce.offset + j];
                } else {
                    hd.tok_idx[j] = 0u; hd.dst_slot[j] = 0u; hd.weight[j] = 0.0f;
                }
            }
            inter_off += b_cnt;
        }
        if (n_b > 0u) {
            struct timespec pt;
            pf_prof_begin(w, &pt);
            const bool ok = nc5f_rocm_mxfp4_multi_hit(w->exp_inter_bf16, w->latent_accum_f32, w->expert_pool,
                                                      w->latent_in_bf16, mp, b_cnt, n_b, w->stream);
            pf_prof_end(w, nc5f_worker::PF_MOE_MULTI, &pt);
            if (w->pf_prof_detail) w->pf_multi_experts += n_b;
            if (!ok) {
                set_err(error, error_size, "prefill pass-2 multi-hit failed L%u Bexp=%u", layer, b_cnt);
                return false;
            }
        }
    }
    /* Execute count>=5 misses in 2D-batched fused WMMA buckets: [5..16], [17..32], [33..64], [>=65]. */
    static constexpr uint32_t kWmmaLo[4] = { 5u, 17u, 33u, 65u };
    static constexpr uint32_t kWmmaHi[4] = { 16u, 32u, 64u, UINT32_MAX };
    ergo_wmma_moe_item wb[ERGO_WMMA_MOE_MAX_BATCH];
    for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
        uint32_t n_w = 0u, inter_off = 0u, max_m = 0u;
        auto flush_wb = [&]() -> bool {
            if (n_w == 0u) return true;
            struct timespec pt;
            pf_prof_begin(w, &pt);
            const bool ok = run_wmma_moe_batch(w, wb, n_w, max_m);
            pf_prof_end(w, nc5f_worker::PF_MOE_WMMA, &pt);
            if (w->pf_prof_detail) w->pf_wmma_experts += n_w;
            n_w = 0u; inter_off = 0u; max_m = 0u;
            return ok;
        };
        for (uint32_t i = 0u; i < count; ++i) {
            const PendingMiss &pm = misses[slots[i]];
            const ChunkExpert &ce = uniq[pm.uniq_idx];
            if (ce.count < kWmmaLo[bkt] || ce.count > kWmmaHi[bkt]) continue;
            if (n_w == ERGO_WMMA_MOE_MAX_BATCH || inter_off + ce.count > w->exp_inter_cap) {
                if (!flush_wb()) {
                    set_err(error, error_size, "prefill pass-2 wmma batch failed L%u bkt=%u", layer, bkt);
                    return false;
                }
            }
            ergo_wmma_moe_item &it = wb[n_w++];
            it.slot = pm.dst_slot;
            it.count = ce.count;
            it.assign_off = ce.offset;
            it.inter_off = inter_off;
            inter_off += ce.count;
            if (ce.count > max_m) max_m = ce.count;
        }
        if (!flush_wb()) {
            set_err(error, error_size, "prefill pass-2 wmma batch failed L%u bkt=%u", layer, bkt);
            return false;
        }
    }
    /* Scratch misses reuse expert_pool[total_cache_slots + sl], so record stage_ev AFTER MoE compute. */
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t sl = slots[i];
        if (misses[sl].dst_slot >= w->total_cache_slots) {
            if (hipEventRecord(w->stage_ev[sl], w->stream) != hipSuccess) {
                set_err(error, error_size, "prefill scratch stage_ev record failed L%u", layer);
                return false;
            }
        }
    }
    return true;
}

static void drain_remaining_ring_sqes(nc5f_worker *w, uint32_t io_inflight_sqes)
{
    char derr[128];
    while (io_inflight_sqes > 0u) {
        k3_io_completion comps[kStagingSlots * 2u];
        uint16_t got = 0u;
        if (!k3_io_uring_wait(w->ring, comps, kStagingSlots * 2u, &got, derr, sizeof derr) || got == 0u) break;
        io_inflight_sqes = (got >= io_inflight_sqes) ? 0u : (io_inflight_sqes - got);
    }
}

static bool run_mtp_kv_only_chunk(nc5f_worker *w, uint32_t T, uint32_t pos0,
                                  const uint16_t *embd_dev_opt, char *error, size_t error_size)
{
    MtpLayer &m = w->mtp;
    hipStream_t s = w->stream;
    const float *h_prev0 = (pos0 == 0u) ? nullptr : m.pending_h_f32;
    const bool concat_ok = embd_dev_opt
        ? nc5f_rocm_mtp_concat_enorm_hnorm_from_embd(m.eh_bf16, embd_dev_opt,
                                                     h_prev0, w->h_final_f32, m.enorm, m.hnorm,
                                                     T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)
        : nc5f_rocm_mtp_concat_enorm_hnorm_chunk_bf16(m.eh_bf16, w->token_embd_bf16, w->prefill_tids_d,
                                                      h_prev0, w->h_final_f32, m.enorm, m.hnorm,
                                                      T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s);
    if (!concat_ok ||
        !static_gemm_chunk_bf16(w, m.eh_proj, w->x_bf16, m.eh_bf16, T, s) ||
        !nc5f_rocm_rmsnorm_bf16_chunk(w->ffn_out_bf16, w->x_bf16, m.attn_norm,
                                      T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
        !static_gemm_chunk_bf16(w, m.attn_k, w->dsa_k, w->ffn_out_bf16, T, s) ||
        !static_gemm_chunk_bf16(w, m.attn_v, w->dsa_v, w->ffn_out_bf16, T, s) ||
        !static_gemm_chunk_bf16(w, m.indexer_k, w->dsa_idx_k_raw, w->ffn_out_bf16, T, s) ||
        !nc5f_rocm_dsa_kv_append_chunk_paged(m.k_cache, m.v_cache, m.idx_k,
                                             w->dsa_k, w->dsa_v, w->dsa_idx_k_raw,
                                             m.indexer_k_norm_w, m.indexer_k_norm_b,
                                             pos0, T, NC5F_LAYER_NORM_EPS, active_bt_d(w), s) ||
        hipMemcpyAsync(m.pending_h_f32,
                       w->h_final_f32 + static_cast<uint64_t>(T - 1u) * NC5F_HIDDEN_SIZE,
                       NC5F_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToDevice, s) != hipSuccess) {
        set_err(error, error_size, "batched MTP KV catch-up failed pos0=%u T=%u", pos0, T);
        return false;
    }
    m.kv_pos = pos0 + T;
    active_slot(w).mtp_kv_pos = m.kv_pos;
    return true;
}

static bool run_prefill_chunk_internal(nc5f_worker           *w,
                                       const uint32_t        *token_ids,
                                       const uint16_t *const *embd_overrides_opt,
                                       uint32_t               T,
                                       bool                   compute_last_logits,
                                       uint32_t              *out_last_id,
                                       float                 *out_last_logit,
                                       nc5f_step_stats       *stats_out,
                                       char                  *error,
                                       size_t                 error_size)
{
    if (w->seq_pos + T > w->max_context) {
        set_err(error, error_size, "prefill chunk exceeds max_context=%u", w->max_context);
        return false;
    }
    if (!ensure_active_slot_writable(w, w->seq_pos, w->seq_pos + T, error, error_size)) {
        return false;
    }
    for (uint32_t t = 0u; t < T; ++t) {
        if (token_ids[t] >= NC5F_VOCAB_SIZE) {
            set_err(error, error_size, "invalid prefill token_id[%u]=%u", t, token_ids[t]);
            return false;
        }
        w->prefill_tids_h[t] = token_ids[t];
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    nc5f_step_stats st{};
    hipStream_t s = w->stream;
    const uint32_t pos0 = w->seq_pos;

    /* Only zero MZG2 error slots for layers that actually have misses (skip 100 KB memset on all-hit steps). */

    bool has_override = false;
    if (embd_overrides_opt) {
        for (uint32_t t = 0u; t < T; ++t) {
            if (embd_overrides_opt[t] != nullptr) { has_override = true; break; }
        }
    }
    const uint16_t *chunk_embd_dev = nullptr;
    if (w->disk_embed) {
        const size_t row_bytes = static_cast<size_t>(NC5F_HIDDEN_SIZE) * sizeof(uint16_t);
        for (uint32_t t = 0u; t < T; ++t) {
            uint16_t *dst_row = w->disk_embd_h + static_cast<uint64_t>(t) * NC5F_HIDDEN_SIZE;
            if (embd_overrides_opt && embd_overrides_opt[t] != nullptr) {
                memcpy(dst_row, embd_overrides_opt[t], row_bytes);
            } else {
                const uint64_t off = w->token_embd_offset + static_cast<uint64_t>(token_ids[t]) * row_bytes;
                if (!nc5f_gguf_pread_shard(&w->gguf, w->token_embd_shard, off, dst_row, row_bytes, error, error_size)) {
                    return false;
                }
            }
        }
        chunk_embd_dev = w->disk_embd_d;
        if (!nc5f_rocm_embed_init_hc_from_embd(w->streams_f32, chunk_embd_dev,
                                               T, NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "prefill embed_init_hc_from_embd failed");
            return false;
        }
    } else if (has_override) {
        if (!w->vision_chunk_embd_bf16) {
            if (hipMalloc(&w->vision_chunk_embd_bf16,
                          static_cast<size_t>(w->chunk_cap) * NC5F_HIDDEN_SIZE * sizeof(uint16_t)) != hipSuccess) {
                set_err(error, error_size, "OOM allocating vision_chunk_embd_bf16");
                return false;
            }
        }
        const size_t row_bytes = NC5F_HIDDEN_SIZE * sizeof(uint16_t);
        for (uint32_t t = 0u; t < T; ++t) {
            uint16_t *dst_row = w->vision_chunk_embd_bf16 + static_cast<uint64_t>(t) * NC5F_HIDDEN_SIZE;
            if (embd_overrides_opt[t] != nullptr) {
                if (hipMemcpyAsync(dst_row, embd_overrides_opt[t], row_bytes,
                                   hipMemcpyHostToDevice, s) != hipSuccess) {
                    set_err(error, error_size, "vision embd override H2D failed");
                    return false;
                }
            } else {
                const uint16_t *src_row = w->token_embd_bf16 + static_cast<uint64_t>(token_ids[t]) * NC5F_HIDDEN_SIZE;
                if (hipMemcpyAsync(dst_row, src_row, row_bytes,
                                   hipMemcpyDeviceToDevice, s) != hipSuccess) {
                    set_err(error, error_size, "text embd D2D failed");
                    return false;
                }
            }
        }
        chunk_embd_dev = w->vision_chunk_embd_bf16;
        if (!nc5f_rocm_embed_init_hc_from_embd(w->streams_f32, chunk_embd_dev,
                                               T, NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "prefill embed_init_hc_from_embd failed");
            return false;
        }
    } else if (!nc5f_rocm_embed_init_hc_chunk(w->streams_f32, w->token_embd_bf16, w->prefill_tids_d,
                                              T, NC5F_HIDDEN_SIZE, s)) {
        set_err(error, error_size, "prefill embed_init_hc_chunk failed");
        return false;
    }

    /* Bounded prefill decay: keep globally hot experts pinned across chunks on tight caches
     * (e.g. half_life=16 with T=64..1024) while ranking in-chunk frequency + gentle 2:1
     * recency toward chunk end on the exact same score scale as decode (+1.0/step). */
    const double pf_hl = ergo_expert_cache_get_half_life(w->cache);
    const double hl_eff = (pf_hl > 0.0) ? pf_hl : 32.0;
    uint32_t pf_epoch_steps = (T <= 64u) ? 1u : ((T <= 256u) ? 2u : 4u);
    if (pf_epoch_steps > T) pf_epoch_steps = T;
    const uint32_t max_steps = (hl_eff >= 4.0) ? static_cast<uint32_t>(hl_eff * 0.25) : 1u;
    if (pf_epoch_steps > max_steps) pf_epoch_steps = max_steps;
    ergo_expert_cache_advance_prefill_epoch(w->cache, pf_epoch_steps);

    const double pf_decay = (T > 1u) ? pow(0.5, 1.0 / static_cast<double>(T - 1u)) : 1.0;
    double pf_w_sum = 0.0;
    {
        double tw = 1.0;
        for (uint32_t rev = 0u; rev < T; ++rev) { pf_w_sum += tw; tw *= pf_decay; }
    }
    const double pf_tok_w_init = static_cast<double>(pf_epoch_steps) / (pf_w_sum > 0.0 ? pf_w_sum : 1.0);
    double chunk_plan_cpu_ms = 0.0;
    double chunk_ev_wait_ms = 0.0;
    uint64_t chunk_admits = 0u;

    for (uint32_t l = 0u; l < NC5F_LAYER_COUNT; ++l) {
        const LayerWeights &lw = w->layers[l];

        if (nc5f_layer_is_no_ffn(l)) {
            if (!run_attention_block_chunk(w, l, T, error, error_size)) return false;
            continue;
        }
        if (nc5f_layer_is_dense_ffn(l)) {
            if (!run_attention_block_chunk(w, l, T, error, error_size)) return false;
            struct timespec pt;
            pf_prof_begin(w, &pt);
            if (!nc5f_rocm_hc_read_rmsnorm_batch(w->x_bf16, nullptr, w->streams_f32,
                                                 lw.hc_ffn_read, lw.ffn_norm, T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
                !static_gemm_chunk_bf16(w, lw.ffn_up, w->dense_inter_bf16, w->x_bf16, T, s) ||
                !nc5f_rocm_relu2_clamp16_bf16(w->dense_inter_bf16, T * NC5F_DENSE_INTERMEDIATE_SIZE, NC5F_RELU_CLAMP, s) ||
                !static_gemm_chunk_bf16(w, lw.ffn_down, w->ffn_out_bf16, w->dense_inter_bf16, T, s) ||
                !nc5f_rocm_hc_write_bf16_batch(w->streams_f32, lw.hc_ffn_mix, lw.hc_ffn_write,
                                               w->ffn_out_bf16, T, NC5F_HIDDEN_SIZE, s)) {
                set_err(error, error_size, "prefill dense FFN failed L%u", l);
                return false;
            }
            pf_prof_end(w, nc5f_worker::PF_DENSE_FFN, &pt);
            continue;
        }

        const uint16_t moe_idx = static_cast<uint16_t>(nc5f_layer_moe_index(l));
        struct timespec pt;
        pf_prof_begin(w, &pt);
        if (!nc5f_rocm_hc_read_rmsnorm_batch(w->shortcut_bf16, nullptr, w->streams_f32,
                                             lw.hc_moe_read, lw.ffn_pre_exp_norm, T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
            !nc5f_rocm_f32_gemm_chunk_bf16_in(w->router_logits_f32, lw.ffn_gate_inp, w->shortcut_bf16,
                                              T, NC5F_ROUTED_EXPERTS_PER_LAYER, NC5F_HIDDEN_SIZE, s) ||
            !nc5f_rocm_router_top10_batch(w->top10_ids_d, w->top10_w_d, w->router_logits_f32, lw.exp_probs_b,
                                          T, NC5F_ROUTED_EXPERTS_PER_LAYER, NC5F_EXPERTS_PER_TOKEN, NC5F_EXPERT_WEIGHTS_SCALE, s) ||
            hipEventRecord(w->router_ev, s) != hipSuccess) {
            set_err(error, error_size, "prefill router failed L%u", l);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_ROUTER, &pt);
        /* Hoist router-independent Shortcut-MoE work BEFORE router_ev sync so the GPU
         * stays 100% busy executing latent_down + attention + shared_ffn while CPU plans misses! */
        pf_prof_begin(w, &pt);
        if (!static_gemm_chunk_bf16(w, lw.ffn_latent_down, w->latent_in_bf16, w->shortcut_bf16, T, s)) {
            set_err(error, error_size, "prefill latent_down failed L%u", l);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_LATENT_DN, &pt);
        if (!run_attention_block_chunk(w, l, T, error, error_size)) {
            return false;
        }
        pf_prof_begin(w, &pt);
        if (!nc5f_rocm_hc_read_rmsnorm_batch(w->x_bf16, nullptr, w->streams_f32,
                                             lw.hc_ffn_read, lw.ffn_norm, T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s) ||
            !static_gemm_chunk_bf16(w, lw.ffn_up_shexp, w->exp_inter_bf16, w->x_bf16, T, s) ||
            !nc5f_rocm_relu2_clamp16_bf16(w->exp_inter_bf16, T * NC5F_SHARED_INTERMEDIATE_SIZE, NC5F_RELU_CLAMP, s) ||
            !static_gemm_chunk_bf16(w, lw.ffn_down_shexp, w->shared_out_bf16, w->exp_inter_bf16, T, s)) {
            set_err(error, error_size, "prefill shared_ffn failed L%u", l);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_SHARED_FFN, &pt);

        struct timespec r0, r1;
        clock_gettime(CLOCK_MONOTONIC, &r0);
        if (hipEventSynchronize(w->router_ev) != hipSuccess) {
            set_err(error, error_size, "prefill router_ev sync failed L%u", l);
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &r1);
        st.router_sync_ms += elapsed_ms(r0, r1);

        struct timespec p0, p1;
        clock_gettime(CLOCK_MONOTONIC, &p0);
        ChunkExpert uniq[NC5F_ROUTED_EXPERTS_PER_LAYER];
        uint16_t uniq_ids[NC5F_ROUTED_EXPERTS_PER_LAYER];
        const uint32_t n_uniq = build_chunk_experts(w, T, uniq, uniq_ids);
        st.unique_experts += n_uniq;

        /* Recency-weighted prefill-warm scores + protect_mask for all hit experts of this layer. */
        double expert_scores[NC5F_ROUTED_EXPERTS_PER_LAYER]{};
        uint8_t protect_mask[NC5F_ROUTED_EXPERTS_PER_LAYER]{};
        uint32_t warm_admit[NC5F_ROUTED_EXPERTS_PER_LAYER];
        double tok_w = pf_tok_w_init;
        for (uint32_t rev = 0u; rev < T; ++rev) {
            const uint32_t t = T - 1u - rev;
            const uint16_t *row_ids = w->top10_ids_h + static_cast<size_t>(t) * NC5F_EXPERTS_PER_TOKEN;
            for (uint32_t k = 0u; k < NC5F_EXPERTS_PER_TOKEN; ++k) {
                const uint16_t eid = row_ids[k];
                expert_scores[eid] += tok_w;
                protect_mask[eid] = 1u;
            }
            tok_w *= pf_decay;
        }

        uint32_t hit_slot_of[NC5F_ROUTED_EXPERTS_PER_LAYER];
        for (uint32_t u = 0u; u < n_uniq; ++u) {
            hit_slot_of[u] = ergo_expert_cache_lookup(w->cache, moe_idx, uniq[u].expert_id);
        }
        if (!ergo_expert_cache_plan_prefill_warm(w->cache, moe_idx, expert_scores,
                                                 NC5F_ROUTED_EXPERTS_PER_LAYER, protect_mask,
                                                 warm_admit, error, error_size)) {
            return false;
        }

        PrefillMissItem miss_items[NC5F_ROUTED_EXPERTS_PER_LAYER];
        uint32_t n_miss = 0u;
        for (uint32_t u = 0u; u < n_uniq; ++u) {
            if (hit_slot_of[u] != ERGO_EXPERT_CACHE_NO_SLOT) {
                st.cache_hits++;
            } else {
                st.cache_misses++;
                PrefillMissItem &mi = miss_items[n_miss++];
                mi = {};
                mi.uniq_idx = u;
                mi.admit_slot = warm_admit[uniq[u].expert_id];
                if (mi.admit_slot != ERGO_EXPERT_CACHE_NO_SLOT) chunk_admits++;
                if (!w->force_raw_gguf && w->mzg2 &&
                    nc5f_mzg2_store_span(w->mzg2, l, uniq[u].expert_id, &mi.msp)) {
                    mi.is_mzg2 = true;
                    mi.sort_key = mi.msp.offset;
                } else {
                    if (!nc5f_resolve_expert_spans(&w->gguf, l, uniq[u].expert_id, &mi.esp, error, error_size)) {
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                    mi.is_mzg2 = false;
                    mi.sort_key = mi.esp.up_offset;
                }
            }
        }
        if (n_miss > 1u) {
            qsort(miss_items, n_miss, sizeof(PrefillMissItem), cmp_prefill_miss_lba);
        }

        /* Pre-pack resident Pass-1 hit experts into compact multi-hit & 2D-batched WMMA batches! */
        struct HitBatch {
            bool is_wmma;
            uint32_t b_cnt;   /* for multi-hit: Bexp (1..4); for wmma: max_m */
            uint32_t n_b;
            union {
                nc5f_hit_expert_desc descs[kStagingSlots];
                ergo_wmma_moe_item   wmma[ERGO_WMMA_MOE_MAX_BATCH];
            };
        };
        HitBatch hit_batches[NC5F_ROUTED_EXPERTS_PER_LAYER];
        uint32_t n_hit_batches = 0u;
        for (uint32_t b_cnt = 1u; b_cnt <= kMaxBatch; ++b_cnt) {
            HitBatch *cur = nullptr;
            uint32_t inter_off = 0u;
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                if (hit_slot_of[u] == ERGO_EXPERT_CACHE_NO_SLOT || uniq[u].count != b_cnt) continue;
                if (!cur || cur->n_b == kStagingSlots || inter_off + b_cnt > w->exp_inter_cap) {
                    cur = &hit_batches[n_hit_batches++];
                    cur->is_wmma = false;
                    cur->b_cnt = b_cnt;
                    cur->n_b = 0u;
                    inter_off = 0u;
                }
                nc5f_hit_expert_desc &hd = cur->descs[cur->n_b++];
                hd.slot = hit_slot_of[u];
                hd.inter_offset = inter_off;
                hd.count = b_cnt;
                hd.pad0 = 0u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j < b_cnt) {
                        const uint32_t sf = w->prefill_dst_slot_h[uniq[u].offset + j];
                        hd.tok_idx[j]  = sf / NC5F_EXPERTS_PER_TOKEN;
                        hd.dst_slot[j] = sf;
                        hd.weight[j]   = w->prefill_wt_h[uniq[u].offset + j];
                    } else {
                        hd.tok_idx[j] = 0u; hd.dst_slot[j] = 0u; hd.weight[j] = 0.0f;
                    }
                }
                inter_off += b_cnt;
            }
        }
        static constexpr uint32_t kHitWmmaLo[4] = { 5u, 17u, 33u, 65u };
        static constexpr uint32_t kHitWmmaHi[4] = { 16u, 32u, 64u, UINT32_MAX };
        for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
            HitBatch *cur = nullptr;
            uint32_t inter_off = 0u;
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                if (hit_slot_of[u] == ERGO_EXPERT_CACHE_NO_SLOT) continue;
                const uint32_t cnt = uniq[u].count;
                if (cnt < kHitWmmaLo[bkt] || cnt > kHitWmmaHi[bkt]) continue;
                if (!cur || cur->n_b == ERGO_WMMA_MOE_MAX_BATCH || inter_off + cnt > w->exp_inter_cap) {
                    cur = &hit_batches[n_hit_batches++];
                    cur->is_wmma = true;
                    cur->b_cnt = 0u; /* tracks max_m */
                    cur->n_b = 0u;
                    inter_off = 0u;
                }
                ergo_wmma_moe_item &it = cur->wmma[cur->n_b++];
                it.slot = hit_slot_of[u];
                it.count = cnt;
                it.assign_off = uniq[u].offset;
                it.inter_off = inter_off;
                inter_off += cnt;
                if (cnt > cur->b_cnt) cur->b_cnt = cnt;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &p1);
        chunk_plan_cpu_ms += elapsed_ms(p0, p1);

        auto launch_one_hit_batch = [&](uint32_t hi) -> bool {
            const HitBatch &hb = hit_batches[hi];
            struct timespec hpt;
            pf_prof_begin(w, &hpt);
            if (!hb.is_wmma) {
                const bool ok = nc5f_rocm_mxfp4_multi_hit(w->exp_inter_bf16, w->latent_accum_f32, w->expert_pool,
                                                          w->latent_in_bf16, hb.descs, hb.b_cnt, hb.n_b, s);
                pf_prof_end(w, nc5f_worker::PF_MOE_MULTI, &hpt);
                if (w->pf_prof_detail) w->pf_multi_experts += hb.n_b;
                return ok;
            }
            const bool ok = run_wmma_moe_batch(w, hb.wmma, hb.n_b, hb.b_cnt);
            pf_prof_end(w, nc5f_worker::PF_MOE_WMMA, &hpt);
            if (w->pf_prof_detail) w->pf_wmma_experts += hb.n_b;
            return ok;
        };

        /* Per-slot hipEvent ring + interleaved miss-first scheduler (zero hipStreamSynchronize stalls!). */
        uint32_t hit_cursor = 0u;
        if (n_miss > 0u) {
            memset(w->mzg2_err_h + static_cast<size_t>(moe_idx) * NC5F_ROUTED_EXPERTS_PER_LAYER, 0,
                   static_cast<size_t>(n_miss) * sizeof(uint32_t));
            PendingMiss misses[kStagingSlots];
            uint8_t slot_state[kStagingSlots]{}; /* 0=FREE, 1=IO_INFLIGHT, 2=GPU_INFLIGHT */
            uint64_t slot_seq[kStagingSlots]{};
            uint64_t launch_seq = 0u;
            for (uint32_t sl = 0u; sl < kStagingSlots; ++sl) {
                if (w->stage_ev_armed[sl]) {
                    if (hipEventQuery(w->stage_ev[sl]) == hipSuccess) {
                        w->stage_ev_armed[sl] = false;
                        slot_state[sl] = 0u;
                    } else {
                        slot_state[sl] = 2u;
                        slot_seq[sl] = 0u; /* from previous layer -> oldest */
                    }
                }
            }

            uint32_t next_miss = 0u;
            uint32_t misses_launched = 0u;
            uint32_t io_inflight_sqes = 0u;

            auto reclaim_and_refill = [&]() -> bool {
                uint32_t free_slots[kStagingSlots];
                uint32_t n_free = 0u;
                for (uint32_t sl = 0u; sl < kStagingSlots; ++sl) {
                    if (slot_state[sl] == 2u && hipEventQuery(w->stage_ev[sl]) == hipSuccess) {
                        w->stage_ev_armed[sl] = false;
                        slot_state[sl] = 0u;
                    }
                    if (slot_state[sl] == 0u) free_slots[n_free++] = sl;
                }
                if (n_free > 0u && next_miss < n_miss) {
                    if (!submit_prefill_miss_ring(w, uniq, miss_items, &next_miss, n_miss,
                                                  free_slots, n_free, misses, slot_state,
                                                  &io_inflight_sqes, &st, error, error_size)) {
                        return false;
                    }
                }
                return true;
            };

            if (!reclaim_and_refill()) {
                drain_remaining_ring_sqes(w, io_inflight_sqes);
                ergo_expert_cache_abort(w->cache);
                return false;
            }

            while (misses_launched < n_miss) {
                if (io_inflight_sqes == 0u) {
                    /* All 16 staging slots are GPU_INFLIGHT: wait on ONLY the oldest slot's event! */
                    uint32_t oldest_sl = kStagingSlots;
                    uint64_t oldest_seq = UINT64_MAX;
                    for (uint32_t sl = 0u; sl < kStagingSlots; ++sl) {
                        if (slot_state[sl] == 2u && slot_seq[sl] < oldest_seq) {
                            oldest_seq = slot_seq[sl];
                            oldest_sl = sl;
                        }
                    }
                    if (oldest_sl < kStagingSlots) {
                        struct timespec e0, e1;
                        clock_gettime(CLOCK_MONOTONIC, &e0);
                        if (hipEventSynchronize(w->stage_ev[oldest_sl]) != hipSuccess) {
                            ergo_expert_cache_abort(w->cache);
                            set_err(error, error_size, "prefill stage_ev sync failed L%u", l);
                            return false;
                        }
                        clock_gettime(CLOCK_MONOTONIC, &e1);
                        chunk_ev_wait_ms += elapsed_ms(e0, e1);
                        w->stage_ev_armed[oldest_sl] = false;
                        slot_state[oldest_sl] = 0u;
                    }
                    if (!reclaim_and_refill()) {
                        drain_remaining_ring_sqes(w, io_inflight_sqes);
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                    continue;
                }

                k3_io_completion comps[kStagingSlots * 2u];
                uint16_t got = 0u;
                struct timespec io0, io1;
                clock_gettime(CLOCK_MONOTONIC, &io0);
                if (!k3_io_uring_wait(w->ring, comps, kStagingSlots * 2u, &got, error, error_size)) {
                    drain_remaining_ring_sqes(w, io_inflight_sqes);
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                clock_gettime(CLOCK_MONOTONIC, &io1);
                st.io_wait_ms += elapsed_ms(io0, io1);
                io_inflight_sqes = (got >= io_inflight_sqes) ? 0u : (io_inflight_sqes - got);

                uint32_t ready_slots[kStagingSlots];
                uint32_t n_ready = 0u;
                for (uint16_t c = 0u; c < got; ++c) {
                    const uint32_t sl = static_cast<uint32_t>(comps[c].user_data >> 1);
                    const uint32_t part = static_cast<uint32_t>(comps[c].user_data & 1u);
                    PendingMiss &pm = misses[sl];
                    const uint32_t req_min = pm.min_bytes[part];
                    const bool short_or_err = (comps[c].result <= 0) ||
                                              (pm.is_mzg2 ? (static_cast<uint32_t>(comps[c].result) != req_min)
                                                          : (static_cast<uint32_t>(comps[c].result) < req_min));
                    if (short_or_err) {
                        drain_remaining_ring_sqes(w, io_inflight_sqes);
                        ergo_expert_cache_abort(w->cache);
                        set_err(error, error_size,
                                "short/failed prefill io_uring read L%u E%u part=%u res=%d need=%u",
                                l, pm.expert_id, part, comps[c].result, req_min);
                        return false;
                    }
                    if (++pm.done_sqes == pm.expected_sqes && !pm.launched) {
                        pm.launched = true;
                        ready_slots[n_ready++] = sl;
                    }
                }
                if (n_ready > 0u) {
                    if (!launch_chunk_miss_slots_gpu_ring(w, l, uniq, misses, ready_slots, n_ready, error, error_size)) {
                        drain_remaining_ring_sqes(w, io_inflight_sqes);
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                    ++launch_seq;
                    for (uint32_t i = 0u; i < n_ready; ++i) {
                        const uint32_t sl = ready_slots[i];
                        w->stage_ev_armed[sl] = true;
                        slot_state[sl] = 2u;
                        slot_seq[sl] = launch_seq;
                        misses_launched++;
                    }
                    /* Refill NVMe queue BEFORE launching an interleaved hit batch! */
                    if (!reclaim_and_refill()) {
                        drain_remaining_ring_sqes(w, io_inflight_sqes);
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                    if (hit_cursor < n_hit_batches && (io_inflight_sqes >= 2u || next_miss == n_miss)) {
                        if (!launch_one_hit_batch(hit_cursor++)) {
                            drain_remaining_ring_sqes(w, io_inflight_sqes);
                            ergo_expert_cache_abort(w->cache);
                            set_err(error, error_size, "prefill interleaved hit failed L%u", l);
                            return false;
                        }
                    }
                }
            }
        }
        while (hit_cursor < n_hit_batches) {
            if (!launch_one_hit_batch(hit_cursor++)) {
                ergo_expert_cache_abort(w->cache);
                set_err(error, error_size, "prefill pass-1 hit failed L%u", l);
                return false;
            }
        }
        if (!ergo_expert_cache_commit(w->cache, error, error_size)) return false;

        pf_prof_begin(w, &pt);
        if (!nc5f_rocm_sum10_rmsnorm_batch(w->latent_norm_bf16, w->latent_accum_f32, lw.ffn_routed_norm,
                                           T, NC5F_MOE_LATENT_SIZE, NC5F_EXPERTS_PER_TOKEN, NC5F_RMS_NORM_EPS, s) ||
            !static_gemm_chunk_bf16(w, lw.ffn_latent_up, w->ffn_out_bf16, w->latent_norm_bf16, T, s) ||
            !nc5f_rocm_hc_write_add2_bf16_batch(w->streams_f32, lw.hc_ffn_mix, lw.hc_ffn_write,
                                                w->ffn_out_bf16, w->shared_out_bf16, T, NC5F_HIDDEN_SIZE, s)) {
            set_err(error, error_size, "prefill MoE merge failed L%u", l);
            return false;
        }
        pf_prof_end(w, nc5f_worker::PF_MOE_MERGE, &pt);
    }

    if (compute_last_logits || w->mtp.loaded) {
        if (!nc5f_rocm_hc_read_rmsnorm_batch(w->x_bf16, w->mtp.loaded ? w->h_final_f32 : nullptr,
                                             w->streams_f32, w->hc_head_read_f32, w->output_norm_f32,
                                             T, NC5F_HIDDEN_SIZE, NC5F_RMS_NORM_EPS, s)) {
            set_err(error, error_size, "prefill final norm failed");
            return false;
        }
    }

    if (compute_last_logits) {
        const uint16_t *last_x = w->x_bf16 + static_cast<uint64_t>(T - 1u) * NC5F_HIDDEN_SIZE;
        if (!static_gemm_f32(w->output_head, w->logits_f32, last_x, 1u, s) ||
            !nc5f_rocm_argmax_f32(w->argmax_idx_d, w->argmax_val_d, w->logits_f32, NC5F_VOCAB_SIZE, s)) {
            set_err(error, error_size, "prefill lm_head/argmax failed");
            return false;
        }
        w->last_logits_row = 0u;
    }

    if (w->mtp.loaded) {
        struct timespec pt;
        pf_prof_begin(w, &pt);
        if (!run_mtp_kv_only_chunk(w, T, pos0, chunk_embd_dev, error, error_size)) return false;
        pf_prof_end(w, nc5f_worker::PF_MTP_KV, &pt);
    }

    struct timespec es0, es1;
    clock_gettime(CLOCK_MONOTONIC, &es0);
    if (hipStreamSynchronize(s) != hipSuccess) {
        set_err(error, error_size, "prefill chunk sync failed");
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &es1);
    memset(w->stage_ev_armed, 0, sizeof w->stage_ev_armed);

    if (w->pf_prof_enabled) {
        w->pf_prof_chunks++;
        w->pf_prof_tokens += T;
        w->pf_prof_hits += st.cache_hits;
        w->pf_prof_misses += st.cache_misses;
        w->pf_prof_admits += chunk_admits;
        w->pf_prof_router_sync_ms += st.router_sync_ms;
        w->pf_prof_plan_cpu_ms += chunk_plan_cpu_ms;
        w->pf_prof_io_wait_ms += st.io_wait_ms;
        w->pf_prof_ev_wait_ms += chunk_ev_wait_ms;
        w->pf_prof_end_sync_ms += elapsed_ms(es0, es1);
    }

    if (st.mzg2_misses > 0u) {
        for (uint32_t ei = 0u; ei < NC5F_MOE_LAYER_COUNT * NC5F_ROUTED_EXPERTS_PER_LAYER; ++ei) {
            if (w->mzg2_err_h[ei] != 0u) {
                const uint32_t flags = w->mzg2_err_h[ei];
                w->mzg2_err_h[ei] = 0u;
                set_err(error, error_size, "prefill MZG2 decode error_flags=0x%x slot=%u", flags, ei);
                return false;
            }
        }
    }

    if (compute_last_logits) {
        if (out_last_id) *out_last_id = w->argmax_idx_h[0];
        if (out_last_logit) *out_last_logit = w->argmax_val_h[0];
        st.next_token_id = w->argmax_idx_h[0];
        st.next_token_logit = w->argmax_val_h[0];
        w->last_logits_max = w->argmax_val_h[0];
    }

    w->seq_pos += T;
    w->last_batch_B = 0u;
    SessionSlot &sl = active_slot(w);
    sl.seq_pos = w->seq_pos;
    if (has_override) {
        sl.live_has_vision = true;
        bool all_covered = !sl.live_vision_untracked && !sl.registered_vision_spans.empty();
        for (uint32_t t = 0u; all_covered && t < T; ++t) {
            if (!embd_overrides_opt[t]) continue;
            const uint32_t abs_pos = pos0 + t;
            bool hit = false;
            for (const auto &sp : sl.registered_vision_spans) {
                if (abs_pos >= sp.start_pos && abs_pos < sp.start_pos + sp.n_tokens) {
                    hit = true;
                    break;
                }
            }
            if (!hit) all_covered = false;
        }
        if (all_covered) {
            for (uint32_t t = 0u; t < T; ++t) sl.live_tokens.push_back(token_ids[t]);
            sync_slot_live_vision_spans(sl, w->seq_pos);
        } else {
            sl.live_vision_untracked = true;
            sl.live_tokens.clear();
            sl.live_vision_spans.clear();
            sl.page_hashes.clear();
        }
    } else if (!sl.live_vision_untracked) {
        for (uint32_t t = 0u; t < T; ++t) sl.live_tokens.push_back(token_ids[t]);
        if (!sl.registered_vision_spans.empty()) sync_slot_live_vision_spans(sl, w->seq_pos);
    }
    if (const char *pe = getenv("NC5F_PROFILE"); pe && pe[0] == '1') {
        w->prof_enabled = true;
    }
    if (const char *pe = getenv("NC5F_PREFILL_PROFILE"); pe && (pe[0] == '1' || pe[0] == '2')) {
        w->pf_prof_enabled = true;
        if (pe[0] == '2') w->pf_prof_detail = true;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    st.total_ms = elapsed_ms(t0, t1);
    if (w->pf_prof_enabled) w->pf_prof_total_ms += st.total_ms;
    if (stats_out) *stats_out = st;
    return true;
}

extern "C" bool nc5f_worker_prefill_chunk_step(nc5f_worker           *w,
                                               const uint32_t        *chunk_ids,
                                               const uint16_t *const *chunk_embd_overrides_opt,
                                               uint32_t               chunk_len,
                                               bool                   is_last_chunk,
                                               uint32_t              *out_first_token,
                                               float                 *out_first_logit,
                                               nc5f_step_stats       *stats_out,
                                               char                  *error,
                                               size_t                 error_size)
{
    if (w) w->last_err_kv_exhausted = false;
    if (!w || !chunk_ids || chunk_len == 0u || chunk_len > w->chunk_cap) {
        set_err(error, error_size, "invalid nc5f_worker_prefill_chunk_step args (len=%u cap=%u)",
                chunk_len, w ? w->chunk_cap : 0u);
        return false;
    }
    const uint32_t base_pos = w->seq_pos;
    bool chunk_has_override = false;
    if (chunk_embd_overrides_opt) {
        for (uint32_t j = 0u; j < chunk_len; ++j) {
            if (chunk_embd_overrides_opt[j] != nullptr) { chunk_has_override = true; break; }
        }
    }
    uint32_t last_tok = 0u;
    float last_logit = 0.0f;
    nc5f_step_stats cst{};
    if (chunk_len > kMaxBatch || chunk_has_override) {
        if (!run_prefill_chunk_internal(w, chunk_ids, chunk_embd_overrides_opt, chunk_len,
                                        is_last_chunk, &last_tok, &last_logit, &cst, error, error_size)) {
            return false;
        }
    } else {
        uint32_t nids[kMaxBatch]{};
        float nlogs[kMaxBatch]{};
        if (!nc5f_worker_step_batch(w, chunk_ids, chunk_len, is_last_chunk, false,
                                    nids, nlogs, nullptr, &cst, error, error_size)) {
            return false;
        }
        if (is_last_chunk) {
            last_tok = nids[chunk_len - 1u];
            last_logit = nlogs[chunk_len - 1u];
        }
        if (w->mtp.loaded) {
            for (uint32_t j = 0u; j < chunk_len; ++j) {
                const uint32_t abs_pos = base_pos + j;
                const float *h_prev = nullptr;
                if (abs_pos == 0u) h_prev = nullptr;
                else if (j == 0u)  h_prev = w->mtp.pending_h_f32;
                else               h_prev = w->h_final_f32 + static_cast<uint64_t>(j - 1u) * NC5F_HIDDEN_SIZE;
                if (!run_mtp_step_internal(w, chunk_ids[j], h_prev, abs_pos, true,
                                           nullptr, nullptr, nullptr, error, error_size)) {
                    return false;
                }
            }
            if (hipMemcpyAsync(w->mtp.pending_h_f32,
                               w->h_final_f32 + static_cast<uint64_t>(chunk_len - 1u) * NC5F_HIDDEN_SIZE,
                               NC5F_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
                hipStreamSynchronize(w->stream) != hipSuccess) {
                set_err(error, error_size, "MTP prefill pending_h copy failed");
                return false;
            }
            w->mtp.kv_pos = base_pos + chunk_len;
            active_slot(w).mtp_kv_pos = w->mtp.kv_pos;
        }
    }
    if (!publish_completed_radix_pages(w, w->active_slot_id, error, error_size)) {
        return false;
    }
    if (out_first_token) *out_first_token = last_tok;
    if (out_first_logit) *out_first_logit = last_logit;
    if (stats_out) *stats_out = cst;
    return true;
}

extern "C" bool nc5f_worker_prefill_embd_ex(nc5f_worker              *w,
                                            const uint32_t           *prompt_ids,
                                            const uint16_t *const    *embd_overrides_opt,
                                            size_t                    n_prompt,
                                            bool                      use_batch,
                                            nc5f_prefill_progress_fn  on_chunk,
                                            void                     *on_chunk_ud,
                                            bool                     *cancelled_out,
                                            uint32_t                 *out_first_token,
                                            float                    *out_first_logit,
                                            nc5f_step_stats          *stats_out,
                                            char                     *error,
                                            size_t                    error_size)
{
    if (cancelled_out) *cancelled_out = false;
    if (!w || !prompt_ids || n_prompt == 0u) {
        set_err(error, error_size, "invalid nc5f_worker_prefill args");
        return false;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    nc5f_step_stats tot{};

    const uint32_t max_chunk = use_batch ? w->prefill_chunk_size : 1u;
    size_t pos = 0u;
    uint32_t last_tok = 0u;
    float last_logit = 0.0f;

    while (pos < n_prompt) {
        uint32_t chunk = static_cast<uint32_t>(n_prompt - pos);
        if (chunk > max_chunk) chunk = max_chunk;
        const bool is_last = (pos + chunk == n_prompt);

        nc5f_step_stats cst{};
        if (!nc5f_worker_prefill_chunk_step(w, prompt_ids + pos,
                                            embd_overrides_opt ? (embd_overrides_opt + pos) : nullptr,
                                            chunk, is_last, &last_tok, &last_logit, &cst, error, error_size)) {
            return false;
        }
        tot.router_sync_ms += cst.router_sync_ms;
        tot.io_wait_ms += cst.io_wait_ms;
        tot.cache_hits += cst.cache_hits;
        tot.cache_misses += cst.cache_misses;
        tot.mzg2_misses += cst.mzg2_misses;
        tot.raw_misses += cst.raw_misses;
        tot.unique_experts += cst.unique_experts;
        pos += chunk;
        if (on_chunk && !is_last && !on_chunk(pos, n_prompt, on_chunk_ud)) {
            if (cancelled_out) *cancelled_out = true;
            return false;
        }
    }

    if (out_first_token) *out_first_token = last_tok;
    if (out_first_logit) *out_first_logit = last_logit;
    tot.next_token_id = last_tok;
    tot.next_token_logit = last_logit;
    if (const char *pe = getenv("NC5F_PROFILE"); pe && pe[0] == '1') {
        w->prof_enabled = true;
    }
    if (const char *pe = getenv("NC5F_PREFILL_PROFILE"); pe && (pe[0] == '1' || pe[0] == '2')) {
        w->pf_prof_enabled = true;
        if (pe[0] == '2') w->pf_prof_detail = true;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    tot.total_ms = elapsed_ms(t0, t1);
    if (stats_out) *stats_out = tot;
    return true;
}

extern "C" bool nc5f_worker_prefill_ex(nc5f_worker             *w,
                                       const uint32_t          *prompt_ids,
                                       size_t                   n_prompt,
                                       bool                     use_batch,
                                       nc5f_prefill_progress_fn on_chunk,
                                       void                    *on_chunk_ud,
                                       bool                    *cancelled_out,
                                       uint32_t                *out_first_token,
                                       float                   *out_first_logit,
                                       nc5f_step_stats         *stats_out,
                                       char                    *error,
                                       size_t                   error_size)
{
    return nc5f_worker_prefill_embd_ex(w, prompt_ids, nullptr, n_prompt, use_batch,
                                       on_chunk, on_chunk_ud, cancelled_out,
                                       out_first_token, out_first_logit,
                                       stats_out, error, error_size);
}

extern "C" bool nc5f_worker_prefill(nc5f_worker     *w,
                                    const uint32_t  *prompt_ids,
                                    size_t           n_prompt,
                                    bool             use_batch,
                                    uint32_t        *out_first_token,
                                    float           *out_first_logit,
                                    nc5f_step_stats *stats_out,
                                    char            *error,
                                    size_t           error_size)
{
    return nc5f_worker_prefill_ex(w, prompt_ids, n_prompt, use_batch,
                                  nullptr, nullptr, nullptr,
                                  out_first_token, out_first_logit,
                                  stats_out, error, error_size);
}

extern "C" uint32_t nc5f_worker_max_context(const nc5f_worker *w)
{
    return w ? w->max_context : 0u;
}

extern "C" uint32_t nc5f_worker_seq_pos(const nc5f_worker *w)
{
    return w ? w->seq_pos : 0u;
}

extern "C" uint32_t nc5f_worker_slot_seq_pos(const nc5f_worker *w, uint32_t slot_id)
{
    if (!w || slot_id >= w->num_kv_slots) return 0u;
    return (slot_id == w->active_slot_id) ? w->seq_pos : w->slots[slot_id].seq_pos;
}

extern "C" uint32_t nc5f_worker_max_batch(const nc5f_worker *w)
{
    return w ? w->max_batch : 1u;
}

extern "C" bool nc5f_worker_using_mzg2(const nc5f_worker *w)
{
    return w ? (w->mzg2 != nullptr && !w->force_raw_gguf) : false;
}

extern "C" bool nc5f_worker_is_static_q8(const nc5f_worker *w)
{
    return w ? w->static_q8 : false;
}

extern "C" bool nc5f_worker_speculate_step(nc5f_worker     *w,
                                           uint32_t         last_token,
                                           uint32_t         K,
                                           nc5f_spec_stats *stats_out,
                                           char            *error,
                                           size_t           error_size)
{
    if (w) w->last_err_kv_exhausted = false;
    if (!w || !w->mtp.loaded || K == 0u || K >= kMaxBatch) {
        set_err(error, error_size, "invalid nc5f_worker_speculate_step args (mtp=%d K=%u)",
                w ? (int)w->mtp.loaded : 0, K);
        return false;
    }
    if (w->seq_pos + K + 1u > w->max_context) {
        set_err(error, error_size, "speculate exceeds max_context");
        return false;
    }
    if (!ensure_active_slot_writable(w, w->seq_pos, w->seq_pos + K + 1u, error, error_size)) {
        return false;
    }

    struct timespec t0, td0, td1, tv0, tv1, tr0, tr1, tc0, tc1, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    nc5f_spec_stats sp{};
    sp.k_drafted = K;

    const uint32_t pos0 = w->seq_pos;

    /* 1. Draft K tokens sequentially on resident blk.52 + trunk output_head. */
    clock_gettime(CLOCK_MONOTONIC, &td0);
    uint32_t draft_ids[kMaxBatch]{};
    float draft_logits[kMaxBatch]{};
    for (uint32_t d = 0u; d < K; ++d) {
        const uint32_t tok_in = (d == 0u) ? last_token : draft_ids[d - 1u];
        const float *h_in = (d == 0u) ? w->mtp.pending_h_f32
                                      : ((d & 1u) ? w->mtp.draft_h_a_f32 : w->mtp.draft_h_b_f32);
        float *h_out = ((d & 1u) == 0u) ? w->mtp.draft_h_a_f32 : w->mtp.draft_h_b_f32;
        if (!run_mtp_step_internal(w, tok_in, h_in, pos0 + d, false,
                                   h_out, &draft_ids[d], &draft_logits[d], error, error_size)) {
            return false;
        }
        sp.draft_ids[d] = draft_ids[d];
    }
    clock_gettime(CLOCK_MONOTONIC, &td1);
    sp.draft_ms = elapsed_ms(td0, td1);

    /* 2. Verify [last_token, draft_0 .. draft_{K-1}] in ONE B=K+1 batched trunk pass. */
    clock_gettime(CLOCK_MONOTONIC, &tv0);
    uint32_t verify_toks[kMaxBatch];
    verify_toks[0] = last_token;
    for (uint32_t d = 0u; d < K; ++d) verify_toks[d + 1u] = draft_ids[d];

    uint32_t next_ids[kMaxBatch]{};
    float next_logits[kMaxBatch]{};
    nc5f_step_stats vst{};
    if (!nc5f_worker_step_batch(w, verify_toks, K + 1u, true, true,
                                next_ids, next_logits, nullptr, &vst, error, error_size)) {
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &tv1);
    sp.verify_ms = elapsed_ms(tv0, tv1);
    sp.verify_io_wait_ms = vst.io_wait_ms;
    sp.verify_router_ms = vst.router_sync_ms;
    sp.cache_hits = vst.cache_hits;
    sp.cache_misses = vst.cache_misses;
    sp.mzg2_misses = vst.mzg2_misses;
    sp.raw_misses = vst.raw_misses;
    sp.unique_experts = vst.unique_experts;

    /* 3. Exact greedy acceptance. */
    uint32_t a = 0u;
    while (a < K && next_ids[a] == draft_ids[a]) {
        a++;
    }
    sp.accepted_drafts = a;
    sp.emitted_tokens = a + 1u;
    for (uint32_t j = 0u; j <= a; ++j) {
        sp.emitted_ids[j] = next_ids[j];
        sp.emitted_logits[j] = next_logits[j];
    }

    /* 4. Rollback trunk GDP/DSA state if a < K. */
    clock_gettime(CLOCK_MONOTONIC, &tr0);
    if (a < K) {
        if (!nc5f_worker_rollback(w, a + 1u, error, error_size)) {
            return false;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &tr1);
    sp.rollback_ms = elapsed_ms(tr0, tr1);

    /* 5. Exact MTP KV catch-up for pos0 + 1 .. pos0 + a (pos0 already exact from d=0!) + save pending_h. */
    clock_gettime(CLOCK_MONOTONIC, &tc0);
    for (uint32_t j = 1u; j <= a; ++j) {
        if (!run_mtp_step_internal(w, draft_ids[j - 1u],
                                   w->h_final_f32 + static_cast<uint64_t>(j - 1u) * NC5F_HIDDEN_SIZE,
                                   pos0 + j, true, nullptr, nullptr, nullptr, error, error_size)) {
            return false;
        }
    }
    if (hipMemcpyAsync(w->mtp.pending_h_f32,
                       w->h_final_f32 + static_cast<uint64_t>(a) * NC5F_HIDDEN_SIZE,
                       NC5F_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
        hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "MTP catch-up sync failed");
        return false;
    }
    w->mtp.kv_pos = pos0 + a + 1u;
    active_slot(w).mtp_kv_pos = w->mtp.kv_pos;
    if (!publish_completed_radix_pages(w, w->active_slot_id, error, error_size)) {
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &tc1);
    sp.mtp_catchup_ms = elapsed_ms(tc0, tc1);

    if (const char *pe = getenv("NC5F_PROFILE"); pe && pe[0] == '1') {
        w->prof_enabled = true;
    }
    if (const char *pe = getenv("NC5F_PREFILL_PROFILE"); pe && (pe[0] == '1' || pe[0] == '2')) {
        w->pf_prof_enabled = true;
        if (pe[0] == '2') w->pf_prof_detail = true;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    sp.total_ms = elapsed_ms(t0, t1);
    if (stats_out) *stats_out = sp;
    return true;
}

static bool extract_sparse_dist_row(nc5f_worker      *w,
                                    uint32_t          row_idx,
                                    float             max_val,
                                    float             temperature,
                                    uint32_t          top_k,
                                    float             top_p,
                                    nc5f_sparse_dist *out_dist,
                                    char             *error,
                                    size_t            error_size)
{
    const float *row_d = w->logits_f32 + static_cast<uint64_t>(row_idx) * NC5F_VOCAB_SIZE;
    const float temp = (temperature > 1e-6f) ? temperature : 1e-6f;
    const float thresh = max_val - 16.0f * temp;
    if (!nc5f_rocm_compact_top_logits(w->compact_cands_d, w->compact_count_d,
                                      row_d, NC5F_VOCAB_SIZE, thresh,
                                      NC5F_SPEC_MAX_COMPACT, w->stream) ||
        hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "GPU top-logit compaction failed");
        return false;
    }
    const uint32_t cnt = *w->compact_count_h;
    if (cnt > 0u && cnt <= NC5F_SPEC_MAX_COMPACT) {
        if (!nc5f_sparse_dist_from_cands(w->compact_cands_h, cnt, max_val,
                                         temperature, top_k, top_p, out_dist)) {
            set_err(error, error_size, "sparse dist build failed");
            return false;
        }
        return true;
    }
    if (!w->host_logits_fallback) {
        w->host_logits_fallback = static_cast<float *>(malloc(NC5F_VOCAB_SIZE * sizeof(float)));
        if (!w->host_logits_fallback) {
            set_err(error, error_size, "OOM allocating host_logits_fallback");
            return false;
        }
    }
    if (hipMemcpy(w->host_logits_fallback, row_d, NC5F_VOCAB_SIZE * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess ||
        !nc5f_sparse_dist_from_dense(w->host_logits_fallback, NC5F_VOCAB_SIZE,
                                     temperature, top_k, top_p, out_dist)) {
        set_err(error, error_size, "dense logits fallback sample failed");
        return false;
    }
    return true;
}

extern "C" bool nc5f_worker_sample_logits_row(nc5f_worker        *w,
                                              uint32_t            row_idx,
                                              nc5f_sample_params *params,
                                              uint32_t           *out_token_id,
                                              char               *error,
                                              size_t              error_size)
{
    if (!w || !params || !out_token_id || row_idx >= kMaxBatch) {
        set_err(error, error_size, "invalid nc5f_worker_sample_logits_row args (row=%u)", row_idx);
        return false;
    }
    if (params->temperature <= 1e-6f) {
        *out_token_id = w->argmax_idx_h[row_idx];
        return true;
    }
    nc5f_sparse_dist dist{};
    if (!extract_sparse_dist_row(w, row_idx, w->argmax_val_h[row_idx],
                                 params->temperature, params->top_k, params->top_p,
                                 &dist, error, error_size)) {
        nc5f_sparse_dist_free(&dist);
        return false;
    }
    *out_token_id = nc5f_sparse_dist_sample(&dist, &params->rng_state, nullptr);
    nc5f_sparse_dist_free(&dist);
    return true;
}

extern "C" bool nc5f_worker_sample_last_logits(nc5f_worker        *w,
                                               nc5f_sample_params *params,
                                               uint32_t           *out_token_id,
                                               char               *error,
                                               size_t              error_size)
{
    if (!w || !params || !out_token_id) {
        set_err(error, error_size, "invalid nc5f_worker_sample_last_logits args");
        return false;
    }
    return nc5f_worker_sample_logits_row(w, w->last_logits_row, params, out_token_id, error, error_size);
}

extern "C" bool nc5f_worker_speculate_sample_step(nc5f_worker        *w,
                                                  uint32_t            last_token,
                                                  uint32_t            K,
                                                  nc5f_sample_params *params,
                                                  nc5f_spec_stats    *stats_out,
                                                  char               *error,
                                                  size_t              error_size)
{
    if (w) w->last_err_kv_exhausted = false;
    if (!params || params->temperature <= 1e-6f) {
        return nc5f_worker_speculate_step(w, last_token, K, stats_out, error, error_size);
    }
    if (!w || !w->mtp.loaded || K == 0u || K >= kMaxBatch) {
        set_err(error, error_size, "invalid nc5f_worker_speculate_sample_step args");
        return false;
    }
    if (w->seq_pos + K + 1u > w->max_context) {
        set_err(error, error_size, "speculate_sample exceeds max_context");
        return false;
    }
    if (!ensure_active_slot_writable(w, w->seq_pos, w->seq_pos + K + 1u, error, error_size)) {
        return false;
    }

    struct timespec t0, td0, td1, tv0, tv1, tr0, tr1, tc0, tc1, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    nc5f_spec_stats sp{};
    sp.k_drafted = K;
    const uint32_t pos0 = w->seq_pos;

    /* 1. Draft K tokens sequentially from blk.52, sampling each from exact truncated q_d. */
    clock_gettime(CLOCK_MONOTONIC, &td0);
    uint32_t draft_ids[kMaxBatch]{};
    nc5f_sparse_dist q_dists[kMaxBatch]{};
    bool ok = true;
    for (uint32_t d = 0u; d < K; ++d) {
        const uint32_t tok_in = (d == 0u) ? last_token : draft_ids[d - 1u];
        const float *h_in = (d == 0u) ? w->mtp.pending_h_f32
                                      : ((d & 1u) ? w->mtp.draft_h_a_f32 : w->mtp.draft_h_b_f32);
        float *h_out = ((d & 1u) == 0u) ? w->mtp.draft_h_a_f32 : w->mtp.draft_h_b_f32;
        uint32_t greedy_id = 0u;
        float max_v = 0.0f;
        if (!run_mtp_step_internal(w, tok_in, h_in, pos0 + d, false,
                                   h_out, &greedy_id, &max_v, error, error_size) ||
            !extract_sparse_dist_row(w, 0u, max_v,
                                     params->temperature, params->top_k, params->top_p,
                                     &q_dists[d], error, error_size)) {
            ok = false;
            break;
        }
        draft_ids[d] = nc5f_sparse_dist_sample(&q_dists[d], &params->rng_state, nullptr);
        sp.draft_ids[d] = draft_ids[d];
    }
    clock_gettime(CLOCK_MONOTONIC, &td1);
    sp.draft_ms = elapsed_ms(td0, td1);
    if (!ok) {
        for (uint32_t d = 0u; d < K; ++d) nc5f_sparse_dist_free(&q_dists[d]);
        return false;
    }

    /* 2. Verify [last_token, draft_0 .. draft_{K-1}] in ONE B=K+1 batched trunk pass. */
    clock_gettime(CLOCK_MONOTONIC, &tv0);
    uint32_t verify_toks[kMaxBatch];
    verify_toks[0] = last_token;
    for (uint32_t d = 0u; d < K; ++d) verify_toks[d + 1u] = draft_ids[d];

    uint32_t next_ids[kMaxBatch]{};
    float next_max[kMaxBatch]{};
    nc5f_step_stats vst{};
    if (!nc5f_worker_step_batch(w, verify_toks, K + 1u, true, true,
                                next_ids, next_max, nullptr, &vst, error, error_size)) {
        for (uint32_t d = 0u; d < K; ++d) nc5f_sparse_dist_free(&q_dists[d]);
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &tv1);
    sp.verify_ms = elapsed_ms(tv0, tv1);
    sp.verify_io_wait_ms = vst.io_wait_ms;
    sp.verify_router_ms = vst.router_sync_ms;
    sp.cache_hits = vst.cache_hits;
    sp.cache_misses = vst.cache_misses;
    sp.mzg2_misses = vst.mzg2_misses;
    sp.raw_misses = vst.raw_misses;
    sp.unique_experts = vst.unique_experts;

    /* 3. Exact lossless speculative rejection sampling across rows 0..K. */
    uint32_t a = 0u;
    nc5f_sparse_dist p_dist{};
    bool rejected = false;
    for (uint32_t j = 0u; j < K; ++j) {
        if (!extract_sparse_dist_row(w, j, next_max[j],
                                     params->temperature, params->top_k, params->top_p,
                                     &p_dist, error, error_size)) {
            nc5f_sparse_dist_free(&p_dist);
            for (uint32_t d = 0u; d < K; ++d) nc5f_sparse_dist_free(&q_dists[d]);
            return false;
        }
        uint32_t chosen = 0u;
        if (nc5f_spec_accept_or_resample(&p_dist, &q_dists[j], draft_ids[j],
                                         &params->rng_state, &chosen)) {
            sp.emitted_ids[j] = draft_ids[j];
            sp.emitted_logits[j] = next_max[j];
            a++;
        } else {
            sp.emitted_ids[j] = chosen;
            sp.emitted_logits[j] = next_max[j];
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        if (!extract_sparse_dist_row(w, K, next_max[K],
                                     params->temperature, params->top_k, params->top_p,
                                     &p_dist, error, error_size)) {
            nc5f_sparse_dist_free(&p_dist);
            for (uint32_t d = 0u; d < K; ++d) nc5f_sparse_dist_free(&q_dists[d]);
            return false;
        }
        sp.emitted_ids[K] = nc5f_sparse_dist_sample(&p_dist, &params->rng_state, nullptr);
        sp.emitted_logits[K] = next_max[K];
    }
    nc5f_sparse_dist_free(&p_dist);
    for (uint32_t d = 0u; d < K; ++d) nc5f_sparse_dist_free(&q_dists[d]);

    sp.accepted_drafts = a;
    sp.emitted_tokens = a + 1u;

    /* 4. Rollback trunk GDP/DSA state if a < K. */
    clock_gettime(CLOCK_MONOTONIC, &tr0);
    if (a < K) {
        if (!nc5f_worker_rollback(w, a + 1u, error, error_size)) {
            return false;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &tr1);
    sp.rollback_ms = elapsed_ms(tr0, tr1);

    /* 5. Exact MTP KV catch-up for pos0 + 1 .. pos0 + a + save pending_h. */
    clock_gettime(CLOCK_MONOTONIC, &tc0);
    for (uint32_t j = 1u; j <= a; ++j) {
        if (!run_mtp_step_internal(w, draft_ids[j - 1u],
                                   w->h_final_f32 + static_cast<uint64_t>(j - 1u) * NC5F_HIDDEN_SIZE,
                                   pos0 + j, true, nullptr, nullptr, nullptr, error, error_size)) {
            return false;
        }
    }
    if (hipMemcpyAsync(w->mtp.pending_h_f32,
                       w->h_final_f32 + static_cast<uint64_t>(a) * NC5F_HIDDEN_SIZE,
                       NC5F_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
        hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "MTP sample catch-up sync failed");
        return false;
    }
    w->mtp.kv_pos = pos0 + a + 1u;
    active_slot(w).mtp_kv_pos = w->mtp.kv_pos;
    if (!publish_completed_radix_pages(w, w->active_slot_id, error, error_size)) {
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &tc1);
    sp.mtp_catchup_ms = elapsed_ms(tc0, tc1);

    if (const char *pe = getenv("NC5F_PROFILE"); pe && pe[0] == '1') {
        w->prof_enabled = true;
    }
    if (const char *pe = getenv("NC5F_PREFILL_PROFILE"); pe && (pe[0] == '1' || pe[0] == '2')) {
        w->pf_prof_enabled = true;
        if (pe[0] == '2') w->pf_prof_detail = true;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    sp.total_ms = elapsed_ms(t0, t1);
    if (stats_out) *stats_out = sp;
    return true;
}

extern "C" void nc5f_worker_invalidate_prefix(nc5f_worker *w)
{
    if (!w) return;
    SessionSlot &sl = active_slot(w);
    sl.prefix_snap_valid = false;
    sl.prefix_snap_tokens.clear();
    sl.prefix_snap_vision_spans.clear();
    sl.live_tokens.clear();
    sl.registered_vision_spans.clear();
    sl.live_vision_spans.clear();
    sl.page_hashes.clear();
    sl.live_has_vision = false;
    sl.live_vision_untracked = false;
}

extern "C" bool nc5f_worker_register_slot_vision_spans(nc5f_worker            *w,
                                                       const nc5f_vision_span *vision_spans_opt,
                                                       size_t                  n_vision_spans,
                                                       char                   *error,
                                                       size_t                  error_size)
{
    if (!w || (n_vision_spans > 0u && !vision_spans_opt)) {
        set_err(error, error_size, "invalid register_slot_vision_spans args");
        return false;
    }
    SessionSlot &sl = active_slot(w);
    std::vector<nc5f_vision_span> sorted;
    sorted.reserve(n_vision_spans);
    for (size_t i = 0u; i < n_vision_spans; ++i) {
        if (vision_spans_opt[i].n_tokens > 0u) sorted.push_back(vision_spans_opt[i]);
    }
    std::sort(sorted.begin(), sorted.end(), [](const nc5f_vision_span &a, const nc5f_vision_span &b) {
        return a.start_pos < b.start_pos;
    });
    for (size_t i = 1u; i < sorted.size(); ++i) {
        if (sorted[i - 1u].start_pos + sorted[i - 1u].n_tokens > sorted[i].start_pos) {
            set_err(error, error_size, "overlapping vision spans registered");
            return false;
        }
    }
    sl.registered_vision_spans = std::move(sorted);
    if (!sl.registered_vision_spans.empty()) {
        sl.live_has_vision = true;
    }
    return true;
}

extern "C" bool nc5f_worker_save_prefix_checkpoint(nc5f_worker *w,
                                                   char        *error,
                                                   size_t       error_size)
{
    if (!w) { set_err(error, error_size, "null worker"); return false; }
    SessionSlot &sl = active_slot(w);
    sl.seq_pos = w->seq_pos;
    sl.mtp_kv_pos = w->mtp.kv_pos;
    if (sl.live_vision_untracked || slot_has_straddling_vision_span(sl, w->seq_pos) ||
        w->seq_pos == 0u || sl.live_tokens.size() != w->seq_pos) {
        sl.prefix_snap_valid = false;
        sl.prefix_snap_tokens.clear();
        sl.prefix_snap_vision_spans.clear();
        return true;
    }
    if (w->mtp.loaded && w->mtp.kv_pos != w->seq_pos) {
        sl.prefix_snap_valid = false;
        sl.prefix_snap_tokens.clear();
        sl.prefix_snap_vision_spans.clear();
        return true;
    }
    if (!save_gpu_gdp_to_blob(w, &sl.prefix_snap_blob, error, error_size)) {
        return false;
    }
    sync_slot_live_vision_spans(sl, w->seq_pos);
    sl.prefix_snap_tokens = sl.live_tokens;
    sl.prefix_snap_vision_spans = sl.live_vision_spans;
    sl.prefix_snap_valid = true;
    return true;
}

extern "C" bool nc5f_worker_activate_slot(nc5f_worker *w,
                                          uint32_t     slot_id,
                                          char        *error,
                                          size_t       error_size)
{
    if (!w || slot_id >= w->num_kv_slots) {
        set_err(error, error_size, "invalid slot_id=%u (num_kv_slots=%u)", slot_id, w ? w->num_kv_slots : 0u);
        return false;
    }
    if (slot_id == w->active_slot_id && w->slots[slot_id].gdp_lane >= 0) return true;

    sync_active_slot_meta(w);
    uint32_t lane = 0u;
    if (!ensure_slot_in_gdp_lane(w, slot_id, 0u, LANE_LOAD_RESTORE, &lane, error, error_size)) {
        return false;
    }
    bind_active_pointers_to_lane(w, lane);
    w->active_slot_id = slot_id;
    w->seq_pos = w->slots[slot_id].seq_pos;
    w->mtp.kv_pos = w->slots[slot_id].mtp_kv_pos;
    w->last_batch_B = 0u;
    memset(w->stage_ev_armed, 0, sizeof w->stage_ev_armed);
    return true;
}

extern "C" bool nc5f_worker_acquire_slot_for_prompt_mm(nc5f_worker            *w,
                                                       const uint32_t         *prompt_ids,
                                                       size_t                  n_prompt,
                                                       const nc5f_vision_span *vision_spans_opt,
                                                       size_t                  n_vision_spans,
                                                       bool                    allow_prefix_reuse,
                                                       nc5f_select_status     *out_status,
                                                       uint32_t               *out_slot_id,
                                                       uint32_t               *out_reused_len,
                                                       char                   *error,
                                                       size_t                  error_size)
{
    if (!w || !prompt_ids || n_prompt == 0u || !out_status || !out_slot_id || !out_reused_len ||
        (n_vision_spans > 0u && !vision_spans_opt)) {
        set_err(error, error_size, "invalid acquire_slot_for_prompt args");
        return false;
    }
    if (n_prompt > w->max_context) {
        set_err(error, error_size, "prompt len %zu exceeds max_context %u", n_prompt, w->max_context);
        return false;
    }
    *out_reused_len = 0u;
    *out_slot_id = 0u;

    sync_active_slot_meta(w);
    nc5f_slot_info infos[NC5F_SCHED_MAX_SLOTS];
    bool use_snap[NC5F_SCHED_MAX_SLOTS]{};
    int32_t active_fork_src = -1;
    uint32_t active_fork_len = 0u;
    nc5f_slot_plan plan{};
    uint32_t net_pages = 0u;
    compute_admission_plan_mm(w, prompt_ids, n_prompt, vision_spans_opt, n_vision_spans,
                              allow_prefix_reuse, infos, use_snap,
                              &active_fork_src, &active_fork_len, &plan, &net_pages);

    const uint32_t need_pages = nc5f_kv_pages_for_tokens(static_cast<uint32_t>(n_prompt));

    /* Active-slot CoW fork path: shares full 256-token KV pages (0 duplicate pages) + restores GDP snapshot! */
    if (active_fork_src >= 0 && plan.status == NC5F_SELECT_OK) {
        const uint32_t shared_full = active_fork_len >> NC5F_KV_PAGE_SHIFT;
        const nc5f_slot_plan &fplan = plan;
        for (uint32_t i = 0u; i < fplan.evict_count; ++i) {
            const uint32_t vid = fplan.evict_slots[i];
            if (vid == w->active_slot_id) {
                w->seq_pos = 0u;
                w->mtp.kv_pos = 0u;
                w->last_batch_B = 0u;
            }
            clear_session_slot_meta(w, vid, true);
            w->slot_evictions++;
        }
        const uint32_t sid = fplan.chosen_slot;
        if (fplan.reset_chosen) w->slot_evictions++;
        clear_session_slot_meta(w, sid, fplan.reset_chosen);

        const SessionSlot &src = w->slots[static_cast<uint32_t>(active_fork_src)];
        SessionSlot &dst = w->slots[sid];
        if (shared_full > 0u) {
            if (!nc5f_kv_pool_fork_cow(&w->kv_pool, dst.block_table_h.data(), w->kv_pool_pages,
                                       &dst.pages_held, src.block_table_h.data(), shared_full)) {
                set_err(error, error_size, "active-slot CoW fork failed (shared_full=%u)", shared_full);
                return false;
            }
        }
        if (!nc5f_kv_pool_ensure_pages(&w->kv_pool, dst.block_table_h.data(), w->kv_pool_pages,
                                       &dst.pages_held, need_pages)) {
            nc5f_kv_pool_release_all(&w->kv_pool, dst.block_table_h.data(), &dst.pages_held);
            set_err(error, error_size, "active-slot CoW ensure_pages failed (need=%u)", need_pages);
            return false;
        }
        if (hipMemcpyAsync(dst.block_table_d, dst.block_table_h.data(),
                           static_cast<size_t>(need_pages) * sizeof(int32_t),
                           hipMemcpyHostToDevice, w->stream) != hipSuccess) {
            nc5f_kv_pool_release_all(&w->kv_pool, dst.block_table_h.data(), &dst.pages_held);
            set_err(error, error_size, "active-slot CoW block_table H2D failed");
            return false;
        }
        const uint32_t tail = active_fork_len & NC5F_KV_PAGE_MASK;
        if (tail > 0u) {
            if (!copy_kv_page_d2d(w, src.block_table_h[shared_full], dst.block_table_h[shared_full],
                                  tail, error, error_size)) {
                nc5f_kv_pool_release_all(&w->kv_pool, dst.block_table_h.data(), &dst.pages_held);
                return false;
            }
        }
        uint32_t lane = 0u;
        if (!ensure_slot_in_gdp_lane(w, sid, 0u, LANE_LOAD_UNINIT, &lane, error, error_size)) {
            nc5f_kv_pool_release_all(&w->kv_pool, dst.block_table_h.data(), &dst.pages_held);
            return false;
        }
        bind_active_pointers_to_lane(w, lane);
        w->active_slot_id = sid;
        w->last_batch_B = 0u;
        memset(w->stage_ev_armed, 0, sizeof w->stage_ev_armed);
        if (!restore_blob_to_gpu_gdp(w, src.prefix_snap_blob, error, error_size)) {
            nc5f_kv_pool_release_all(&w->kv_pool, dst.block_table_h.data(), &dst.pages_held);
            return false;
        }
        w->seq_pos = active_fork_len;
        w->mtp.kv_pos = active_fork_len;
        dst.seq_pos = active_fork_len;
        dst.mtp_kv_pos = active_fork_len;
        dst.live_tokens = src.prefix_snap_tokens;
        dst.live_vision_spans = src.prefix_snap_vision_spans;
        dst.registered_vision_spans = src.prefix_snap_vision_spans;
        dst.live_has_vision = !dst.live_vision_spans.empty();
        dst.live_vision_untracked = false;
        const size_t copy_h = std::min(static_cast<size_t>(shared_full), src.page_hashes.size());
        dst.page_hashes.assign(src.page_hashes.begin(), src.page_hashes.begin() + copy_h);
        dst.state = NC5F_SLOT_ACTIVE;
        dst.last_used_seq = ++w->slot_use_seq;
        *out_status = NC5F_SELECT_OK;
        *out_slot_id = sid;
        *out_reused_len = active_fork_len;
        return true;
    }

    *out_status = plan.status;
    if (plan.status != NC5F_SELECT_OK) {
        return true; /* Clean deferral: caller keeps request waiting. */
    }

    /* 1. Evict any secondary PARKED victims required for KV pages. */
    for (uint32_t i = 0u; i < plan.evict_count; ++i) {
        const uint32_t vid = plan.evict_slots[i];
        if (vid == w->active_slot_id) {
            w->seq_pos = 0u;
            w->mtp.kv_pos = 0u;
            w->last_batch_B = 0u;
        }
        clear_session_slot_meta(w, vid, true);
        w->slot_evictions++;
    }

    /* 2. Activate chosen slot into a GPU GDP lane. */
    const uint32_t sid = plan.chosen_slot;
    SessionSlot &sl = w->slots[sid];
    if (plan.is_prefix_hit) {
        uint32_t lane = 0u;
        const LaneLoadMode mode = use_snap[sid] ? LANE_LOAD_UNINIT : LANE_LOAD_RESTORE;
        if (!ensure_slot_in_gdp_lane(w, sid, 0u, mode, &lane, error, error_size)) return false;
        bind_active_pointers_to_lane(w, lane);
        w->active_slot_id = sid;
        w->last_batch_B = 0u;
        memset(w->stage_ev_armed, 0, sizeof w->stage_ev_armed);
        if (use_snap[sid]) {
            if (!restore_blob_to_gpu_gdp(w, sl.prefix_snap_blob, error, error_size)) return false;
            const uint32_t snap_len = static_cast<uint32_t>(sl.prefix_snap_tokens.size());
            w->seq_pos = snap_len;
            w->mtp.kv_pos = snap_len;
            sl.seq_pos = snap_len;
            sl.mtp_kv_pos = snap_len;
            sl.live_tokens = sl.prefix_snap_tokens;
            sl.live_vision_spans = sl.prefix_snap_vision_spans;
            sl.registered_vision_spans = sl.prefix_snap_vision_spans;
            sl.live_has_vision = !sl.live_vision_spans.empty();
            sl.live_vision_untracked = false;
            truncate_active_slot_pages(w, snap_len);
        } else {
            w->seq_pos = sl.seq_pos;
            w->mtp.kv_pos = sl.mtp_kv_pos;
            sl.registered_vision_spans = sl.live_vision_spans;
            truncate_active_slot_pages(w, sl.seq_pos);
        }
        *out_reused_len = plan.reused_len;
    } else {
        /* Fresh or evicted slot: clear metadata first, then grab/zero a GDP lane with zero copy-in! */
        if (plan.reset_chosen) w->slot_evictions++;
        clear_session_slot_meta(w, sid, plan.reset_chosen);
        uint32_t lane = 0u;
        if (!ensure_slot_in_gdp_lane(w, sid, 0u, LANE_LOAD_ZERO, &lane, error, error_size)) return false;
        bind_active_pointers_to_lane(w, lane);
        w->active_slot_id = sid;
        w->seq_pos = 0u;
        w->mtp.kv_pos = 0u;
        w->last_batch_B = 0u;
        memset(w->stage_ev_armed, 0, sizeof w->stage_ev_armed);
        *out_reused_len = 0u;
    }

    /* 3. Reserve physical KV pages for the entire prompt & detach any shared boundary page up front. */
    if (!ensure_active_slot_writable(w, *out_reused_len, static_cast<uint32_t>(n_prompt), error, error_size)) {
        return false;
    }
    sl.state = NC5F_SLOT_ACTIVE;
    sl.last_used_seq = ++w->slot_use_seq;
    *out_slot_id = sid;
    return true;
}

extern "C" nc5f_select_status nc5f_worker_estimate_admission_mm(const nc5f_worker      *w,
                                                                const uint32_t         *prompt_ids,
                                                                size_t                  n_prompt,
                                                                const nc5f_vision_span *vision_spans_opt,
                                                                size_t                  n_vision_spans,
                                                                bool                    allow_prefix_reuse,
                                                                uint32_t               *out_est_pages,
                                                                uint32_t               *out_est_reused_len)
{
    const uint32_t full_pages = nc5f_kv_pages_for_tokens(static_cast<uint32_t>(n_prompt));
    if (out_est_pages) *out_est_pages = full_pages;
    if (out_est_reused_len) *out_est_reused_len = 0u;
    if (!w || !prompt_ids || n_prompt == 0u || n_prompt > w->max_context) {
        return NC5F_SELECT_DEFER_PAGES;
    }
    nc5f_slot_info infos[NC5F_SCHED_MAX_SLOTS];
    bool use_snap[NC5F_SCHED_MAX_SLOTS]{};
    int32_t active_fork_src = -1;
    uint32_t active_fork_len = 0u;
    nc5f_slot_plan plan{};
    uint32_t net_pages = full_pages;
    compute_admission_plan_mm(w, prompt_ids, n_prompt, vision_spans_opt, n_vision_spans,
                              allow_prefix_reuse, infos, use_snap,
                              &active_fork_src, &active_fork_len, &plan, &net_pages);
    if (out_est_pages) *out_est_pages = net_pages;
    if (out_est_reused_len) {
        if (plan.status == NC5F_SELECT_OK) {
            *out_est_reused_len = (active_fork_src >= 0) ? active_fork_len : plan.reused_len;
        }
    }
    return plan.status;
}

extern "C" bool nc5f_worker_acquire_slot_for_prompt(nc5f_worker        *w,
                                                    const uint32_t     *prompt_ids,
                                                    size_t              n_prompt,
                                                    bool                allow_prefix_reuse,
                                                    nc5f_select_status *out_status,
                                                    uint32_t           *out_slot_id,
                                                    uint32_t           *out_reused_len,
                                                    char               *error,
                                                    size_t              error_size)
{
    return nc5f_worker_acquire_slot_for_prompt_mm(w, prompt_ids, n_prompt, nullptr, 0u,
                                                  allow_prefix_reuse, out_status, out_slot_id,
                                                  out_reused_len, error, error_size);
}

extern "C" bool nc5f_worker_release_slot(nc5f_worker *w,
                                         uint32_t     slot_id,
                                         bool         keep_parked,
                                         char        *error,
                                         size_t       error_size)
{
    if (!w || slot_id >= w->num_kv_slots) {
        set_err(error, error_size, "invalid release slot_id=%u", slot_id);
        return false;
    }
    SessionSlot &sl = w->slots[slot_id];
    if (slot_id == w->active_slot_id) {
        sl.seq_pos = w->seq_pos;
        sl.mtp_kv_pos = w->mtp.kv_pos;
    }
    if (keep_parked && sl.seq_pos > 0u && !sl.live_vision_untracked &&
        !slot_has_straddling_vision_span(sl, sl.seq_pos)) {
        const uint32_t keep_pages = nc5f_kv_pages_for_tokens(sl.seq_pos);
        if (sl.pages_held > keep_pages) {
            nc5f_kv_pool_truncate_pages(&w->kv_pool, sl.block_table_h.data(), &sl.pages_held, keep_pages);
        }
        const uint32_t full_pages = sl.seq_pos >> NC5F_KV_PAGE_SHIFT;
        if (sl.page_hashes.size() > full_pages) sl.page_hashes.resize(full_pages);
        sl.state = NC5F_SLOT_PARKED;
        sl.last_used_seq = ++w->slot_use_seq;
    } else {
        sl.state = NC5F_SLOT_EMPTY;
        clear_session_slot_meta(w, slot_id, true);
        if (slot_id == w->active_slot_id) {
            w->seq_pos = 0u;
            w->mtp.kv_pos = 0u;
            w->last_batch_B = 0u;
        }
    }
    return true;
}

extern "C" void nc5f_worker_get_kv_stats(const nc5f_worker *w, nc5f_kv_stats *out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!w) return;
    out->kv_slots_total = w->num_kv_slots;
    out->kv_pages_used = nc5f_kv_pool_used_pages(&w->kv_pool);
    out->kv_pages_total = w->kv_pool_pages;
    out->kv_pages_shared = nc5f_kv_pool_shared_pages(&w->kv_pool);
    out->kv_radix_dedup_hits = w->kv_pool.radix_dedup_hits;
    out->kv_cow_detaches = w->kv_pool.cow_detaches;
    out->slot_evictions = w->slot_evictions;
    for (uint32_t i = 0u; i < w->num_kv_slots; ++i) {
        if (w->slots[i].state == NC5F_SLOT_ACTIVE) out->kv_slots_active++;
        else if (w->slots[i].state == NC5F_SLOT_PARKED) out->kv_slots_parked++;
    }
}

extern "C" void nc5f_worker_get_reclaimable(const nc5f_worker *w, uint32_t *out_slots, uint32_t *out_pages)
{
    uint32_t s = 0u, p = 0u;
    if (w) {
        const int32_t *active_bts[NC5F_SCHED_MAX_SLOTS];
        uint32_t active_cnts[NC5F_SCHED_MAX_SLOTS];
        uint32_t n_active = 0u;
        for (uint32_t i = 0u; i < w->num_kv_slots; ++i) {
            if (w->slots[i].state == NC5F_SLOT_ACTIVE) {
                active_bts[n_active] = w->slots[i].block_table_h.data();
                active_cnts[n_active] = w->slots[i].pages_held;
                n_active++;
            } else {
                s++;
            }
        }
        p = nc5f_kv_pool_reclaimable_pages(&w->kv_pool, active_bts, active_cnts, n_active);
    }
    if (out_slots) *out_slots = s;
    if (out_pages) *out_pages = p;
}

extern "C" uint32_t nc5f_worker_active_slot(const nc5f_worker *w)
{
    return w ? w->active_slot_id : 0u;
}

extern "C" bool nc5f_worker_shuffle_kv_pool(nc5f_worker *w, uint64_t seed, char *error, size_t error_size)
{
    if (!w) { set_err(error, error_size, "null worker"); return false; }
    for (uint32_t l = 0u; l < w->max_batch; ++l) {
        w->gdp_lanes[l].bound_slot = -1;
    }
    for (uint32_t i = 0u; i < w->num_kv_slots; ++i) {
        w->slots[i].state = NC5F_SLOT_EMPTY;
        w->slots[i].gdp_lane = -1;
        clear_session_slot_meta(w, i, true);
    }
    nc5f_kv_pool_reset(&w->kv_pool);
    nc5f_kv_pool_shuffle_free(&w->kv_pool, seed);
    w->active_slot_id = 0u;
    w->gdp_lanes[0].bound_slot = 0;
    w->slots[0].gdp_lane = 0;
    bind_active_pointers_to_lane(w, 0u);
    w->seq_pos = 0u;
    w->mtp.kv_pos = 0u;
    w->last_batch_B = 0u;
    return zero_gpu_gdp_state(w, error, error_size);
}

extern "C" bool nc5f_worker_prepare_prefix(nc5f_worker    *w,
                                           const uint32_t *prompt_ids,
                                           size_t          n_prompt,
                                           uint32_t       *out_reused_len,
                                           char           *error,
                                           size_t          error_size)
{
    if (!w || !prompt_ids || n_prompt == 0u || !out_reused_len) {
        set_err(error, error_size, "invalid nc5f_worker_prepare_prefix args");
        return false;
    }
    *out_reused_len = 0u;
    SessionSlot &sl = active_slot(w);

    bool live_match = false;
    uint32_t live_len = 0u;
    if (!sl.live_has_vision && w->seq_pos > 0u && sl.live_tokens.size() == w->seq_pos &&
        (!w->mtp.loaded || w->mtp.kv_pos == w->seq_pos) &&
        w->seq_pos < n_prompt &&
        memcmp(sl.live_tokens.data(), prompt_ids, static_cast<size_t>(w->seq_pos) * sizeof(uint32_t)) == 0) {
        live_match = true;
        live_len = w->seq_pos;
    }

    bool snap_match = false;
    uint32_t snap_len = 0u;
    if (sl.prefix_snap_valid && sl.prefix_snap_blob != nullptr && !sl.prefix_snap_tokens.empty() &&
        sl.prefix_snap_vision_spans.empty() &&
        sl.prefix_snap_tokens.size() < n_prompt &&
        memcmp(sl.prefix_snap_tokens.data(), prompt_ids,
               sl.prefix_snap_tokens.size() * sizeof(uint32_t)) == 0) {
        snap_match = true;
        snap_len = static_cast<uint32_t>(sl.prefix_snap_tokens.size());
    }

    if (live_match && live_len >= snap_len) {
        *out_reused_len = live_len;
        return true;
    }
    if (snap_match) {
        if (!restore_blob_to_gpu_gdp(w, sl.prefix_snap_blob, error, error_size)) {
            return false;
        }
        w->seq_pos = snap_len;
        w->mtp.kv_pos = snap_len;
        w->last_batch_B = 0u;
        sl.seq_pos = snap_len;
        sl.mtp_kv_pos = snap_len;
        sl.live_has_vision = false;
        sl.live_tokens = sl.prefix_snap_tokens;
        truncate_active_slot_pages(w, snap_len);
        *out_reused_len = snap_len;
        return true;
    }

    return nc5f_worker_reset_state(w, false, error, error_size);
}

extern "C" bool nc5f_worker_tile_kv_to_pos(nc5f_worker *w,
                                           uint32_t     target_pos,
                                           char        *error,
                                           size_t       error_size)
{
    if (!w || w->seq_pos == 0u || target_pos <= w->seq_pos || target_pos > w->max_context) {
        set_err(error, error_size, "invalid tile_kv_to_pos (seq_pos=%u target=%u max_ctx=%u)",
                w ? w->seq_pos : 0u, target_pos, w ? w->max_context : 0u);
        return false;
    }
    if (!ensure_active_slot_writable(w, w->seq_pos, target_pos, error, error_size)) {
        return false;
    }
    const uint32_t src_len = w->seq_pos;
    const SessionSlot &sl = active_slot_c(w);
    const int32_t *bt = sl.block_table_h.data();

    auto tile_layer = [&](uint16_t *k_cache, uint16_t *v_cache, uint16_t *idx_k) -> bool {
        uint32_t dst = src_len;
        while (dst < target_pos) {
            const uint32_t src = (dst - src_len) % src_len;
            const uint32_t rem_tot = target_pos - dst;
            const uint32_t rem_src_cyc = src_len - src;
            const uint32_t rem_src_pg = NC5F_KV_PAGE_SIZE - (src & NC5F_KV_PAGE_MASK);
            const uint32_t rem_dst_pg = NC5F_KV_PAGE_SIZE - (dst & NC5F_KV_PAGE_MASK);
            uint32_t n = rem_tot;
            if (rem_src_cyc < n) n = rem_src_cyc;
            if (rem_src_pg < n) n = rem_src_pg;
            if (rem_dst_pg < n) n = rem_dst_pg;

            const uint32_t p_src = (static_cast<uint32_t>(bt[src >> NC5F_KV_PAGE_SHIFT]) << NC5F_KV_PAGE_SHIFT) | (src & NC5F_KV_PAGE_MASK);
            const uint32_t p_dst = (static_cast<uint32_t>(bt[dst >> NC5F_KV_PAGE_SHIFT]) << NC5F_KV_PAGE_SHIFT) | (dst & NC5F_KV_PAGE_MASK);
            const size_t kv_bytes  = static_cast<size_t>(n) * NC5F_DSA_HEAD_DIM * sizeof(uint16_t);
            const size_t idx_bytes = static_cast<size_t>(n) * NC5F_DSA_INDEXER_HEAD_DIM * sizeof(uint16_t);
            if (hipMemcpyAsync(k_cache + static_cast<uint64_t>(p_dst) * NC5F_DSA_HEAD_DIM,
                               k_cache + static_cast<uint64_t>(p_src) * NC5F_DSA_HEAD_DIM,
                               kv_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
                hipMemcpyAsync(v_cache + static_cast<uint64_t>(p_dst) * NC5F_DSA_HEAD_DIM,
                               v_cache + static_cast<uint64_t>(p_src) * NC5F_DSA_HEAD_DIM,
                               kv_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
                hipMemcpyAsync(idx_k + static_cast<uint64_t>(p_dst) * NC5F_DSA_INDEXER_HEAD_DIM,
                               idx_k + static_cast<uint64_t>(p_src) * NC5F_DSA_INDEXER_HEAD_DIM,
                               idx_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
                return false;
            }
            dst += n;
        }
        return true;
    };
    for (uint32_t di = 0u; di < NC5F_DSA_LAYER_COUNT; ++di) {
        if (!tile_layer(w->dsa_k_cache[di], w->dsa_v_cache[di], w->dsa_idx_k[di])) {
            set_err(error, error_size, "tile_kv_to_pos D2D copy failed DSA L%u", di);
            return false;
        }
    }
    if (w->mtp.loaded) {
        if (!tile_layer(w->mtp.k_cache, w->mtp.v_cache, w->mtp.idx_k)) {
            set_err(error, error_size, "tile_kv_to_pos D2D copy failed MTP");
            return false;
        }
        w->mtp.kv_pos = target_pos;
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "tile_kv_to_pos sync failed");
        return false;
    }
    w->seq_pos = target_pos;
    w->last_batch_B = 0u;
    SessionSlot &msl = active_slot(w);
    msl.seq_pos = target_pos;
    msl.mtp_kv_pos = w->mtp.kv_pos;
    msl.prefix_snap_valid = false;
    msl.prefix_snap_tokens.clear();
    msl.prefix_snap_vision_spans.clear();
    msl.live_tokens.clear();
    msl.registered_vision_spans.clear();
    msl.live_vision_spans.clear();
    msl.page_hashes.clear();
    msl.live_has_vision = false;
    msl.live_vision_untracked = false;
    return true;
}

extern "C" void nc5f_worker_set_dsa_trace_cb(nc5f_worker *w, nc5f_dsa_trace_cb cb, void *user)
{
    if (!w) return;
    w->dsa_trace_cb = cb;
    w->dsa_trace_user = user;
}

extern "C" bool nc5f_worker_copy_dsa_kv_rows(const nc5f_worker *w,
                                             uint32_t           dsa_idx,
                                             uint32_t           n_rows,
                                             uint16_t          *out_k_bf16,
                                             uint16_t          *out_v_bf16,
                                             char              *error,
                                             size_t             error_size)
{
    if (!w || dsa_idx >= NC5F_DSA_LAYER_COUNT || !out_k_bf16 || !out_v_bf16) {
        set_err(error, error_size, "invalid copy_dsa_kv_rows arguments");
        return false;
    }
    if (n_rows > w->seq_pos) {
        set_err(error, error_size, "n_rows %u exceeds seq_pos %u", n_rows, w->seq_pos);
        return false;
    }
    const SessionSlot &sl = w->slots[w->active_slot_id];
    const int32_t *bt = sl.block_table_h.data();
    uint32_t copied = 0u;
    while (copied < n_rows) {
        const uint32_t pg_off = copied & NC5F_KV_PAGE_MASK;
        const uint32_t take = std::min(n_rows - copied, NC5F_KV_PAGE_SIZE - pg_off);
        const int32_t phys_pg = bt[copied >> NC5F_KV_PAGE_SHIFT];
        if (phys_pg < 0) {
            set_err(error, error_size, "unmapped KV page at pos %u", copied);
            return false;
        }
        const uint32_t p_src = (static_cast<uint32_t>(phys_pg) << NC5F_KV_PAGE_SHIFT) | pg_off;
        const size_t bytes = static_cast<size_t>(take) * NC5F_DSA_HEAD_DIM * sizeof(uint16_t);
        if (hipMemcpyAsync(out_k_bf16 + static_cast<size_t>(copied) * NC5F_DSA_HEAD_DIM,
                           w->dsa_k_cache[dsa_idx] + static_cast<size_t>(p_src) * NC5F_DSA_HEAD_DIM,
                           bytes, hipMemcpyDeviceToHost, w->stream) != hipSuccess ||
            hipMemcpyAsync(out_v_bf16 + static_cast<size_t>(copied) * NC5F_DSA_HEAD_DIM,
                           w->dsa_v_cache[dsa_idx] + static_cast<size_t>(p_src) * NC5F_DSA_HEAD_DIM,
                           bytes, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            set_err(error, error_size, "copy_dsa_kv_rows D2H failed at pos %u", copied);
            return false;
        }
        copied += take;
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "copy_dsa_kv_rows sync failed");
        return false;
    }
    return true;
}

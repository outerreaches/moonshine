#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ling33_worker.h"

#include "ergo_expert_cache.h"
#include "k3_io_uring.h"
#include "ling33_architecture.h"
#include "ling33_dspark.h"
#include "ling33_rocm_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kStageSlots   = 16u; /* 2 ping-pong waves x 8 experts/wave */
constexpr uint32_t kWaveExperts  = 8u;
constexpr uint32_t kMaxChunkCap  = 1024u;
constexpr size_t   kKdaTotalStateFloats =
    static_cast<size_t>(LING33_KDA_LAYER_COUNT) * LING33_KDA_STATE_FLOATS_PER_LAYER;
constexpr size_t   kKdaTotalConvFloats  =
    static_cast<size_t>(LING33_KDA_LAYER_COUNT) * 3u * 3u * LING33_KDA_PROJ_DIM;

static bool set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (error && error_size > 0u) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, error_size, fmt, ap);
        va_end(ap);
    }
    return false;
}

static double now_ms()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
}

static bool pread_exact(int fd, void *buf, size_t n, uint64_t off)
{
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t done = 0u;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

static bool hip_alloc_zero(void **dst, size_t n, char *err, size_t esz, const char *label)
{
    if (hipMalloc(dst, n) != hipSuccess) {
        return set_err(err, esz, "hipMalloc(%s, %zu B) failed", label, n);
    }
    if (hipMemset(*dst, 0, n) != hipSuccess) {
        (void)hipFree(*dst);
        *dst = nullptr;
        return set_err(err, esz, "hipMemset(%s, %zu B) failed", label, n);
    }
    return true;
}

struct fp8_mat_dev {
    uint8_t *w;
    float   *s;
};

struct kda_layer_dev {
    fp8_mat_dev q_proj, k_proj, v_proj, f_proj, g_proj, o_proj;
    uint16_t   *b_proj_bf16;
    uint16_t   *q_conv_bf16, *k_conv_bf16, *v_conv_bf16;
    float      *A_log_f32;
    float      *dt_bias_f32;
    uint16_t   *o_norm_bf16;
};

struct mla_layer_dev {
    fp8_mat_dev q_a_proj, q_b_proj, kv_a_proj, dense;
    uint16_t   *q_a_norm_bf16, *kv_a_norm_bf16;
    uint16_t   *w_kc_bf16, *w_vc_bf16;
    uint16_t   *g_proj_bf16;
    uint16_t   *idx_wq_b_bf16, *idx_wk_bf16, *idx_wk_gate_bf16, *idx_wk_gate_ape_bf16;
    uint16_t   *idx_weights_proj_bf16, *idx_k_norm_w_bf16, *idx_k_norm_b_bf16;
};

struct dense_mlp_dev {
    fp8_mat_dev gate_proj, up_proj, down_proj;
};

struct moe_static_dev {
    uint16_t   *router_w_bf16;
    float      *router_bias_f32;
    fp8_mat_dev shared_gate, shared_up, shared_down;
};

struct layer_dev {
    uint16_t      *in_norm_bf16;
    uint16_t      *post_norm_bf16;
    bool           is_mla;
    bool           is_moe;
    kda_layer_dev  kda;
    mla_layer_dev  mla;
    dense_mlp_dev  dense_mlp;
    moe_static_dev moe_static;
};

} /* namespace */

struct ling33_worker {
    ling33_worker_config cfg;
    uint32_t             active_layers;
    uint32_t             prefill_chunk; /* Requested prefill split (1..kMaxChunkCap) */
    uint32_t             scratch_rows;  /* >= prefill_chunk and >= 6 when DSpark enabled */
    uint32_t             seq_pos;
    bool                 needs_recovery; /* An interrupted mutation requires restore or reset. */

    /* Single contiguous GPU allocation for static weights (fast & zero fragmentation) */
    uint8_t  *static_gpu_arena;
    size_t    static_gpu_bytes;

    /* Optional file-backed embedding table */
    ling33_pack_file static_pack;
    bool             static_pack_open;
    uint64_t         embed_file_off;
    uint16_t        *embed_gpu_bf16; /* NULL if disk_embed */
    uint16_t        *final_norm_bf16;
    uint16_t        *lm_head_bf16;
    layer_dev        layers[LING33_LAYER_COUNT];

    /* Per-layer routed expert packs (L4..71) */
    ling33_pack_file     exp_packs[LING33_MOE_LAYER_COUNT];
    bool                 exp_pack_open[LING33_MOE_LAYER_COUNT];
    uint64_t             exp_slab_off[LING33_MOE_LAYER_COUNT];
    ling33_expert_format exp_fmt[LING33_MOE_LAYER_COUNT];
    uint64_t             exp_stride[LING33_MOE_LAYER_COUNT];
    uint64_t             cache_slot_stride; /* max stride across loaded layers */
    uint32_t             fp8_moe_layers;
    uint32_t             mxfp4_moe_layers;

    /* Global-DLFU expert cache + O_DIRECT io_uring staging */
    ergo_expert_cache *cache;
    uint8_t           *cache_gpu_pool; /* total_slots * cache_slot_stride */
    uint32_t           total_cache_slots;
    k3_io_uring       *io_ring;
    uint8_t           *stage_host[kStageSlots];
    uint8_t           *stage_dev[kStageSlots];
    hipStream_t        stream;
    hipStream_t        copy_stream;
    hipEvent_t         copy_ev[2];
    hipEvent_t         route_ev; /* Event after router D2H copy to overlap Wave-0 I/O with Shared Expert */

    /* Persistent sequence state: 63x KDA + 9x MLA KV + 9x CSA block keys & 0..3-tok tails */
    float    *kda_state[LING33_KDA_LAYER_COUNT];       /* [64, 128, 128] F32 each */
    float    *kda_conv_q[LING33_KDA_LAYER_COUNT];      /* [3, 8192] F32 */
    float    *kda_conv_k[LING33_KDA_LAYER_COUNT];      /* [3, 8192] F32 */
    float    *kda_conv_v[LING33_KDA_LAYER_COUNT];      /* [3, 8192] F32 */
    uint16_t *mla_kv_cache[LING33_MLA_LAYER_COUNT];    /* [max_ctx, 576] BF16 */
    uint16_t *csa_k_cache[LING33_MLA_LAYER_COUNT];     /* [max_ctx/4, 128] BF16 */
    float    *csa_tail_wk[LING33_MLA_LAYER_COUNT];     /* [3, 128] F32 */
    float    *csa_tail_wkg[LING33_MLA_LAYER_COUNT];    /* [3, 128] F32 */

    /* Snapshot buffers (allocated lazily on first snapshot call for DSpark rollback) */
    bool                    has_snapshot;
    ling33_dspark_snapshot *snap_drafter;
    uint32_t                snap_seq_pos;
    float    *snap_kda_state;     /* 63 * 64 * 128 * 128 F32 (252 MiB) */
    float    *snap_kda_conv;      /* 63 * 3 * 3 * 8192 F32 (~18 MiB) */
    float    *snap_csa_tail;      /* 9 * 2 * 3 * 128 F32 */

    /* Optional DSpark drafter + fused in-register per-step verify rollback snapshots */
    ling33_dspark *dspark;
    float         *dspark_aux_dev;                                     /* [scratch_rows, 3 * 4096] F32 */
    float         *verify_kda_state_buf;                               /* [5, 63, 64, 128, 128] F32 contiguous */
    float         *verify_kda_conv_buf;                                /* [5, 63, 3, 3, 8192] F32 contiguous */
    float         *verify_csa_tail[LING33_DSPARK_BLOCK_SIZE];          /* 5 x 27 KiB */
    float         *verify_logits_dev;                                  /* [6, 157184] F32 */
    float         *verify_logits_host;                                 /* [6, 157184] F32 */

    /* Activation scratch (sized for scratch_rows) */
    float    *x_f32;              /* [T, 4096] */
    float    *x_norm_f32;         /* [T, 4096] */
    float    *buf_a_f32;          /* [T, 12288] (q_b, kda q/k/v/f/g, dense gate) */
    float    *buf_b_f32;          /* [T, 10240] (kda k/conv, dense up) */
    float    *buf_c_f32;          /* [T, 8192]  (kda v, mla out) */
    float    *buf_d_f32;          /* [T, 8192]  (kda f/g/conv) */
    float    *buf_e_f32;          /* [T, 8192]  (kda o) */
    float    *buf_small_f32;      /* [T, 4096]  (beta, g_proj, q_lora, kv_a, indexer) */
    float    *mla_q_full_f32;     /* [T, 64, 576] */
    float    *mla_ctx_f32;        /* [T, 64, 512] */
    float    *csa_raw_wk_f32;     /* [(T + 3), 128] */
    float    *csa_raw_wkg_f32;    /* [(T + 3), 128] */
    float    *csa_q_idx_f32;      /* [T, 32, 128] */
    float    *csa_wt_f32;         /* [T, 32] */
    int32_t  *csa_top_blocks;     /* [T, 512] */
    uint32_t *csa_top_counts;     /* [T] */
    void     *csa_fast_scratch;   /* rocPRIM parallel CSA decode/verify scratch */
    size_t    csa_fast_scratch_bytes;
    uint32_t  csa_fast_max_blocks;

    /* MoE scratch */
    float    *router_logits_f32;  /* [T, 512] */
    uint32_t *topk_idx_dev;       /* [T, 8] */
    float    *topk_wt_dev;        /* [T, 8] */
    uint32_t *topk_idx_host;      /* pinned [T, 8] */
    float    *topk_wt_host;       /* pinned [T, 8] */
    uint32_t *layer_tok_idx_h;    /* mapped [T * 8] flat expert-grouped token indices */
    uint32_t *layer_tok_idx_d;
    uint32_t *layer_tok_slot_h;   /* mapped [T * 8] flat ascending-ID slot indices (t*8 + rank) */
    uint32_t *layer_tok_slot_d;
    float    *layer_tok_wt_h;     /* mapped [T * 8] flat expert-grouped weights */
    float    *layer_tok_wt_d;
    float    *moe_in_gather_f32;  /* [T, 4096] */
    float    *moe_gate_f32;       /* [T, 1280] */
    float    *moe_up_f32;         /* [T, 1280] */
    float    *moe_down_f32;       /* [T, 4096] */
    float    *moe_slots_f32;      /* [scratch_rows, 8, 4096] cache-order-invariant reduction slots */
    float    *moe_slot_wt_f32;    /* [scratch_rows, 8] corresponding router weights */
    float    *moe_accum_f32;      /* [T, 4096] */
    float    *logits_dev_f32;     /* [157184] */
    uint16_t *embed_row_host;     /* pinned [T, 4096] BF16 for --disk-embed */
    uint16_t *embed_row_dev;      /* [T, 4096] BF16 */

    /* Counters */
    ling33_worker_stats stats;
};

static uint8_t *cache_slot_ptr(const ling33_worker *w, uint32_t slot)
{
    return w->cache_gpu_pool + static_cast<size_t>(slot) * w->cache_slot_stride;
}

static void drain_ring_best_effort(ling33_worker *w)
{
    if (!w || !w->io_ring) return;
    k3_io_completion comps[kStageSlots];
    char dummy[64];
    while (k3_io_uring_outstanding(w->io_ring) > 0u) {
        uint16_t got = 0u;
        if (!k3_io_uring_wait(w->io_ring, comps, static_cast<uint16_t>(kStageSlots), &got, dummy, sizeof dummy)) {
            break;
        }
    }
}

/* Upload all static tensors into one contiguous 256-B aligned GPU arena. */
static bool load_static_weights(ling33_worker *w, char *err, size_t esz)
{
    const ling33_pack_file &pf = w->static_pack;
    const uint8_t *base = static_cast<const uint8_t *>(pf.map_base);

    /* Compute arena size */
    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~static_cast<size_t>(255u); };
    size_t total = 0u;
    for (uint32_t i = 0u; i < pf.header.tensor_count; ++i) {
        const ling33_pack_tensor &t = pf.tensors[i];
        if (w->cfg.disk_embed && std::strcmp(t.name, "model.word_embeddings.weight") == 0) {
            w->embed_file_off = t.offset;
            continue;
        }
        total = align256(total + static_cast<size_t>(t.nbytes));
    }

    if (hipMalloc(reinterpret_cast<void **>(&w->static_gpu_arena), total) != hipSuccess) {
        return set_err(err, esz, "hipMalloc(static_gpu_arena, %.2f GiB) failed",
                       static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
    }
    w->static_gpu_bytes = total;

    size_t cursor = 0u;
    auto upload = [&](const char *name) -> void * {
        const ling33_pack_tensor *t = ling33_pack_find(&pf, name);
        if (!t) return nullptr;
        uint8_t *dst = w->static_gpu_arena + cursor;
        if (hipMemcpy(dst, base + t->offset, static_cast<size_t>(t->nbytes), hipMemcpyHostToDevice) != hipSuccess) {
            return nullptr;
        }
        cursor = align256(cursor + static_cast<size_t>(t->nbytes));
        return dst;
    };

    auto upload_fp8 = [&](const char *prefix, fp8_mat_dev &m) -> bool {
        char wn[LING33_PACK_NAME_MAX], sn[LING33_PACK_NAME_MAX];
        std::snprintf(wn, sizeof wn, "%s.weight", prefix);
        std::snprintf(sn, sizeof sn, "%s.weight_scale_inv", prefix);
        m.w = static_cast<uint8_t *>(upload(wn));
        m.s = static_cast<float *>(upload(sn));
        return m.w != nullptr && m.s != nullptr;
    };

    if (!w->cfg.disk_embed) {
        w->embed_gpu_bf16 = static_cast<uint16_t *>(upload("model.word_embeddings.weight"));
        if (!w->embed_gpu_bf16) return set_err(err, esz, "failed uploading word_embeddings");
    }
    w->final_norm_bf16 = static_cast<uint16_t *>(upload("model.norm.weight"));
    w->lm_head_bf16    = static_cast<uint16_t *>(upload("lm_head.weight"));
    if (!w->final_norm_bf16 || !w->lm_head_bf16) {
        return set_err(err, esz, "failed uploading final norm or lm_head");
    }

    char name[LING33_PACK_NAME_MAX];
    for (uint32_t L = 0u; L < w->active_layers; ++L) {
        layer_dev &ld = w->layers[L];
        ld.is_mla = ling33_layer_is_mla(L);
        ld.is_moe = ling33_layer_is_moe(L);
        std::snprintf(name, sizeof name, "model.layers.%u.input_layernorm.weight", L);
        ld.in_norm_bf16 = static_cast<uint16_t *>(upload(name));
        std::snprintf(name, sizeof name, "model.layers.%u.post_attention_layernorm.weight", L);
        ld.post_norm_bf16 = static_cast<uint16_t *>(upload(name));
        if (!ld.in_norm_bf16 || !ld.post_norm_bf16) return set_err(err, esz, "failed norm L%u", L);

        if (!ld.is_mla) {
            std::snprintf(name, sizeof name, "model.layers.%u.attention.q_proj", L);
            if (!upload_fp8(name, ld.kda.q_proj)) return set_err(err, esz, "failed L%u q_proj", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.k_proj", L);
            if (!upload_fp8(name, ld.kda.k_proj)) return set_err(err, esz, "failed L%u k_proj", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.v_proj", L);
            if (!upload_fp8(name, ld.kda.v_proj)) return set_err(err, esz, "failed L%u v_proj", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.f_proj", L);
            if (!upload_fp8(name, ld.kda.f_proj)) return set_err(err, esz, "failed L%u f_proj", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.g_proj", L);
            if (!upload_fp8(name, ld.kda.g_proj)) return set_err(err, esz, "failed L%u g_proj", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.o_proj", L);
            if (!upload_fp8(name, ld.kda.o_proj)) return set_err(err, esz, "failed L%u o_proj", L);

            std::snprintf(name, sizeof name, "model.layers.%u.attention.b_proj.weight", L);
            ld.kda.b_proj_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.q_conv1d.weight", L);
            ld.kda.q_conv_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.k_conv1d.weight", L);
            ld.kda.k_conv_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.v_conv1d.weight", L);
            ld.kda.v_conv_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.A_log", L);
            ld.kda.A_log_f32 = static_cast<float *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.dt_bias", L);
            ld.kda.dt_bias_f32 = static_cast<float *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.o_norm.weight", L);
            ld.kda.o_norm_bf16 = static_cast<uint16_t *>(upload(name));
            if (!ld.kda.b_proj_bf16 || !ld.kda.q_conv_bf16 || !ld.kda.k_conv_bf16 ||
                !ld.kda.v_conv_bf16 || !ld.kda.A_log_f32 || !ld.kda.dt_bias_f32 || !ld.kda.o_norm_bf16) {
                return set_err(err, esz, "failed KDA aux weights L%u", L);
            }
        } else {
            std::snprintf(name, sizeof name, "model.layers.%u.attention.q_a_proj", L);
            if (!upload_fp8(name, ld.mla.q_a_proj)) return set_err(err, esz, "failed L%u q_a", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.q_b_proj", L);
            if (!upload_fp8(name, ld.mla.q_b_proj)) return set_err(err, esz, "failed L%u q_b", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.kv_a_proj_with_mqa", L);
            if (!upload_fp8(name, ld.mla.kv_a_proj)) return set_err(err, esz, "failed L%u kv_a", L);
            std::snprintf(name, sizeof name, "model.layers.%u.attention.dense", L);
            if (!upload_fp8(name, ld.mla.dense)) return set_err(err, esz, "failed L%u dense", L);

            std::snprintf(name, sizeof name, "model.layers.%u.attention.q_a_layernorm.weight", L);
            ld.mla.q_a_norm_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.kv_a_layernorm.weight", L);
            ld.mla.kv_a_norm_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.w_kc", L);
            ld.mla.w_kc_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.w_vc", L);
            ld.mla.w_vc_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.g_proj.weight", L);
            ld.mla.g_proj_bf16 = static_cast<uint16_t *>(upload(name));

            std::snprintf(name, sizeof name, "model.layers.%u.attention.indexer.wq_b.weight", L);
            ld.mla.idx_wq_b_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.indexer.wk.weight", L);
            ld.mla.idx_wk_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.indexer.wk_gate.weight", L);
            ld.mla.idx_wk_gate_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.indexer.wk_gate_ape", L);
            ld.mla.idx_wk_gate_ape_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.indexer.weights_proj.weight", L);
            ld.mla.idx_weights_proj_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.indexer.k_norm.weight", L);
            ld.mla.idx_k_norm_w_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.attention.indexer.k_norm.bias", L);
            ld.mla.idx_k_norm_b_bf16 = static_cast<uint16_t *>(upload(name));
            if (!ld.mla.q_a_norm_bf16 || !ld.mla.kv_a_norm_bf16 || !ld.mla.w_kc_bf16 || !ld.mla.w_vc_bf16 ||
                !ld.mla.g_proj_bf16 || !ld.mla.idx_wq_b_bf16 || !ld.mla.idx_wk_bf16 || !ld.mla.idx_wk_gate_bf16 ||
                !ld.mla.idx_wk_gate_ape_bf16 || !ld.mla.idx_weights_proj_bf16 || !ld.mla.idx_k_norm_w_bf16 ||
                !ld.mla.idx_k_norm_b_bf16) {
                return set_err(err, esz, "failed MLA/CSA weights L%u", L);
            }
        }

        if (!ld.is_moe) {
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.gate_proj", L);
            if (!upload_fp8(name, ld.dense_mlp.gate_proj)) return set_err(err, esz, "failed L%u gate", L);
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.up_proj", L);
            if (!upload_fp8(name, ld.dense_mlp.up_proj)) return set_err(err, esz, "failed L%u up", L);
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.down_proj", L);
            if (!upload_fp8(name, ld.dense_mlp.down_proj)) return set_err(err, esz, "failed L%u down", L);
        } else {
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.gate.weight", L);
            ld.moe_static.router_w_bf16 = static_cast<uint16_t *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.gate.expert_bias", L);
            ld.moe_static.router_bias_f32 = static_cast<float *>(upload(name));
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.shared_experts.gate_proj", L);
            if (!upload_fp8(name, ld.moe_static.shared_gate)) return set_err(err, esz, "failed L%u s_gate", L);
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.shared_experts.up_proj", L);
            if (!upload_fp8(name, ld.moe_static.shared_up)) return set_err(err, esz, "failed L%u s_up", L);
            std::snprintf(name, sizeof name, "model.layers.%u.mlp.shared_experts.down_proj", L);
            if (!upload_fp8(name, ld.moe_static.shared_down)) return set_err(err, esz, "failed L%u s_down", L);
            if (!ld.moe_static.router_w_bf16 || !ld.moe_static.router_bias_f32) {
                return set_err(err, esz, "failed L%u router weights", L);
            }
        }
    }
    /* Release mmap & drop stale static.ling33 page cache before allocating the expert pool */
    if (w->static_pack.map_base && w->static_pack.map_size > 0u) {
        munmap(w->static_pack.map_base, w->static_pack.map_size);
        w->static_pack.map_base = nullptr;
        w->static_pack.map_size = 0u;
    }
    if (w->static_pack.fd >= 0) {
        (void)posix_fadvise(w->static_pack.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    return true;
}

static bool open_expert_layers_and_cache(ling33_worker *w, char *err, size_t esz)
{
    uint32_t moe_count = 0u;
    uint64_t max_stride = 0u;
    for (uint32_t L = LING33_MOE_FIRST_LAYER; L < w->active_layers; ++L) {
        const uint32_t ml = L - LING33_MOE_FIRST_LAYER;
        char path[1024];
        std::snprintf(path, sizeof path, "%s/experts/layer-%03u.ling33", w->cfg.bundle_dir, L);
        if (!ling33_pack_open(&w->exp_packs[ml], path, false, w->cfg.use_direct_io, err, esz)) {
            return false;
        }
        w->exp_pack_open[ml] = true;
        if (!ling33_validate_expert_layer_pack(&w->exp_packs[ml], L, err, esz)) {
            return false;
        }
        w->exp_slab_off[ml] = w->exp_packs[ml].tensors[0].offset;
        w->exp_fmt[ml]      = static_cast<ling33_expert_format>(w->exp_packs[ml].header.expert_format);
        w->exp_stride[ml]   = w->exp_packs[ml].header.expert_stride;
        if (w->exp_stride[ml] > max_stride) max_stride = w->exp_stride[ml];
        if (w->exp_fmt[ml] == LING33_EXPERT_FMT_FP8) w->fp8_moe_layers++;
        else w->mxfp4_moe_layers++;
        moe_count++;
    }
    if (moe_count == 0u) return true;

    w->cache_slot_stride = max_stride;
    w->total_cache_slots = w->cfg.slots_per_layer * moe_count;
    const size_t pool_bytes = static_cast<size_t>(w->total_cache_slots) * static_cast<size_t>(w->cache_slot_stride);
    if (hipMalloc(reinterpret_cast<void **>(&w->cache_gpu_pool), pool_bytes) != hipSuccess) {
        return set_err(err, esz, "hipMalloc(cache_gpu_pool, %.2f GiB) failed",
                       static_cast<double>(pool_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    if (!ergo_expert_cache_create(&w->cache,
                                  static_cast<uint16_t>(moe_count),
                                  static_cast<uint16_t>(LING33_ROUTED_EXPERTS),
                                  static_cast<uint16_t>(w->cfg.slots_per_layer),
                                  ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                  w->cfg.cache_half_life,
                                  true,
                                  err,
                                  esz)) {
        return false;
    }

    if (hipStreamCreateWithFlags(&w->copy_stream, hipStreamNonBlocking) != hipSuccess) {
        return set_err(err, esz, "hipStreamCreateWithFlags(copy_stream) failed");
    }
    for (int i = 0; i < 2; ++i) {
        if (hipEventCreateWithFlags(&w->copy_ev[i], hipEventDisableTiming) != hipSuccess) {
            return set_err(err, esz, "hipEventCreateWithFlags failed");
        }
    }

    struct iovec iovs[kStageSlots];
    for (uint32_t st = 0u; st < kStageSlots; ++st) {
        if (hipHostMalloc(reinterpret_cast<void **>(&w->stage_host[st]),
                          static_cast<size_t>(w->cache_slot_stride), hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void **>(&w->stage_dev[st]),
                                    w->stage_host[st], 0) != hipSuccess ||
            (reinterpret_cast<uintptr_t>(w->stage_host[st]) & 4095u) != 0u) {
            return set_err(err, esz, "hipHostMallocMapped stage[%u] failed", st);
        }
        iovs[st] = { w->stage_host[st], static_cast<size_t>(w->cache_slot_stride) };
    }

    if (w->cfg.use_direct_io) {
        char ring_err[128];
        if (!k3_io_uring_create(&w->io_ring, iovs, static_cast<uint16_t>(kStageSlots), ring_err, sizeof ring_err)) {
            w->io_ring = nullptr;
        }
    }
    return true;
}

static bool alloc_state_and_scratch(ling33_worker *w, char *err, size_t esz)
{
    if (hipStreamCreate(&w->stream) != hipSuccess) {
        return set_err(err, esz, "hipStreamCreate failed");
    }
    if (hipEventCreateWithFlags(&w->route_ev, hipEventDisableTiming) != hipSuccess) {
        return set_err(err, esz, "hipEventCreateWithFlags(route_ev) failed");
    }
    for (uint32_t L = 0u; L < w->active_layers; ++L) {
        if (ling33_layer_is_kda(L)) {
            const uint32_t ks = static_cast<uint32_t>(ling33_layer_kda_slot(L));
            if (!hip_alloc_zero(reinterpret_cast<void **>(&w->kda_state[ks]), LING33_KDA_STATE_BYTES_PER_LAYER, err, esz, "kda_state") ||
                !hip_alloc_zero(reinterpret_cast<void **>(&w->kda_conv_q[ks]), 3u * LING33_KDA_PROJ_DIM * 4u, err, esz, "kda_conv_q") ||
                !hip_alloc_zero(reinterpret_cast<void **>(&w->kda_conv_k[ks]), 3u * LING33_KDA_PROJ_DIM * 4u, err, esz, "kda_conv_k") ||
                !hip_alloc_zero(reinterpret_cast<void **>(&w->kda_conv_v[ks]), 3u * LING33_KDA_PROJ_DIM * 4u, err, esz, "kda_conv_v")) {
                return false;
            }
        } else {
            const uint32_t ms = static_cast<uint32_t>(ling33_layer_mla_slot(L));
            const size_t kv_bytes  = static_cast<size_t>(w->cfg.max_context) * LING33_KV_CACHE_DIM * 2u;
            const size_t csa_blks  = (static_cast<size_t>(w->cfg.max_context) + 3u) / 4u;
            const size_t csa_bytes = csa_blks * LING33_CSA_HEAD_DIM * 2u;
            if (!hip_alloc_zero(reinterpret_cast<void **>(&w->mla_kv_cache[ms]), kv_bytes, err, esz, "mla_kv") ||
                !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_k_cache[ms]), csa_bytes, err, esz, "csa_k") ||
                !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_tail_wk[ms]), 3u * 128u * 4u, err, esz, "csa_tail_wk") ||
                !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_tail_wkg[ms]), 3u * 128u * 4u, err, esz, "csa_tail_wkg")) {
                return false;
            }
        }
    }

    w->csa_fast_max_blocks = w->cfg.max_context / LING33_CSA_COMPRESS_RATIO;
    w->csa_fast_scratch_bytes = ling33_rocm_csa_fast_scratch_bytes(w->csa_fast_max_blocks);
    if (w->csa_fast_scratch_bytes > 0u) {
        if (hipMalloc(&w->csa_fast_scratch, w->csa_fast_scratch_bytes) != hipSuccess) {
            w->csa_fast_scratch = nullptr;
            w->csa_fast_scratch_bytes = 0u;
        }
    }

    const size_t T = w->scratch_rows;
    if (!hip_alloc_zero(reinterpret_cast<void **>(&w->x_f32), T * 4096u * 4u, err, esz, "x_f32") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->x_norm_f32), T * 4096u * 4u, err, esz, "x_norm_f32") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->buf_a_f32), T * 12288u * 4u, err, esz, "buf_a") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->buf_b_f32), T * 10240u * 4u, err, esz, "buf_b") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->buf_c_f32), T * 8192u * 4u, err, esz, "buf_c") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->buf_d_f32), T * 8192u * 4u, err, esz, "buf_d") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->buf_e_f32), T * 8192u * 4u, err, esz, "buf_e") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->buf_small_f32), T * 4096u * 4u, err, esz, "buf_small") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->mla_q_full_f32), T * 64u * 576u * 4u, err, esz, "mla_q_full") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->mla_ctx_f32), T * 64u * 512u * 4u, err, esz, "mla_ctx") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_raw_wk_f32), (T + 3u) * 128u * 4u, err, esz, "csa_raw_wk") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_raw_wkg_f32), (T + 3u) * 128u * 4u, err, esz, "csa_raw_wkg") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_q_idx_f32), T * 32u * 128u * 4u, err, esz, "csa_q_idx") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_wt_f32), T * 32u * 4u, err, esz, "csa_wt") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_top_blocks), T * 512u * 4u, err, esz, "csa_top_blocks") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->csa_top_counts), T * 4u, err, esz, "csa_top_counts") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->router_logits_f32), T * 512u * 4u, err, esz, "router_logits") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->topk_idx_dev), T * 8u * 4u, err, esz, "topk_idx") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->topk_wt_dev), T * 8u * 4u, err, esz, "topk_wt") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->moe_in_gather_f32), T * 4096u * 4u, err, esz, "moe_in") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->moe_gate_f32), T * 1280u * 4u, err, esz, "moe_gate") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->moe_up_f32), T * 1280u * 4u, err, esz, "moe_up") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->moe_down_f32), T * 4096u * 4u, err, esz, "moe_down") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->moe_slots_f32), T * 8u * 4096u * 4u, err, esz, "moe_slots") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->moe_slot_wt_f32), T * 8u * 4u, err, esz, "moe_slot_wt") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->moe_accum_f32), T * 4096u * 4u, err, esz, "moe_accum") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->logits_dev_f32), LING33_VOCAB_SIZE * 4u, err, esz, "logits") ||
        !hip_alloc_zero(reinterpret_cast<void **>(&w->embed_row_dev), T * 4096u * 2u, err, esz, "embed_row_dev")) {
        return false;
    }

    if (hipHostMalloc(reinterpret_cast<void **>(&w->topk_idx_host), T * 8u * 4u, 0) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&w->topk_wt_host), T * 8u * 4u, 0) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&w->embed_row_host), T * 4096u * 2u, 0) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&w->layer_tok_idx_h), T * 8u * 4u, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(reinterpret_cast<void **>(&w->layer_tok_idx_d), w->layer_tok_idx_h, 0) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&w->layer_tok_slot_h), T * 8u * 4u, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(reinterpret_cast<void **>(&w->layer_tok_slot_d), w->layer_tok_slot_h, 0) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void **>(&w->layer_tok_wt_h), T * 8u * 4u, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(reinterpret_cast<void **>(&w->layer_tok_wt_d), w->layer_tok_wt_h, 0) != hipSuccess) {
        return set_err(err, esz, "hipHostMalloc scratch failed");
    }
    return true;
}

/* Execute one routed expert on `n_tok` gathered tokens in `w->moe_in_gather_f32` and store raw
 * outputs + weights into deterministic ascending-ID slots (100% cache-order-invariant for all T). */
static bool run_one_expert(ling33_worker       *w,
                           uint32_t             layer,
                           ling33_expert_format fmt,
                           const uint8_t       *exp_ptr,
                           uint32_t             flat_off,
                           uint32_t             n_tok,
                           float                swiglu_limit)
{
    hipStream_t s = w->stream;
    const float *in_ptr = w->moe_in_gather_f32;
    if (n_tok == 1u) {
        in_ptr = w->x_norm_f32 + static_cast<size_t>(w->layer_tok_idx_h[flat_off]) * 4096u;
    } else {
        if (!ling33_rocm_gather_rows_f32(w->moe_in_gather_f32, w->x_norm_f32,
                                         w->layer_tok_idx_d + flat_off, n_tok, 4096u, s)) {
            return false;
        }
    }

    if (fmt == LING33_EXPERT_FMT_FP8) {
        const uint8_t *gw = exp_ptr + LING33_FP8_EXPERT_GATE_W_OFF;
        const uint8_t *uw = exp_ptr + LING33_FP8_EXPERT_UP_W_OFF;
        const uint8_t *dw = exp_ptr + LING33_FP8_EXPERT_DOWN_W_OFF;
        const float   *gs = reinterpret_cast<const float *>(exp_ptr + LING33_FP8_EXPERT_GATE_S_OFF);
        const float   *us = reinterpret_cast<const float *>(exp_ptr + LING33_FP8_EXPERT_UP_S_OFF);
        const float   *ds = reinterpret_cast<const float *>(exp_ptr + LING33_FP8_EXPERT_DOWN_S_OFF);
        if (!ling33_rocm_fp8_matmul_f32(w->moe_gate_f32, gw, gs, in_ptr, n_tok, 1280u, 4096u, s) ||
            !ling33_rocm_fp8_matmul_f32(w->moe_up_f32,   uw, us, in_ptr, n_tok, 1280u, 4096u, s) ||
            !ling33_rocm_swiglu_f32(w->moe_gate_f32, w->moe_gate_f32, w->moe_up_f32, n_tok, 1280u, swiglu_limit, s) ||
            !ling33_rocm_fp8_matmul_f32(w->moe_down_f32, dw, ds, w->moe_gate_f32, n_tok, 4096u, 1280u, s)) {
            return false;
        }
    } else {
        const uint8_t *gw = exp_ptr + LING33_MXFP4_EXPERT_GATE_OFF;
        const uint8_t *uw = exp_ptr + LING33_MXFP4_EXPERT_UP_OFF;
        const uint8_t *dw = exp_ptr + LING33_MXFP4_EXPERT_DOWN_OFF;
        if (!ling33_rocm_mxfp4_matmul_f32(w->moe_gate_f32, gw, in_ptr, n_tok, 1280u, 4096u, s) ||
            !ling33_rocm_mxfp4_matmul_f32(w->moe_up_f32,   uw, in_ptr, n_tok, 1280u, 4096u, s) ||
            !ling33_rocm_swiglu_f32(w->moe_gate_f32, w->moe_gate_f32, w->moe_up_f32, n_tok, 1280u, swiglu_limit, s) ||
            !ling33_rocm_mxfp4_matmul_f32(w->moe_down_f32, dw, w->moe_gate_f32, n_tok, 4096u, 1280u, s)) {
            return false;
        }
    }
    (void)layer;

    return ling33_rocm_scatter_store_rows_wt_f32(w->moe_slots_f32, w->moe_slot_wt_f32,
                                                 w->moe_down_f32,
                                                 w->layer_tok_slot_d + flat_off,
                                                 w->layer_tok_wt_d + flat_off,
                                                 n_tok, 4096u, s);
}

static bool run_moe_layer(ling33_worker *w, uint32_t L, uint32_t T, bool is_prefill, char *err, size_t esz)
{
    const layer_dev &ld = w->layers[L];
    const uint32_t ml = L - LING33_MOE_FIRST_LAYER;
    const float swiglu_lim = ling33_layer_swiglu_limit(L);
    hipStream_t s = w->stream;

    /* 1. Router logits + group-limited top-8 selection + D2H copy + route_ev */
    if (!ling33_rocm_bf16_matmul_f32(w->router_logits_f32, ld.moe_static.router_w_bf16, w->x_norm_f32, T, 512u, 4096u, s) ||
        !ling33_rocm_moe_route_f32(w->topk_idx_dev, w->topk_wt_dev, w->router_logits_f32, ld.moe_static.router_bias_f32,
                                   T, LING33_ROUTED_SCALING_FACTOR, s)) {
        return set_err(err, esz, "router failed at L%u", L);
    }

    if (hipMemcpyAsync(w->topk_idx_host, w->topk_idx_dev, static_cast<size_t>(T) * 8u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipMemcpyAsync(w->topk_wt_host,  w->topk_wt_dev,  static_cast<size_t>(T) * 8u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipEventRecord(w->route_ev, s) != hipSuccess) {
        return set_err(err, esz, "router D2H / route_ev failed at L%u", L);
    }

    /* 2. Queue Shared Expert immediately onto GPU stream while CPU waits ONLY on route_ev!
     *    Because w->stream is FIFO, route_ev guarantees layer L-1's kernels finished reading
     *    stage_dev/cache_pool/layer_tok_* while L's Shared Expert overlaps CPU planning + Wave-0 I/O! */
    if (!ling33_rocm_fp8_matmul_f32(w->moe_gate_f32, ld.moe_static.shared_gate.w, ld.moe_static.shared_gate.s,
                                    w->x_norm_f32, T, 1280u, 4096u, s) ||
        !ling33_rocm_fp8_matmul_f32(w->moe_up_f32, ld.moe_static.shared_up.w, ld.moe_static.shared_up.s,
                                    w->x_norm_f32, T, 1280u, 4096u, s) ||
        !ling33_rocm_swiglu_f32(w->moe_gate_f32, w->moe_gate_f32, w->moe_up_f32, T, 1280u, swiglu_lim, s) ||
        !ling33_rocm_fp8_matmul_f32(w->moe_accum_f32, ld.moe_static.shared_down.w, ld.moe_static.shared_down.s,
                                    w->moe_gate_f32, T, 4096u, 1280u, s)) {
        return set_err(err, esz, "shared expert failed at L%u", L);
    }

    if (hipEventSynchronize(w->route_ev) != hipSuccess) {
        return set_err(err, esz, "route_ev sync failed before MoE dispatch at L%u", L);
    }

    /* 3. Group active experts in ascending expert ID (LBA) order for cache-order-invariant accumulation */
    std::vector<uint32_t> exp_toks[LING33_ROUTED_EXPERTS];
    std::vector<float>    exp_wts[LING33_ROUTED_EXPERTS];
    uint16_t active_ids[LING33_ROUTED_EXPERTS];
    uint16_t n_active = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t e = w->topk_idx_host[t * 8u + k];
            const float    wt = w->topk_wt_host[t * 8u + k];
            if (e < LING33_ROUTED_EXPERTS) {
                exp_toks[e].push_back(t);
                exp_wts[e].push_back(wt);
            }
        }
    }
    uint32_t tok_rank[kMaxChunkCap] = {};
    uint32_t exp_off[LING33_ROUTED_EXPERTS];
    uint32_t exp_cnt[LING33_ROUTED_EXPERTS];
    uint32_t flat_cursor = 0u;
    for (uint32_t e = 0u; e < LING33_ROUTED_EXPERTS; ++e) {
        exp_off[e] = flat_cursor;
        exp_cnt[e] = static_cast<uint32_t>(exp_toks[e].size());
        if (exp_cnt[e] > 0u) {
            active_ids[n_active++] = static_cast<uint16_t>(e);
            for (uint32_t j = 0u; j < exp_cnt[e]; ++j) {
                const uint32_t tidx = exp_toks[e][j];
                w->layer_tok_idx_h[flat_cursor]  = tidx;
                w->layer_tok_slot_h[flat_cursor] = tidx * 8u + tok_rank[tidx]++;
                w->layer_tok_wt_h[flat_cursor]   = exp_wts[e][j];
                flat_cursor++;
            }
        }
    }

    /* 4. Plan Global-DLFU cache hits & misses */
    uint32_t admit_slot[LING33_ROUTED_EXPERTS];
    for (uint32_t e = 0u; e < LING33_ROUTED_EXPERTS; ++e) admit_slot[e] = ERGO_EXPERT_CACHE_NO_SLOT;
    uint16_t hit_ids[LING33_ROUTED_EXPERTS];
    uint32_t hit_slots[LING33_ROUTED_EXPERTS];
    uint16_t miss_ids[LING33_ROUTED_EXPERTS];
    uint16_t n_hits = 0u, n_misses = 0u;

    if (is_prefill && T > 1u) {
        uint8_t prot_mask[LING33_ROUTED_EXPERTS];
        double  exp_scores[LING33_ROUTED_EXPERTS];
        std::memset(prot_mask, 0, sizeof prot_mask);
        std::memset(exp_scores, 0, sizeof exp_scores);
        const uint32_t pow_n = (w->cfg.cache_prefill_pow >= 1u) ? w->cfg.cache_prefill_pow : 1u;
        for (uint16_t i = 0u; i < n_active; ++i) {
            const uint16_t e = active_ids[i];
            /* Recency-weighted score: ((t+1)/T)^pow_n for prefill-to-decode warming */
            double sc = 0.0;
            for (uint32_t t : exp_toks[e]) {
                const double r = static_cast<double>(t + 1u) / static_cast<double>(T);
                double term = r;
                for (uint32_t p = 1u; p < pow_n; ++p) term *= r;
                sc += term;
            }
            exp_scores[e] = sc;
            const uint32_t sl = ergo_expert_cache_lookup(w->cache, static_cast<uint16_t>(ml), e);
            if (sl != ERGO_EXPERT_CACHE_NO_SLOT) {
                prot_mask[e] = 1u;
                hit_ids[n_hits] = e;
                hit_slots[n_hits] = sl;
                n_hits++;
                w->stats.cache_hits++;
                w->stats.prefill_hits++;
            } else {
                miss_ids[n_misses++] = e;
                w->stats.cache_misses++;
                w->stats.prefill_misses++;
            }
        }
        if (!ergo_expert_cache_plan_prefill_warm(w->cache, static_cast<uint16_t>(ml),
                                                 exp_scores, static_cast<uint16_t>(LING33_ROUTED_EXPERTS),
                                                 prot_mask, admit_slot, err, esz)) {
            return false;
        }
    } else {
        ergo_expert_cache_access accesses[LING33_ROUTED_EXPERTS];
        if (!ergo_expert_cache_plan(w->cache, static_cast<uint16_t>(ml),
                                    active_ids, n_active, accesses, err, esz)) {
            return false;
        }
        for (uint16_t i = 0u; i < n_active; ++i) {
            const uint16_t e = active_ids[i];
            if (accesses[i].hit) {
                hit_ids[n_hits] = e;
                hit_slots[n_hits] = accesses[i].source_slot;
                n_hits++;
                w->stats.cache_hits++;
                if (is_prefill) w->stats.prefill_hits++; else w->stats.decode_hits++;
            } else {
                admit_slot[e] = accesses[i].admit ? accesses[i].destination_slot : ERGO_EXPERT_CACHE_NO_SLOT;
                miss_ids[n_misses++] = e;
                w->stats.cache_misses++;
                if (is_prefill) w->stats.prefill_misses++; else w->stats.decode_misses++;
            }
        }
    }

    auto abort_and_fail = [&](const char *msg) -> bool {
        drain_ring_best_effort(w);
        if (w->copy_stream) (void)hipStreamSynchronize(w->copy_stream);
        (void)hipStreamSynchronize(s);
        ergo_expert_cache_abort(w->cache);
        if (err && esz && !err[0]) std::snprintf(err, esz, "%s", msg);
        return false;
    };

    const bool use_uring = (w->io_ring != nullptr && w->exp_packs[ml].direct_fd >= 0);
    const uint64_t stride = w->exp_stride[ml];
    const ling33_expert_format fmt = w->exp_fmt[ml];
    w->stats.expert_io_bytes += static_cast<uint64_t>(n_misses) * stride;

    struct pending_read {
        uint64_t foff;
        uint32_t expected;
        uint8_t *dst;
    };
    pending_read preads[kStageSlots];

    auto submit_wave = [&](uint32_t wave) -> bool {
        const uint32_t base_i = wave * kWaveExperts;
        const uint32_t cnt    = (n_misses - base_i < kWaveExperts) ? (n_misses - base_i) : kWaveExperts;
        const uint32_t half   = wave & 1u;
        if (use_uring) {
            k3_io_request reqs[kWaveExperts];
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t e    = miss_ids[base_i + j];
                const uint16_t st   = static_cast<uint16_t>(half * kWaveExperts + j);
                const uint64_t foff = w->exp_slab_off[ml] + static_cast<uint64_t>(e) * stride;
                preads[st] = { foff, static_cast<uint32_t>(stride), w->stage_host[st] };
                reqs[j]    = { w->exp_packs[ml].direct_fd, foff, static_cast<uint32_t>(stride), st, st };
            }
            return k3_io_uring_submit(w->io_ring, reqs, static_cast<uint16_t>(cnt), err, esz);
        }
        const double rw0 = now_ms();
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t e    = miss_ids[base_i + j];
            const uint32_t st   = half * kWaveExperts + j;
            const uint64_t foff = w->exp_slab_off[ml] + static_cast<uint64_t>(e) * stride;
            if (!pread_exact(w->exp_packs[ml].fd, w->stage_host[st], static_cast<size_t>(stride), foff)) {
                return set_err(err, esz, "pread expert L%u E%u failed", L, e);
            }
        }
        w->stats.expert_reap_wait_ms += (now_ms() - rw0);
        return true;
    };

    auto reap_wave = [&](uint32_t wave) -> bool {
        if (!use_uring) return true;
        const double rw0 = now_ms();
        const uint32_t base_i = wave * kWaveExperts;
        const uint32_t cnt    = (n_misses - base_i < kWaveExperts) ? (n_misses - base_i) : kWaveExperts;
        const uint32_t half   = wave & 1u;
        const uint16_t lo_bi  = static_cast<uint16_t>(half * kWaveExperts);
        const uint16_t hi_bi  = static_cast<uint16_t>(lo_bi + cnt);
        uint32_t need = cnt;
        k3_io_completion comps[kStageSlots];
        while (need > 0u) {
            uint16_t got = 0u;
            if (!k3_io_uring_wait(w->io_ring, comps, static_cast<uint16_t>(kStageSlots), &got, err, esz)) {
                return false;
            }
            for (uint16_t c = 0u; c < got; ++c) {
                const uint16_t bi = comps[c].buffer_index;
                if (bi < lo_bi || bi >= hi_bi || comps[c].result < 0) {
                    return set_err(err, esz, "io_uring error at L%u bi=%u res=%d", L, bi, comps[c].result);
                }
                const pending_read &pr = preads[bi];
                if (static_cast<uint32_t>(comps[c].result) < pr.expected) {
                    const uint32_t done = static_cast<uint32_t>(comps[c].result);
                    if (!pread_exact(w->exp_packs[ml].fd, pr.dst + done, pr.expected - done, pr.foff + done)) {
                        return set_err(err, esz, "short-read tail failed at L%u", L);
                    }
                }
                need--;
            }
        }
        w->stats.expert_reap_wait_ms += (now_ms() - rw0);
        return true;
    };

    /* For complete 1,024-row prefill chunks, read each distinct expert once and split
     * its sorted token list at 512 so GEMV/WMMA dispatch matches chunk=512 byte-for-byte. */
    auto run_group = [&](uint32_t e, const uint8_t *weights) -> bool {
        const uint32_t off = exp_off[e], count = exp_cnt[e];
        if (is_prefill && T == 1024u) {
            const uint32_t *ids = w->layer_tok_idx_h + off;
            const uint32_t first = static_cast<uint32_t>(std::lower_bound(ids, ids + count, 512u) - ids);
            if (first > 0u && first < count) {
                return run_one_expert(w, L, fmt, weights, off, first, swiglu_lim) &&
                       run_one_expert(w, L, fmt, weights, off + first, count - first, swiglu_lim);
            }
        }
        return run_one_expert(w, L, fmt, weights, off, count, swiglu_lim);
    };

    /* 5. Submit Wave 0 misses BEFORE running Hit experts (overlaps NVMe I/O with Shared + Hit GPU compute!) */
    const uint32_t n_waves = (n_misses + kWaveExperts - 1u) / kWaveExperts;
    w->stats.expert_io_waves += n_waves;
    double io_t0 = 0.0;
    if (n_waves > 0u) {
        io_t0 = now_ms();
        if (!submit_wave(0u)) return abort_and_fail("submit_wave(0) failed");
    }

    /* 6. Launch all resident HIT experts on GPU */
    for (uint16_t i = 0u; i < n_hits; ++i) {
        const uint16_t e = hit_ids[i];
        if (!run_group(e, cache_slot_ptr(w, hit_slots[i]))) {
            return abort_and_fail("run_one_expert(hit) failed");
        }
    }

    /* 7. Process miss waves with ping-pong double buffering + async cache admission */
    for (uint32_t wave = 0u; wave < n_waves; ++wave) {
        if (!reap_wave(wave)) return abort_and_fail("reap_wave failed");
        w->stats.expert_io_ms += (now_ms() - io_t0);

        const uint32_t base_i = wave * kWaveExperts;
        const uint32_t cnt    = (n_misses - base_i < kWaveExperts) ? (n_misses - base_i) : kWaveExperts;
        const uint32_t half   = wave & 1u;

        /* Submit next wave immediately on the opposite ping-pong half */
        if (wave + 1u < n_waves) {
            if (wave >= 1u) {
                /* Wait until compute & D2D copy finished reading the opposite half */
                if (hipStreamSynchronize(s) != hipSuccess ||
                    hipEventSynchronize(w->copy_ev[(wave + 1u) & 1u]) != hipSuccess) {
                    return abort_and_fail("ping-pong sync failed");
                }
            }
            io_t0 = now_ms();
            if (!submit_wave(wave + 1u)) return abort_and_fail("submit_wave(next) failed");
        }

        /* Run miss experts directly from HIP-mapped staging buffers (zero-copy!) and admit to cache */
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t e  = miss_ids[base_i + j];
            const uint32_t st = half * kWaveExperts + j;
            if (!run_group(e, w->stage_dev[st])) {
                return abort_and_fail("run_one_expert(miss) failed");
            }
            if (admit_slot[e] != ERGO_EXPERT_CACHE_NO_SLOT) {
                if (hipMemcpyAsync(cache_slot_ptr(w, admit_slot[e]), w->stage_host[st],
                                   static_cast<size_t>(stride), hipMemcpyHostToDevice, w->copy_stream) != hipSuccess) {
                    return abort_and_fail("async cache admission failed");
                }
            }
        }
        if (hipEventRecord(w->copy_ev[half], w->copy_stream) != hipSuccess) {
            return abort_and_fail("hipEventRecord failed");
        }
    }

    if (n_waves > 0u) {
        if (hipStreamSynchronize(w->copy_stream) != hipSuccess) {
            return abort_and_fail("copy_stream sync failed");
        }
    }

    if (!ergo_expert_cache_commit(w->cache, err, esz)) {
        return abort_and_fail("ergo_expert_cache_commit failed");
    }

    if (!ling33_rocm_moe_reduce8_fma_f32(w->moe_accum_f32, w->moe_slots_f32, w->moe_slot_wt_f32, T, 4096u, s)) {
        return set_err(err, esz, "MoE deterministic reduce8_fma failed at L%u", L);
    }

    /* Residual add: x += moe_accum */
    if (!ling33_rocm_add_scaled_f32(w->x_f32, w->moe_accum_f32, 1.0f, static_cast<uint64_t>(T) * 4096u, s)) {
        return set_err(err, esz, "MoE residual add failed at L%u", L);
    }
    return true;
}

static bool lookup_single_embed_f32(ling33_worker *w, uint32_t tid, float *out_4096, char *err, size_t esz)
{
    if (tid >= LING33_VOCAB_SIZE) return set_err(err, esz, "token id %u out of vocab", tid);
    uint16_t raw[4096];
    if (w->cfg.disk_embed) {
        const uint64_t off = w->embed_file_off + static_cast<uint64_t>(tid) * 4096u * 2u;
        if (!pread_exact(w->static_pack.fd, raw, sizeof raw, off)) {
            return set_err(err, esz, "disk-embed pread failed for tok %u", tid);
        }
    } else {
        if (hipMemcpy(raw, w->embed_gpu_bf16 + static_cast<size_t>(tid) * 4096u, sizeof raw, hipMemcpyDeviceToHost) != hipSuccess) {
            return set_err(err, esz, "embed D2H failed for tok %u", tid);
        }
    }
    for (uint32_t i = 0u; i < 4096u; ++i) {
        uint32_t u = static_cast<uint32_t>(raw[i]) << 16u;
        std::memcpy(&out_4096[i], &u, 4u);
    }
    return true;
}

static bool forward_chunk(ling33_worker  *w,
                          const uint32_t *token_ids,
                          uint32_t        T,
                          bool            is_prefill,
                          bool            record_verify_snaps,
                          char           *err,
                          size_t          esz)
{
    hipStream_t s = w->stream;
    const uint32_t pos0 = w->seq_pos;
    if (T == 0u || T > w->scratch_rows) {
        return set_err(err, esz, "chunk T=%u exceeds scratch_rows=%u", T, w->scratch_rows);
    }
    if (pos0 + T > w->cfg.max_context) {
        return set_err(err, esz, "context overflow: pos0=%u T=%u max=%u", pos0, T, w->cfg.max_context);
    }
    if (record_verify_snaps && T > LING33_DSPARK_BLOCK_SIZE + 1u) {
        return set_err(err, esz, "verify chunk T=%u exceeds block_size+1", T);
    }

    /* 1. Embedding lookup -> w->x_f32 [T, 4096] */
    if (w->cfg.disk_embed) {
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t tid = token_ids[t];
            if (tid >= LING33_VOCAB_SIZE) return set_err(err, esz, "token id %u out of vocab", tid);
            const uint64_t off = w->embed_file_off + static_cast<uint64_t>(tid) * 4096u * 2u;
            if (!pread_exact(w->static_pack.fd, w->embed_row_host + static_cast<size_t>(t) * 4096u, 4096u * 2u, off)) {
                return set_err(err, esz, "disk-embed pread failed for tok %u", tid);
            }
        }
        if (hipMemcpyAsync(w->embed_row_dev, w->embed_row_host, static_cast<size_t>(T) * 4096u * 2u,
                           hipMemcpyHostToDevice, s) != hipSuccess) {
            return set_err(err, esz, "embed H2D failed");
        }
    } else {
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t tid = token_ids[t];
            if (tid >= LING33_VOCAB_SIZE) return set_err(err, esz, "token id %u out of vocab", tid);
            if (hipMemcpyAsync(w->embed_row_dev + static_cast<size_t>(t) * 4096u,
                               w->embed_gpu_bf16 + static_cast<size_t>(tid) * 4096u,
                               4096u * 2u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
                return set_err(err, esz, "embed D2D failed");
            }
        }
    }
    if (!ling33_rocm_bf16_to_f32(w->x_f32, w->embed_row_dev, static_cast<uint64_t>(T) * 4096u, s)) {
        return set_err(err, esz, "embed bf16->f32 failed");
    }

    if (w->cache && is_prefill && T > 1u) {
        ergo_expert_cache_advance_prefill_epoch(w->cache, T);
    }

    /* 2. 72 Decoder Layers */
    for (uint32_t L = 0u; L < w->active_layers; ++L) {
        const layer_dev &ld = w->layers[L];

        /* Input RMSNorm */
        if (!ling33_rocm_rmsnorm_f32(w->x_norm_f32, w->x_f32, ld.in_norm_bf16, T, 4096u, LING33_RMS_NORM_EPS, s)) {
            return set_err(err, esz, "input_layernorm failed L%u", L);
        }

        if (!ld.is_mla) {
            /* ---- KDA Layer ---- */
            const uint32_t ks = static_cast<uint32_t>(ling33_layer_kda_slot(L));
            /* Q, K, V, F, beta projections batched across all T tokens */
            if (!ling33_rocm_fp8_matmul_f32(w->buf_a_f32, ld.kda.q_proj.w, ld.kda.q_proj.s, w->x_norm_f32, T, 8192u, 4096u, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_b_f32, ld.kda.k_proj.w, ld.kda.k_proj.s, w->x_norm_f32, T, 8192u, 4096u, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_c_f32, ld.kda.v_proj.w, ld.kda.v_proj.s, w->x_norm_f32, T, 8192u, 4096u, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_d_f32, ld.kda.f_proj.w, ld.kda.f_proj.s, w->x_norm_f32, T, 8192u, 4096u, s) ||
                !ling33_rocm_bf16_matmul_f32(w->buf_small_f32, ld.kda.b_proj_bf16, w->x_norm_f32, T, 64u, 4096u, s)) {
                return set_err(err, esz, "KDA proj failed L%u", L);
            }
            if (record_verify_snaps && T > 1u) {
                /* Fused in-register per-step verify snapshots: 1 conv + 1 recurrent launch, zero extra state D2D copies! */
                float *cq_snap = w->verify_kda_conv_buf + (static_cast<size_t>(ks) * 3u + 0u) * 3u * 8192u;
                float *ck_snap = w->verify_kda_conv_buf + (static_cast<size_t>(ks) * 3u + 1u) * 3u * 8192u;
                float *cv_snap = w->verify_kda_conv_buf + (static_cast<size_t>(ks) * 3u + 2u) * 3u * 8192u;
                float *st_snap = w->verify_kda_state_buf + static_cast<size_t>(ks) * LING33_KDA_STATE_FLOATS_PER_LAYER;
                if (!ling33_rocm_kda_conv1d_silu_snaps_f32(w->buf_a_f32, w->kda_conv_q[ks], cq_snap, kKdaTotalConvFloats,
                                                           w->buf_a_f32, ld.kda.q_conv_bf16, T, 8192u, s) ||
                    !ling33_rocm_kda_conv1d_silu_snaps_f32(w->buf_b_f32, w->kda_conv_k[ks], ck_snap, kKdaTotalConvFloats,
                                                           w->buf_b_f32, ld.kda.k_conv_bf16, T, 8192u, s) ||
                    !ling33_rocm_kda_conv1d_silu_snaps_f32(w->buf_c_f32, w->kda_conv_v[ks], cv_snap, kKdaTotalConvFloats,
                                                           w->buf_c_f32, ld.kda.v_conv_bf16, T, 8192u, s) ||
                    !ling33_rocm_kda_recurrent_snaps_f32(w->buf_e_f32, w->kda_state[ks], st_snap, kKdaTotalStateFloats,
                                                         w->buf_a_f32, w->buf_b_f32, w->buf_c_f32,
                                                         w->buf_d_f32, w->buf_small_f32,
                                                         ld.kda.A_log_f32, ld.kda.dt_bias_f32,
                                                         T, 64u, 128u, LING33_KDA_LOWER_BOUND, s)) {
                    return set_err(err, esz, "KDA verify fused snaps failed L%u", L);
                }
            } else {
                if (!ling33_rocm_kda_conv1d_silu_f32(w->buf_a_f32, w->kda_conv_q[ks], w->buf_a_f32, ld.kda.q_conv_bf16, T, 8192u, s) ||
                    !ling33_rocm_kda_conv1d_silu_f32(w->buf_b_f32, w->kda_conv_k[ks], w->buf_b_f32, ld.kda.k_conv_bf16, T, 8192u, s) ||
                    !ling33_rocm_kda_conv1d_silu_f32(w->buf_c_f32, w->kda_conv_v[ks], w->buf_c_f32, ld.kda.v_conv_bf16, T, 8192u, s) ||
                    !ling33_rocm_kda_recurrent_f32(w->buf_e_f32, w->kda_state[ks],
                                                   w->buf_a_f32, w->buf_b_f32, w->buf_c_f32,
                                                   w->buf_d_f32, w->buf_small_f32,
                                                   ld.kda.A_log_f32, ld.kda.dt_bias_f32,
                                                   T, 64u, 128u, LING33_KDA_LOWER_BOUND, s)) {
                    return set_err(err, esz, "KDA recurrent failed L%u", L);
                }
            }
            if (!ling33_rocm_fp8_matmul_f32(w->buf_d_f32, ld.kda.g_proj.w, ld.kda.g_proj.s, w->x_norm_f32, T, 8192u, 4096u, s) ||
                !ling33_rocm_kda_o_norm_sigmoid_f32(w->buf_e_f32, w->buf_e_f32, w->buf_d_f32, ld.kda.o_norm_bf16,
                                                    T, 64u, 128u, LING33_RMS_NORM_EPS, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_small_f32, ld.kda.o_proj.w, ld.kda.o_proj.s, w->buf_e_f32, T, 4096u, 8192u, s) ||
                !ling33_rocm_add_scaled_f32(w->x_f32, w->buf_small_f32, 1.0f, static_cast<uint64_t>(T) * 4096u, s)) {
                return set_err(err, esz, "KDA out failed L%u", L);
            }
        } else {
            /* ---- Absorbed MLA + CSA Lightning Indexer Layer ---- */
            const uint32_t ms = static_cast<uint32_t>(ling33_layer_mla_slot(L));
            /* q_lora [T, 1536] -> buf_small_f32; q_raw [T, 64*192=12288] -> buf_a_f32 */
            if (!ling33_rocm_fp8_matmul_f32(w->buf_small_f32, ld.mla.q_a_proj.w, ld.mla.q_a_proj.s, w->x_norm_f32, T, 1536u, 4096u, s) ||
                !ling33_rocm_rmsnorm_f32(w->buf_small_f32, w->buf_small_f32, ld.mla.q_a_norm_bf16, T, 1536u, LING33_RMS_NORM_EPS, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_a_f32, ld.mla.q_b_proj.w, ld.mla.q_b_proj.s, w->buf_small_f32, T, 12288u, 1536u, s) ||
                !ling33_rocm_mla_absorb_q_f32(w->mla_q_full_f32, w->buf_a_f32, ld.mla.w_kc_bf16, T, pos0, LING33_ROPE_THETA, s)) {
                return set_err(err, esz, "MLA Q absorb failed L%u", L);
            }

            /* kv_a [T, 576] -> buf_b_f32; split latent [T, 512] -> buf_c_f32 & k_rot [T, 64] -> buf_d_f32 in 1 kernel! */
            if (!ling33_rocm_fp8_matmul_f32(w->buf_b_f32, ld.mla.kv_a_proj.w, ld.mla.kv_a_proj.s, w->x_norm_f32, T, 576u, 4096u, s) ||
                !ling33_rocm_mla_split_kv_f32(w->buf_c_f32, w->buf_d_f32, w->buf_b_f32, T, s)) {
                return set_err(err, esz, "MLA kv_a/split failed L%u", L);
            }
            if (!ling33_rocm_rmsnorm_f32(w->buf_c_f32, w->buf_c_f32, ld.mla.kv_a_norm_bf16, T, 512u, LING33_RMS_NORM_EPS, s) ||
                !ling33_rocm_mla_write_kv_cache(w->mla_kv_cache[ms], w->buf_c_f32, w->buf_d_f32, T, pos0, LING33_ROPE_THETA, s)) {
                return set_err(err, esz, "MLA KV cache write failed L%u", L);
            }

            /* CSA compressed block pooling: prepend 0..3 buffered tail tokens + new T tokens */
            const uint32_t rem0 = pos0 % LING33_CSA_COMPRESS_RATIO;
            if (rem0 > 0u) {
                if (hipMemcpyAsync(w->csa_raw_wk_f32, w->csa_tail_wk[ms], rem0 * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
                    hipMemcpyAsync(w->csa_raw_wkg_f32, w->csa_tail_wkg[ms], rem0 * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
                    return set_err(err, esz, "CSA tail prepend failed L%u", L);
                }
            }
            if (!ling33_rocm_bf16_matmul_f32(w->csa_raw_wk_f32 + rem0 * 128u, ld.mla.idx_wk_bf16, w->x_norm_f32, T, 128u, 4096u, s) ||
                !ling33_rocm_bf16_matmul_f32(w->csa_raw_wkg_f32 + rem0 * 128u, ld.mla.idx_wk_gate_bf16, w->x_norm_f32, T, 128u, 4096u, s)) {
                return set_err(err, esz, "CSA wk/wk_gate failed L%u", L);
            }
            const uint32_t total_raw   = rem0 + T;
            const uint32_t n_new_blks  = total_raw / LING33_CSA_COMPRESS_RATIO;
            const uint32_t rem_after   = total_raw % LING33_CSA_COMPRESS_RATIO;
            const uint32_t first_blk   = pos0 / LING33_CSA_COMPRESS_RATIO;
            if (n_new_blks > 0u) {
                if (!ling33_rocm_csa_pool_blocks(w->csa_k_cache[ms], w->csa_raw_wk_f32, w->csa_raw_wkg_f32,
                                                 ld.mla.idx_wk_gate_ape_bf16, ld.mla.idx_k_norm_w_bf16, ld.mla.idx_k_norm_b_bf16,
                                                 n_new_blks, first_blk, LING33_RMS_NORM_EPS, LING33_ROPE_THETA, s)) {
                    return set_err(err, esz, "CSA block pool failed L%u", L);
                }
            }
            if (rem_after > 0u) {
                const size_t tail_off = static_cast<size_t>(n_new_blks * LING33_CSA_COMPRESS_RATIO) * 128u;
                if (hipMemcpyAsync(w->csa_tail_wk[ms], w->csa_raw_wk_f32 + tail_off, rem_after * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
                    hipMemcpyAsync(w->csa_tail_wkg[ms], w->csa_raw_wkg_f32 + tail_off, rem_after * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
                    return set_err(err, esz, "CSA tail save failed L%u", L);
                }
            }
            if (record_verify_snaps && T > 1u) {
                for (uint32_t t = 0u; t + 1u < T; ++t) {
                    const uint32_t rem_t = (rem0 + t + 1u) % LING33_CSA_COMPRESS_RATIO;
                    float *td = w->verify_csa_tail[t] + ms * 2u * 3u * 128u;
                    if (rem_t > 0u) {
                        const size_t off_t = static_cast<size_t>(rem0 + t + 1u - rem_t) * 128u;
                        if (hipMemcpyAsync(td, w->csa_raw_wk_f32 + off_t, rem_t * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
                            hipMemcpyAsync(td + 3u * 128u, w->csa_raw_wkg_f32 + off_t, rem_t * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
                            return set_err(err, esz, "CSA verify snapshot copy failed L%u step %u", L, t);
                        }
                    }
                }
            }

            /* Only run CSA block selector when any token in chunk reaches >= 2052 total visible tokens! */
            const int32_t  *sel_blks = nullptr;
            const uint32_t *sel_cnts = nullptr;
            if (pos0 + T >= LING33_CSA_MIN_SPARSE_TOKENS) {
                if (!ling33_rocm_bf16_matmul_f32(w->csa_q_idx_f32, ld.mla.idx_wq_b_bf16, w->buf_small_f32, T, 4096u, 1536u, s) ||
                    !ling33_rocm_rope_interleave_1d_f32(w->csa_q_idx_f32, T, 32u, 128u, 64u, pos0, LING33_ROPE_THETA, s) ||
                    !ling33_rocm_bf16_matmul_f32(w->csa_wt_f32, ld.mla.idx_weights_proj_bf16, w->x_norm_f32, T, 32u, 4096u, s) ||
                    !ling33_rocm_csa_select_blocks_fast(w->csa_top_blocks, w->csa_top_counts, w->csa_q_idx_f32, w->csa_wt_f32,
                                                        w->csa_k_cache[ms], T, pos0,
                                                        w->csa_fast_scratch, w->csa_fast_scratch_bytes,
                                                        w->csa_fast_max_blocks, s)) {
                    return set_err(err, esz, "CSA select failed L%u", L);
                }
                sel_blks = w->csa_top_blocks;
                sel_cnts = w->csa_top_counts;
            }

            /* Absorbed MLA attention + w_vc * sigmoid(g_proj) + dense output projection + residual */
            const float mla_scale = 1.0f / std::sqrt(static_cast<float>(LING33_QK_HEAD_DIM));
            if (!ling33_rocm_mla_attend_f32(w->mla_ctx_f32, w->mla_q_full_f32, w->mla_kv_cache[ms],
                                            sel_blks, sel_cnts, T, pos0, mla_scale, s) ||
                !ling33_rocm_bf16_matmul_f32(w->buf_small_f32, ld.mla.g_proj_bf16, w->x_norm_f32, T, 64u, 4096u, s) ||
                !ling33_rocm_mla_project_v_gate_f32(w->buf_c_f32, w->mla_ctx_f32, ld.mla.w_vc_bf16, w->buf_small_f32, T, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_small_f32, ld.mla.dense.w, ld.mla.dense.s, w->buf_c_f32, T, 4096u, 8192u, s) ||
                !ling33_rocm_add_scaled_f32(w->x_f32, w->buf_small_f32, 1.0f, static_cast<uint64_t>(T) * 4096u, s)) {
                return set_err(err, esz, "MLA attend/proj failed L%u", L);
            }
        }

        /* Post-attention RMSNorm + Dense MLP (L0..3) or Routed+Shared MoE (L4..71) */
        if (!ling33_rocm_rmsnorm_f32(w->x_norm_f32, w->x_f32, ld.post_norm_bf16, T, 4096u, LING33_RMS_NORM_EPS, s)) {
            return set_err(err, esz, "post_attention_layernorm failed L%u", L);
        }

        if (!ld.is_moe) {
            if (!ling33_rocm_fp8_matmul_f32(w->buf_a_f32, ld.dense_mlp.gate_proj.w, ld.dense_mlp.gate_proj.s, w->x_norm_f32, T, 10240u, 4096u, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_b_f32, ld.dense_mlp.up_proj.w, ld.dense_mlp.up_proj.s, w->x_norm_f32, T, 10240u, 4096u, s) ||
                !ling33_rocm_swiglu_f32(w->buf_a_f32, w->buf_a_f32, w->buf_b_f32, T, 10240u, 0.0f, s) ||
                !ling33_rocm_fp8_matmul_f32(w->buf_small_f32, ld.dense_mlp.down_proj.w, ld.dense_mlp.down_proj.s, w->buf_a_f32, T, 4096u, 10240u, s) ||
                !ling33_rocm_add_scaled_f32(w->x_f32, w->buf_small_f32, 1.0f, static_cast<uint64_t>(T) * 4096u, s)) {
                return set_err(err, esz, "dense MLP failed L%u", L);
            }
        } else {
            if (!run_moe_layer(w, L, T, is_prefill, err, esz)) return false;
        }

        /* Capture post-layer hidden states at target_layer_ids = {55, 63, 71} for DSpark */
        if (w->dspark && w->dspark_aux_dev) {
            int32_t cap_slot = -1;
            if (L == 55u) cap_slot = 0;
            else if (L == 63u) cap_slot = 1;
            else if (L == 71u) cap_slot = 2;
            if (cap_slot >= 0) {
                if (hipMemcpy2DAsync(w->dspark_aux_dev + static_cast<size_t>(cap_slot) * 4096u,
                                     12288u * sizeof(float),
                                     w->x_f32, 4096u * sizeof(float),
                                     4096u * sizeof(float), T,
                                     hipMemcpyDeviceToDevice, s) != hipSuccess) {
                    return set_err(err, esz, "DSpark aux capture failed L%u", L);
                }
            }
        }
    }

    w->seq_pos += T;
    if (w->dspark && !record_verify_snaps && w->active_layers == LING33_LAYER_COUNT) {
        if (!ling33_dspark_inject(w->dspark, w->dspark_aux_dev, pos0, T, err, esz)) {
            return false;
        }
    }
    return true;
}

extern "C" {

void ling33_worker_config_defaults(ling33_worker_config *cfg)
{
    if (!cfg) return;
    std::memset(cfg, 0, sizeof *cfg);
    cfg->max_context       = 131072u;
    cfg->slots_per_layer   = 80u;
    cfg->prefill_chunk     = 512u;
    cfg->cache_half_life   = 32u;
    cfg->cache_prefill_pow = 1u;
    cfg->max_layers        = 0u;
    cfg->disk_embed        = true;
    cfg->use_direct_io     = true;
}

bool ling33_worker_create(ling33_worker             **out,
                          const ling33_worker_config *cfg,
                          char                       *error,
                          size_t                      error_size)
{
    if (!out || !cfg || !cfg->bundle_dir) {
        return set_err(error, error_size, "ling33_worker_create: invalid arguments");
    }
    if (cfg->max_layers > LING33_LAYER_COUNT) {
        return set_err(error, error_size, "invalid max_layers %u (max %u)", cfg->max_layers, LING33_LAYER_COUNT);
    }
    if (cfg->prefill_chunk > kMaxChunkCap) {
        return set_err(error, error_size, "invalid prefill_chunk %u (max %u)", cfg->prefill_chunk, kMaxChunkCap);
    }
    if (cfg->max_context > LING33_MAX_CONTEXT) {
        return set_err(error, error_size, "invalid max_context %u (max %u)", cfg->max_context, LING33_MAX_CONTEXT);
    }
    if (cfg->slots_per_layer > LING33_ROUTED_EXPERTS) {
        return set_err(error, error_size, "invalid slots_per_layer %u (max %u)", cfg->slots_per_layer, LING33_ROUTED_EXPERTS);
    }
    if (!std::isfinite(cfg->dspark_p_min) || cfg->dspark_p_min < 0.0f || cfg->dspark_p_min > 1.0f) {
        return set_err(error, error_size, "invalid dspark_p_min %.6f (expected 0..1)", cfg->dspark_p_min);
    }
    *out = nullptr;

    ling33_worker *w = new (std::nothrow) ling33_worker();
    if (!w) return set_err(error, error_size, "OOM allocating ling33_worker");
    std::memset(w, 0, sizeof *w);
    w->cfg           = *cfg;
    w->active_layers = (cfg->max_layers > 0u) ? cfg->max_layers : LING33_LAYER_COUNT;
    w->prefill_chunk = (cfg->prefill_chunk > 0u) ? cfg->prefill_chunk : 512u;
    const bool want_dspark = (cfg->dspark_pack_path && cfg->dspark_pack_path[0]);
    w->scratch_rows  = (want_dspark && w->prefill_chunk < LING33_DSPARK_BLOCK_SIZE + 1u)
                       ? (LING33_DSPARK_BLOCK_SIZE + 1u) : w->prefill_chunk;
    if (w->cfg.max_context == 0u) w->cfg.max_context = 131072u;
    if (w->cfg.slots_per_layer == 0u) w->cfg.slots_per_layer = 80u;
    if (w->cfg.cache_half_life == 0u) w->cfg.cache_half_life = 32u;
    if (w->cfg.cache_prefill_pow == 0u) w->cfg.cache_prefill_pow = 1u;

    char static_path[1024];
    std::snprintf(static_path, sizeof static_path, "%s/static.ling33", cfg->bundle_dir);
    if (!ling33_pack_open(&w->static_pack, static_path, true, false, error, error_size)) {
        ling33_worker_destroy(w);
        return false;
    }
    w->static_pack_open = true;
    if (!ling33_validate_static_pack(&w->static_pack, error, error_size)) {
        ling33_worker_destroy(w);
        return false;
    }
    if (!load_static_weights(w, error, error_size) ||
        !open_expert_layers_and_cache(w, error, error_size) ||
        !alloc_state_and_scratch(w, error, error_size)) {
        ling33_worker_destroy(w);
        return false;
    }

    if (want_dspark) {
        if (w->active_layers != LING33_LAYER_COUNT) {
            ling33_worker_destroy(w);
            return set_err(error, error_size, "DSpark requires all 72 layers (got max_layers=%u)", w->active_layers);
        }
        float mask_emb[4096];
        if (!lookup_single_embed_f32(w, LING33_TOKEN_MASK, mask_emb, error, error_size) ||
            !ling33_dspark_create(&w->dspark, cfg->dspark_pack_path, w->lm_head_bf16, mask_emb,
                                  w->stream, error, error_size) ||
            !hip_alloc_zero(reinterpret_cast<void **>(&w->dspark_aux_dev),
                            static_cast<size_t>(w->scratch_rows) * 12288u * sizeof(float), error, error_size, "dspark_aux") ||
            !hip_alloc_zero(reinterpret_cast<void **>(&w->verify_logits_dev),
                            (LING33_DSPARK_BLOCK_SIZE + 1u) * LING33_VOCAB_SIZE * sizeof(float), error, error_size, "verify_logits") ||
            !hip_alloc_zero(reinterpret_cast<void **>(&w->verify_kda_state_buf),
                            static_cast<size_t>(LING33_DSPARK_BLOCK_SIZE) * LING33_KDA_TOTAL_STATE_BYTES, error, error_size, "verify_kda") ||
            !hip_alloc_zero(reinterpret_cast<void **>(&w->verify_kda_conv_buf),
                            static_cast<size_t>(LING33_DSPARK_BLOCK_SIZE) * kKdaTotalConvFloats * sizeof(float), error, error_size, "verify_conv")) {
            ling33_worker_destroy(w);
            return false;
        }
        if (hipHostMalloc(reinterpret_cast<void **>(&w->verify_logits_host),
                          (LING33_DSPARK_BLOCK_SIZE + 1u) * LING33_VOCAB_SIZE * sizeof(float), 0) != hipSuccess) {
            ling33_worker_destroy(w);
            return set_err(error, error_size, "hipHostMalloc verify_logits_host failed");
        }
        for (uint32_t t = 0u; t < LING33_DSPARK_BLOCK_SIZE; ++t) {
            if (!hip_alloc_zero(reinterpret_cast<void **>(&w->verify_csa_tail[t]),
                                LING33_MLA_LAYER_COUNT * 2u * 3u * 128u * 4u, error, error_size, "verify_csa")) {
                ling33_worker_destroy(w);
                return false;
            }
        }
    }

    *out = w;
    return true;
}

void ling33_worker_destroy(ling33_worker *w)
{
    if (!w) return;
    drain_ring_best_effort(w);
    if (w->io_ring) k3_io_uring_destroy(w->io_ring);
    if (w->cache) ergo_expert_cache_destroy(w->cache);
    for (uint32_t st = 0u; st < kStageSlots; ++st) {
        if (w->stage_host[st]) (void)hipHostFree(w->stage_host[st]);
    }
    for (int i = 0; i < 2; ++i) {
        if (w->copy_ev[i]) (void)hipEventDestroy(w->copy_ev[i]);
    }
    if (w->route_ev) (void)hipEventDestroy(w->route_ev);
    if (w->copy_stream) (void)hipStreamDestroy(w->copy_stream);
    if (w->stream) (void)hipStreamDestroy(w->stream);

    if (w->cache_gpu_pool) (void)hipFree(w->cache_gpu_pool);
    if (w->static_gpu_arena) (void)hipFree(w->static_gpu_arena);
    for (uint32_t i = 0u; i < LING33_KDA_LAYER_COUNT; ++i) {
        if (w->kda_state[i]) (void)hipFree(w->kda_state[i]);
        if (w->kda_conv_q[i]) (void)hipFree(w->kda_conv_q[i]);
        if (w->kda_conv_k[i]) (void)hipFree(w->kda_conv_k[i]);
        if (w->kda_conv_v[i]) (void)hipFree(w->kda_conv_v[i]);
    }
    for (uint32_t i = 0u; i < LING33_MLA_LAYER_COUNT; ++i) {
        if (w->mla_kv_cache[i]) (void)hipFree(w->mla_kv_cache[i]);
        if (w->csa_k_cache[i]) (void)hipFree(w->csa_k_cache[i]);
        if (w->csa_tail_wk[i]) (void)hipFree(w->csa_tail_wk[i]);
        if (w->csa_tail_wkg[i]) (void)hipFree(w->csa_tail_wkg[i]);
    }
    if (w->snap_kda_state) (void)hipFree(w->snap_kda_state);
    if (w->snap_kda_conv) (void)hipFree(w->snap_kda_conv);
    if (w->snap_csa_tail) (void)hipFree(w->snap_csa_tail);
    if (w->snap_drafter) ling33_dspark_snapshot_destroy(w->snap_drafter);
    if (w->dspark) ling33_dspark_destroy(w->dspark);
    if (w->dspark_aux_dev) (void)hipFree(w->dspark_aux_dev);
    if (w->verify_logits_dev) (void)hipFree(w->verify_logits_dev);
    if (w->verify_logits_host) (void)hipHostFree(w->verify_logits_host);
    if (w->verify_kda_state_buf) (void)hipFree(w->verify_kda_state_buf);
    if (w->verify_kda_conv_buf) (void)hipFree(w->verify_kda_conv_buf);
    for (uint32_t t = 0u; t < LING33_DSPARK_BLOCK_SIZE; ++t) {
        if (w->verify_csa_tail[t]) (void)hipFree(w->verify_csa_tail[t]);
    }

    auto fdev = [](void *p) { if (p) (void)hipFree(p); };
    fdev(w->x_f32); fdev(w->x_norm_f32); fdev(w->buf_a_f32); fdev(w->buf_b_f32);
    fdev(w->buf_c_f32); fdev(w->buf_d_f32); fdev(w->buf_e_f32); fdev(w->buf_small_f32);
    fdev(w->mla_q_full_f32); fdev(w->mla_ctx_f32); fdev(w->csa_raw_wk_f32); fdev(w->csa_raw_wkg_f32);
    fdev(w->csa_q_idx_f32); fdev(w->csa_wt_f32); fdev(w->csa_top_blocks); fdev(w->csa_top_counts);
    fdev(w->csa_fast_scratch);
    fdev(w->router_logits_f32); fdev(w->topk_idx_dev); fdev(w->topk_wt_dev);
    fdev(w->moe_in_gather_f32); fdev(w->moe_gate_f32); fdev(w->moe_up_f32);
    fdev(w->moe_down_f32); fdev(w->moe_slots_f32); fdev(w->moe_slot_wt_f32);
    fdev(w->moe_accum_f32); fdev(w->logits_dev_f32); fdev(w->embed_row_dev);

    if (w->topk_idx_host) (void)hipHostFree(w->topk_idx_host);
    if (w->topk_wt_host) (void)hipHostFree(w->topk_wt_host);
    if (w->embed_row_host) (void)hipHostFree(w->embed_row_host);
    if (w->layer_tok_idx_h) (void)hipHostFree(w->layer_tok_idx_h);
    if (w->layer_tok_slot_h) (void)hipHostFree(w->layer_tok_slot_h);
    if (w->layer_tok_wt_h) (void)hipHostFree(w->layer_tok_wt_h);

    for (uint32_t i = 0u; i < LING33_MOE_LAYER_COUNT; ++i) {
        if (w->exp_pack_open[i]) ling33_pack_close(&w->exp_packs[i]);
    }
    if (w->static_pack_open) ling33_pack_close(&w->static_pack);
    delete w;
}

bool ling33_worker_reset_state(ling33_worker *w, char *error, size_t error_size)
{
    if (!w) return set_err(error, error_size, "null worker");
    w->needs_recovery = true;
    hipStream_t s = w->stream;
    for (uint32_t i = 0u; i < LING33_KDA_LAYER_COUNT; ++i) {
        if (w->kda_state[i] && hipMemsetAsync(w->kda_state[i], 0, LING33_KDA_STATE_BYTES_PER_LAYER, s) != hipSuccess) {
            return set_err(error, error_size, "reset kda_state failed");
        }
        if ((w->kda_conv_q[i] && hipMemsetAsync(w->kda_conv_q[i], 0, 3u * 8192u * 4u, s) != hipSuccess) ||
            (w->kda_conv_k[i] && hipMemsetAsync(w->kda_conv_k[i], 0, 3u * 8192u * 4u, s) != hipSuccess) ||
            (w->kda_conv_v[i] && hipMemsetAsync(w->kda_conv_v[i], 0, 3u * 8192u * 4u, s) != hipSuccess)) {
            return set_err(error, error_size, "reset kda_conv failed");
        }
    }
    for (uint32_t i = 0u; i < LING33_MLA_LAYER_COUNT; ++i) {
        if ((w->csa_tail_wk[i] && hipMemsetAsync(w->csa_tail_wk[i], 0, 3u * 128u * 4u, s) != hipSuccess) ||
            (w->csa_tail_wkg[i] && hipMemsetAsync(w->csa_tail_wkg[i], 0, 3u * 128u * 4u, s) != hipSuccess)) {
            return set_err(error, error_size, "reset csa_tail failed");
        }
    }
    if (hipStreamSynchronize(s) != hipSuccess) return set_err(error, error_size, "reset sync failed");
    w->seq_pos = 0u;
    w->has_snapshot = false;
    if (w->snap_drafter) {
        ling33_dspark_snapshot_destroy(w->snap_drafter);
        w->snap_drafter = nullptr;
    }
    if (w->dspark) ling33_dspark_reset(w->dspark);
    w->needs_recovery = false;
    return true;
}

bool ling33_worker_forward(ling33_worker  *w,
                           const uint32_t *token_ids,
                           uint32_t        T,
                           bool            is_prefill,
                           float          *out_logits_opt,
                           float          *out_hidden_opt,
                           char           *error,
                           size_t          error_size)
{
    if (!w || !token_ids || T == 0u) return set_err(error, error_size, "invalid forward args");
    if (w->needs_recovery) return set_err(error, error_size, "worker requires restore or reset");
    const double t0 = now_ms();
    if (w->seq_pos > w->cfg.max_context || T > w->cfg.max_context - w->seq_pos) {
        return set_err(error, error_size, "context overflow: pos0=%u T=%u max=%u", w->seq_pos, T, w->cfg.max_context);
    }
    for (uint32_t i = 0u; i < T; ++i) {
        if (token_ids[i] >= LING33_VOCAB_SIZE) {
            return set_err(error, error_size, "token id %u out of vocab", token_ids[i]);
        }
    }
    w->needs_recovery = true;
    uint32_t done = 0u;
    uint32_t last_chunk_len = 0u;
    while (done < T) {
        uint32_t chunk = (T - done < w->prefill_chunk) ? (T - done) : w->prefill_chunk;
        /* Route 513..1023 remainders through normal 512 splits so chunk=1024 stays byte-exact with chunk=512. */
        if (is_prefill && w->prefill_chunk == 1024u && chunk > 512u && chunk < 1024u) {
            chunk = 512u;
        }
        if (!forward_chunk(w, token_ids + done, chunk, is_prefill, false, error, error_size)) return false;
        done += chunk;
        last_chunk_len = chunk;
    }

    hipStream_t s = w->stream;
    const float *last_x = w->x_f32 + static_cast<size_t>(last_chunk_len - 1u) * 4096u;
    if (out_hidden_opt) {
        if (hipMemcpyAsync(out_hidden_opt, last_x, 4096u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess) {
            return set_err(error, error_size, "hidden D2H failed");
        }
    }
    if (out_logits_opt) {
        if (!ling33_rocm_rmsnorm_f32(w->x_norm_f32, last_x, w->final_norm_bf16, 1u, 4096u, LING33_RMS_NORM_EPS, s) ||
            !ling33_rocm_bf16_matmul_f32(w->logits_dev_f32, w->lm_head_bf16, w->x_norm_f32, 1u, LING33_VOCAB_SIZE, 4096u, s) ||
            hipMemcpyAsync(out_logits_opt, w->logits_dev_f32, LING33_VOCAB_SIZE * 4u, hipMemcpyDeviceToHost, s) != hipSuccess) {
            return set_err(error, error_size, "lm_head/logits failed");
        }
    }
    if (hipStreamSynchronize(s) != hipSuccess) {
        return set_err(error, error_size, "final forward sync failed");
    }
    w->stats.total_ms += (now_ms() - t0);
    w->needs_recovery = false;
    return true;
}

bool ling33_worker_snapshot_state(ling33_worker *w, char *error, size_t error_size)
{
    if (!w) return set_err(error, error_size, "null worker");
    if (w->needs_recovery) return set_err(error, error_size, "worker requires restore or reset");
    w->has_snapshot = false;
    if (!w->snap_kda_state) {
        if (!hip_alloc_zero(reinterpret_cast<void **>(&w->snap_kda_state), LING33_KDA_TOTAL_STATE_BYTES, error, error_size, "snap_kda") ||
            !hip_alloc_zero(reinterpret_cast<void **>(&w->snap_kda_conv), LING33_KDA_LAYER_COUNT * 3u * 3u * 8192u * 4u, error, error_size, "snap_conv") ||
            !hip_alloc_zero(reinterpret_cast<void **>(&w->snap_csa_tail), LING33_MLA_LAYER_COUNT * 2u * 3u * 128u * 4u, error, error_size, "snap_csa")) {
            if (w->snap_kda_state) (void)hipFree(w->snap_kda_state);
            if (w->snap_kda_conv) (void)hipFree(w->snap_kda_conv);
            if (w->snap_csa_tail) (void)hipFree(w->snap_csa_tail);
            w->snap_kda_state = w->snap_kda_conv = w->snap_csa_tail = nullptr;
            return false;
        }
    }
    hipStream_t s = w->stream;
    for (uint32_t i = 0u; i < LING33_KDA_LAYER_COUNT; ++i) {
        if (!w->kda_state[i]) continue;
        if (hipMemcpyAsync(w->snap_kda_state + i * LING33_KDA_STATE_FLOATS_PER_LAYER,
                           w->kda_state[i], LING33_KDA_STATE_BYTES_PER_LAYER, hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "snapshot copy failed");
        }
        float *cd = w->snap_kda_conv + i * 3u * 3u * 8192u;
        if (hipMemcpyAsync(cd + 0u * 3u * 8192u, w->kda_conv_q[i], 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpyAsync(cd + 1u * 3u * 8192u, w->kda_conv_k[i], 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpyAsync(cd + 2u * 3u * 8192u, w->kda_conv_v[i], 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "snapshot copy failed");
        }
    }
    for (uint32_t i = 0u; i < LING33_MLA_LAYER_COUNT; ++i) {
        if (!w->csa_tail_wk[i]) continue;
        float *td = w->snap_csa_tail + i * 2u * 3u * 128u;
        if (hipMemcpyAsync(td, w->csa_tail_wk[i], 3u * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpyAsync(td + 3u * 128u, w->csa_tail_wkg[i], 3u * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "snapshot copy failed");
        }
    }
    if (w->dspark) {
        ling33_dspark_snapshot *next = nullptr;
        if (!ling33_dspark_save_snapshot(w->dspark, &next, error, error_size)) return false;
        if (w->snap_drafter) ling33_dspark_snapshot_destroy(w->snap_drafter);
        w->snap_drafter = next;
    }
    if (hipGetLastError() != hipSuccess) {
        return set_err(error, error_size, "snapshot failed");
    }
    w->snap_seq_pos = w->seq_pos;
    w->has_snapshot = true;
    return true;
}

bool ling33_worker_restore_state(ling33_worker *w, char *error, size_t error_size)
{
    if (!w || !w->has_snapshot) return set_err(error, error_size, "no state snapshot");
    if (w->dspark && !w->snap_drafter) return set_err(error, error_size, "no drafter snapshot");
    w->needs_recovery = true;
    hipStream_t s = w->stream;
    for (uint32_t i = 0u; i < LING33_KDA_LAYER_COUNT; ++i) {
        if (!w->kda_state[i]) continue;
        if (hipMemcpyAsync(w->kda_state[i], w->snap_kda_state + i * LING33_KDA_STATE_FLOATS_PER_LAYER,
                           LING33_KDA_STATE_BYTES_PER_LAYER, hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "snapshot restore copy failed");
        }
        const float *cs = w->snap_kda_conv + i * 3u * 3u * 8192u;
        if (hipMemcpyAsync(w->kda_conv_q[i], cs + 0u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpyAsync(w->kda_conv_k[i], cs + 1u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpyAsync(w->kda_conv_v[i], cs + 2u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "snapshot restore copy failed");
        }
    }
    for (uint32_t i = 0u; i < LING33_MLA_LAYER_COUNT; ++i) {
        if (!w->csa_tail_wk[i]) continue;
        const float *ts = w->snap_csa_tail + i * 2u * 3u * 128u;
        if (hipMemcpyAsync(w->csa_tail_wk[i], ts, 3u * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
            hipMemcpyAsync(w->csa_tail_wkg[i], ts + 3u * 128u, 3u * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "snapshot restore copy failed");
        }
    }
    if (w->dspark) {
        if (!ling33_dspark_restore_snapshot(w->dspark, w->snap_drafter, error, error_size)) return false;
    }
    if (hipGetLastError() != hipSuccess) {
        return set_err(error, error_size, "snapshot restore failed");
    }
    w->seq_pos = w->snap_seq_pos;
    w->needs_recovery = false;
    return true;
}

bool ling33_worker_spec_step_ex(ling33_worker                   *w,
                                uint32_t                         anchor_tok,
                                uint32_t                         max_new_tokens,
                                const ling33_spec_sample_params *sample_opt,
                                uint32_t                        *out_emitted_tokens,
                                uint32_t                        *out_n_emitted,
                                uint32_t                        *out_n_drafted,
                                uint32_t                        *out_n_accepted,
                                char                            *error,
                                size_t                           error_size)
{
    if (!w || !w->dspark || !out_emitted_tokens || !out_n_emitted || max_new_tokens == 0u) {
        return set_err(error, error_size, "invalid ling33_worker_spec_step args");
    }
    if (w->needs_recovery) return set_err(error, error_size, "worker requires restore or reset");
    if (anchor_tok >= LING33_VOCAB_SIZE) {
        return set_err(error, error_size, "anchor token id %u out of vocab", anchor_tok);
    }
    const bool do_sample = (sample_opt && sample_opt->temperature > 0.0f);
    if (do_sample && (!sample_opt->rng_state || !std::isfinite(sample_opt->temperature))) {
        return set_err(error, error_size, "invalid sampling params for ling33_worker_spec_step_ex");
    }
    const double t0 = now_ms();
    const uint32_t pos0 = w->seq_pos;
    if (pos0 >= w->cfg.max_context) {
        return set_err(error, error_size, "context full: pos0=%u max=%u", pos0, w->cfg.max_context);
    }
    const uint32_t max_draft_ctx = w->cfg.max_context - pos0 - 1u;
    const uint32_t max_draft = std::min(std::min(LING33_DSPARK_BLOCK_SIZE, max_new_tokens - 1u), max_draft_ctx);

    uint32_t draft_toks[LING33_DSPARK_BLOCK_SIZE] = {};
    nc5f_sparse_dist q_dists[LING33_DSPARK_BLOCK_SIZE];
    std::memset(q_dists, 0, sizeof q_dists);
    auto free_q_dists = [&]() {
        for (uint32_t i = 0u; i < LING33_DSPARK_BLOCK_SIZE; ++i) nc5f_sparse_dist_free(&q_dists[i]);
    };

    uint32_t n_drafted = 0u;
    if (max_draft > 0u) {
        float anchor_emb[4096];
        double d_ms = 0.0;
        if (!lookup_single_embed_f32(w, anchor_tok, anchor_emb, error, error_size)) return false;
        const bool ok_dr = do_sample
            ? ling33_dspark_draft_sampled(w->dspark, anchor_tok, anchor_emb, pos0, max_draft, w->cfg.dspark_p_min,
                                          sample_opt->temperature, sample_opt->top_k, sample_opt->top_p,
                                          sample_opt->rng_state, draft_toks, q_dists, &n_drafted, nullptr, &d_ms,
                                          error, error_size)
            : ling33_dspark_draft(w->dspark, anchor_tok, anchor_emb, pos0, max_draft, w->cfg.dspark_p_min,
                                  draft_toks, &n_drafted, nullptr, &d_ms, error, error_size);
        if (!ok_dr) {
            free_q_dists();
            return false;
        }
        w->stats.dspark_draft_ms += d_ms;
    }

    const uint32_t V = 1u + n_drafted;
    uint32_t vtoks[LING33_DSPARK_BLOCK_SIZE + 1u];
    vtoks[0] = anchor_tok;
    for (uint32_t i = 0u; i < n_drafted; ++i) vtoks[1u + i] = draft_toks[i];

    w->needs_recovery = true;
    if (!forward_chunk(w, vtoks, V, false, true, error, error_size)) {
        free_q_dists();
        return false;
    }

    hipStream_t s = w->stream;
    if (!ling33_rocm_rmsnorm_f32(w->x_norm_f32, w->x_f32, w->final_norm_bf16, V, 4096u, LING33_RMS_NORM_EPS, s) ||
        !ling33_rocm_bf16_matmul_f32(w->verify_logits_dev, w->lm_head_bf16, w->x_norm_f32, V, LING33_VOCAB_SIZE, 4096u, s) ||
        hipMemcpyAsync(w->verify_logits_host, w->verify_logits_dev,
                       static_cast<size_t>(V) * LING33_VOCAB_SIZE * sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipStreamSynchronize(s) != hipSuccess) {
        free_q_dists();
        return set_err(error, error_size, "spec verify lm_head failed");
    }

    uint32_t n_accepted = 0u;
    if (!do_sample) {
        uint32_t target_next[LING33_DSPARK_BLOCK_SIZE + 1u];
        for (uint32_t t = 0u; t < V; ++t) {
            const float *lr = w->verify_logits_host + static_cast<size_t>(t) * LING33_VOCAB_SIZE;
            uint32_t bi = 0u;
            float bv = lr[0];
            for (uint32_t v = 1u; v < LING33_VOCAB_SIZE; ++v) {
                if (lr[v] > bv) { bv = lr[v]; bi = v; }
            }
            target_next[t] = bi;
        }
        while (n_accepted < n_drafted && target_next[n_accepted] == draft_toks[n_accepted]) {
            if (ling33_token_is_stop(draft_toks[n_accepted])) break;
            out_emitted_tokens[n_accepted] = draft_toks[n_accepted];
            n_accepted++;
        }
        out_emitted_tokens[n_accepted] = target_next[n_accepted]; /* bonus / correction token */
    } else {
        /* Mathematically lossless Leviathan et al. speculative acceptance / residual resampling. */
        bool rejected = false;
        for (uint32_t t = 0u; t < n_drafted; ++t) {
            const float *lr = w->verify_logits_host + static_cast<size_t>(t) * LING33_VOCAB_SIZE;
            nc5f_sparse_dist p_t;
            std::memset(&p_t, 0, sizeof p_t);
            if (!nc5f_sparse_dist_from_dense(lr, LING33_VOCAB_SIZE, sample_opt->temperature,
                                             sample_opt->top_k, sample_opt->top_p, &p_t)) {
                free_q_dists();
                return set_err(error, error_size, "target verify dist failed step %u", t);
            }
            uint32_t out_tok = 0u;
            const bool acc = nc5f_spec_accept_or_resample(&p_t, &q_dists[t], draft_toks[t],
                                                          sample_opt->rng_state, &out_tok);
            nc5f_sparse_dist_free(&p_t);
            if (acc) {
                if (ling33_token_is_stop(draft_toks[t])) {
                    out_emitted_tokens[n_accepted] = draft_toks[t];
                    rejected = true;
                    break;
                }
                out_emitted_tokens[n_accepted++] = draft_toks[t];
            } else {
                out_emitted_tokens[n_accepted] = out_tok;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            const float *lr = w->verify_logits_host + static_cast<size_t>(n_accepted) * LING33_VOCAB_SIZE;
            nc5f_sparse_dist p_bonus;
            std::memset(&p_bonus, 0, sizeof p_bonus);
            if (!nc5f_sparse_dist_from_dense(lr, LING33_VOCAB_SIZE, sample_opt->temperature,
                                             sample_opt->top_k, sample_opt->top_p, &p_bonus)) {
                free_q_dists();
                return set_err(error, error_size, "target bonus dist failed");
            }
            out_emitted_tokens[n_accepted] = nc5f_sparse_dist_sample(&p_bonus, sample_opt->rng_state, nullptr);
            nc5f_sparse_dist_free(&p_bonus);
        }
    }
    free_q_dists();
    const uint32_t committed = 1u + n_accepted;

    /* Zero-recompute exact rollback if any draft token was rejected */
    if (n_accepted < n_drafted) {
        const float *step_state = w->verify_kda_state_buf + static_cast<size_t>(n_accepted) * kKdaTotalStateFloats;
        const float *step_conv  = w->verify_kda_conv_buf  + static_cast<size_t>(n_accepted) * kKdaTotalConvFloats;
        for (uint32_t i = 0u; i < LING33_KDA_LAYER_COUNT; ++i) {
            if (!w->kda_state[i]) continue;
            if (hipMemcpyAsync(w->kda_state[i],
                               step_state + static_cast<size_t>(i) * LING33_KDA_STATE_FLOATS_PER_LAYER,
                               LING33_KDA_STATE_BYTES_PER_LAYER, hipMemcpyDeviceToDevice, s) != hipSuccess) {
                return set_err(error, error_size, "KDA rollback copy failed at index %u", i);
            }
            const float *cs = step_conv + static_cast<size_t>(i) * 3u * 3u * 8192u;
            if (hipMemcpyAsync(w->kda_conv_q[i], cs + 0u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
                hipMemcpyAsync(w->kda_conv_k[i], cs + 1u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
                hipMemcpyAsync(w->kda_conv_v[i], cs + 2u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
                return set_err(error, error_size, "KDA conv rollback copy failed at index %u", i);
            }
        }
        for (uint32_t i = 0u; i < LING33_MLA_LAYER_COUNT; ++i) {
            if (!w->csa_tail_wk[i]) continue;
            const float *ts = w->verify_csa_tail[n_accepted] + i * 2u * 3u * 128u;
            if (hipMemcpyAsync(w->csa_tail_wk[i], ts, 3u * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess ||
                hipMemcpyAsync(w->csa_tail_wkg[i], ts + 3u * 128u, 3u * 128u * 4u, hipMemcpyDeviceToDevice, s) != hipSuccess) {
                return set_err(error, error_size, "CSA rollback copy failed at index %u", i);
            }
        }
    }

    /* Inject ONLY the committed prefix target features into DSpark SWA-2048 KV ring */
    if (!ling33_dspark_inject(w->dspark, w->dspark_aux_dev, pos0, committed, error, error_size)) {
        return false;
    }
    w->seq_pos = pos0 + committed;

    w->stats.dspark_rounds++;
    w->stats.dspark_drafted  += n_drafted;
    w->stats.dspark_accepted += n_accepted;
    w->stats.total_ms        += (now_ms() - t0);

    *out_n_emitted = committed;
    if (out_n_drafted)  *out_n_drafted  = n_drafted;
    if (out_n_accepted) *out_n_accepted = n_accepted;
    w->needs_recovery = false;
    return true;
}

bool ling33_worker_spec_step(ling33_worker *w,
                             uint32_t       anchor_tok,
                             uint32_t       max_new_tokens,
                             uint32_t      *out_emitted_tokens,
                             uint32_t      *out_n_emitted,
                             uint32_t      *out_n_drafted,
                             uint32_t      *out_n_accepted,
                             char          *error,
                             size_t         error_size)
{
    return ling33_worker_spec_step_ex(w, anchor_tok, max_new_tokens, nullptr,
                                      out_emitted_tokens, out_n_emitted, out_n_drafted, out_n_accepted,
                                      error, error_size);
}

/* ---------------- Exact-Length Host-RAM Session Snapshots ---------------- */

struct ling33_session_snapshot {
    uint32_t                seq_pos       = 0u;
    uint32_t                active_layers = 0u;
    size_t                  total_bytes   = 0u;
    std::vector<float>      kda_state;    /* 63 * 64 * 128 * 128 F32 */
    std::vector<float>      kda_conv;     /* 63 * 3 * 3 * 8192 F32 */
    std::vector<float>      csa_tail;     /* 9 * 2 * 3 * 128 F32 */
    std::vector<uint16_t>   mla_kv;       /* 9 * seq_pos * 576 BF16 */
    std::vector<uint16_t>   csa_k;        /* 9 * (seq_pos / 4) * 128 BF16 */
    ling33_dspark_snapshot *dspark_snap   = nullptr;
};

size_t ling33_worker_estimate_session_bytes(uint32_t seq_pos, bool with_dspark)
{
    const size_t kda_b  = static_cast<size_t>(LING33_KDA_TOTAL_STATE_BYTES);
    const size_t conv_b = static_cast<size_t>(LING33_KDA_LAYER_COUNT) * 3u * 3u * 8192u * sizeof(float);
    const size_t tail_b = static_cast<size_t>(LING33_MLA_LAYER_COUNT) * 2u * 3u * 128u * sizeof(float);
    const size_t kv_b   = static_cast<size_t>(LING33_MLA_LAYER_COUNT) * seq_pos * 576u * sizeof(uint16_t);
    const size_t csak_b = static_cast<size_t>(LING33_MLA_LAYER_COUNT) * (seq_pos / LING33_CSA_COMPRESS_RATIO) * 128u * sizeof(uint16_t);
    const size_t dsp_b  = with_dspark ? ling33_dspark_snapshot_bytes() : 0u;
    return kda_b + conv_b + tail_b + kv_b + csak_b + dsp_b;
}

size_t ling33_session_snapshot_bytes(const ling33_session_snapshot *snap)
{
    return snap ? snap->total_bytes : 0u;
}

uint32_t ling33_session_snapshot_seq_pos(const ling33_session_snapshot *snap)
{
    return snap ? snap->seq_pos : 0u;
}

void ling33_session_snapshot_destroy(ling33_session_snapshot *snap)
{
    if (!snap) return;
    if (snap->dspark_snap) ling33_dspark_snapshot_destroy(snap->dspark_snap);
    delete snap;
}

bool ling33_worker_export_session(const ling33_worker      *w,
                                  ling33_session_snapshot **out,
                                  char                     *error,
                                  size_t                    error_size)
{
    if (!w || !out) return set_err(error, error_size, "invalid export_session args");
    if (w->needs_recovery) return set_err(error, error_size, "worker requires restore or reset");
    *out = nullptr;

    ling33_session_snapshot *snap = new (std::nothrow) ling33_session_snapshot();
    if (!snap) return set_err(error, error_size, "OOM allocating ling33_session_snapshot");
    snap->seq_pos       = w->seq_pos;
    snap->active_layers = w->active_layers;

    const uint32_t seq_pos = w->seq_pos;
    const uint32_t n_blks  = seq_pos / LING33_CSA_COMPRESS_RATIO;
    try {
        snap->kda_state.resize(static_cast<size_t>(LING33_KDA_LAYER_COUNT) * LING33_KDA_STATE_FLOATS_PER_LAYER);
        snap->kda_conv.resize(static_cast<size_t>(LING33_KDA_LAYER_COUNT) * 3u * 3u * 8192u);
        snap->csa_tail.resize(static_cast<size_t>(LING33_MLA_LAYER_COUNT) * 2u * 3u * 128u);
        snap->mla_kv.resize(static_cast<size_t>(LING33_MLA_LAYER_COUNT) * seq_pos * 576u);
        snap->csa_k.resize(static_cast<size_t>(LING33_MLA_LAYER_COUNT) * n_blks * 128u);
    } catch (...) {
        ling33_session_snapshot_destroy(snap);
        return set_err(error, error_size, "OOM sizing session snapshot (seq_pos=%u)", seq_pos);
    }

    hipStream_t s = w->stream;
    for (uint32_t i = 0u; i < LING33_KDA_LAYER_COUNT; ++i) {
        if (!w->kda_state[i]) continue;
        if (hipMemcpyAsync(snap->kda_state.data() + static_cast<size_t>(i) * LING33_KDA_STATE_FLOATS_PER_LAYER,
                           w->kda_state[i], LING33_KDA_STATE_BYTES_PER_LAYER, hipMemcpyDeviceToHost, s) != hipSuccess) {
            ling33_session_snapshot_destroy(snap);
            return set_err(error, error_size, "export_session kda_state D2H failed");
        }
        float *cd = snap->kda_conv.data() + static_cast<size_t>(i) * 3u * 3u * 8192u;
        if (hipMemcpyAsync(cd + 0u * 3u * 8192u, w->kda_conv_q[i], 3u * 8192u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipMemcpyAsync(cd + 1u * 3u * 8192u, w->kda_conv_k[i], 3u * 8192u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipMemcpyAsync(cd + 2u * 3u * 8192u, w->kda_conv_v[i], 3u * 8192u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess) {
            ling33_session_snapshot_destroy(snap);
            return set_err(error, error_size, "export_session kda_conv D2H failed");
        }
    }
    for (uint32_t i = 0u; i < LING33_MLA_LAYER_COUNT; ++i) {
        if (!w->mla_kv_cache[i]) continue;
        float *td = snap->csa_tail.data() + static_cast<size_t>(i) * 2u * 3u * 128u;
        if (hipMemcpyAsync(td, w->csa_tail_wk[i], 3u * 128u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipMemcpyAsync(td + 3u * 128u, w->csa_tail_wkg[i], 3u * 128u * 4u, hipMemcpyDeviceToHost, s) != hipSuccess) {
            ling33_session_snapshot_destroy(snap);
            return set_err(error, error_size, "export_session csa_tail D2H failed");
        }
        if (seq_pos > 0u) {
            uint16_t *kvd = snap->mla_kv.data() + static_cast<size_t>(i) * seq_pos * 576u;
            if (hipMemcpyAsync(kvd, w->mla_kv_cache[i], static_cast<size_t>(seq_pos) * 576u * sizeof(uint16_t),
                               hipMemcpyDeviceToHost, s) != hipSuccess) {
                ling33_session_snapshot_destroy(snap);
                return set_err(error, error_size, "export_session mla_kv D2H failed");
            }
        }
        if (n_blks > 0u) {
            uint16_t *ckd = snap->csa_k.data() + static_cast<size_t>(i) * n_blks * 128u;
            if (hipMemcpyAsync(ckd, w->csa_k_cache[i], static_cast<size_t>(n_blks) * 128u * sizeof(uint16_t),
                               hipMemcpyDeviceToHost, s) != hipSuccess) {
                ling33_session_snapshot_destroy(snap);
                return set_err(error, error_size, "export_session csa_k D2H failed");
            }
        }
    }
    if (w->dspark) {
        if (!ling33_dspark_save_snapshot(w->dspark, &snap->dspark_snap, error, error_size)) {
            ling33_session_snapshot_destroy(snap);
            return false;
        }
    }
    if (hipStreamSynchronize(s) != hipSuccess) {
        ling33_session_snapshot_destroy(snap);
        return set_err(error, error_size, "export_session sync failed");
    }
    snap->total_bytes = ling33_worker_estimate_session_bytes(seq_pos, snap->dspark_snap != nullptr);
    *out = snap;
    return true;
}

bool ling33_worker_import_session(ling33_worker                 *w,
                                  const ling33_session_snapshot *snap,
                                  char                          *error,
                                  size_t                         error_size)
{
    if (!w || !snap) return set_err(error, error_size, "invalid import_session args");
    if (snap->seq_pos > w->cfg.max_context) {
        return set_err(error, error_size, "session seq_pos %u exceeds max_context %u", snap->seq_pos, w->cfg.max_context);
    }
    if (snap->active_layers != w->active_layers) {
        return set_err(error, error_size, "session active_layers %u != worker %u", snap->active_layers, w->active_layers);
    }
    if ((snap->dspark_snap != nullptr) != (w->dspark != nullptr)) {
        return set_err(error, error_size, "session dspark mismatch");
    }

    w->needs_recovery = true;
    w->has_snapshot = false;
    if (w->snap_drafter) {
        ling33_dspark_snapshot_destroy(w->snap_drafter);
        w->snap_drafter = nullptr;
    }

    const uint32_t seq_pos = snap->seq_pos;
    const uint32_t n_blks  = seq_pos / LING33_CSA_COMPRESS_RATIO;
    hipStream_t s = w->stream;
    for (uint32_t i = 0u; i < LING33_KDA_LAYER_COUNT; ++i) {
        if (!w->kda_state[i]) continue;
        if (hipMemcpyAsync(w->kda_state[i],
                           snap->kda_state.data() + static_cast<size_t>(i) * LING33_KDA_STATE_FLOATS_PER_LAYER,
                           LING33_KDA_STATE_BYTES_PER_LAYER, hipMemcpyHostToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "import_session kda_state H2D failed");
        }
        const float *cs = snap->kda_conv.data() + static_cast<size_t>(i) * 3u * 3u * 8192u;
        if (hipMemcpyAsync(w->kda_conv_q[i], cs + 0u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(w->kda_conv_k[i], cs + 1u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(w->kda_conv_v[i], cs + 2u * 3u * 8192u, 3u * 8192u * 4u, hipMemcpyHostToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "import_session kda_conv H2D failed");
        }
    }
    for (uint32_t i = 0u; i < LING33_MLA_LAYER_COUNT; ++i) {
        if (!w->mla_kv_cache[i]) continue;
        const float *ts = snap->csa_tail.data() + static_cast<size_t>(i) * 2u * 3u * 128u;
        if (hipMemcpyAsync(w->csa_tail_wk[i], ts, 3u * 128u * 4u, hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(w->csa_tail_wkg[i], ts + 3u * 128u, 3u * 128u * 4u, hipMemcpyHostToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "import_session csa_tail H2D failed");
        }
        if (seq_pos > 0u) {
            const uint16_t *kvs = snap->mla_kv.data() + static_cast<size_t>(i) * seq_pos * 576u;
            if (hipMemcpyAsync(w->mla_kv_cache[i], kvs, static_cast<size_t>(seq_pos) * 576u * sizeof(uint16_t),
                               hipMemcpyHostToDevice, s) != hipSuccess) {
                return set_err(error, error_size, "import_session mla_kv H2D failed");
            }
        }
        if (n_blks > 0u) {
            const uint16_t *cks = snap->csa_k.data() + static_cast<size_t>(i) * n_blks * 128u;
            if (hipMemcpyAsync(w->csa_k_cache[i], cks, static_cast<size_t>(n_blks) * 128u * sizeof(uint16_t),
                               hipMemcpyHostToDevice, s) != hipSuccess) {
                return set_err(error, error_size, "import_session csa_k H2D failed");
            }
        }
    }
    if (w->dspark) {
        if (!ling33_dspark_restore_snapshot(w->dspark, snap->dspark_snap, error, error_size)) {
            return false;
        }
    }
    if (hipStreamSynchronize(s) != hipSuccess) {
        return set_err(error, error_size, "import_session sync failed");
    }
    w->seq_pos = seq_pos;
    w->needs_recovery = false;
    return true;
}

void ling33_worker_get_stats(const ling33_worker *w, ling33_worker_stats *out)
{
    if (!w || !out) return;
    *out = w->stats;
    out->seq_pos           = w->seq_pos;
    out->slots_per_layer   = w->cfg.slots_per_layer;
    out->loaded_moe_layers = w->fp8_moe_layers + w->mxfp4_moe_layers;
    out->fp8_moe_layers    = w->fp8_moe_layers;
    out->mxfp4_moe_layers  = w->mxfp4_moe_layers;
    out->dspark_enabled      = (w->dspark != nullptr);
    out->dspark_is_mxfp4     = w->dspark ? ling33_dspark_is_mxfp4(w->dspark) : false;
    out->needs_recovery      = w->needs_recovery;
    out->dspark_injected_pos = w->dspark ? ling33_dspark_injected_pos(w->dspark) : 0u;
    out->using_io_uring      = (w->io_ring != nullptr);
}

void ling33_worker_reset_stats(ling33_worker *w)
{
    if (!w) return;
    std::memset(&w->stats, 0, sizeof w->stats);
}

} /* extern "C" */

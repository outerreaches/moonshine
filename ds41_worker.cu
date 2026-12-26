#include "ds41_worker.h"
#include "ds41_mzg2.h"
#include "ds41_rocm_ops.h"
#include "ds41_snapshot.h"
#include "k3_io_uring.h"
#include "nc5f_gguf.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdarg.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

static constexpr uint32_t kStagingSlots       = 16u; /* Demand staging slots [0..15] */
static constexpr uint32_t kPfStagingSlots     = 12u; /* R-Lens prefetch staging slots [16..27] */
static constexpr uint32_t kTotalStagingSlots  = kStagingSlots + kPfStagingSlots;
static constexpr uint64_t kPfUserTagBit       = (1ull << 63);
static constexpr uint32_t kRlensMaxK          = 12u;
static constexpr uint32_t kScratchExpertSlots = 32u;
static constexpr uint32_t kRawRingCap         = 2048u; /* handles chunks up to 1920 cleanly */
static constexpr uint32_t kMaxChunkCap        = DS41_MAX_PREFILL_CHUNK;
static constexpr size_t   kIdxScoreCapFloats  = 16u * 1024u * 1024u; /* 64 MiB bounded indexer score buf */
static constexpr size_t   kTopkStageCapElems  = 16u * 16384u;        /* 2 MiB (1M scores + 1M cols) for 2-stage parallel top-K */

static void set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (!error || error_size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

static uint64_t align_up(uint64_t v, uint64_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static bool pread_full(int fd, void *dst, size_t n, uint64_t off)
{
    uint8_t *p = static_cast<uint8_t *>(dst);
    while (n > 0u) {
        ssize_t r = pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += static_cast<size_t>(r);
        off += static_cast<uint64_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

struct LayerWeights {
    float    *attn_norm       = nullptr; /* F32 [5120] */
    float    *attn_sinks      = nullptr; /* F32 [64] */
    void     *wq_a            = nullptr; /* Q8_0 [5120, 1280] */
    float    *attn_q_a_norm   = nullptr; /* F32 [1280] */
    void     *wq_b            = nullptr; /* Q8_0 [1280, 32768] */
    void     *wkv             = nullptr; /* Q8_0 [5120, 512] */
    float    *attn_kv_norm    = nullptr; /* F32 [512] */
    void     *wo_a            = nullptr; /* Q8_0 [4096, 8192] (8 groups of 1024x4096) */
    void     *wo_b            = nullptr; /* Q8_0 [8192, 5120] */

    float    *hc_attn_fn      = nullptr; /* F32 [20480, 24] */
    float    *hc_attn_base    = nullptr; /* F32 [24] */
    float    *hc_attn_scale   = nullptr; /* F32 [3] */
    float    *hc_ffn_fn       = nullptr; /* F32 [20480, 24] */
    float    *hc_ffn_base     = nullptr; /* F32 [24] */
    float    *hc_ffn_scale    = nullptr; /* F32 [3] */

    /* Optional KV compressor & index key owner (layers 2, 8, 14, 20) */
    uint16_t *attn_comp_wkv   = nullptr; /* BF16 [5120, 512] */
    uint16_t *attn_comp_wgate = nullptr; /* BF16 [5120, 512] (layers 2, 8, 14 only) */
    float    *attn_comp_norm  = nullptr; /* F32 [512] */
    uint16_t *indexer_attn_k  = nullptr; /* BF16 [512, 128] */
    float    *indexer_k_norm  = nullptr; /* F32 [128] */

    /* Optional index query source (layers 2, 8, 14, 20, 24, 28, 32, 36) */
    void     *indexer_q_b     = nullptr; /* Q8_0 [1280, 4096] */
    uint16_t *indexer_proj    = nullptr; /* BF16 [5120, 32] */

    /* FFN static */
    float    *ffn_norm        = nullptr; /* F32 [5120] */
    uint16_t *ffn_gate_inp    = nullptr; /* BF16 [5120, 384] */
    float    *exp_probs_b     = nullptr; /* F32 [384] */
    float    *exp_probs_b_vl  = nullptr; /* Optional F32 [384] (vision image-span routing bias) */
    void     *ffn_gate_shexp  = nullptr; /* Q8_0 [5120, 2304] */
    void     *ffn_up_shexp    = nullptr; /* Q8_0 [5120, 2304] */
    void     *ffn_down_shexp  = nullptr; /* Q8_0 [2304, 5120] */

    /* Optional Engram projection weights (layers 1 & 14) */
    void     *engram_wkv      = nullptr; /* Q8_0 [6144, 25600] */
    uint16_t *engram_q        = nullptr; /* BF16 [5120, 4] */
    uint16_t *engram_k        = nullptr; /* BF16 [5120, 4] */
};

struct EngramPrefetchTask {
    std::mutex              mu;
    std::condition_variable cv;
    bool                    ready[DS41_ENGRAM_LAYER_COUNT] = { true, true };
    bool                    ok = true;
    std::string             err;
    std::thread             worker;

    /* Identity tag for lookahead validation (rejects any stale buffer on reset/branch). */
    bool                    tag_valid = false;
    uint32_t                tag_pos0 = 0u;
    uint32_t                tag_T = 0u;
    uint32_t                tag_prev_len = 0u;
    uint32_t                tag_prev[3]{};
    std::vector<uint32_t>   tag_tids;

    void join_if_active() {
        if (worker.joinable()) worker.join();
    }
    void invalidate() {
        join_if_active();
        tag_valid = false;
        tag_tids.clear();
        ready[0] = true;
        ready[1] = true;
        ok = true;
        err.clear();
    }
};

struct EngramLookaheadDesc {
    const uint32_t *token_ids = nullptr;
    uint32_t        pos0 = 0u;
    uint32_t        T = 0u;
    uint32_t        prev3[3]{};
    uint32_t        prev3_len = 0u;
};

struct MissJob {
    uint16_t expert_id;
    uint32_t dst_slot;
    uint32_t rank_or_idx;
    float    weight;
    uint64_t lba_key;
    bool     use_mzg2;
    ds41_mzg2_span mzg2_span;
    ds41_expert_spans raw_spans;
};

struct PfSlot {
    bool           in_flight = false;
    bool           ready     = false;
    bool           discard   = false;
    bool           io_failed = false;
    uint32_t       layer     = 0u;
    uint16_t       expert_id = 0u;
    uint32_t       rem_parts = 0u;
    ds41_mzg2_span span{};
};

static inline uint32_t mzg2_part_expected_bytes(const ds41_mzg2_span &sp, uint32_t part)
{
    if (sp.mirror_fd >= 0 && sp.split_bytes > 0u && sp.split_bytes < sp.bytes) {
        return (part == 0u) ? sp.split_bytes : (sp.bytes - sp.split_bytes);
    }
    return sp.bytes;
}

struct RlensScreenBucket {
    uint64_t true_all    = 0u;
    uint64_t hit_all     = 0u;
    uint64_t true_misses = 0u;
    uint64_t pred_misses = 0u;
    uint64_t hit_misses  = 0u;
};

struct RlensScreenState {
    /* [probe: 0=Delta0.5, 1=Delta1.0, 2=Delta1.0+sh][k_idx: 4,6,8,10][layer_grp: L0, L1..9, L10..19, L20..29, L30..39] */
    RlensScreenBucket b[3][4][5]{};
    uint16_t          pending_d10[DS41_MAX_VERIFY_TOKENS * kRlensMaxK]{};
    uint16_t          pending_d10s[DS41_MAX_VERIFY_TOKENS * kRlensMaxK]{};
    bool              pending_valid = false;
    uint32_t          pending_layer = 0u;
};

} /* anonymous namespace */

struct ds41_worker {
    nc5f_gguf_model   static_gguf{};
    bool              static_gguf_open = false;
    nc5f_gguf_model   engram_gguf{};
    bool              engram_gguf_open = false;
    ds41_mzg2_store  *mzg2 = nullptr;

    ds41_engram_meta  engram_meta{};
    int               engram_fd = -1;
    uint64_t          engram_table_off[DS41_ENGRAM_LAYER_COUNT] = { 0u, 0u };
    bool              disable_engram = false;

    uint32_t          max_context = 131072u;
    uint32_t          slots_per_layer = DS41_DEFAULT_SLOTS;
    uint32_t          total_cache_slots = 0u;
    uint32_t          chunk_cap = 512u;
    uint32_t          tail_chunk_cap = 0u; /* 0 = use chunk_cap */
    uint32_t          scratch_cap = 512u; /* >= max(chunk_cap, tail_chunk_cap, DS41_MAX_VERIFY_TOKENS) */
    bool              compact_kv = true;
    bool              enable_yoco_tail_skip = true;
    bool              enable_yoco_append_skip = true;
    bool              enable_yoco_tail_staircase = true;
    bool              force_raw_gguf = false;
    ds41_layer_stats  layer_stats{};

    uint32_t          seq_pos = 0u;
    uint32_t          wmma_prefix_valid_to = 0u;  /* contiguous [0..N) computed in full-WMMA prefill (T >= 18) */
    uint32_t          yoco_valid_from = 0u;       /* upper-YOCO (L21..39) skip floor, independent of raw ring */
    uint32_t          raw_ring_valid_from = 0u; /* oldest un-overwritten row in 2048-row raw KV ring */
    uint32_t          raw_valid_from[DS41_LAYER_COUNT]{};
    std::vector<uint32_t> token_history;

    /* Sticky flag set whenever a device-mutating HIP copy/sync or I/O drain fails. */
    mutable bool      device_faulted = false;

    /* Lightweight host-RAM prompt-boundary checkpoint (~13-25 MiB) surviving >1,920-token decode wraps. */
    struct BoundaryCheckpoint {
        bool                  valid = false;
        uint32_t              pos = 0u;
        uint32_t              yoco_valid_from = 0u;
        uint32_t              raw_from = 0u;
        uint32_t              raw_count = 0u;
        uint32_t              raw_valid_from[DS41_LAYER_COUNT]{};
        std::vector<uint16_t> raw_kv_layers; /* [40, raw_count, 512] FP16 */
        uint32_t              dh_from = 0u;
        uint32_t              dh_to = 0u;
        std::vector<float>    dspark_hist;   /* [dh_to - dh_from, 15360] F32 */
        void clear() {
            valid = false;
            pos = yoco_valid_from = raw_from = raw_count = dh_from = dh_to = 0u;
            memset(raw_valid_from, 0, sizeof(raw_valid_from));
            std::vector<uint16_t>().swap(raw_kv_layers);
            std::vector<float>().swap(dspark_hist);
        }
    } boundary_ckpt;

    /* Streams & events */
    hipStream_t       stream = nullptr;
    hipStream_t       expert_stream = nullptr;
    hipStream_t       decode_stream = nullptr;
    hipEvent_t        route_ready_ev = nullptr;
    hipEvent_t        expert_done_ev = nullptr;
    hipEvent_t        scratch_ev[kScratchExpertSlots]{};
    bool              scratch_ev_armed[kScratchExpertSlots]{};

    /* Single contiguous resident static weight arena (~9.56 GiB) */
    uint8_t          *static_arena = nullptr;
    uint16_t         *token_embd_bf16 = nullptr;
    uint16_t         *output_bf16 = nullptr;
    float            *output_norm_f32 = nullptr;
    LayerWeights      layers[DS41_LAYER_COUNT]{};

    /* Global-DLFU expert cache controller + VRAM pool */
    ergo_expert_cache *cache = nullptr;
    uint8_t           *expert_pool = nullptr;

    /* io_uring + HIP-mapped staging buffers (16 demand + optional 12 R-Lens prefetch) */
    k3_io_uring       *ring = nullptr;
    uint32_t           n_staging_alloc = kStagingSlots;
    void              *stage_host[kTotalStagingSlots]{};
    void              *stage_dev[kTotalStagingSlots]{};
    hipEvent_t         stage_ev[kTotalStagingSlots]{};
    bool               stage_ev_armed[kTotalStagingSlots]{};
    uint64_t           stage_slot_bytes = 0u;
    uint32_t          *mzg2_err_h = nullptr;
    uint32_t          *mzg2_err_d = nullptr;
    std::vector<size_t> mzg2_dirty_err;

    /* R-Lens Shortcut-MoE Prefetch state (strictly bit-exact; never mutates expert cache) */
    ds41_rlens_mode    rlens_mode = DS41_RLENS_OFF;
    uint32_t           rlens_top_k = DS41_EXPERTS_PER_TOKEN;
    uint32_t           rlens_min_layer = 0u;
    bool               rlens_adaptive = true;
    bool               rlens_paused = false;
    uint32_t           rlens_hot_streak = 0u;
    PfSlot             pf[kPfStagingSlots]{};
    float             *rlens_cur = nullptr;      /* [8, 5120] F32 */
    float             *rlens_logits = nullptr;   /* [8, 384] F32 */
    uint16_t          *rlens_ids_h = nullptr;    /* [8, kRlensMaxK] mapped */
    uint16_t          *rlens_ids_d = nullptr;
    hipEvent_t         rlens_ready_ev = nullptr;
    float             *rlens_inpL = nullptr;     /* [8, 4, 5120] F32 (cross/screen) */
    float             *rlens_x_pre = nullptr;    /* [8, 4] */
    float             *rlens_x_post = nullptr;   /* [8, 4] */
    float             *rlens_x_comb = nullptr;   /* [8, 16] */
    float             *rlens_x_norm = nullptr;   /* [8, 20480] */
    float             *rlens_x_mixes = nullptr;  /* [8, 24] */
    uint16_t          *rlens_x_ids_h = nullptr;  /* [8, kRlensMaxK] mapped */
    uint16_t          *rlens_x_ids_d = nullptr;
    hipEvent_t         rlens_x_ready_ev = nullptr;
    RlensScreenState   rlens_screen{};

    /* Double-buffered Engram mapped buffers [2][2][chunk_cap * 24 * 272 B] + 1-chunk lookahead */
    uint8_t           *engram_q8_h[2][DS41_ENGRAM_LAYER_COUNT]{};
    uint8_t           *engram_q8_d[2][DS41_ENGRAM_LAYER_COUNT]{};
    EngramPrefetchTask engram_pf[2];

    /* KV caches */
    uint16_t          *raw_kv_ring[DS41_LAYER_COUNT]{};       /* [kRawRingCap, 512] FP16 per layer */
    void              *comp_kv[DS41_KV_SOURCE_COUNT]{};       /* 0..2: ratio 2 (max_ctx/2), 3: ratio 1 (max_ctx) */
    void              *idx_k[DS41_KV_SOURCE_COUNT]{};         /* matching compressed rows */
    float             *carry_kv[3]{};                         /* [512] F32 for L2, L8, L14 */
    float             *carry_score[3]{};                      /* [512] F32 for L2, L8, L14 */
    float             *pre_verify_carry_kv[3]{};              /* [512] F32 snapshot before verify */
    float             *pre_verify_carry_score[3]{};           /* [512] F32 snapshot before verify */
    float             *verify_state_kv[3]{};                  /* [8, 512] F32 states during verify */
    float             *verify_state_score[3]{};               /* [8, 512] F32 states during verify */
    uint32_t           verify_pos0 = 0u;
    uint32_t           verify_B = 0u;
    bool               verify_rollback_valid = false;

    /* DSpark L37/38/39 target feature capture buffer [133, 15360] F32 + committed ring [2048, 15360] F32 */
    static constexpr uint32_t kDsparkHistCap = kRawRingCap; /* matches raw SWA truncation window */
    bool               capture_dspark_features = false;
    float             *dspark_feat_d = nullptr;
    float             *dspark_hist_d = nullptr;
    uint32_t           dspark_feat_pos0 = 0u;
    uint32_t           dspark_feat_count = 0u;
    uint32_t           dspark_hist_valid_from = 0u;
    uint32_t           dspark_hist_valid_to = 0u;
    bool               verify_hist_committed = false;

    /* Activation & scratch buffers (sized for chunk_cap) */
    float             *inpL[2]{};             /* [chunk_cap, 4, 5120] */
    float             *pre_mix_cur = nullptr; /* [chunk_cap, 4] */
    float             *attn_pre = nullptr;    /* [chunk_cap, 4] */
    float             *hc_post_w = nullptr;   /* [chunk_cap, 4] */
    float             *hc_comb = nullptr;     /* [chunk_cap, 16] */
    float             *hc_norm = nullptr;     /* [chunk_cap, 20480] */
    float             *hc_mixes = nullptr;    /* [chunk_cap, 24] */

    float             *cur_f32 = nullptr;     /* [chunk_cap, 5120] */
    uint16_t          *cur_bf16 = nullptr;    /* [chunk_cap, 5120] */
    float             *qr_f32 = nullptr;      /* [chunk_cap, 1280] */
    float             *q_f32 = nullptr;       /* [chunk_cap, 32768] */
    float             *kv_f32 = nullptr;      /* [chunk_cap, 512] */
    float             *attn_out_q = nullptr;  /* [chunk_cap, 32768] */
    float             *oa_f32 = nullptr;      /* [chunk_cap, 8192] */
    float             *state_kv = nullptr;    /* [chunk_cap, 512] */
    float             *state_score = nullptr; /* [chunk_cap, 512] */
    float             *latent_pre = nullptr;  /* [chunk_cap, 512] */
    int32_t           *emit_pos_d = nullptr;  /* [chunk_cap] */
    float             *idx_k_raw = nullptr;   /* [chunk_cap, 128] */
    float             *idx_q = nullptr;       /* [chunk_cap, 4096] */
    float             *idx_w = nullptr;       /* [chunk_cap, 32] */

    float             *idx_scores = nullptr;       /* [kIdxScoreCapFloats] */
    float             *cand_blk_scores = nullptr;  /* [max_cand_rows * max_n_blk] or reused from idx_scores */
    int32_t           *topk_idx = nullptr;         /* [chunk_cap, 512] */
    int32_t           *cand_blocks = nullptr;      /* [chunk_cap, 2048] */
    int32_t           *cand_local_idx = nullptr;   /* [chunk_cap, 512] */
    float             *topk_stage_scores = nullptr;/* [kTopkStageCapElems] */
    int32_t           *topk_stage_cols = nullptr;  /* [kTopkStageCapElems] */
    float             *splitk_scratch = nullptr;   /* [16, 64, 16, 514] */

    float             *engram_emb_f32 = nullptr;   /* [chunk_cap, 6144] */
    float             *engram_kv_f32 = nullptr;    /* [chunk_cap, 25600] */

    float             *router_logits = nullptr;    /* [chunk_cap, 384] */
    float             *sh_gate = nullptr;          /* [chunk_cap, 2304] */
    float             *sh_up = nullptr;            /* [chunk_cap, 2304] */
    float             *sh_out = nullptr;           /* [chunk_cap, 5120] */
    float             *dec_inter_buf = nullptr;             /* [6, 2304] contiguous F32 for decode */
    float             *moe_slots = nullptr;        /* [chunk_cap, 6, 5120] */
    uint16_t          *inter_bf16 = nullptr;       /* [chunk_cap, 6, 2304] */
    float             *logits_d = nullptr;         /* [129280] */

    /* Mapped host/device control buffers */
    uint32_t          *tids_h = nullptr, *tids_d = nullptr;
    uint16_t          *top6_ids_h = nullptr, *top6_ids_d = nullptr;
    float             *top6_w_h = nullptr, *top6_w_d = nullptr;
    uint32_t          *tok_idx_h = nullptr, *tok_idx_d = nullptr;
    uint32_t          *dst_slot_h = nullptr, *dst_slot_d = nullptr;
    float             *wt_h = nullptr, *wt_d = nullptr;
    uint32_t          *argmax_id_h = nullptr, *argmax_id_d = nullptr;
    float             *argmax_val_h = nullptr, *argmax_val_d = nullptr;

    /* Optional diagnostic layer dump */
    int32_t            dump_layer = -1;
    float             *dump_buf = nullptr;
};

extern "C" void ds41_worker_config_init(ds41_worker_config *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_context = 131072u;
    cfg->slots_per_layer = DS41_DEFAULT_SLOTS;
    cfg->prefill_chunk_size = 512u;
    cfg->cache_policy = ERGO_CACHE_POLICY_GLOBAL_DLFU;
    cfg->dlfu_half_life = 32.0;
    cfg->compact_kv = true;
    cfg->enable_yoco_tail_skip = true;
    cfg->enable_yoco_append_skip = true;
    cfg->enable_yoco_tail_staircase = true;
    cfg->drive0_pct = 50u;
    cfg->rlens_mode = DS41_RLENS_OFF;
    cfg->rlens_top_k = DS41_EXPERTS_PER_TOKEN;
    cfg->rlens_min_layer = 0u;
    cfg->rlens_adaptive = true;
}

/* ---- Static Arena Loading ---- */

struct StaticTensorReq {
    std::string name;
    void      **ptr_out;
    uint64_t    arena_off;
    uint64_t    bytes;
    const nc5f_gguf_tensor *meta;
};

static bool load_static_arena(ds41_worker *w, char *error, size_t error_size)
{
    std::vector<StaticTensorReq> reqs;
    reqs.reserve(DS41_STATIC_TENSOR_COUNT);
    auto add = [&](const char *name, void **ptr_out) {
        StaticTensorReq r;
        r.name = name;
        r.ptr_out = ptr_out;
        r.arena_off = 0u;
        r.bytes = 0u;
        r.meta = nullptr;
        reqs.push_back(std::move(r));
    };

    add("token_embd.weight", reinterpret_cast<void **>(&w->token_embd_bf16));
    add("output.weight", reinterpret_cast<void **>(&w->output_bf16));
    add("output_norm.weight", reinterpret_cast<void **>(&w->output_norm_f32));

    char tn[128];
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        LayerWeights &lw = w->layers[l];
        auto add_l = [&](const char *sub, void **outp) {
            snprintf(tn, sizeof(tn), "blk.%u.%s", l, sub);
            add(tn, outp);
        };
        add_l("attn_norm.weight",       reinterpret_cast<void **>(&lw.attn_norm));
        add_l("attn_sinks.weight",      reinterpret_cast<void **>(&lw.attn_sinks));
        add_l("attn_q_a.weight",        &lw.wq_a);
        add_l("attn_q_a_norm.weight",   reinterpret_cast<void **>(&lw.attn_q_a_norm));
        add_l("attn_q_b.weight",        &lw.wq_b);
        add_l("attn_kv.weight",         &lw.wkv);
        add_l("attn_kv_a_norm.weight",  reinterpret_cast<void **>(&lw.attn_kv_norm));
        add_l("attn_output_a.weight",   &lw.wo_a);
        add_l("attn_output_b.weight",   &lw.wo_b);

        add_l("hc_attn_fn.weight",      reinterpret_cast<void **>(&lw.hc_attn_fn));
        add_l("hc_attn_base.weight",    reinterpret_cast<void **>(&lw.hc_attn_base));
        add_l("hc_attn_scale.weight",   reinterpret_cast<void **>(&lw.hc_attn_scale));
        add_l("hc_ffn_fn.weight",       reinterpret_cast<void **>(&lw.hc_ffn_fn));
        add_l("hc_ffn_base.weight",     reinterpret_cast<void **>(&lw.hc_ffn_base));
        add_l("hc_ffn_scale.weight",    reinterpret_cast<void **>(&lw.hc_ffn_scale));

        if (ds41_layer_is_kv_source(l)) {
            add_l("attn_compressor_kv.weight",   reinterpret_cast<void **>(&lw.attn_comp_wkv));
            if (ds41_layer_has_comp_gate(l)) {
                add_l("attn_compressor_gate.weight", reinterpret_cast<void **>(&lw.attn_comp_wgate));
            }
            add_l("attn_compressor_norm.weight", reinterpret_cast<void **>(&lw.attn_comp_norm));
            add_l("indexer.attn_k.weight",       reinterpret_cast<void **>(&lw.indexer_attn_k));
            add_l("indexer.k_norm.weight",       reinterpret_cast<void **>(&lw.indexer_k_norm));
        }
        if (ds41_layer_is_index_source(l)) {
            add_l("indexer.attn_q_b.weight", &lw.indexer_q_b);
            add_l("indexer.proj.weight",     reinterpret_cast<void **>(&lw.indexer_proj));
        }

        add_l("ffn_norm.weight",       reinterpret_cast<void **>(&lw.ffn_norm));
        add_l("ffn_gate_inp.weight",   reinterpret_cast<void **>(&lw.ffn_gate_inp));
        add_l("exp_probs_b.bias",      reinterpret_cast<void **>(&lw.exp_probs_b));
        snprintf(tn, sizeof(tn), "blk.%u.exp_probs_b_vl.bias", l);
        if (nc5f_gguf_find_tensor(&w->static_gguf, tn) != nullptr) {
            add(tn, reinterpret_cast<void **>(&lw.exp_probs_b_vl));
        }
        add_l("ffn_gate_shexp.weight", &lw.ffn_gate_shexp);
        add_l("ffn_up_shexp.weight",   &lw.ffn_up_shexp);
        add_l("ffn_down_shexp.weight", &lw.ffn_down_shexp);

        if (ds41_layer_engram_index(l) >= 0) {
            add_l("engram_wkv.weight", &lw.engram_wkv);
            add_l("engram_q.weight",   reinterpret_cast<void **>(&lw.engram_q));
            add_l("engram_k.weight",   reinterpret_cast<void **>(&lw.engram_k));
        }
    }

    uint64_t total_arena = 0u;
    for (auto &r : reqs) {
        r.meta = nc5f_gguf_find_tensor(&w->static_gguf, r.name.c_str());
        if (!r.meta) {
            set_err(error, error_size, "missing required DS4.1 static tensor: %s", r.name.c_str());
            return false;
        }
        total_arena = align_up(total_arena, 256u);
        r.arena_off = total_arena;
        r.bytes = r.meta->byte_length;
        total_arena += r.bytes;
    }

    if (hipMalloc(&w->static_arena, static_cast<size_t>(total_arena)) != hipSuccess) {
        set_err(error, error_size, "hipMalloc static_arena (%.2f GiB) failed",
                static_cast<double>(total_arena) / (1024.0 * 1024.0 * 1024.0));
        return false;
    }

    constexpr size_t kBounceBytes = 64u * 1024u * 1024u;
    void *bounce = nullptr;
    if (hipHostMalloc(&bounce, kBounceBytes, hipHostMallocDefault) != hipSuccess) {
        set_err(error, error_size, "hipHostMalloc static bounce (64 MiB) failed");
        return false;
    }

    bool ok = true;
    for (auto &r : reqs) {
        *r.ptr_out = w->static_arena + r.arena_off;
        uint64_t rem = r.bytes;
        uint64_t done = 0u;
        while (rem > 0u) {
            const size_t chunk = (rem > kBounceBytes) ? kBounceBytes : static_cast<size_t>(rem);
            if (!nc5f_gguf_pread_shard(&w->static_gguf, r.meta->shard, r.meta->byte_offset + done,
                                       bounce, chunk, error, error_size)) {
                ok = false;
                break;
            }
            if (hipMemcpy(w->static_arena + r.arena_off + done, bounce, chunk, hipMemcpyHostToDevice) != hipSuccess) {
                set_err(error, error_size, "hipMemcpy failed for %s", r.name.c_str());
                ok = false;
                break;
            }
            done += chunk;
            rem -= chunk;
        }
        if (!ok) break;
    }

    (void)hipHostFree(bounce);
    return ok;
}

/* ---- Engram Host Hashing + Multi-threaded Offset-Sorted pread ---- */

struct EngramLookupItem {
    uint64_t row;
    uint32_t dst_idx; /* t * 24 + b */
};

static bool fetch_engram_layer_rows(const ds41_worker *w,
                                    uint32_t           buf_idx,
                                    uint32_t           eg,
                                    const uint32_t    *token_ids,
                                    uint32_t           pos0,
                                    uint32_t           T,
                                    const uint32_t     prev3[3],
                                    uint32_t           prev3_len,
                                    char              *error,
                                    size_t             error_size)
{
    const uint64_t *mult   = w->engram_meta.multipliers + (size_t)eg * DS41_ENGRAM_MAX_NGRAM;
    const uint64_t *prime  = w->engram_meta.primes      + (size_t)eg * DS41_ENGRAM_COLS_PER_LAYER;
    const uint64_t *offset = w->engram_meta.offsets     + (size_t)eg * DS41_ENGRAM_COLS_PER_LAYER;
    const uint64_t  pad    = static_cast<uint64_t>(w->engram_meta.pad_id);

    auto map_tok = [&](uint32_t tok) -> uint64_t {
        if (tok >= DS41_VOCAB_SIZE) return pad;
        return static_cast<uint64_t>(static_cast<uint32_t>(w->engram_meta.token_map[tok]));
    };
    auto tok_at = [&](uint32_t abs_pos) -> uint32_t {
        if (abs_pos >= pos0) return token_ids[abs_pos - pos0];
        const uint32_t back = pos0 - abs_pos; /* 1..3 */
        if (back <= prev3_len) return prev3[prev3_len - back];
        return UINT32_MAX;
    };

    const size_t total_rows = static_cast<size_t>(T) * DS41_ENGRAM_COLS_PER_LAYER;
    std::vector<EngramLookupItem> items(total_rows);

    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t abs_pos = pos0 + t;
        uint64_t ctx[DS41_ENGRAM_MAX_NGRAM];
        ctx[0] = map_tok(token_ids[t]);
        for (uint32_t s = 1u; s < DS41_ENGRAM_MAX_NGRAM; ++s) {
            ctx[s] = (abs_pos >= s) ? map_tok(tok_at(abs_pos - s)) : pad;
        }
        uint64_t rolling = ctx[0] * mult[0];
        for (uint32_t s = 1u; s < DS41_ENGRAM_MAX_NGRAM; ++s) {
            rolling ^= ctx[s] * mult[s];
            for (uint32_t h = 0u; h < DS41_ENGRAM_HEADS; ++h) {
                const uint32_t b = (s - 1u) * DS41_ENGRAM_HEADS + h;
                const uint64_t row = (rolling % prime[b]) + offset[b];
                const uint32_t dst_idx = t * DS41_ENGRAM_COLS_PER_LAYER + b;
                items[dst_idx] = { row, dst_idx };
            }
        }
    }

    std::sort(items.begin(), items.end(), [](const EngramLookupItem &a, const EngramLookupItem &b) {
        return a.row < b.row;
    });

    /* Build unique row list and read offset-sorted in parallel (8 threads when T >= 16). */
    std::vector<uint64_t> uniq_rows;
    std::vector<uint32_t> uniq_first;
    uniq_rows.reserve(total_rows);
    uniq_first.reserve(total_rows);
    for (size_t i = 0u; i < total_rows; ++i) {
        if (i == 0u || items[i].row != items[i - 1u].row) {
            uniq_rows.push_back(items[i].row);
            uniq_first.push_back(static_cast<uint32_t>(i));
        }
    }

    uint8_t *dst_base = w->engram_q8_h[buf_idx][eg];
    const uint64_t tbl_off = w->engram_table_off[eg];
    const int fd = w->engram_fd;
    const size_t n_uniq = uniq_rows.size();
    const uint32_t n_threads = (n_uniq >= 1024u) ? 32u : ((n_uniq >= 8u) ? 8u : 1u);

    std::atomic<bool> io_ok{true};
    auto worker_fn = [&](uint32_t tid) {
        const size_t u0 = (n_uniq * tid) / n_threads;
        const size_t u1 = (n_uniq * (tid + 1u)) / n_threads;
        uint8_t row_buf[DS41_ENGRAM_ROW_BYTES];
        for (size_t u = u0; u < u1; ++u) {
            const uint64_t file_off = tbl_off + uniq_rows[u] * DS41_ENGRAM_ROW_BYTES;
            if (!pread_full(fd, row_buf, DS41_ENGRAM_ROW_BYTES, file_off)) {
                io_ok.store(false, std::memory_order_relaxed);
                return;
            }
            const size_t i0 = uniq_first[u];
            const size_t i1 = (u + 1u < n_uniq) ? uniq_first[u + 1u] : total_rows;
            for (size_t i = i0; i < i1; ++i) {
                memcpy(dst_base + (size_t)items[i].dst_idx * DS41_ENGRAM_ROW_BYTES, row_buf, DS41_ENGRAM_ROW_BYTES);
            }
        }
    };

    if (n_threads == 1u) {
        worker_fn(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (uint32_t t = 0u; t < n_threads; ++t) threads.emplace_back(worker_fn, t);
        for (auto &th : threads) th.join();
    }

    if (!io_ok.load(std::memory_order_relaxed)) {
        set_err(error, error_size, "Engram pread failed for eg=%u", eg);
        return false;
    }
    return true;
}

static void join_and_invalidate_all_engram(ds41_worker *w)
{
    w->engram_pf[0].invalidate();
    w->engram_pf[1].invalidate();
}

static void fill_prev3_from_history(const ds41_worker *w, uint32_t pos0, uint32_t out_prev3[3], uint32_t *out_len)
{
    const uint32_t n = (pos0 < 3u) ? pos0 : 3u;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t p = pos0 - n + i;
        out_prev3[i] = (p < w->token_history.size()) ? w->token_history[p] : UINT32_MAX;
    }
    *out_len = n;
}

static bool engram_prefetch_matches(const EngramPrefetchTask &pf,
                                    const uint32_t           *token_ids,
                                    uint32_t                  pos0,
                                    uint32_t                  T,
                                    const uint32_t            prev3[3],
                                    uint32_t                  prev3_len)
{
    if (!pf.tag_valid || pf.tag_pos0 != pos0 || pf.tag_T != T || pf.tag_prev_len != prev3_len) {
        return false;
    }
    if (prev3_len > 0u && memcmp(pf.tag_prev, prev3, prev3_len * sizeof(uint32_t)) != 0) {
        return false;
    }
    if (pf.tag_tids.size() != T) return false;
    return (T == 0u) || (memcmp(pf.tag_tids.data(), token_ids, T * sizeof(uint32_t)) == 0);
}

static void start_engram_prefetch(ds41_worker    *w,
                                  uint32_t        buf_idx,
                                  const uint32_t *token_ids,
                                  uint32_t        pos0,
                                  uint32_t        T,
                                  const uint32_t  prev3[3],
                                  uint32_t        prev3_len)
{
    EngramPrefetchTask &pf = w->engram_pf[buf_idx];
    pf.join_if_active();
    if (w->disable_engram) {
        pf.ready[0] = true;
        pf.ready[1] = true;
        pf.ok = true;
        pf.tag_valid = false;
        return;
    }
    pf.ready[0] = false;
    pf.ready[1] = false;
    pf.ok = true;
    pf.err.clear();
    pf.tag_valid = true;
    pf.tag_pos0 = pos0;
    pf.tag_T = T;
    pf.tag_prev_len = prev3_len;
    for (uint32_t i = 0u; i < 3u; ++i) pf.tag_prev[i] = (i < prev3_len) ? prev3[i] : UINT32_MAX;
    pf.tag_tids.assign(token_ids, token_ids + T);

    std::vector<uint32_t> tids_copy(token_ids, token_ids + T);
    uint32_t p3[3] = { pf.tag_prev[0], pf.tag_prev[1], pf.tag_prev[2] };

    pf.worker = std::thread([w, buf_idx, tids_copy = std::move(tids_copy), pos0, T, p3, prev3_len]() {
        EngramPrefetchTask &tpf = w->engram_pf[buf_idx];
        char ebuf[256];
        for (uint32_t eg = 0u; eg < DS41_ENGRAM_LAYER_COUNT; ++eg) {
            ebuf[0] = '\0';
            bool ok = fetch_engram_layer_rows(w, buf_idx, eg, tids_copy.data(), pos0, T, p3, prev3_len,
                                              ebuf, sizeof(ebuf));
            {
                std::lock_guard<std::mutex> lk(tpf.mu);
                if (!ok) {
                    tpf.ok = false;
                    tpf.err = ebuf;
                }
                tpf.ready[eg] = true;
            }
            tpf.cv.notify_all();
            if (!ok) {
                std::lock_guard<std::mutex> lk(tpf.mu);
                for (uint32_t j = eg + 1u; j < DS41_ENGRAM_LAYER_COUNT; ++j) tpf.ready[j] = true;
                tpf.cv.notify_all();
                return;
            }
        }
    });
}

static bool wait_engram_prefetch(ds41_worker *w, uint32_t buf_idx, uint32_t eg,
                                 double *wait_ms, char *error, size_t error_size)
{
    if (w->disable_engram) return true;
    EngramPrefetchTask &pf = w->engram_pf[buf_idx];
    const double t0 = now_ms();
    std::unique_lock<std::mutex> lk(pf.mu);
    pf.cv.wait(lk, [&]() { return pf.ready[eg]; });
    const bool ok = pf.ok;
    if (!ok) set_err(error, error_size, "%s", pf.err.c_str());
    if (wait_ms) *wait_ms += (now_ms() - t0);
    return ok;
}

static void commit_dspark_hist_range(ds41_worker *w, uint32_t pos0, uint32_t count)
{
    if (count == 0u) return;
    if (w->dspark_hist_valid_to == pos0) {
        w->dspark_hist_valid_to = pos0 + count;
        const uint32_t floor = (w->dspark_hist_valid_to > ds41_worker::kDsparkHistCap)
            ? (w->dspark_hist_valid_to - ds41_worker::kDsparkHistCap) : 0u;
        if (floor > w->dspark_hist_valid_from) w->dspark_hist_valid_from = floor;
    } else {
        const uint32_t end = pos0 + count;
        const uint32_t floor = (end > ds41_worker::kDsparkHistCap)
            ? (end - ds41_worker::kDsparkHistCap) : 0u;
        w->dspark_hist_valid_from = (pos0 > floor) ? pos0 : floor;
        w->dspark_hist_valid_to = end;
    }
}

static bool copy_dspark_ring_to_linear(ds41_worker *w, float *dst_dev, uint32_t pos0, uint32_t count,
                                       char *error, size_t error_size)
{
    if (count == 0u) return true;
    const uint32_t cap = ds41_worker::kDsparkHistCap;
    const size_t row_bytes = (size_t)DS41_DSPARK_FEAT_DIM * sizeof(float);
    const uint32_t ring_pos = pos0 % cap;
    const uint32_t first = (count <= cap - ring_pos) ? count : (cap - ring_pos);
    if (hipMemcpyAsync(dst_dev, w->dspark_hist_d + (size_t)ring_pos * DS41_DSPARK_FEAT_DIM,
                       first * row_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
        set_err(error, error_size, "dspark_hist ring->linear copy (part1) failed");
        return false;
    }
    if (count > first) {
        const uint32_t rem = count - first;
        if (hipMemcpyAsync(dst_dev + (size_t)first * DS41_DSPARK_FEAT_DIM, w->dspark_hist_d,
                           rem * row_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
            set_err(error, error_size, "dspark_hist ring->linear copy (part2) failed");
            return false;
        }
    }
    return true;
}

static bool copy_linear_to_dspark_ring(ds41_worker *w, const float *src_dev, uint32_t pos0, uint32_t count,
                                       char *error, size_t error_size)
{
    if (count == 0u) return true;
    const uint32_t cap = ds41_worker::kDsparkHistCap;
    const size_t row_bytes = (size_t)DS41_DSPARK_FEAT_DIM * sizeof(float);
    const uint32_t ring_pos = pos0 % cap;
    const uint32_t first = (count <= cap - ring_pos) ? count : (cap - ring_pos);
    if (hipMemcpyAsync(w->dspark_hist_d + (size_t)ring_pos * DS41_DSPARK_FEAT_DIM, src_dev,
                       first * row_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
        set_err(error, error_size, "dspark_hist linear->ring copy (part1) failed");
        return false;
    }
    if (count > first) {
        const uint32_t rem = count - first;
        if (hipMemcpyAsync(w->dspark_hist_d, src_dev + (size_t)first * DS41_DSPARK_FEAT_DIM,
                           rem * row_bytes, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
            set_err(error, error_size, "dspark_hist linear->ring copy (part2) failed");
            return false;
        }
    }
    return true;
}

/* ---- Routed Expert Miss Loader (MZG2 + io_uring with raw fallback) ---- */

static bool submit_miss_io(ds41_worker *w, uint32_t st_idx, const MissJob &job, uint64_t user_tag,
                           char *error, size_t error_size)
{
    if (w->stage_ev_armed[st_idx]) {
        if (hipEventSynchronize(w->stage_ev[st_idx]) != hipSuccess) {
            set_err(error, error_size, "hipEventSynchronize stage_ev[%u] failed", st_idx);
            return false;
        }
        w->stage_ev_armed[st_idx] = false;
    }

    if (job.use_mzg2) {
        const ds41_mzg2_span &sp = job.mzg2_span;
        if (sp.mirror_fd >= 0 && sp.split_bytes > 0u && sp.split_bytes < sp.bytes) {
            k3_io_request reqs[2];
            uint64_t boffs[2];
            reqs[0] = { sp.direct_fd, sp.offset, sp.split_bytes, static_cast<uint16_t>(st_idx * 2u + 0u), (user_tag << 1) | 0u };
            boffs[0] = 0u;
            reqs[1] = { sp.mirror_fd, sp.offset + sp.split_bytes, sp.bytes - sp.split_bytes,
                        static_cast<uint16_t>(st_idx * 2u + 1u), (user_tag << 1) | 1u };
            boffs[1] = sp.split_bytes;
            return k3_io_uring_submit_batch_at(w->ring, reqs, boffs, 2u, error, error_size);
        }
        k3_io_request req = { sp.direct_fd, sp.offset, sp.bytes, static_cast<uint16_t>(st_idx * 2u + 0u), (user_tag << 1) | 0u };
        return k3_io_uring_submit(w->ring, &req, 1u, error, error_size);
    }

    /* Raw GGUF fallback: 3 contiguous pread reads directly into staging buffer. */
    uint8_t *dst = static_cast<uint8_t *>(w->stage_host[st_idx]);
    const ds41_expert_spans &rs = job.raw_spans;
    if (!pread_full(rs.gate_fd, dst,                                      static_cast<size_t>(rs.mat_bytes), rs.gate_offset) ||
        !pread_full(rs.up_fd,   dst + static_cast<size_t>(rs.mat_bytes),  static_cast<size_t>(rs.mat_bytes), rs.up_offset) ||
        !pread_full(rs.down_fd, dst + 2u * static_cast<size_t>(rs.mat_bytes), static_cast<size_t>(rs.mat_bytes), rs.down_offset)) {
        set_err(error, error_size, "raw GGUF pread failed for expert %u", job.expert_id);
        return false;
    }
    return true;
}

static bool launch_decode_miss_unpack(ds41_worker *w, uint32_t layer, const MissJob &job, uint32_t st_idx,
                                      char *error, size_t error_size)
{
    uint8_t *dst_slot_ptr = w->expert_pool + static_cast<size_t>(job.dst_slot) * DS41_EXPERT_TOTAL_BYTES;
    if (job.use_mzg2) {
        const size_t err_idx = static_cast<size_t>(layer) * DS41_ROUTED_EXPERTS_PER_LAYER + job.expert_id;
        w->mzg2_err_h[err_idx] = 0u;
        w->mzg2_dirty_err.push_back(err_idx);
        if (!ds41_mzg2_store_launch(w->mzg2, layer, job.expert_id,
                                    w->stage_host[st_idx], w->stage_dev[st_idx],
                                    job.mzg2_span.bytes, dst_slot_ptr,
                                    w->mzg2_err_d + err_idx, w->expert_stream, error, error_size)) {
            return false;
        }
    } else {
        const uint8_t *src = static_cast<const uint8_t *>(w->stage_dev[st_idx]);
        if (!ds41_rocm_gguf_mxfp4_unpack_ocp(dst_slot_ptr,
                                             src,
                                             src + DS41_EXPERT_MAT_RAW_BYTES,
                                             src + 2u * DS41_EXPERT_MAT_RAW_BYTES,
                                             w->expert_stream)) {
            set_err(error, error_size, "raw MXFP4 unpack launch failed");
            return false;
        }
    }
    if (hipEventRecord(w->stage_ev[st_idx], w->expert_stream) != hipSuccess) {
        set_err(error, error_size, "hipEventRecord stage_ev failed");
        return false;
    }
    w->stage_ev_armed[st_idx] = true;
    return true;
}

/* ---- R-Lens Shortcut-MoE Prefetch Helpers (strictly bit-exact; read-only cache lookup) ---- */

static void drain_outstanding_ring_io(ds41_worker *w)
{
    if (!w || !w->ring) return;
    char derr[128];
    while (k3_io_uring_outstanding(w->ring) > 0u) {
        k3_io_completion cqe[32];
        uint16_t got = 0u;
        if (!k3_io_uring_wait(w->ring, cqe, 32u, &got, derr, sizeof(derr)) || got == 0u) break;
    }
    for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
        w->pf[p].in_flight = false;
        w->pf[p].ready = false;
        w->pf[p].discard = false;
        w->pf[p].io_failed = false;
        w->pf[p].rem_parts = 0u;
    }
}

static inline void record_io_bytes(ds41_worker     *w,
                                   ds41_step_stats *stats,
                                   uint32_t         layer,
                                   uint64_t         bytes,
                                   bool             is_rlens_pf)
{
    if (stats) stats->io_bytes_read += bytes;
    if (w && layer < DS41_LAYER_COUNT) {
        w->layer_stats.io_bytes[layer] += bytes;
        if (is_rlens_pf) w->layer_stats.rlens_io_bytes[layer] += bytes;
    }
}

static bool poll_pf_ring(ds41_worker *w, char *error, size_t error_size, ds41_step_stats *stats = nullptr)
{
    if (!w->ring || w->n_staging_alloc <= kStagingSlots) return true;
    k3_io_completion cqe[32];
    uint16_t got = 0u;
    if (!k3_io_uring_peek(w->ring, cqe, 32u, &got, error, error_size)) return false;
    for (uint16_t ci = 0u; ci < got; ++ci) {
        if ((cqe[ci].user_data & kPfUserTagBit) != 0u) {
            const uint32_t p = static_cast<uint32_t>((cqe[ci].user_data & ~kPfUserTagBit) >> 1);
            const uint32_t part = static_cast<uint32_t>(cqe[ci].user_data & 1u);
            if (p < kPfStagingSlots && w->pf[p].in_flight) {
                const uint32_t exp = mzg2_part_expected_bytes(w->pf[p].span, part);
                if (cqe[ci].result < 0 || static_cast<uint32_t>(cqe[ci].result) != exp) {
                    w->pf[p].io_failed = true;
                } else {
                    record_io_bytes(w, stats, w->pf[p].layer, static_cast<uint64_t>(cqe[ci].result), true);
                }
                if (--w->pf[p].rem_parts == 0u) {
                    w->pf[p].in_flight = false;
                    const bool bad = w->pf[p].discard || w->pf[p].io_failed;
                    w->pf[p].discard = false;
                    w->pf[p].io_failed = false;
                    w->pf[p].ready = !bad;
                }
            }
        } else if (cqe[ci].result < 0) {
            set_err(error, error_size, "rlens io_uring read error %d", cqe[ci].result);
            return false;
        }
    }
    return true;
}

static bool drain_all_pf_io(ds41_worker *w, char *error, size_t error_size)
{
    if (!w->ring || w->n_staging_alloc <= kStagingSlots) return true;
    uint32_t pending = 0u;
    for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
        w->pf[p].ready = false;
        if (w->pf[p].in_flight) {
            w->pf[p].discard = true;
            pending++;
        }
    }
    while (pending > 0u) {
        k3_io_completion cqe[32];
        uint16_t got = 0u;
        if (!k3_io_uring_wait(w->ring, cqe, 32u, &got, error, error_size)) return false;
        for (uint16_t ci = 0u; ci < got; ++ci) {
            if ((cqe[ci].user_data & kPfUserTagBit) != 0u) {
                const uint32_t p = static_cast<uint32_t>((cqe[ci].user_data & ~kPfUserTagBit) >> 1);
                if (p < kPfStagingSlots && w->pf[p].in_flight && --w->pf[p].rem_parts == 0u) {
                    w->pf[p].in_flight = false;
                    w->pf[p].discard = false;
                    w->pf[p].io_failed = false;
                    w->pf[p].ready = false;
                    pending--;
                }
            }
        }
    }
    return true;
}

static bool submit_rlens_prefetch(ds41_worker     *w,
                                  uint32_t         layer,
                                  uint32_t         T,
                                  const uint16_t  *pred_ids,
                                  uint32_t         pred_k,
                                  ds41_step_stats *stats,
                                  char            *error,
                                  size_t           error_size)
{
    if (!w->ring || !w->mzg2 || w->force_raw_gguf || w->n_staging_alloc <= kStagingSlots) return true;
    if (!poll_pf_ring(w, error, error_size, stats)) return false;

    struct Cand {
        uint16_t       eid;
        ds41_mzg2_span span;
    };
    Cand cands[DS41_MAX_VERIFY_TOKENS * kRlensMaxK];
    uint32_t n_cand = 0u;
    uint8_t seen[DS41_ROUTED_EXPERTS_PER_LAYER]{};

    for (uint32_t i = 0u; i < T * pred_k; ++i) {
        const uint16_t e = pred_ids[i];
        if (e >= DS41_ROUTED_EXPERTS_PER_LAYER || seen[e]) continue;
        seen[e] = 1u;
        if (ergo_expert_cache_lookup(w->cache, static_cast<uint16_t>(layer), e) != ERGO_EXPERT_CACHE_NO_SLOT) {
            continue;
        }
        bool dup = false;
        for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
            if ((w->pf[p].in_flight || w->pf[p].ready) && !w->pf[p].discard &&
                w->pf[p].layer == layer && w->pf[p].expert_id == e) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        ds41_mzg2_span sp{};
        if (!ds41_mzg2_store_span(w->mzg2, layer, e, &sp)) continue;
        cands[n_cand++] = { e, sp };
    }
    if (n_cand == 0u) return true;

    std::sort(cands, cands + n_cand, [](const Cand &a, const Cand &b) {
        return a.span.offset < b.span.offset;
    });

    for (uint32_t ci = 0u; ci < n_cand; ++ci) {
        uint32_t slot_p = kPfStagingSlots;
        for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
            if (w->pf[p].in_flight || w->pf[p].ready) continue;
            const uint32_t st = kStagingSlots + p;
            if (w->stage_ev_armed[st]) {
                if (hipEventQuery(w->stage_ev[st]) != hipSuccess) continue;
                w->stage_ev_armed[st] = false;
            }
            slot_p = p;
            break;
        }
        if (slot_p == kPfStagingSlots) break;

        const uint32_t st = kStagingSlots + slot_p;
        const ds41_mzg2_span &sp = cands[ci].span;
        const uint64_t tag_base = kPfUserTagBit | (static_cast<uint64_t>(slot_p) << 1);
        uint32_t n_parts = 1u;
        if (sp.mirror_fd >= 0 && sp.split_bytes > 0u && sp.split_bytes < sp.bytes) {
            k3_io_request reqs[2];
            uint64_t boffs[2];
            reqs[0] = { sp.direct_fd, sp.offset, sp.split_bytes, static_cast<uint16_t>(st * 2u + 0u), tag_base | 0u };
            boffs[0] = 0u;
            reqs[1] = { sp.mirror_fd, sp.offset + sp.split_bytes, sp.bytes - sp.split_bytes,
                        static_cast<uint16_t>(st * 2u + 1u), tag_base | 1u };
            boffs[1] = sp.split_bytes;
            if (!k3_io_uring_submit_batch_at(w->ring, reqs, boffs, 2u, error, error_size)) return false;
            n_parts = 2u;
        } else {
            k3_io_request req = { sp.direct_fd, sp.offset, sp.bytes, static_cast<uint16_t>(st * 2u + 0u), tag_base | 0u };
            if (!k3_io_uring_submit(w->ring, &req, 1u, error, error_size)) return false;
        }
        w->pf[slot_p].in_flight = true;
        w->pf[slot_p].ready     = false;
        w->pf[slot_p].discard   = false;
        w->pf[slot_p].io_failed = false;
        w->pf[slot_p].layer     = layer;
        w->pf[slot_p].expert_id = cands[ci].eid;
        w->pf[slot_p].rem_parts = n_parts;
        w->pf[slot_p].span      = sp;
        if (stats) stats->rlens_submitted++;
    }
    return true;
}

static bool launch_rlens_cross_probe(ds41_worker *w,
                                     uint32_t     layer,
                                     int          cur_buf,
                                     bool         with_shared,
                                     uint32_t     T,
                                     uint32_t     pred_k,
                                     uint16_t    *dst_ids_d,
                                     hipEvent_t   ev_opt,
                                     char        *error,
                                     size_t       error_size)
{
    const uint32_t l_next = layer + 1u;
    if (l_next >= DS41_LAYER_COUNT) return true;
    const LayerWeights &ln = w->layers[l_next];
    if (!ds41_rocm_hc_post(w->rlens_inpL, with_shared ? w->sh_out : nullptr, w->inpL[cur_buf],
                           w->hc_post_w, w->hc_comb, T, DS41_HIDDEN_SIZE, w->stream) ||
        !ds41_rocm_hc_mix(w->rlens_x_pre, w->rlens_x_post, w->rlens_x_comb, w->rlens_x_norm, w->rlens_x_mixes,
                          w->rlens_inpL, ln.hc_attn_fn, ln.hc_attn_scale, ln.hc_attn_base,
                          T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, DS41_HC_EPS, DS41_HC_SINKHORN_ITERS, w->stream) ||
        !ds41_rocm_hc_rlens_pre_rmsnorm_f32(w->rlens_cur, w->rlens_inpL, w->rlens_x_pre, w->rlens_x_comb,
                                            ln.ffn_norm, T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, w->stream) ||
        !ds41_rocm_bf16_matmul_f32(w->rlens_logits, ln.ffn_gate_inp, w->rlens_cur,
                                   T, DS41_ROUTED_EXPERTS_PER_LAYER, DS41_HIDDEN_SIZE, true, w->stream) ||
        !ds41_rocm_router_sqrtsoftplus_topk(dst_ids_d, nullptr, w->rlens_logits, ln.exp_probs_b,
                                            T, DS41_ROUTED_EXPERTS_PER_LAYER, pred_k,
                                            DS41_EXPERT_WEIGHTS_SCALE, w->stream)) {
        set_err(error, error_size, "rlens cross probe failed at L%u->L%u", layer, l_next);
        return false;
    }
    if (ev_opt && hipEventRecord(ev_opt, w->stream) != hipSuccess) {
        set_err(error, error_size, "rlens cross event record failed at L%u", layer);
        return false;
    }
    return true;
}

static void score_rlens_screen(ds41_worker    *w,
                               uint32_t        layer,
                               uint32_t        T,
                               uint32_t        probe,
                               const uint16_t *pred_ids,
                               uint32_t        pred_stride)
{
    static constexpr uint32_t kKs[4] = { 4u, 6u, 8u, 10u };
    const uint32_t lg = (layer == 0u) ? 0u : ((layer < 10u) ? 1u : ((layer < 20u) ? 2u : ((layer < 30u) ? 3u : 4u)));

    uint8_t true_mask[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint8_t true_miss[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint64_t n_true_all = 0u, n_true_miss = 0u;
    for (uint32_t i = 0u; i < T * DS41_EXPERTS_PER_TOKEN; ++i) {
        const uint16_t e = w->top6_ids_h[i];
        if (e < DS41_ROUTED_EXPERTS_PER_LAYER && !true_mask[e]) {
            true_mask[e] = 1u;
            n_true_all++;
            if (ergo_expert_cache_lookup(w->cache, static_cast<uint16_t>(layer), e) == ERGO_EXPERT_CACHE_NO_SLOT) {
                true_miss[e] = 1u;
                n_true_miss++;
            }
        }
    }

    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t K = kKs[ki];
        uint8_t pred_mask[DS41_ROUTED_EXPERTS_PER_LAYER]{};
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K && k < pred_stride; ++k) {
                const uint16_t e = pred_ids[(size_t)t * pred_stride + k];
                if (e < DS41_ROUTED_EXPERTS_PER_LAYER) pred_mask[e] = 1u;
            }
        }
        RlensScreenBucket &bk = w->rlens_screen.b[probe][ki][lg];
        bk.true_all += n_true_all;
        bk.true_misses += n_true_miss;
        for (uint32_t e = 0u; e < DS41_ROUTED_EXPERTS_PER_LAYER; ++e) {
            if (!pred_mask[e]) continue;
            if (true_mask[e]) bk.hit_all++;
            if (ergo_expert_cache_lookup(w->cache, static_cast<uint16_t>(layer), static_cast<uint16_t>(e)) == ERGO_EXPERT_CACHE_NO_SLOT) {
                bk.pred_misses++;
                if (true_miss[e]) bk.hit_misses++;
            }
        }
    }
}

/* ---- Core Layer-Major Chunk Forward Pass (handles both Decode T=1 and Prefill T>1) ---- */

static bool run_moe_decode_layer(ds41_worker     *w,
                                 uint32_t         layer,
                                 ds41_step_stats *stats,
                                 char            *error,
                                 size_t           error_size)
{
    ergo_expert_cache_access acc[DS41_EXPERTS_PER_TOKEN];
    if (!ergo_expert_cache_plan(w->cache, static_cast<uint16_t>(layer),
                                w->top6_ids_h, DS41_EXPERTS_PER_TOKEN, acc, error, error_size)) {
        return false;
    }

    if (stats) stats->unique_experts += DS41_EXPERTS_PER_TOKEN;

    std::vector<MissJob> misses;
    misses.reserve(DS41_EXPERTS_PER_TOKEN);
    uint32_t scr_next = 0u;

    /* 1. Immediately enqueue ALL hit experts in 2 batched GPU launches (overlapped with miss I/O!). */
    uint32_t hit_slots[DS41_EXPERTS_PER_TOKEN];
    uint32_t hit_ranks[DS41_EXPERTS_PER_TOKEN];
    float    hit_wts[DS41_EXPERTS_PER_TOKEN];
    uint32_t n_hits = 0u;
    for (uint32_t k = 0u; k < DS41_EXPERTS_PER_TOKEN; ++k) {
        const uint16_t eid = w->top6_ids_h[k];
        const float wt = w->top6_w_h[k];
        if (acc[k].hit) {
            if (stats) stats->cache_hits++;
            hit_slots[n_hits] = acc[k].source_slot;
            hit_ranks[n_hits] = k;
            hit_wts[n_hits]   = wt;
            n_hits++;
        } else {
            if (stats) stats->cache_misses++;
            MissJob mj{};
            mj.expert_id = eid;
            mj.rank_or_idx = k;
            mj.weight = wt;
            mj.dst_slot = acc[k].admit ? acc[k].destination_slot : (w->total_cache_slots + (scr_next++ % kScratchExpertSlots));
            if (w->mzg2 && !w->force_raw_gguf && ds41_mzg2_store_span(w->mzg2, layer, eid, &mj.mzg2_span)) {
                mj.use_mzg2 = true;
                mj.lba_key = mj.mzg2_span.offset;
                if (stats) stats->mzg2_misses++;
            } else {
                mj.use_mzg2 = false;
                if (!ds41_resolve_expert_spans(&w->static_gguf, layer, eid, &mj.raw_spans, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                mj.lba_key = mj.raw_spans.gate_offset;
                if (stats) stats->raw_misses++;
            }
            misses.push_back(mj);
        }
    }
    if (n_hits > 0u) {
        if (!ds41_rocm_mxfp4_decode_batch_f32(w->dec_inter_buf, w->moe_slots, w->expert_pool,
                                              w->cur_f32, hit_slots, hit_ranks, hit_wts, n_hits,
                                              DS41_SWIGLU_CLAMP, w->expert_stream)) {
            ergo_expert_cache_abort(w->cache);
            set_err(error, error_size, "decode hit batch launch failed at L%u", layer);
            return false;
        }
    }

    if (!misses.empty()) {
        std::sort(misses.begin(), misses.end(), [](const MissJob &a, const MissJob &b) {
            return a.lba_key < b.lba_key;
        });

        /* Split MZG2 (async io_uring) and raw fallback. */
        std::vector<uint32_t> mzg2_idx;
        std::vector<uint32_t> raw_idx;
        for (uint32_t i = 0u; i < misses.size(); ++i) {
            if (misses[i].use_mzg2) mzg2_idx.push_back(i);
            else raw_idx.push_back(i);
        }

        if (!mzg2_idx.empty()) {
            if (!poll_pf_ring(w, error, error_size, stats)) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            const uint32_t nm = static_cast<uint32_t>(mzg2_idx.size());
            uint32_t rem_parts[DS41_EXPERTS_PER_TOKEN]{};
            uint32_t st_for_m[DS41_EXPERTS_PER_TOKEN]{};
            int32_t  pf_to_m[kPfStagingSlots];
            for (uint32_t p = 0u; p < kPfStagingSlots; ++p) pf_to_m[p] = -1;
            uint32_t done = 0u;
            uint32_t next_dem_st = 0u;

            auto launch_decode_miss_compute = [&](uint32_t m_idx, uint32_t st_idx) -> bool {
                const MissJob &mj = misses[mzg2_idx[m_idx]];
                if (!launch_decode_miss_unpack(w, layer, mj, st_idx, error, error_size)) {
                    return false;
                }
                const uint8_t *slot = w->expert_pool + static_cast<size_t>(mj.dst_slot) * DS41_EXPERT_TOTAL_BYTES;
                const uint32_t k = mj.rank_or_idx;
                if (!ds41_rocm_mxfp4_gate_up_swiglu_decode_f32(
                        w->dec_inter_buf + (size_t)k * DS41_MOE_INTERMEDIATE_SIZE,
                        slot + DS41_EXPERT_GATE_PACKED_OFF, slot + DS41_EXPERT_GATE_SCALE_OFF,
                        slot + DS41_EXPERT_UP_PACKED_OFF,   slot + DS41_EXPERT_UP_SCALE_OFF,
                        w->cur_f32, DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, DS41_SWIGLU_CLAMP, w->expert_stream) ||
                    !ds41_rocm_mxfp4_down_decode_f32(
                        w->moe_slots + (size_t)k * DS41_HIDDEN_SIZE,
                        slot + DS41_EXPERT_DOWN_PACKED_OFF, slot + DS41_EXPERT_DOWN_SCALE_OFF,
                        w->dec_inter_buf + (size_t)k * DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, DS41_MOE_INTERMEDIATE_SIZE, mj.weight, w->expert_stream)) {
                    set_err(error, error_size, "decode miss compute launch failed at L%u", layer);
                    return false;
                }
                return true;
            };

            for (uint32_t m = 0u; m < nm; ++m) {
                const MissJob &mj = misses[mzg2_idx[m]];
                uint32_t hit_p = kPfStagingSlots;
                if (w->n_staging_alloc > kStagingSlots) {
                    for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
                        if ((w->pf[p].ready || w->pf[p].in_flight) && !w->pf[p].discard &&
                            w->pf[p].layer == layer && w->pf[p].expert_id == mj.expert_id) {
                            hit_p = p;
                            break;
                        }
                    }
                }
                if (hit_p < kPfStagingSlots) {
                    if (stats) stats->rlens_hits++;
                    st_for_m[m] = kStagingSlots + hit_p;
                    if (w->pf[hit_p].ready) {
                        w->pf[hit_p].ready = false;
                        if (stats) stats->rlens_ready_hits++;
                        if (!launch_decode_miss_compute(m, st_for_m[m])) {
                            ergo_expert_cache_abort(w->cache);
                            return false;
                        }
                        done++;
                    } else {
                        pf_to_m[hit_p] = static_cast<int32_t>(m);
                    }
                } else {
                    const uint32_t dst = next_dem_st++ % kStagingSlots;
                    st_for_m[m] = dst;
                    rem_parts[m] = (mj.mzg2_span.mirror_fd >= 0 && mj.mzg2_span.split_bytes > 0u &&
                                    mj.mzg2_span.split_bytes < mj.mzg2_span.bytes) ? 2u : 1u;
                    if (!submit_miss_io(w, dst, mj, m, error, error_size)) {
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                }
            }

            /* Discard unmatched prefetches belonging to this layer (never blocks!). */
            if (w->n_staging_alloc > kStagingSlots) {
                for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
                    if (w->pf[p].layer == layer && pf_to_m[p] < 0) {
                        if (w->pf[p].ready) w->pf[p].ready = false;
                        if (w->pf[p].in_flight) w->pf[p].discard = true;
                    }
                }
            }

            k3_io_completion cqe[32];
            while (done < nm) {
                uint16_t got = 0u;
                const double t0 = now_ms();
                if (!k3_io_uring_wait(w->ring, cqe, 32u, &got, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                if (stats) stats->io_wait_ms += (now_ms() - t0);
                for (uint16_t ci = 0u; ci < got; ++ci) {
                    const uint32_t part = static_cast<uint32_t>(cqe[ci].user_data & 1u);
                    if ((cqe[ci].user_data & kPfUserTagBit) != 0u) {
                        const uint32_t p = static_cast<uint32_t>((cqe[ci].user_data & ~kPfUserTagBit) >> 1);
                        if (p < kPfStagingSlots && w->pf[p].in_flight) {
                            const uint32_t exp = mzg2_part_expected_bytes(w->pf[p].span, part);
                            if (cqe[ci].result < 0 || static_cast<uint32_t>(cqe[ci].result) != exp) {
                                w->pf[p].io_failed = true;
                            } else {
                                record_io_bytes(w, stats, w->pf[p].layer, static_cast<uint64_t>(cqe[ci].result), true);
                            }
                            if (--w->pf[p].rem_parts == 0u) {
                                w->pf[p].in_flight = false;
                                const bool io_bad = w->pf[p].io_failed;
                                const bool disc = w->pf[p].discard;
                                w->pf[p].discard = false;
                                w->pf[p].io_failed = false;
                                if (disc) {
                                    w->pf[p].ready = false;
                                } else if (io_bad) {
                                    w->pf[p].ready = false;
                                    if (pf_to_m[p] >= 0) {
                                        /* Incomplete/failed prefetch: discard and retry miss on demand! */
                                        const uint32_t m = static_cast<uint32_t>(pf_to_m[p]);
                                        pf_to_m[p] = -1;
                                        const MissJob &mj = misses[mzg2_idx[m]];
                                        const uint32_t dst = next_dem_st++ % kStagingSlots;
                                        st_for_m[m] = dst;
                                        rem_parts[m] = (mj.mzg2_span.mirror_fd >= 0 && mj.mzg2_span.split_bytes > 0u &&
                                                        mj.mzg2_span.split_bytes < mj.mzg2_span.bytes) ? 2u : 1u;
                                        if (!submit_miss_io(w, dst, mj, m, error, error_size)) {
                                            drain_outstanding_ring_io(w);
                                            ergo_expert_cache_abort(w->cache);
                                            return false;
                                        }
                                    }
                                } else if (pf_to_m[p] >= 0) {
                                    const uint32_t m = static_cast<uint32_t>(pf_to_m[p]);
                                    pf_to_m[p] = -1;
                                    if (!launch_decode_miss_compute(m, kStagingSlots + p)) {
                                        drain_outstanding_ring_io(w);
                                        ergo_expert_cache_abort(w->cache);
                                        return false;
                                    }
                                    done++;
                                } else {
                                    w->pf[p].ready = true;
                                }
                            }
                        }
                    } else {
                        const uint32_t m = static_cast<uint32_t>(cqe[ci].user_data >> 1);
                        const MissJob &mj = misses[mzg2_idx[m]];
                        const uint32_t exp = mzg2_part_expected_bytes(mj.mzg2_span, part);
                        if (cqe[ci].result < 0 || static_cast<uint32_t>(cqe[ci].result) != exp) {
                            drain_outstanding_ring_io(w);
                            ergo_expert_cache_abort(w->cache);
                            set_err(error, error_size,
                                    "short/failed decode io_uring read at L%u E%u part=%u (got=%d expected=%u)",
                                    layer, mj.expert_id, part, cqe[ci].result, exp);
                            return false;
                        }
                        record_io_bytes(w, stats, layer, static_cast<uint64_t>(cqe[ci].result), false);
                        if (--rem_parts[m] == 0u) {
                            if (!launch_decode_miss_compute(m, st_for_m[m])) {
                                drain_outstanding_ring_io(w);
                                ergo_expert_cache_abort(w->cache);
                                return false;
                            }
                            done++;
                        }
                    }
                }
            }
        } else if (w->n_staging_alloc > kStagingSlots) {
            /* No MZG2 misses this layer: release any false-positive prefetches for this layer. */
            if (!poll_pf_ring(w, error, error_size, stats)) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
                if (w->pf[p].layer == layer) {
                    if (w->pf[p].ready) w->pf[p].ready = false;
                    if (w->pf[p].in_flight) w->pf[p].discard = true;
                }
            }
        }

        for (uint32_t r = 0u; r < raw_idx.size(); ++r) {
            const MissJob &mj = misses[raw_idx[r]];
            const uint32_t st = r % kStagingSlots;
            const double t0 = now_ms();
            if (!submit_miss_io(w, st, mj, r, error, error_size)) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            if (stats) stats->io_wait_ms += (now_ms() - t0);
            if (!launch_decode_miss_unpack(w, layer, mj, st, error, error_size)) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
            const uint8_t *slot = w->expert_pool + static_cast<size_t>(mj.dst_slot) * DS41_EXPERT_TOTAL_BYTES;
            const uint32_t k = mj.rank_or_idx;
            if (!ds41_rocm_mxfp4_gate_up_swiglu_decode_f32(
                    w->dec_inter_buf + (size_t)k * DS41_MOE_INTERMEDIATE_SIZE,
                    slot + DS41_EXPERT_GATE_PACKED_OFF, slot + DS41_EXPERT_GATE_SCALE_OFF,
                    slot + DS41_EXPERT_UP_PACKED_OFF,   slot + DS41_EXPERT_UP_SCALE_OFF,
                    w->cur_f32, DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, DS41_SWIGLU_CLAMP, w->expert_stream) ||
                !ds41_rocm_mxfp4_down_decode_f32(
                    w->moe_slots + (size_t)k * DS41_HIDDEN_SIZE,
                    slot + DS41_EXPERT_DOWN_PACKED_OFF, slot + DS41_EXPERT_DOWN_SCALE_OFF,
                    w->dec_inter_buf + (size_t)k * DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, DS41_MOE_INTERMEDIATE_SIZE, mj.weight, w->expert_stream)) {
                ergo_expert_cache_abort(w->cache);
                set_err(error, error_size, "raw decode miss compute launch failed at L%u", layer);
                return false;
            }
        }
    }

    return ergo_expert_cache_commit(w->cache, error, error_size);
}

static bool launch_wmma_expert_list(ds41_worker                          *w,
                                    const std::vector<ds41_wmma_moe_item> &items,
                                    char                                 *error,
                                    size_t                                error_size)
{
    if (items.empty()) return true;
    /* Split into small (m <= 16) and large (m > 16) buckets so 16x64_w2 isn't padded by large m. */
    std::vector<ds41_wmma_moe_item> small_b, large_b;
    small_b.reserve(items.size());
    large_b.reserve(items.size());
    for (const auto &it : items) {
        if (it.count <= 16u) small_b.push_back(it);
        else large_b.push_back(it);
    }
    auto flush_bucket = [&](const std::vector<ds41_wmma_moe_item> &vec) -> bool {
        for (size_t i = 0u; i < vec.size(); i += DS41_WMMA_MOE_MAX_BATCH) {
            const uint32_t cnt = static_cast<uint32_t>(
                (vec.size() - i > DS41_WMMA_MOE_MAX_BATCH) ? DS41_WMMA_MOE_MAX_BATCH : (vec.size() - i));
            uint32_t max_m = 0u;
            for (uint32_t j = 0u; j < cnt; ++j) {
                if (vec[i + j].count > max_m) max_m = vec[i + j].count;
            }
            if (!ds41_rocm_mxfp4_swiglu_wmma_batch(w->inter_bf16, w->moe_slots, w->expert_pool,
                                                   w->cur_bf16, w->tok_idx_d, w->dst_slot_d, w->wt_d,
                                                   vec.data() + i, cnt, max_m, DS41_SWIGLU_CLAMP,
                                                   w->expert_stream)) {
                set_err(error, error_size, "mxfp4_swiglu_wmma_batch launch failed");
                return false;
            }
        }
        return true;
    };
    return flush_bucket(small_b) && flush_bucket(large_b);
}

static bool run_moe_prefill_layer(ds41_worker     *w,
                                  uint32_t         layer,
                                  uint32_t         T,
                                  ds41_step_stats *stats,
                                  char            *error,
                                  size_t           error_size)
{
    /* Convert cur_f32 [T, 5120] -> cur_bf16 on expert_stream (already waits on route_ready_ev). */
    if (!ds41_rocm_f32_to_bf16(w->cur_bf16, w->cur_f32, (uint64_t)T * DS41_HIDDEN_SIZE, w->expert_stream)) {
        set_err(error, error_size, "f32_to_bf16 failed at L%u", layer);
        return false;
    }

    uint32_t e_count[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    double   e_scores[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint8_t  protect_mask[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint32_t admit_slot[DS41_ROUTED_EXPERTS_PER_LAYER];

    for (uint32_t t = 0u; t < T; ++t) {
        const uint16_t *ids = w->top6_ids_h + (size_t)t * DS41_EXPERTS_PER_TOKEN;
        for (uint32_t k = 0u; k < DS41_EXPERTS_PER_TOKEN; ++k) {
            const uint16_t e = ids[k];
            e_count[e]++;
            e_scores[e] += 1.0;
        }
    }

    uint32_t e_off[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint32_t e_cur[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint32_t off = 0u;
    uint32_t n_uniq = 0u;
    for (uint32_t e = 0u; e < DS41_ROUTED_EXPERTS_PER_LAYER; ++e) {
        e_off[e] = off;
        e_cur[e] = off;
        off += e_count[e];
        if (e_count[e] > 0u) n_uniq++;
    }
    if (stats) stats->unique_experts += n_uniq;

    for (uint32_t t = 0u; t < T; ++t) {
        const uint16_t *ids = w->top6_ids_h + (size_t)t * DS41_EXPERTS_PER_TOKEN;
        const float    *wts = w->top6_w_h   + (size_t)t * DS41_EXPERTS_PER_TOKEN;
        for (uint32_t k = 0u; k < DS41_EXPERTS_PER_TOKEN; ++k) {
            const uint16_t e = ids[k];
            const uint32_t pos = e_cur[e]++;
            w->tok_idx_h[pos]  = t;
            w->dst_slot_h[pos] = t * DS41_EXPERTS_PER_TOKEN + k;
            w->wt_h[pos]       = wts[k];
        }
    }

    /* Separate hits & misses; protect ALL hits from eviction during this layer's prefill warm plan! */
    std::vector<ds41_wmma_moe_item> hit_items;
    hit_items.reserve(n_uniq);
    std::vector<uint16_t> miss_eids;
    miss_eids.reserve(n_uniq);

    for (uint32_t e = 0u; e < DS41_ROUTED_EXPERTS_PER_LAYER; ++e) {
        if (e_count[e] == 0u) continue;
        const uint32_t slot = ergo_expert_cache_lookup(w->cache, static_cast<uint16_t>(layer), static_cast<uint16_t>(e));
        if (slot != ERGO_EXPERT_CACHE_NO_SLOT) {
            protect_mask[e] = 1u;
            hit_items.push_back({ slot, e_count[e], e_off[e], e_off[e] });
            if (stats) stats->cache_hits++;
        } else {
            miss_eids.push_back(static_cast<uint16_t>(e));
            if (stats) stats->cache_misses++;
        }
    }

    if (!ergo_expert_cache_plan_prefill_warm(w->cache, static_cast<uint16_t>(layer),
                                             e_scores, DS41_ROUTED_EXPERTS_PER_LAYER,
                                             protect_mask, admit_slot, error, error_size)) {
        return false;
    }

    /* Pass 1: launch ALL hit experts immediately! */
    if (!launch_wmma_expert_list(w, hit_items, error, error_size)) {
        ergo_expert_cache_abort(w->cache);
        return false;
    }

    /* Pass 2: LBA-sort miss experts and pipeline io_uring + MZG2 batch decode + WMMA! */
    if (!miss_eids.empty()) {
        std::vector<MissJob> misses;
        misses.reserve(miss_eids.size());
        uint32_t scr_cursor = 0u;
        for (uint16_t e : miss_eids) {
            MissJob mj{};
            mj.expert_id = e;
            mj.rank_or_idx = e;
            mj.dst_slot = (admit_slot[e] != ERGO_EXPERT_CACHE_NO_SLOT)
                ? admit_slot[e]
                : (w->total_cache_slots + (scr_cursor++ % kScratchExpertSlots));
            if (w->mzg2 && !w->force_raw_gguf && ds41_mzg2_store_span(w->mzg2, layer, e, &mj.mzg2_span)) {
                mj.use_mzg2 = true;
                mj.lba_key = mj.mzg2_span.offset;
                if (stats) stats->mzg2_misses++;
            } else {
                mj.use_mzg2 = false;
                if (!ds41_resolve_expert_spans(&w->static_gguf, layer, e, &mj.raw_spans, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                mj.lba_key = mj.raw_spans.gate_offset;
                if (stats) stats->raw_misses++;
            }
            misses.push_back(mj);
        }
        std::sort(misses.begin(), misses.end(), [](const MissJob &a, const MissJob &b) {
            return a.lba_key < b.lba_key;
        });

        /* Process misses in pipelined waves of up to kStagingSlots (16) so scratch slots & staging never alias! */
        const size_t n_miss = misses.size();
        size_t next_sub = 0u;
        size_t done_cnt = 0u;
        struct InFlight {
            bool     active = false;
            size_t   miss_i = 0u;
            uint32_t rem_parts = 0u;
        };
        InFlight inflight[kStagingSlots];
        uint32_t inflight_cnt = 0u;
        std::vector<uint32_t> ready_slots;
        ready_slots.reserve(kStagingSlots);

        /* Handle MZG2 misses via io_uring sliding window; raw misses synchronously if any. */
        while (done_cnt < n_miss) {
            /* Submit new MZG2 reads into free staging slots (stop early if next is raw or scratch collision). */
            while (next_sub < n_miss && inflight_cnt < kStagingSlots && misses[next_sub].use_mzg2) {
                /* Avoid two active non-admitted misses targeting the same scratch slot in the same wave. */
                bool slot_busy = false;
                if (misses[next_sub].dst_slot >= w->total_cache_slots) {
                    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
                        if (inflight[s].active && misses[inflight[s].miss_i].dst_slot == misses[next_sub].dst_slot) {
                            slot_busy = true;
                            break;
                        }
                    }
                }
                if (slot_busy) break;

                uint32_t st = kStagingSlots;
                for (uint32_t s = 0u; s < kStagingSlots; ++s) {
                    if (!inflight[s].active) { st = s; break; }
                }
                if (st == kStagingSlots) break;

                const MissJob &mj = misses[next_sub];
                if (!submit_miss_io(w, st, mj, st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                inflight[st].active = true;
                inflight[st].miss_i = next_sub;
                inflight[st].rem_parts = (mj.mzg2_span.mirror_fd >= 0 && mj.mzg2_span.split_bytes > 0u &&
                                          mj.mzg2_span.split_bytes < mj.mzg2_span.bytes) ? 2u : 1u;
                inflight_cnt++;
                next_sub++;
            }

            if (inflight_cnt > 0u) {
                k3_io_completion cqe[32];
                uint16_t got = 0u;
                const double t0 = now_ms();
                if (!k3_io_uring_wait(w->ring, cqe, 32u, &got, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                if (stats) stats->io_wait_ms += (now_ms() - t0);

                ready_slots.clear();
                for (uint16_t ci = 0u; ci < got; ++ci) {
                    const uint32_t part = static_cast<uint32_t>(cqe[ci].user_data & 1u);
                    const uint32_t st = static_cast<uint32_t>(cqe[ci].user_data >> 1);
                    const MissJob &mj = misses[inflight[st].miss_i];
                    const uint32_t exp = mzg2_part_expected_bytes(mj.mzg2_span, part);
                    if (cqe[ci].result < 0 || static_cast<uint32_t>(cqe[ci].result) != exp) {
                        drain_outstanding_ring_io(w);
                        ergo_expert_cache_abort(w->cache);
                        set_err(error, error_size,
                                "short/failed prefill io_uring read at L%u E%u part=%u (got=%d expected=%u)",
                                layer, mj.expert_id, part, cqe[ci].result, exp);
                        return false;
                    }
                    record_io_bytes(w, stats, layer, static_cast<uint64_t>(cqe[ci].result), false);
                    if (--inflight[st].rem_parts == 0u) {
                        ready_slots.push_back(st);
                    }
                }
                if (!ready_slots.empty()) {
                    ds41_mzg2_batch_item bitems[DS41_MZG2_MAX_BATCH];
                    std::vector<ds41_wmma_moe_item> witems;
                    witems.reserve(ready_slots.size());
                    for (uint32_t bi = 0u; bi < ready_slots.size(); ++bi) {
                        const uint32_t st = ready_slots[bi];
                        const MissJob &mj = misses[inflight[st].miss_i];
                        if (mj.dst_slot >= w->total_cache_slots) {
                            const uint32_t scr = mj.dst_slot - w->total_cache_slots;
                            if (w->scratch_ev_armed[scr]) {
                                if (hipStreamWaitEvent(w->decode_stream, w->scratch_ev[scr], 0) != hipSuccess) {
                                    ergo_expert_cache_abort(w->cache);
                                    set_err(error, error_size, "hipStreamWaitEvent scratch_ev failed");
                                    return false;
                                }
                                w->scratch_ev_armed[scr] = false;
                            }
                        }
                        const size_t err_idx = static_cast<size_t>(layer) * DS41_ROUTED_EXPERTS_PER_LAYER + mj.expert_id;
                        w->mzg2_err_h[err_idx] = 0u;
                        w->mzg2_dirty_err.push_back(err_idx);
                        bitems[bi] = {
                            layer, mj.expert_id,
                            w->stage_host[st], w->stage_dev[st], mj.mzg2_span.bytes,
                            w->expert_pool + static_cast<size_t>(mj.dst_slot) * DS41_EXPERT_TOTAL_BYTES,
                            w->mzg2_err_d + err_idx
                        };
                        witems.push_back({ mj.dst_slot, e_count[mj.expert_id], e_off[mj.expert_id], e_off[mj.expert_id] });
                    }
                    /* Run MZG2 GPU decode on decode_stream so it overlaps Pass 1 hit WMMAs without stalling io_uring! */
                    if (!ds41_mzg2_store_launch_batch(w->mzg2, bitems, static_cast<uint32_t>(ready_slots.size()),
                                                      w->decode_stream, error, error_size)) {
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                    for (uint32_t st : ready_slots) {
                        if (hipEventRecord(w->stage_ev[st], w->decode_stream) != hipSuccess) {
                            ergo_expert_cache_abort(w->cache);
                            set_err(error, error_size, "hipEventRecord prefill stage_ev failed");
                            return false;
                        }
                        w->stage_ev_armed[st] = true;
                        inflight[st].active = false;
                        inflight_cnt--;
                        done_cnt++;
                    }
                    if (hipStreamWaitEvent(w->expert_stream, w->stage_ev[ready_slots.back()], 0) != hipSuccess) {
                        ergo_expert_cache_abort(w->cache);
                        set_err(error, error_size, "hipStreamWaitEvent prefill decode->expert failed");
                        return false;
                    }
                    if (!launch_wmma_expert_list(w, witems, error, error_size)) {
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                    for (const auto &wi : witems) {
                        if (wi.slot >= w->total_cache_slots) {
                            const uint32_t scr = wi.slot - w->total_cache_slots;
                            if (hipEventRecord(w->scratch_ev[scr], w->expert_stream) != hipSuccess) {
                                ergo_expert_cache_abort(w->cache);
                                set_err(error, error_size, "hipEventRecord scratch_ev failed");
                                return false;
                            }
                            w->scratch_ev_armed[scr] = true;
                        }
                    }
                }
            } else if (next_sub < n_miss && !misses[next_sub].use_mzg2) {
                const MissJob &mj = misses[next_sub++];
                const uint32_t st = 0u;
                const double t0 = now_ms();
                if (!submit_miss_io(w, st, mj, 0u, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                if (stats) stats->io_wait_ms += (now_ms() - t0);
                if (!launch_decode_miss_unpack(w, layer, mj, st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                std::vector<ds41_wmma_moe_item> one = {
                    { mj.dst_slot, e_count[mj.expert_id], e_off[mj.expert_id], e_off[mj.expert_id] }
                };
                if (!launch_wmma_expert_list(w, one, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                done_cnt++;
            }
        }
    }

    return ergo_expert_cache_commit(w->cache, error, error_size);
}

static bool run_moe_verify_layer(ds41_worker     *w,
                                 uint32_t         layer,
                                 uint32_t         T,
                                 ds41_step_stats *stats,
                                 char            *error,
                                 size_t           error_size)
{
    uint32_t e_count[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    for (uint32_t t = 0u; t < T; ++t) {
        const uint16_t *ids = w->top6_ids_h + (size_t)t * DS41_EXPERTS_PER_TOKEN;
        for (uint32_t k = 0u; k < DS41_EXPERTS_PER_TOKEN; ++k) {
            e_count[ids[k]]++;
        }
    }

    uint16_t uniq_eids[DS41_MAX_VERIFY_TOKENS * DS41_EXPERTS_PER_TOKEN];
    uint32_t e_off[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint32_t e_cur[DS41_ROUTED_EXPERTS_PER_LAYER]{};
    uint32_t off = 0u;
    uint32_t n_uniq = 0u;
    for (uint32_t e = 0u; e < DS41_ROUTED_EXPERTS_PER_LAYER; ++e) {
        if (e_count[e] == 0u) continue;
        e_off[e] = off;
        e_cur[e] = off;
        off += e_count[e];
        uniq_eids[n_uniq++] = static_cast<uint16_t>(e);
    }
    if (stats) stats->unique_experts += n_uniq;

    for (uint32_t t = 0u; t < T; ++t) {
        const uint16_t *ids = w->top6_ids_h + (size_t)t * DS41_EXPERTS_PER_TOKEN;
        const float    *wts = w->top6_w_h   + (size_t)t * DS41_EXPERTS_PER_TOKEN;
        for (uint32_t k = 0u; k < DS41_EXPERTS_PER_TOKEN; ++k) {
            const uint16_t e = ids[k];
            const uint32_t pos = e_cur[e]++;
            w->tok_idx_h[pos]  = t;
            w->dst_slot_h[pos] = t * DS41_EXPERTS_PER_TOKEN + k;
            w->wt_h[pos]       = wts[k];
        }
    }

    ergo_expert_cache_access acc[DS41_MAX_VERIFY_TOKENS * DS41_EXPERTS_PER_TOKEN];
    if (!ergo_expert_cache_plan(w->cache, static_cast<uint16_t>(layer),
                                uniq_eids, static_cast<uint16_t>(n_uniq), acc, error, error_size)) {
        return false;
    }

    std::vector<ds41_wmma_moe_item> hit_items;
    hit_items.reserve(n_uniq);
    std::vector<MissJob> misses;
    misses.reserve(n_uniq);
    uint32_t scr_cursor = 0u;

    for (uint32_t ui = 0u; ui < n_uniq; ++ui) {
        const uint16_t e = uniq_eids[ui];
        if (acc[ui].hit) {
            if (stats) stats->cache_hits++;
            hit_items.push_back({ acc[ui].source_slot, e_count[e], e_off[e], e_off[e] });
        } else {
            if (stats) stats->cache_misses++;
            MissJob mj{};
            mj.expert_id = e;
            mj.rank_or_idx = e;
            mj.dst_slot = acc[ui].admit
                ? acc[ui].destination_slot
                : (w->total_cache_slots + (scr_cursor++ % kScratchExpertSlots));
            if (w->mzg2 && !w->force_raw_gguf && ds41_mzg2_store_span(w->mzg2, layer, e, &mj.mzg2_span)) {
                mj.use_mzg2 = true;
                mj.lba_key = mj.mzg2_span.offset;
                if (stats) stats->mzg2_misses++;
            } else {
                mj.use_mzg2 = false;
                if (!ds41_resolve_expert_spans(&w->static_gguf, layer, e, &mj.raw_spans, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                mj.lba_key = mj.raw_spans.gate_offset;
                if (stats) stats->raw_misses++;
            }
            misses.push_back(mj);
        }
    }

    /* 1. Immediately enqueue ALL hit experts in bit-exact F32 verify kernels! */
    if (!hit_items.empty()) {
        if (!ds41_rocm_mxfp4_verify_f32_batch(w->dec_inter_buf, w->moe_slots, w->expert_pool,
                                              w->cur_f32, w->tok_idx_d, w->dst_slot_d, w->wt_d,
                                              hit_items.data(), static_cast<uint32_t>(hit_items.size()),
                                              DS41_SWIGLU_CLAMP, w->expert_stream)) {
            ergo_expert_cache_abort(w->cache);
            set_err(error, error_size, "verify hit F32 batch launch failed at L%u", layer);
            return false;
        }
    }

    /* 2. Consume R-Lens prefetched misses + pipeline remaining misses via io_uring + MZG2 + F32 verify! */
    if (!misses.empty()) {
        if (!poll_pf_ring(w, error, error_size, stats)) {
            ergo_expert_cache_abort(w->cache);
            return false;
        }

        struct ReadyVerify {
            uint32_t st;
            size_t   miss_i;
        };
        auto flush_verify_ready = [&](const std::vector<ReadyVerify> &rv) -> bool {
            for (size_t base = 0u; base < rv.size(); base += DS41_MZG2_MAX_BATCH) {
                const uint32_t cnt = static_cast<uint32_t>(
                    (rv.size() - base > DS41_MZG2_MAX_BATCH) ? DS41_MZG2_MAX_BATCH : (rv.size() - base));
                ds41_mzg2_batch_item bitems[DS41_MZG2_MAX_BATCH];
                ds41_wmma_moe_item   vitems[DS41_MZG2_MAX_BATCH];
                for (uint32_t bi = 0u; bi < cnt; ++bi) {
                    const uint32_t st = rv[base + bi].st;
                    const MissJob &mj = misses[rv[base + bi].miss_i];
                    if (mj.dst_slot >= w->total_cache_slots) {
                        const uint32_t scr = mj.dst_slot - w->total_cache_slots;
                        if (w->scratch_ev_armed[scr]) {
                            if (hipStreamWaitEvent(w->decode_stream, w->scratch_ev[scr], 0) != hipSuccess) {
                                set_err(error, error_size, "hipStreamWaitEvent verify scratch_ev failed");
                                return false;
                            }
                            w->scratch_ev_armed[scr] = false;
                        }
                    }
                    const size_t err_idx = static_cast<size_t>(layer) * DS41_ROUTED_EXPERTS_PER_LAYER + mj.expert_id;
                    w->mzg2_err_h[err_idx] = 0u;
                    w->mzg2_dirty_err.push_back(err_idx);
                    bitems[bi] = {
                        layer, mj.expert_id,
                        w->stage_host[st], w->stage_dev[st], mj.mzg2_span.bytes,
                        w->expert_pool + static_cast<size_t>(mj.dst_slot) * DS41_EXPERT_TOTAL_BYTES,
                        w->mzg2_err_d + err_idx
                    };
                    vitems[bi] = { mj.dst_slot, e_count[mj.expert_id], e_off[mj.expert_id], e_off[mj.expert_id] };
                }
                if (!ds41_mzg2_store_launch_batch(w->mzg2, bitems, cnt, w->decode_stream, error, error_size)) {
                    return false;
                }
                for (uint32_t bi = 0u; bi < cnt; ++bi) {
                    const uint32_t st = rv[base + bi].st;
                    if (hipEventRecord(w->stage_ev[st], w->decode_stream) != hipSuccess) {
                        set_err(error, error_size, "hipEventRecord verify stage_ev failed");
                        return false;
                    }
                    w->stage_ev_armed[st] = true;
                }
                if (hipStreamWaitEvent(w->expert_stream, w->stage_ev[rv[base + cnt - 1u].st], 0) != hipSuccess) {
                    set_err(error, error_size, "hipStreamWaitEvent verify decode->expert failed");
                    return false;
                }
                if (!ds41_rocm_mxfp4_verify_f32_batch(w->dec_inter_buf, w->moe_slots, w->expert_pool,
                                                      w->cur_f32, w->tok_idx_d, w->dst_slot_d, w->wt_d,
                                                      vitems, cnt, DS41_SWIGLU_CLAMP, w->expert_stream)) {
                    set_err(error, error_size, "verify miss F32 batch launch failed at L%u", layer);
                    return false;
                }
                for (uint32_t bi = 0u; bi < cnt; ++bi) {
                    if (vitems[bi].slot >= w->total_cache_slots) {
                        const uint32_t scr = vitems[bi].slot - w->total_cache_slots;
                        if (hipEventRecord(w->scratch_ev[scr], w->expert_stream) != hipSuccess) {
                            set_err(error, error_size, "hipEventRecord verify scratch_ev failed");
                            return false;
                        }
                        w->scratch_ev_armed[scr] = true;
                    }
                }
            }
            return true;
        };

        std::sort(misses.begin(), misses.end(), [](const MissJob &a, const MissJob &b) {
            return a.lba_key < b.lba_key;
        });

        std::vector<ReadyVerify> pf_ready;
        std::vector<size_t>      dem_list;
        pf_ready.reserve(kPfStagingSlots);
        dem_list.reserve(misses.size());
        int32_t pf_to_miss[kPfStagingSlots];
        for (uint32_t p = 0u; p < kPfStagingSlots; ++p) pf_to_miss[p] = -1;
        uint32_t pf_inflight_cnt = 0u;

        for (size_t mi = 0u; mi < misses.size(); ++mi) {
            const MissJob &mj = misses[mi];
            uint32_t hit_p = kPfStagingSlots;
            if (mj.use_mzg2 && w->n_staging_alloc > kStagingSlots) {
                for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
                    if ((w->pf[p].ready || w->pf[p].in_flight) && !w->pf[p].discard &&
                        w->pf[p].layer == layer && w->pf[p].expert_id == mj.expert_id) {
                        hit_p = p;
                        break;
                    }
                }
            }
            if (hit_p < kPfStagingSlots) {
                if (stats) stats->rlens_hits++;
                if (w->pf[hit_p].ready) {
                    w->pf[hit_p].ready = false;
                    if (stats) stats->rlens_ready_hits++;
                    pf_ready.push_back({ kStagingSlots + hit_p, mi });
                } else {
                    pf_to_miss[hit_p] = static_cast<int32_t>(mi);
                    pf_inflight_cnt++;
                }
            } else {
                dem_list.push_back(mi);
            }
        }

        if (w->n_staging_alloc > kStagingSlots) {
            for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
                if (w->pf[p].layer == layer && pf_to_miss[p] < 0) {
                    if (w->pf[p].ready) w->pf[p].ready = false;
                    if (w->pf[p].in_flight) w->pf[p].discard = true;
                }
            }
        }

        if (!pf_ready.empty()) {
            if (!flush_verify_ready(pf_ready)) {
                ergo_expert_cache_abort(w->cache);
                return false;
            }
        }

        size_t next_sub = 0u;
        size_t done_cnt = 0u;
        const size_t need_done = dem_list.size() + pf_inflight_cnt;
        struct InFlight {
            bool     active = false;
            size_t   miss_i = 0u;
            uint32_t rem_parts = 0u;
        };
        InFlight inflight[kStagingSlots];
        uint32_t inflight_cnt = 0u;
        std::vector<ReadyVerify> ready_batch;
        ready_batch.reserve(kTotalStagingSlots);

        while (done_cnt < need_done) {
            while (next_sub < dem_list.size() && inflight_cnt < kStagingSlots && misses[dem_list[next_sub]].use_mzg2) {
                const size_t cur_mi = dem_list[next_sub];
                bool slot_busy = false;
                if (misses[cur_mi].dst_slot >= w->total_cache_slots) {
                    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
                        if (inflight[s].active && misses[inflight[s].miss_i].dst_slot == misses[cur_mi].dst_slot) {
                            slot_busy = true;
                            break;
                        }
                    }
                    for (uint32_t p = 0u; !slot_busy && p < kPfStagingSlots; ++p) {
                        if (pf_to_miss[p] >= 0 && misses[pf_to_miss[p]].dst_slot == misses[cur_mi].dst_slot) {
                            slot_busy = true;
                            break;
                        }
                    }
                }
                if (slot_busy) break;

                uint32_t st = kStagingSlots;
                for (uint32_t s = 0u; s < kStagingSlots; ++s) {
                    if (!inflight[s].active) { st = s; break; }
                }
                if (st == kStagingSlots) break;

                const MissJob &mj = misses[cur_mi];
                if (!submit_miss_io(w, st, mj, st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                inflight[st].active = true;
                inflight[st].miss_i = cur_mi;
                inflight[st].rem_parts = (mj.mzg2_span.mirror_fd >= 0 && mj.mzg2_span.split_bytes > 0u &&
                                          mj.mzg2_span.split_bytes < mj.mzg2_span.bytes) ? 2u : 1u;
                inflight_cnt++;
                next_sub++;
            }

            if (inflight_cnt > 0u || pf_inflight_cnt > 0u) {
                k3_io_completion cqe[32];
                uint16_t got = 0u;
                const double t0 = now_ms();
                if (!k3_io_uring_wait(w->ring, cqe, 32u, &got, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                if (stats) stats->io_wait_ms += (now_ms() - t0);

                ready_batch.clear();
                for (uint16_t ci = 0u; ci < got; ++ci) {
                    const uint32_t part = static_cast<uint32_t>(cqe[ci].user_data & 1u);
                    if ((cqe[ci].user_data & kPfUserTagBit) != 0u) {
                        const uint32_t p = static_cast<uint32_t>((cqe[ci].user_data & ~kPfUserTagBit) >> 1);
                        if (p < kPfStagingSlots && w->pf[p].in_flight) {
                            const uint32_t exp = mzg2_part_expected_bytes(w->pf[p].span, part);
                            if (cqe[ci].result < 0 || static_cast<uint32_t>(cqe[ci].result) != exp) {
                                w->pf[p].io_failed = true;
                            } else {
                                record_io_bytes(w, stats, w->pf[p].layer, static_cast<uint64_t>(cqe[ci].result), true);
                            }
                            if (--w->pf[p].rem_parts == 0u) {
                                w->pf[p].in_flight = false;
                                const bool io_bad = w->pf[p].io_failed;
                                const bool disc = w->pf[p].discard;
                                w->pf[p].discard = false;
                                w->pf[p].io_failed = false;
                                if (disc) {
                                    w->pf[p].ready = false;
                                } else if (io_bad) {
                                    w->pf[p].ready = false;
                                    if (pf_to_miss[p] >= 0) {
                                        /* Incomplete/failed prefetch: discard and retry miss on demand! */
                                        dem_list.push_back(static_cast<size_t>(pf_to_miss[p]));
                                        pf_to_miss[p] = -1;
                                        pf_inflight_cnt--;
                                    }
                                } else if (pf_to_miss[p] >= 0) {
                                    ready_batch.push_back({ kStagingSlots + p, static_cast<size_t>(pf_to_miss[p]) });
                                    pf_to_miss[p] = -1;
                                    pf_inflight_cnt--;
                                    done_cnt++;
                                } else {
                                    w->pf[p].ready = true;
                                }
                            }
                        }
                    } else {
                        const uint32_t st = static_cast<uint32_t>(cqe[ci].user_data >> 1);
                        const MissJob &mj = misses[inflight[st].miss_i];
                        const uint32_t exp = mzg2_part_expected_bytes(mj.mzg2_span, part);
                        if (cqe[ci].result < 0 || static_cast<uint32_t>(cqe[ci].result) != exp) {
                            drain_outstanding_ring_io(w);
                            ergo_expert_cache_abort(w->cache);
                            set_err(error, error_size,
                                    "short/failed verify io_uring read at L%u E%u part=%u (got=%d expected=%u)",
                                    layer, mj.expert_id, part, cqe[ci].result, exp);
                            return false;
                        }
                        record_io_bytes(w, stats, layer, static_cast<uint64_t>(cqe[ci].result), false);
                        if (--inflight[st].rem_parts == 0u) {
                            ready_batch.push_back({ st, inflight[st].miss_i });
                            inflight[st].active = false;
                            inflight_cnt--;
                            done_cnt++;
                        }
                    }
                }
                if (!ready_batch.empty()) {
                    if (!flush_verify_ready(ready_batch)) {
                        drain_outstanding_ring_io(w);
                        ergo_expert_cache_abort(w->cache);
                        return false;
                    }
                }
            } else if (next_sub < dem_list.size() && !misses[dem_list[next_sub]].use_mzg2) {
                const MissJob &mj = misses[dem_list[next_sub++]];
                const uint32_t st = 0u;
                const double t0 = now_ms();
                if (!submit_miss_io(w, st, mj, 0u, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                if (stats) stats->io_wait_ms += (now_ms() - t0);
                if (!launch_decode_miss_unpack(w, layer, mj, st, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
                const ds41_wmma_moe_item one = {
                    mj.dst_slot, e_count[mj.expert_id], e_off[mj.expert_id], e_off[mj.expert_id]
                };
                if (!ds41_rocm_mxfp4_verify_f32_batch(w->dec_inter_buf, w->moe_slots, w->expert_pool,
                                                      w->cur_f32, w->tok_idx_d, w->dst_slot_d, w->wt_d,
                                                      &one, 1u, DS41_SWIGLU_CLAMP, w->expert_stream)) {
                    ergo_expert_cache_abort(w->cache);
                    set_err(error, error_size, "verify raw miss F32 launch failed at L%u", layer);
                    return false;
                }
                done_cnt++;
            }
        }
    } else if (w->n_staging_alloc > kStagingSlots) {
        if (!poll_pf_ring(w, error, error_size, stats)) {
            ergo_expert_cache_abort(w->cache);
            return false;
        }
        for (uint32_t p = 0u; p < kPfStagingSlots; ++p) {
            if (w->pf[p].layer == layer) {
                if (w->pf[p].ready) w->pf[p].ready = false;
                if (w->pf[p].in_flight) w->pf[p].discard = true;
            }
        }
    }

    return ergo_expert_cache_commit(w->cache, error, error_size);
}

static bool step_chunk_internal(ds41_worker               *w,
                                const uint32_t            *token_ids,
                                const float               *image_embd_f32_opt,
                                uint32_t                   T,
                                uint32_t                   stop_after_raw_layer,
                                bool                       exact_verify,
                                bool                       compute_logits,
                                bool                       all_chunk_logits,
                                float                     *out_logits_f32_opt,
                                uint32_t                   feat_src_start,
                                uint32_t                   feat_dst_start,
                                uint32_t                   feat_n_tok,
                                ds41_step_stats           *stats,
                                char                      *error,
                                size_t                     error_size,
                                uint32_t                   eng_buf = 0u,
                                const EngramLookaheadDesc *next_engram_opt = nullptr)
{
    if (T == 0u || T > w->scratch_cap) {
        set_err(error, error_size, "invalid chunk size T=%u (cap=%u)", T, w->scratch_cap);
        return false;
    }
    if (w->seq_pos + T > w->max_context) {
        set_err(error, error_size, "context overflow: seq_pos=%u + T=%u > max_context=%u",
                w->seq_pos, T, w->max_context);
        return false;
    }

    ds41_step_stats local_st{};
    ds41_step_stats *st_use = stats ? stats : &local_st;
    const uint32_t misses_before = st_use->cache_misses;

    const double t_start = now_ms();
    const uint32_t pos0 = w->seq_pos;
    /* Advance monotone oldest-valid raw KV ring bound across ALL writes (including
     * speculative verify rows that are later rolled back). */
    if (pos0 + T > kRawRingCap) {
        const uint32_t oldest = (pos0 + T) - kRawRingCap;
        if (oldest > w->raw_ring_valid_from) w->raw_ring_valid_from = oldest;
    }
    const bool is_image_batch = (image_embd_f32_opt != nullptr);
    w->mzg2_dirty_err.clear();

    /* 1. Start or reuse background Engram Shard 2 prefetch for L1 & L14 (skipped on image spans!). */
    if (!is_image_batch) {
        uint32_t prev3[3]{};
        uint32_t prev3_len = 0u;
        fill_prev3_from_history(w, pos0, prev3, &prev3_len);
        if (!engram_prefetch_matches(w->engram_pf[eng_buf], token_ids, pos0, T, prev3, prev3_len)) {
            start_engram_prefetch(w, eng_buf, token_ids, pos0, T, prev3, prev3_len);
        }
    } else {
        join_and_invalidate_all_engram(w);
    }

    const bool truncated_layers = (stop_after_raw_layer < DS41_LAYER_COUNT);
    /* Prefill never uses R-Lens; adaptive R-Lens pauses on sustained hot-cache decode and resumes on misses. */
    const bool rlens_active_now = (w->rlens_mode == DS41_RLENS_SCREEN) || !w->rlens_adaptive || !w->rlens_paused;
    const bool rlens_step_ok = !is_image_batch && (T == 1u || exact_verify) && !truncated_layers &&
                               (w->rlens_mode != DS41_RLENS_OFF) && rlens_active_now;
    if (!rlens_step_ok && w->n_staging_alloc > kStagingSlots) {
        if (!drain_all_pf_io(w, error, error_size)) {
            join_and_invalidate_all_engram(w);
            return false;
        }
    }
    if (w->rlens_mode == DS41_RLENS_SCREEN) {
        w->rlens_screen.pending_valid = false;
    }
    const uint32_t rlens_k = (w->rlens_mode == DS41_RLENS_SCREEN) ? 10u : w->rlens_top_k;

    /* 2. Initialize 4-stream HC inpL + pre_mix=[1,0,0,0] from token IDs or image F32 embeddings. */
    int cur_buf = 0;
    if (is_image_batch) {
        if (hipMemcpyAsync(w->cur_f32, image_embd_f32_opt,
                           static_cast<size_t>(T) * DS41_HIDDEN_SIZE * sizeof(float),
                           hipMemcpyHostToDevice, w->stream) != hipSuccess ||
            !ds41_rocm_embed_init_hc_f32(w->inpL[cur_buf], w->pre_mix_cur, w->cur_f32,
                                         T, DS41_HIDDEN_SIZE, w->stream)) {
            set_err(error, error_size, "embed_init_hc_f32 failed for image span");
            return false;
        }
    } else {
        memcpy(w->tids_h, token_ids, T * sizeof(uint32_t));
        if (!ds41_rocm_embed_init_hc(w->inpL[cur_buf], w->pre_mix_cur, w->token_embd_bf16,
                                     w->tids_d, T, DS41_HIDDEN_SIZE, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "embed_init_hc failed");
            return false;
        }
    }

    /* Bounded prefill DLFU decay (advance epoch once per prefill chunk, capped at 64).
     * Exact verify uses ergo_expert_cache_plan() per layer, so skip prefill epoch advance! */
    if (T > 1u && !exact_verify) {
        ergo_expert_cache_advance_prefill_epoch(w->cache, (T > 64u) ? 64u : T);
    }

    uint32_t active_topk_k = 0u;
    uint32_t active_cand_keep = 0u;

    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        if (l > stop_after_raw_layer) break;
        const bool is_stop_layer = (l == stop_after_raw_layer);
        const LayerWeights &lw = w->layers[l];
        const uint32_t ratio = ds41_layer_compress_ratio(l);
        const bool is_yarn = (ratio > 0u);

        /* ---- Optional DSpark target feature capture (L37/38/39 layer inputs, hc_mean) ---- */
        if (w->capture_dspark_features && !truncated_layers && l >= 37u && l < 40u) {
            if (!exact_verify && !is_image_batch && w->dspark_hist_d != nullptr) {
                const uint32_t cap = ds41_worker::kDsparkHistCap;
                const uint32_t copy_n = (T <= cap) ? T : cap;
                const uint32_t src_off = T - copy_n;
                const uint32_t ring_pos = (pos0 + src_off) % cap;
                const uint32_t first = (copy_n <= cap - ring_pos) ? copy_n : (cap - ring_pos);
                if (!ds41_rocm_hc_mean_extract_f32(w->dspark_hist_d, w->inpL[cur_buf],
                                                   src_off, ring_pos, first,
                                                   l - 37u, DS41_HIDDEN_SIZE, w->stream)) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "hc_mean_extract hist(1) failed at L%u", l);
                    return false;
                }
                if (copy_n > first) {
                    if (!ds41_rocm_hc_mean_extract_f32(w->dspark_hist_d, w->inpL[cur_buf],
                                                       src_off + first, 0u, copy_n - first,
                                                       l - 37u, DS41_HIDDEN_SIZE, w->stream)) {
                        join_and_invalidate_all_engram(w);
                        set_err(error, error_size, "hc_mean_extract hist(2) failed at L%u", l);
                        return false;
                    }
                }
            }
            if (w->dspark_feat_d != nullptr && feat_n_tok > 0u) {
                if (!ds41_rocm_hc_mean_extract_f32(w->dspark_feat_d, w->inpL[cur_buf],
                                                   feat_src_start, feat_dst_start, feat_n_tok,
                                                   l - 37u, DS41_HIDDEN_SIZE, w->stream)) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "hc_mean_extract failed at L%u", l);
                    return false;
                }
            }
        }

        /* ---- Optional Engram before block (layers 1 & 14; skipped on image spans!) ---- */
        const int32_t eg = ds41_layer_engram_index(l);
        if (eg >= 0 && !w->disable_engram && !is_image_batch) {
            if (!wait_engram_prefetch(w, eng_buf, static_cast<uint32_t>(eg),
                                      &st_use->engram_wait_ms, error, error_size)) {
                join_and_invalidate_all_engram(w);
                return false;
            }
            const uint64_t n_blocks = static_cast<uint64_t>(T) * DS41_ENGRAM_COLS_PER_LAYER * (DS41_ENGRAM_KEY_LEN / 32u);
            if (!ds41_rocm_dequant_q8_0_f32(w->engram_emb_f32, w->engram_q8_d[eng_buf][eg], n_blocks, w->stream) ||
                !ds41_rocm_q8_0_matmul_f32(w->engram_kv_f32, lw.engram_wkv, w->engram_emb_f32,
                                           T, DS41_ENGRAM_WKV_OUT_DIM, DS41_ENGRAM_FLAT_DIM, w->stream) ||
                !ds41_rocm_engram_gate_add_inplace(w->inpL[cur_buf], w->engram_kv_f32,
                                                   lw.engram_k, lw.engram_q, T, DS41_HIDDEN_SIZE,
                                                   DS41_RMS_NORM_EPS, w->stream)) {
                join_and_invalidate_all_engram(w);
                set_err(error, error_size, "Engram GPU op failed at L%u", l);
                return false;
            }
            /* Launch 1-chunk Engram lookahead for next chunk right after L14 consumes this chunk's Engram! */
            if (eg == 1 && next_engram_opt != nullptr && next_engram_opt->token_ids != nullptr && next_engram_opt->T > 0u) {
                start_engram_prefetch(w, 1u - eng_buf, next_engram_opt->token_ids, next_engram_opt->pos0,
                                      next_engram_opt->T, next_engram_opt->prev3, next_engram_opt->prev3_len);
            }
        }

        /* ---- Attention HC Mix (produces attn_pre for THIS layer's FFN) + Collapse with incoming pre_mix_cur ---- */
        if (!is_stop_layer) {
            if (!ds41_rocm_hc_mix(w->attn_pre, w->hc_post_w, w->hc_comb, w->hc_norm, w->hc_mixes,
                                  w->inpL[cur_buf], lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                  T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, DS41_HC_EPS, DS41_HC_SINKHORN_ITERS, w->stream)) {
                join_and_invalidate_all_engram(w);
                set_err(error, error_size, "attn HC mix failed at L%u", l);
                return false;
            }
        }

        /* ---- Optional Same-Layer Pre-Attention R-Lens (Delta=0.5, strictly read-only!) ---- */
        const bool do_rlens_same = !is_stop_layer && rlens_step_ok &&
            (w->rlens_mode == DS41_RLENS_SCREEN ||
             (l >= w->rlens_min_layer && w->mzg2 && !w->force_raw_gguf));
        if (do_rlens_same) {
            if (!ds41_rocm_hc_rlens_pre_rmsnorm_f32(w->rlens_cur, w->inpL[cur_buf], w->attn_pre, w->hc_comb,
                                                    lw.ffn_norm, T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, w->stream) ||
                !ds41_rocm_bf16_matmul_f32(w->rlens_logits, lw.ffn_gate_inp, w->rlens_cur,
                                           T, DS41_ROUTED_EXPERTS_PER_LAYER, DS41_HIDDEN_SIZE, true, w->stream) ||
                !ds41_rocm_router_sqrtsoftplus_topk(w->rlens_ids_d, nullptr, w->rlens_logits, lw.exp_probs_b,
                                                    T, DS41_ROUTED_EXPERTS_PER_LAYER, rlens_k,
                                                    DS41_EXPERT_WEIGHTS_SCALE, w->stream) ||
                hipEventRecord(w->rlens_ready_ev, w->stream) != hipSuccess) {
                join_and_invalidate_all_engram(w);
                set_err(error, error_size, "rlens Delta=0.5 launch failed at L%u", l);
                return false;
            }
        }

        if (!ds41_rocm_hc_pre(w->cur_f32, w->inpL[cur_buf], w->pre_mix_cur, T, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->cur_f32, w->cur_f32, lw.attn_norm, T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "attn HC/norm failed at L%u", l);
            return false;
        }

        /* ---- Raw SWA KV projection + norm + RoPE + ring write (all layers, including L20 under tail_skip) ---- */
        if (!ds41_rocm_q8_0_matmul_f32(w->kv_f32, lw.wkv, w->cur_f32, T, DS41_ATTN_HEAD_DIM, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->kv_f32, w->kv_f32, lw.attn_kv_norm, T, DS41_ATTN_HEAD_DIM, DS41_RMS_NORM_EPS, w->stream) ||
            !ds41_rocm_rope_norm_inplace(w->kv_f32, nullptr, static_cast<int32_t>(pos0), T, 1u,
                                         DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM,
                                         true, is_yarn, w->stream) ||
            !ds41_rocm_write_raw_kv_f16(w->raw_kv_ring[l], w->kv_f32, pos0, T, kRawRingCap, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "raw KV write failed at L%u", l);
            return false;
        }

        /* ---- KV Compressor + Indexer Key Write (layers 2, 8, 14, 20) ---- */
        if (ds41_layer_is_kv_source(l)) {
            const int32_t kv_slot = ds41_layer_kv_source_slot(l);
            if (!ds41_rocm_bf16_matmul_f32(w->state_kv, lw.attn_comp_wkv, w->cur_f32,
                                           T, DS41_ATTN_HEAD_DIM, DS41_HIDDEN_SIZE, false, w->stream)) {
                join_and_invalidate_all_engram(w);
                set_err(error, error_size, "comp_wkv failed at L%u", l);
                return false;
            }
            if (ratio == 2u) {
                if (!ds41_rocm_bf16_matmul_f32(w->state_score, lw.attn_comp_wgate, w->cur_f32,
                                               T, DS41_ATTN_HEAD_DIM, DS41_HIDDEN_SIZE, false, w->stream)) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "comp_wgate failed at L%u", l);
                    return false;
                }
                if (exact_verify) {
                    const size_t one_row_b = DS41_ATTN_HEAD_DIM * sizeof(float);
                    const size_t t_rows_b  = (size_t)T * one_row_b;
                    if (hipMemcpyAsync(w->pre_verify_carry_kv[kv_slot], w->carry_kv[kv_slot],
                                       one_row_b, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
                        hipMemcpyAsync(w->pre_verify_carry_score[kv_slot], w->carry_score[kv_slot],
                                       one_row_b, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
                        hipMemcpyAsync(w->verify_state_kv[kv_slot], w->state_kv,
                                       t_rows_b, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
                        hipMemcpyAsync(w->verify_state_score[kv_slot], w->state_score,
                                       t_rows_b, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
                        join_and_invalidate_all_engram(w);
                        set_err(error, error_size, "verify carry snapshot failed at L%u", l);
                        return false;
                    }
                }
                if (!ds41_rocm_compress_ratio2(w->comp_kv[kv_slot], w->latent_pre, w->emit_pos_d,
                                               w->carry_kv[kv_slot], w->carry_score[kv_slot],
                                               w->state_kv, w->state_score, lw.attn_comp_norm,
                                               pos0, T, DS41_RMS_NORM_EPS, w->compact_kv, w->stream)) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "compress_ratio2 failed at L%u", l);
                    return false;
                }
                const uint32_t n_emit = ((pos0 + T) >> 1) - (pos0 >> 1);
                if (n_emit > 0u) {
                    if (!ds41_rocm_bf16_matmul_f32(w->idx_k_raw, lw.indexer_attn_k, w->latent_pre,
                                                   n_emit, DS41_INDEX_HEAD_DIM, DS41_ATTN_HEAD_DIM, false, w->stream) ||
                        !ds41_rocm_write_idx_k(w->idx_k[kv_slot], w->idx_k_raw, lw.indexer_k_norm,
                                               w->emit_pos_d, 0, pos0 >> 1, n_emit,
                                               DS41_RMS_NORM_EPS, w->compact_kv, w->stream)) {
                        join_and_invalidate_all_engram(w);
                        set_err(error, error_size, "write_idx_k ratio2 failed at L%u", l);
                        return false;
                    }
                }
            } else {
                if (!ds41_rocm_compress_ratio1(w->comp_kv[kv_slot], w->latent_pre, w->state_kv, lw.attn_comp_norm,
                                               pos0, T, DS41_RMS_NORM_EPS, w->compact_kv, w->stream) ||
                    !ds41_rocm_bf16_matmul_f32(w->idx_k_raw, lw.indexer_attn_k, w->latent_pre,
                                               T, DS41_INDEX_HEAD_DIM, DS41_ATTN_HEAD_DIM, false, w->stream) ||
                    !ds41_rocm_write_idx_k(w->idx_k[kv_slot], w->idx_k_raw, lw.indexer_k_norm,
                                           nullptr, static_cast<int32_t>(pos0), pos0, T,
                                           DS41_RMS_NORM_EPS, w->compact_kv, w->stream)) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "compress_ratio1/idx_k failed at L%u", l);
                    return false;
                }
            }
        }

        /* YOCO prefix-skip (L20) or tail-staircase early-stop (L21..39) exit right after raw_kv (+ L20 comp_kv/idx_k) writes! */
        if (is_stop_layer) {
            break;
        }

        /* ---- Query projection + norm + RoPE ---- */
        if (!ds41_rocm_q8_0_matmul_f32(w->qr_f32, lw.wq_a, w->cur_f32, T, DS41_ATTN_Q_LORA_RANK, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->qr_f32, w->qr_f32, lw.attn_q_a_norm, T, DS41_ATTN_Q_LORA_RANK, DS41_RMS_NORM_EPS, w->stream) ||
            !ds41_rocm_q8_0_matmul_f32(w->q_f32, lw.wq_b, w->qr_f32, T, DS41_ATTN_Q_DIM, DS41_ATTN_Q_LORA_RANK, w->stream) ||
            !ds41_rocm_rope_norm_inplace(w->q_f32, nullptr, static_cast<int32_t>(pos0), T, DS41_ATTN_Q_HEADS,
                                         DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM,
                                         true, is_yarn, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "Q proj/RoPE failed at L%u", l);
            return false;
        }

        /* ---- Two-Level Hierarchical Lightning Indexer (layers 2, 8, 14, 20, 24, 28, 32, 36) ---- */
        const int32_t kv_src_layer = ds41_layer_kv_source(l);
        const int32_t kv_slot = (kv_src_layer >= 0) ? ds41_layer_kv_source_slot(static_cast<uint32_t>(kv_src_layer)) : -1;
        if (ds41_layer_is_index_source(l)) {
            const uint32_t n_comp = (pos0 + T) / ratio;
            if (n_comp == 0u) {
                active_topk_k = 0u;
                if (l == DS41_CANDIDATE_LAYER) active_cand_keep = 0u;
            } else {
                const uint32_t k_sel_now = (n_comp < DS41_INDEX_TOP_K) ? n_comp : DS41_INDEX_TOP_K;
                const uint32_t n_blk = (n_comp + DS41_CANDIDATE_BLOCK_SIZE - 1u) / DS41_CANDIDATE_BLOCK_SIZE;
                if (!ds41_rocm_q8_0_matmul_f32(w->idx_q, lw.indexer_q_b, w->qr_f32,
                                               T, DS41_INDEX_Q_DIM, DS41_ATTN_Q_LORA_RANK, w->stream) ||
                    !ds41_rocm_rope_norm_inplace(w->idx_q, nullptr, static_cast<int32_t>(pos0), T, DS41_INDEX_HEADS,
                                                 DS41_INDEX_HEAD_DIM, 64u, DS41_ATTN_ROPE_DIM, true, true, w->stream) ||
                    !ds41_rocm_bf16_matmul_f32(w->idx_w, lw.indexer_proj, w->cur_f32,
                                               T, DS41_INDEX_HEADS, DS41_HIDDEN_SIZE, true, w->stream)) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "indexer Q/W failed at L%u", l);
                    return false;
                }

                if (l > DS41_CANDIDATE_LAYER && active_cand_keep > 0u && n_blk > DS41_CANDIDATE_TOP_K_BLOCKS) {
                    const uint32_t n_cand = active_cand_keep * DS41_CANDIDATE_BLOCK_SIZE;
                    uint32_t row_step = static_cast<uint32_t>(kIdxScoreCapFloats / n_cand);
                    if (row_step == 0u) row_step = 1u;
                    for (uint32_t t0 = 0u; t0 < T; t0 += row_step) {
                        const uint32_t tn = (T - t0 < row_step) ? (T - t0) : row_step;
                        if (!ds41_rocm_indexer_cand_topk(w->topk_idx + (size_t)t0 * k_sel_now,
                                                         w->idx_scores, w->cand_local_idx,
                                                         w->idx_q + (size_t)t0 * DS41_INDEX_Q_DIM,
                                                         w->idx_k[kv_slot],
                                                         w->idx_w + (size_t)t0 * DS41_INDEX_HEADS,
                                                         w->cand_blocks + (size_t)t0 * active_cand_keep,
                                                         pos0 + t0, tn, n_comp, active_cand_keep, k_sel_now,
                                                         w->compact_kv, w->stream)) {
                            join_and_invalidate_all_engram(w);
                            set_err(error, error_size, "indexer_cand_topk failed at L%u", l);
                            return false;
                        }
                    }
                } else {
                    /* Dense indexer scoring, row-chunked to keep idx_scores <= 64 MiB. */
                    const size_t per_row_need = (l == DS41_CANDIDATE_LAYER) ? ((size_t)n_comp + n_blk) : (size_t)n_comp;
                    uint32_t row_step = static_cast<uint32_t>(kIdxScoreCapFloats / per_row_need);
                    if (row_step == 0u) row_step = 1u;
                    const uint32_t n_keep = (n_blk > DS41_CANDIDATE_TOP_K_BLOCKS) ? DS41_CANDIDATE_TOP_K_BLOCKS : 0u;
                    if (l == DS41_CANDIDATE_LAYER) active_cand_keep = n_keep;

                    for (uint32_t t0 = 0u; t0 < T; t0 += row_step) {
                        const uint32_t tn = (T - t0 < row_step) ? (T - t0) : row_step;
                        if (!ds41_rocm_indexer_score_dense(w->idx_scores,
                                                           w->idx_q + (size_t)t0 * DS41_INDEX_Q_DIM,
                                                           w->idx_k[kv_slot],
                                                           w->idx_w + (size_t)t0 * DS41_INDEX_HEADS,
                                                           pos0 + t0, tn, n_comp, ratio,
                                                           w->compact_kv, w->stream) ||
                            !ds41_rocm_topk_rows_f32_ex(w->topk_idx + (size_t)t0 * k_sel_now,
                                                        w->idx_scores,
                                                        w->topk_stage_scores, w->topk_stage_cols,
                                                        kTopkStageCapElems,
                                                        tn, n_comp, k_sel_now, w->stream)) {
                            join_and_invalidate_all_engram(w);
                            set_err(error, error_size, "indexer_score_dense/topk failed at L%u", l);
                            return false;
                        }
                        if (l == DS41_CANDIDATE_LAYER && n_keep > 0u) {
                            float *blk_sc = w->idx_scores + (size_t)tn * n_comp;
                            if (!ds41_rocm_select_cand_blocks_ex(w->cand_blocks + (size_t)t0 * n_keep,
                                                                 blk_sc,
                                                                 w->topk_stage_scores, w->topk_stage_cols,
                                                                 kTopkStageCapElems,
                                                                 w->idx_scores,
                                                                 pos0 + t0, tn, n_comp, n_keep, w->stream)) {
                                join_and_invalidate_all_engram(w);
                                set_err(error, error_size, "select_cand_blocks failed at L20");
                                return false;
                            }
                        }
                    }
                }
                active_topk_k = k_sel_now;
            }
        }

        /* ---- CSA2 + SWA Sparse Attention + Inverse RoPE + Grouped wo_a + wo_b ---- */
        const void *comp_ptr = (ratio > 0u && kv_slot >= 0 && active_topk_k > 0u) ? w->comp_kv[kv_slot] : nullptr;
        const int32_t *tk_ptr = (comp_ptr != nullptr) ? w->topk_idx : nullptr;
        if (!ds41_rocm_sparse_attn(w->attn_out_q, w->splitk_scratch, w->q_f32,
                                   w->raw_kv_ring[l], kRawRingCap, w->raw_valid_from[l],
                                   comp_ptr, tk_ptr, active_topk_k, lw.attn_sinks,
                                   pos0, T, ratio, w->compact_kv, w->stream) ||
            !ds41_rocm_rope_norm_inplace(w->attn_out_q, nullptr, static_cast<int32_t>(pos0), T, DS41_ATTN_Q_HEADS,
                                         DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM,
                                         false, is_yarn, w->stream) ||
            !ds41_rocm_q8_0_grouped_matmul_f32(w->oa_f32, lw.wo_a, w->attn_out_q,
                                               T, DS41_ATTN_O_GROUPS, DS41_ATTN_O_LORA_RANK,
                                               DS41_ATTN_O_GROUP_DIM, w->stream) ||
            !ds41_rocm_q8_0_matmul_f32(w->cur_f32, lw.wo_b, w->oa_f32,
                                       T, DS41_HIDDEN_SIZE, DS41_ATTN_O_PROJ_DIM, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "sparse_attn/wo failed at L%u", l);
            return false;
        }

        /* ---- Post-Attention HC + Pre-FFN HC (writes NEXT layer's pre_mix_cur!) + FFN Norm ---- */
        const int next_buf = 1 - cur_buf;
        if (!ds41_rocm_hc_post(w->inpL[next_buf], w->cur_f32, w->inpL[cur_buf],
                               w->hc_post_w, w->hc_comb, T, DS41_HIDDEN_SIZE, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "attn hc_post failed at L%u", l);
            return false;
        }
        cur_buf = next_buf;

        if (!ds41_rocm_hc_mix(w->pre_mix_cur, w->hc_post_w, w->hc_comb, w->hc_norm, w->hc_mixes,
                              w->inpL[cur_buf], lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                              T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, DS41_HC_EPS, DS41_HC_SINKHORN_ITERS, w->stream) ||
            !ds41_rocm_hc_pre(w->cur_f32, w->inpL[cur_buf], w->attn_pre, T, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->cur_f32, w->cur_f32, lw.ffn_norm, T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "ffn HC/norm failed at L%u", l);
            return false;
        }

        /* ---- MoE Router (exact F32 sqrtsoftplus top-6; exp_probs_b_vl on image spans!) + Shared Expert ---- */
        const float *router_bias = (is_image_batch && lw.exp_probs_b_vl) ? lw.exp_probs_b_vl : lw.exp_probs_b;
        if (!ds41_rocm_bf16_matmul_f32(w->router_logits, lw.ffn_gate_inp, w->cur_f32,
                                       T, DS41_ROUTED_EXPERTS_PER_LAYER, DS41_HIDDEN_SIZE, true, w->stream) ||
            !ds41_rocm_router_sqrtsoftplus_topk(w->top6_ids_d, w->top6_w_d, w->router_logits, router_bias,
                                                T, DS41_ROUTED_EXPERTS_PER_LAYER, DS41_EXPERTS_PER_TOKEN,
                                                DS41_EXPERT_WEIGHTS_SCALE, w->stream) ||
            hipEventRecord(w->route_ready_ev, w->stream) != hipSuccess ||
            hipStreamWaitEvent(w->expert_stream, w->route_ready_ev, 0) != hipSuccess ||
            hipStreamWaitEvent(w->decode_stream, w->route_ready_ev, 0) != hipSuccess) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "router launch/sync failed at L%u", l);
            return false;
        }

        /* Enqueue Shared Expert on main stream while waiting for router event! */
        const bool sh_gu_ok = (T <= DS41_MAX_VERIFY_TOKENS)
            ? ds41_rocm_q8_0_gate_up_swiglu_f32(w->sh_gate, lw.ffn_gate_shexp, lw.ffn_up_shexp,
                                                w->cur_f32, T, DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE,
                                                DS41_SWIGLU_CLAMP, w->stream)
            : (ds41_rocm_q8_0_matmul_f32(w->sh_gate, lw.ffn_gate_shexp, w->cur_f32,
                                         T, DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, w->stream) &&
               ds41_rocm_q8_0_matmul_f32(w->sh_up, lw.ffn_up_shexp, w->cur_f32,
                                         T, DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, w->stream) &&
               ds41_rocm_swiglu_clamp_f32(w->sh_gate, w->sh_gate, w->sh_up,
                                          (uint64_t)T * DS41_MOE_INTERMEDIATE_SIZE, DS41_SWIGLU_CLAMP, w->stream));
        if (!sh_gu_ok ||
            !ds41_rocm_q8_0_matmul_f32(w->sh_out, lw.ffn_down_shexp, w->sh_gate,
                                       T, DS41_HIDDEN_SIZE, DS41_MOE_INTERMEDIATE_SIZE, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "shared expert failed at L%u", l);
            return false;
        }

        /* Optional Cross-Layer R-Lens (Delta=1.0+shared) enqueued right after sh_out on main stream! */
        const bool do_rlens_cross = rlens_step_ok &&
            w->rlens_mode == DS41_RLENS_CROSS_LAYER &&
            w->mzg2 && !w->force_raw_gguf &&
            (l + 1u < DS41_LAYER_COUNT) && (l + 1u >= w->rlens_min_layer);
        if (do_rlens_cross) {
            if (!launch_rlens_cross_probe(w, l, cur_buf, true, T, rlens_k, w->rlens_x_ids_d,
                                          w->rlens_x_ready_ev, error, error_size)) {
                join_and_invalidate_all_engram(w);
                return false;
            }
        }

        /* While GPU executes attention + indexer + true router + shared expert, sync Delta=0.5 R-Lens
         * (recorded BEFORE attention!) and submit NVMe prefetch reads into dedicated pf staging slots! */
        if (do_rlens_same && w->rlens_mode >= DS41_RLENS_SAME_LAYER) {
            if (hipEventSynchronize(w->rlens_ready_ev) != hipSuccess) {
                join_and_invalidate_all_engram(w);
                set_err(error, error_size, "rlens_ready_ev sync failed at L%u", l);
                return false;
            }
            if (!submit_rlens_prefetch(w, l, T, w->rlens_ids_h, rlens_k, st_use, error, error_size)) {
                join_and_invalidate_all_engram(w);
                return false;
            }
        }

        const double tr0 = now_ms();
        if (hipEventSynchronize(w->route_ready_ev) != hipSuccess) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "route_ready_ev sync failed at L%u", l);
            return false;
        }
        if (stats) stats->router_sync_ms += (now_ms() - tr0);

        /* Diagnostic screening: score Delta=0.5 & previous layer's Delta=1.0 / Delta=1.0+sh BEFORE cache plan! */
        if (rlens_step_ok && w->rlens_mode == DS41_RLENS_SCREEN) {
            score_rlens_screen(w, l, T, 0u, w->rlens_ids_h, rlens_k);
            if (w->rlens_screen.pending_valid && w->rlens_screen.pending_layer == l) {
                score_rlens_screen(w, l, T, 1u, w->rlens_screen.pending_d10, rlens_k);
                score_rlens_screen(w, l, T, 2u, w->rlens_screen.pending_d10s, rlens_k);
            }
            w->rlens_screen.pending_valid = false;
            if (l + 1u < DS41_LAYER_COUNT) {
                if (!launch_rlens_cross_probe(w, l, cur_buf, false, T, rlens_k, w->rlens_x_ids_d,
                                              w->rlens_x_ready_ev, error, error_size) ||
                    hipEventSynchronize(w->rlens_x_ready_ev) != hipSuccess) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "screen Delta=1.0 probe failed at L%u", l);
                    return false;
                }
                memcpy(w->rlens_screen.pending_d10, w->rlens_x_ids_h, (size_t)T * rlens_k * sizeof(uint16_t));
                if (!launch_rlens_cross_probe(w, l, cur_buf, true, T, rlens_k, w->rlens_x_ids_d,
                                              w->rlens_x_ready_ev, error, error_size) ||
                    hipEventSynchronize(w->rlens_x_ready_ev) != hipSuccess) {
                    join_and_invalidate_all_engram(w);
                    set_err(error, error_size, "screen Delta=1.0+sh probe failed at L%u", l);
                    return false;
                }
                memcpy(w->rlens_screen.pending_d10s, w->rlens_x_ids_h, (size_t)T * rlens_k * sizeof(uint16_t));
                w->rlens_screen.pending_valid = true;
                w->rlens_screen.pending_layer = l + 1u;
            }
        }

        const uint32_t lh_before = st_use->cache_hits;
        const uint32_t lm_before = st_use->cache_misses;
        const uint32_t lu_before = st_use->unique_experts;
        const bool moe_ok = (T == 1u)
            ? run_moe_decode_layer(w, l, st_use, error, error_size)
            : (exact_verify
                ? run_moe_verify_layer(w, l, T, st_use, error, error_size)
                : run_moe_prefill_layer(w, l, T, st_use, error, error_size));
        if (!moe_ok) {
            join_and_invalidate_all_engram(w);
            return false;
        }
        w->layer_stats.hits[l] += (st_use->cache_hits - lh_before);
        w->layer_stats.misses[l] += (st_use->cache_misses - lm_before);
        w->layer_stats.unique_experts[l] += (st_use->unique_experts - lu_before);
        w->layer_stats.layer_visits[l]++;

        /* After layer l's demand misses are done, submit cross-layer (L+1) R-Lens prefetches so NVMe
         * overlaps layer l's GPU MoE compute + layer L+1's attention without delaying layer l! */
        if (do_rlens_cross) {
            if (hipEventSynchronize(w->rlens_x_ready_ev) != hipSuccess) {
                join_and_invalidate_all_engram(w);
                set_err(error, error_size, "rlens_x_ready_ev sync failed at L%u", l);
                return false;
            }
            if (!submit_rlens_prefetch(w, l + 1u, T, w->rlens_x_ids_h, rlens_k, st_use, error, error_size)) {
                join_and_invalidate_all_engram(w);
                return false;
            }
        }

        if (hipEventRecord(w->expert_done_ev, w->expert_stream) != hipSuccess ||
            hipStreamWaitEvent(w->stream, w->expert_done_ev, 0) != hipSuccess ||
            !ds41_rocm_moe_reduce_add_shared_f32(w->cur_f32, w->moe_slots, w->sh_out,
                                                 T, DS41_EXPERTS_PER_TOKEN, DS41_HIDDEN_SIZE, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "MoE reduce failed at L%u", l);
            return false;
        }

        const int ffn_next = 1 - cur_buf;
        if (!ds41_rocm_hc_post(w->inpL[ffn_next], w->cur_f32, w->inpL[cur_buf],
                               w->hc_post_w, w->hc_comb, T, DS41_HIDDEN_SIZE, w->stream)) {
            join_and_invalidate_all_engram(w);
            set_err(error, error_size, "ffn hc_post failed at L%u", l);
            return false;
        }
        cur_buf = ffn_next;

        if (w->dump_layer == static_cast<int32_t>(l) && w->dump_buf != nullptr) {
            if (hipStreamSynchronize(w->stream) != hipSuccess ||
                hipMemcpy(w->dump_buf,
                          w->inpL[cur_buf] + (size_t)(T - 1u) * DS41_HC_DIM,
                          DS41_HC_DIM * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                join_and_invalidate_all_engram(w);
                set_err(error, error_size, "layer dump copy failed at L%u", l);
                return false;
            }
        }
    }

    /* Join ONLY this chunk's Engram thread so next chunk's lookahead stays overlapped! */
    w->engram_pf[eng_buf].join_if_active();
    w->engram_pf[eng_buf].tag_valid = false;

    /* ---- Output Head (all T tokens when exact_verify or all_chunk_logits, else last token only) ---- */
    if (!truncated_layers && compute_logits && all_chunk_logits && out_logits_f32_opt) {
        if (!ds41_rocm_hc_pre(w->cur_f32, w->inpL[cur_buf], w->pre_mix_cur, T, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->cur_f32, w->cur_f32, w->output_norm_f32, T, DS41_HIDDEN_SIZE,
                                   DS41_RMS_NORM_EPS, w->stream)) {
            set_err(error, error_size, "chunk output norm failed");
            return false;
        }
        for (uint32_t i = 0u; i < T; i += DS41_MAX_VERIFY_TOKENS) {
            const uint32_t b = (T - i < DS41_MAX_VERIFY_TOKENS) ? (T - i) : DS41_MAX_VERIFY_TOKENS;
            if (!ds41_rocm_bf16_matmul_f32(w->logits_d, w->output_bf16,
                                           w->cur_f32 + static_cast<size_t>(i) * DS41_HIDDEN_SIZE,
                                           b, DS41_VOCAB_SIZE, DS41_HIDDEN_SIZE, true, w->stream) ||
                hipStreamSynchronize(w->stream) != hipSuccess ||
                hipMemcpy(out_logits_f32_opt + static_cast<size_t>(i) * DS41_VOCAB_SIZE,
                          w->logits_d, static_cast<size_t>(b) * DS41_VOCAB_SIZE * sizeof(float),
                          hipMemcpyDeviceToHost) != hipSuccess) {
                set_err(error, error_size, "chunk all-logits output head failed at row %u", i);
                return false;
            }
        }
    } else if (!truncated_layers && compute_logits) {
        const uint32_t out_n = exact_verify ? T : 1u;
        const float *out_inpL = exact_verify ? w->inpL[cur_buf] : (w->inpL[cur_buf] + (size_t)(T - 1u) * DS41_HC_DIM);
        const float *out_pre  = exact_verify ? w->pre_mix_cur   : (w->pre_mix_cur   + (size_t)(T - 1u) * DS41_HC_MULT);
        if (!ds41_rocm_hc_pre(w->cur_f32, out_inpL, out_pre, out_n, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->cur_f32, w->cur_f32, w->output_norm_f32, out_n, DS41_HIDDEN_SIZE,
                                   DS41_RMS_NORM_EPS, w->stream) ||
            !ds41_rocm_bf16_matmul_f32(w->logits_d, w->output_bf16, w->cur_f32,
                                       out_n, DS41_VOCAB_SIZE, DS41_HIDDEN_SIZE, true, w->stream) ||
            !ds41_rocm_argmax_batch_f32(w->argmax_id_d, w->argmax_val_d, w->logits_d, out_n, DS41_VOCAB_SIZE, w->stream)) {
            set_err(error, error_size, "output head failed");
            return false;
        }
        if (hipStreamSynchronize(w->stream) != hipSuccess) {
            set_err(error, error_size, "final stream sync failed");
            return false;
        }
        if (out_logits_f32_opt) {
            if (hipMemcpy(out_logits_f32_opt, w->logits_d,
                          (size_t)out_n * DS41_VOCAB_SIZE * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                set_err(error, error_size, "logits D2H failed");
                return false;
            }
        }
        if (stats) {
            stats->next_token_id = w->argmax_id_h[out_n - 1u];
            stats->next_token_logit = w->argmax_val_h[out_n - 1u];
        }
    } else {
        if (hipStreamSynchronize(w->stream) != hipSuccess) {
            set_err(error, error_size, "chunk stream sync failed");
            return false;
        }
    }

    /* Check ONLY the MZG2 experts actually decoded during this step (avoids 61 KiB WC scan/tok!). */
    if (w->mzg2 && !w->force_raw_gguf && !w->mzg2_dirty_err.empty()) {
        for (size_t i : w->mzg2_dirty_err) {
            if (w->mzg2_err_h[i] != 0u) {
                set_err(error, error_size, "MZG2 GPU decode error=0x%x at L%zu E%zu",
                        w->mzg2_err_h[i], i / DS41_ROUTED_EXPERTS_PER_LAYER, i % DS41_ROUTED_EXPERTS_PER_LAYER);
                return false;
            }
        }
    }

    /* Commit sequence position, token history, and committed DSpark feature ring. */
    if (is_image_batch) {
        w->token_history.insert(w->token_history.end(), T, UINT32_MAX);
    } else {
        w->token_history.insert(w->token_history.end(), token_ids, token_ids + T);
    }
    w->seq_pos += T;
    if (!exact_verify && !is_image_batch && T >= DS41_MIN_FULL_WMMA_CHUNK && pos0 == w->wmma_prefix_valid_to) {
        w->wmma_prefix_valid_to = pos0 + T;
    }
    if (truncated_layers) {
        if (stop_after_raw_layer == DS41_YOCO_TAIL_FIRST && w->seq_pos > w->yoco_valid_from) {
            w->yoco_valid_from = w->seq_pos;
        }
        for (uint32_t l = stop_after_raw_layer + 1u; l < DS41_LAYER_COUNT; ++l) {
            w->raw_valid_from[l] = w->seq_pos;
        }
    }
    if (w->capture_dspark_features && w->dspark_hist_d != nullptr) {
        if (is_image_batch || truncated_layers) {
            w->dspark_hist_valid_from = w->seq_pos;
            w->dspark_hist_valid_to = w->seq_pos;
        } else if (!exact_verify) {
            commit_dspark_hist_range(w, pos0, T);
        }
    }
    if (exact_verify) {
        w->verify_pos0 = pos0;
        w->verify_B = T;
        w->verify_rollback_valid = true;
        w->verify_hist_committed = false;
    } else {
        w->verify_rollback_valid = false;
    }

    /* Adaptive R-Lens gating: pause speculative reads on hot cache (<=4 misses/step for 3 steps),
     * resume immediately when demand misses return (>=12 misses/step). Strictly bit-exact. */
    if (!is_image_batch && (T == 1u || exact_verify) && !truncated_layers && w->rlens_adaptive &&
        (w->rlens_mode == DS41_RLENS_SAME_LAYER || w->rlens_mode == DS41_RLENS_CROSS_LAYER)) {
        const uint32_t step_misses = st_use->cache_misses - misses_before;
        if (!w->rlens_paused) {
            if (step_misses <= 4u) {
                w->rlens_hot_streak++;
                if (w->rlens_hot_streak >= 3u) w->rlens_paused = true;
            } else {
                w->rlens_hot_streak = 0u;
            }
        } else {
            if (step_misses >= 12u) {
                w->rlens_paused = false;
                w->rlens_hot_streak = 0u;
            }
        }
    }

    if (stats) stats->total_ms += (now_ms() - t_start);
    return true;
}

/* ---- Create / Destroy / Public API ---- */

extern "C" bool ds41_worker_create(ds41_worker             **out,
                                   const ds41_worker_config *cfg,
                                   char                     *error,
                                   size_t                    error_size)
{
    if (!out || !cfg || !cfg->static_gguf_path) {
        set_err(error, error_size, "invalid ds41_worker_create arguments");
        return false;
    }
    *out = nullptr;

    ds41_worker *w = new (std::nothrow) ds41_worker();
    if (!w) {
        set_err(error, error_size, "OOM allocating ds41_worker");
        return false;
    }

    w->max_context = cfg->max_context ? cfg->max_context : 131072u;
    if (w->max_context > DS41_MAX_CONTEXT) {
        set_err(error, error_size, "max_context=%u exceeds DS41_MAX_CONTEXT=%u",
                w->max_context, DS41_MAX_CONTEXT);
        ds41_worker_destroy(w);
        return false;
    }
    w->slots_per_layer = cfg->slots_per_layer ? cfg->slots_per_layer : DS41_DEFAULT_SLOTS;
    w->total_cache_slots = w->slots_per_layer * DS41_LAYER_COUNT;
    w->chunk_cap = cfg->prefill_chunk_size ? cfg->prefill_chunk_size : 512u;
    if (w->chunk_cap > kMaxChunkCap) w->chunk_cap = kMaxChunkCap;
    w->tail_chunk_cap = cfg->yoco_tail_chunk_size;
    if (w->tail_chunk_cap > kMaxChunkCap) w->tail_chunk_cap = kMaxChunkCap;
    const uint32_t max_cfg_chunk = (w->tail_chunk_cap > w->chunk_cap) ? w->tail_chunk_cap : w->chunk_cap;
    /* Always reserve at least DS41_MAX_VERIFY_TOKENS scratch rows so verify_tokens works
     * even when --prefill-chunk < draft_max + 1 (e.g. --prefill-chunk 1). */
    w->scratch_cap = (max_cfg_chunk < DS41_MAX_VERIFY_TOKENS) ? DS41_MAX_VERIFY_TOKENS : max_cfg_chunk;
    w->compact_kv = cfg->compact_kv;
    w->enable_yoco_tail_skip = cfg->enable_yoco_tail_skip;
    w->enable_yoco_append_skip = cfg->enable_yoco_append_skip;
    w->enable_yoco_tail_staircase = cfg->enable_yoco_tail_staircase;
    w->force_raw_gguf = cfg->force_raw_gguf;
    w->disable_engram = cfg->disable_engram;
    w->rlens_mode = cfg->rlens_mode;
    w->rlens_top_k = cfg->rlens_top_k ? cfg->rlens_top_k : DS41_EXPERTS_PER_TOKEN;
    if (w->rlens_top_k > kRlensMaxK) w->rlens_top_k = kRlensMaxK;
    w->rlens_min_layer = cfg->rlens_min_layer;
    w->rlens_adaptive = cfg->rlens_adaptive;
    w->n_staging_alloc = (w->rlens_mode >= DS41_RLENS_SAME_LAYER) ? kTotalStagingSlots : kStagingSlots;

    /* 1. Open and validate static GGUF (or Shard 1). */
    if (!nc5f_gguf_open_path(&w->static_gguf, cfg->static_gguf_path, error, error_size)) {
        ds41_worker_destroy(w);
        return false;
    }
    w->static_gguf_open = true;
    ds41_architecture_report rep{};
    if (!ds41_architecture_validate(&w->static_gguf, &rep, error, error_size)) {
        ds41_worker_destroy(w);
        return false;
    }

    /* 2. Open Engram metadata & Shard 2 table unless disabled. */
    if (!w->disable_engram) {
        if (!cfg->engram_gguf_path || !cfg->engram_gguf_path[0]) {
            set_err(error, error_size, "engram_gguf_path is required unless disable_engram=true");
            ds41_worker_destroy(w);
            return false;
        }
        if (!ds41_load_engram_meta_from_gguf(cfg->static_gguf_path, &w->engram_meta, error, error_size) ||
            !nc5f_gguf_open_path(&w->engram_gguf, cfg->engram_gguf_path, error, error_size) ||
            !ds41_architecture_validate_engram_shard(&w->engram_gguf, error, error_size)) {
            ds41_worker_destroy(w);
            return false;
        }
        w->engram_gguf_open = true;
        const nc5f_gguf_tensor *t1  = nc5f_gguf_find_tensor(&w->engram_gguf, "blk.1.engram_embd.weight");
        const nc5f_gguf_tensor *t14 = nc5f_gguf_find_tensor(&w->engram_gguf, "blk.14.engram_embd.weight");
        w->engram_table_off[0] = t1->byte_offset;
        w->engram_table_off[1] = t14->byte_offset;
        w->engram_fd = open(cfg->engram_gguf_path, O_RDONLY);
        if (w->engram_fd < 0) {
            set_err(error, error_size, "failed to open engram shard %s", cfg->engram_gguf_path);
            ds41_worker_destroy(w);
            return false;
        }
        /* Disable 128 KiB sequential readahead on random 272 B Engram table lookups! */
        (void)posix_fadvise(w->engram_fd, 0, 0, POSIX_FADV_RANDOM);
    }

    /* 3. Open MZG2-DS41 store (optional mirror). */
    if (!w->force_raw_gguf && cfg->mzg2_dir && cfg->mzg2_dir[0]) {
        if (!ds41_mzg2_store_open_path(&w->mzg2, cfg->mzg2_dir, w->static_gguf.manifest_sha256,
                                       true, error, error_size)) {
            ds41_worker_destroy(w);
            return false;
        }
        if (cfg->mzg2_dir2 && cfg->mzg2_dir2[0]) {
            const uint32_t pct = (cfg->drive0_pct >= 10u && cfg->drive0_pct <= 90u) ? cfg->drive0_pct : 50u;
            if (!ds41_mzg2_store_attach_mirror(w->mzg2, cfg->mzg2_dir2, pct, error, error_size)) {
                ds41_worker_destroy(w);
                return false;
            }
        }
    } else if (w->static_gguf.static_only) {
        set_err(error, error_size, "static-only GGUF requires mzg2_dir (no routed experts in static file)");
        ds41_worker_destroy(w);
        return false;
    }

    /* 4. Create HIP streams & events. */
    if (hipStreamCreateWithFlags(&w->stream, hipStreamNonBlocking) != hipSuccess ||
        hipStreamCreateWithFlags(&w->expert_stream, hipStreamNonBlocking) != hipSuccess ||
        hipStreamCreateWithFlags(&w->decode_stream, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&w->route_ready_ev, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&w->expert_done_ev, hipEventDisableTiming) != hipSuccess) {
        set_err(error, error_size, "HIP stream/event creation failed");
        ds41_worker_destroy(w);
        return false;
    }
    for (uint32_t s = 0u; s < w->n_staging_alloc; ++s) {
        if (hipEventCreateWithFlags(&w->stage_ev[s], hipEventDisableTiming) != hipSuccess) {
            set_err(error, error_size, "stage_ev creation failed");
            ds41_worker_destroy(w);
            return false;
        }
    }
    if (w->rlens_mode != DS41_RLENS_OFF) {
        if (hipEventCreateWithFlags(&w->rlens_ready_ev, hipEventDisableTiming) != hipSuccess ||
            ((w->rlens_mode == DS41_RLENS_SCREEN || w->rlens_mode == DS41_RLENS_CROSS_LAYER) &&
             hipEventCreateWithFlags(&w->rlens_x_ready_ev, hipEventDisableTiming) != hipSuccess)) {
            set_err(error, error_size, "rlens event creation failed");
            ds41_worker_destroy(w);
            return false;
        }
    }
    for (uint32_t s = 0u; s < kScratchExpertSlots; ++s) {
        if (hipEventCreateWithFlags(&w->scratch_ev[s], hipEventDisableTiming) != hipSuccess) {
            set_err(error, error_size, "scratch_ev creation failed");
            ds41_worker_destroy(w);
            return false;
        }
    }

    /* 5. Load resident static spine (~9.56 GiB). */
    if (!load_static_arena(w, error, error_size)) {
        ds41_worker_destroy(w);
        return false;
    }

    /* 6. Create Global-DLFU expert cache & allocate expert pool (+16 scratch slots). */
    const double hl = (cfg->dlfu_half_life > 0.0) ? cfg->dlfu_half_life : 32.0;
    if (!ergo_expert_cache_create(&w->cache, DS41_LAYER_COUNT, DS41_ROUTED_EXPERTS_PER_LAYER,
                                  static_cast<uint16_t>(w->slots_per_layer), cfg->cache_policy,
                                  hl, true, error, error_size)) {
        ds41_worker_destroy(w);
        return false;
    }
    const size_t pool_bytes = static_cast<size_t>(w->total_cache_slots + kScratchExpertSlots) * DS41_EXPERT_TOTAL_BYTES;
    if (hipMalloc(&w->expert_pool, pool_bytes) != hipSuccess) {
        set_err(error, error_size, "hipMalloc expert_pool (%.2f GiB) failed",
                static_cast<double>(pool_bytes) / (1024.0 * 1024.0 * 1024.0));
        ds41_worker_destroy(w);
        return false;
    }

    /* 7. Allocate io_uring registered HIP-mapped staging buffers. */
    const uint64_t mzg2_max = w->mzg2 ? align_up(ds41_mzg2_store_max_block_bytes(w->mzg2), 4096u) : 0u;
    const uint64_t raw_max = align_up(3u * DS41_EXPERT_MAT_RAW_BYTES, 4096u);
    w->stage_slot_bytes = (mzg2_max > raw_max) ? mzg2_max : raw_max;
    struct iovec iovs[kTotalStagingSlots * 2u];
    for (uint32_t s = 0u; s < w->n_staging_alloc; ++s) {
        if (hipHostMalloc(&w->stage_host[s], static_cast<size_t>(w->stage_slot_bytes), hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&w->stage_dev[s], w->stage_host[s], 0) != hipSuccess) {
            set_err(error, error_size, "staging buffer alloc failed");
            ds41_worker_destroy(w);
            return false;
        }
        iovs[s * 2u + 0u] = { w->stage_host[s], static_cast<size_t>(w->stage_slot_bytes) };
        iovs[s * 2u + 1u] = { w->stage_host[s], static_cast<size_t>(w->stage_slot_bytes) };
    }
    if (!k3_io_uring_create(&w->ring, iovs, static_cast<uint16_t>(w->n_staging_alloc * 2u), error, error_size)) {
        ds41_worker_destroy(w);
        return false;
    }

    /* 8. Allocate KV caches (raw SWA rings + 4 compressed KV & idx_k caches + 3 carry states). */
    const size_t raw_ring_bytes = static_cast<size_t>(kRawRingCap) * DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        if (hipMalloc(&w->raw_kv_ring[l], raw_ring_bytes) != hipSuccess ||
            hipMemset(w->raw_kv_ring[l], 0, raw_ring_bytes) != hipSuccess) {
            set_err(error, error_size, "raw_kv_ring alloc failed at L%u", l);
            ds41_worker_destroy(w);
            return false;
        }
    }
    const size_t comp_row_b = w->compact_kv ? DS41_NVFP4_ROW_BYTES : DS41_FP16_ROW_BYTES;
    const size_t ik_row_b   = w->compact_kv ? DS41_MXFP4_IK_BYTES  : DS41_FP16_IK_BYTES;
    for (uint32_t s = 0u; s < DS41_KV_SOURCE_COUNT; ++s) {
        const size_t rows = (s < 3u) ? ((w->max_context + 1u) / 2u) : w->max_context;
        if (hipMalloc(&w->comp_kv[s], rows * comp_row_b) != hipSuccess ||
            hipMalloc(&w->idx_k[s],   rows * ik_row_b)   != hipSuccess) {
            set_err(error, error_size, "compressed KV alloc failed for stream %u", s);
            ds41_worker_destroy(w);
            return false;
        }
    }
    for (uint32_t s = 0u; s < 3u; ++s) {
        if (hipMalloc(&w->carry_kv[s],              DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess ||
            hipMalloc(&w->carry_score[s],           DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess ||
            hipMalloc(&w->pre_verify_carry_kv[s],   DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess ||
            hipMalloc(&w->pre_verify_carry_score[s],DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess ||
            hipMalloc(&w->verify_state_kv[s],       DS41_MAX_VERIFY_TOKENS * DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess ||
            hipMalloc(&w->verify_state_score[s],    DS41_MAX_VERIFY_TOKENS * DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess) {
            set_err(error, error_size, "carry buffer alloc failed");
            ds41_worker_destroy(w);
            return false;
        }
    }

    /* 9. Allocate activation scratch & mapped control buffers. */
    const size_t cc = w->scratch_cap;
    const size_t cc_assign = cc * DS41_EXPERTS_PER_TOKEN;
    auto alloc_d = [&](auto **ptr, size_t bytes) -> bool {
        return hipMalloc(reinterpret_cast<void **>(ptr), bytes) == hipSuccess;
    };
    auto alloc_m = [&](auto **h, auto **d, size_t bytes) -> bool {
        return hipHostMalloc(reinterpret_cast<void **>(h), bytes, hipHostMallocMapped) == hipSuccess &&
               hipHostGetDevicePointer(reinterpret_cast<void **>(d), *h, 0) == hipSuccess;
    };

    bool ok = true;
    ok = ok && alloc_d(&w->inpL[0],        cc * DS41_HC_DIM * sizeof(float));
    ok = ok && alloc_d(&w->inpL[1],        cc * DS41_HC_DIM * sizeof(float));
    ok = ok && alloc_d(&w->pre_mix_cur,    cc * DS41_HC_MULT * sizeof(float));
    ok = ok && alloc_d(&w->attn_pre,       cc * DS41_HC_MULT * sizeof(float));
    ok = ok && alloc_d(&w->hc_post_w,      cc * DS41_HC_MULT * sizeof(float));
    ok = ok && alloc_d(&w->hc_comb,        cc * 16u * sizeof(float));
    ok = ok && alloc_d(&w->hc_norm,        cc * DS41_HC_DIM * sizeof(float));
    ok = ok && alloc_d(&w->hc_mixes,       cc * DS41_HC_MIX_DIM * sizeof(float));

    ok = ok && alloc_d(&w->cur_f32,        cc * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->cur_bf16,       cc * DS41_HIDDEN_SIZE * sizeof(uint16_t));
    ok = ok && alloc_d(&w->qr_f32,         cc * DS41_ATTN_Q_LORA_RANK * sizeof(float));
    ok = ok && alloc_d(&w->q_f32,          cc * DS41_ATTN_Q_DIM * sizeof(float));
    ok = ok && alloc_d(&w->kv_f32,         cc * DS41_ATTN_HEAD_DIM * sizeof(float));
    ok = ok && alloc_d(&w->attn_out_q,     cc * DS41_ATTN_Q_DIM * sizeof(float));
    ok = ok && alloc_d(&w->oa_f32,         cc * DS41_ATTN_O_PROJ_DIM * sizeof(float));
    ok = ok && alloc_d(&w->state_kv,       cc * DS41_ATTN_HEAD_DIM * sizeof(float));
    ok = ok && alloc_d(&w->state_score,    cc * DS41_ATTN_HEAD_DIM * sizeof(float));
    ok = ok && alloc_d(&w->latent_pre,     cc * DS41_ATTN_HEAD_DIM * sizeof(float));
    ok = ok && alloc_d(&w->emit_pos_d,     cc * sizeof(int32_t));
    ok = ok && alloc_d(&w->idx_k_raw,      cc * DS41_INDEX_HEAD_DIM * sizeof(float));
    ok = ok && alloc_d(&w->idx_q,          cc * DS41_INDEX_Q_DIM * sizeof(float));
    ok = ok && alloc_d(&w->idx_w,          cc * DS41_INDEX_HEADS * sizeof(float));

    ok = ok && alloc_d(&w->idx_scores,     kIdxScoreCapFloats * sizeof(float));
    ok = ok && alloc_d(&w->topk_idx,       cc * DS41_INDEX_TOP_K * sizeof(int32_t));
    ok = ok && alloc_d(&w->cand_blocks,    cc * DS41_CANDIDATE_TOP_K_BLOCKS * sizeof(int32_t));
    ok = ok && alloc_d(&w->cand_local_idx, cc * DS41_INDEX_TOP_K * sizeof(int32_t));
    ok = ok && alloc_d(&w->topk_stage_scores, kTopkStageCapElems * sizeof(float));
    ok = ok && alloc_d(&w->topk_stage_cols,   kTopkStageCapElems * sizeof(int32_t));
    ok = ok && alloc_d(&w->splitk_scratch, 16u * DS41_ATTN_Q_HEADS * 16u * (DS41_ATTN_HEAD_DIM + 2u) * sizeof(float));

    ok = ok && alloc_d(&w->engram_emb_f32, cc * DS41_ENGRAM_FLAT_DIM * sizeof(float));
    ok = ok && alloc_d(&w->engram_kv_f32,  cc * DS41_ENGRAM_WKV_OUT_DIM * sizeof(float));
    ok = ok && alloc_d(&w->router_logits,  cc * DS41_ROUTED_EXPERTS_PER_LAYER * sizeof(float));
    ok = ok && alloc_d(&w->sh_gate,        cc * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->sh_up,          cc * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->sh_out,         cc * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->dec_inter_buf,  DS41_MAX_VERIFY_TOKENS * DS41_EXPERTS_PER_TOKEN * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->moe_slots,      cc_assign * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->inter_bf16,     cc_assign * DS41_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t));
    ok = ok && alloc_d(&w->logits_d,       DS41_MAX_VERIFY_TOKENS * DS41_VOCAB_SIZE * sizeof(float));

    ok = ok && alloc_m(&w->mzg2_err_h,   &w->mzg2_err_d,   DS41_LAYER_COUNT * DS41_ROUTED_EXPERTS_PER_LAYER * sizeof(uint32_t));
    ok = ok && alloc_m(&w->tids_h,       &w->tids_d,       cc * sizeof(uint32_t));
    ok = ok && alloc_m(&w->top6_ids_h,   &w->top6_ids_d,   cc_assign * sizeof(uint16_t));
    ok = ok && alloc_m(&w->top6_w_h,     &w->top6_w_d,     cc_assign * sizeof(float));
    ok = ok && alloc_m(&w->tok_idx_h,    &w->tok_idx_d,    cc_assign * sizeof(uint32_t));
    ok = ok && alloc_m(&w->dst_slot_h,   &w->dst_slot_d,   cc_assign * sizeof(uint32_t));
    ok = ok && alloc_m(&w->wt_h,         &w->wt_d,         cc_assign * sizeof(float));
    ok = ok && alloc_m(&w->argmax_id_h,  &w->argmax_id_d,  DS41_MAX_VERIFY_TOKENS * sizeof(uint32_t));
    ok = ok && alloc_m(&w->argmax_val_h, &w->argmax_val_d, DS41_MAX_VERIFY_TOKENS * sizeof(float));
    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        for (uint32_t eg = 0u; eg < DS41_ENGRAM_LAYER_COUNT; ++eg) {
            ok = ok && alloc_m(&w->engram_q8_h[bi][eg], &w->engram_q8_d[bi][eg],
                               cc * DS41_ENGRAM_COLS_PER_LAYER * DS41_ENGRAM_ROW_BYTES);
        }
    }
    if (w->rlens_mode != DS41_RLENS_OFF) {
        ok = ok && alloc_d(&w->rlens_cur,    DS41_MAX_VERIFY_TOKENS * DS41_HIDDEN_SIZE * sizeof(float));
        ok = ok && alloc_d(&w->rlens_logits, DS41_MAX_VERIFY_TOKENS * DS41_ROUTED_EXPERTS_PER_LAYER * sizeof(float));
        ok = ok && alloc_m(&w->rlens_ids_h,  &w->rlens_ids_d, DS41_MAX_VERIFY_TOKENS * kRlensMaxK * sizeof(uint16_t));
        if (w->rlens_mode == DS41_RLENS_SCREEN || w->rlens_mode == DS41_RLENS_CROSS_LAYER) {
            ok = ok && alloc_d(&w->rlens_inpL,    DS41_MAX_VERIFY_TOKENS * DS41_HC_DIM * sizeof(float));
            ok = ok && alloc_d(&w->rlens_x_pre,   DS41_MAX_VERIFY_TOKENS * DS41_HC_MULT * sizeof(float));
            ok = ok && alloc_d(&w->rlens_x_post,  DS41_MAX_VERIFY_TOKENS * DS41_HC_MULT * sizeof(float));
            ok = ok && alloc_d(&w->rlens_x_comb,  DS41_MAX_VERIFY_TOKENS * 16u * sizeof(float));
            ok = ok && alloc_d(&w->rlens_x_norm,  DS41_MAX_VERIFY_TOKENS * DS41_HC_DIM * sizeof(float));
            ok = ok && alloc_d(&w->rlens_x_mixes, DS41_MAX_VERIFY_TOKENS * DS41_HC_MIX_DIM * sizeof(float));
            ok = ok && alloc_m(&w->rlens_x_ids_h, &w->rlens_x_ids_d, DS41_MAX_VERIFY_TOKENS * kRlensMaxK * sizeof(uint16_t));
        }
    }

    if (!ok) {
        set_err(error, error_size, "activation/control buffer allocation failed");
        ds41_worker_destroy(w);
        return false;
    }

    memset(w->mzg2_err_h, 0, DS41_LAYER_COUNT * DS41_ROUTED_EXPERTS_PER_LAYER * sizeof(uint32_t));
    w->token_history.reserve(4096u);
    *out = w;
    return true;
}

extern "C" void ds41_worker_destroy(ds41_worker *w)
{
    if (!w) return;
    join_and_invalidate_all_engram(w);
    (void)drain_all_pf_io(w, nullptr, 0u);
    if (w->stream) (void)hipStreamSynchronize(w->stream);
    if (w->expert_stream) (void)hipStreamSynchronize(w->expert_stream);
    if (w->decode_stream) (void)hipStreamSynchronize(w->decode_stream);

    if (w->ring) k3_io_uring_destroy(w->ring);
    if (w->cache) ergo_expert_cache_destroy(w->cache);
    if (w->mzg2) ds41_mzg2_store_destroy(w->mzg2);
    if (w->engram_fd >= 0) close(w->engram_fd);
    if (w->engram_gguf_open) nc5f_gguf_close(&w->engram_gguf);
    if (w->static_gguf_open) nc5f_gguf_close(&w->static_gguf);

    auto free_d = [](auto *p) { if (p) (void)hipFree(p); };
    auto free_h = [](auto *p) { if (p) (void)hipHostFree(p); };

    free_d(w->static_arena);
    free_d(w->expert_pool);
    for (uint32_t s = 0u; s < kTotalStagingSlots; ++s) {
        free_h(w->stage_host[s]);
        if (w->stage_ev[s]) (void)hipEventDestroy(w->stage_ev[s]);
    }
    if (w->rlens_ready_ev) (void)hipEventDestroy(w->rlens_ready_ev);
    if (w->rlens_x_ready_ev) (void)hipEventDestroy(w->rlens_x_ready_ev);
    free_d(w->rlens_cur); free_d(w->rlens_logits); free_h(w->rlens_ids_h);
    free_d(w->rlens_inpL); free_d(w->rlens_x_pre); free_d(w->rlens_x_post);
    free_d(w->rlens_x_comb); free_d(w->rlens_x_norm); free_d(w->rlens_x_mixes);
    free_h(w->rlens_x_ids_h);
    for (uint32_t s = 0u; s < kScratchExpertSlots; ++s) {
        if (w->scratch_ev[s]) (void)hipEventDestroy(w->scratch_ev[s]);
    }
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) free_d(w->raw_kv_ring[l]);
    for (uint32_t s = 0u; s < DS41_KV_SOURCE_COUNT; ++s) { free_d(w->comp_kv[s]); free_d(w->idx_k[s]); }
    for (uint32_t s = 0u; s < 3u; ++s) {
        free_d(w->carry_kv[s]); free_d(w->carry_score[s]);
        free_d(w->pre_verify_carry_kv[s]); free_d(w->pre_verify_carry_score[s]);
        free_d(w->verify_state_kv[s]); free_d(w->verify_state_score[s]);
    }
    free_d(w->dspark_feat_d);
    free_d(w->dspark_hist_d);

    free_d(w->inpL[0]); free_d(w->inpL[1]);
    free_d(w->pre_mix_cur); free_d(w->attn_pre); free_d(w->hc_post_w); free_d(w->hc_comb);
    free_d(w->hc_norm); free_d(w->hc_mixes);
    free_d(w->cur_f32); free_d(w->cur_bf16); free_d(w->qr_f32); free_d(w->q_f32);
    free_d(w->kv_f32); free_d(w->attn_out_q); free_d(w->oa_f32);
    free_d(w->state_kv); free_d(w->state_score); free_d(w->latent_pre); free_d(w->emit_pos_d);
    free_d(w->idx_k_raw); free_d(w->idx_q); free_d(w->idx_w);
    free_d(w->idx_scores); free_d(w->topk_idx); free_d(w->cand_blocks); free_d(w->cand_local_idx);
    free_d(w->topk_stage_scores); free_d(w->topk_stage_cols);
    free_d(w->splitk_scratch);
    free_d(w->engram_emb_f32); free_d(w->engram_kv_f32);
    free_d(w->router_logits); free_d(w->sh_gate); free_d(w->sh_up); free_d(w->sh_out);
    free_d(w->dec_inter_buf);
    free_d(w->moe_slots); free_d(w->inter_bf16); free_d(w->logits_d);

    free_h(w->mzg2_err_h); free_h(w->tids_h); free_h(w->top6_ids_h); free_h(w->top6_w_h);
    free_h(w->tok_idx_h); free_h(w->dst_slot_h); free_h(w->wt_h);
    free_h(w->argmax_id_h); free_h(w->argmax_val_h);
    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        for (uint32_t eg = 0u; eg < DS41_ENGRAM_LAYER_COUNT; ++eg) free_h(w->engram_q8_h[bi][eg]);
    }

    if (w->route_ready_ev) (void)hipEventDestroy(w->route_ready_ev);
    if (w->expert_done_ev) (void)hipEventDestroy(w->expert_done_ev);
    if (w->stream) (void)hipStreamDestroy(w->stream);
    if (w->expert_stream) (void)hipStreamDestroy(w->expert_stream);
    if (w->decode_stream) (void)hipStreamDestroy(w->decode_stream);

    delete w;
}

extern "C" bool ds41_worker_reset_state(ds41_worker *w, bool reset_cache, char *error, size_t error_size)
{
    if (!w) { set_err(error, error_size, "null worker"); return false; }
    if (w->device_faulted) {
        set_err(error, error_size, "worker already in device-faulted state");
        return false;
    }
    join_and_invalidate_all_engram(w);
    if (!drain_all_pf_io(w, error, error_size)) {
        w->device_faulted = true;
        return false;
    }
    w->seq_pos = 0u;
    w->wmma_prefix_valid_to = 0u;
    w->yoco_valid_from = 0u;
    w->raw_ring_valid_from = 0u;
    w->verify_pos0 = 0u;
    w->verify_B = 0u;
    w->verify_rollback_valid = false;
    w->verify_hist_committed = false;
    w->dspark_feat_pos0 = 0u;
    w->dspark_feat_count = 0u;
    w->dspark_hist_valid_from = 0u;
    w->dspark_hist_valid_to = 0u;
    memset(w->raw_valid_from, 0, sizeof(w->raw_valid_from));
    w->token_history.clear();
    w->boundary_ckpt.clear();
    if (reset_cache) {
        w->rlens_paused = false;
        w->rlens_hot_streak = 0u;
        if (!ergo_expert_cache_reset(w->cache, error, error_size)) {
            w->device_faulted = true;
            return false;
        }
    }
    return true;
}

extern "C" bool ds41_worker_step_token(ds41_worker     *w,
                                       uint32_t         token_id,
                                       bool             compute_logits,
                                       float           *out_logits_f32_opt,
                                       ds41_step_stats *stats,
                                       char            *error,
                                       size_t           error_size)
{
    if (!w) { set_err(error, error_size, "null worker"); return false; }
    if (stats) memset(stats, 0, sizeof(*stats));
    const uint32_t pos0 = w->seq_pos;
    const uint32_t n_feat = (w->capture_dspark_features && w->dspark_feat_d != nullptr) ? 1u : 0u;
    if (!step_chunk_internal(w, &token_id, nullptr, 1u, DS41_LAYER_COUNT, false, compute_logits, false, out_logits_f32_opt,
                             0u, 0u, n_feat, stats, error, error_size)) {
        return false;
    }
    if (n_feat > 0u) {
        w->dspark_feat_pos0 = pos0;
        w->dspark_feat_count = 1u;
    }
    return true;
}

extern "C" bool ds41_worker_verify_tokens(ds41_worker     *w,
                                          const uint32_t  *token_ids,
                                          uint32_t         B,
                                          uint32_t        *out_next_ids,
                                          float           *out_next_logits_opt,
                                          float           *out_all_logits_f32_opt,
                                          ds41_step_stats *stats,
                                          char            *error,
                                          size_t           error_size)
{
    if (!w || !token_ids || B == 0u || B > DS41_MAX_VERIFY_TOKENS || !out_next_ids) {
        set_err(error, error_size, "invalid verify_tokens arguments (B=%u)", B);
        return false;
    }
    if (stats) memset(stats, 0, sizeof(*stats));
    const uint32_t pos0 = w->seq_pos;
    const uint32_t n_feat = (w->capture_dspark_features && w->dspark_feat_d != nullptr) ? B : 0u;
    if (!step_chunk_internal(w, token_ids, nullptr, B, DS41_LAYER_COUNT, true, true, false, out_all_logits_f32_opt,
                             0u, 0u, n_feat, stats, error, error_size)) {
        return false;
    }
    for (uint32_t i = 0u; i < B; ++i) {
        out_next_ids[i] = w->argmax_id_h[i];
        if (out_next_logits_opt) out_next_logits_opt[i] = w->argmax_val_h[i];
    }
    if (n_feat > 0u) {
        w->dspark_feat_pos0 = pos0;
        w->dspark_feat_count = B;
    }
    return true;
}

extern "C" bool ds41_worker_rollback(ds41_worker *w,
                                     uint32_t     new_seq_pos,
                                     char        *error,
                                     size_t       error_size)
{
    if (!w) { set_err(error, error_size, "null worker"); return false; }
    if (new_seq_pos == w->seq_pos) {
        /* Full-accept verify step (or idempotent repeat at current seq_pos):
         * commit accepted speculative features once and close the verify window. */
        if (w->verify_rollback_valid) {
            if (w->capture_dspark_features && w->dspark_hist_d != nullptr && w->dspark_feat_d != nullptr &&
                !w->verify_hist_committed && w->dspark_feat_pos0 == w->verify_pos0 && new_seq_pos >= w->verify_pos0) {
                const uint32_t commit = new_seq_pos - w->verify_pos0;
                if (!copy_linear_to_dspark_ring(w, w->dspark_feat_d, w->verify_pos0, commit, error, error_size)) {
                    return false;
                }
                commit_dspark_hist_range(w, w->verify_pos0, commit);
                w->verify_hist_committed = true;
            }
            w->verify_rollback_valid = false;
        }
        return true;
    }
    if (!w->verify_rollback_valid || new_seq_pos < w->verify_pos0 || new_seq_pos > w->verify_pos0 + w->verify_B) {
        set_err(error, error_size, "invalid rollback target %u (seq_pos=%u, active_window=%d [%u..%u])",
                new_seq_pos, w->seq_pos, w->verify_rollback_valid ? 1 : 0,
                w->verify_pos0, w->verify_pos0 + w->verify_B);
        return false;
    }

    if ((new_seq_pos & 1u) != 0u) {
        const size_t row_b = DS41_ATTN_HEAD_DIM * sizeof(float);
        for (uint32_t s = 0u; s < 3u; ++s) {
            const float *src_kv = (new_seq_pos == w->verify_pos0)
                ? w->pre_verify_carry_kv[s]
                : (w->verify_state_kv[s] + (size_t)(new_seq_pos - w->verify_pos0 - 1u) * DS41_ATTN_HEAD_DIM);
            const float *src_sc = (new_seq_pos == w->verify_pos0)
                ? w->pre_verify_carry_score[s]
                : (w->verify_state_score[s] + (size_t)(new_seq_pos - w->verify_pos0 - 1u) * DS41_ATTN_HEAD_DIM);
            if (hipMemcpyAsync(w->carry_kv[s], src_kv, row_b, hipMemcpyDeviceToDevice, w->stream) != hipSuccess ||
                hipMemcpyAsync(w->carry_score[s], src_sc, row_b, hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
                set_err(error, error_size, "rollback carry restore failed for stream %u", s);
                return false;
            }
        }
    }

    if (w->capture_dspark_features && w->dspark_feat_pos0 == w->verify_pos0 &&
        w->dspark_hist_d != nullptr && w->dspark_feat_d != nullptr && !w->verify_hist_committed) {
        const uint32_t commit = new_seq_pos - w->verify_pos0;
        if (!copy_linear_to_dspark_ring(w, w->dspark_feat_d, w->verify_pos0, commit, error, error_size)) {
            return false;
        }
        commit_dspark_hist_range(w, w->verify_pos0, commit);
        w->verify_hist_committed = true;
    }

    w->token_history.resize(new_seq_pos);
    w->seq_pos = new_seq_pos;
    if (w->wmma_prefix_valid_to > new_seq_pos) w->wmma_prefix_valid_to = new_seq_pos;
    if (w->capture_dspark_features && w->dspark_feat_pos0 == w->verify_pos0) {
        w->dspark_feat_count = new_seq_pos - w->verify_pos0;
    }
    w->verify_rollback_valid = false;
    return true;
}

extern "C" bool ds41_worker_set_dspark_capture(ds41_worker *w,
                                               bool         enable,
                                               char        *error,
                                               size_t       error_size)
{
    if (!w) { set_err(error, error_size, "null worker"); return false; }
    w->capture_dspark_features = enable;
    if (enable && w->dspark_feat_d == nullptr) {
        const size_t bytes = (size_t)DS41_DSPARK_INJECT_KEEP * DS41_DSPARK_FEAT_DIM * sizeof(float);
        if (hipMalloc(&w->dspark_feat_d, bytes) != hipSuccess) {
            set_err(error, error_size, "hipMalloc dspark_feat_d (%.2f MiB) failed",
                    static_cast<double>(bytes) / (1024.0 * 1024.0));
            w->capture_dspark_features = false;
            return false;
        }
    }
    if (enable && w->dspark_hist_d == nullptr) {
        const size_t hbytes = (size_t)ds41_worker::kDsparkHistCap * DS41_DSPARK_FEAT_DIM * sizeof(float);
        if (hipMalloc(&w->dspark_hist_d, hbytes) != hipSuccess) {
            set_err(error, error_size, "hipMalloc dspark_hist_d (%.2f MiB) failed",
                    static_cast<double>(hbytes) / (1024.0 * 1024.0));
            w->capture_dspark_features = false;
            return false;
        }
        w->dspark_hist_valid_from = 0u;
        w->dspark_hist_valid_to = 0u;
    }
    return true;
}

extern "C" bool ds41_worker_has_dspark_history(const ds41_worker *w,
                                               uint32_t           pos0,
                                               uint32_t           count)
{
    if (!w || !w->capture_dspark_features || !w->dspark_hist_d) return false;
    if (count == 0u) return true;
    if ((pos0 >= w->dspark_hist_valid_from) && (pos0 + count <= w->dspark_hist_valid_to)) return true;
    if (w->boundary_ckpt.valid && !w->boundary_ckpt.dspark_hist.empty() &&
        pos0 >= w->boundary_ckpt.dh_from && pos0 + count <= w->boundary_ckpt.dh_to) {
        return true;
    }
    return false;
}

extern "C" bool ds41_worker_has_dspark_history_live(const ds41_worker *w,
                                                    uint32_t           pos0,
                                                    uint32_t           count)
{
    if (!w || !w->capture_dspark_features || !w->dspark_hist_d) return false;
    if (count == 0u) return true;
    return (pos0 >= w->dspark_hist_valid_from) && (pos0 + count <= w->dspark_hist_valid_to);
}

extern "C" bool ds41_worker_is_device_faulted(const ds41_worker *w)
{
    return w ? w->device_faulted : false;
}

extern "C" const float *ds41_worker_get_dspark_features(const ds41_worker *w,
                                                        uint32_t          *out_pos0,
                                                        uint32_t          *out_count)
{
    if (!w || !w->dspark_feat_d) {
        if (out_pos0) *out_pos0 = 0u;
        if (out_count) *out_count = 0u;
        return nullptr;
    }
    if (out_pos0) *out_pos0 = w->dspark_feat_pos0;
    if (out_count) *out_count = w->dspark_feat_count;
    return w->dspark_feat_d;
}

extern "C" const uint16_t *ds41_worker_get_token_embd_bf16(const ds41_worker *w)
{
    return w ? w->token_embd_bf16 : nullptr;
}

extern "C" void *ds41_worker_get_stream(const ds41_worker *w)
{
    return w ? static_cast<void *>(w->stream) : nullptr;
}

struct ds41_prefill_chunk_plan {
    const uint32_t *tids_ptr;
    const float    *embd_ptr;
    uint32_t        pos0;
    uint32_t        T;
    uint32_t        stop_after_raw_layer;
    bool            is_last;
    uint32_t        f_src;
    uint32_t        f_dst;
    uint32_t        f_cnt;
};

struct ds41_prefill_cursor {
    std::vector<ds41_prefill_span>       spans;
    std::vector<ds41_prefill_chunk_plan> plan;
    uint32_t                             start_pos = 0u;
    size_t                               n_prompt = 0u;
    size_t                               keep_n = 0u;
    size_t                               keep_start = 0u;
    bool                                 any_image_span = false;
    bool                                 want_last_logits = false;
    bool                                 touched_dspark_feat = false;
    size_t                               next_ci = 0u;
    size_t                               tokens_done = 0u;
};

static uint32_t cursor_token_at_global(const ds41_worker         *w,
                                       const ds41_prefill_cursor *cur,
                                       uint32_t                   abs_pos)
{
    if (abs_pos < cur->start_pos) {
        return (abs_pos < w->token_history.size()) ? w->token_history[abs_pos] : UINT32_MAX;
    }
    size_t rel = abs_pos - cur->start_pos;
    for (size_t si = 0u; si < cur->spans.size(); ++si) {
        if (rel < cur->spans[si].n_tokens) {
            return cur->spans[si].token_ids ? cur->spans[si].token_ids[rel] : UINT32_MAX;
        }
        rel -= cur->spans[si].n_tokens;
    }
    return UINT32_MAX;
}

extern "C" bool ds41_worker_prefill_begin(ds41_worker             *w,
                                          const ds41_prefill_span *spans,
                                          size_t                   n_spans,
                                          bool                     want_last_logits,
                                          ds41_prefill_cursor    **out_cursor,
                                          char                    *error,
                                          size_t                   error_size)
{
    if (!w || !spans || n_spans == 0u || !out_cursor) {
        set_err(error, error_size, "invalid prefill_begin arguments");
        return false;
    }
    *out_cursor = nullptr;

    size_t n_prompt = 0u;
    bool any_image_span = false;
    for (size_t si = 0u; si < n_spans; ++si) {
        if (spans[si].n_tokens == 0u) continue;
        if ((spans[si].token_ids == nullptr) == (spans[si].embd_f32 == nullptr)) {
            set_err(error, error_size, "prefill span %zu must set exactly one of token_ids or embd_f32", si);
            return false;
        }
        if (spans[si].embd_f32 != nullptr) any_image_span = true;
        n_prompt += spans[si].n_tokens;
    }
    if (n_prompt == 0u) {
        set_err(error, error_size, "empty prefill_spans");
        return false;
    }
    if ((size_t)w->seq_pos + n_prompt > (size_t)w->max_context) {
        set_err(error, error_size, "prefill %u+%zu exceeds max_context %u",
                w->seq_pos, n_prompt, w->max_context);
        return false;
    }

    ds41_prefill_cursor *cur = new (std::nothrow) ds41_prefill_cursor();
    if (!cur) {
        set_err(error, error_size, "OOM allocating ds41_prefill_cursor");
        return false;
    }
    cur->spans.assign(spans, spans + n_spans);
    cur->start_pos = w->seq_pos;
    cur->n_prompt = n_prompt;
    cur->any_image_span = any_image_span;
    cur->want_last_logits = want_last_logits;
    cur->keep_n = (w->capture_dspark_features && w->dspark_feat_d != nullptr)
        ? ((n_prompt < DS41_DSPARK_INJECT_KEEP) ? n_prompt : DS41_DSPARK_INJECT_KEEP)
        : 0u;
    cur->keep_start = n_prompt - cur->keep_n;

    /* Keep original chunk_cap on mixed image prompts until vision tiling parity is separately qualified. */
    const uint32_t eff_tail_cap = (!any_image_span && w->tail_chunk_cap > 0u) ? w->tail_chunk_cap : w->chunk_cap;
    const bool allow_yoco = w->enable_yoco_tail_skip &&
        ((cur->start_pos == 0u) || (w->enable_yoco_append_skip && !any_image_span));
    const size_t skip_end = allow_yoco
        ? ds41_yoco_compute_append_skip_len(cur->start_pos, n_prompt, w->chunk_cap, eff_tail_cap, true)
        : 0u;
    const size_t total_tail = (skip_end > 0u) ? (n_prompt - skip_end) : 0u;
    const bool use_staircase = w->enable_yoco_tail_staircase && !any_image_span &&
                               (skip_end > 0u) && (total_tail >= DS41_YOCO_TAIL_CONE);

    size_t global_off = 0u;
    for (size_t si = 0u; si < n_spans; ++si) {
        const ds41_prefill_span &sp = spans[si];
        size_t local_off = 0u;
        while (local_off < sp.n_tokens) {
            const bool in_skip = (global_off < skip_end);
            const uint32_t cap_here = (!in_skip && skip_end > 0u) ? eff_tail_cap : w->chunk_cap;
            size_t rem_span = sp.n_tokens - local_off;
            if (in_skip && global_off + rem_span > skip_end) {
                rem_span = skip_end - global_off;
            }
            const uint32_t T = static_cast<uint32_t>((rem_span > cap_here) ? cap_here : rem_span);
            const bool is_last = (global_off + T == n_prompt);
            uint32_t stop_layer = DS41_LAYER_COUNT;
            if (in_skip) {
                stop_layer = DS41_YOCO_TAIL_FIRST;
            } else if (use_staircase && !is_last) {
                const size_t rel_end = (global_off + T) - skip_end;
                stop_layer = ds41_yoco_staircase_stop_layer(rel_end, total_tail);
            }
            uint32_t f_src = 0u, f_dst = 0u, f_cnt = 0u;
            if (stop_layer == DS41_LAYER_COUNT && cur->keep_n > 0u && global_off + T > cur->keep_start) {
                const size_t ov0 = (global_off > cur->keep_start) ? global_off : cur->keep_start;
                f_src = static_cast<uint32_t>(ov0 - global_off);
                f_dst = static_cast<uint32_t>(ov0 - cur->keep_start);
                f_cnt = static_cast<uint32_t>((global_off + T) - ov0);
            }
            const uint32_t *tids_ptr = sp.token_ids ? (sp.token_ids + local_off) : nullptr;
            const float    *embd_ptr = sp.embd_f32  ? (sp.embd_f32 + local_off * DS41_HIDDEN_SIZE) : nullptr;
            cur->plan.push_back({ tids_ptr, embd_ptr, cur->start_pos + static_cast<uint32_t>(global_off),
                                  T, stop_layer, is_last, f_src, f_dst, f_cnt });
            local_off += T;
            global_off += T;
        }
    }

    w->boundary_ckpt.clear();
    join_and_invalidate_all_engram(w);
    *out_cursor = cur;
    return true;
}

extern "C" bool ds41_worker_prefill_step_chunk(ds41_worker         *w,
                                               ds41_prefill_cursor *cur,
                                               bool                 allow_engram_lookahead,
                                               uint32_t            *out_first_token,
                                               float               *out_first_logit,
                                               float               *out_last_logits_f32_opt,
                                               bool                *out_done,
                                               bool                *out_safe_to_preempt,
                                               ds41_step_stats     *stats,
                                               char                *error,
                                               size_t               error_size)
{
    if (!w || !cur || cur->next_ci >= cur->plan.size()) {
        set_err(error, error_size, "invalid prefill_step_chunk state");
        return false;
    }
    const size_t ci = cur->next_ci;
    const ds41_prefill_chunk_plan &cp = cur->plan[ci];
    if (w->seq_pos != cp.pos0) {
        set_err(error, error_size, "prefill_step_chunk pos mismatch (worker=%u expected=%u)",
                w->seq_pos, cp.pos0);
        return false;
    }

    const bool want_logits = cp.is_last &&
        (cur->want_last_logits || out_first_token != nullptr || out_last_logits_f32_opt != nullptr);
    EngramLookaheadDesc next_desc{};
    const EngramLookaheadDesc *next_ptr = nullptr;
    if (allow_engram_lookahead && ci + 1u < cur->plan.size() &&
        cur->plan[ci + 1u].tids_ptr != nullptr && cur->plan[ci + 1u].T > 0u) {
        const ds41_prefill_chunk_plan &np = cur->plan[ci + 1u];
        next_desc.token_ids = np.tids_ptr;
        next_desc.pos0 = np.pos0;
        next_desc.T = np.T;
        const uint32_t pn = (np.pos0 < 3u) ? np.pos0 : 3u;
        for (uint32_t j = 0u; j < pn; ++j) {
            next_desc.prev3[j] = cursor_token_at_global(w, cur, np.pos0 - pn + j);
        }
        next_desc.prev3_len = pn;
        next_ptr = &next_desc;
    }

    if (!step_chunk_internal(w, cp.tids_ptr, cp.embd_ptr, cp.T, cp.stop_after_raw_layer, false, want_logits, false,
                             cp.is_last ? out_last_logits_f32_opt : nullptr,
                             cp.f_src, cp.f_dst, cp.f_cnt, stats, error, error_size,
                             static_cast<uint32_t>(ci & 1u), next_ptr)) {
        join_and_invalidate_all_engram(w);
        return false;
    }

    if (cp.f_cnt > 0u) cur->touched_dspark_feat = true;
    cur->next_ci = ci + 1u;
    cur->tokens_done += cp.T;
    const bool done = (cur->next_ci >= cur->plan.size());

    if (done) {
        join_and_invalidate_all_engram(w);
        if (w->capture_dspark_features && w->dspark_feat_d != nullptr) {
            const uint32_t want_cnt = (w->seq_pos < DS41_DSPARK_INJECT_KEEP) ? w->seq_pos : DS41_DSPARK_INJECT_KEEP;
            const uint32_t want_pos0 = w->seq_pos - want_cnt;
            if (!cur->any_image_span && w->dspark_hist_d != nullptr && want_cnt > 0u &&
                ds41_worker_has_dspark_history(w, want_pos0, want_cnt)) {
                if (!copy_dspark_ring_to_linear(w, w->dspark_feat_d, want_pos0, want_cnt, error, error_size)) {
                    return false;
                }
                w->dspark_feat_pos0 = want_pos0;
                w->dspark_feat_count = want_cnt;
            } else if (cur->keep_n > 0u) {
                w->dspark_feat_pos0 = cur->start_pos + static_cast<uint32_t>(cur->keep_start);
                w->dspark_feat_count = static_cast<uint32_t>(cur->keep_n);
            }
        }
        if (out_first_token) *out_first_token = w->argmax_id_h[0];
        if (out_first_logit) *out_first_logit = w->argmax_val_h[0];
    }

    if (out_done) *out_done = done;
    if (out_safe_to_preempt) {
        *out_safe_to_preempt = !done && (!cur->any_image_span || !cur->touched_dspark_feat);
    }
    return true;
}

extern "C" void ds41_worker_prefill_yield(ds41_worker *w)
{
    if (!w) return;
    join_and_invalidate_all_engram(w);
}

extern "C" uint32_t ds41_prefill_cursor_total_chunks(const ds41_prefill_cursor *cur)
{
    return cur ? static_cast<uint32_t>(cur->plan.size()) : 0u;
}

extern "C" uint32_t ds41_prefill_cursor_done_chunks(const ds41_prefill_cursor *cur)
{
    return cur ? static_cast<uint32_t>(cur->next_ci) : 0u;
}

extern "C" size_t ds41_prefill_cursor_remaining_tokens(const ds41_prefill_cursor *cur)
{
    if (!cur || cur->tokens_done >= cur->n_prompt) return 0u;
    return cur->n_prompt - cur->tokens_done;
}

extern "C" void ds41_prefill_cursor_destroy(ds41_prefill_cursor *cur)
{
    delete cur;
}

extern "C" bool ds41_worker_prefill_spans(ds41_worker             *w,
                                          const ds41_prefill_span *spans,
                                          size_t                   n_spans,
                                          uint32_t                *out_first_token,
                                          float                   *out_first_logit,
                                          float                   *out_last_logits_f32_opt,
                                          ds41_step_stats         *stats,
                                          char                    *error,
                                          size_t                   error_size)
{
    if (stats) memset(stats, 0, sizeof(*stats));
    ds41_prefill_cursor *cur = nullptr;
    const bool want_logits = (out_first_token != nullptr || out_last_logits_f32_opt != nullptr);
    if (!ds41_worker_prefill_begin(w, spans, n_spans, want_logits, &cur, error, error_size)) {
        return false;
    }
    bool done = false;
    while (!done) {
        if (!ds41_worker_prefill_step_chunk(w, cur, true, out_first_token, out_first_logit,
                                            out_last_logits_f32_opt, &done, nullptr, stats,
                                            error, error_size)) {
            ds41_prefill_cursor_destroy(cur);
            return false;
        }
    }
    ds41_prefill_cursor_destroy(cur);
    return true;
}

extern "C" bool ds41_worker_prefill_chunk_logits(ds41_worker     *w,
                                                 const uint32_t  *token_ids,
                                                 uint32_t         T,
                                                 float           *out_all_logits_f32,
                                                 ds41_step_stats *stats,
                                                 char            *error,
                                                 size_t           error_size)
{
    if (!w || !token_ids || T == 0u || !out_all_logits_f32) {
        set_err(error, error_size, "invalid prefill_chunk_logits arguments");
        return false;
    }
    return step_chunk_internal(w, token_ids, nullptr, T, DS41_LAYER_COUNT, false, true, true,
                               out_all_logits_f32, 0u, 0u, 0u, stats, error, error_size);
}

extern "C" bool ds41_worker_prefill(ds41_worker     *w,
                                    const uint32_t  *prompt_ids,
                                    size_t           n_prompt,
                                    uint32_t        *out_first_token,
                                    float           *out_first_logit,
                                    float           *out_last_logits_f32_opt,
                                    ds41_step_stats *stats,
                                    char            *error,
                                    size_t           error_size)
{
    if (!w || !prompt_ids || n_prompt == 0u) {
        set_err(error, error_size, "invalid prefill arguments");
        return false;
    }
    const ds41_prefill_span sp = { prompt_ids, nullptr, n_prompt };
    return ds41_worker_prefill_spans(w, &sp, 1u, out_first_token, out_first_logit,
                                     out_last_logits_f32_opt, stats, error, error_size);
}

static inline uint32_t ds41_oldest_valid_raw_row(const ds41_worker *w)
{
    const uint32_t from_cur = (w->seq_pos > kRawRingCap) ? (w->seq_pos - kRawRingCap) : 0u;
    return (w->raw_ring_valid_from > from_cur) ? w->raw_ring_valid_from : from_cur;
}

static bool live_can_truncate_raw(const ds41_worker *w, uint32_t new_seq_pos)
{
    if (!w) return false;
    if (new_seq_pos == 0u || new_seq_pos > w->seq_pos) return false;
    if ((new_seq_pos & 1u) != 0u) return false; /* even boundary -> zero ratio-2 carry needed! */
    const uint32_t swa_first_needed =
        (new_seq_pos > DS41_ATTN_SWA_WINDOW) ? (new_seq_pos - DS41_ATTN_SWA_WINDOW) : 0u;
    const uint32_t ring_floor = ds41_oldest_valid_raw_row(w);
    if (ring_floor > 0u && swa_first_needed < ring_floor) return false;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        const uint32_t layer_floor = (w->raw_valid_from[l] > ring_floor) ? w->raw_valid_from[l] : ring_floor;
        if (layer_floor > 0u && swa_first_needed < layer_floor) {
            return false;
        }
    }
    return true;
}

static bool ckpt_can_truncate_raw(const ds41_worker *w, uint32_t new_seq_pos)
{
    if (!w || !w->boundary_ckpt.valid) return false;
    const auto &ck = w->boundary_ckpt;
    if (new_seq_pos == 0u || (new_seq_pos & 1u) != 0u) return false;
    if (new_seq_pos > ck.pos || ck.pos > w->seq_pos || w->token_history.size() < ck.pos) return false;
    const uint32_t swa_first_needed =
        (new_seq_pos > DS41_ATTN_SWA_WINDOW) ? (new_seq_pos - DS41_ATTN_SWA_WINDOW) : 0u;
    if (ck.raw_from > 0u && swa_first_needed < ck.raw_from) return false;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        const uint32_t layer_floor = (ck.raw_valid_from[l] > ck.raw_from) ? ck.raw_valid_from[l] : ck.raw_from;
        if (layer_floor > 0u && swa_first_needed < layer_floor) return false;
    }
    return true;
}

extern "C" bool ds41_worker_save_boundary_checkpoint(ds41_worker *w,
                                                     uint32_t     pos,
                                                     uint32_t     max_raw_rows,
                                                     char        *error,
                                                     size_t       error_size)
{
    if (!w) {
        set_err(error, error_size, "null worker in save_boundary_checkpoint");
        return false;
    }
    if (w->device_faulted) {
        set_err(error, error_size, "worker already in device-faulted state");
        return false;
    }
    const uint32_t target = (pos == 0u) ? (w->wmma_prefix_valid_to & ~1u) : pos;
    if (target < 2u || (target & 1u) != 0u || target > w->seq_pos || !live_can_truncate_raw(w, target)) {
        set_err(error, error_size, "cannot checkpoint boundary pos=%u (seq_pos=%u, wmma=%u)",
                target, w->seq_pos, w->wmma_prefix_valid_to);
        return false;
    }

    const uint32_t raw_cap = (max_raw_rows == 0u)
        ? 256u
        : ((max_raw_rows < DS41_ATTN_SWA_WINDOW) ? DS41_ATTN_SWA_WINDOW
                                                 : ((max_raw_rows > kRawRingCap) ? kRawRingCap : max_raw_rows));
    const uint32_t oldest_valid = ds41_oldest_valid_raw_row(w);
    uint32_t raw_from = (target > raw_cap) ? (target - raw_cap) : 0u;
    if (raw_from < oldest_valid) raw_from = oldest_valid;
    const uint32_t raw_count = target - raw_from;

    ds41_worker::BoundaryCheckpoint next_ck{};
    next_ck.pos = target;
    next_ck.yoco_valid_from = w->yoco_valid_from;
    next_ck.raw_from = raw_from;
    next_ck.raw_count = raw_count;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        next_ck.raw_valid_from[l] = (w->raw_valid_from[l] > raw_from) ? w->raw_valid_from[l] : raw_from;
    }

    if (raw_count > 0u) {
        const size_t layer_elems = (size_t)raw_count * DS41_ATTN_HEAD_DIM;
        try {
            next_ck.raw_kv_layers.resize((size_t)DS41_LAYER_COUNT * layer_elems);
        } catch (const std::bad_alloc &) {
            set_err(error, error_size, "boundary_ckpt host raw_kv allocation failed");
            return false;
        }
        const uint32_t start_slot = raw_from % kRawRingCap;
        const uint32_t first = (raw_count <= (kRawRingCap - start_slot)) ? raw_count : (kRawRingCap - start_slot);
        const uint32_t second = raw_count - first;
        const size_t row_b = (size_t)DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
        for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
            uint16_t *dst = next_ck.raw_kv_layers.data() + (size_t)l * layer_elems;
            if (hipMemcpyAsync(dst, w->raw_kv_ring[l] + (size_t)start_slot * DS41_ATTN_HEAD_DIM,
                               (size_t)first * row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                w->device_faulted = true;
                set_err(error, error_size, "boundary_ckpt raw_kv[%u] part1 D2H failed", l);
                return false;
            }
            if (second > 0u && hipMemcpyAsync(dst + (size_t)first * DS41_ATTN_HEAD_DIM, w->raw_kv_ring[l],
                                              (size_t)second * row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                w->device_faulted = true;
                set_err(error, error_size, "boundary_ckpt raw_kv[%u] part2 D2H failed", l);
                return false;
            }
        }
    }

    if (w->capture_dspark_features && w->dspark_hist_d != nullptr &&
        w->dspark_hist_valid_to > w->dspark_hist_valid_from) {
        const uint32_t dh_cap = (raw_cap > DS41_DSPARK_INJECT_KEEP) ? raw_cap : DS41_DSPARK_INJECT_KEEP;
        const uint32_t dh_to = (target < w->dspark_hist_valid_to) ? target : w->dspark_hist_valid_to;
        if (dh_to > w->dspark_hist_valid_from) {
            uint32_t dh_from = (dh_to > dh_cap) ? (dh_to - dh_cap) : 0u;
            if (dh_from < w->dspark_hist_valid_from) dh_from = w->dspark_hist_valid_from;
            const uint32_t dh_cnt = dh_to - dh_from;
            if (dh_cnt > 0u) {
                next_ck.dh_from = dh_from;
                next_ck.dh_to = dh_to;
                try {
                    next_ck.dspark_hist.resize((size_t)dh_cnt * DS41_DSPARK_FEAT_DIM);
                } catch (const std::bad_alloc &) {
                    set_err(error, error_size, "boundary_ckpt host dspark_hist allocation failed");
                    return false;
                }
                const uint32_t start_slot = dh_from % ds41_worker::kDsparkHistCap;
                const uint32_t first = (dh_cnt <= (ds41_worker::kDsparkHistCap - start_slot))
                    ? dh_cnt : (ds41_worker::kDsparkHistCap - start_slot);
                const uint32_t second = dh_cnt - first;
                const size_t feat_row_b = (size_t)DS41_DSPARK_FEAT_DIM * sizeof(float);
                if (hipMemcpyAsync(next_ck.dspark_hist.data(),
                                   w->dspark_hist_d + (size_t)start_slot * DS41_DSPARK_FEAT_DIM,
                                   (size_t)first * feat_row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                    w->device_faulted = true;
                    set_err(error, error_size, "boundary_ckpt dspark_hist part1 D2H failed");
                    return false;
                }
                if (second > 0u && hipMemcpyAsync(next_ck.dspark_hist.data() + (size_t)first * DS41_DSPARK_FEAT_DIM,
                                                  w->dspark_hist_d,
                                                  (size_t)second * feat_row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                    w->device_faulted = true;
                    set_err(error, error_size, "boundary_ckpt dspark_hist part2 D2H failed");
                    return false;
                }
            }
        }
    }

    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        w->device_faulted = true;
        set_err(error, error_size, "boundary_ckpt stream sync failed");
        return false;
    }
    next_ck.valid = true;
    w->boundary_ckpt = std::move(next_ck);
    return true;
}

struct ds41_boundary_checkpoint {
    ds41_worker::BoundaryCheckpoint ck;
};

extern "C" void ds41_worker_clear_boundary_checkpoint(ds41_worker *w)
{
    if (w) w->boundary_ckpt.clear();
}

extern "C" bool ds41_worker_has_boundary_checkpoint(const ds41_worker *w, uint32_t *out_pos)
{
    if (!w || !w->boundary_ckpt.valid) {
        if (out_pos) *out_pos = 0u;
        return false;
    }
    if (out_pos) *out_pos = w->boundary_ckpt.pos;
    return true;
}

extern "C" bool ds41_worker_detach_boundary_checkpoint(ds41_worker               *w,
                                                       ds41_boundary_checkpoint **out)
{
    if (!out) return false;
    *out = nullptr;
    if (!w || !w->boundary_ckpt.valid) return false;
    ds41_boundary_checkpoint *p = new (std::nothrow) ds41_boundary_checkpoint();
    if (!p) return false;
    p->ck = std::move(w->boundary_ckpt);
    w->boundary_ckpt.clear();
    *out = p;
    return true;
}

extern "C" void ds41_worker_attach_boundary_checkpoint(ds41_worker              *w,
                                                       ds41_boundary_checkpoint *ckpt)
{
    if (!ckpt) return;
    if (w && ckpt->ck.valid) {
        w->boundary_ckpt = std::move(ckpt->ck);
    }
    delete ckpt;
}

extern "C" void ds41_boundary_checkpoint_destroy(ds41_boundary_checkpoint *ckpt)
{
    delete ckpt;
}

extern "C" ds41_boundary_checkpoint *ds41_boundary_checkpoint_clone(const ds41_boundary_checkpoint *ckpt)
{
    if (!ckpt || !ckpt->ck.valid) return nullptr;
    try {
        return new ds41_boundary_checkpoint(*ckpt);
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

extern "C" size_t ds41_boundary_checkpoint_bytes(const ds41_boundary_checkpoint *ckpt)
{
    if (!ckpt || !ckpt->ck.valid) return 0u;
    return sizeof(ds41_boundary_checkpoint) +
           ckpt->ck.raw_kv_layers.size() * sizeof(uint16_t) +
           ckpt->ck.dspark_hist.size() * sizeof(float);
}

extern "C" bool ds41_worker_can_truncate(const ds41_worker *w, uint32_t new_seq_pos)
{
    if (!w) return false;
    return live_can_truncate_raw(w, new_seq_pos) || ckpt_can_truncate_raw(w, new_seq_pos);
}

extern "C" bool ds41_worker_can_truncate_live(const ds41_worker *w, uint32_t new_seq_pos)
{
    if (!w) return false;
    return live_can_truncate_raw(w, new_seq_pos);
}

extern "C" bool ds41_worker_truncate(ds41_worker *w, uint32_t new_seq_pos, char *error, size_t error_size)
{
    if (!w) {
        set_err(error, error_size, "null worker in truncate");
        return false;
    }
    if (w->device_faulted) {
        set_err(error, error_size, "worker already in device-faulted state");
        return false;
    }
    const bool live_ok = live_can_truncate_raw(w, new_seq_pos);
    const bool ckpt_ok = ckpt_can_truncate_raw(w, new_seq_pos);
    if (!live_ok && !ckpt_ok) {
        set_err(error, error_size, "cannot truncate DS4.1 worker from %u to %u",
                w->seq_pos, new_seq_pos);
        return false;
    }
    join_and_invalidate_all_engram(w);
    if (!drain_all_pf_io(w, error, error_size)) {
        w->device_faulted = true;
        return false;
    }

    /* Prefer a valid boundary checkpoint not only when the live 2048-row raw ring wrapped past
     * the minimum 128-row SWA window, but also when the live ring partially wrapped (e.g. 1793..1920
     * decode rows past boundary) so the checkpoint retains strictly deeper raw history without
     * regressing any per-layer validity floor. Otherwise parking at the boundary would clear the
     * richer checkpoint and lose edited-return reuse. */
    bool use_ckpt_raw = false;
    if (ckpt_ok) {
        if (!live_ok) {
            use_ckpt_raw = true;
        } else {
            const auto &ck = w->boundary_ckpt;
            const uint32_t live_floor = ds41_oldest_valid_raw_row(w);
            if (ck.raw_from < live_floor) {
                bool no_layer_regression = true;
                for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
                    const uint32_t lf = (w->raw_valid_from[l] > live_floor) ? w->raw_valid_from[l] : live_floor;
                    const uint32_t cf = (ck.raw_valid_from[l] > ck.raw_from) ? ck.raw_valid_from[l] : ck.raw_from;
                    if (cf > lf) {
                        no_layer_regression = false;
                        break;
                    }
                }
                if (no_layer_regression) use_ckpt_raw = true;
            }
        }
    }

    bool did_h2d = false;
    if (use_ckpt_raw) {
        /* Restore lightweight boundary checkpoint rows [ck.raw_from .. new_seq_pos). */
        const auto &ck = w->boundary_ckpt;
        const uint32_t restore_count =
            (new_seq_pos > ck.raw_from)
                ? (((new_seq_pos - ck.raw_from) < ck.raw_count) ? (new_seq_pos - ck.raw_from) : ck.raw_count)
                : 0u;
        if (restore_count > 0u) {
            const size_t layer_elems = (size_t)ck.raw_count * DS41_ATTN_HEAD_DIM;
            const uint32_t start_slot = ck.raw_from % kRawRingCap;
            const uint32_t first = (restore_count <= (kRawRingCap - start_slot))
                ? restore_count : (kRawRingCap - start_slot);
            const uint32_t second = restore_count - first;
            const size_t row_b = (size_t)DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
            for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
                const uint16_t *src = ck.raw_kv_layers.data() + (size_t)l * layer_elems;
                if (hipMemcpyAsync(w->raw_kv_ring[l] + (size_t)start_slot * DS41_ATTN_HEAD_DIM, src,
                                   (size_t)first * row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                    w->device_faulted = true;
                    set_err(error, error_size, "truncate boundary_ckpt raw_kv[%u] part1 H2D failed", l);
                    return false;
                }
                if (second > 0u && hipMemcpyAsync(w->raw_kv_ring[l], src + (size_t)first * DS41_ATTN_HEAD_DIM,
                                                  (size_t)second * row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                    w->device_faulted = true;
                    set_err(error, error_size, "truncate boundary_ckpt raw_kv[%u] part2 H2D failed", l);
                    return false;
                }
            }
            did_h2d = true;
        }
        w->raw_ring_valid_from = ck.raw_from;
        memcpy(w->raw_valid_from, ck.raw_valid_from, sizeof(w->raw_valid_from));
        w->yoco_valid_from = ck.yoco_valid_from;
    } else {
        /* Preserve monotone raw ring overwrite bound across live truncation. */
        const uint32_t ring_floor = ds41_oldest_valid_raw_row(w);
        if (ring_floor > w->raw_ring_valid_from) w->raw_ring_valid_from = ring_floor;
    }

    /* Restore DSpark history tail from boundary checkpoint whenever live DSpark ring wrapped past it. */
    bool restored_dspark = false;
    if (w->capture_dspark_features && w->dspark_hist_d != nullptr &&
        w->boundary_ckpt.valid && !w->boundary_ckpt.dspark_hist.empty() &&
        new_seq_pos > w->boundary_ckpt.dh_from) {
        const auto &ck = w->boundary_ckpt;
        const uint32_t ck_end = (new_seq_pos < ck.dh_to) ? new_seq_pos : ck.dh_to;
        const bool need_dspark_restore = use_ckpt_raw ||
            (w->dspark_hist_valid_from > ck.dh_from) ||
            (w->dspark_hist_valid_to < ck_end);
        if (need_dspark_restore && ck_end > ck.dh_from) {
            const uint32_t dh_cnt = ck_end - ck.dh_from;
            const uint32_t start_slot = ck.dh_from % ds41_worker::kDsparkHistCap;
            const uint32_t first = (dh_cnt <= (ds41_worker::kDsparkHistCap - start_slot))
                ? dh_cnt : (ds41_worker::kDsparkHistCap - start_slot);
            const uint32_t second = dh_cnt - first;
            const size_t feat_row_b = (size_t)DS41_DSPARK_FEAT_DIM * sizeof(float);
            if (hipMemcpyAsync(w->dspark_hist_d + (size_t)start_slot * DS41_DSPARK_FEAT_DIM,
                               ck.dspark_hist.data(),
                               (size_t)first * feat_row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                w->device_faulted = true;
                set_err(error, error_size, "truncate boundary_ckpt dspark_hist part1 H2D failed");
                return false;
            }
            if (second > 0u && hipMemcpyAsync(w->dspark_hist_d,
                                              ck.dspark_hist.data() + (size_t)first * DS41_DSPARK_FEAT_DIM,
                                              (size_t)second * feat_row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                w->device_faulted = true;
                set_err(error, error_size, "truncate boundary_ckpt dspark_hist part2 H2D failed");
                return false;
            }
            w->dspark_hist_valid_from = ck.dh_from;
            w->dspark_hist_valid_to = ck_end;
            restored_dspark = true;
            did_h2d = true;
        }
    }

    if (did_h2d && hipStreamSynchronize(w->stream) != hipSuccess) {
        w->device_faulted = true;
        set_err(error, error_size, "truncate boundary_ckpt stream sync failed");
        return false;
    }

    w->seq_pos = new_seq_pos;
    if (w->wmma_prefix_valid_to > new_seq_pos) w->wmma_prefix_valid_to = new_seq_pos;
    w->token_history.resize(new_seq_pos);
    w->verify_pos0 = 0u;
    w->verify_B = 0u;
    w->verify_rollback_valid = false;
    w->verify_hist_committed = false;
    w->dspark_feat_pos0 = 0u;
    w->dspark_feat_count = 0u;
    if (!restored_dspark) {
        if (w->dspark_hist_valid_to > new_seq_pos) w->dspark_hist_valid_to = new_seq_pos;
        if (w->dspark_hist_valid_from > w->dspark_hist_valid_to) w->dspark_hist_valid_from = w->dspark_hist_valid_to;
    }
    w->boundary_ckpt.clear();
    return true;
}

extern "C" bool ds41_worker_save_snapshot(const ds41_worker      *w,
                                          uint32_t                max_raw_rows,
                                          ds41_session_snapshot **out,
                                          char                   *error,
                                          size_t                  error_size)
{
    if (!w || !out) {
        set_err(error, error_size, "invalid save_snapshot arguments");
        return false;
    }
    *out = nullptr;
    if (w->device_faulted) {
        set_err(error, error_size, "worker already in device-faulted state");
        return false;
    }
    if (w->seq_pos == 0u || w->token_history.size() != w->seq_pos) {
        set_err(error, error_size, "cannot snapshot empty or inconsistent worker state (seq_pos=%u)", w->seq_pos);
        return false;
    }

    const uint32_t save_cap = (max_raw_rows == 0u)
        ? 512u
        : ((max_raw_rows < 256u) ? 256u : ((max_raw_rows > kRawRingCap) ? kRawRingCap : max_raw_rows));
    const uint32_t oldest_valid = ds41_oldest_valid_raw_row(w);
    uint32_t raw_from = (w->seq_pos > save_cap) ? (w->seq_pos - save_cap) : 0u;
    if (raw_from < oldest_valid) raw_from = oldest_valid;
    const uint32_t raw_count = w->seq_pos - raw_from;

    uint32_t dh_from = 0u, dh_to = 0u;
    if (w->capture_dspark_features && w->dspark_hist_d != nullptr &&
        w->dspark_hist_valid_to > w->dspark_hist_valid_from) {
        dh_to = w->dspark_hist_valid_to;
        dh_from = (dh_to > save_cap) ? (dh_to - save_cap) : 0u;
        if (dh_from < w->dspark_hist_valid_from) dh_from = w->dspark_hist_valid_from;
    }

    ds41_session_snapshot *s = ds41_session_snapshot_alloc(
        w->compact_kv, w->seq_pos, raw_from, raw_count, dh_from, dh_to, error, error_size);
    if (!s) return false;

    s->wmma_prefix_valid_to = w->wmma_prefix_valid_to;
    s->yoco_valid_from = w->yoco_valid_from;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        s->raw_valid_from[l] = (w->raw_valid_from[l] > raw_from) ? w->raw_valid_from[l] : raw_from;
    }
    memcpy(s->token_history, w->token_history.data(), (size_t)w->seq_pos * sizeof(uint32_t));

    /* 1. Copy compressed KV & indexer keys [0..n_rows) for all 4 YOCO KV sources. */
    for (uint32_t k = 0u; k < DS41_KV_SOURCE_COUNT; ++k) {
        const size_t kv_b = s->comp_kv_bytes[k];
        const size_t ik_b = s->idx_k_bytes[k];
        if (kv_b > 0u && hipMemcpyAsync(s->comp_kv[k], w->comp_kv[k], kv_b,
                                        hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            w->device_faulted = true;
            ds41_session_snapshot_destroy(s);
            set_err(error, error_size, "save_snapshot comp_kv[%u] D2H failed", k);
            return false;
        }
        if (ik_b > 0u && hipMemcpyAsync(s->idx_k[k], w->idx_k[k], ik_b,
                                        hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            w->device_faulted = true;
            ds41_session_snapshot_destroy(s);
            set_err(error, error_size, "save_snapshot idx_k[%u] D2H failed", k);
            return false;
        }
    }

    /* 2. Copy trailing raw SWA ring rows [raw_from .. seq_pos) across all 40 layers. */
    if (raw_count > 0u) {
        const size_t layer_elems = (size_t)raw_count * DS41_ATTN_HEAD_DIM;
        const uint32_t start_slot = raw_from % kRawRingCap;
        const uint32_t first = (raw_count <= (kRawRingCap - start_slot)) ? raw_count : (kRawRingCap - start_slot);
        const uint32_t second = raw_count - first;
        const size_t row_b = (size_t)DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
        for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
            uint16_t *dst = s->raw_kv_layers + (size_t)l * layer_elems;
            if (hipMemcpyAsync(dst, w->raw_kv_ring[l] + (size_t)start_slot * DS41_ATTN_HEAD_DIM,
                               (size_t)first * row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                w->device_faulted = true;
                ds41_session_snapshot_destroy(s);
                set_err(error, error_size, "save_snapshot raw_kv[%u] part1 D2H failed", l);
                return false;
            }
            if (second > 0u && hipMemcpyAsync(dst + (size_t)first * DS41_ATTN_HEAD_DIM, w->raw_kv_ring[l],
                                              (size_t)second * row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                w->device_faulted = true;
                ds41_session_snapshot_destroy(s);
                set_err(error, error_size, "save_snapshot raw_kv[%u] part2 D2H failed", l);
                return false;
            }
        }
    }

    /* 3. Copy ratio-2 compressor carry vectors (12 KiB). */
    const size_t carry_b = (size_t)DS41_ATTN_HEAD_DIM * sizeof(float);
    for (uint32_t c = 0u; c < 3u; ++c) {
        if (hipMemcpyAsync(s->carry_kv[c], w->carry_kv[c], carry_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess ||
            hipMemcpyAsync(s->carry_score[c], w->carry_score[c], carry_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            w->device_faulted = true;
            ds41_session_snapshot_destroy(s);
            set_err(error, error_size, "save_snapshot carry[%u] D2H failed", c);
            return false;
        }
    }

    /* 4. Copy committed DSpark L37/38/39 feature history [dh_from .. dh_to) if captured. */
    if (dh_to > dh_from && s->dspark_hist != nullptr) {
        const uint32_t dh_cnt = dh_to - dh_from;
        const uint32_t start_slot = dh_from % ds41_worker::kDsparkHistCap;
        const uint32_t first = (dh_cnt <= (ds41_worker::kDsparkHistCap - start_slot))
            ? dh_cnt : (ds41_worker::kDsparkHistCap - start_slot);
        const uint32_t second = dh_cnt - first;
        const size_t feat_row_b = (size_t)DS41_DSPARK_FEAT_DIM * sizeof(float);
        if (hipMemcpyAsync(s->dspark_hist,
                           w->dspark_hist_d + (size_t)start_slot * DS41_DSPARK_FEAT_DIM,
                           (size_t)first * feat_row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            w->device_faulted = true;
            ds41_session_snapshot_destroy(s);
            set_err(error, error_size, "save_snapshot dspark_hist part1 D2H failed");
            return false;
        }
        if (second > 0u && hipMemcpyAsync(s->dspark_hist + (size_t)first * DS41_DSPARK_FEAT_DIM,
                                          w->dspark_hist_d,
                                          (size_t)second * feat_row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            w->device_faulted = true;
            ds41_session_snapshot_destroy(s);
            set_err(error, error_size, "save_snapshot dspark_hist part2 D2H failed");
            return false;
        }
    }

    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        w->device_faulted = true;
        ds41_session_snapshot_destroy(s);
        set_err(error, error_size, "save_snapshot stream sync failed");
        return false;
    }
    *out = s;
    return true;
}

extern "C" bool ds41_worker_restore_snapshot(ds41_worker                 *w,
                                             const ds41_session_snapshot *snap,
                                             char                        *error,
                                             size_t                       error_size)
{
    if (!w || !snap) {
        set_err(error, error_size, "invalid restore_snapshot arguments");
        return false;
    }
    if (w->device_faulted) {
        set_err(error, error_size, "worker already in device-faulted state");
        return false;
    }
    if (snap->compact_kv != w->compact_kv || snap->seq_pos == 0u || snap->seq_pos > w->max_context ||
        snap->raw_count > kRawRingCap || snap->raw_from > snap->seq_pos || snap->token_history == nullptr) {
        set_err(error, error_size, "snapshot incompatible with worker (compact=%d/%d, seq=%u/%u, raw=%u..+%u)",
                (int)snap->compact_kv, (int)w->compact_kv, snap->seq_pos, w->max_context,
                snap->raw_from, snap->raw_count);
        return false;
    }

    join_and_invalidate_all_engram(w);
    if (!drain_all_pf_io(w, error, error_size)) {
        w->device_faulted = true;
        return false;
    }

    /* 1. Restore compressed KV & indexer keys [0..n_rows). */
    for (uint32_t k = 0u; k < DS41_KV_SOURCE_COUNT; ++k) {
        if (snap->comp_kv_bytes[k] > 0u &&
            hipMemcpyAsync(w->comp_kv[k], snap->comp_kv[k], snap->comp_kv_bytes[k],
                           hipMemcpyHostToDevice, w->stream) != hipSuccess) {
            w->device_faulted = true;
            set_err(error, error_size, "restore_snapshot comp_kv[%u] H2D failed", k);
            return false;
        }
        if (snap->idx_k_bytes[k] > 0u &&
            hipMemcpyAsync(w->idx_k[k], snap->idx_k[k], snap->idx_k_bytes[k],
                           hipMemcpyHostToDevice, w->stream) != hipSuccess) {
            w->device_faulted = true;
            set_err(error, error_size, "restore_snapshot idx_k[%u] H2D failed", k);
            return false;
        }
    }

    /* 2. Restore trailing raw SWA ring rows back into exact modulo-2048 slots across all 40 layers. */
    if (snap->raw_count > 0u && snap->raw_kv_layers != nullptr) {
        const size_t layer_elems = (size_t)snap->raw_count * DS41_ATTN_HEAD_DIM;
        const uint32_t start_slot = snap->raw_from % kRawRingCap;
        const uint32_t first = (snap->raw_count <= (kRawRingCap - start_slot))
            ? snap->raw_count : (kRawRingCap - start_slot);
        const uint32_t second = snap->raw_count - first;
        const size_t row_b = (size_t)DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
        for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
            const uint16_t *src = snap->raw_kv_layers + (size_t)l * layer_elems;
            if (hipMemcpyAsync(w->raw_kv_ring[l] + (size_t)start_slot * DS41_ATTN_HEAD_DIM, src,
                               (size_t)first * row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                w->device_faulted = true;
                set_err(error, error_size, "restore_snapshot raw_kv[%u] part1 H2D failed", l);
                return false;
            }
            if (second > 0u && hipMemcpyAsync(w->raw_kv_ring[l], src + (size_t)first * DS41_ATTN_HEAD_DIM,
                                              (size_t)second * row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                w->device_faulted = true;
                set_err(error, error_size, "restore_snapshot raw_kv[%u] part2 H2D failed", l);
                return false;
            }
        }
    }

    /* 3. Restore ratio-2 carry vectors. */
    const size_t carry_b = (size_t)DS41_ATTN_HEAD_DIM * sizeof(float);
    for (uint32_t c = 0u; c < 3u; ++c) {
        if (hipMemcpyAsync(w->carry_kv[c], snap->carry_kv[c], carry_b, hipMemcpyHostToDevice, w->stream) != hipSuccess ||
            hipMemcpyAsync(w->carry_score[c], snap->carry_score[c], carry_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
            w->device_faulted = true;
            set_err(error, error_size, "restore_snapshot carry[%u] H2D failed", c);
            return false;
        }
    }

    /* 4. Restore committed DSpark feature history ring if both worker & snapshot carry it. */
    w->dspark_hist_valid_from = 0u;
    w->dspark_hist_valid_to = 0u;
    if (w->capture_dspark_features && w->dspark_hist_d != nullptr && snap->dspark_hist != nullptr &&
        snap->dspark_hist_valid_to > snap->dspark_hist_valid_from) {
        const uint32_t dh_from = snap->dspark_hist_valid_from;
        const uint32_t dh_cnt = snap->dspark_hist_valid_to - dh_from;
        const uint32_t start_slot = dh_from % ds41_worker::kDsparkHistCap;
        const uint32_t first = (dh_cnt <= (ds41_worker::kDsparkHistCap - start_slot))
            ? dh_cnt : (ds41_worker::kDsparkHistCap - start_slot);
        const uint32_t second = dh_cnt - first;
        const size_t feat_row_b = (size_t)DS41_DSPARK_FEAT_DIM * sizeof(float);
        if (hipMemcpyAsync(w->dspark_hist_d + (size_t)start_slot * DS41_DSPARK_FEAT_DIM,
                           snap->dspark_hist,
                           (size_t)first * feat_row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
            w->device_faulted = true;
            set_err(error, error_size, "restore_snapshot dspark_hist part1 H2D failed");
            return false;
        }
        if (second > 0u && hipMemcpyAsync(w->dspark_hist_d,
                                          snap->dspark_hist + (size_t)first * DS41_DSPARK_FEAT_DIM,
                                          (size_t)second * feat_row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
            w->device_faulted = true;
            set_err(error, error_size, "restore_snapshot dspark_hist part2 H2D failed");
            return false;
        }
        w->dspark_hist_valid_from = dh_from;
        w->dspark_hist_valid_to = snap->dspark_hist_valid_to;
    }

    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        w->device_faulted = true;
        set_err(error, error_size, "restore_snapshot stream sync failed");
        return false;
    }

    w->seq_pos = snap->seq_pos;
    w->wmma_prefix_valid_to = snap->wmma_prefix_valid_to;
    w->yoco_valid_from = snap->yoco_valid_from;
    w->raw_ring_valid_from = snap->raw_from;
    memcpy(w->raw_valid_from, snap->raw_valid_from, sizeof(w->raw_valid_from));
    w->token_history.assign(snap->token_history, snap->token_history + snap->seq_pos);
    w->boundary_ckpt.clear();
    w->verify_pos0 = 0u;
    w->verify_B = 0u;
    w->verify_rollback_valid = false;
    w->verify_hist_committed = false;
    w->dspark_feat_pos0 = 0u;
    w->dspark_feat_count = 0u;
    return true;
}

extern "C" void ds41_worker_set_layer_dump(ds41_worker *w, int32_t layer, float *out_buf_20480)
{
    if (!w) return;
    w->dump_layer = layer;
    w->dump_buf = out_buf_20480;
}

extern "C" void ds41_worker_reset_rlens_screen(ds41_worker *w)
{
    if (!w) return;
    w->rlens_screen = RlensScreenState{};
}

extern "C" void ds41_worker_print_rlens_screen(const ds41_worker *w)
{
    if (!w) return;
    static const char *kProbeNames[3] = { "Delta=0.5 (same-layer)", "Delta=1.0 (cross-layer)", "Delta=1.0+sh (cross+shared)" };
    static const uint32_t kKs[4] = { 4u, 6u, 8u, 10u };
    static const char *kGrpNames[5] = { "L0", "L1-9", "L10-19", "L20-29", "L30-39" };

    for (uint32_t pr = 0u; pr < 3u; ++pr) {
        printf("  [%s]\n", kProbeNames[pr]);
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            RlensScreenBucket tot{};
            for (uint32_t lg = 0u; lg < 5u; ++lg) {
                const auto &bk = w->rlens_screen.b[pr][ki][lg];
                tot.true_all += bk.true_all;
                tot.hit_all += bk.hit_all;
                tot.true_misses += bk.true_misses;
                tot.pred_misses += bk.pred_misses;
                tot.hit_misses += bk.hit_misses;
            }
            if (tot.true_all == 0u) continue;
            const double all_rec = 100.0 * static_cast<double>(tot.hit_all) / static_cast<double>(tot.true_all);
            const double m_rec = tot.true_misses ? (100.0 * static_cast<double>(tot.hit_misses) / static_cast<double>(tot.true_misses)) : 0.0;
            const double m_prec = tot.pred_misses ? (100.0 * static_cast<double>(tot.hit_misses) / static_cast<double>(tot.pred_misses)) : 0.0;
            printf("    K=%2u: all_rec=%5.1f%% | miss_rec=%5.1f%% (%llu/%llu) miss_prec=%5.1f%% (%llu/%llu) | by_layer:",
                   kKs[ki], all_rec, m_rec,
                   static_cast<unsigned long long>(tot.hit_misses), static_cast<unsigned long long>(tot.true_misses),
                   m_prec,
                   static_cast<unsigned long long>(tot.hit_misses), static_cast<unsigned long long>(tot.pred_misses));
            for (uint32_t lg = 0u; lg < 5u; ++lg) {
                const auto &bk = w->rlens_screen.b[pr][ki][lg];
                const double lr = bk.true_misses ? (100.0 * static_cast<double>(bk.hit_misses) / static_cast<double>(bk.true_misses)) : 0.0;
                const double lp = bk.pred_misses ? (100.0 * static_cast<double>(bk.hit_misses) / static_cast<double>(bk.pred_misses)) : 0.0;
                printf(" %s=%.0f/%.0f%%", kGrpNames[lg], lr, lp);
            }
            printf("\n");
        }
    }
    fflush(stdout);
}

extern "C" uint32_t ds41_worker_seq_pos(const ds41_worker *w) { return w ? w->seq_pos : 0u; }
extern "C" uint32_t ds41_worker_wmma_prefix_len(const ds41_worker *w) { return w ? w->wmma_prefix_valid_to : 0u; }
extern "C" uint32_t ds41_worker_yoco_valid_from(const ds41_worker *w) { return w ? w->yoco_valid_from : 0u; }
extern "C" uint32_t ds41_worker_max_context(const ds41_worker *w) { return w ? w->max_context : 0u; }
extern "C" uint32_t ds41_worker_prefill_chunk_cap(const ds41_worker *w) { return w ? w->chunk_cap : 0u; }
extern "C" uint32_t ds41_worker_yoco_tail_chunk_cap(const ds41_worker *w) {
    if (!w) return 0u;
    return (w->tail_chunk_cap > 0u) ? w->tail_chunk_cap : w->chunk_cap;
}
extern "C" bool     ds41_worker_yoco_enabled(const ds41_worker *w) { return w ? w->enable_yoco_tail_skip : false; }
extern "C" bool     ds41_worker_yoco_append_skip_enabled(const ds41_worker *w) {
    return w ? (w->enable_yoco_tail_skip && w->enable_yoco_append_skip) : false;
}
extern "C" bool     ds41_worker_yoco_tail_staircase_enabled(const ds41_worker *w) {
    return w ? (w->enable_yoco_tail_skip && w->enable_yoco_tail_staircase) : false;
}
extern "C" bool     ds41_worker_is_compact_kv(const ds41_worker *w) { return w ? w->compact_kv : false; }
extern "C" bool     ds41_worker_is_rlens_adaptive(const ds41_worker *w) { return w ? w->rlens_adaptive : false; }
extern "C" bool     ds41_worker_is_rlens_paused(const ds41_worker *w) { return w ? w->rlens_paused : false; }
extern "C" void     ds41_worker_get_yoco_residency(const ds41_worker *w,
                                                   uint32_t          *out_lower_res,
                                                   uint32_t          *out_upper_res)
{
    uint32_t lower = 0u, upper = 0u;
    if (w && w->cache) {
        for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
            const uint32_t r = ergo_expert_cache_layer_resident_count(w->cache, l);
            if (l < DS41_YOCO_TAIL_FIRST) lower += r;
            else upper += r;
        }
    }
    if (out_lower_res) *out_lower_res = lower;
    if (out_upper_res) *out_upper_res = upper;
}

extern "C" bool ds41_worker_set_prefill_caps(ds41_worker *w, uint32_t prefix_cap, uint32_t tail_cap)
{
    if (!w || prefix_cap == 0u || prefix_cap > w->scratch_cap || tail_cap > w->scratch_cap) return false;
    w->chunk_cap = prefix_cap;
    w->tail_chunk_cap = tail_cap;
    return true;
}

extern "C" void ds41_worker_set_yoco_modes(ds41_worker *w, bool tail_skip, bool append_skip, bool tail_staircase)
{
    if (!w) return;
    w->enable_yoco_tail_skip = tail_skip;
    w->enable_yoco_append_skip = append_skip;
    w->enable_yoco_tail_staircase = tail_staircase;
}

extern "C" void ds41_worker_reset_layer_stats(ds41_worker *w)
{
    if (w) memset(&w->layer_stats, 0, sizeof(w->layer_stats));
}

extern "C" void ds41_worker_get_layer_stats(const ds41_worker *w, ds41_layer_stats *out)
{
    if (!out) return;
    if (!w) { memset(out, 0, sizeof(*out)); return; }
    *out = w->layer_stats;
}

extern "C" bool ds41_worker_tile_kv_to_pos(ds41_worker *w,
                                           uint32_t     target_pos,
                                           char        *error,
                                           size_t       error_size)
{
    if (!w || w->seq_pos == 0u || (w->seq_pos & 1u) != 0u ||
        (target_pos & 1u) != 0u || target_pos <= w->seq_pos || target_pos > w->max_context) {
        set_err(error, error_size,
                "invalid ds41_worker_tile_kv_to_pos (seq_pos=%u target=%u max_ctx=%u; both must be even)",
                w ? w->seq_pos : 0u, target_pos, w ? w->max_context : 0u);
        return false;
    }
    join_and_invalidate_all_engram(w);
    if (!drain_all_pf_io(w, error, error_size)) return false;
    w->boundary_ckpt.clear();

    const uint32_t src_pos = w->seq_pos;
    const size_t kv_row_b = w->compact_kv ? DS41_NVFP4_ROW_BYTES : DS41_FP16_ROW_BYTES;
    const size_t ik_row_b = w->compact_kv ? DS41_MXFP4_IK_BYTES : DS41_FP16_IK_BYTES;

    /* 1. Doubling D2D copy of all 4 YOCO compressed KV + idx_k caches to target_pos. */
    auto tile_rows_d2d = [&](void *base, size_t row_bytes, uint32_t src_rows, uint32_t dst_rows) -> bool {
        uint8_t *p = static_cast<uint8_t *>(base);
        uint32_t cur = src_rows;
        while (cur < dst_rows) {
            const uint32_t chunk = (dst_rows - cur < cur) ? (dst_rows - cur) : cur;
            if (hipMemcpyAsync(p + (size_t)cur * row_bytes, p,
                               (size_t)chunk * row_bytes,
                               hipMemcpyDeviceToDevice, w->stream) != hipSuccess) {
                return false;
            }
            cur += chunk;
        }
        return true;
    };

    for (uint32_t s = 0u; s < DS41_KV_SOURCE_COUNT; ++s) {
        const uint32_t src_r = (s < 3u) ? (src_pos >> 1) : src_pos;
        const uint32_t dst_r = (s < 3u) ? (target_pos >> 1) : target_pos;
        if (!tile_rows_d2d(w->comp_kv[s], kv_row_b, src_r, dst_r) ||
            !tile_rows_d2d(w->idx_k[s],   ik_row_b, src_r, dst_r)) {
            set_err(error, error_size, "tile_kv_to_pos D2D failed at KV source %u", s);
            return false;
        }
    }

    /* 2. Reposition trailing valid raw SWA rows into target_pos's ring slots (preserving exact tail). */
    const uint32_t old_valid = ds41_oldest_valid_raw_row(w);
    const uint32_t avail_raw = (src_pos > old_valid) ? (src_pos - old_valid) : 0u;
    const uint32_t keep_raw = (avail_raw < DS41_ATTN_SWA_WINDOW) ? avail_raw : DS41_ATTN_SWA_WINDOW;
    if (keep_raw > 0u) {
        std::vector<uint16_t> tmp((size_t)keep_raw * DS41_ATTN_HEAD_DIM);
        const size_t row_b = (size_t)DS41_ATTN_HEAD_DIM * sizeof(uint16_t);
        for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
            for (uint32_t i = 0u; i < keep_raw; ++i) {
                const uint32_t s_slot = (src_pos - keep_raw + i) % kRawRingCap;
                if (hipMemcpyAsync(tmp.data() + (size_t)i * DS41_ATTN_HEAD_DIM,
                                   w->raw_kv_ring[l] + (size_t)s_slot * DS41_ATTN_HEAD_DIM,
                                   row_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                    set_err(error, error_size, "tile_kv_to_pos raw D2H failed L%u", l);
                    return false;
                }
            }
            if (hipStreamSynchronize(w->stream) != hipSuccess) {
                set_err(error, error_size, "tile_kv_to_pos raw sync failed L%u", l);
                return false;
            }
            for (uint32_t i = 0u; i < keep_raw; ++i) {
                const uint32_t d_slot = (target_pos - keep_raw + i) % kRawRingCap;
                if (hipMemcpyAsync(w->raw_kv_ring[l] + (size_t)d_slot * DS41_ATTN_HEAD_DIM,
                                   tmp.data() + (size_t)i * DS41_ATTN_HEAD_DIM,
                                   row_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                    set_err(error, error_size, "tile_kv_to_pos raw H2D failed L%u", l);
                    return false;
                }
            }
        }
    }

    /* 3. Reposition trailing DSpark feature history so DSpark inject works at target_pos. */
    if (w->capture_dspark_features && w->dspark_hist_d != nullptr &&
        w->dspark_hist_valid_to == src_pos && w->dspark_hist_valid_to > w->dspark_hist_valid_from) {
        const uint32_t have = w->dspark_hist_valid_to - w->dspark_hist_valid_from;
        const uint32_t copy_n = (have < DS41_DSPARK_INJECT_KEEP) ? have : DS41_DSPARK_INJECT_KEEP;
        std::vector<float> ftmp((size_t)copy_n * DS41_DSPARK_FEAT_DIM);
        const size_t frow_b = (size_t)DS41_DSPARK_FEAT_DIM * sizeof(float);
        for (uint32_t i = 0u; i < copy_n; ++i) {
            const uint32_t s_slot = (src_pos - copy_n + i) % ds41_worker::kDsparkHistCap;
            if (hipMemcpyAsync(ftmp.data() + (size_t)i * DS41_DSPARK_FEAT_DIM,
                               w->dspark_hist_d + (size_t)s_slot * DS41_DSPARK_FEAT_DIM,
                               frow_b, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
                set_err(error, error_size, "tile_kv_to_pos dspark D2H failed");
                return false;
            }
        }
        if (hipStreamSynchronize(w->stream) != hipSuccess) {
            set_err(error, error_size, "tile_kv_to_pos dspark sync failed");
            return false;
        }
        for (uint32_t i = 0u; i < copy_n; ++i) {
            const uint32_t d_slot = (target_pos - copy_n + i) % ds41_worker::kDsparkHistCap;
            if (hipMemcpyAsync(w->dspark_hist_d + (size_t)d_slot * DS41_DSPARK_FEAT_DIM,
                               ftmp.data() + (size_t)i * DS41_DSPARK_FEAT_DIM,
                               frow_b, hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                set_err(error, error_size, "tile_kv_to_pos dspark H2D failed");
                return false;
            }
        }
        if (w->dspark_feat_d != nullptr && copy_n == DS41_DSPARK_INJECT_KEEP) {
            if (hipMemcpyAsync(w->dspark_feat_d, ftmp.data(),
                               ftmp.size() * sizeof(float), hipMemcpyHostToDevice, w->stream) != hipSuccess) {
                set_err(error, error_size, "tile_kv_to_pos dspark feat H2D failed");
                return false;
            }
            w->dspark_feat_pos0 = target_pos - copy_n;
            w->dspark_feat_count = copy_n;
        }
        w->dspark_hist_valid_from = target_pos - copy_n;
        w->dspark_hist_valid_to = target_pos;
    }

    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        set_err(error, error_size, "tile_kv_to_pos final sync failed");
        return false;
    }

    const uint32_t new_raw_floor = (target_pos > keep_raw) ? (target_pos - keep_raw) : 0u;
    w->raw_ring_valid_from = new_raw_floor;
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) w->raw_valid_from[l] = new_raw_floor;
    w->yoco_valid_from = new_raw_floor;
    w->wmma_prefix_valid_to = target_pos;
    w->seq_pos = target_pos;
    w->verify_pos0 = 0u;
    w->verify_B = 0u;
    w->verify_rollback_valid = false;
    w->verify_hist_committed = false;

    const std::vector<uint32_t> orig_hist = w->token_history;
    w->token_history.resize(target_pos);
    if (!orig_hist.empty()) {
        for (uint32_t i = src_pos; i < target_pos; ++i) {
            w->token_history[i] = orig_hist[i % orig_hist.size()];
        }
    }
    return true;
}

extern "C" bool ds41_worker_get_memory_stats(ds41_memory_stats *out)
{
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0ull;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                out->mem_available_bytes = kb * 1024ull;
            }
        }
        fclose(f);
    }
    f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0ull;
            if (sscanf(line, "VmRSS: %llu kB", &kb) == 1) out->vm_rss_bytes = kb * 1024ull;
            else if (sscanf(line, "VmSwap: %llu kB", &kb) == 1) out->vm_swap_bytes = kb * 1024ull;
        }
        fclose(f);
    }
    return true;
}

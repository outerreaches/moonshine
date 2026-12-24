#include "ds41_worker.h"
#include "ds41_mzg2.h"
#include "ds41_rocm_ops.h"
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

static constexpr uint32_t kStagingSlots       = 16u;
static constexpr uint32_t kScratchExpertSlots = 32u;
static constexpr uint32_t kRawRingCap         = 2048u; /* handles chunks up to 1920 cleanly */
static constexpr uint32_t kMaxChunkCap        = 1024u;
static constexpr size_t   kIdxScoreCapFloats  = 16u * 1024u * 1024u; /* 64 MiB bounded indexer score buf */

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

    void join_if_active() {
        if (worker.joinable()) worker.join();
    }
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
    bool              compact_kv = true;
    bool              enable_yoco_tail_skip = true;
    bool              force_raw_gguf = false;

    uint32_t          seq_pos = 0u;
    uint32_t          raw_valid_from[DS41_LAYER_COUNT]{};
    std::vector<uint32_t> token_history;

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

    /* io_uring + 16 HIP-mapped staging buffers */
    k3_io_uring       *ring = nullptr;
    void              *stage_host[kStagingSlots]{};
    void              *stage_dev[kStagingSlots]{};
    hipEvent_t         stage_ev[kStagingSlots]{};
    bool               stage_ev_armed[kStagingSlots]{};
    uint64_t           stage_slot_bytes = 0u;
    uint32_t          *mzg2_err_h = nullptr;
    uint32_t          *mzg2_err_d = nullptr;
    std::vector<size_t> mzg2_dirty_err;

    /* Engram mapped buffers [2][chunk_cap * 24 * 272 B] + async prefetch */
    uint8_t           *engram_q8_h[DS41_ENGRAM_LAYER_COUNT]{};
    uint8_t           *engram_q8_d[DS41_ENGRAM_LAYER_COUNT]{};
    EngramPrefetchTask engram_pf;

    /* KV caches */
    uint16_t          *raw_kv_ring[DS41_LAYER_COUNT]{};       /* [kRawRingCap, 512] FP16 per layer */
    void              *comp_kv[DS41_KV_SOURCE_COUNT]{};       /* 0..2: ratio 2 (max_ctx/2), 3: ratio 1 (max_ctx) */
    void              *idx_k[DS41_KV_SOURCE_COUNT]{};         /* matching compressed rows */
    float             *carry_kv[3]{};                         /* [512] F32 for L2, L8, L14 */
    float             *carry_score[3]{};                      /* [512] F32 for L2, L8, L14 */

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
    cfg->drive0_pct = 50u;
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
                                    uint32_t           eg,
                                    const uint32_t    *token_ids,
                                    uint32_t           pos0,
                                    uint32_t           T,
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
        return w->token_history[abs_pos];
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

    uint8_t *dst_base = w->engram_q8_h[eg];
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

static void start_engram_prefetch(ds41_worker *w, const uint32_t *token_ids, uint32_t pos0, uint32_t T)
{
    w->engram_pf.join_if_active();
    if (w->disable_engram) {
        w->engram_pf.ready[0] = true;
        w->engram_pf.ready[1] = true;
        w->engram_pf.ok = true;
        return;
    }
    w->engram_pf.ready[0] = false;
    w->engram_pf.ready[1] = false;
    w->engram_pf.ok = true;
    w->engram_pf.err.clear();
    std::vector<uint32_t> tids_copy(token_ids, token_ids + T);

    w->engram_pf.worker = std::thread([w, tids_copy = std::move(tids_copy), pos0, T]() {
        char ebuf[256];
        for (uint32_t eg = 0u; eg < DS41_ENGRAM_LAYER_COUNT; ++eg) {
            ebuf[0] = '\0';
            bool ok = fetch_engram_layer_rows(w, eg, tids_copy.data(), pos0, T, ebuf, sizeof(ebuf));
            {
                std::lock_guard<std::mutex> lk(w->engram_pf.mu);
                if (!ok) {
                    w->engram_pf.ok = false;
                    w->engram_pf.err = ebuf;
                }
                w->engram_pf.ready[eg] = true;
            }
            w->engram_pf.cv.notify_all();
            if (!ok) {
                std::lock_guard<std::mutex> lk(w->engram_pf.mu);
                for (uint32_t j = eg + 1u; j < DS41_ENGRAM_LAYER_COUNT; ++j) w->engram_pf.ready[j] = true;
                w->engram_pf.cv.notify_all();
                return;
            }
        }
    });
}

static bool wait_engram_prefetch(ds41_worker *w, uint32_t eg, double *wait_ms, char *error, size_t error_size)
{
    if (w->disable_engram) return true;
    const double t0 = now_ms();
    std::unique_lock<std::mutex> lk(w->engram_pf.mu);
    w->engram_pf.cv.wait(lk, [&]() { return w->engram_pf.ready[eg]; });
    const bool ok = w->engram_pf.ok;
    if (!ok) set_err(error, error_size, "%s", w->engram_pf.err.c_str());
    if (wait_ms) *wait_ms += (now_ms() - t0);
    return ok;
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
            const uint32_t nm = static_cast<uint32_t>(mzg2_idx.size());
            uint32_t rem_parts[DS41_EXPERTS_PER_TOKEN]{};
            uint32_t st_for_m[DS41_EXPERTS_PER_TOKEN]{};
            for (uint32_t m = 0u; m < nm; ++m) {
                const MissJob &mj = misses[mzg2_idx[m]];
                st_for_m[m] = m % kStagingSlots;
                rem_parts[m] = (mj.mzg2_span.mirror_fd >= 0 && mj.mzg2_span.split_bytes > 0u &&
                                mj.mzg2_span.split_bytes < mj.mzg2_span.bytes) ? 2u : 1u;
                if (!submit_miss_io(w, st_for_m[m], mj, m, error, error_size)) {
                    ergo_expert_cache_abort(w->cache);
                    return false;
                }
            }
            uint32_t done = 0u;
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
                    if (cqe[ci].result < 0) {
                        ergo_expert_cache_abort(w->cache);
                        set_err(error, error_size, "io_uring read error %d at L%u", cqe[ci].result, layer);
                        return false;
                    }
                    const uint32_t m = static_cast<uint32_t>(cqe[ci].user_data >> 1);
                    if (--rem_parts[m] == 0u) {
                        const MissJob &mj = misses[mzg2_idx[m]];
                        if (!launch_decode_miss_unpack(w, layer, mj, st_for_m[m], error, error_size)) {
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
                            set_err(error, error_size, "decode miss compute launch failed at L%u", layer);
                            return false;
                        }
                        done++;
                    }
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
                    if (cqe[ci].result < 0) {
                        ergo_expert_cache_abort(w->cache);
                        set_err(error, error_size, "prefill io_uring read error %d at L%u", cqe[ci].result, layer);
                        return false;
                    }
                    const uint32_t st = static_cast<uint32_t>(cqe[ci].user_data >> 1);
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

static bool step_chunk_internal(ds41_worker     *w,
                                const uint32_t  *token_ids,
                                uint32_t         T,
                                bool             tail_skip,
                                bool             compute_logits,
                                float           *out_logits_f32_opt,
                                ds41_step_stats *stats,
                                char            *error,
                                size_t           error_size)
{
    if (T == 0u || T > w->chunk_cap) {
        set_err(error, error_size, "invalid chunk size T=%u (cap=%u)", T, w->chunk_cap);
        return false;
    }
    if (w->seq_pos + T > w->max_context) {
        set_err(error, error_size, "context overflow: seq_pos=%u + T=%u > max_context=%u",
                w->seq_pos, T, w->max_context);
        return false;
    }

    const double t_start = now_ms();
    const uint32_t pos0 = w->seq_pos;
    w->mzg2_dirty_err.clear();

    /* 1. Start background Engram Shard 2 prefetch for L1 & L14 immediately! */
    start_engram_prefetch(w, token_ids, pos0, T);

    /* 2. Copy token IDs to mapped buffer & initialize 4-stream HC inpL + pre_mix=[1,0,0,0]. */
    memcpy(w->tids_h, token_ids, T * sizeof(uint32_t));
    int cur_buf = 0;
    if (!ds41_rocm_embed_init_hc(w->inpL[cur_buf], w->pre_mix_cur, w->token_embd_bf16,
                                 w->tids_d, T, DS41_HIDDEN_SIZE, w->stream)) {
        w->engram_pf.join_if_active();
        set_err(error, error_size, "embed_init_hc failed");
        return false;
    }

    /* Bounded prefill DLFU decay (advance epoch once per prefill chunk, capped at 64). */
    if (T > 1u) {
        ergo_expert_cache_advance_prefill_epoch(w->cache, (T > 64u) ? 64u : T);
    }

    uint32_t active_topk_k = 0u;
    uint32_t active_cand_keep = 0u;

    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        if (tail_skip && l > DS41_YOCO_TAIL_FIRST) break;
        const LayerWeights &lw = w->layers[l];
        const uint32_t ratio = ds41_layer_compress_ratio(l);
        const bool is_yarn = (ratio > 0u);

        /* ---- Optional Engram before block (layers 1 & 14) ---- */
        const int32_t eg = ds41_layer_engram_index(l);
        if (eg >= 0 && !w->disable_engram) {
            if (!wait_engram_prefetch(w, static_cast<uint32_t>(eg),
                                      stats ? &stats->engram_wait_ms : nullptr, error, error_size)) {
                w->engram_pf.join_if_active();
                return false;
            }
            const uint64_t n_blocks = static_cast<uint64_t>(T) * DS41_ENGRAM_COLS_PER_LAYER * (DS41_ENGRAM_KEY_LEN / 32u);
            if (!ds41_rocm_dequant_q8_0_f32(w->engram_emb_f32, w->engram_q8_d[eg], n_blocks, w->stream) ||
                !ds41_rocm_q8_0_matmul_f32(w->engram_kv_f32, lw.engram_wkv, w->engram_emb_f32,
                                           T, DS41_ENGRAM_WKV_OUT_DIM, DS41_ENGRAM_FLAT_DIM, w->stream) ||
                !ds41_rocm_engram_gate_add_inplace(w->inpL[cur_buf], w->engram_kv_f32,
                                                   lw.engram_k, lw.engram_q, T, DS41_HIDDEN_SIZE,
                                                   DS41_RMS_NORM_EPS, w->stream)) {
                w->engram_pf.join_if_active();
                set_err(error, error_size, "Engram GPU op failed at L%u", l);
                return false;
            }
        }

        /* ---- Attention HC Mix (produces attn_pre for THIS layer's FFN) + Collapse with incoming pre_mix_cur ---- */
        if (!ds41_rocm_hc_mix(w->attn_pre, w->hc_post_w, w->hc_comb, w->hc_norm, w->hc_mixes,
                              w->inpL[cur_buf], lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                              T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, DS41_HC_EPS, DS41_HC_SINKHORN_ITERS, w->stream) ||
            !ds41_rocm_hc_pre(w->cur_f32, w->inpL[cur_buf], w->pre_mix_cur, T, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->cur_f32, w->cur_f32, lw.attn_norm, T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, w->stream)) {
            w->engram_pf.join_if_active();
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
            w->engram_pf.join_if_active();
            set_err(error, error_size, "raw KV write failed at L%u", l);
            return false;
        }

        /* ---- KV Compressor + Indexer Key Write (layers 2, 8, 14, 20) ---- */
        if (ds41_layer_is_kv_source(l)) {
            const int32_t kv_slot = ds41_layer_kv_source_slot(l);
            if (!ds41_rocm_bf16_matmul_f32(w->state_kv, lw.attn_comp_wkv, w->cur_f32,
                                           T, DS41_ATTN_HEAD_DIM, DS41_HIDDEN_SIZE, false, w->stream)) {
                w->engram_pf.join_if_active();
                set_err(error, error_size, "comp_wkv failed at L%u", l);
                return false;
            }
            if (ratio == 2u) {
                if (!ds41_rocm_bf16_matmul_f32(w->state_score, lw.attn_comp_wgate, w->cur_f32,
                                               T, DS41_ATTN_HEAD_DIM, DS41_HIDDEN_SIZE, false, w->stream) ||
                    !ds41_rocm_compress_ratio2(w->comp_kv[kv_slot], w->latent_pre, w->emit_pos_d,
                                               w->carry_kv[kv_slot], w->carry_score[kv_slot],
                                               w->state_kv, w->state_score, lw.attn_comp_norm,
                                               pos0, T, DS41_RMS_NORM_EPS, w->compact_kv, w->stream)) {
                    w->engram_pf.join_if_active();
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
                        w->engram_pf.join_if_active();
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
                    w->engram_pf.join_if_active();
                    set_err(error, error_size, "compress_ratio1/idx_k failed at L%u", l);
                    return false;
                }
            }
        }

        /* YOCO tail-skip exit right after L20's raw_kv + comp_kv + idx_k writes! */
        if (tail_skip && l == DS41_YOCO_TAIL_FIRST) {
            break;
        }

        /* ---- Query projection + norm + RoPE ---- */
        if (!ds41_rocm_q8_0_matmul_f32(w->qr_f32, lw.wq_a, w->cur_f32, T, DS41_ATTN_Q_LORA_RANK, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->qr_f32, w->qr_f32, lw.attn_q_a_norm, T, DS41_ATTN_Q_LORA_RANK, DS41_RMS_NORM_EPS, w->stream) ||
            !ds41_rocm_q8_0_matmul_f32(w->q_f32, lw.wq_b, w->qr_f32, T, DS41_ATTN_Q_DIM, DS41_ATTN_Q_LORA_RANK, w->stream) ||
            !ds41_rocm_rope_norm_inplace(w->q_f32, nullptr, static_cast<int32_t>(pos0), T, DS41_ATTN_Q_HEADS,
                                         DS41_ATTN_HEAD_DIM, DS41_ATTN_NOPE_DIM, DS41_ATTN_ROPE_DIM,
                                         true, is_yarn, w->stream)) {
            w->engram_pf.join_if_active();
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
                    w->engram_pf.join_if_active();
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
                            w->engram_pf.join_if_active();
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
                            !ds41_rocm_topk_rows_f32(w->topk_idx + (size_t)t0 * k_sel_now,
                                                     w->idx_scores, tn, n_comp, k_sel_now, w->stream)) {
                            w->engram_pf.join_if_active();
                            set_err(error, error_size, "indexer_score_dense/topk failed at L%u", l);
                            return false;
                        }
                        if (l == DS41_CANDIDATE_LAYER && n_keep > 0u) {
                            float *blk_sc = w->idx_scores + (size_t)tn * n_comp;
                            if (!ds41_rocm_select_cand_blocks(w->cand_blocks + (size_t)t0 * n_keep,
                                                              blk_sc, w->idx_scores,
                                                              pos0 + t0, tn, n_comp, n_keep, w->stream)) {
                                w->engram_pf.join_if_active();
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
            w->engram_pf.join_if_active();
            set_err(error, error_size, "sparse_attn/wo failed at L%u", l);
            return false;
        }

        /* ---- Post-Attention HC + Pre-FFN HC (writes NEXT layer's pre_mix_cur!) + FFN Norm ---- */
        const int next_buf = 1 - cur_buf;
        if (!ds41_rocm_hc_post(w->inpL[next_buf], w->cur_f32, w->inpL[cur_buf],
                               w->hc_post_w, w->hc_comb, T, DS41_HIDDEN_SIZE, w->stream)) {
            w->engram_pf.join_if_active();
            set_err(error, error_size, "attn hc_post failed at L%u", l);
            return false;
        }
        cur_buf = next_buf;

        if (!ds41_rocm_hc_mix(w->pre_mix_cur, w->hc_post_w, w->hc_comb, w->hc_norm, w->hc_mixes,
                              w->inpL[cur_buf], lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                              T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, DS41_HC_EPS, DS41_HC_SINKHORN_ITERS, w->stream) ||
            !ds41_rocm_hc_pre(w->cur_f32, w->inpL[cur_buf], w->attn_pre, T, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->cur_f32, w->cur_f32, lw.ffn_norm, T, DS41_HIDDEN_SIZE, DS41_RMS_NORM_EPS, w->stream)) {
            w->engram_pf.join_if_active();
            set_err(error, error_size, "ffn HC/norm failed at L%u", l);
            return false;
        }

        /* ---- MoE Router (exact F32 sqrtsoftplus top-6) + Shared Expert (overlapped!) ---- */
        if (!ds41_rocm_bf16_matmul_f32(w->router_logits, lw.ffn_gate_inp, w->cur_f32,
                                       T, DS41_ROUTED_EXPERTS_PER_LAYER, DS41_HIDDEN_SIZE, true, w->stream) ||
            !ds41_rocm_router_sqrtsoftplus_topk(w->top6_ids_d, w->top6_w_d, w->router_logits, lw.exp_probs_b,
                                                T, DS41_ROUTED_EXPERTS_PER_LAYER, DS41_EXPERTS_PER_TOKEN,
                                                DS41_EXPERT_WEIGHTS_SCALE, w->stream) ||
            hipEventRecord(w->route_ready_ev, w->stream) != hipSuccess ||
            hipStreamWaitEvent(w->expert_stream, w->route_ready_ev, 0) != hipSuccess ||
            hipStreamWaitEvent(w->decode_stream, w->route_ready_ev, 0) != hipSuccess) {
            w->engram_pf.join_if_active();
            set_err(error, error_size, "router launch/sync failed at L%u", l);
            return false;
        }

        /* Enqueue Shared Expert on main stream while waiting for router event! */
        const bool sh_gu_ok = (T == 1u)
            ? ds41_rocm_q8_0_gate_up_swiglu_decode_f32(w->sh_gate, lw.ffn_gate_shexp, lw.ffn_up_shexp,
                                                       w->cur_f32, DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE,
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
            w->engram_pf.join_if_active();
            set_err(error, error_size, "shared expert failed at L%u", l);
            return false;
        }

        const double tr0 = now_ms();
        if (hipEventSynchronize(w->route_ready_ev) != hipSuccess) {
            w->engram_pf.join_if_active();
            set_err(error, error_size, "route_ready_ev sync failed at L%u", l);
            return false;
        }
        if (stats) stats->router_sync_ms += (now_ms() - tr0);

        const bool moe_ok = (T == 1u)
            ? run_moe_decode_layer(w, l, stats, error, error_size)
            : run_moe_prefill_layer(w, l, T, stats, error, error_size);
        if (!moe_ok) {
            w->engram_pf.join_if_active();
            return false;
        }

        if (hipEventRecord(w->expert_done_ev, w->expert_stream) != hipSuccess ||
            hipStreamWaitEvent(w->stream, w->expert_done_ev, 0) != hipSuccess ||
            !ds41_rocm_moe_reduce_add_shared_f32(w->cur_f32, w->moe_slots, w->sh_out,
                                                 T, DS41_EXPERTS_PER_TOKEN, DS41_HIDDEN_SIZE, w->stream)) {
            w->engram_pf.join_if_active();
            set_err(error, error_size, "MoE reduce failed at L%u", l);
            return false;
        }

        const int ffn_next = 1 - cur_buf;
        if (!ds41_rocm_hc_post(w->inpL[ffn_next], w->cur_f32, w->inpL[cur_buf],
                               w->hc_post_w, w->hc_comb, T, DS41_HIDDEN_SIZE, w->stream)) {
            w->engram_pf.join_if_active();
            set_err(error, error_size, "ffn hc_post failed at L%u", l);
            return false;
        }
        cur_buf = ffn_next;

        if (w->dump_layer == static_cast<int32_t>(l) && w->dump_buf != nullptr) {
            if (hipStreamSynchronize(w->stream) != hipSuccess ||
                hipMemcpy(w->dump_buf,
                          w->inpL[cur_buf] + (size_t)(T - 1u) * DS41_HC_DIM,
                          DS41_HC_DIM * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                w->engram_pf.join_if_active();
                set_err(error, error_size, "layer dump copy failed at L%u", l);
                return false;
            }
        }
    }

    w->engram_pf.join_if_active();

    /* ---- Output Head (last token collapsed by layer 39's unused pre_mix_cur!) ---- */
    if (!tail_skip && compute_logits) {
        const float *last_inpL = w->inpL[cur_buf] + (size_t)(T - 1u) * DS41_HC_DIM;
        const float *last_pre  = w->pre_mix_cur   + (size_t)(T - 1u) * DS41_HC_MULT;
        if (!ds41_rocm_hc_pre(w->cur_f32, last_inpL, last_pre, 1u, DS41_HIDDEN_SIZE, w->stream) ||
            !ds41_rocm_rmsnorm_f32(w->cur_f32, w->cur_f32, w->output_norm_f32, 1u, DS41_HIDDEN_SIZE,
                                   DS41_RMS_NORM_EPS, w->stream) ||
            !ds41_rocm_bf16_matmul_f32(w->logits_d, w->output_bf16, w->cur_f32,
                                       1u, DS41_VOCAB_SIZE, DS41_HIDDEN_SIZE, true, w->stream) ||
            !ds41_rocm_argmax_f32(w->argmax_id_d, w->argmax_val_d, w->logits_d, DS41_VOCAB_SIZE, w->stream)) {
            set_err(error, error_size, "output head failed");
            return false;
        }
        if (hipStreamSynchronize(w->stream) != hipSuccess) {
            set_err(error, error_size, "final stream sync failed");
            return false;
        }
        if (out_logits_f32_opt) {
            if (hipMemcpy(out_logits_f32_opt, w->logits_d, DS41_VOCAB_SIZE * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                set_err(error, error_size, "logits D2H failed");
                return false;
            }
        }
        if (stats) {
            stats->next_token_id = *w->argmax_id_h;
            stats->next_token_logit = *w->argmax_val_h;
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

    /* Commit sequence position & token history. */
    w->token_history.insert(w->token_history.end(), token_ids, token_ids + T);
    w->seq_pos += T;
    if (tail_skip) {
        for (uint32_t l = DS41_YOCO_TAIL_FIRST + 1u; l < DS41_LAYER_COUNT; ++l) {
            w->raw_valid_from[l] = w->seq_pos;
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
    w->slots_per_layer = cfg->slots_per_layer ? cfg->slots_per_layer : DS41_DEFAULT_SLOTS;
    w->total_cache_slots = w->slots_per_layer * DS41_LAYER_COUNT;
    w->chunk_cap = cfg->prefill_chunk_size ? cfg->prefill_chunk_size : 512u;
    if (w->chunk_cap > kMaxChunkCap) w->chunk_cap = kMaxChunkCap;
    w->compact_kv = cfg->compact_kv;
    w->enable_yoco_tail_skip = cfg->enable_yoco_tail_skip;
    w->force_raw_gguf = cfg->force_raw_gguf;
    w->disable_engram = cfg->disable_engram;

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
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        if (hipEventCreateWithFlags(&w->stage_ev[s], hipEventDisableTiming) != hipSuccess) {
            set_err(error, error_size, "stage_ev creation failed");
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
    struct iovec iovs[kStagingSlots * 2u];
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        if (hipHostMalloc(&w->stage_host[s], static_cast<size_t>(w->stage_slot_bytes), hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&w->stage_dev[s], w->stage_host[s], 0) != hipSuccess) {
            set_err(error, error_size, "staging buffer alloc failed");
            ds41_worker_destroy(w);
            return false;
        }
        iovs[s * 2u + 0u] = { w->stage_host[s], static_cast<size_t>(w->stage_slot_bytes) };
        iovs[s * 2u + 1u] = { w->stage_host[s], static_cast<size_t>(w->stage_slot_bytes) };
    }
    if (!k3_io_uring_create(&w->ring, iovs, kStagingSlots * 2u, error, error_size)) {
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
        if (hipMalloc(&w->carry_kv[s],    DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess ||
            hipMalloc(&w->carry_score[s], DS41_ATTN_HEAD_DIM * sizeof(float)) != hipSuccess) {
            set_err(error, error_size, "carry buffer alloc failed");
            ds41_worker_destroy(w);
            return false;
        }
    }

    /* 9. Allocate activation scratch & mapped control buffers. */
    const size_t cc = w->chunk_cap;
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
    ok = ok && alloc_d(&w->splitk_scratch, 16u * DS41_ATTN_Q_HEADS * 16u * (DS41_ATTN_HEAD_DIM + 2u) * sizeof(float));

    ok = ok && alloc_d(&w->engram_emb_f32, cc * DS41_ENGRAM_FLAT_DIM * sizeof(float));
    ok = ok && alloc_d(&w->engram_kv_f32,  cc * DS41_ENGRAM_WKV_OUT_DIM * sizeof(float));
    ok = ok && alloc_d(&w->router_logits,  cc * DS41_ROUTED_EXPERTS_PER_LAYER * sizeof(float));
    ok = ok && alloc_d(&w->sh_gate,        cc * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->sh_up,          cc * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->sh_out,         cc * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->dec_inter_buf, DS41_EXPERTS_PER_TOKEN * DS41_MOE_INTERMEDIATE_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->moe_slots,      cc_assign * DS41_HIDDEN_SIZE * sizeof(float));
    ok = ok && alloc_d(&w->inter_bf16,     cc_assign * DS41_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t));
    ok = ok && alloc_d(&w->logits_d,       DS41_VOCAB_SIZE * sizeof(float));

    ok = ok && alloc_m(&w->mzg2_err_h,   &w->mzg2_err_d,   DS41_LAYER_COUNT * DS41_ROUTED_EXPERTS_PER_LAYER * sizeof(uint32_t));
    ok = ok && alloc_m(&w->tids_h,       &w->tids_d,       cc * sizeof(uint32_t));
    ok = ok && alloc_m(&w->top6_ids_h,   &w->top6_ids_d,   cc_assign * sizeof(uint16_t));
    ok = ok && alloc_m(&w->top6_w_h,     &w->top6_w_d,     cc_assign * sizeof(float));
    ok = ok && alloc_m(&w->tok_idx_h,    &w->tok_idx_d,    cc_assign * sizeof(uint32_t));
    ok = ok && alloc_m(&w->dst_slot_h,   &w->dst_slot_d,   cc_assign * sizeof(uint32_t));
    ok = ok && alloc_m(&w->wt_h,         &w->wt_d,         cc_assign * sizeof(float));
    ok = ok && alloc_m(&w->argmax_id_h,  &w->argmax_id_d,  sizeof(uint32_t));
    ok = ok && alloc_m(&w->argmax_val_h, &w->argmax_val_d, sizeof(float));
    for (uint32_t eg = 0u; eg < DS41_ENGRAM_LAYER_COUNT; ++eg) {
        ok = ok && alloc_m(&w->engram_q8_h[eg], &w->engram_q8_d[eg],
                           cc * DS41_ENGRAM_COLS_PER_LAYER * DS41_ENGRAM_ROW_BYTES);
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
    w->engram_pf.join_if_active();
    if (w->stream) (void)hipStreamSynchronize(w->stream);
    if (w->expert_stream) (void)hipStreamSynchronize(w->expert_stream);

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
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        free_h(w->stage_host[s]);
        if (w->stage_ev[s]) (void)hipEventDestroy(w->stage_ev[s]);
    }
    for (uint32_t s = 0u; s < kScratchExpertSlots; ++s) {
        if (w->scratch_ev[s]) (void)hipEventDestroy(w->scratch_ev[s]);
    }
    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) free_d(w->raw_kv_ring[l]);
    for (uint32_t s = 0u; s < DS41_KV_SOURCE_COUNT; ++s) { free_d(w->comp_kv[s]); free_d(w->idx_k[s]); }
    for (uint32_t s = 0u; s < 3u; ++s) { free_d(w->carry_kv[s]); free_d(w->carry_score[s]); }

    free_d(w->inpL[0]); free_d(w->inpL[1]);
    free_d(w->pre_mix_cur); free_d(w->attn_pre); free_d(w->hc_post_w); free_d(w->hc_comb);
    free_d(w->hc_norm); free_d(w->hc_mixes);
    free_d(w->cur_f32); free_d(w->cur_bf16); free_d(w->qr_f32); free_d(w->q_f32);
    free_d(w->kv_f32); free_d(w->attn_out_q); free_d(w->oa_f32);
    free_d(w->state_kv); free_d(w->state_score); free_d(w->latent_pre); free_d(w->emit_pos_d);
    free_d(w->idx_k_raw); free_d(w->idx_q); free_d(w->idx_w);
    free_d(w->idx_scores); free_d(w->topk_idx); free_d(w->cand_blocks); free_d(w->cand_local_idx);
    free_d(w->splitk_scratch);
    free_d(w->engram_emb_f32); free_d(w->engram_kv_f32);
    free_d(w->router_logits); free_d(w->sh_gate); free_d(w->sh_up); free_d(w->sh_out);
    free_d(w->dec_inter_buf);
    free_d(w->moe_slots); free_d(w->inter_bf16); free_d(w->logits_d);

    free_h(w->mzg2_err_h); free_h(w->tids_h); free_h(w->top6_ids_h); free_h(w->top6_w_h);
    free_h(w->tok_idx_h); free_h(w->dst_slot_h); free_h(w->wt_h);
    free_h(w->argmax_id_h); free_h(w->argmax_val_h);
    for (uint32_t eg = 0u; eg < DS41_ENGRAM_LAYER_COUNT; ++eg) free_h(w->engram_q8_h[eg]);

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
    w->seq_pos = 0u;
    memset(w->raw_valid_from, 0, sizeof(w->raw_valid_from));
    w->token_history.clear();
    if (reset_cache && !ergo_expert_cache_reset(w->cache, error, error_size)) {
        return false;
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
    if (stats) memset(stats, 0, sizeof(*stats));
    return step_chunk_internal(w, &token_id, 1u, false, compute_logits, out_logits_f32_opt, stats, error, error_size);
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
    if (stats) memset(stats, 0, sizeof(*stats));

    /* Compute YOCO tail-skip prefix boundary if enabled and prompt exceeds tail cone (2560). */
    size_t skip_end = 0u;
    if (w->enable_yoco_tail_skip && w->seq_pos == 0u && n_prompt > DS41_YOCO_TAIL_CONE) {
        skip_end = n_prompt - DS41_YOCO_TAIL_CONE;
    }

    size_t offset = 0u;
    /* Phase A: YOCO prefix [0 .. skip_end - 1] (layers 0..19 + L20 KV/idx_k writes only!) */
    while (offset < skip_end) {
        const uint32_t T = static_cast<uint32_t>(
            (skip_end - offset > w->chunk_cap) ? w->chunk_cap : (skip_end - offset));
        if (!step_chunk_internal(w, prompt_ids + offset, T, true, false, nullptr, stats, error, error_size)) {
            return false;
        }
        offset += T;
    }

    /* Phase B: Full 40-layer tail [skip_end .. n_prompt - 1] */
    while (offset < n_prompt) {
        const uint32_t T = static_cast<uint32_t>(
            (n_prompt - offset > w->chunk_cap) ? w->chunk_cap : (n_prompt - offset));
        const bool is_last = (offset + T == n_prompt);
        const bool want_logits = is_last && (out_first_token != nullptr || out_last_logits_f32_opt != nullptr);
        if (!step_chunk_internal(w, prompt_ids + offset, T, false, want_logits,
                                 is_last ? out_last_logits_f32_opt : nullptr,
                                 stats, error, error_size)) {
            return false;
        }
        offset += T;
    }

    if (out_first_token) *out_first_token = *w->argmax_id_h;
    if (out_first_logit) *out_first_logit = *w->argmax_val_h;
    return true;
}

extern "C" void ds41_worker_set_layer_dump(ds41_worker *w, int32_t layer, float *out_buf_20480)
{
    if (!w) return;
    w->dump_layer = layer;
    w->dump_buf = out_buf_20480;
}

extern "C" uint32_t ds41_worker_seq_pos(const ds41_worker *w) { return w ? w->seq_pos : 0u; }
extern "C" uint32_t ds41_worker_max_context(const ds41_worker *w) { return w ? w->max_context : 0u; }
extern "C" bool     ds41_worker_is_compact_kv(const ds41_worker *w) { return w ? w->compact_kv : false; }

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

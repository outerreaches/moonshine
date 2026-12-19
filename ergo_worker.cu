#include "ergo_worker.h"

#include "ergo_bundle.h"
#include "ergo_expert_cache.h"
#include "ergo_mzg2.h"
#include "ergo_ops.h"
#include "ergo_rocm_ops.h"
#include "ergo_speculate.h"
#include "ergo_tp.h"
#include "k3_io_uring.h"
#include "k3_striped_io.h"
#include "k3_rocm_ops.h"
#include "k3_safetensors.h"
#include "k3_sha256.h"

#include <hip/hip_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

namespace {

constexpr uint32_t kStagingSlots = 8u;
constexpr uint32_t kMzg2TempSlots = 4u;
constexpr uint32_t kTpFillRingSlots = 4u;
constexpr uint32_t kTpFillAckCap = 1024u;
constexpr uint64_t kPageAlign = 4096u;
constexpr uint64_t kStagingSlotBytes = UINT64_C(36) * 1024u * 1024u; /* 36 MiB */

enum TpSliceMode {
    kTpSliceNone = 0,
    kTpSliceQkvR0 = 1,          /* [10240, 8192] -> Q[0:4096], K[8192:8704], V[9216:9728] */
    kTpSliceRowsFirstHalf = 2,  /* [R, C] -> [R/2, C] */
    kTpSliceColsFirstHalf = 3,  /* [R, C] -> [R, C/2] */
    kTpSliceTransOutHalf = 4,   /* src [in, out] -> transpose [out/2, in] (out 0..out/2-1) */
    kTpSliceTransInHalf = 5,    /* src [in, out] -> transpose [out, in/2] (in 0..in/2-1) */
};

struct TpFillJob {
    uint32_t   cmd;          /* ERGO_TP_FILL_RAW or ERGO_TP_FILL_MZG2 or ERGO_TP_FILL_RESET */
    uint32_t   remote_slot;  /* global cache slot >= local_slots */
    uint32_t   sparky_slot;  /* remote_slot - local_slots */
    uint32_t   layer;        /* 1..63 */
    uint32_t   expert_id;    /* 0..255 */
    uint64_t   seq;
    uint32_t   payload_bytes;
    uint8_t   *buf;
    bool       wait_event;
    hipEvent_t copy_event;
};

struct TpFillAckEntry {
    uint32_t remote_slot;
    uint16_t cache_layer;  /* 0..62 */
    uint16_t expert_id;
    bool     ok;
};

/* Raw 4-span sub-regions inside each 36 MiB staging slot (all 4 KiB-aligned). */
constexpr uint64_t kRawSubCap[4] = {
    ERGO_EXPERT_UP_PACKED_BYTES + 8192u,
    ERGO_EXPERT_UP_SCALE_BYTES + 8192u,
    ERGO_EXPERT_DOWN_PACKED_BYTES + 8192u,
    ERGO_EXPERT_DOWN_SCALE_BYTES + 8192u,
};
constexpr uint64_t kRawSubOff[4] = {
    0u,
    kRawSubCap[0],
    kRawSubCap[0] + kRawSubCap[1],
    kRawSubCap[0] + kRawSubCap[1] + kRawSubCap[2],
};
static_assert(kRawSubOff[3] + kRawSubCap[3] <= kStagingSlotBytes,
              "raw staging sub-regions must fit in staging slot");

constexpr uint64_t kCanonicalOff[4] = {
    0u,
    ERGO_EXPERT_UP_PACKED_BYTES,
    ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES,
    ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES +
        ERGO_EXPERT_DOWN_PACKED_BYTES,
};
constexpr uint64_t kCanonicalBytes[4] = {
    ERGO_EXPERT_UP_PACKED_BYTES,
    ERGO_EXPERT_UP_SCALE_BYTES,
    ERGO_EXPERT_DOWN_PACKED_BYTES,
    ERGO_EXPERT_DOWN_SCALE_BYTES,
};

struct LayerWeights {
    float    *attn_pre_norm;
    uint16_t *wqkv;
    float    *q_norm;
    float    *k_norm;
    uint16_t *wo;
    float    *attn_post_norm;
    float    *attn_branch_coeff;
    float    *attn_residual_coeff;

    float    *ffn_pre_norm;
    float    *ffn_post_norm;
    float    *ffn_branch_coeff;
    float    *ffn_residual_coeff;

    /* Layer 0 dense only. */
    uint16_t *dense_up;
    uint16_t *dense_down;

    /* Layers 1..63 MoE only. */
    uint16_t *router_gate;        /* transposed [256, 8192] */
    float    *router_bias;        /* [256] */
    float    *expert_output_norm; /* [256, 8192] */
    uint16_t *shared_up;          /* transposed [8192, 8192] */
    uint16_t *shared_down;        /* transposed [8192, 8192] */
    float    *shared_output_norm; /* [8192] */

    /* Optional Q8_128 static projections (when cfg.static_q8=true). */
    int8_t   *wqkv_q8;        float *wqkv_s;
    int8_t   *wo_q8;          float *wo_s;
    int8_t   *dense_up_q8;    float *dense_up_s;
    int8_t   *dense_down_q8;  float *dense_down_s;
    int8_t   *shared_up_q8;   float *shared_up_s;
    int8_t   *shared_down_q8; float *shared_down_s;
};

struct RawSpanPlan {
    int      fd;
    uint64_t aligned_off;
    uint64_t head_pad;
    uint64_t need_bytes;
    uint32_t read_bytes;
    uint64_t payload_bytes;
};

struct DecodeMissPlan {
    uint32_t       rank;
    uint32_t       expert_id;
    bool           use_mzg2;
    ergo_mzg2_span mzg2_span;
    RawSpanPlan    raw[4];
    uint32_t       raw_spans_done;
};

struct PrefillExpertJob {
    uint32_t       expert_id;
    uint32_t       offset;
    uint32_t       count;
    bool           in_cache;
    uint32_t       cache_slot;
    bool           use_mzg2;
    ergo_mzg2_span mzg2_span;
    RawSpanPlan    raw[4];
    uint64_t       sort_key;
};

void set_error(char *error, size_t size, const char *fmt, ...)
{
    if (!error || size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

double elapsed_sec(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) +
           (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

uint64_t align_up_u64(uint64_t v, uint64_t a)
{
    return (v + a - 1u) / a * a;
}

bool read_proc_kb(const char *path, const char *key, uint64_t *out_bytes)
{
    if (out_bytes) *out_bytes = 0u;
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    char line[256];
    const size_t klen = strlen(key);
    bool found = false;
    while (fgets(line, sizeof line, fp)) {
        if (strncmp(line, key, klen) == 0) {
            unsigned long long kb = 0u;
            if (sscanf(line + klen, "%llu", &kb) == 1) {
                if (out_bytes) *out_bytes = (uint64_t)kb * 1024u;
                found = true;
            }
            break;
        }
    }
    fclose(fp);
    return found;
}

uint64_t splitmix64_next(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31u);
}

struct SamplePair {
    uint32_t id;
    float    val;
};

int compare_sample_desc(const void *a, const void *b)
{
    const SamplePair *sa = (const SamplePair *)a;
    const SamplePair *sb = (const SamplePair *)b;
    if (sa->val > sb->val) return -1;
    if (sa->val < sb->val) return 1;
    return (sa->id < sb->id) ? -1 : 1;
}

bool read_tensor_helper(const k3_st_model  *model,
                        const k3_st_tensor *t,
                        k3_st_read         *rd,
                        char               *error,
                        size_t              error_size)
{
    return k3_st_read_span(model, t->shard, t->physical_offset, t->byte_length,
                           kPageAlign, rd, error, error_size);
}

bool upload_tensor(const k3_st_model *model,
                   const char        *name,
                   void             **out_dev,
                   size_t             expected_bytes,
                   char              *error,
                   size_t             error_size)
{
    const k3_st_tensor *t = k3_st_find(model, name);
    if (!t || t->byte_length != expected_bytes) {
        set_error(error, error_size, "missing or wrong-sized tensor %s", name);
        return false;
    }
    k3_st_read rd;
    if (!read_tensor_helper(model, t, &rd, error, error_size)) {
        return false;
    }
    void *dev = nullptr;
    hipError_t st = hipMalloc(&dev, expected_bytes);
    if (st != hipSuccess) {
        k3_st_read_release(&rd);
        set_error(error, error_size, "hipMalloc(%s, %zu): %s",
                  name, expected_bytes, hipGetErrorString(st));
        return false;
    }
    st = hipMemcpy(dev, rd.data, expected_bytes, hipMemcpyHostToDevice);
    k3_st_read_release(&rd);
    if (st != hipSuccess) {
        (void)hipFree(dev);
        set_error(error, error_size, "hipMemcpy(%s): %s",
                  name, hipGetErrorString(st));
        return false;
    }
    *out_dev = dev;
    return true;
}

bool upload_bf16_transposed(const k3_st_model *model,
                            const char        *name,
                            uint32_t           src_rows,
                            uint32_t           src_cols,
                            uint16_t         **out_dev,
                            char              *error,
                            size_t             error_size)
{
    const size_t expected_bytes = (size_t)src_rows * src_cols * sizeof(uint16_t);
    const k3_st_tensor *t = k3_st_find(model, name);
    if (!t || t->byte_length != expected_bytes) {
        set_error(error, error_size, "missing or wrong-sized tensor %s", name);
        return false;
    }
    k3_st_read rd;
    if (!read_tensor_helper(model, t, &rd, error, error_size)) {
        return false;
    }
    uint16_t *tr = (uint16_t *)malloc(expected_bytes);
    if (!tr) {
        k3_st_read_release(&rd);
        set_error(error, error_size, "OOM transposing %s", name);
        return false;
    }
    const uint16_t *src = (const uint16_t *)rd.data;
    for (uint32_t r = 0u; r < src_rows; r++) {
        for (uint32_t c = 0u; c < src_cols; c++) {
            tr[(size_t)c * src_rows + r] = src[(size_t)r * src_cols + c];
        }
    }
    k3_st_read_release(&rd);
    uint16_t *dev = nullptr;
    hipError_t st = hipMalloc(&dev, expected_bytes);
    if (st != hipSuccess) {
        free(tr);
        set_error(error, error_size, "hipMalloc(%s): %s",
                  name, hipGetErrorString(st));
        return false;
    }
    st = hipMemcpy(dev, tr, expected_bytes, hipMemcpyHostToDevice);
    free(tr);
    if (st != hipSuccess) {
        (void)hipFree(dev);
        set_error(error, error_size, "hipMemcpy(%s): %s",
                  name, hipGetErrorString(st));
        return false;
    }
    *out_dev = dev;
    return true;
}

bool upload_residual_gate(const k3_st_model *model,
                          const char        *name,
                          float            **out_branch_dev,
                          float            **out_res_dev,
                          char              *error,
                          size_t             error_size)
{
    const size_t bytes = (size_t)ERGO_HIDDEN_SIZE * sizeof(float);
    const k3_st_tensor *t = k3_st_find(model, name);
    if (!t || t->byte_length != bytes) {
        set_error(error, error_size, "missing or wrong-sized tensor %s", name);
        return false;
    }
    k3_st_read rd;
    if (!read_tensor_helper(model, t, &rd, error, error_size)) {
        return false;
    }
    float *bc = (float *)malloc(bytes);
    float *rc = (float *)malloc(bytes);
    if (!bc || !rc) {
        free(bc);
        free(rc);
        k3_st_read_release(&rd);
        set_error(error, error_size, "OOM preparing residual gate %s", name);
        return false;
    }
    ergo_residual_gate_prepare(bc, rc, (const float *)rd.data, ERGO_HIDDEN_SIZE);
    k3_st_read_release(&rd);

    float *dbc = nullptr, *drc = nullptr;
    hipError_t st = hipMalloc(&dbc, bytes);
    if (st == hipSuccess) st = hipMalloc(&drc, bytes);
    if (st == hipSuccess) st = hipMemcpy(dbc, bc, bytes, hipMemcpyHostToDevice);
    if (st == hipSuccess) st = hipMemcpy(drc, rc, bytes, hipMemcpyHostToDevice);
    free(bc);
    free(rc);
    if (st != hipSuccess) {
        (void)hipFree(dbc);
        (void)hipFree(drc);
        set_error(error, error_size, "GPU upload residual gate %s: %s",
                  name, hipGetErrorString(st));
        return false;
    }
    *out_branch_dev = dbc;
    *out_res_dev = drc;
    return true;
}

void build_raw_span_plans(const k3_st_model       *model,
                          const ergo_expert_spans *es,
                          RawSpanPlan              out[4])
{
    const int fd = model->shards[es->shard].direct_fd >= 0
                       ? model->shards[es->shard].direct_fd
                       : model->shards[es->shard].fd;
    const uint64_t offs[4] = {
        es->up_packed_offset,
        es->up_scale_offset,
        es->down_packed_offset,
        es->down_scale_offset,
    };
    const uint64_t lens[4] = {
        es->up_packed_bytes,
        es->up_scale_bytes,
        es->down_packed_bytes,
        es->down_scale_bytes,
    };
    for (uint32_t s = 0u; s < 4u; s++) {
        const uint64_t aligned = offs[s] & ~(kPageAlign - 1u);
        const uint64_t pad = offs[s] - aligned;
        const uint64_t need = pad + lens[s];
        const uint64_t rlen = align_up_u64(need, kPageAlign);
        out[s].fd = fd;
        out[s].aligned_off = aligned;
        out[s].head_pad = pad;
        out[s].need_bytes = need;
        out[s].read_bytes = (uint32_t)rlen;
        out[s].payload_bytes = lens[s];
    }
}

int compare_prefill_jobs(const void *a, const void *b)
{
    const PrefillExpertJob *ja = (const PrefillExpertJob *)a;
    const PrefillExpertJob *jb = (const PrefillExpertJob *)b;
    if (ja->sort_key < jb->sort_key) return -1;
    if (ja->sort_key > jb->sort_key) return 1;
    return (ja->expert_id < jb->expert_id) ? -1 : 1;
}

}  // namespace

struct ergo_worker {
    ergo_worker_config cfg;
    ergo_manifest      manifest;
    k3_st_model        st_model;
    bool               manifest_loaded;
    bool               st_opened;

    uint32_t           active_layers; /* 1..64 */
    uint32_t           moe_layers;    /* active_layers > 1 ? active_layers - 1 : 0 */

    /* Optional MZG2 store. */
    ergo_mzg2_store   *mzg2_store;
    bool               owns_mzg2;

    /* Resident weights. */
    float             *tok_embeddings_host; /* [262144, 8192] F32 (8 GiB, host-only) */
    float             *final_norm_dev;      /* [8192] F32 */
    uint16_t          *lm_head_dev;         /* [262144, 8192] BF16 (4 GiB, optional) */
    LayerWeights       layers[ERGO_LAYER_COUNT];

    /* Unified-memory hybrid KV cache (zero-copy HIP-mapped). */
    uint16_t          *kv_k_host[ERGO_LAYER_COUNT];
    uint16_t          *kv_v_host[ERGO_LAYER_COUNT];
    uint16_t          *kv_k_dev[ERGO_LAYER_COUNT];
    uint16_t          *kv_v_dev[ERGO_LAYER_COUNT];
    ergo_kv_cache     *kv;

    /* Routed expert cache (one hipMalloc per MoE layer to avoid single >100 GiB block). */
    ergo_expert_cache *expert_cache;
    uint16_t           cache_slots;
    uint8_t           *cache_layer_dev[ERGO_MOE_LAYER_COUNT];

    /* HIP streams, events, and optional rocBLAS context. */
    hipStream_t        main_stream;
    hipStream_t        expert_stream;
    hipStream_t        demote_stream;
    hipEvent_t         route_ready_event;
    hipEvent_t         expert_done_event;
    hipEvent_t         slot_done_events[kStagingSlots];
    hipEvent_t         demote_done_events[kStagingSlots];
    k3_rocm_blas_context *blas_ctx;

    /* Deferred per-layer MZG2 error check & cache commit (overlaps GPU tail
     * of layer L with main_stream combine + L+1 attention/router!). */
    bool               pending_decode_check;
    uint32_t           pending_decode_layer;
    uint16_t           pending_decode_cache_layer;
    bool               pending_decode_plan_active;
    uint32_t           pending_decode_mzg2_count;
    uint32_t           pending_decode_mzg2_ranks[ERGO_EXPERTS_PER_TOKEN];
    uint32_t           pending_decode_mzg2_eids[ERGO_EXPERTS_PER_TOKEN];
    uint32_t           pending_decode_r1_admit_count;
    uint32_t           pending_decode_r1_admit_slots[ERGO_EXPERTS_PER_TOKEN];
    uint16_t           pending_decode_r1_admit_eids[ERGO_EXPERTS_PER_TOKEN];

    /* Staging + unified io_uring (QD2 O_DIRECT; registers 2*kStagingSlots fixed
     * entries when dual-drive mirror is attached for zero head-of-line blocking). */
    void              *staging_host[kStagingSlots];
    void              *staging_dev[kStagingSlots];
    k3_io_uring       *raw_ring;
    k3_striped_io     *mzg2_ring;
    uint32_t          *mzg2_errors_host;
    uint32_t          *mzg2_errors_dev;
    uint8_t           *mzg2_temp_dev[kMzg2TempSlots];

    /* Scratch buffers (sized for chunk_tokens). */
    float             *hidden_host;        /* [chunk, 8192] F32 HIP-mapped */
    float             *hidden_dev;
    uint16_t          *normed_bf16_dev;    /* [chunk, 8192] */
    uint16_t          *qkv_dev;            /* [chunk, 10240] */
    uint16_t          *q_dev;              /* [chunk, 8192] */
    uint16_t          *k_chunk_dev;        /* [chunk, 1024] */
    uint16_t          *v_chunk_dev;        /* [chunk, 1024] */
    uint16_t          *attn_out_dev;       /* [chunk, 8192] */
    uint16_t          *branch_out_dev;     /* [chunk, 8192] */
    float             *attn_scores_dev;    /* scratch for attention_decode / prefill */
    uint64_t           attn_scores_floats;

    float             *rope_cos_host;      /* [chunk, 64] HIP-mapped */
    float             *rope_cos_dev;
    float             *rope_sin_host;      /* [chunk, 64] HIP-mapped */
    float             *rope_sin_dev;
    float              rope_inv_freq[ERGO_HEAD_DIM / 2u];

    uint16_t          *dense_inter_dev;    /* [chunk, 32768] BF16 */
    uint16_t          *shared_inter_dev;   /* [chunk, 8192] BF16 */
    uint16_t          *shared_out_dev;     /* [chunk, 8192] BF16 */

    float             *router_logits_dev;  /* [chunk, 256] F32 */
    uint32_t          *route_ids_host;     /* [chunk, 8] HIP-mapped */
    uint32_t          *route_ids_dev;
    float             *route_weights_host; /* [chunk, 8] HIP-mapped */
    float             *route_weights_dev;

    uint16_t          *expert_slots_dev;   /* [chunk, 8, 8192] BF16 */
    uint16_t          *decode_inter_dev;   /* [8, 4096] BF16 */

    uint32_t          *prefill_tok_ids_host;  /* [chunk * 8] HIP-mapped */
    uint32_t          *prefill_tok_ids_dev;
    uint32_t          *prefill_rank_ids_host; /* [chunk * 8] HIP-mapped */
    uint32_t          *prefill_rank_ids_dev;
    uint16_t          *prefill_gather_dev;    /* [chunk, 8192] BF16 */
    uint16_t          *prefill_inter_dev;     /* [chunk, 4096] BF16 */
    uint16_t          *prefill_out_dev;       /* [chunk, 8192] BF16 */

    float             *final_logits_dev;   /* [262144] F32 */
    uint32_t          *argmax_id_host;     /* HIP-mapped */
    uint32_t          *argmax_id_dev;
    float             *argmax_val_host;    /* HIP-mapped */
    float             *argmax_val_dev;

    uint32_t           last_chunk_len;
    bool               logits_valid;
    bool               using_bundle;
    uint64_t           estimated_footprint_bytes;
    ergo_worker_stats    stats;
    ergo_decode_profile  decode_profile;
    ergo_prefill_profile prefill_profile;

    /* Lazy scratch buffers for speculative draft verification (only allocated if used). */
    float             *spec_logits_dev;   /* [ERGO_SPEC_MAX_BATCH, local_vocab] F32 */
    float             *spec_logits_host;  /* [ERGO_SPEC_MAX_BATCH, ERGO_VOCAB_SIZE] F32 */
    float             *tp_spec_r1_host;   /* [ERGO_SPEC_MAX_BATCH, r1_vocab] F32 */

    /* Optional route-trace CSV file for Phase 3 offline replay. */
    FILE              *route_trace_fp;
    uint64_t           trace_step_counter;

    /* Reusable CPU logits buffer allocated lazily for temperature > 0 sampling. */
    float             *sample_logits_host;
    SamplePair        *sample_pairs_host;

    /* Deterministic fault injection for transactional rollback tests. */
    bool               fault_enabled;
    uint32_t           fault_layer;
    uint32_t           fault_after_reads;

    /* Hybrid TP=2 (50/50 attn/shared/dense/lm_head) + Exclusive 2-Tier EP=2 (Rank 0). */
    bool               tp_enabled;
    uint32_t           q_heads;
    uint32_t           kv_heads;
    uint32_t           qkv_width;
    uint32_t           q_stride;
    uint32_t           kv_stride;
    uint32_t           dense_inter;
    uint32_t           shared_inter;
    uint32_t           local_vocab;
    uint32_t           tp_local_slots;
    uint32_t           tp_r1_total_slots;
    bool               tp_r1_has_mzg2;
    uint32_t           tp_r1_mzg2_drives;
    struct ergo_rlens_state *rlens;
    ergo_tp_conn       tp_conn;

    /* Cached host + fast hipMalloc GPU wire buffers (only when tp_enabled). */
    float             *tp_hidden_send_host;   /* [chunk, 8192] F32 cached host */
    uint16_t          *tp_send_bf16_host;     /* [chunk, 8192] */
    uint16_t          *tp_send_bf16_dev;
    uint16_t          *tp_recv_bf16_host;     /* [chunk, 8192] */
    uint16_t          *tp_recv_bf16_dev;
    uint16_t          *tp_moe_recv_host;      /* [chunk * 8, 8192] */
    uint16_t          *tp_moe_recv_dev;
    uint32_t          *tp_moe_tok_ids_host;   /* [chunk * 8] */
    uint32_t          *tp_moe_tok_ids_dev;
    uint32_t          *tp_moe_rank_ids_host;  /* [chunk * 8] */
    uint32_t          *tp_moe_rank_ids_dev;
    float             *tp_logits_recv_host;   /* [131072] F32 */
    float             *tp_logits_recv_dev;

    /* Dedicated async link1 Tier-2 fill thread & ring buffer. */
    bool               tp_fill_running;
    bool               tp_fill_stop;
    bool               tp_fill_broken;
    pthread_t          tp_fill_thread;
    pthread_mutex_t    tp_fill_mu;
    pthread_cond_t     tp_fill_cv;
    uint8_t           *tp_fill_ring_bufs[kTpFillRingSlots];
    hipEvent_t         tp_fill_events[kTpFillRingSlots];
    TpFillJob          tp_fill_queue[kTpFillRingSlots];
    uint32_t           tp_fill_head;
    uint32_t           tp_fill_tail;
    uint32_t           tp_fill_count;
    uint32_t           tp_fill_inflight;
    uint64_t           tp_fill_seq;
    TpFillAckEntry     tp_fill_acks[kTpFillAckCap];
    uint32_t           tp_fill_ack_count;
};

static void *tp_fill_thread_main(void *arg)
{
    ergo_worker *w = (ergo_worker *)arg;
    char err[256];
    for (;;) {
        pthread_mutex_lock(&w->tp_fill_mu);
        while (!w->tp_fill_stop && w->tp_fill_count == 0u) {
            pthread_cond_wait(&w->tp_fill_cv, &w->tp_fill_mu);
        }
        if (w->tp_fill_stop && w->tp_fill_count == 0u) {
            pthread_mutex_unlock(&w->tp_fill_mu);
            break;
        }
        TpFillJob job = w->tp_fill_queue[w->tp_fill_head];
        w->tp_fill_inflight = 1u;
        pthread_mutex_unlock(&w->tp_fill_mu);

        bool ok = false;
        if (!w->tp_fill_broken && w->tp_conn.fd1 >= 0) {
            bool copy_ok = true;
            if (job.wait_event) {
                copy_ok = (hipEventSynchronize(job.copy_event) == hipSuccess);
            }
            if (copy_ok) {
                ergo_tp_fill_hdr hdr;
                hdr.cmd = job.cmd;
                hdr.sparky_slot = job.sparky_slot;
                hdr.layer = job.layer;
                hdr.expert_id = job.expert_id;
                hdr.seq = job.seq;
                hdr.payload_bytes = job.payload_bytes;
                ok = ergo_tp_send_two(w->tp_conn.fd1, &hdr, sizeof(hdr),
                                      job.buf, job.payload_bytes, err, sizeof(err));
                if (ok) {
                    ergo_tp_fill_ack ack;
                    ok = ergo_tp_recv_all(w->tp_conn.fd1, &ack, sizeof(ack), err, sizeof(err)) &&
                         ack.seq == job.seq && ack.status == 0u;
                }
            }
            if (!ok) {
                w->tp_fill_broken = true;
            }
        }

        pthread_mutex_lock(&w->tp_fill_mu);
        w->tp_fill_head = (w->tp_fill_head + 1u) % kTpFillRingSlots;
        w->tp_fill_count--;
        w->tp_fill_inflight = 0u;
        if (job.cmd != ERGO_TP_FILL_RESET && w->tp_fill_ack_count < kTpFillAckCap) {
            TpFillAckEntry *ae = &w->tp_fill_acks[w->tp_fill_ack_count++];
            ae->remote_slot = job.remote_slot;
            ae->cache_layer = (uint16_t)(job.layer - 1u);
            ae->expert_id = (uint16_t)job.expert_id;
            ae->ok = ok;
        }
        pthread_cond_broadcast(&w->tp_fill_cv);
        pthread_mutex_unlock(&w->tp_fill_mu);
    }
    return NULL;
}

static bool tp_fill_ring_has_space(ergo_worker *w)
{
    if (!w->tp_fill_running || w->tp_fill_broken) return false;
    pthread_mutex_lock(&w->tp_fill_mu);
    const bool has_space = (w->tp_fill_count < kTpFillRingSlots) && !w->tp_fill_stop;
    pthread_mutex_unlock(&w->tp_fill_mu);
    return has_space;
}

static bool tp_enqueue_fill(ergo_worker *w,
                            uint32_t     cmd,
                            uint32_t     remote_slot,
                            uint32_t     layer,
                            uint32_t     expert_id,
                            const void  *src,
                            uint32_t     payload_bytes,
                            bool         is_dev_ptr,
                            bool         wait_if_full)
{
    if (!w->tp_fill_running || w->tp_fill_broken || payload_bytes > kStagingSlotBytes) {
        return false;
    }
    pthread_mutex_lock(&w->tp_fill_mu);
    while (w->tp_fill_count == kTpFillRingSlots) {
        if (!wait_if_full || w->tp_fill_broken || w->tp_fill_stop) {
            pthread_mutex_unlock(&w->tp_fill_mu);
            w->stats.tp_r1_fills_dropped++;
            return false;
        }
        pthread_cond_wait(&w->tp_fill_cv, &w->tp_fill_mu);
    }
    const uint32_t idx = w->tp_fill_tail;
    uint8_t *dst_buf = w->tp_fill_ring_bufs[idx];
    pthread_mutex_unlock(&w->tp_fill_mu);

    bool wait_ev = false;
    if (payload_bytes > 0u) {
        if (is_dev_ptr) {
            /* Async D2H copy on dedicated demote_stream (off expert_stream critical path!),
             * synced off-thread by tp_fill_thread_main and per-slot before MZG2 overwrite. */
            hipStream_t cstream = w->demote_stream ? w->demote_stream : w->expert_stream;
            if (hipMemcpyAsync(dst_buf, src, payload_bytes, hipMemcpyDeviceToHost,
                               cstream) != hipSuccess ||
                hipEventRecord(w->tp_fill_events[idx], cstream) != hipSuccess) {
                return false;
            }
            wait_ev = true;
        } else {
            memcpy(dst_buf, src, payload_bytes);
        }
    }

    pthread_mutex_lock(&w->tp_fill_mu);
    TpFillJob *j = &w->tp_fill_queue[idx];
    j->cmd = cmd;
    j->remote_slot = remote_slot;
    j->sparky_slot = (remote_slot >= w->tp_local_slots) ? (remote_slot - w->tp_local_slots) : 0u;
    j->layer = layer;
    j->expert_id = expert_id;
    j->seq = ++w->tp_fill_seq;
    j->payload_bytes = payload_bytes;
    j->buf = dst_buf;
    j->wait_event = wait_ev;
    j->copy_event = w->tp_fill_events[idx];
    w->tp_fill_tail = (w->tp_fill_tail + 1u) % kTpFillRingSlots;
    w->tp_fill_count++;
    w->stats.tp_r1_fills_sent++;
    pthread_cond_signal(&w->tp_fill_cv);
    pthread_mutex_unlock(&w->tp_fill_mu);
    return true;
}

static void tp_drain_fill_acks(ergo_worker *w)
{
    if (!w->tp_fill_running || !w->expert_cache) return;
    TpFillAckEntry local[kTpFillAckCap];
    uint32_t n = 0u;
    pthread_mutex_lock(&w->tp_fill_mu);
    n = w->tp_fill_ack_count;
    if (n > 0u) {
        memcpy(local, w->tp_fill_acks, (size_t)n * sizeof(TpFillAckEntry));
        w->tp_fill_ack_count = 0u;
    }
    pthread_mutex_unlock(&w->tp_fill_mu);
    for (uint32_t i = 0u; i < n; ++i) {
        if (local[i].ok) {
            ergo_expert_cache_complete_remote_fill(w->expert_cache, local[i].remote_slot,
                                                   local[i].cache_layer, local[i].expert_id);
            w->stats.tp_r1_fills_acked++;
        } else {
            ergo_expert_cache_cancel_remote_fill(w->expert_cache, local[i].remote_slot);
        }
    }
}

static void tp_flush_fill_queue(ergo_worker *w)
{
    if (!w->tp_fill_running) return;
    (void)tp_enqueue_fill(w, ERGO_TP_FILL_RESET, 0u, 0u, 0u, nullptr, 0u, false, true);
    pthread_mutex_lock(&w->tp_fill_mu);
    while ((w->tp_fill_count > 0u || w->tp_fill_inflight > 0u) && !w->tp_fill_broken) {
        pthread_cond_wait(&w->tp_fill_cv, &w->tp_fill_mu);
    }
    w->tp_fill_ack_count = 0u;
    pthread_mutex_unlock(&w->tp_fill_mu);
}

static void tp_stop_fill_thread(ergo_worker *w)
{
    if (!w->tp_fill_running) return;
    pthread_mutex_lock(&w->tp_fill_mu);
    w->tp_fill_stop = true;
    pthread_cond_broadcast(&w->tp_fill_cv);
    pthread_mutex_unlock(&w->tp_fill_mu);
    pthread_join(w->tp_fill_thread, NULL);
    if (w->tp_conn.fd1 >= 0 && !w->tp_fill_broken) {
        ergo_tp_fill_hdr bye;
        memset(&bye, 0, sizeof(bye));
        bye.cmd = ERGO_TP_FILL_SHUTDOWN;
        char dummy[32];
        (void)ergo_tp_send_all(w->tp_conn.fd1, &bye, sizeof(bye), dummy, sizeof(dummy));
    }
    pthread_cond_destroy(&w->tp_fill_cv);
    pthread_mutex_destroy(&w->tp_fill_mu);
    w->tp_fill_running = false;
}

static uint8_t *cache_slot_dev_ptr(const ergo_worker *w, uint32_t global_slot)
{
    const uint32_t cl = global_slot / (uint32_t)w->cache_slots;
    const uint32_t ls = global_slot % (uint32_t)w->cache_slots;
    return w->cache_layer_dev[cl] + (size_t)ls * ERGO_EXPERT_TOTAL_BYTES;
}

static bool bf16_gemm_dispatch(ergo_worker    *w,
                               void           *out,
                               const void     *weights,
                               const void     *input,
                               uint32_t        num_tokens,
                               uint32_t        rows,
                               uint32_t        cols,
                               hipStream_t     stream)
{
    if (num_tokens == 1u) {
        return k3_rocm_bf16_gemv_bf16(out, weights, input, rows, cols, stream);
    }
    if (w->cfg.use_blas_prefill && w->blas_ctx) {
        return k3_rocm_blas_bf16_gemm_bf16(w->blas_ctx, out, weights, input,
                                           num_tokens, rows, cols, stream);
    }
    return k3_rocm_bf16_gemm_bf16(out, weights, input, num_tokens, rows, cols,
                                  stream);
}

static bool static_proj_dispatch(ergo_worker    *w,
                                 void           *out,
                                 const void     *bf16_weights,
                                 const int8_t   *q8_weights,
                                 const float    *q8_scales,
                                 const void     *input,
                                 uint32_t        num_tokens,
                                 uint32_t        rows,
                                 uint32_t        cols,
                                 hipStream_t     stream)
{
    if (q8_weights && q8_scales) {
        if (num_tokens == 1u) {
            return k3_rocm_q8_128_gemv_bf16(out, q8_weights, q8_scales, input,
                                            rows, cols, stream);
        }
        if (num_tokens >= 16u && (cols % 128u) == 0u) {
            return ergo_rocm_q8_128_gemm_wmma_bf16(out, q8_weights, q8_scales, input,
                                                   num_tokens, rows, cols, stream);
        }
        return k3_rocm_q8_128_gemm_bf16(out, q8_weights, q8_scales, input,
                                        num_tokens, rows, cols, stream);
    }
    return bf16_gemm_dispatch(w, out, bf16_weights, input, num_tokens, rows,
                              cols, stream);
}

static bool upload_static_proj(ergo_worker  *w,
                               const char   *name,
                               uint32_t      rows,
                               uint32_t      cols,
                               bool          transpose_src,
                               uint16_t    **out_bf16,
                               int8_t      **out_q8,
                               float       **out_s,
                               uint16_t     *q8_tmp_dev,
                               char         *error,
                               size_t        error_size)
{
    if (!w->cfg.static_q8) {
        if (transpose_src) {
            return upload_bf16_transposed(&w->st_model, name, cols, rows,
                                          out_bf16, error, error_size);
        }
        return upload_tensor(&w->st_model, name, (void **)out_bf16,
                             (size_t)rows * cols * sizeof(uint16_t),
                             error, error_size);
    }

    const size_t bf16_bytes = (size_t)rows * cols * sizeof(uint16_t);
    const k3_st_tensor *t = k3_st_find(&w->st_model, name);
    if (!t || t->byte_length != bf16_bytes) {
        set_error(error, error_size, "missing or wrong-sized tensor %s", name);
        return false;
    }
    k3_st_read rd;
    if (!read_tensor_helper(&w->st_model, t, &rd, error, error_size)) {
        return false;
    }
    hipError_t st = hipSuccess;
    if (transpose_src) {
        uint16_t *tr = (uint16_t *)malloc(bf16_bytes);
        if (!tr) {
            k3_st_read_release(&rd);
            set_error(error, error_size, "OOM transposing %s", name);
            return false;
        }
        const uint16_t *src = (const uint16_t *)rd.data;
        for (uint32_t r = 0u; r < cols; r++) {
            for (uint32_t c = 0u; c < rows; c++) {
                tr[(size_t)c * cols + r] = src[(size_t)r * rows + c];
            }
        }
        k3_st_read_release(&rd);
        st = hipMemcpy(q8_tmp_dev, tr, bf16_bytes, hipMemcpyHostToDevice);
        free(tr);
    } else {
        st = hipMemcpy(q8_tmp_dev, rd.data, bf16_bytes, hipMemcpyHostToDevice);
        k3_st_read_release(&rd);
    }
    if (st != hipSuccess) {
        set_error(error, error_size, "hipMemcpy(%s) for Q8 failed: %s",
                  name, hipGetErrorString(st));
        return false;
    }

    const size_t q8_bytes = (size_t)rows * cols;
    const size_t sc_bytes = (size_t)rows * (cols / 128u) * sizeof(float);
    int8_t *dq = nullptr;
    float *ds = nullptr;
    st = hipMalloc(&dq, q8_bytes);
    if (st == hipSuccess) st = hipMalloc(&ds, sc_bytes);
    if (st != hipSuccess) {
        (void)hipFree(dq);
        (void)hipFree(ds);
        set_error(error, error_size, "hipMalloc Q8(%s): %s",
                  name, hipGetErrorString(st));
        return false;
    }
    if (!k3_rocm_bf16_quantize_q8_128(dq, ds, q8_tmp_dev, rows, cols, w->main_stream) ||
        hipStreamSynchronize(w->main_stream) != hipSuccess) {
        (void)hipFree(dq);
        (void)hipFree(ds);
        set_error(error, error_size, "quantize Q8_128(%s) failed", name);
        return false;
    }
    *out_q8 = dq;
    *out_s = ds;
    return true;
}

static bool mxfp4_prefill_dispatch(const ergo_worker *w,
                                   void              *out,
                                   const void        *packed,
                                   const void        *scales,
                                   const void        *input,
                                   uint32_t           num_tokens,
                                   uint32_t           rows,
                                   uint32_t           cols,
                                   hipStream_t        stream)
{
    if (num_tokens == 1u) {
        return k3_rocm_mxfp4_gemv_bf16(out, packed, scales, input, rows, cols,
                                       stream);
    }
    if (w->cfg.exact_mxfp4_prefill || num_tokens <= ERGO_SPEC_MAX_BATCH) {
        return k3_rocm_mxfp4_gemv_rows_bf16(out, packed, scales, input,
                                            num_tokens, rows, cols, stream);
    }
    if (num_tokens >= 16u && (cols % 64u) == 0u) {
        return ergo_rocm_mxfp4_gemm_wmma_bf16(out, packed, scales, input,
                                              num_tokens, rows, cols, stream);
    }
    return k3_rocm_mxfp4_gemm_tiled_bf16(out, packed, scales, input,
                                         num_tokens, rows, cols, 16u, stream);
}

static void drain_ring_ignore(k3_io_uring *ring)
{
    if (!ring) return;
    k3_io_completion comps[32];
    char dummy[64];
    while (k3_io_uring_outstanding(ring) > 0u) {
        uint16_t got = 0u;
        if (!k3_io_uring_wait(ring, comps, 32u, &got, dummy, sizeof dummy)) {
            break;
        }
    }
}

static bool upload_static_proj_sliced(ergo_worker *w,
                                      const char  *name,
                                      uint32_t     full_rows,
                                      uint32_t     full_cols,
                                      TpSliceMode  slice,
                                      bool         transpose_src,
                                      uint16_t   **out_bf16,
                                      int8_t     **out_q8,
                                      float      **out_s,
                                      uint16_t    *q8_tmp_dev,
                                      char        *error,
                                      size_t       error_size)
{
    if (slice == kTpSliceNone) {
        return upload_static_proj(w, name, full_rows, full_cols, transpose_src,
                                  out_bf16, out_q8, out_s, q8_tmp_dev, error, error_size);
    }

    const size_t full_bytes = (size_t)full_rows * full_cols * sizeof(uint16_t);
    const k3_st_tensor *t = k3_st_find(&w->st_model, name);
    if (!t || t->byte_length != full_bytes) {
        set_error(error, error_size, "missing or wrong-sized tensor %s", name);
        return false;
    }
    k3_st_read rd;
    if (!read_tensor_helper(&w->st_model, t, &rd, error, error_size)) {
        return false;
    }

    uint32_t dst_rows = full_rows, dst_cols = full_cols;
    switch (slice) {
        case kTpSliceQkvR0:          dst_rows = full_rows / 2u; dst_cols = full_cols; break;
        case kTpSliceRowsFirstHalf:  dst_rows = full_rows / 2u; dst_cols = full_cols; break;
        case kTpSliceColsFirstHalf:  dst_rows = full_rows; dst_cols = full_cols / 2u; break;
        case kTpSliceTransOutHalf:   dst_rows = full_rows / 2u; dst_cols = full_cols; break;
        case kTpSliceTransInHalf:    dst_rows = full_rows; dst_cols = full_cols / 2u; break;
        default: break;
    }
    const size_t dst_bytes = (size_t)dst_rows * dst_cols * sizeof(uint16_t);
    uint16_t *packed = (uint16_t *)malloc(dst_bytes);
    if (!packed) {
        k3_st_read_release(&rd);
        set_error(error, error_size, "OOM slicing %s", name);
        return false;
    }

    const uint16_t *src = (const uint16_t *)rd.data;
    if (slice == kTpSliceQkvR0) {
        /* wqkv [10240, 8192]: Q[0..4095], K[8192..8703], V[9216..9727] */
        const size_t q_b = (size_t)4096u * full_cols * sizeof(uint16_t);
        const size_t kv_b = (size_t)512u * full_cols * sizeof(uint16_t);
        memcpy(packed, src, q_b);
        memcpy(packed + (size_t)4096u * full_cols, src + (size_t)8192u * full_cols, kv_b);
        memcpy(packed + (size_t)4608u * full_cols, src + (size_t)9216u * full_cols, kv_b);
    } else if (slice == kTpSliceRowsFirstHalf) {
        memcpy(packed, src, dst_bytes);
    } else if (slice == kTpSliceColsFirstHalf) {
        for (uint32_t r = 0u; r < dst_rows; ++r) {
            memcpy(packed + (size_t)r * dst_cols,
                   src + (size_t)r * full_cols,
                   (size_t)dst_cols * sizeof(uint16_t));
        }
    } else if (slice == kTpSliceTransOutHalf) {
        /* src stored [in=full_cols, out=full_rows]; want [out 0..dst_rows-1, in 0..full_cols-1] */
        for (uint32_t r = 0u; r < full_cols; ++r) {
            for (uint32_t c = 0u; c < dst_rows; ++c) {
                packed[(size_t)c * full_cols + r] = src[(size_t)r * full_rows + c];
            }
        }
    } else if (slice == kTpSliceTransInHalf) {
        /* src stored [in=full_cols, out=full_rows]; want [out 0..full_rows-1, in 0..dst_cols-1] */
        for (uint32_t r = 0u; r < dst_cols; ++r) {
            for (uint32_t c = 0u; c < full_rows; ++c) {
                packed[(size_t)c * dst_cols + r] = src[(size_t)r * full_rows + c];
            }
        }
    }
    k3_st_read_release(&rd);

    if (!w->cfg.static_q8) {
        uint16_t *dev = nullptr;
        hipError_t st = hipMalloc(&dev, dst_bytes);
        if (st == hipSuccess) st = hipMemcpy(dev, packed, dst_bytes, hipMemcpyHostToDevice);
        free(packed);
        if (st != hipSuccess) {
            (void)hipFree(dev);
            set_error(error, error_size, "GPU upload slice %s: %s", name, hipGetErrorString(st));
            return false;
        }
        *out_bf16 = dev;
        return true;
    }

    hipError_t st = hipMemcpy(q8_tmp_dev, packed, dst_bytes, hipMemcpyHostToDevice);
    free(packed);
    if (st != hipSuccess) {
        set_error(error, error_size, "hipMemcpy Q8 slice %s: %s", name, hipGetErrorString(st));
        return false;
    }
    const size_t q8_bytes = (size_t)dst_rows * dst_cols;
    const size_t sc_bytes = (size_t)dst_rows * (dst_cols / 128u) * sizeof(float);
    int8_t *dq = nullptr;
    float *ds = nullptr;
    st = hipMalloc(&dq, q8_bytes);
    if (st == hipSuccess) st = hipMalloc(&ds, sc_bytes);
    if (st != hipSuccess ||
        !k3_rocm_bf16_quantize_q8_128(dq, ds, q8_tmp_dev, dst_rows, dst_cols, w->main_stream) ||
        hipStreamSynchronize(w->main_stream) != hipSuccess) {
        (void)hipFree(dq);
        (void)hipFree(ds);
        set_error(error, error_size, "quantize Q8 slice %s failed", name);
        return false;
    }
    *out_q8 = dq;
    *out_s = ds;
    return true;
}

static bool load_layer_weights(ergo_worker *w,
                               uint32_t     layer,
                               uint16_t    *q8_tmp_dev,
                               char        *error,
                               size_t       error_size)
{
    LayerWeights *lw = &w->layers[layer];
    char name[192];
    const size_t h_f32 = (size_t)ERGO_HIDDEN_SIZE * sizeof(float);
    const size_t hd_f32 = (size_t)ERGO_HEAD_DIM * sizeof(float);

    snprintf(name, sizeof name, "layers.%u.attention_norm.weight", layer);
    if (!upload_tensor(&w->st_model, name, (void **)&lw->attn_pre_norm, h_f32,
                       error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.attention.wqkv.weight", layer);
    if (!upload_static_proj_sliced(w, name, ERGO_QKV_WIDTH, ERGO_HIDDEN_SIZE,
                                   w->tp_enabled ? kTpSliceQkvR0 : kTpSliceNone, false,
                                   &lw->wqkv, &lw->wqkv_q8, &lw->wqkv_s, q8_tmp_dev,
                                   error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.attention.q_norm.weight", layer);
    if (!upload_tensor(&w->st_model, name, (void **)&lw->q_norm, hd_f32,
                       error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.attention.k_norm.weight", layer);
    if (!upload_tensor(&w->st_model, name, (void **)&lw->k_norm, hd_f32,
                       error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.attention.wo.weight", layer);
    if (!upload_static_proj_sliced(w, name, ERGO_HIDDEN_SIZE, ERGO_HIDDEN_SIZE,
                                   w->tp_enabled ? kTpSliceColsFirstHalf : kTpSliceNone, false,
                                   &lw->wo, &lw->wo_q8, &lw->wo_s, q8_tmp_dev,
                                   error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.post_attention_norm.weight", layer);
    if (!upload_tensor(&w->st_model, name, (void **)&lw->attn_post_norm, h_f32,
                       error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.post_attention_residual.scale", layer);
    if (!upload_residual_gate(&w->st_model, name, &lw->attn_branch_coeff,
                              &lw->attn_residual_coeff, error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.ffn_norm.weight", layer);
    if (!upload_tensor(&w->st_model, name, (void **)&lw->ffn_pre_norm, h_f32,
                       error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.post_ffn_norm.weight", layer);
    if (!upload_tensor(&w->st_model, name, (void **)&lw->ffn_post_norm, h_f32,
                       error, error_size)) return false;

    snprintf(name, sizeof name, "layers.%u.post_ffn_residual.scale", layer);
    if (!upload_residual_gate(&w->st_model, name, &lw->ffn_branch_coeff,
                              &lw->ffn_residual_coeff, error, error_size)) return false;

    if (ergo_layer_is_dense(layer)) {
        snprintf(name, sizeof name, "layers.%u.feed_forward.up.weight", layer);
        if (!upload_static_proj_sliced(w, name, ERGO_DENSE_INTERMEDIATE_SIZE,
                                       ERGO_HIDDEN_SIZE,
                                       w->tp_enabled ? kTpSliceRowsFirstHalf : kTpSliceNone, false,
                                       &lw->dense_up, &lw->dense_up_q8, &lw->dense_up_s,
                                       q8_tmp_dev, error, error_size)) return false;

        snprintf(name, sizeof name, "layers.%u.feed_forward.down.weight", layer);
        if (!upload_static_proj_sliced(w, name, ERGO_HIDDEN_SIZE,
                                       ERGO_DENSE_INTERMEDIATE_SIZE,
                                       w->tp_enabled ? kTpSliceColsFirstHalf : kTpSliceNone, false,
                                       &lw->dense_down, &lw->dense_down_q8,
                                       &lw->dense_down_s, q8_tmp_dev,
                                       error, error_size)) return false;
    } else {
        /* Checkpoint stores gate_kernel [8192, 256], shared_up [8192, 8192],
         * shared_down [8192, 8192] transposed as [in, out] -> transpose on load! */
        snprintf(name, sizeof name, "layers.%u.feed_forward.gate_kernel", layer);
        if (!upload_bf16_transposed(&w->st_model, name, ERGO_HIDDEN_SIZE,
                                    ERGO_ROUTED_EXPERTS_PER_LAYER,
                                    &lw->router_gate, error, error_size)) return false;

        snprintf(name, sizeof name, "layers.%u.feed_forward.router_bias", layer);
        if (!upload_tensor(&w->st_model, name, (void **)&lw->router_bias,
                           (size_t)ERGO_ROUTED_EXPERTS_PER_LAYER * sizeof(float),
                           error, error_size)) return false;

        snprintf(name, sizeof name, "layers.%u.feed_forward.expert_output_norm.scale", layer);
        if (!upload_tensor(&w->st_model, name, (void **)&lw->expert_output_norm,
                           (size_t)ERGO_ROUTED_EXPERTS_PER_LAYER * ERGO_HIDDEN_SIZE * sizeof(float),
                           error, error_size)) return false;

        snprintf(name, sizeof name, "layers.%u.feed_forward.shared_up_proj", layer);
        if (!upload_static_proj_sliced(w, name, ERGO_SHARED_INTERMEDIATE_SIZE,
                                       ERGO_HIDDEN_SIZE,
                                       w->tp_enabled ? kTpSliceTransOutHalf : kTpSliceNone, true,
                                       &lw->shared_up, &lw->shared_up_q8, &lw->shared_up_s,
                                       q8_tmp_dev, error, error_size)) return false;

        snprintf(name, sizeof name, "layers.%u.feed_forward.shared_down_proj", layer);
        if (!upload_static_proj_sliced(w, name, ERGO_HIDDEN_SIZE,
                                       ERGO_SHARED_INTERMEDIATE_SIZE,
                                       w->tp_enabled ? kTpSliceTransInHalf : kTpSliceNone, true,
                                       &lw->shared_down, &lw->shared_down_q8,
                                       &lw->shared_down_s, q8_tmp_dev,
                                       error, error_size)) return false;

        snprintf(name, sizeof name, "layers.%u.feed_forward.shared_expert_output_norm.scale", layer);
        if (!upload_tensor(&w->st_model, name, (void **)&lw->shared_output_norm,
                           h_f32, error, error_size)) return false;
    }
    return true;
}

static void free_layer_weights(LayerWeights *lw)
{
    (void)hipFree(lw->attn_pre_norm);
    (void)hipFree(lw->wqkv);
    (void)hipFree(lw->q_norm);
    (void)hipFree(lw->k_norm);
    (void)hipFree(lw->wo);
    (void)hipFree(lw->attn_post_norm);
    (void)hipFree(lw->attn_branch_coeff);
    (void)hipFree(lw->attn_residual_coeff);
    (void)hipFree(lw->ffn_pre_norm);
    (void)hipFree(lw->ffn_post_norm);
    (void)hipFree(lw->ffn_branch_coeff);
    (void)hipFree(lw->ffn_residual_coeff);
    (void)hipFree(lw->dense_up);
    (void)hipFree(lw->dense_down);
    (void)hipFree(lw->router_gate);
    (void)hipFree(lw->router_bias);
    (void)hipFree(lw->expert_output_norm);
    (void)hipFree(lw->shared_up);
    (void)hipFree(lw->shared_down);
    (void)hipFree(lw->shared_output_norm);
    (void)hipFree(lw->wqkv_q8);
    (void)hipFree(lw->wqkv_s);
    (void)hipFree(lw->wo_q8);
    (void)hipFree(lw->wo_s);
    (void)hipFree(lw->dense_up_q8);
    (void)hipFree(lw->dense_up_s);
    (void)hipFree(lw->dense_down_q8);
    (void)hipFree(lw->dense_down_s);
    (void)hipFree(lw->shared_up_q8);
    (void)hipFree(lw->shared_up_s);
    (void)hipFree(lw->shared_down_q8);
    (void)hipFree(lw->shared_down_s);
    memset(lw, 0, sizeof *lw);
}

static bool launch_decode_expert_from_canonical(ergo_worker   *w,
                                                uint32_t       rank,
                                                const uint8_t *slot_dev)
{
    uint16_t *inter = w->decode_inter_dev + (size_t)rank * ERGO_MOE_INTERMEDIATE_SIZE;
    uint16_t *out = w->expert_slots_dev + (size_t)rank * ERGO_HIDDEN_SIZE;
    return ergo_rocm_mxfp4_gemv_bf16_opt(
               inter,
               slot_dev + kCanonicalOff[0],
               slot_dev + kCanonicalOff[1],
               w->normed_bf16_dev,
               ERGO_MOE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE, true, w->expert_stream) &&
           ergo_rocm_mxfp4_gemv_bf16_opt(
               out,
               slot_dev + kCanonicalOff[2],
               slot_dev + kCanonicalOff[3],
               inter,
               ERGO_HIDDEN_SIZE, ERGO_MOE_INTERMEDIATE_SIZE, false, w->expert_stream);
}

static bool launch_decode_expert_from_raw_staging(ergo_worker       *w,
                                                  uint32_t           rank,
                                                  const RawSpanPlan  raw[4],
                                                  uint8_t           *admit_dest)
{
    const uint8_t *base = (const uint8_t *)w->staging_dev[rank];
    const uint8_t *p[4] = {
        base + kRawSubOff[0] + raw[0].head_pad,
        base + kRawSubOff[1] + raw[1].head_pad,
        base + kRawSubOff[2] + raw[2].head_pad,
        base + kRawSubOff[3] + raw[3].head_pad,
    };
    uint16_t *inter = w->decode_inter_dev + (size_t)rank * ERGO_MOE_INTERMEDIATE_SIZE;
    uint16_t *out = w->expert_slots_dev + (size_t)rank * ERGO_HIDDEN_SIZE;
    if (!ergo_rocm_mxfp4_gemv_bf16_opt(inter, p[0], p[1], w->normed_bf16_dev,
                                       ERGO_MOE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE,
                                       true, w->expert_stream) ||
        !ergo_rocm_mxfp4_gemv_bf16_opt(out, p[2], p[3], inter,
                                       ERGO_HIDDEN_SIZE, ERGO_MOE_INTERMEDIATE_SIZE,
                                       false, w->expert_stream)) {
        return false;
    }
    if (admit_dest) {
        for (uint32_t s = 0u; s < 4u; s++) {
            if (hipMemcpyAsync(admit_dest + kCanonicalOff[s], p[s],
                               kCanonicalBytes[s], hipMemcpyDeviceToDevice,
                               w->expert_stream) != hipSuccess) {
                return false;
            }
        }
    }
    return true;
}

static void abort_pending_decode_layer(ergo_worker *w)
{
    if (!w->pending_decode_check) return;
    if (w->expert_stream) (void)hipStreamSynchronize(w->expert_stream);
    if (w->expert_cache) {
        for (uint32_t i = 0u; i < w->pending_decode_r1_admit_count; ++i) {
            if (w->pending_decode_r1_admit_slots[i] != ERGO_EXPERT_CACHE_NO_SLOT) {
                ergo_expert_cache_cancel_remote_fill(w->expert_cache,
                                                     w->pending_decode_r1_admit_slots[i]);
            }
        }
        if (w->pending_decode_plan_active) {
            ergo_expert_cache_abort(w->expert_cache);
        }
    }
    w->pending_decode_check = false;
    w->pending_decode_plan_active = false;
    w->pending_decode_mzg2_count = 0u;
    w->pending_decode_r1_admit_count = 0u;
}

static bool finalize_pending_decode_layer(ergo_worker *w,
                                          char        *error,
                                          size_t       error_size)
{
    if (!w->pending_decode_check) return true;
    for (uint32_t i = 0u; i < w->pending_decode_mzg2_count; i++) {
        const uint32_t r = w->pending_decode_mzg2_ranks[i];
        if (w->mzg2_errors_host[r] != 0u) {
            set_error(error, error_size,
                      "layer-%u MZG2 integrity error expert-%u flags=0x%x",
                      w->pending_decode_layer,
                      w->pending_decode_mzg2_eids[i],
                      w->mzg2_errors_host[r]);
            if (w->expert_cache) {
                for (uint32_t j = 0u; j < w->pending_decode_r1_admit_count; ++j) {
                    if (w->pending_decode_r1_admit_slots[j] != ERGO_EXPERT_CACHE_NO_SLOT) {
                        ergo_expert_cache_cancel_remote_fill(w->expert_cache,
                                                             w->pending_decode_r1_admit_slots[j]);
                    }
                }
                if (w->pending_decode_plan_active) {
                    ergo_expert_cache_abort(w->expert_cache);
                }
            }
            w->pending_decode_check = false;
            w->pending_decode_plan_active = false;
            w->pending_decode_mzg2_count = 0u;
            w->pending_decode_r1_admit_count = 0u;
            return false;
        }
    }
    if (w->pending_decode_plan_active && w->expert_cache) {
        if (!ergo_expert_cache_commit(w->expert_cache, error, error_size)) {
            for (uint32_t j = 0u; j < w->pending_decode_r1_admit_count; ++j) {
                if (w->pending_decode_r1_admit_slots[j] != ERGO_EXPERT_CACHE_NO_SLOT) {
                    ergo_expert_cache_cancel_remote_fill(w->expert_cache,
                                                         w->pending_decode_r1_admit_slots[j]);
                }
            }
            w->pending_decode_check = false;
            w->pending_decode_plan_active = false;
            w->pending_decode_mzg2_count = 0u;
            w->pending_decode_r1_admit_count = 0u;
            return false;
        }
    }
    if (w->expert_cache) {
        for (uint32_t j = 0u; j < w->pending_decode_r1_admit_count; ++j) {
            ergo_expert_cache_complete_remote_decode_admit(
                w->expert_cache,
                w->pending_decode_r1_admit_slots[j],
                w->pending_decode_cache_layer,
                w->pending_decode_r1_admit_eids[j]);
        }
    }
    w->pending_decode_check = false;
    w->pending_decode_plan_active = false;
    w->pending_decode_mzg2_count = 0u;
    w->pending_decode_r1_admit_count = 0u;
    return true;
}

#include "ergo_worker_rlens.inc"

static bool run_moe_decode(ergo_worker          *w,
                           uint32_t              layer,
                           const struct timespec *layer_t0,
                           char                 *error,
                           size_t                error_size)
{
    const LayerWeights *lw = &w->layers[layer];
    const uint16_t cache_layer = (uint16_t)(layer - 1u);

    /* 1. Router logits + top-8 on main_stream; record event, then immediately
     *    launch Shared Expert on main_stream to overlap with SSD miss reads! */
    if (!ergo_rocm_ordered_bf16_gemv_f32(w->router_logits_dev, lw->router_gate,
                                         w->normed_bf16_dev,
                                         ERGO_ROUTED_EXPERTS_PER_LAYER,
                                         ERGO_HIDDEN_SIZE, w->main_stream) ||
        !ergo_rocm_router_topk(w->route_ids_dev, w->route_weights_dev,
                               w->router_logits_dev, lw->router_bias, 1u,
                               ERGO_ROUTED_EXPERTS_PER_LAYER,
                               ERGO_EXPERTS_PER_TOKEN,
                               (float)ERGO_ROUTED_SCALING_FACTOR, true,
                               w->main_stream)) {
        set_error(error, error_size, "layer-%u router launch failed", layer);
        return false;
    }
    if (hipEventRecord(w->route_ready_event, w->main_stream) != hipSuccess) {
        set_error(error, error_size, "layer-%u hipEventRecord failed", layer);
        return false;
    }

    /* Optional Delta=1.0 R-Lens hint GEMV IMMEDIATELY after route_ready_event
     * (before shared expert!) so ev_hint completes in ~0.03 ms instead of waiting
     * behind shared_up/down (~0.4 ms) — eliminates hint_wait stall on 0-miss layers! */
    bool rl_hint_launched = false;
    ergo_rlens_state *const rl = (!w->tp_enabled) ? w->rlens : nullptr;
    if (rl && layer + 1u < w->active_layers &&
        (rl->cfg.mode == ERGO_RLENS_SHADOW_D1 || rl->cfg.mode == ERGO_RLENS_B1B_D1 ||
         rl->cfg.mode == ERGO_RLENS_R32_D1 || rl->cfg.mode == ERGO_RLENS_DUMP_CALIB)) {
        const LayerWeights *nlw = &w->layers[layer + 1u];
        if (!ergo_rocm_ordered_bf16_gemv_f32(rl->zraw_dev, nlw->router_gate,
                                             w->normed_bf16_dev,
                                             ERGO_ROUTED_EXPERTS_PER_LAYER,
                                             ERGO_HIDDEN_SIZE, w->main_stream)) {
            set_error(error, error_size, "layer-%u R-Lens zraw GEMV failed", layer);
            return false;
        }
        if (rl->cfg.mode == ERGO_RLENS_R32_D1 && rl->r32_loaded && rl->r32_V_dev[layer + 1u]) {
            if (!ergo_rocm_ordered_bf16_gemv_f32(rl->vtmp_dev, rl->r32_V_dev[layer + 1u],
                                                 w->normed_bf16_dev,
                                                 rl->r32_rank,
                                                 ERGO_HIDDEN_SIZE, w->main_stream)) {
                set_error(error, error_size, "layer-%u R-Lens V GEMV failed", layer);
                return false;
            }
        }
        if (hipEventRecord(rl->ev_hint, w->main_stream) != hipSuccess) {
            set_error(error, error_size, "layer-%u R-Lens ev_hint record failed", layer);
            return false;
        }
        rl_hint_launched = true;
    }

    /* Enqueue shared expert right behind router + hint on main_stream. */
    if (!static_proj_dispatch(w, w->shared_inter_dev, lw->shared_up,
                              lw->shared_up_q8, lw->shared_up_s,
                              w->normed_bf16_dev, 1u,
                              w->shared_inter,
                              ERGO_HIDDEN_SIZE, w->main_stream) ||
        !ergo_rocm_relu2_bf16(w->shared_inter_dev, w->shared_inter_dev,
                              w->shared_inter, w->main_stream) ||
        !static_proj_dispatch(w, w->shared_out_dev, lw->shared_down,
                              lw->shared_down_q8, lw->shared_down_s,
                              w->shared_inter_dev, 1u,
                              ERGO_HIDDEN_SIZE,
                              w->shared_inter, w->main_stream)) {
        set_error(error, error_size, "layer-%u shared expert launch failed", layer);
        return false;
    }

    /* Wait ONLY for router completion (NOT shared expert!) to start SSD reads. */
    if (hipEventSynchronize(w->route_ready_event) != hipSuccess) {
        set_error(error, error_size, "layer-%u wait route_ready failed", layer);
        return false;
    }
    struct timespec t_route_ready;
    clock_gettime(CLOCK_MONOTONIC, &t_route_ready);
    const double wait_ms = elapsed_sec(*layer_t0, t_route_ready) * 1e3;
    if (layer == 1u) {
        w->decode_profile.l0_plus_l1_wait_ms += wait_ms;
    } else {
        w->decode_profile.attn_router_wait_ms += wait_ms;
    }

    /* Previous layer's expert_stream is guaranteed complete now (main_stream
     * waited on expert_done_event before running this layer's router). Verify
     * its MZG2 integrity flags and commit its cache plan before touching
     * staging or mzg2_errors_dev for this layer. */
    if (!finalize_pending_decode_layer(w, error, error_size)) {
        return false;
    }
    const double rl_route_ready_s = rl ? ergo_rlens_now_s() : 0.0;
    if (rl && rl->cfg.mode == ERGO_RLENS_SHADOW_D1 &&
        rl->pending_active && rl->pending_layer == layer) {
        const double lead_ms = (rl_route_ready_s - rl->pending_submit_s) * 1e3;
        if (rl->pending_prev_had_misses) {
            rl->stats.shadow_miss_sum_ms += lead_ms;
            rl->stats.shadow_miss_n++;
            ergo_rlens_push_sample(&rl->shadow_miss_ms, &rl->shadow_miss_n, &rl->shadow_miss_cap, lead_ms);
        } else {
            rl->stats.shadow_0miss_sum_ms += lead_ms;
            rl->stats.shadow_0miss_n++;
            ergo_rlens_push_sample(&rl->shadow_0miss_ms, &rl->shadow_0miss_n, &rl->shadow_0miss_cap, lead_ms);
        }
        rl->pending_active = false;
        rl->pending_layer = 0u;
    }
    if (rl && rl->cfg.mode == ERGO_RLENS_DUMP_CALIB && rl->dump_fp) {
        if (layer >= 2u && rl->dump_prev_valid) {
            if (hipMemcpy(rl->dump_true_z, w->router_logits_dev,
                          sizeof(rl->dump_true_z), hipMemcpyDeviceToHost) == hipSuccess) {
                uint32_t ltag = layer;
                (void)fwrite(&ltag, sizeof(uint32_t), 1u, rl->dump_fp);
                (void)fwrite(rl->dump_prev_h, sizeof(uint16_t), ERGO_HIDDEN_SIZE, rl->dump_fp);
                (void)fwrite(rl->dump_prev_zraw, sizeof(float), ERGO_ROUTED_EXPERTS_PER_LAYER, rl->dump_fp);
                (void)fwrite(rl->dump_true_z, sizeof(float), ERGO_ROUTED_EXPERTS_PER_LAYER, rl->dump_fp);
            }
        }
        if (layer + 1u < w->active_layers && rl_hint_launched && rl->dump_prev_h) {
            (void)hipEventSynchronize(rl->ev_hint);
            (void)hipMemcpy(rl->dump_prev_h, w->normed_bf16_dev,
                            (size_t)ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipMemcpyDeviceToHost);
            memcpy(rl->dump_prev_zraw, rl->zraw_host, sizeof(rl->dump_prev_zraw));
            rl->dump_prev_valid = true;
        } else {
            rl->dump_prev_valid = false;
        }
    }

    if (hipStreamWaitEvent(w->expert_stream, w->route_ready_event, 0u) != hipSuccess) {
        set_error(error, error_size, "layer-%u expert_stream wait failed", layer);
        return false;
    }

    uint16_t ids16[ERGO_EXPERTS_PER_TOKEN];
    for (uint32_t k = 0u; k < ERGO_EXPERTS_PER_TOKEN; k++) {
        ids16[k] = (uint16_t)w->route_ids_host[k];
    }

    /* Dual-NVMe TP=2+EP=2: when Rank 1 has a local MZG2 mirror and >=2 experts miss,
     * offload half of the misses to Rank 1's local NVMe in parallel with Rank 0's NVMe. */
    bool offload_r1_nvme[ERGO_EXPERTS_PER_TOKEN];
    memset(offload_r1_nvme, 0, sizeof offload_r1_nvme);
    if (w->tp_enabled && w->tp_r1_has_mzg2 && w->mzg2_store && w->expert_cache) {
        uint32_t miss_ranks[ERGO_EXPERTS_PER_TOKEN];
        uint32_t mn = 0u;
        ergo_mzg2_span dummy_span;
        for (uint32_t r = 0u; r < ERGO_EXPERTS_PER_TOKEN; r++) {
            if (ergo_expert_cache_lookup(w->expert_cache, cache_layer, ids16[r]) ==
                    ERGO_EXPERT_CACHE_NO_SLOT &&
                ergo_mzg2_store_span(w->mzg2_store, layer, ids16[r], &dummy_span)) {
                miss_ranks[mn++] = r;
            }
        }
        const uint32_t offload_n = mn / 2u;
        for (uint32_t i = 0u; i < offload_n; i++) {
            offload_r1_nvme[miss_ranks[mn - 1u - i]] = true;
        }
    }

    ergo_expert_cache_access accesses[ERGO_EXPERTS_PER_TOKEN];
    memset(accesses, 0, sizeof accesses);
    bool plan_active = false;
    if (w->expert_cache) {
        uint16_t plan_ids[ERGO_EXPERTS_PER_TOKEN];
        uint32_t plan_ranks[ERGO_EXPERTS_PER_TOKEN];
        uint16_t plan_n = 0u;
        for (uint32_t r = 0u; r < ERGO_EXPERTS_PER_TOKEN; r++) {
            if (!offload_r1_nvme[r]) {
                plan_ids[plan_n] = ids16[r];
                plan_ranks[plan_n] = r;
                plan_n++;
            }
        }
        if (plan_n > 0u) {
            ergo_expert_cache_access plan_acc[ERGO_EXPERTS_PER_TOKEN];
            memset(plan_acc, 0, sizeof plan_acc);
            if (!ergo_expert_cache_plan(w->expert_cache, cache_layer, plan_ids,
                                        plan_n, plan_acc, error, error_size)) {
                return false;
            }
            for (uint16_t i = 0u; i < plan_n; i++) {
                accesses[plan_ranks[i]] = plan_acc[i];
            }
            plan_active = true;
        }
    }

    uint32_t r1_admit_slots[ERGO_EXPERTS_PER_TOKEN];
    uint16_t r1_admit_eids[ERGO_EXPERTS_PER_TOKEN];
    uint32_t r1_admit_count = 0u;

    auto abort_plan = [&]() {
        drain_ring_ignore(w->raw_ring);
        k3_striped_io_drain_ignore(w->mzg2_ring);
        ergo_rlens_drain_all(w);
        (void)hipStreamSynchronize(w->expert_stream);
        if (w->expert_cache) {
            for (uint32_t i = 0u; i < r1_admit_count; ++i) {
                if (r1_admit_slots[i] != ERGO_EXPERT_CACHE_NO_SLOT) {
                    ergo_expert_cache_cancel_remote_fill(w->expert_cache, r1_admit_slots[i]);
                }
            }
            r1_admit_count = 0u;
            if (plan_active) {
                ergo_expert_cache_abort(w->expert_cache);
                plan_active = false;
            }
        }
    };

    uint32_t hit_ranks[ERGO_EXPERTS_PER_TOKEN];
    uint32_t hit_count = 0u;
    uint32_t remote_hit_ranks[ERGO_EXPERTS_PER_TOKEN];
    ergo_tp_moe_task remote_tasks[ERGO_EXPERTS_PER_TOKEN];
    uint32_t remote_hit_count = 0u;
    uint8_t cur_active_mask[ERGO_ROUTED_EXPERTS_PER_LAYER];
    memset(cur_active_mask, 0, sizeof cur_active_mask);
    for (uint32_t r = 0u; r < ERGO_EXPERTS_PER_TOKEN; r++) {
        cur_active_mask[w->route_ids_host[r]] = 1u;
    }

    DecodeMissPlan misses[ERGO_EXPERTS_PER_TOKEN];
    uint32_t miss_count = 0u;
    bool any_mzg2 = false;
    bool any_raw = false;

    uint32_t hit_mask = 0u;
    for (uint32_t r = 0u; r < ERGO_EXPERTS_PER_TOKEN; r++) {
        if (offload_r1_nvme[r]) {
            const uint32_t eid = w->route_ids_host[r];
            uint32_t rslot = ERGO_EXPERT_CACHE_NO_SLOT;
            if (w->expert_cache && w->tp_r1_total_slots > 0u) {
                (void)ergo_expert_cache_reserve_remote_decode_admit(
                    w->expert_cache, cache_layer, (uint16_t)eid, cur_active_mask, &rslot);
            }
            r1_admit_slots[r1_admit_count] = rslot;
            r1_admit_eids[r1_admit_count] = (uint16_t)eid;
            r1_admit_count++;

            remote_hit_ranks[remote_hit_count] = r;
            remote_tasks[remote_hit_count].sparky_slot =
                (rslot != ERGO_EXPERT_CACHE_NO_SLOT) ? (rslot - w->tp_local_slots) : 0u;
            remote_tasks[remote_hit_count].row_count = 1u;
            remote_tasks[remote_hit_count].expert_id = eid;
            remote_tasks[remote_hit_count].flags =
                ERGO_TP_MOE_TASK_LOCAL_NVME |
                ((rslot != ERGO_EXPERT_CACHE_NO_SLOT) ? ERGO_TP_MOE_TASK_ADMIT_L2 : 0u);
            remote_hit_count++;
            continue;
        }
        if (accesses[r].hit) {
            hit_mask |= (1u << r);
            if (w->tp_enabled && accesses[r].source_slot >= w->tp_local_slots) {
                remote_hit_ranks[remote_hit_count] = r;
                remote_tasks[remote_hit_count].sparky_slot =
                    accesses[r].source_slot - w->tp_local_slots;
                remote_tasks[remote_hit_count].row_count = 1u;
                remote_tasks[remote_hit_count].expert_id = w->route_ids_host[r];
                remote_tasks[remote_hit_count].flags = ERGO_TP_MOE_TASK_CACHE_HIT;
                remote_hit_count++;
            } else {
                hit_ranks[hit_count++] = r;
            }
        } else {
            DecodeMissPlan *m = &misses[miss_count++];
            memset(m, 0, sizeof *m);
            m->rank = r;
            m->expert_id = w->route_ids_host[r];
            if (w->mzg2_store &&
                ergo_mzg2_store_span(w->mzg2_store, layer, m->expert_id, &m->mzg2_span)) {
                m->use_mzg2 = true;
                any_mzg2 = true;
            } else {
                ergo_expert_spans es;
                if (!ergo_resolve_expert_spans(&w->st_model, layer, m->expert_id,
                                               &es, error, error_size)) {
                    abort_plan();
                    return false;
                }
                build_raw_span_plans(&w->st_model, &es, m->raw);
                m->use_mzg2 = false;
                any_raw = true;
            }
        }
    }

    /* Dispatch Sparky's L2 hits immediately on link0 (coalesced single sendmsg)! */
    if (w->tp_enabled) {
        w->stats.tp_r1_hits += remote_hit_count;
        ergo_tp_msg_hdr mhdr = {
            ERGO_TP_CMD_MOE_DISPATCH, 0u, layer, remote_hit_count, remote_hit_count
        };
        struct timespec wt0, wt1;
        clock_gettime(CLOCK_MONOTONIC, &wt0);
        if (!ergo_tp_send_two(w->tp_conn.fd0, &mhdr, sizeof(mhdr),
                              remote_tasks, (size_t)remote_hit_count * sizeof(ergo_tp_moe_task),
                              error, error_size)) {
            abort_plan();
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &wt1);
        w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);
    }

    struct timespec io_t0, io_t1;
    clock_gettime(CLOCK_MONOTONIC, &io_t0);

    const uint16_t qd = w->cfg.io_qd;

    /* Prepare flat queues for MZG2 misses and Raw 4-span misses. */
    uint32_t mzg2_queue[ERGO_EXPERTS_PER_TOKEN];
    uint32_t mzg2_q_len = 0u;
    struct RawWorkItem {
        uint32_t miss_idx;
        uint32_t span_idx;
    };
    RawWorkItem raw_queue[ERGO_EXPERTS_PER_TOKEN * 4u];
    uint32_t raw_q_len = 0u;

    int32_t rl_matched_mi = -1;
    uint16_t rl_matched_bank = 0u;
    uint32_t rl_matched_pbytes = 0u;
    bool rl_layer_had_false_pf = false;
    if (rl) {
        rl->stats.layers_decoded++;
        rl->stats.demand_misses += miss_count;
        for (uint32_t mi = 0u; mi < miss_count; mi++) {
            if (misses[mi].use_mzg2) rl->stats.demand_read_bytes += misses[mi].mzg2_span.bytes;
        }
        if (rl->cfg.parity_hash) {
            rl->stats.route_fnv64 = ergo_fnv64_update(rl->stats.route_fnv64, ids16, sizeof(ids16));
            rl->stats.route_fnv64 = ergo_fnv64_update(rl->stats.route_fnv64, &hit_mask, sizeof(hit_mask));
            rl->stats.weight_fnv64 = ergo_fnv64_update(rl->stats.weight_fnv64, w->route_weights_host,
                                                       ERGO_EXPERTS_PER_TOKEN * sizeof(float));
            uint32_t crec[ERGO_EXPERTS_PER_TOKEN * 2u];
            for (uint32_t rk = 0u; rk < ERGO_EXPERTS_PER_TOKEN; rk++) {
                crec[rk * 2u + 0u] = ((uint32_t)accesses[rk].hit << 16u) | (uint32_t)accesses[rk].source_slot;
                crec[rk * 2u + 1u] = ((uint32_t)accesses[rk].admit << 16u) | (uint32_t)accesses[rk].destination_slot;
            }
            rl->stats.cache_fnv64 = ergo_fnv64_update(rl->stats.cache_fnv64, crec, sizeof(crec));
        }
        if (rl->pending_active && rl->pending_layer == layer &&
            (rl->cfg.mode == ERGO_RLENS_B1B_D1 || rl->cfg.mode == ERGO_RLENS_R32_D1)) {
            rl->stats.pf_lead_s += (rl_route_ready_s - rl->pending_submit_s);
            rl->stats.pf_lead_count++;
            for (uint32_t mi = 0u; mi < miss_count; mi++) {
                if (misses[mi].use_mzg2 && misses[mi].expert_id == rl->pending_eid) {
                    rl_matched_mi = (int32_t)mi;
                    rl_matched_bank = rl->pending_bank;
                    rl_matched_pbytes = rl->pending_prefix_bytes;
                    rl->stats.pf_matched++;
                    break;
                }
            }
            if (rl_matched_mi < 0) {
                rl->stats.pf_false_count++;
                rl->stats.pf_false_bytes += rl->pending_prefix_bytes;
                rl_layer_had_false_pf = true;
            }
            rl->pending_active = false;
            rl->pending_layer = 0u;
        }
    }

    for (uint32_t mi = 0u; mi < miss_count; mi++) {
        if ((int32_t)mi == rl_matched_mi) continue;
        if (misses[mi].use_mzg2) {
            mzg2_queue[mzg2_q_len++] = mi;
        } else {
            for (uint32_t s = 0u; s < 4u; s++) {
                raw_queue[raw_q_len++] = {mi, s};
            }
        }
    }

    uint32_t mzg2_next = 0u;
    uint32_t raw_next = 0u;
    uint32_t mzg2_inflight = 0u;

    auto submit_decode_mzg2_one = [&]() -> bool {
        const uint32_t mi = mzg2_queue[mzg2_next++];
        const DecodeMissPlan *m = &misses[mi];
        k3_striped_io_req req;
        req.fd0 = m->mzg2_span.direct_fd;
        req.fd1 = m->mzg2_span.mirror_fd;
        req.offset = m->mzg2_span.offset;
        req.bytes = m->mzg2_span.bytes;
        req.min_bytes = m->mzg2_span.bytes;
        req.split_bytes = m->mzg2_span.split_bytes;
        req.slot = (uint16_t)m->rank;
        req.user_data = mi;
        if (!k3_striped_io_submit(w->mzg2_ring, &req, error, error_size)) {
            return false;
        }
        mzg2_inflight++;
        return true;
    };

    /* Submit initial QD reads BEFORE launching hits so NVMe starts immediately! */
    while (mzg2_next < mzg2_q_len && mzg2_inflight < qd) {
        if (!submit_decode_mzg2_one()) {
            abort_plan();
            return false;
        }
    }
    if (raw_q_len > 0u) {
        k3_io_request reqs[kStagingSlots * 4u];
        uint16_t n = 0u;
        while (raw_next < raw_q_len && n < qd) {
            const RawWorkItem it = raw_queue[raw_next++];
            const DecodeMissPlan *m = &misses[it.miss_idx];
            const RawSpanPlan *sp = &m->raw[it.span_idx];
            reqs[n].fd = sp->fd;
            reqs[n].offset = sp->aligned_off;
            reqs[n].bytes = sp->read_bytes;
            reqs[n].buffer_index = (uint16_t)(m->rank * 4u + it.span_idx);
            reqs[n].user_data = ((uint64_t)it.miss_idx << 8u) | it.span_idx;
            n++;
        }
        if (n > 0u && !k3_io_uring_submit(w->raw_ring, reqs, n, error, error_size)) {
            abort_plan();
            return false;
        }
    }

    /* Launch all cache hits on expert_stream while NVMe fetches initial misses. */
    for (uint32_t hi = 0u; hi < hit_count; hi++) {
        const uint32_t rank = hit_ranks[hi];
        const uint8_t *slot_dev = cache_slot_dev_ptr(w, accesses[rank].source_slot);
        if (!launch_decode_expert_from_canonical(w, rank, slot_dev)) {
            set_error(error, error_size, "layer-%u hit expert launch failed", layer);
            abort_plan();
            return false;
        }
    }

    /* Exclusive 2-tier victim demotion: enqueue async D2H copies of evicted L1
     * victims onto dedicated demote_stream RIGHT NOW while NVMe is reading (~4.5 ms),
     * completely off expert_stream! Per-slot demote_done_events guarantee safety
     * before MZG2 decode overwrites destination_slot. */
    bool has_demote_ev[kStagingSlots];
    memset(has_demote_ev, 0, sizeof has_demote_ev);
    if (w->tp_enabled && w->tp_fill_running && miss_count > 0u) {
        if (w->demote_stream) {
            (void)hipStreamWaitEvent(w->demote_stream, w->route_ready_event, 0u);
        }
        for (uint32_t mi = 0u; mi < miss_count; mi++) {
            const uint32_t r = misses[mi].rank;
            if (!accesses[r].admit || !accesses[r].evicted) continue;
            if (!tp_fill_ring_has_space(w)) {
                w->stats.tp_r1_fills_dropped++;
                continue;
            }
            uint32_t rslot = ERGO_EXPERT_CACHE_NO_SLOT;
            if (ergo_expert_cache_reserve_remote_demotion(
                    w->expert_cache,
                    accesses[r].victim_layer,
                    accesses[r].victim_expert,
                    cache_layer, cur_active_mask, &rslot)) {
                uint8_t *victim_dev = cache_slot_dev_ptr(w, accesses[r].destination_slot);
                if (tp_enqueue_fill(w, ERGO_TP_FILL_RAW, rslot,
                                    (uint32_t)accesses[r].victim_layer + 1u,
                                    accesses[r].victim_expert,
                                    victim_dev, ERGO_EXPERT_TOTAL_BYTES, true, false)) {
                    if (w->demote_stream &&
                        hipEventRecord(w->demote_done_events[r], w->demote_stream) == hipSuccess) {
                        has_demote_ev[r] = true;
                    }
                } else {
                    ergo_expert_cache_cancel_remote_fill(w->expert_cache, rslot);
                }
            }
        }
    }

    /* Handle matched R-Lens prefix:
     *   - Zero-syscall peek first: if already done, launch MZG2 (Full-100%) or submit suffix.
     *   - If Full-100% is still in flight, DO NOT block before demand loop: set rl_full_inflight
     *     and poll via k3_io_uring_peek() inside the demand loop so demand QD stays full! */
    bool rl_suffix_inflight = false;
    bool rl_full_inflight = false;
    uint32_t rl_suffix_bytes = 0u;
    uint32_t misses_completed_this_layer = 0u;
    auto launch_decode_mzg2_from_buf = [&](uint32_t mi, void *hbuf, void *dbuf) -> bool {
        const DecodeMissPlan *m = &misses[mi];
        w->stats.ssd_bytes_read += m->mzg2_span.bytes;
        w->stats.mzg2_blocks_decoded++;
        uint8_t *dest = accesses[m->rank].admit
                            ? cache_slot_dev_ptr(w, accesses[m->rank].destination_slot)
                            : w->mzg2_temp_dev[m->rank % kMzg2TempSlots];
        if (has_demote_ev[m->rank]) {
            (void)hipStreamWaitEvent(w->expert_stream, w->demote_done_events[m->rank], 0u);
            has_demote_ev[m->rank] = false;
        }
        struct timespec ml_t0, ml_t1;
        clock_gettime(CLOCK_MONOTONIC, &ml_t0);
        const bool launched = ergo_mzg2_store_launch(
            w->mzg2_store, layer, m->expert_id, hbuf, dbuf,
            m->mzg2_span.bytes, dest, w->mzg2_errors_dev + m->rank,
            w->expert_stream, error, error_size);
        clock_gettime(CLOCK_MONOTONIC, &ml_t1);
        w->decode_profile.mzg2_launch_cpu_ms += elapsed_sec(ml_t0, ml_t1) * 1e3;
        if (!launched) return false;
        if (!launch_decode_expert_from_canonical(w, m->rank, dest)) {
            set_error(error, error_size, "layer-%u MZG2 expert-%u GEMV failed", layer, m->expert_id);
            return false;
        }
        misses_completed_this_layer++;
        return true;
    };

    if (rl && rl_matched_mi >= 0) {
        const DecodeMissPlan *m = &misses[(uint32_t)rl_matched_mi];
        if (rl->slot_inflight[rl_matched_bank]) {
            k3_io_completion pcomps[4];
            uint16_t pgot = 0u;
            if (!k3_io_uring_peek(rl->pf_ring, pcomps, 4u, &pgot, error, error_size)) {
                abort_plan();
                return false;
            }
            for (uint16_t i = 0u; i < pgot; i++) ergo_rlens_record_cqe(rl, &pcomps[i]);
        }

        if (rl_matched_pbytes == m->mzg2_span.bytes && rl->slot_inflight[rl_matched_bank]) {
            /* Full-100% prefix still in flight: defer reaping into demand loop (zero stall!). */
            rl_full_inflight = true;
            rl->stats.pf_joined++;
        } else {
            const double pw0 = ergo_rlens_now_s();
            while (rl->slot_inflight[rl_matched_bank]) {
                k3_io_completion comps[4];
                uint16_t got = 0u;
                if (!k3_io_uring_wait(rl->pf_ring, comps, 4u, &got, error, error_size)) {
                    abort_plan();
                    return false;
                }
                for (uint16_t i = 0u; i < got; i++) ergo_rlens_record_cqe(rl, &comps[i]);
            }
            const double pw1 = ergo_rlens_now_s();
            rl->stats.pf_prefix_wait_s += (pw1 - pw0);
            if ((pw1 - pw0) < 0.00015) rl->stats.pf_done_before_demand++;
            else rl->stats.pf_joined++;

            const int32_t pf_res = rl->slot_result[rl_matched_bank];
            if (pf_res != (int32_t)rl_matched_pbytes) {
                set_error(error, error_size,
                          "layer-%u R-Lens prefix short read expert-%u res=%d exp=%u",
                          layer, m->expert_id, pf_res, rl_matched_pbytes);
                abort_plan();
                return false;
            }
            if (rl_matched_pbytes < m->mzg2_span.bytes) {
                const double h0 = ergo_rlens_now_s();
                rl_suffix_bytes = m->mzg2_span.bytes - rl_matched_pbytes;
                k3_io_request sreq;
                sreq.fd = m->mzg2_span.direct_fd;
                sreq.offset = m->mzg2_span.offset + (uint64_t)rl_matched_pbytes;
                sreq.bytes = rl_suffix_bytes;
                sreq.buffer_index = rl_matched_bank;
                sreq.user_data = ((uint64_t)layer << 16u) | 0x8000u | (uint64_t)rl_matched_bank;
                if (!k3_io_uring_submit_at(rl->pf_ring, &sreq, (uint64_t)rl_matched_pbytes, error, error_size)) {
                    abort_plan();
                    return false;
                }
                rl->slot_inflight[rl_matched_bank] = true;
                rl->slot_result[rl_matched_bank] = -1;
                rl->slot_udata[rl_matched_bank] = sreq.user_data;
                rl_suffix_inflight = true;
                rl->stats.pf_suffix_bytes += rl_suffix_bytes;
                rl->stats.pf_handoff_s += (ergo_rlens_now_s() - h0);
            } else {
                if (!launch_decode_mzg2_from_buf((uint32_t)rl_matched_mi,
                                                 rl->pf_host[rl_matched_bank],
                                                 rl->pf_dev[rl_matched_bank])) {
                    abort_plan();
                    return false;
                }
            }
        }
    }

    /* Drain MZG2 misses (keep QD in flight; supports per-expert dual-drive striping). */
    const double rl_dem_t0 = rl ? ergo_rlens_now_s() : 0.0;
    uint32_t mzg2_done = 0u;
    auto launch_decode_mzg2_ready = [&](uint32_t mi) -> bool {
        const DecodeMissPlan *m = &misses[mi];
        if (w->fault_enabled && w->fault_layer == layer &&
            misses_completed_this_layer >= w->fault_after_reads) {
            set_error(error, error_size,
                      "injected active I/O fault at layer-%u expert-%u",
                      layer, m->expert_id);
            return false;
        }
        w->stats.ssd_bytes_read += m->mzg2_span.bytes;
        w->stats.mzg2_blocks_decoded++;

        uint8_t *dest = accesses[m->rank].admit
                            ? cache_slot_dev_ptr(w, accesses[m->rank].destination_slot)
                            : w->mzg2_temp_dev[m->rank % kMzg2TempSlots];
        if (has_demote_ev[m->rank]) {
            (void)hipStreamWaitEvent(w->expert_stream, w->demote_done_events[m->rank], 0u);
            has_demote_ev[m->rank] = false;
        }
        struct timespec ml_t0, ml_t1;
        clock_gettime(CLOCK_MONOTONIC, &ml_t0);
        const bool launched = ergo_mzg2_store_launch(
            w->mzg2_store, layer, m->expert_id,
            w->staging_host[m->rank],
            w->staging_dev[m->rank],
            m->mzg2_span.bytes, dest,
            w->mzg2_errors_dev + m->rank,
            w->expert_stream, error, error_size);
        clock_gettime(CLOCK_MONOTONIC, &ml_t1);
        w->decode_profile.mzg2_launch_cpu_ms += elapsed_sec(ml_t0, ml_t1) * 1e3;
        if (!launched) {
            return false;
        }
        if (!launch_decode_expert_from_canonical(w, m->rank, dest)) {
            set_error(error, error_size,
                      "layer-%u MZG2 expert-%u GEMV failed", layer, m->expert_id);
            return false;
        }
        mzg2_inflight--;
        mzg2_done++;
        misses_completed_this_layer++;
        while (mzg2_next < mzg2_q_len && mzg2_inflight < qd) {
            if (!submit_decode_mzg2_one()) return false;
        }
        return true;
    };

    /* Non-blocking pf_ring reaper (handles BOTH Full-100% AND suffix!) + zero-bubble backfill:
     *   1) Reap matched Full-100% or suffix via zero-syscall k3_io_uring_peek() the instant it
     *      lands, overlapping its MZG2+GEMV inside demand I/O instead of on the exposed tail!
     *   2) When fire_at_inflight>=1 and total in-flight NVMe reads drops <= fire_at_inflight,
     *      submit L+1's prefix immediately onto the opposite bank (L+1)&1 so NVMe never idles! */
    bool rl_next_submitted = false;
    auto poll_rlens_pf = [&]() -> bool {
        if (!rl || (!rl_suffix_inflight && !rl_full_inflight)) return true;
        if (rl->slot_inflight[rl_matched_bank]) {
            k3_io_completion pcomps[4];
            uint16_t pgot = 0u;
            if (!k3_io_uring_peek(rl->pf_ring, pcomps, 4u, &pgot, error, error_size)) {
                return false;
            }
            for (uint16_t pi = 0u; pi < pgot; pi++) ergo_rlens_record_cqe(rl, &pcomps[pi]);
        }
        if (!rl->slot_inflight[rl_matched_bank]) {
            const DecodeMissPlan *m = &misses[(uint32_t)rl_matched_mi];
            const uint32_t exp_bytes = rl_full_inflight ? rl_matched_pbytes : rl_suffix_bytes;
            const int32_t res = rl->slot_result[rl_matched_bank];
            rl_full_inflight = false;
            rl_suffix_inflight = false;
            if (res != (int32_t)exp_bytes) {
                set_error(error, error_size,
                          "layer-%u R-Lens pf read short expert-%u res=%d exp=%u",
                          layer, m->expert_id, res, exp_bytes);
                return false;
            }
            if (!launch_decode_mzg2_from_buf((uint32_t)rl_matched_mi,
                                             rl->pf_host[rl_matched_bank],
                                             rl->pf_dev[rl_matched_bank])) {
                return false;
            }
        }
        return true;
    };
    auto maybe_backfill_rlens_next = [&]() -> bool {
        if (!rl || !rl_hint_launched || rl_next_submitted ||
            rl->cfg.fire_at_inflight == 0u ||
            layer + 1u >= w->active_layers ||
            raw_q_len > 0u) {
            return true;
        }
        const uint32_t total_inflight =
            mzg2_inflight + (rl_full_inflight ? 1u : 0u) + (rl_suffix_inflight ? 1u : 0u);
        if (mzg2_next == mzg2_q_len && total_inflight <= (uint32_t)rl->cfg.fire_at_inflight) {
            if (hipEventQuery(rl->ev_hint) == hipSuccess) {
                if (!ergo_rlens_select_and_submit_next(w, layer, miss_count > 0u, true, error, error_size)) {
                    return false;
                }
                rl_next_submitted = true;
            }
        }
        return true;
    };

    if (!poll_rlens_pf() || !maybe_backfill_rlens_next()) {
        abort_plan();
        return false;
    }

    while (mzg2_done < mzg2_q_len) {
        k3_striped_io_done comps[kStagingSlots];
        uint16_t got = 0u;
        if (!k3_striped_io_wait(w->mzg2_ring, comps, kStagingSlots, &got, error, error_size)) {
            abort_plan();
            return false;
        }
        for (uint16_t i = 0u; i < got; i++) {
            const uint32_t mi = (uint32_t)comps[i].user_data;
            const DecodeMissPlan *m = &misses[mi];
            if (comps[i].result < 0 || (uint32_t)comps[i].result != m->mzg2_span.bytes) {
                set_error(error, error_size,
                          "layer-%u MZG2 read failed expert-%u res=%d exp=%u",
                          layer, m->expert_id, comps[i].result, m->mzg2_span.bytes);
                abort_plan();
                return false;
            }
            if (!launch_decode_mzg2_ready(mi)) {
                abort_plan();
                return false;
            }
        }
        if (!poll_rlens_pf() || !maybe_backfill_rlens_next()) {
            abort_plan();
            return false;
        }
    }

    /* Drain Raw 4-span misses (keep QD in flight). */
    uint32_t raw_done = 0u;
    while (raw_done < raw_q_len) {
        k3_io_completion comps[32];
        uint16_t got = 0u;
        if (!k3_io_uring_wait(w->raw_ring, comps, 32u, &got, error, error_size)) {
            abort_plan();
            return false;
        }
        k3_io_request refills[32];
        uint16_t refill_n = 0u;
        while (raw_next < raw_q_len && refill_n < got) {
            const RawWorkItem it = raw_queue[raw_next++];
            const DecodeMissPlan *m = &misses[it.miss_idx];
            const RawSpanPlan *sp = &m->raw[it.span_idx];
            refills[refill_n].fd = sp->fd;
            refills[refill_n].offset = sp->aligned_off;
            refills[refill_n].bytes = sp->read_bytes;
            refills[refill_n].buffer_index = (uint16_t)(m->rank * 4u + it.span_idx);
            refills[refill_n].user_data = ((uint64_t)it.miss_idx << 8u) | it.span_idx;
            refill_n++;
        }
        if (refill_n > 0u &&
            !k3_io_uring_submit(w->raw_ring, refills, refill_n, error, error_size)) {
            abort_plan();
            return false;
        }
        for (uint16_t i = 0u; i < got; i++) {
            const uint32_t mi = (uint32_t)(comps[i].user_data >> 8u);
            const uint32_t si = (uint32_t)(comps[i].user_data & 0xffu);
            DecodeMissPlan *m = &misses[mi];
            const RawSpanPlan *sp = &m->raw[si];
            if (comps[i].result < 0 ||
                (uint64_t)comps[i].result < sp->need_bytes) {
                set_error(error, error_size,
                          "layer-%u raw read failed expert-%u span=%u res=%d need=%llu",
                          layer, m->expert_id, si, comps[i].result,
                          (unsigned long long)sp->need_bytes);
                abort_plan();
                return false;
            }
            w->stats.ssd_bytes_read += (uint64_t)comps[i].result;
            m->raw_spans_done++;
            raw_done++;

            if (m->raw_spans_done == 4u) {
                if (w->fault_enabled && w->fault_layer == layer &&
                    misses_completed_this_layer >= w->fault_after_reads) {
                    set_error(error, error_size,
                              "injected active I/O fault at layer-%u expert-%u",
                              layer, m->expert_id);
                    abort_plan();
                    return false;
                }
                w->stats.raw_experts_read++;
                uint8_t *admit_dest =
                    accesses[m->rank].admit
                        ? cache_slot_dev_ptr(w, accesses[m->rank].destination_slot)
                        : nullptr;
                if (admit_dest && has_demote_ev[m->rank]) {
                    (void)hipStreamWaitEvent(w->expert_stream, w->demote_done_events[m->rank], 0u);
                    has_demote_ev[m->rank] = false;
                }
                if (!launch_decode_expert_from_raw_staging(w, m->rank, m->raw, admit_dest)) {
                    set_error(error, error_size,
                              "layer-%u raw expert-%u launch failed", layer, m->expert_id);
                    abort_plan();
                    return false;
                }
                misses_completed_this_layer++;
            }
        }
    }

    if (rl && mzg2_q_len > 0u) {
        const double dem_s = ergo_rlens_now_s() - rl_dem_t0;
        if (rl_layer_had_false_pf) {
            rl->stats.demand_io_false_s += dem_s;
            rl->stats.demand_io_false_n += mzg2_q_len;
        } else {
            rl->stats.demand_io_clean_s += dem_s;
            rl->stats.demand_io_clean_n += mzg2_q_len;
        }
    }
    if (rl && (rl_suffix_inflight || rl_full_inflight)) {
        /* Backfill L+1 onto opposite bank before blocking on bank L&1 (keeps QD=2 on 1-miss layers!). */
        if (!maybe_backfill_rlens_next()) {
            abort_plan();
            return false;
        }
        const DecodeMissPlan *m = &misses[(uint32_t)rl_matched_mi];
        const bool was_full = rl_full_inflight;
        const uint32_t exp_bytes = was_full ? rl_matched_pbytes : rl_suffix_bytes;
        const double sw0 = ergo_rlens_now_s();
        while (rl->slot_inflight[rl_matched_bank]) {
            k3_io_completion comps[4];
            uint16_t got = 0u;
            if (!k3_io_uring_wait(rl->pf_ring, comps, 4u, &got, error, error_size)) {
                abort_plan();
                return false;
            }
            for (uint16_t i = 0u; i < got; i++) ergo_rlens_record_cqe(rl, &comps[i]);
        }
        const double wdt = ergo_rlens_now_s() - sw0;
        if (was_full) rl->stats.pf_prefix_wait_s += wdt;
        else rl->stats.pf_suffix_wait_s += wdt;
        rl_full_inflight = false;
        rl_suffix_inflight = false;

        const int32_t res = rl->slot_result[rl_matched_bank];
        if (res != (int32_t)exp_bytes) {
            set_error(error, error_size,
                      "layer-%u R-Lens final pf short read expert-%u res=%d exp=%u",
                      layer, m->expert_id, res, exp_bytes);
            abort_plan();
            return false;
        }
        if (!launch_decode_mzg2_from_buf((uint32_t)rl_matched_mi,
                                         rl->pf_host[rl_matched_bank],
                                         rl->pf_dev[rl_matched_bank])) {
            abort_plan();
            return false;
        }
    }

    /* Device is now idle! Submit layer L+1 Delta=1.0 prefix (or shadow timestamp) if not already backfilled. */
    if (rl && rl_hint_launched && !rl_next_submitted && layer + 1u < w->active_layers) {
        if (!ergo_rlens_select_and_submit_next(w, layer, miss_count > 0u, false, error, error_size)) {
            abort_plan();
            return false;
        }
    }
    if (rl && layer + 1u >= w->active_layers) {
        ergo_rlens_drain_all(w);
    }

    struct timespec sync_t0, sync_t1, comb_t1;
    clock_gettime(CLOCK_MONOTONIC, &sync_t0);
    w->decode_profile.io_uring_loop_ms += elapsed_sec(t_route_ready, sync_t0) * 1e3;
    w->decode_profile.total_hits += hit_count + remote_hit_count;
    w->decode_profile.total_misses += miss_count;
    if (miss_count == 0u) {
        w->decode_profile.zero_miss_layers++;
    }

    /* Record expert_done_event on expert_stream now, but wait on main_stream
     * AFTER folding Sparky's shared_r1 + single-kernel scatter of remote_hits
     * so both overlap with Gorgon's final MZG2 decode + GEMV on expert_stream! */
    if (hipEventRecord(w->expert_done_event, w->expert_stream) != hipSuccess) {
        set_error(error, error_size, "layer-%u expert_done record failed", layer);
        abort_plan();
        return false;
    }

    /* In TP=2+EP=2 mode, receive Sparky's shared_r1 + remote_hit expert outputs
     * and fold them directly into shared_out_dev + canonical expert_slots_dev! */
    if (w->tp_enabled) {
        for (uint32_t ri = 0u; ri < remote_hit_count; ++ri) {
            w->tp_moe_tok_ids_host[ri] = 0u;
            w->tp_moe_rank_ids_host[ri] = remote_hit_ranks[ri];
        }
        struct timespec wt0, wt1;
        clock_gettime(CLOCK_MONOTONIC, &wt0);
        const size_t sh_bytes = (size_t)ERGO_HIDDEN_SIZE * sizeof(uint16_t);
        if (!ergo_tp_recv_all(w->tp_conn.fd0, w->tp_recv_bf16_host, sh_bytes, error, error_size)) {
            abort_plan();
            return false;
        }
        if (remote_hit_count > 0u) {
            const size_t moe_bytes = (size_t)remote_hit_count * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
            if (!ergo_tp_recv_all(w->tp_conn.fd0, w->tp_moe_recv_host, moe_bytes, error, error_size)) {
                abort_plan();
                return false;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &wt1);
        w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);

        if (!k3_rocm_add_bf16(w->shared_out_dev, w->shared_out_dev, w->tp_recv_bf16_dev,
                              ERGO_HIDDEN_SIZE, w->main_stream)) {
            abort_plan();
            set_error(error, error_size, "layer-%u TP shared add failed", layer);
            return false;
        }
        if (remote_hit_count > 0u) {
            if (!ergo_rocm_scatter_expert_slots_bf16(
                    w->expert_slots_dev, w->tp_moe_recv_dev,
                    w->tp_moe_tok_ids_dev, w->tp_moe_rank_ids_dev,
                    remote_hit_count, ERGO_EXPERTS_PER_TOKEN, ERGO_HIDDEN_SIZE,
                    w->main_stream)) {
                abort_plan();
                set_error(error, error_size, "layer-%u TP scatter remote expert failed", layer);
                return false;
            }
        }
    }

    if (hipStreamWaitEvent(w->main_stream, w->expert_done_event, 0u) != hipSuccess) {
        set_error(error, error_size, "layer-%u expert_done wait failed", layer);
        abort_plan();
        return false;
    }

    clock_gettime(CLOCK_MONOTONIC, &sync_t1);
    io_t1 = sync_t1;
    w->stats.last_io_seconds += elapsed_sec(io_t0, io_t1);
    const double tail_ms = elapsed_sec(sync_t0, sync_t1) * 1e3;
    w->decode_profile.expert_tail_sync_ms += tail_ms;
    if (miss_count == 0u) {
        w->decode_profile.expert_tail_0miss_ms += tail_ms;
    }

    /* Defer MZG2 error check & cache commit until L+1's route_ready_event
     * (or end-of-layer sync when tp_enabled). */
    w->pending_decode_check = true;
    w->pending_decode_layer = layer;
    w->pending_decode_cache_layer = cache_layer;
    w->pending_decode_plan_active = plan_active;
    w->pending_decode_mzg2_count = 0u;
    w->pending_decode_r1_admit_count = r1_admit_count;
    for (uint32_t i = 0u; i < r1_admit_count; ++i) {
        w->pending_decode_r1_admit_slots[i] = r1_admit_slots[i];
        w->pending_decode_r1_admit_eids[i] = r1_admit_eids[i];
    }
    r1_admit_count = 0u;
    if (any_mzg2) {
        for (uint32_t mi = 0u; mi < miss_count; mi++) {
            if (misses[mi].use_mzg2) {
                const uint32_t idx = w->pending_decode_mzg2_count++;
                w->pending_decode_mzg2_ranks[idx] = misses[mi].rank;
                w->pending_decode_mzg2_eids[idx] = misses[mi].expert_id;
            }
        }
    }
    plan_active = false;
    (void)any_raw;

    if (w->route_trace_fp) {
        fprintf(w->route_trace_fp,
                "%llu,decode,%u,%llu,%u,%u,%u,%u,%u,%u,%u,%u,0x%02x\n",
                (unsigned long long)w->trace_step_counter,
                layer,
                (unsigned long long)w->kv->committed_len,
                w->route_ids_host[0], w->route_ids_host[1],
                w->route_ids_host[2], w->route_ids_host[3],
                w->route_ids_host[4], w->route_ids_host[5],
                w->route_ids_host[6], w->route_ids_host[7],
                hit_mask);
    }

    /* Canonical ascending-rank reduce + shared norm add + FP32 residual blend. */
    if (!ergo_rocm_experts_reduce_and_add_shared_bf16(
            w->branch_out_dev, w->expert_slots_dev, w->route_ids_dev,
            w->route_weights_dev, lw->expert_output_norm, w->shared_out_dev,
            lw->shared_output_norm, 1u, ERGO_EXPERTS_PER_TOKEN,
            ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, w->main_stream) ||
        !ergo_rocm_post_norm_residual_blend(
            w->hidden_dev, w->branch_out_dev, lw->ffn_post_norm,
            lw->ffn_branch_coeff, lw->ffn_residual_coeff, 1u, ERGO_HIDDEN_SIZE,
            (float)ERGO_RMS_NORM_EPS, w->main_stream)) {
        abort_pending_decode_layer(w);
        set_error(error, error_size, "layer-%u MoE combine failed", layer);
        return false;
    }
    if (w->tp_enabled) {
        const size_t h_bytes = (size_t)ERGO_HIDDEN_SIZE * sizeof(float);
        if (hipStreamSynchronize(w->main_stream) != hipSuccess ||
            !finalize_pending_decode_layer(w, error, error_size)) {
            uint32_t bad = 1u;
            char dummy[32];
            (void)ergo_tp_send_all(w->tp_conn.fd0, &bad, sizeof(bad), dummy, sizeof(dummy));
            return false;
        }
        struct timespec wt0, wt1;
        clock_gettime(CLOCK_MONOTONIC, &wt0);
        uint32_t ok_st = 0u;
        if (!ergo_tp_send_two(w->tp_conn.fd0, &ok_st, sizeof(ok_st),
                              w->hidden_host, h_bytes, error, error_size)) {
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &wt1);
        w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);
    }
    clock_gettime(CLOCK_MONOTONIC, &comb_t1);
    w->decode_profile.combine_enqueue_ms += elapsed_sec(sync_t1, comb_t1) * 1e3;
    return true;
}

static bool launch_prefill_expert_from_ptrs(ergo_worker            *w,
                                            const PrefillExpertJob *job,
                                            const uint8_t          *up_packed,
                                            const uint8_t          *up_scale,
                                            const uint8_t          *down_packed,
                                            const uint8_t          *down_scale)
{
    const uint32_t *toks = w->prefill_tok_ids_dev + job->offset;
    const uint32_t *ranks = w->prefill_rank_ids_dev + job->offset;
    const uint32_t cnt = job->count;
    return k3_rocm_gather_rows_bf16(w->prefill_gather_dev, w->normed_bf16_dev,
                                    toks, cnt, ERGO_HIDDEN_SIZE, w->expert_stream) &&
           mxfp4_prefill_dispatch(w, w->prefill_inter_dev, up_packed, up_scale,
                                  w->prefill_gather_dev, cnt,
                                  ERGO_MOE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE,
                                  w->expert_stream) &&
           ergo_rocm_relu2_bf16(w->prefill_inter_dev, w->prefill_inter_dev,
                                (uint64_t)cnt * ERGO_MOE_INTERMEDIATE_SIZE,
                                w->expert_stream) &&
           mxfp4_prefill_dispatch(w, w->prefill_out_dev, down_packed, down_scale,
                                  w->prefill_inter_dev, cnt,
                                  ERGO_HIDDEN_SIZE, ERGO_MOE_INTERMEDIATE_SIZE,
                                  w->expert_stream) &&
           ergo_rocm_scatter_expert_slots_bf16(w->expert_slots_dev,
                                               w->prefill_out_dev, toks, ranks,
                                               cnt, ERGO_EXPERTS_PER_TOKEN,
                                               ERGO_HIDDEN_SIZE, w->expert_stream);
}

static bool run_moe_prefill(ergo_worker *w,
                            uint32_t     layer,
                            uint32_t     num_tokens,
                            char        *error,
                            size_t       error_size)
{
    const LayerWeights *lw = &w->layers[layer];
    const uint16_t cache_layer = (uint16_t)(layer - 1u);

    if (!ergo_rocm_ordered_bf16_gemm_f32(w->router_logits_dev, lw->router_gate,
                                         w->normed_bf16_dev, num_tokens,
                                         ERGO_ROUTED_EXPERTS_PER_LAYER,
                                         ERGO_HIDDEN_SIZE, w->main_stream) ||
        !ergo_rocm_router_topk(w->route_ids_dev, w->route_weights_dev,
                               w->router_logits_dev, lw->router_bias, num_tokens,
                               ERGO_ROUTED_EXPERTS_PER_LAYER,
                               ERGO_EXPERTS_PER_TOKEN,
                               (float)ERGO_ROUTED_SCALING_FACTOR, true,
                               w->main_stream)) {
        set_error(error, error_size, "layer-%u prefill router failed", layer);
        return false;
    }
    if (hipEventRecord(w->route_ready_event, w->main_stream) != hipSuccess) {
        set_error(error, error_size, "layer-%u prefill event failed", layer);
        return false;
    }

    /* Enqueue batched shared expert right behind router on main_stream. */
    if (!static_proj_dispatch(w, w->shared_inter_dev, lw->shared_up,
                              lw->shared_up_q8, lw->shared_up_s,
                              w->normed_bf16_dev, num_tokens,
                              w->shared_inter, ERGO_HIDDEN_SIZE,
                              w->main_stream) ||
        !ergo_rocm_relu2_bf16(w->shared_inter_dev, w->shared_inter_dev,
                              (uint64_t)num_tokens * w->shared_inter,
                              w->main_stream) ||
        !static_proj_dispatch(w, w->shared_out_dev, lw->shared_down,
                              lw->shared_down_q8, lw->shared_down_s,
                              w->shared_inter_dev, num_tokens,
                              ERGO_HIDDEN_SIZE, w->shared_inter,
                              w->main_stream)) {
        set_error(error, error_size, "layer-%u prefill shared failed", layer);
        return false;
    }

    if (hipEventSynchronize(w->route_ready_event) != hipSuccess ||
        hipStreamWaitEvent(w->expert_stream, w->route_ready_event, 0u) != hipSuccess) {
        set_error(error, error_size, "layer-%u prefill wait failed", layer);
        return false;
    }

    /* Build inverted expert -> (tok, rank) index directly in HIP-mapped flat arrays. */
    uint32_t counts[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint32_t offsets[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint32_t cursor[ERGO_ROUTED_EXPERTS_PER_LAYER];
    memset(counts, 0, sizeof counts);
    for (uint32_t t = 0u; t < num_tokens; t++) {
        for (uint32_t k = 0u; k < ERGO_EXPERTS_PER_TOKEN; k++) {
            const uint32_t eid = w->route_ids_host[t * ERGO_EXPERTS_PER_TOKEN + k];
            counts[eid]++;
        }
    }
    uint32_t running = 0u;
    for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
        offsets[e] = running;
        cursor[e] = running;
        running += counts[e];
    }
    for (uint32_t t = 0u; t < num_tokens; t++) {
        for (uint32_t k = 0u; k < ERGO_EXPERTS_PER_TOKEN; k++) {
            const uint32_t eid = w->route_ids_host[t * ERGO_EXPERTS_PER_TOKEN + k];
            const uint32_t pos = cursor[eid]++;
            w->prefill_tok_ids_host[pos] = t;
            w->prefill_rank_ids_host[pos] = k;
        }
    }

    /* O(1) resident lookup + optional transactional prefill-to-decode cache warming. */
    uint32_t cached_slot_of[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint8_t protect_mask[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint32_t warm_admit_slot[ERGO_ROUTED_EXPERTS_PER_LAYER];
    memset(protect_mask, 0, sizeof protect_mask);
    for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
        cached_slot_of[e] = w->expert_cache
                                ? ergo_expert_cache_lookup(w->expert_cache,
                                                           cache_layer, (uint16_t)e)
                                : ERGO_EXPERT_CACHE_NO_SLOT;
        warm_admit_slot[e] = ERGO_EXPERT_CACHE_NO_SLOT;
        if (counts[e] > 0u && cached_slot_of[e] != ERGO_EXPERT_CACHE_NO_SLOT) {
            protect_mask[e] = 1u;
        }
    }

    bool prefill_warm_active = false;
    if (w->expert_cache && w->cfg.prefill_warm_cache) {
        double expert_scores[ERGO_ROUTED_EXPERTS_PER_LAYER];
        memset(expert_scores, 0, sizeof expert_scores);
        const double hl = (w->cfg.cache_half_life > 0.0) ? w->cfg.cache_half_life : 16.0;
        const double decay = pow(0.5, 1.0 / hl);
        double tok_w = 1.0;
        for (uint32_t rev = 0u; rev < num_tokens; rev++) {
            const uint32_t t = num_tokens - 1u - rev;
            for (uint32_t k = 0u; k < ERGO_EXPERTS_PER_TOKEN; k++) {
                const uint32_t eid = w->route_ids_host[t * ERGO_EXPERTS_PER_TOKEN + k];
                expert_scores[eid] += tok_w;
            }
            tok_w *= decay;
        }
        if (!ergo_expert_cache_plan_prefill_warm(
                w->expert_cache, cache_layer, expert_scores,
                ERGO_ROUTED_EXPERTS_PER_LAYER, protect_mask,
                warm_admit_slot, error, error_size)) {
            return false;
        }
        prefill_warm_active = true;
    }

    PrefillExpertJob hit_jobs[ERGO_ROUTED_EXPERTS_PER_LAYER];
    PrefillExpertJob miss_jobs[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint32_t hit_n = 0u, miss_n = 0u;
    ergo_tp_moe_task remote_tasks[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint32_t remote_n = 0u;
    uint32_t total_remote_rows = 0u;
    uint8_t remote_admit_queued[ERGO_ROUTED_EXPERTS_PER_LAYER];
    memset(remote_admit_queued, 0, sizeof remote_admit_queued);

    for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; e++) {
        if (counts[e] == 0u) continue;
        PrefillExpertJob job;
        memset(&job, 0, sizeof job);
        job.expert_id = e;
        job.offset = offsets[e];
        job.count = counts[e];
        if (cached_slot_of[e] != ERGO_EXPERT_CACHE_NO_SLOT) {
            if (w->tp_enabled && cached_slot_of[e] >= w->tp_local_slots) {
                remote_tasks[remote_n].sparky_slot = cached_slot_of[e] - w->tp_local_slots;
                remote_tasks[remote_n].row_count = counts[e];
                remote_tasks[remote_n].expert_id = e;
                remote_tasks[remote_n].flags = ERGO_TP_MOE_TASK_CACHE_HIT;
                remote_n++;
                memcpy(w->tp_moe_tok_ids_host + total_remote_rows,
                       w->prefill_tok_ids_host + offsets[e],
                       (size_t)counts[e] * sizeof(uint32_t));
                memcpy(w->tp_moe_rank_ids_host + total_remote_rows,
                       w->prefill_rank_ids_host + offsets[e],
                       (size_t)counts[e] * sizeof(uint32_t));
                total_remote_rows += counts[e];
            } else {
                job.in_cache = true;
                job.cache_slot = cached_slot_of[e];
                hit_jobs[hit_n++] = job;
            }
        } else {
            if (w->mzg2_store &&
                ergo_mzg2_store_span(w->mzg2_store, layer, e, &job.mzg2_span)) {
                job.use_mzg2 = true;
                job.sort_key = job.mzg2_span.offset;
            } else {
                ergo_expert_spans es;
                if (!ergo_resolve_expert_spans(&w->st_model, layer, e, &es,
                                               error, error_size)) {
                    if (prefill_warm_active) ergo_expert_cache_abort(w->expert_cache);
                    return false;
                }
                build_raw_span_plans(&w->st_model, &es, job.raw);
                job.use_mzg2 = false;
                job.sort_key = es.up_packed_offset;
            }
            miss_jobs[miss_n++] = job;
        }
    }
    if (miss_n > 1u) {
        qsort(miss_jobs, miss_n, sizeof(PrefillExpertJob), compare_prefill_jobs);
    }

    /* Dual-NVMe TP=2+EP=2 prefill: split MZG2 misses strictly 50/50 between Rank 0 (990 PRO)
     * and Rank 1 (9100 PRO), warming Rank 1's L2 directly from its local NVMe with zero USB4 fills! */
    if (w->tp_enabled && w->tp_r1_has_mzg2 && miss_n >= 2u) {
        PrefillExpertJob local_miss[ERGO_ROUTED_EXPERTS_PER_LAYER];
        uint32_t local_mn = 0u;
        uint32_t r1_mn = 0u;
        const bool r0_dual = ergo_mzg2_store_has_mirror(w->mzg2_store);
        const uint32_t r1_pct = r0_dual
                                    ? ((w->tp_r1_mzg2_drives >= 2u) ? 50u : 38u)
                                    : ((w->tp_r1_mzg2_drives >= 2u) ? 62u : 50u);
        const uint32_t target_r1 = (miss_n * r1_pct) / 100u;
        /* Count forced warm_r1 first so we don't overload Rank 1 past target_r1! */
        uint32_t forced_r1 = 0u;
        for (uint32_t i = 0u; i < miss_n; i++) {
            const uint32_t e = miss_jobs[i].expert_id;
            const uint32_t admit_slot = prefill_warm_active ? warm_admit_slot[e]
                                                            : ERGO_EXPERT_CACHE_NO_SLOT;
            if (miss_jobs[i].use_mzg2 && admit_slot != ERGO_EXPERT_CACHE_NO_SLOT &&
                admit_slot >= w->tp_local_slots) {
                forced_r1++;
            }
        }
        uint32_t extra_r1_budget = (target_r1 > forced_r1) ? (target_r1 - forced_r1) : 0u;
        uint32_t flex_idx = 0u;
        for (uint32_t i = 0u; i < miss_n; i++) {
            const PrefillExpertJob &jb = miss_jobs[i];
            const uint32_t e = jb.expert_id;
            const uint32_t admit_slot = prefill_warm_active ? warm_admit_slot[e]
                                                            : ERGO_EXPERT_CACHE_NO_SLOT;
            const bool warm_r0 = (admit_slot != ERGO_EXPERT_CACHE_NO_SLOT &&
                                  admit_slot < w->tp_local_slots);
            const bool warm_r1 = (admit_slot != ERGO_EXPERT_CACHE_NO_SLOT &&
                                  admit_slot >= w->tp_local_slots);
            bool send_r1 = false;
            if (jb.use_mzg2) {
                if (warm_r1) {
                    send_r1 = true;
                } else if (!warm_r0) {
                    if (extra_r1_budget > 0u && (flex_idx & 1u) == 1u) {
                        send_r1 = true;
                        extra_r1_budget--;
                    }
                    flex_idx++;
                }
            }
            if (send_r1) {
                remote_tasks[remote_n].sparky_slot = warm_r1 ? (admit_slot - w->tp_local_slots) : 0u;
                remote_tasks[remote_n].row_count = jb.count;
                remote_tasks[remote_n].expert_id = e;
                remote_tasks[remote_n].flags = ERGO_TP_MOE_TASK_LOCAL_NVME |
                                               (warm_r1 ? ERGO_TP_MOE_TASK_ADMIT_L2 : 0u);
                remote_n++;
                memcpy(w->tp_moe_tok_ids_host + total_remote_rows,
                       w->prefill_tok_ids_host + jb.offset,
                       (size_t)jb.count * sizeof(uint32_t));
                memcpy(w->tp_moe_rank_ids_host + total_remote_rows,
                       w->prefill_rank_ids_host + jb.offset,
                       (size_t)jb.count * sizeof(uint32_t));
                total_remote_rows += jb.count;
                if (warm_r1) {
                    remote_admit_queued[e] = 2u; /* Admitted directly on R1 via local NVMe */
                }
                r1_mn++;
            } else {
                local_miss[local_mn++] = jb;
            }
        }
        (void)r1_mn;
        memcpy(miss_jobs, local_miss, (size_t)local_mn * sizeof(PrefillExpertJob));
        miss_n = local_mn;
    }

    /* Dispatch Sparky's L2 prefill hits immediately on link0 to overlap with Gorgon NVMe! */
    if (w->tp_enabled) {
        w->stats.tp_r1_hits += total_remote_rows;
        ergo_tp_msg_hdr mhdr = {
            ERGO_TP_CMD_MOE_DISPATCH, 0u, layer, remote_n, total_remote_rows
        };
        struct timespec wt0, wt1;
        clock_gettime(CLOCK_MONOTONIC, &wt0);
        if (!ergo_tp_send_all(w->tp_conn.fd0, &mhdr, sizeof(mhdr), error, error_size) ||
            (remote_n > 0u &&
             !ergo_tp_send_all(w->tp_conn.fd0, remote_tasks,
                               (size_t)remote_n * sizeof(ergo_tp_moe_task),
                               error, error_size)) ||
            (total_remote_rows > 0u &&
             !ergo_tp_send_all(w->tp_conn.fd0, w->tp_moe_tok_ids_host,
                               (size_t)total_remote_rows * sizeof(uint32_t),
                               error, error_size))) {
            if (prefill_warm_active) ergo_expert_cache_abort(w->expert_cache);
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &wt1);
        w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);
    }

    struct timespec io_t0, io_t1;
    clock_gettime(CLOCK_MONOTONIC, &io_t0);

    /* Interleaved miss-first prefill scheduler: NEVER queue all hit_jobs ahead of
     * miss_jobs on expert_stream (which stalls NVMe behind slot_done_events).
     * Instead, start QD2 NVMe immediately and interleave 1 hit_job per completed
     * miss so NVMe and GPU overlap at ~100% utilization! */
    uint32_t hit_launched = 0u;
    auto launch_one_hit = [&]() -> bool {
        if (hit_launched >= hit_n) return true;
        const PrefillExpertJob *hj = &hit_jobs[hit_launched++];
        const uint8_t *slot_dev = cache_slot_dev_ptr(w, hj->cache_slot);
        if (!launch_prefill_expert_from_ptrs(
                w, hj,
                slot_dev + kCanonicalOff[0], slot_dev + kCanonicalOff[1],
                slot_dev + kCanonicalOff[2], slot_dev + kCanonicalOff[3])) {
            set_error(error, error_size, "layer-%u prefill hit launch failed", layer);
            return false;
        }
        return true;
    };

    /* Stream uncached experts with QD2 io_uring ring & event-synchronized slots. */
    const uint16_t qd = w->cfg.io_qd;
    bool slot_busy[kStagingSlots];
    bool slot_has_event[kStagingSlots];
    uint32_t slot_job[kStagingSlots];
    uint32_t slot_spans_done[kStagingSlots];
    memset(slot_busy, 0, sizeof slot_busy);
    memset(slot_has_event, 0, sizeof slot_has_event);
    memset(slot_job, 0, sizeof slot_job);
    memset(slot_spans_done, 0, sizeof slot_spans_done);

    uint32_t mzg2_jobs[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint32_t raw_jobs[ERGO_ROUTED_EXPERTS_PER_LAYER];
    uint32_t mzg2_jn = 0u, raw_jn = 0u;
    for (uint32_t i = 0u; i < miss_n; i++) {
        if (miss_jobs[i].use_mzg2) mzg2_jobs[mzg2_jn++] = i;
        else raw_jobs[raw_jn++] = i;
    }

    auto abort_prefill = [&]() {
        k3_striped_io_drain_ignore(w->mzg2_ring);
        drain_ring_ignore(w->raw_ring);
        (void)hipStreamSynchronize(w->expert_stream);
        if (prefill_warm_active) {
            ergo_expert_cache_abort(w->expert_cache);
            prefill_warm_active = false;
        }
    };

    bool expert_stream_synced = false;

    /* 1. Stream MZG2 prefill misses (ring of kMzg2TempSlots=4 staging/decode pairs;
     * unified single-ring per-expert dual-drive NVMe striping when mzg2_dual_ring is active). */
    if (mzg2_jn > 0u) {
        uint32_t next_j = 0u;
        uint32_t done_j = 0u;
        uint32_t inflight = 0u;
        uint32_t rr_slot = 0u;

        auto submit_mzg2_one = [&]() -> bool {
            const uint32_t s = rr_slot % kMzg2TempSlots;
            rr_slot++;
            if (slot_has_event[s]) {
                if (hipEventSynchronize(w->slot_done_events[s]) != hipSuccess) {
                    set_error(error, error_size, "layer-%u prefill slot sync failed", layer);
                    return false;
                }
                if (w->mzg2_errors_host[s] != 0u) {
                    set_error(error, error_size,
                              "layer-%u prefill MZG2 integrity error flags=0x%x",
                              layer, w->mzg2_errors_host[s]);
                    return false;
                }
                slot_has_event[s] = false;
            }
            const uint32_t ji = mzg2_jobs[next_j++];
            const PrefillExpertJob *job = &miss_jobs[ji];
            k3_striped_io_req req;
            req.fd0 = job->mzg2_span.direct_fd;
            req.fd1 = job->mzg2_span.mirror_fd;
            req.offset = job->mzg2_span.offset;
            req.bytes = job->mzg2_span.bytes;
            req.min_bytes = job->mzg2_span.bytes;
            req.split_bytes = job->mzg2_span.split_bytes;
            req.slot = (uint16_t)s;
            req.user_data = ((uint64_t)ji << 8u) | s;
            if (!k3_striped_io_submit(w->mzg2_ring, &req, error, error_size)) {
                return false;
            }
            inflight++;
            return true;
        };

        auto launch_prefill_mzg2_ready = [&](uint32_t ji, uint32_t s) -> bool {
            const PrefillExpertJob *job = &miss_jobs[ji];
            if (w->fault_enabled && w->fault_layer == layer &&
                done_j >= w->fault_after_reads) {
                set_error(error, error_size,
                          "injected prefill I/O fault at layer-%u expert-%u",
                          layer, job->expert_id);
                return false;
            }
            w->stats.ssd_bytes_read += job->mzg2_span.bytes;
            w->stats.mzg2_blocks_decoded++;

            const uint32_t admit_slot = warm_admit_slot[job->expert_id];
            const bool admit_local =
                (admit_slot != ERGO_EXPERT_CACHE_NO_SLOT) &&
                (!w->tp_enabled || admit_slot < w->tp_local_slots);
            const bool admit_remote =
                w->tp_enabled && w->tp_fill_running &&
                (admit_slot != ERGO_EXPERT_CACHE_NO_SLOT) &&
                (admit_slot >= w->tp_local_slots);
            if (admit_remote) {
                const bool wait_full = (num_tokens > ERGO_SPEC_MAX_BATCH);
                if (tp_enqueue_fill(w, ERGO_TP_FILL_MZG2, admit_slot, layer,
                                    job->expert_id, w->staging_host[s],
                                    job->mzg2_span.bytes, false, wait_full)) {
                    remote_admit_queued[job->expert_id] = 1u;
                }
            }
            uint8_t *dest = admit_local
                                ? cache_slot_dev_ptr(w, admit_slot)
                                : w->mzg2_temp_dev[s];
            if (!ergo_mzg2_store_launch(w->mzg2_store, layer, job->expert_id,
                                        w->staging_host[s], w->staging_dev[s],
                                        job->mzg2_span.bytes, dest,
                                        w->mzg2_errors_dev + s,
                                        w->expert_stream, error, error_size) ||
                !launch_prefill_expert_from_ptrs(
                    w, job,
                    dest + kCanonicalOff[0], dest + kCanonicalOff[1],
                    dest + kCanonicalOff[2], dest + kCanonicalOff[3]) ||
                hipEventRecord(w->slot_done_events[s], w->expert_stream) != hipSuccess) {
                if (!error[0]) {
                    set_error(error, error_size,
                              "layer-%u prefill MZG2 launch failed expert-%u",
                              layer, job->expert_id);
                }
                return false;
            }
            slot_has_event[s] = true;
            inflight--;
            done_j++;
            while (next_j < mzg2_jn && inflight < qd) {
                if (!submit_mzg2_one()) return false;
            }
            /* Interleave 1 cached hit behind this miss's slot_done_event! */
            if (hit_launched < hit_n && !launch_one_hit()) return false;
            return true;
        };

        while (next_j < mzg2_jn && inflight < qd) {
            if (!submit_mzg2_one()) {
                abort_prefill();
                return false;
            }
        }
        /* Keep GPU productive during the very first NVMe read (~2.7 ms). */
        for (uint32_t pre_h = 0u; pre_h < 2u && hit_launched < hit_n; ++pre_h) {
            if (!launch_one_hit()) {
                abort_prefill();
                return false;
            }
        }
        while (done_j < mzg2_jn) {
            k3_striped_io_done comps[kStagingSlots];
            uint16_t got = 0u;
            if (!k3_striped_io_wait(w->mzg2_ring, comps, kStagingSlots, &got, error, error_size)) {
                abort_prefill();
                return false;
            }
            for (uint16_t i = 0u; i < got; i++) {
                const uint32_t ji = (uint32_t)(comps[i].user_data >> 8u);
                const uint32_t s = (uint32_t)(comps[i].user_data & 0xffu);
                const PrefillExpertJob *job = &miss_jobs[ji];
                if (comps[i].result < 0 || (uint32_t)comps[i].result != job->mzg2_span.bytes) {
                    set_error(error, error_size,
                              "layer-%u prefill MZG2 read failed expert-%u",
                              layer, job->expert_id);
                    abort_prefill();
                    return false;
                }
                if (!launch_prefill_mzg2_ready(ji, s)) {
                    abort_prefill();
                    return false;
                }
            }
        }
        /* Drain any remaining cached hits before syncing expert_stream once. */
        while (hit_launched < hit_n) {
            if (!launch_one_hit()) {
                abort_prefill();
                return false;
            }
        }
        if (hipStreamSynchronize(w->expert_stream) != hipSuccess) {
            set_error(error, error_size, "layer-%u prefill MZG2 sync failed", layer);
            abort_prefill();
            return false;
        }
        expert_stream_synced = true;
        for (uint32_t s = 0u; s < kMzg2TempSlots; s++) {
            if (slot_has_event[s] && w->mzg2_errors_host[s] != 0u) {
                set_error(error, error_size,
                          "layer-%u prefill MZG2 final integrity error flags=0x%x",
                          layer, w->mzg2_errors_host[s]);
                abort_prefill();
                return false;
            }
            slot_has_event[s] = false;
        }
    }

    /* Drain any cached hits when there were no MZG2 misses. */
    while (hit_launched < hit_n) {
        if (!launch_one_hit()) {
            abort_prefill();
            return false;
        }
        expert_stream_synced = false;
    }

    /* 2. Stream Raw 4-span prefill misses (ring of kStagingSlots=8 slots, QD2). */
    if (raw_jn > 0u) {
        /* Read up to 2 experts in flight (keeping QD2 total raw spans in flight). */
        uint32_t next_j = 0u;
        uint32_t next_span = 0u;
        uint32_t cur_slot = 0u;
        uint32_t active_slots_by_job[ERGO_ROUTED_EXPERTS_PER_LAYER];
        uint32_t spans_done_by_job[ERGO_ROUTED_EXPERTS_PER_LAYER];
        memset(spans_done_by_job, 0, sizeof spans_done_by_job);
        uint32_t inflight_spans = 0u;
        uint32_t experts_done = 0u;

        auto submit_raw_span = [&]() -> bool {
            if (next_span == 0u) {
                /* Acquire next staging slot in round-robin order. */
                const uint32_t s = cur_slot % kStagingSlots;
                cur_slot++;
                if (slot_has_event[s]) {
                    if (hipEventSynchronize(w->slot_done_events[s]) != hipSuccess) {
                        set_error(error, error_size,
                                  "layer-%u prefill raw slot sync failed", layer);
                        return false;
                    }
                    slot_has_event[s] = false;
                }
                active_slots_by_job[next_j] = s;
            }
            const uint32_t ji = raw_jobs[next_j];
            const uint32_t s = active_slots_by_job[next_j];
            const uint32_t si = next_span;
            const RawSpanPlan *sp = &miss_jobs[ji].raw[si];
            k3_io_request req;
            req.fd = sp->fd;
            req.offset = sp->aligned_off;
            req.bytes = sp->read_bytes;
            req.buffer_index = (uint16_t)(s * 4u + si);
            req.user_data = ((uint64_t)next_j << 16u) | ((uint64_t)s << 8u) | si;
            if (!k3_io_uring_submit(w->raw_ring, &req, 1u, error, error_size)) {
                return false;
            }
            inflight_spans++;
            next_span++;
            if (next_span == 4u) {
                next_span = 0u;
                next_j++;
            }
            return true;
        };

        while (next_j < raw_jn && inflight_spans < qd) {
            if (!submit_raw_span()) {
                abort_prefill();
                return false;
            }
        }
        while (experts_done < raw_jn) {
            k3_io_completion comps[32];
            uint16_t got = 0u;
            if (!k3_io_uring_wait(w->raw_ring, comps, 32u, &got, error, error_size)) {
                abort_prefill();
                return false;
            }
            inflight_spans -= got;
            for (uint16_t i = 0u; i < got; i++) {
                const uint32_t idx = (uint32_t)(comps[i].user_data >> 16u);
                const uint32_t s = (uint32_t)((comps[i].user_data >> 8u) & 0xffu);
                const uint32_t si = (uint32_t)(comps[i].user_data & 0xffu);
                const PrefillExpertJob *job = &miss_jobs[raw_jobs[idx]];
                const RawSpanPlan *sp = &job->raw[si];
                if (comps[i].result < 0 ||
                    (uint64_t)comps[i].result < sp->need_bytes) {
                    set_error(error, error_size,
                              "layer-%u prefill raw read failed expert-%u span=%u",
                              layer, job->expert_id, si);
                    abort_prefill();
                    return false;
                }
                w->stats.ssd_bytes_read += (uint64_t)comps[i].result;
                spans_done_by_job[idx]++;
                if (spans_done_by_job[idx] == 4u) {
                    if (w->fault_enabled && w->fault_layer == layer &&
                        experts_done >= w->fault_after_reads) {
                        set_error(error, error_size,
                                  "injected prefill I/O fault at layer-%u expert-%u",
                                  layer, job->expert_id);
                        abort_prefill();
                        return false;
                    }
                    w->stats.raw_experts_read++;
                    const uint8_t *base = (const uint8_t *)w->staging_dev[s];
                    const uint8_t *rp[4] = {
                        base + kRawSubOff[0] + job->raw[0].head_pad,
                        base + kRawSubOff[1] + job->raw[1].head_pad,
                        base + kRawSubOff[2] + job->raw[2].head_pad,
                        base + kRawSubOff[3] + job->raw[3].head_pad,
                    };
                    if (!launch_prefill_expert_from_ptrs(
                            w, job, rp[0], rp[1], rp[2], rp[3])) {
                        set_error(error, error_size,
                                  "layer-%u prefill raw launch failed expert-%u",
                                  layer, job->expert_id);
                        abort_prefill();
                        return false;
                    }
                    const uint32_t admit_slot = warm_admit_slot[job->expert_id];
                    if (admit_slot != ERGO_EXPERT_CACHE_NO_SLOT &&
                        (!w->tp_enabled || admit_slot < w->tp_local_slots)) {
                        uint8_t *dst_slot = cache_slot_dev_ptr(w, admit_slot);
                        for (uint32_t sp_i = 0u; sp_i < 4u; sp_i++) {
                            if (hipMemcpyAsync(dst_slot + kCanonicalOff[sp_i], rp[sp_i],
                                               kCanonicalBytes[sp_i],
                                               hipMemcpyDeviceToDevice,
                                               w->expert_stream) != hipSuccess) {
                                set_error(error, error_size,
                                          "layer-%u prefill raw warm copy failed", layer);
                                abort_prefill();
                                return false;
                            }
                        }
                    }
                    if (hipEventRecord(w->slot_done_events[s], w->expert_stream) != hipSuccess) {
                        set_error(error, error_size,
                                  "layer-%u prefill raw event failed expert-%u",
                                  layer, job->expert_id);
                        abort_prefill();
                        return false;
                    }
                    slot_has_event[s] = true;
                    experts_done++;
                }
            }
            while (next_j < raw_jn && inflight_spans < qd) {
                if (!submit_raw_span()) {
                    abort_prefill();
                    return false;
                }
            }
        }
        expert_stream_synced = false;
    }

    if (!expert_stream_synced && hipStreamSynchronize(w->expert_stream) != hipSuccess) {
        set_error(error, error_size, "layer-%u prefill expert_stream sync failed", layer);
        abort_prefill();
        return false;
    }
    clock_gettime(CLOCK_MONOTONIC, &io_t1);
    const double io_sec = elapsed_sec(io_t0, io_t1);
    w->stats.last_io_seconds += io_sec;
    if (num_tokens > ERGO_SPEC_MAX_BATCH) {
        w->prefill_profile.moe_io_ms += io_sec * 1e3;
    }

    if (prefill_warm_active) {
        if (!ergo_expert_cache_commit(w->expert_cache, error, error_size)) {
            return false;
        }
        prefill_warm_active = false;
        if (w->tp_enabled) {
            /* Cancel any remote-assigned prefill slot that was not actually queued/admitted. */
            for (uint32_t e = 0u; e < ERGO_ROUTED_EXPERTS_PER_LAYER; ++e) {
                if (warm_admit_slot[e] != ERGO_EXPERT_CACHE_NO_SLOT &&
                    warm_admit_slot[e] >= w->tp_local_slots) {
                    if (remote_admit_queued[e] == 2u) {
                        ergo_expert_cache_complete_remote_fill(w->expert_cache,
                                                               warm_admit_slot[e],
                                                               cache_layer, (uint16_t)e);
                    } else if (!remote_admit_queued[e]) {
                        ergo_expert_cache_cancel_remote_fill(w->expert_cache, warm_admit_slot[e]);
                    }
                }
            }
            tp_drain_fill_acks(w);
        }
    }

    if (w->tp_enabled) {
        struct timespec wt0, wt1;
        clock_gettime(CLOCK_MONOTONIC, &wt0);
        const size_t sh_bytes = (size_t)num_tokens * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
        if (!ergo_tp_recv_all(w->tp_conn.fd0, w->tp_recv_bf16_host, sh_bytes, error, error_size)) {
            return false;
        }
        if (total_remote_rows > 0u) {
            const size_t moe_bytes = (size_t)total_remote_rows * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
            if (!ergo_tp_recv_all(w->tp_conn.fd0, w->tp_moe_recv_host, moe_bytes, error, error_size)) {
                return false;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &wt1);
        const double wsec = elapsed_sec(wt0, wt1);
        w->stats.tp_wire_seconds += wsec;
        if (num_tokens > ERGO_SPEC_MAX_BATCH) {
            w->prefill_profile.moe_wire_ms += wsec * 1e3;
        }

        if (!k3_rocm_add_bf16(w->shared_out_dev, w->shared_out_dev, w->tp_recv_bf16_dev,
                              (uint64_t)num_tokens * ERGO_HIDDEN_SIZE, w->main_stream)) {
            set_error(error, error_size, "layer-%u prefill TP shared add failed", layer);
            return false;
        }
        if (total_remote_rows > 0u) {
            if (!ergo_rocm_scatter_expert_slots_bf16(
                    w->expert_slots_dev, w->tp_moe_recv_dev,
                    w->tp_moe_tok_ids_dev, w->tp_moe_rank_ids_dev,
                    total_remote_rows, ERGO_EXPERTS_PER_TOKEN, ERGO_HIDDEN_SIZE,
                    w->main_stream)) {
                set_error(error, error_size, "layer-%u prefill TP scatter failed", layer);
                return false;
            }
        }
    }

    struct timespec comb_t0, comb_t1;
    clock_gettime(CLOCK_MONOTONIC, &comb_t0);
    if (!ergo_rocm_experts_reduce_and_add_shared_bf16(
            w->branch_out_dev, w->expert_slots_dev, w->route_ids_dev,
            w->route_weights_dev, lw->expert_output_norm, w->shared_out_dev,
            lw->shared_output_norm, num_tokens, ERGO_EXPERTS_PER_TOKEN,
            ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, w->main_stream) ||
        !ergo_rocm_post_norm_residual_blend(
            w->hidden_dev, w->branch_out_dev, lw->ffn_post_norm,
            lw->ffn_branch_coeff, lw->ffn_residual_coeff, num_tokens,
            ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, w->main_stream)) {
        set_error(error, error_size, "layer-%u prefill MoE combine failed", layer);
        return false;
    }
    if (w->tp_enabled) {
        const size_t hidden_bytes = (size_t)num_tokens * ERGO_HIDDEN_SIZE * sizeof(float);
        if (hipStreamSynchronize(w->main_stream) != hipSuccess) {
            set_error(error, error_size, "layer-%u prefill TP sync failed", layer);
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &comb_t1);
        if (num_tokens > ERGO_SPEC_MAX_BATCH) {
            w->prefill_profile.moe_combine_ms += elapsed_sec(comb_t0, comb_t1) * 1e3;
        }
        struct timespec wt0, wt1;
        clock_gettime(CLOCK_MONOTONIC, &wt0);
        uint32_t ok_st = 0u;
        if (!ergo_tp_send_two(w->tp_conn.fd0, &ok_st, sizeof(ok_st),
                              w->hidden_host, hidden_bytes, error, error_size)) {
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &wt1);
        const double wsec = elapsed_sec(wt0, wt1);
        w->stats.tp_wire_seconds += wsec;
        if (num_tokens > ERGO_SPEC_MAX_BATCH) {
            w->prefill_profile.moe_wire_ms += wsec * 1e3;
        }
    } else {
        clock_gettime(CLOCK_MONOTONIC, &comb_t1);
        if (num_tokens > ERGO_SPEC_MAX_BATCH) {
            w->prefill_profile.moe_combine_ms += elapsed_sec(comb_t0, comb_t1) * 1e3;
        }
    }
    return true;
}

struct SpecVerifyCtx {
    ergo_sample_params *sample;
    uint32_t           *out_tokens;
    uint32_t           *out_count;
    uint32_t           *out_accepted;
};

static bool run_chunk_internal(ergo_worker      *w,
                               const uint32_t   *token_ids,
                               uint32_t          num_tokens,
                               bool              compute_logits,
                               ergo_step_result *result,
                               SpecVerifyCtx    *spec,
                               char             *error,
                               size_t            error_size)
{
    if (result) {
        memset(result, 0, sizeof *result);
    }
    if (num_tokens == 0u || num_tokens > w->cfg.chunk_tokens) {
        set_error(error, error_size, "invalid chunk token count %u", num_tokens);
        return false;
    }
    for (uint32_t t = 0u; t < num_tokens; t++) {
        if (token_ids[t] >= ERGO_VOCAB_SIZE) {
            set_error(error, error_size, "token_id %u out of range", token_ids[t]);
            return false;
        }
    }

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);
    w->stats.last_io_seconds = 0.0;

    const uint64_t start_pos = w->kv->committed_len;
    if (!ergo_kv_tx_begin(w->kv, num_tokens, error, error_size)) {
        return false;
    }

    /* 1. Gather host F32 embeddings into zero-copy HIP-mapped hidden buffer
     *    and compute exact float64-phase RoPE cos/sin for all chunk positions. */
    if (w->tp_enabled) {
        tp_drain_fill_acks(w);
    }
    for (uint32_t t = 0u; t < num_tokens; t++) {
        const float *emb_row = w->tok_embeddings_host + (size_t)token_ids[t] * ERGO_HIDDEN_SIZE;
        memcpy(w->hidden_host + (size_t)t * ERGO_HIDDEN_SIZE,
               emb_row,
               (size_t)ERGO_HIDDEN_SIZE * sizeof(float));
        if (w->tp_enabled) {
            memcpy(w->tp_hidden_send_host + (size_t)t * ERGO_HIDDEN_SIZE,
                   emb_row,
                   (size_t)ERGO_HIDDEN_SIZE * sizeof(float));
        }
        ergo_rope_cos_sin(w->rope_cos_host + (size_t)t * (ERGO_HEAD_DIM / 2u),
                          w->rope_sin_host + (size_t)t * (ERGO_HEAD_DIM / 2u),
                          w->rope_inv_freq,
                          start_pos + (uint64_t)t);
    }

    const bool want_logits = compute_logits && w->lm_head_dev && w->final_norm_dev;
    const bool all_logits = (spec != nullptr) && want_logits;
    const bool track_prefill_prof = (num_tokens > 1u && !spec);
    if (w->tp_enabled) {
        uint32_t sflags = want_logits ? ERGO_TP_STEP_FLAG_WANT_LOGITS : 0u;
        if (all_logits) sflags |= ERGO_TP_STEP_FLAG_ALL_LOGITS;
        ergo_tp_msg_hdr shdr = {
            ERGO_TP_CMD_STEP_START, sflags, start_pos, num_tokens, 0u
        };
        struct timespec wt0, wt1;
        clock_gettime(CLOCK_MONOTONIC, &wt0);
        const size_t hidden_bytes = (size_t)num_tokens * ERGO_HIDDEN_SIZE * sizeof(float);
        if (!ergo_tp_send_two(w->tp_conn.fd0, &shdr, sizeof(shdr),
                              w->tp_hidden_send_host, hidden_bytes, error, error_size)) {
            ergo_kv_tx_rollback(w->kv);
            return false;
        }
        clock_gettime(CLOCK_MONOTONIC, &wt1);
        w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);
    }

    /* 2. Run active layers 0..active_layers-1. */
    if (num_tokens > 1u && w->expert_cache && w->cfg.prefill_warm_cache) {
        ergo_expert_cache_advance_prefill_epoch(w->expert_cache, num_tokens);
    }
    struct timespec decode_seg_t0 = t_start;
    for (uint32_t layer = 0u; layer < w->active_layers; layer++) {
        struct timespec pf_attn_t0;
        if (track_prefill_prof) clock_gettime(CLOCK_MONOTONIC, &pf_attn_t0);
        const LayerWeights *lw = &w->layers[layer];
        const bool is_global = ergo_layer_is_global(layer);
        const bool apply_rope = ergo_layer_uses_rope(layer);
        const uint32_t kv_cap = w->kv->capacity[layer];

        /* Attention block */
        if (!ergo_rocm_rmsnorm_f32_to_bf16(w->normed_bf16_dev, w->hidden_dev,
                                           lw->attn_pre_norm, num_tokens,
                                           ERGO_HIDDEN_SIZE,
                                           (float)ERGO_RMS_NORM_EPS, w->main_stream) ||
            !static_proj_dispatch(w, w->qkv_dev, lw->wqkv, lw->wqkv_q8, lw->wqkv_s,
                                  w->normed_bf16_dev, num_tokens,
                                  w->qkv_width, ERGO_HIDDEN_SIZE,
                                  w->main_stream) ||
            !ergo_rocm_qkv_norm_rope_tp(w->q_dev, w->k_chunk_dev, w->v_chunk_dev,
                                        w->qkv_dev, lw->q_norm, lw->k_norm,
                                        w->rope_cos_dev, w->rope_sin_dev,
                                        apply_rope, num_tokens,
                                        w->q_heads, w->kv_heads,
                                        (float)ERGO_RMS_NORM_EPS, w->main_stream)) {
            abort_pending_decode_layer(w);
            (void)hipStreamSynchronize(w->main_stream);
            ergo_kv_tx_rollback(w->kv);
            set_error(error, error_size, "layer-%u QKV failed", layer);
            return false;
        }

        bool attn_ok = false;
        if (num_tokens == 1u) {
            attn_ok = ergo_rocm_attention_decode_tp(
                w->attn_out_dev, w->q_dev, w->kv_k_dev[layer], w->kv_v_dev[layer],
                w->k_chunk_dev, w->v_chunk_dev, w->attn_scores_dev, kv_cap,
                w->q_heads, w->kv_heads, is_global, start_pos, w->main_stream);
        } else {
            attn_ok = ergo_rocm_attention_prefill_tp(
                w->attn_out_dev, w->q_dev, w->kv_k_dev[layer], w->kv_v_dev[layer],
                w->k_chunk_dev, w->v_chunk_dev, w->attn_scores_dev,
                w->attn_scores_floats, kv_cap, w->q_heads, w->kv_heads,
                is_global, start_pos, num_tokens, w->main_stream);
        }
        uint16_t *wo_dst = w->tp_enabled ? w->tp_send_bf16_dev : w->branch_out_dev;
        if (!attn_ok ||
            !ergo_rocm_kv_write_chunk_tp(w->kv_k_dev[layer], w->kv_v_dev[layer],
                                         w->k_chunk_dev, w->v_chunk_dev, kv_cap,
                                         w->kv_heads, is_global, start_pos, num_tokens,
                                         w->main_stream) ||
            !static_proj_dispatch(w, wo_dst, lw->wo, lw->wo_q8, lw->wo_s,
                                  w->attn_out_dev, num_tokens,
                                  ERGO_HIDDEN_SIZE, w->q_stride,
                                  w->main_stream)) {
            abort_pending_decode_layer(w);
            (void)hipStreamSynchronize(w->main_stream);
            ergo_kv_tx_rollback(w->kv);
            set_error(error, error_size, "layer-%u attention failed", layer);
            return false;
        }
        if (w->tp_enabled) {
            const size_t bf16_bytes = (size_t)num_tokens * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
            if (hipStreamSynchronize(w->main_stream) != hipSuccess) {
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "layer-%u TP wo sync failed", layer);
                return false;
            }
            struct timespec wt0, wt1;
            clock_gettime(CLOCK_MONOTONIC, &wt0);
            if (!ergo_tp_exchange_fd(w->tp_conn.fd0, w->tp_send_bf16_host,
                                     w->tp_recv_bf16_host, bf16_bytes, error, error_size)) {
                ergo_kv_tx_rollback(w->kv);
                return false;
            }
            clock_gettime(CLOCK_MONOTONIC, &wt1);
            w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);
            if (!ergo_rocm_add_post_norm_residual_blend(
                    w->hidden_dev, w->tp_send_bf16_dev, w->tp_recv_bf16_dev,
                    lw->attn_post_norm, lw->attn_branch_coeff, lw->attn_residual_coeff,
                    num_tokens, ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                    w->main_stream)) {
                abort_pending_decode_layer(w);
                (void)hipStreamSynchronize(w->main_stream);
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "layer-%u TP attention blend failed", layer);
                return false;
            }
        } else if (!ergo_rocm_post_norm_residual_blend(
                w->hidden_dev, w->branch_out_dev, lw->attn_post_norm,
                lw->attn_branch_coeff, lw->attn_residual_coeff, num_tokens,
                ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, w->main_stream)) {
            abort_pending_decode_layer(w);
            (void)hipStreamSynchronize(w->main_stream);
            ergo_kv_tx_rollback(w->kv);
            set_error(error, error_size, "layer-%u attention blend failed", layer);
            return false;
        }

        /* FFN block */
        if (!ergo_rocm_rmsnorm_f32_to_bf16(w->normed_bf16_dev, w->hidden_dev,
                                           lw->ffn_pre_norm, num_tokens,
                                           ERGO_HIDDEN_SIZE,
                                           (float)ERGO_RMS_NORM_EPS, w->main_stream)) {
            abort_pending_decode_layer(w);
            (void)hipStreamSynchronize(w->main_stream);
            ergo_kv_tx_rollback(w->kv);
            set_error(error, error_size, "layer-%u FFN pre-norm failed", layer);
            return false;
        }

        if (ergo_layer_is_dense(layer)) {
            uint16_t *dn_dst = w->tp_enabled ? w->tp_send_bf16_dev : w->branch_out_dev;
            if (!static_proj_dispatch(w, w->dense_inter_dev, lw->dense_up,
                                      lw->dense_up_q8, lw->dense_up_s,
                                      w->normed_bf16_dev, num_tokens,
                                      w->dense_inter, ERGO_HIDDEN_SIZE,
                                      w->main_stream) ||
                !ergo_rocm_relu2_bf16(w->dense_inter_dev, w->dense_inter_dev,
                                      (uint64_t)num_tokens * w->dense_inter,
                                      w->main_stream) ||
                !static_proj_dispatch(w, dn_dst, lw->dense_down,
                                      lw->dense_down_q8, lw->dense_down_s,
                                      w->dense_inter_dev, num_tokens,
                                      ERGO_HIDDEN_SIZE, w->dense_inter,
                                      w->main_stream)) {
                abort_pending_decode_layer(w);
                (void)hipStreamSynchronize(w->main_stream);
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "layer-%u dense FFN failed", layer);
                return false;
            }
            if (w->tp_enabled) {
                const size_t bf16_bytes = (size_t)num_tokens * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
                if (hipStreamSynchronize(w->main_stream) != hipSuccess) {
                    ergo_kv_tx_rollback(w->kv);
                    set_error(error, error_size, "layer-0 TP dense sync failed");
                    return false;
                }
                struct timespec wt0, wt1;
                clock_gettime(CLOCK_MONOTONIC, &wt0);
                if (!ergo_tp_exchange_fd(w->tp_conn.fd0, w->tp_send_bf16_host,
                                         w->tp_recv_bf16_host, bf16_bytes, error, error_size)) {
                    ergo_kv_tx_rollback(w->kv);
                    return false;
                }
                clock_gettime(CLOCK_MONOTONIC, &wt1);
                w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);
                if (!ergo_rocm_add_post_norm_residual_blend(
                        w->hidden_dev, w->tp_send_bf16_dev, w->tp_recv_bf16_dev,
                        lw->ffn_post_norm, lw->ffn_branch_coeff, lw->ffn_residual_coeff,
                        num_tokens, ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                        w->main_stream)) {
                    abort_pending_decode_layer(w);
                    (void)hipStreamSynchronize(w->main_stream);
                    ergo_kv_tx_rollback(w->kv);
                    set_error(error, error_size, "layer-%u TP dense blend failed", layer);
                    return false;
                }
            } else if (!ergo_rocm_post_norm_residual_blend(
                    w->hidden_dev, w->branch_out_dev, lw->ffn_post_norm,
                    lw->ffn_branch_coeff, lw->ffn_residual_coeff, num_tokens,
                    ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS, w->main_stream)) {
                abort_pending_decode_layer(w);
                (void)hipStreamSynchronize(w->main_stream);
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "layer-%u dense blend failed", layer);
                return false;
            }
            if (track_prefill_prof) {
                (void)hipStreamSynchronize(w->main_stream);
                struct timespec pf_attn_t1;
                clock_gettime(CLOCK_MONOTONIC, &pf_attn_t1);
                w->prefill_profile.attn_static_ms += elapsed_sec(pf_attn_t0, pf_attn_t1) * 1e3;
            }
        } else {
            if (track_prefill_prof) {
                (void)hipStreamSynchronize(w->main_stream);
                struct timespec pf_attn_t1;
                clock_gettime(CLOCK_MONOTONIC, &pf_attn_t1);
                w->prefill_profile.attn_static_ms += elapsed_sec(pf_attn_t0, pf_attn_t1) * 1e3;
            }
            const bool ok = (num_tokens == 1u)
                                ? run_moe_decode(w, layer, &decode_seg_t0, error, error_size)
                                : run_moe_prefill(w, layer, num_tokens, error, error_size);
            if (!ok) {
                abort_pending_decode_layer(w);
                (void)hipStreamSynchronize(w->main_stream);
                ergo_kv_tx_rollback(w->kv);
                return false;
            }
            if (num_tokens == 1u) {
                clock_gettime(CLOCK_MONOTONIC, &decode_seg_t0);
            }
        }
    }

    /* 3. Optional final norm + LM head + argmax (or multi-row speculative verify). */
    struct timespec lm_t0;
    clock_gettime(CLOCK_MONOTONIC, &lm_t0);
    w->logits_valid = false;
    uint32_t commit_tokens = num_tokens;

    if (all_logits) {
        if (!w->spec_logits_dev) {
            const uint32_t r1_vocab = ERGO_VOCAB_SIZE - w->local_vocab;
            if (hipMalloc(&w->spec_logits_dev,
                          (size_t)ERGO_SPEC_MAX_BATCH * w->local_vocab * sizeof(float)) != hipSuccess) {
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "OOM allocating spec_logits_dev");
                return false;
            }
            w->spec_logits_host =
                (float *)malloc((size_t)ERGO_SPEC_MAX_BATCH * ERGO_VOCAB_SIZE * sizeof(float));
            if (w->tp_enabled && r1_vocab > 0u) {
                w->tp_spec_r1_host =
                    (float *)malloc((size_t)ERGO_SPEC_MAX_BATCH * r1_vocab * sizeof(float));
            }
            if (!w->spec_logits_host || (w->tp_enabled && r1_vocab > 0u && !w->tp_spec_r1_host)) {
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "OOM allocating spec_logits_host");
                return false;
            }
        }
        if (!ergo_rocm_rmsnorm_f32_to_bf16(w->normed_bf16_dev, w->hidden_dev,
                                           w->final_norm_dev, num_tokens,
                                           ERGO_HIDDEN_SIZE,
                                           (float)ERGO_RMS_NORM_EPS, w->main_stream) ||
            !k3_rocm_bf16_gemm_f32(w->spec_logits_dev, w->lm_head_dev,
                                   w->normed_bf16_dev, num_tokens,
                                   w->local_vocab, ERGO_HIDDEN_SIZE, w->main_stream) ||
            hipStreamSynchronize(w->main_stream) != hipSuccess) {
            abort_pending_decode_layer(w);
            (void)hipStreamSynchronize(w->main_stream);
            ergo_kv_tx_rollback(w->kv);
            set_error(error, error_size, "speculative batched LM head failed");
            return false;
        }
        if (w->tp_enabled) {
            const uint32_t r1_vocab = ERGO_VOCAB_SIZE - w->local_vocab;
            struct timespec wt0, wt1;
            clock_gettime(CLOCK_MONOTONIC, &wt0);
            if (!ergo_tp_recv_all(w->tp_conn.fd0, w->tp_spec_r1_host,
                                  (size_t)num_tokens * r1_vocab * sizeof(float),
                                  error, error_size)) {
                ergo_kv_tx_rollback(w->kv);
                return false;
            }
            clock_gettime(CLOCK_MONOTONIC, &wt1);
            w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);

            /* Copy R0 lower half and stitch R1 upper half per row into spec_logits_host. */
            const size_t r0_bytes = (size_t)w->local_vocab * sizeof(float);
            const size_t r1_bytes = (size_t)r1_vocab * sizeof(float);
            for (uint32_t r = 0u; r < num_tokens; ++r) {
                float *dst_row = w->spec_logits_host + (size_t)r * ERGO_VOCAB_SIZE;
                if (hipMemcpy(dst_row, w->spec_logits_dev + (size_t)r * w->local_vocab,
                              r0_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    ergo_kv_tx_rollback(w->kv);
                    set_error(error, error_size, "spec hipMemcpy R0 logits failed");
                    return false;
                }
                memcpy(dst_row + w->local_vocab,
                       w->tp_spec_r1_host + (size_t)r * r1_vocab, r1_bytes);
            }
        } else {
            if (hipMemcpy(w->spec_logits_host, w->spec_logits_dev,
                          (size_t)num_tokens * ERGO_VOCAB_SIZE * sizeof(float),
                          hipMemcpyDeviceToHost) != hipSuccess) {
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "spec hipMemcpy logits failed");
                return false;
            }
        }

        /* Exact lossless verification of draft tokens token_ids[1..num_tokens-1]. */
        const float temp = spec->sample ? spec->sample->temperature : 0.0f;
        const float top_p = spec->sample ? spec->sample->top_p : 1.0f;
        const uint32_t top_k = spec->sample ? spec->sample->top_k : 0u;
        uint64_t *rng = spec->sample ? &spec->sample->rng_state : nullptr;

        uint32_t emitted = 0u;
        uint32_t accepted = 0u;
        bool all_ok = true;
        for (uint32_t i = 0u; i + 1u < num_tokens; ++i) {
            const float *row_logits = w->spec_logits_host + (size_t)i * ERGO_VOCAB_SIZE;
            bool acc = false;
            const uint32_t tok = ergo_spec_verify_token(
                row_logits, ERGO_VOCAB_SIZE, token_ids[i + 1u],
                temp, top_p, top_k, rng, &acc);
            spec->out_tokens[emitted++] = tok;
            if (acc) {
                accepted++;
            } else {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            const float *last_logits =
                w->spec_logits_host + (size_t)(num_tokens - 1u) * ERGO_VOCAB_SIZE;
            spec->out_tokens[emitted++] = ergo_spec_sample_bonus(
                last_logits, ERGO_VOCAB_SIZE, temp, top_p, top_k, rng);
        }
        *spec->out_count = emitted;
        *spec->out_accepted = accepted;
        commit_tokens = emitted; /* 1..num_tokens; exact KV positions kept */
    } else if (want_logits) {
        const float *last_h = w->hidden_dev + (size_t)(num_tokens - 1u) * ERGO_HIDDEN_SIZE;
        if (!ergo_rocm_rmsnorm_f32_to_bf16(w->normed_bf16_dev, last_h,
                                           w->final_norm_dev, 1u,
                                           ERGO_HIDDEN_SIZE,
                                           (float)ERGO_RMS_NORM_EPS, w->main_stream) ||
            !k3_rocm_bf16_gemv_f32(w->final_logits_dev, w->lm_head_dev,
                                   w->normed_bf16_dev, w->local_vocab,
                                   ERGO_HIDDEN_SIZE, w->main_stream)) {
            abort_pending_decode_layer(w);
            (void)hipStreamSynchronize(w->main_stream);
            ergo_kv_tx_rollback(w->kv);
            set_error(error, error_size, "final norm / LM head failed");
            return false;
        }
        if (w->tp_enabled) {
            const uint32_t r1_vocab = ERGO_VOCAB_SIZE - w->local_vocab;
            struct timespec wt0, wt1;
            clock_gettime(CLOCK_MONOTONIC, &wt0);
            if (!ergo_tp_recv_all(w->tp_conn.fd0, w->tp_logits_recv_host,
                                  (size_t)r1_vocab * sizeof(float), error, error_size)) {
                ergo_kv_tx_rollback(w->kv);
                return false;
            }
            clock_gettime(CLOCK_MONOTONIC, &wt1);
            w->stats.tp_wire_seconds += elapsed_sec(wt0, wt1);
            if (hipMemcpyAsync(w->final_logits_dev + w->local_vocab,
                               w->tp_logits_recv_host,
                               (size_t)r1_vocab * sizeof(float),
                               hipMemcpyHostToDevice, w->main_stream) != hipSuccess) {
                ergo_kv_tx_rollback(w->kv);
                set_error(error, error_size, "TP copy upper logits failed");
                return false;
            }
        }
        if (!ergo_rocm_argmax_f32(w->argmax_id_dev, w->argmax_val_dev,
                                  w->final_logits_dev, ERGO_VOCAB_SIZE,
                                  w->main_stream)) {
            abort_pending_decode_layer(w);
            (void)hipStreamSynchronize(w->main_stream);
            ergo_kv_tx_rollback(w->kv);
            set_error(error, error_size, "final argmax failed");
            return false;
        }
        w->logits_valid = true;
    }

    if (hipStreamSynchronize(w->main_stream) != hipSuccess) {
        abort_pending_decode_layer(w);
        ergo_kv_tx_rollback(w->kv);
        set_error(error, error_size, "main_stream sync failed");
        return false;
    }
    if (!finalize_pending_decode_layer(w, error, error_size)) {
        ergo_kv_tx_rollback(w->kv);
        return false;
    }

    if (!ergo_kv_tx_commit_partial(w->kv, commit_tokens)) {
        ergo_kv_tx_rollback(w->kv);
        set_error(error, error_size, "KV commit failed");
        return false;
    }
    if (w->tp_enabled) {
        ergo_tp_msg_hdr chdr = { ERGO_TP_CMD_STEP_COMMIT, 0u, w->kv->committed_len, commit_tokens, 0u };
        if (!ergo_tp_send_all(w->tp_conn.fd0, &chdr, sizeof(chdr), error, error_size)) {
            return false;
        }
    }
    w->last_chunk_len = commit_tokens;

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    w->stats.last_step_seconds = elapsed_sec(t_start, t_end);
    if (num_tokens == 1u) {
        w->decode_profile.tokens++;
        w->decode_profile.wall_ms += w->stats.last_step_seconds * 1e3;
        w->decode_profile.lm_head_ms += elapsed_sec(lm_t0, t_end) * 1e3;
    } else if (track_prefill_prof) {
        w->prefill_profile.chunks++;
        w->prefill_profile.tokens += num_tokens;
        w->prefill_profile.wall_ms += w->stats.last_step_seconds * 1e3;
        w->prefill_profile.lm_head_ms += elapsed_sec(lm_t0, t_end) * 1e3;
    }
    w->stats.last_compute_seconds =
        w->stats.last_step_seconds > w->stats.last_io_seconds
            ? (w->stats.last_step_seconds - w->stats.last_io_seconds)
            : 0.0;

    if (result && w->logits_valid) {
        result->next_token = *w->argmax_id_host;
        result->next_logit = *w->argmax_val_host;
        result->has_next_token = true;
    }
    return true;
}

/* ---- Public C API ---- */

extern "C" void ergo_worker_config_init(ergo_worker_config *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    cfg->max_context = 65536u;
    cfg->chunk_tokens = 512u;
    cfg->cache_slots = 55u;
    cfg->io_qd = 2u;
    cfg->cache_policy = ERGO_CACHE_POLICY_GLOBAL_DLFU;
    cfg->cache_half_life = 16.0;
    cfg->prefill_warm_cache = true;
    cfg->min_headroom_gib = 12u;
    cfg->check_headroom = true;
    cfg->verify_bundle_sha256 = true;
    cfg->pre_touch = true;
    cfg->exact_mxfp4_prefill = false;
    cfg->use_blas_prefill = false;
}

extern "C" void ergo_worker_destroy(ergo_worker *w)
{
    if (!w) return;
    if (w->tp_enabled) {
        tp_stop_fill_thread(w);
        if (w->tp_conn.fd0 >= 0) {
            ergo_tp_msg_hdr bye = { ERGO_TP_CMD_SHUTDOWN, 0u, 0u, 0u, 0u };
            char dummy[32];
            (void)ergo_tp_send_all(w->tp_conn.fd0, &bye, sizeof(bye), dummy, sizeof(dummy));
        }
        ergo_tp_conn_close(&w->tp_conn);
        free(w->tp_hidden_send_host);
        if (w->tp_send_bf16_host) (void)hipHostFree(w->tp_send_bf16_host);
        if (w->tp_recv_bf16_host) (void)hipHostFree(w->tp_recv_bf16_host);
        if (w->tp_moe_recv_host) (void)hipHostFree(w->tp_moe_recv_host);
        if (w->tp_moe_tok_ids_host) (void)hipHostFree(w->tp_moe_tok_ids_host);
        if (w->tp_moe_rank_ids_host) (void)hipHostFree(w->tp_moe_rank_ids_host);
        free(w->tp_logits_recv_host); (void)hipFree(w->tp_logits_recv_dev);
        for (uint32_t i = 0u; i < kTpFillRingSlots; ++i) {
            if (w->tp_fill_ring_bufs[i]) {
                (void)hipHostUnregister(w->tp_fill_ring_bufs[i]);
                free(w->tp_fill_ring_bufs[i]);
            }
            if (w->tp_fill_events[i]) (void)hipEventDestroy(w->tp_fill_events[i]);
        }
    }
    if (w->route_trace_fp) {
        fclose(w->route_trace_fp);
        w->route_trace_fp = nullptr;
    }
    free(w->sample_logits_host);
    free(w->sample_pairs_host);
    (void)hipFree(w->spec_logits_dev);
    free(w->spec_logits_host);
    free(w->tp_spec_r1_host);
    if (w->main_stream) (void)hipStreamSynchronize(w->main_stream);
    if (w->expert_stream) (void)hipStreamSynchronize(w->expert_stream);
    if (w->demote_stream) (void)hipStreamSynchronize(w->demote_stream);

    if (w->owns_mzg2 && w->mzg2_store) {
        ergo_mzg2_store_destroy(w->mzg2_store);
    }
    k3_io_uring_destroy(w->raw_ring);
    ergo_rlens_destroy(w);
    k3_striped_io_destroy(w->mzg2_ring);
    ergo_expert_cache_destroy(w->expert_cache);
    ergo_kv_destroy(w->kv);
    k3_rocm_blas_context_destroy(w->blas_ctx);

    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        free_layer_weights(&w->layers[l]);
        if (w->kv_k_host[l]) (void)hipHostFree(w->kv_k_host[l]);
        if (w->kv_v_host[l]) (void)hipHostFree(w->kv_v_host[l]);
    }
    for (uint32_t m = 0u; m < ERGO_MOE_LAYER_COUNT; m++) {
        (void)hipFree(w->cache_layer_dev[m]);
    }
    for (uint32_t s = 0u; s < kStagingSlots; s++) {
        if (w->staging_host[s]) (void)hipHostFree(w->staging_host[s]);
        if (w->slot_done_events[s]) (void)hipEventDestroy(w->slot_done_events[s]);
        if (w->demote_done_events[s]) (void)hipEventDestroy(w->demote_done_events[s]);
    }
    for (uint32_t s = 0u; s < kMzg2TempSlots; s++) {
        (void)hipFree(w->mzg2_temp_dev[s]);
    }
    if (w->mzg2_errors_host) (void)hipHostFree(w->mzg2_errors_host);
    if (w->route_ready_event) (void)hipEventDestroy(w->route_ready_event);
    if (w->expert_done_event) (void)hipEventDestroy(w->expert_done_event);
    if (w->main_stream) (void)hipStreamDestroy(w->main_stream);
    if (w->expert_stream) (void)hipStreamDestroy(w->expert_stream);
    if (w->demote_stream) (void)hipStreamDestroy(w->demote_stream);

    if (w->tok_embeddings_host) {
#ifdef __linux__
        (void)munlock(w->tok_embeddings_host,
                      (size_t)ERGO_VOCAB_SIZE * ERGO_HIDDEN_SIZE * sizeof(float));
#endif
        free(w->tok_embeddings_host);
    }
    (void)hipFree(w->final_norm_dev);
    (void)hipFree(w->lm_head_dev);

    if (w->hidden_host) (void)hipHostFree(w->hidden_host);
    (void)hipFree(w->normed_bf16_dev);
    (void)hipFree(w->qkv_dev);
    (void)hipFree(w->q_dev);
    (void)hipFree(w->k_chunk_dev);
    (void)hipFree(w->v_chunk_dev);
    (void)hipFree(w->attn_out_dev);
    (void)hipFree(w->branch_out_dev);
    (void)hipFree(w->attn_scores_dev);
    if (w->rope_cos_host) (void)hipHostFree(w->rope_cos_host);
    if (w->rope_sin_host) (void)hipHostFree(w->rope_sin_host);
    (void)hipFree(w->dense_inter_dev);
    (void)hipFree(w->shared_inter_dev);
    (void)hipFree(w->shared_out_dev);
    (void)hipFree(w->router_logits_dev);
    if (w->route_ids_host) (void)hipHostFree(w->route_ids_host);
    if (w->route_weights_host) (void)hipHostFree(w->route_weights_host);
    (void)hipFree(w->expert_slots_dev);
    (void)hipFree(w->decode_inter_dev);
    if (w->prefill_tok_ids_host) (void)hipHostFree(w->prefill_tok_ids_host);
    if (w->prefill_rank_ids_host) (void)hipHostFree(w->prefill_rank_ids_host);
    (void)hipFree(w->prefill_gather_dev);
    (void)hipFree(w->prefill_inter_dev);
    (void)hipFree(w->prefill_out_dev);
    (void)hipFree(w->final_logits_dev);
    if (w->argmax_id_host) (void)hipHostFree(w->argmax_id_host);
    if (w->argmax_val_host) (void)hipHostFree(w->argmax_val_host);

    if (w->st_opened) k3_st_model_close(&w->st_model);
    if (w->manifest_loaded) ergo_manifest_free(&w->manifest);
    free(w);
}

extern "C" bool ergo_worker_create(ergo_worker             **out,
                                   const ergo_worker_config *cfg_in,
                                   char                     *error,
                                   size_t                    error_size)
{
    if (out) *out = nullptr;
    if (error && error_size) error[0] = '\0';
    if (!out || !cfg_in || !cfg_in->model_root) {
        set_error(error, error_size, "invalid ergo_worker_create arguments");
        return false;
    }

    ergo_worker *w = (ergo_worker *)calloc(1u, sizeof *w);
    if (!w) {
        set_error(error, error_size, "OOM allocating ergo_worker");
        return false;
    }
    ergo_tp_conn_init(&w->tp_conn);
    w->cfg = *cfg_in;
    if (w->cfg.max_context == 0u) w->cfg.max_context = 65536u;
    if (w->cfg.chunk_tokens == 0u) w->cfg.chunk_tokens = 512u;
    if (w->cfg.io_qd == 0u) w->cfg.io_qd = 2u;
    if (w->cfg.io_qd > kStagingSlots) w->cfg.io_qd = kStagingSlots;
    w->tp_enabled = (w->cfg.tp_peer0 != nullptr && w->cfg.tp_peer0[0] != '\0');
    w->q_heads = w->tp_enabled ? (ERGO_ATTENTION_HEADS / 2u) : ERGO_ATTENTION_HEADS;
    w->kv_heads = w->tp_enabled ? (ERGO_KV_HEADS / 2u) : ERGO_KV_HEADS;
    w->qkv_width = (w->q_heads + 2u * w->kv_heads) * ERGO_HEAD_DIM;
    w->q_stride = w->q_heads * ERGO_HEAD_DIM;
    w->kv_stride = w->kv_heads * ERGO_HEAD_DIM;
    w->dense_inter = w->tp_enabled ? (ERGO_DENSE_INTERMEDIATE_SIZE / 2u) : ERGO_DENSE_INTERMEDIATE_SIZE;
    w->shared_inter = w->tp_enabled ? (ERGO_SHARED_INTERMEDIATE_SIZE / 2u) : ERGO_SHARED_INTERMEDIATE_SIZE;
    w->local_vocab = w->tp_enabled ? (ERGO_VOCAB_SIZE / 2u) : ERGO_VOCAB_SIZE;
    ergo_rope_inv_freq(w->rope_inv_freq);

    /* 1. Validate config.json (if present or explicitly supplied). */
    if (w->cfg.config_path) {
        FILE *cf = fopen(w->cfg.config_path, "rb");
        if (!cf) {
            set_error(error, error_size, "open config %s: %s",
                      w->cfg.config_path, strerror(errno));
            ergo_worker_destroy(w);
            return false;
        }
        fseek(cf, 0, SEEK_END);
        long sz = ftell(cf);
        fseek(cf, 0, SEEK_SET);
        char *buf = (sz > 0) ? (char *)malloc((size_t)sz + 1u) : nullptr;
        if (!buf || fread(buf, 1u, (size_t)sz, cf) != (size_t)sz) {
            free(buf);
            fclose(cf);
            set_error(error, error_size, "read config %s failed", w->cfg.config_path);
            ergo_worker_destroy(w);
            return false;
        }
        fclose(cf);
        buf[sz] = '\0';
        const bool ok_cfg = ergo_config_validate(buf, (size_t)sz, error, error_size);
        free(buf);
        if (!ok_cfg) {
            ergo_worker_destroy(w);
            return false;
        }
    } else if (w->cfg.partial_shards == 0u) {
        if (!ergo_config_validate_file(w->cfg.model_root, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
    }

    /* 2. Detect standalone MZG2 bundle OR open SafeTensors shard tree. */
    bool is_bundle = false;
    if (w->cfg.partial_shards == 0u && !w->cfg.index_path) {
        if (!ergo_bundle_detect(w->cfg.model_root, &is_bundle, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
    }

    if (is_bundle) {
        ergo_bundle bundle;
        if (!ergo_bundle_load(&bundle, w->cfg.model_root, error, error_size) ||
            !ergo_bundle_open_static(&bundle, w->cfg.verify_bundle_sha256,
                                     &w->st_model, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        w->st_opened = true;
        w->using_bundle = true;
        w->active_layers = ERGO_LAYER_COUNT;
        const bool req_complete = (w->cfg.max_layers == 0u);
        if (!ergo_mzg2_store_open_path(&w->mzg2_store, bundle.mzg2_path,
                                       bundle.source_manifest_sha256,
                                       req_complete, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        w->owns_mzg2 = true;
        if (ergo_mzg2_store_max_block_bytes(w->mzg2_store) > kStagingSlotBytes) {
            set_error(error, error_size, "bundle MZG2 max block exceeds 36 MiB staging slot");
            ergo_worker_destroy(w);
            return false;
        }
    } else {
        const bool m_ok = w->cfg.index_path
                              ? ergo_manifest_load_file(&w->manifest, w->cfg.index_path,
                                                        error, error_size)
                              : ergo_manifest_load(&w->manifest, w->cfg.model_root,
                                                   error, error_size);
        if (!m_ok) {
            ergo_worker_destroy(w);
            return false;
        }
        w->manifest_loaded = true;

        if (w->cfg.partial_shards > 0u) {
            if (!ergo_manifest_open_shard_prefix(&w->manifest, w->cfg.model_root,
                                                 w->cfg.partial_shards, &w->st_model,
                                                 error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
            w->st_opened = true;
            if (!ergo_manifest_reconcile_partial(&w->manifest, &w->st_model,
                                                 w->cfg.partial_shards, error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
            ergo_architecture_report rep;
            if (!ergo_architecture_validate_partial(&w->st_model, &rep, error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
            w->active_layers = (uint32_t)(rep.dense_layers + rep.moe_layers);
        } else {
            if (!ergo_manifest_open_model(&w->manifest, w->cfg.model_root, &w->st_model,
                                          error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
            w->st_opened = true;
            if (!ergo_manifest_reconcile(&w->manifest, &w->st_model, error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
            ergo_architecture_report rep;
            if (!ergo_architecture_validate(&w->st_model, &rep, error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
            w->active_layers = ERGO_LAYER_COUNT;
        }
    }
    if (w->cfg.max_layers > 0u && w->cfg.max_layers < w->active_layers) {
        w->active_layers = w->cfg.max_layers;
    }
    if (w->active_layers == 0u) {
        set_error(error, error_size, "no complete Ergo layers available in opened shards");
        ergo_worker_destroy(w);
        return false;
    }
    w->moe_layers = (w->active_layers > 1u) ? (w->active_layers - 1u) : 0u;

    /* 2a. Connect to Rank 1 follower & validate strict handshake early (fail-fast). */
    if (w->tp_enabled) {
        char cfg_file[1024];
        if (w->cfg.config_path && w->cfg.config_path[0] != '\0') {
            snprintf(cfg_file, sizeof cfg_file, "%s", w->cfg.config_path);
        } else {
            snprintf(cfg_file, sizeof cfg_file, "%s/config.json", w->cfg.model_root);
        }
        uint8_t model_sha256[32];
        if (!k3_sha256_file_digest(cfg_file, model_sha256, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        char h0[64], h1[64];
        uint16_t p0 = 0u, p1 = 0u;
        if (!ergo_tp_parse_endpoint(w->cfg.tp_peer0, ERGO_TP_DEFAULT_PORT0, h0, sizeof h0, &p0)) {
            set_error(error, error_size, "invalid tp_peer0 '%s'", w->cfg.tp_peer0);
            ergo_worker_destroy(w);
            return false;
        }
        const bool has_p1 = (w->cfg.tp_peer1 != nullptr && w->cfg.tp_peer1[0] != '\0');
        if (has_p1 &&
            !ergo_tp_parse_endpoint(w->cfg.tp_peer1, ERGO_TP_DEFAULT_PORT1, h1, sizeof h1, &p1)) {
            set_error(error, error_size, "invalid tp_peer1 '%s'", w->cfg.tp_peer1);
            ergo_worker_destroy(w);
            return false;
        }
        if (!ergo_tp_connect(&w->tp_conn, h0, p0, has_p1 ? h1 : NULL, has_p1 ? p1 : 0u,
                             15000u, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        ergo_tp_handshake local_hs;
        memset(&local_hs, 0, sizeof local_hs);
        local_hs.magic = ERGO_TP_MAGIC;
        local_hs.version = ERGO_TP_VERSION;
        local_hs.role = 0u;
        local_hs.active_layers = w->active_layers;
        local_hs.chunk_tokens = w->cfg.chunk_tokens;
        local_hs.max_context = w->cfg.max_context;
        local_hs.q_heads_r0 = w->q_heads; local_hs.q_heads_r1 = w->q_heads;
        local_hs.kv_heads_r0 = w->kv_heads; local_hs.kv_heads_r1 = w->kv_heads;
        local_hs.shared_inter_r0 = w->shared_inter; local_hs.shared_inter_r1 = w->shared_inter;
        local_hs.dense_inter_r0 = w->dense_inter; local_hs.dense_inter_r1 = w->dense_inter;
        local_hs.vocab_r0 = w->local_vocab; local_hs.vocab_r1 = ERGO_VOCAB_SIZE - w->local_vocab;
        local_hs.static_q8 = w->cfg.static_q8 ? 1u : 0u;
        local_hs.wire_bf16 = 1u;
        local_hs.r1_total_slots = 0u;
        local_hs.has_link1 = (w->tp_conn.fd1 >= 0) ? 1u : 0u;
        memcpy(local_hs.model_sha256, model_sha256, 32u);

        ergo_tp_handshake peer_hs;
        if (!ergo_tp_do_handshake(&w->tp_conn, &local_hs, &peer_hs, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        w->tp_r1_total_slots = (w->tp_conn.fd1 >= 0) ? peer_hs.r1_total_slots : 0u;
        w->tp_r1_mzg2_drives = peer_hs.r1_has_mzg2;
        w->tp_r1_has_mzg2 = (peer_hs.r1_has_mzg2 != 0u);
    }

    /* 2b. Startup memory headroom guard (zero-swap contract). */
    {
        const uint64_t emb_b = (uint64_t)ERGO_VOCAB_SIZE * ERGO_HIDDEN_SIZE * sizeof(float);
        const uint64_t head_b = w->cfg.skip_lm_head
                                    ? 0u
                                    : (uint64_t)w->local_vocab * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
        const uint64_t tp_div = w->tp_enabled ? 2u : 1u;
        const uint64_t l0_b = (w->cfg.static_q8 ? UINT64_C(709394432) /* ~0.66 GiB */
                                                : UINT64_C(1376256000)) / tp_div;
        const uint64_t moe_static_b = (uint64_t)w->moe_layers *
            ((w->cfg.static_q8 ? UINT64_C(309592064)
                               : UINT64_C(583270400)) / tp_div +
             (w->tp_enabled ? UINT64_C(12582912) : 0u)); /* replicated router+norms */
        const uint64_t kv_tok_b = (uint64_t)w->kv_stride * 2u * sizeof(uint16_t);
        const uint64_t kv_swa_b = UINT64_C(48) * ERGO_LOCAL_WINDOW * kv_tok_b;
        const uint64_t kv_glb_b = UINT64_C(16) * w->cfg.max_context * kv_tok_b;
        const uint64_t cache_b = (uint64_t)w->moe_layers * w->cfg.cache_slots * ERGO_EXPERT_TOTAL_BYTES;
        const uint64_t overhead_b = UINT64_C(1280) * 1024u * 1024u; /* staging + scratch + ROCm */
        w->estimated_footprint_bytes =
            emb_b + head_b + l0_b + moe_static_b + kv_swa_b + kv_glb_b + cache_b + overhead_b;
        if (w->cfg.check_headroom) {
            uint64_t mem_avail = 0u;
            if (read_proc_kb("/proc/meminfo", "MemAvailable:", &mem_avail)) {
                const uint64_t reserve = (uint64_t)w->cfg.min_headroom_gib *
                                         UINT64_C(1024) * 1024u * 1024u;
                if (mem_avail < w->estimated_footprint_bytes + reserve) {
                    set_error(error, error_size,
                              "insufficient memory headroom: MemAvailable=%.2f GiB < "
                              "estimated=%.2f GiB + reserve=%u GiB "
                              "(reduce --cache-slots or --context)",
                              (double)mem_avail / (1024.0 * 1024.0 * 1024.0),
                              (double)w->estimated_footprint_bytes / (1024.0 * 1024.0 * 1024.0),
                              w->cfg.min_headroom_gib);
                    ergo_worker_destroy(w);
                    return false;
                }
            }
        }
    }

    /* 3. Open optional explicit MZG2 store (when not already opened via bundle). */
    if (!w->mzg2_store && w->cfg.mzg2_store_path && w->cfg.mzg2_store_path[0] != '\0') {
        const bool req_complete = (w->cfg.partial_shards == 0u && w->cfg.max_layers == 0u);
        if (!ergo_mzg2_store_open_path(&w->mzg2_store, w->cfg.mzg2_store_path,
                                       w->cfg.mzg2_manifest_sha256,
                                       req_complete, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        w->owns_mzg2 = true;
        if (ergo_mzg2_store_max_block_bytes(w->mzg2_store) > kStagingSlotBytes) {
            set_error(error, error_size, "MZG2 max block bytes exceeds 36 MiB staging slot");
            ergo_worker_destroy(w);
            return false;
        }
    }

    /* 4. Create HIP streams, events, optional rocBLAS. */
    if (hipStreamCreate(&w->main_stream) != hipSuccess ||
        hipStreamCreate(&w->expert_stream) != hipSuccess ||
        hipStreamCreate(&w->demote_stream) != hipSuccess ||
        hipEventCreateWithFlags(&w->route_ready_event, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&w->expert_done_event, hipEventDisableTiming) != hipSuccess) {
        set_error(error, error_size, "HIP stream/event creation failed");
        ergo_worker_destroy(w);
        return false;
    }
    for (uint32_t s = 0u; s < kStagingSlots; s++) {
        if (hipEventCreateWithFlags(&w->slot_done_events[s], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&w->demote_done_events[s], hipEventDisableTiming) != hipSuccess) {
            set_error(error, error_size, "HIP slot event creation failed");
            ergo_worker_destroy(w);
            return false;
        }
    }
    if (w->cfg.use_blas_prefill) {
        if (!k3_rocm_blas_context_create(&w->blas_ctx)) {
            set_error(error, error_size, "rocBLAS context creation failed");
            ergo_worker_destroy(w);
            return false;
        }
    }

    /* 5. Load global GPU static tensors (norm + optional output).
     *    Host tok_embeddings (8 GiB) is loaded in step 8b AFTER large GPU
     *    allocations and mlock()'d so Linux kswapd never swaps cold embeddings. */
    if (k3_st_find(&w->st_model, "norm.weight")) {
        if (!upload_tensor(&w->st_model, "norm.weight", (void **)&w->final_norm_dev,
                           (size_t)ERGO_HIDDEN_SIZE * sizeof(float), error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
    }
    if (!w->cfg.skip_lm_head && k3_st_find(&w->st_model, "output.weight")) {
        if (!w->tp_enabled) {
            if (!upload_tensor(&w->st_model, "output.weight", (void **)&w->lm_head_dev,
                               (size_t)ERGO_VOCAB_SIZE * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                               error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
        } else {
            const k3_st_tensor *t = k3_st_find(&w->st_model, "output.weight");
            const size_t full_b = (size_t)ERGO_VOCAB_SIZE * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
            const size_t half_b = (size_t)w->local_vocab * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
            if (!t || t->byte_length != full_b) {
                set_error(error, error_size, "missing/wrong-sized output.weight");
                ergo_worker_destroy(w);
                return false;
            }
            k3_st_read rd;
            if (!k3_st_read_span(&w->st_model, t->shard, t->physical_offset, half_b,
                                 kPageAlign, &rd, error, error_size)) {
                ergo_worker_destroy(w);
                return false;
            }
            hipError_t st = hipMalloc(&w->lm_head_dev, half_b);
            if (st == hipSuccess) st = hipMemcpy(w->lm_head_dev, rd.data, half_b, hipMemcpyHostToDevice);
            k3_st_read_release(&rd);
            if (st != hipSuccess) {
                set_error(error, error_size, "GPU upload output.weight R0 slice: %s", hipGetErrorString(st));
                ergo_worker_destroy(w);
                return false;
            }
        }
    }

    /* 6. Load static weights for active_layers (with optional GPU Q8_128 quant). */
    uint16_t *q8_tmp_dev = nullptr;
    if (w->cfg.static_q8) {
        const size_t max_static =
            (size_t)ERGO_DENSE_INTERMEDIATE_SIZE * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
        if (hipMalloc(&q8_tmp_dev, max_static) != hipSuccess) {
            set_error(error, error_size, "hipMalloc Q8 staging buffer failed");
            ergo_worker_destroy(w);
            return false;
        }
    }
    for (uint32_t l = 0u; l < w->active_layers; l++) {
        if (!load_layer_weights(w, l, q8_tmp_dev, error, error_size)) {
            (void)hipFree(q8_tmp_dev);
            ergo_worker_destroy(w);
            return false;
        }
#ifdef __linux__
        if ((l & 7u) == 7u) {
            for (uint32_t s = 0u; s < w->st_model.shard_count; s++) {
                if (w->st_model.shards[s].fd >= 0) {
                    (void)posix_fadvise(w->st_model.shards[s].fd, 0, 0, POSIX_FADV_DONTNEED);
                }
            }
        }
#endif
    }
    (void)hipFree(q8_tmp_dev);
#ifdef __linux__
    /* Evict static safetensors from Linux page cache before allocating KV and
     * the routed expert cache so unified memory stays strictly swap-free. */
    for (uint32_t s = 0u; s < w->st_model.shard_count; s++) {
        if (w->st_model.shards[s].fd >= 0) {
            (void)posix_fadvise(w->st_model.shards[s].fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
#endif

    /* 7. Allocate zero-copy HIP-mapped hybrid KV cache and wrap in ergo_kv_cache. */
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; l++) {
        const uint64_t cap = ergo_layer_is_global(l) ? w->cfg.max_context
                                                     : (uint64_t)ERGO_LOCAL_WINDOW;
        const size_t bytes = (size_t)cap * w->kv_stride * sizeof(uint16_t);
        if (hipHostMalloc(&w->kv_k_host[l], bytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer((void **)&w->kv_k_dev[l], w->kv_k_host[l], 0) != hipSuccess ||
            hipHostMalloc(&w->kv_v_host[l], bytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer((void **)&w->kv_v_dev[l], w->kv_v_host[l], 0) != hipSuccess) {
            set_error(error, error_size, "KV hipHostMalloc failed layer %u", l);
            ergo_worker_destroy(w);
            return false;
        }
        if (w->cfg.pre_touch) {
            memset(w->kv_k_host[l], 0, bytes);
            memset(w->kv_v_host[l], 0, bytes);
        }
    }
    if (!ergo_kv_create_external_strided(&w->kv, w->cfg.max_context, w->kv_stride,
                                         w->kv_k_host, w->kv_v_host, error, error_size)) {
        ergo_worker_destroy(w);
        return false;
    }

    /* 8. Allocate routed expert cache pool (per-MoE-layer hipMalloc). */
    w->cache_slots = w->cfg.cache_slots;
    w->tp_local_slots = (uint32_t)w->moe_layers * (uint32_t)w->cache_slots;
    if (w->moe_layers > 0u && (w->cache_slots > 0u || (w->tp_enabled && w->tp_r1_total_slots > 0u))) {
        const double hl = (w->cfg.cache_half_life > 0.0) ? w->cfg.cache_half_life : 16.0;
        if (!ergo_expert_cache_create_tiered(&w->expert_cache, (uint16_t)w->moe_layers,
                                             ERGO_ROUTED_EXPERTS_PER_LAYER,
                                             w->cache_slots,
                                             w->tp_enabled ? w->tp_r1_total_slots : 0u,
                                             w->cfg.cache_policy, hl,
                                             true, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        const size_t layer_cache_bytes = (size_t)w->cache_slots * ERGO_EXPERT_TOTAL_BYTES;
        if (layer_cache_bytes > 0u) {
            for (uint32_t m = 0u; m < w->moe_layers; m++) {
                hipError_t st = hipMalloc(&w->cache_layer_dev[m], layer_cache_bytes);
                if (st != hipSuccess) {
                    set_error(error, error_size,
                              "expert cache hipMalloc layer %u (%zu B): %s",
                              m + 1u, layer_cache_bytes, hipGetErrorString(st));
                    ergo_worker_destroy(w);
                    return false;
                }
                if (w->cfg.pre_touch) {
                    if (hipMemset(w->cache_layer_dev[m], 0, layer_cache_bytes) != hipSuccess) {
                        set_error(error, error_size, "expert cache pre-touch failed layer %u", m + 1u);
                        ergo_worker_destroy(w);
                        return false;
                    }
                }
            }
        }
    }

    /* 8b. Load 8 GiB host tok_embeddings AFTER large GPU allocations and best-effort
     *     mlock() it so Linux kswapd never pushes cold embedding pages to swap. */
    {
        const size_t emb_bytes = (size_t)ERGO_VOCAB_SIZE * ERGO_HIDDEN_SIZE * sizeof(float);
        const k3_st_tensor *t = k3_st_find(&w->st_model, "tok_embeddings.weight");
        if (!t || t->byte_length != emb_bytes) {
            set_error(error, error_size, "missing tok_embeddings.weight");
            ergo_worker_destroy(w);
            return false;
        }
        k3_st_read rd;
        if (!read_tensor_helper(&w->st_model, t, &rd, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
        w->tok_embeddings_host = (float *)malloc(emb_bytes);
        if (!w->tok_embeddings_host) {
            k3_st_read_release(&rd);
            set_error(error, error_size, "OOM allocating 8 GiB host tok_embeddings");
            ergo_worker_destroy(w);
            return false;
        }
        memcpy(w->tok_embeddings_host, rd.data, emb_bytes);
        k3_st_read_release(&rd);
#ifdef __linux__
        (void)mlock(w->tok_embeddings_host, emb_bytes);
        if (w->st_model.shards[t->shard].fd >= 0) {
            (void)posix_fadvise(w->st_model.shards[t->shard].fd, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
    }

    /* 9. Allocate HIP-mapped 36 MiB staging buffers and create raw + striped mzg2 io_uring rings. */
    struct iovec mzg2_iov[kStagingSlots];
    struct iovec raw_iov[kStagingSlots * 4u];
    for (uint32_t s = 0u; s < kStagingSlots; s++) {
        if (hipHostMalloc(&w->staging_host[s], kStagingSlotBytes,
                          hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&w->staging_dev[s], w->staging_host[s], 0) != hipSuccess ||
            ((uintptr_t)w->staging_host[s] % kPageAlign) != 0u) {
            set_error(error, error_size, "staging buffer %u allocation failed", s);
            ergo_worker_destroy(w);
            return false;
        }
        mzg2_iov[s].iov_base = w->staging_host[s];
        mzg2_iov[s].iov_len = kStagingSlotBytes;
        for (uint32_t sub = 0u; sub < 4u; sub++) {
            raw_iov[s * 4u + sub].iov_base = (uint8_t *)w->staging_host[s] + kRawSubOff[sub];
            raw_iov[s * 4u + sub].iov_len = kRawSubCap[sub];
        }
    }
    if (w->mzg2_store && w->cfg.mzg2_mirror_path && w->cfg.mzg2_mirror_path[0] != '\0') {
        const uint32_t split_pct = w->cfg.mzg2_split_pct ? w->cfg.mzg2_split_pct : 62u;
        if (!ergo_mzg2_store_attach_mirror(w->mzg2_store, w->cfg.mzg2_mirror_path,
                                           split_pct, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
    }

    if (!k3_io_uring_create(&w->raw_ring, raw_iov, kStagingSlots * 4u, error, error_size) ||
        !k3_striped_io_create(&w->mzg2_ring, mzg2_iov, kStagingSlots,
                              ergo_mzg2_store_has_mirror(w->mzg2_store),
                              error, error_size)) {
        ergo_worker_destroy(w);
        return false;
    }

    if (hipHostMalloc(&w->mzg2_errors_host, kStagingSlots * sizeof(uint32_t),
                      hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&w->mzg2_errors_dev, w->mzg2_errors_host, 0) != hipSuccess) {
        set_error(error, error_size, "MZG2 error buffer allocation failed");
        ergo_worker_destroy(w);
        return false;
    }
    memset(w->mzg2_errors_host, 0, kStagingSlots * sizeof(uint32_t));
    for (uint32_t s = 0u; s < kMzg2TempSlots; s++) {
        if (hipMalloc(&w->mzg2_temp_dev[s], ERGO_EXPERT_TOTAL_BYTES) != hipSuccess) {
            set_error(error, error_size, "MZG2 temp decode buffer %u failed", s);
            ergo_worker_destroy(w);
            return false;
        }
    }

    /* 10. Allocate compute scratch sized for chunk_tokens. */
    const uint32_t C = w->cfg.chunk_tokens;
    const uint64_t min_scores_for_swa = (uint64_t)C * w->q_heads * ERGO_LOCAL_WINDOW;
    const uint64_t min_scores_for_glb = (uint64_t)w->q_heads * w->cfg.max_context;
    w->attn_scores_floats =
        (min_scores_for_swa > min_scores_for_glb) ? min_scores_for_swa : min_scores_for_glb;
    if (w->attn_scores_floats < 8388608u) { /* >= 32 MiB floor */
        w->attn_scores_floats = 8388608u;
    }

    bool ok = true;
    ok = ok && hipHostMalloc(&w->hidden_host, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(float),
                             hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->hidden_dev, w->hidden_host, 0) == hipSuccess;
    ok = ok && hipMalloc(&w->normed_bf16_dev, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->qkv_dev, (size_t)C * w->qkv_width * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->q_dev, (size_t)C * w->q_stride * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->k_chunk_dev, (size_t)C * w->kv_stride * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->v_chunk_dev, (size_t)C * w->kv_stride * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->attn_out_dev, (size_t)C * w->q_stride * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->branch_out_dev, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->attn_scores_dev, (size_t)w->attn_scores_floats * sizeof(float)) == hipSuccess;

    ok = ok && hipHostMalloc(&w->rope_cos_host, (size_t)C * (ERGO_HEAD_DIM / 2u) * sizeof(float),
                             hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->rope_cos_dev, w->rope_cos_host, 0) == hipSuccess;
    ok = ok && hipHostMalloc(&w->rope_sin_host, (size_t)C * (ERGO_HEAD_DIM / 2u) * sizeof(float),
                             hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->rope_sin_dev, w->rope_sin_host, 0) == hipSuccess;

    ok = ok && hipMalloc(&w->dense_inter_dev, (size_t)C * w->dense_inter * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->shared_inter_dev, (size_t)C * w->shared_inter * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->shared_out_dev, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;

    ok = ok && hipMalloc(&w->router_logits_dev,
                         (size_t)C * ERGO_ROUTED_EXPERTS_PER_LAYER * sizeof(float)) == hipSuccess;
    ok = ok && hipHostMalloc(&w->route_ids_host, (size_t)C * ERGO_EXPERTS_PER_TOKEN * sizeof(uint32_t),
                             hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->route_ids_dev, w->route_ids_host, 0) == hipSuccess;
    ok = ok && hipHostMalloc(&w->route_weights_host, (size_t)C * ERGO_EXPERTS_PER_TOKEN * sizeof(float),
                             hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->route_weights_dev, w->route_weights_host, 0) == hipSuccess;

    ok = ok && hipMalloc(&w->expert_slots_dev,
                         (size_t)C * ERGO_EXPERTS_PER_TOKEN * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->decode_inter_dev,
                         (size_t)ERGO_EXPERTS_PER_TOKEN * ERGO_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)) == hipSuccess;

    ok = ok && hipHostMalloc(&w->prefill_tok_ids_host,
                             (size_t)C * ERGO_EXPERTS_PER_TOKEN * sizeof(uint32_t),
                             hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->prefill_tok_ids_dev,
                                       w->prefill_tok_ids_host, 0) == hipSuccess;
    ok = ok && hipHostMalloc(&w->prefill_rank_ids_host,
                             (size_t)C * ERGO_EXPERTS_PER_TOKEN * sizeof(uint32_t),
                             hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->prefill_rank_ids_dev,
                                       w->prefill_rank_ids_host, 0) == hipSuccess;
    ok = ok && hipMalloc(&w->prefill_gather_dev,
                         (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->prefill_inter_dev,
                         (size_t)C * ERGO_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)) == hipSuccess;
    ok = ok && hipMalloc(&w->prefill_out_dev,
                         (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;

    ok = ok && hipMalloc(&w->final_logits_dev, (size_t)ERGO_VOCAB_SIZE * sizeof(float)) == hipSuccess;
    ok = ok && hipHostMalloc(&w->argmax_id_host, sizeof(uint32_t), hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->argmax_id_dev, w->argmax_id_host, 0) == hipSuccess;
    ok = ok && hipHostMalloc(&w->argmax_val_host, sizeof(float), hipHostMallocMapped) == hipSuccess;
    ok = ok && hipHostGetDevicePointer((void **)&w->argmax_val_dev, w->argmax_val_host, 0) == hipSuccess;

    if (w->tp_enabled) {
        const uint32_t r1_vocab = ERGO_VOCAB_SIZE - w->local_vocab;
        /* Zero-copy HIP-mapped unified RAM for small activations on gfx1151 APU. */
        w->tp_hidden_send_host = (float *)malloc((size_t)C * ERGO_HIDDEN_SIZE * sizeof(float));
        w->tp_logits_recv_host = (float *)malloc((size_t)r1_vocab * sizeof(float));
        ok = ok && w->tp_hidden_send_host && w->tp_logits_recv_host;
        ok = ok && hipHostMalloc(&w->tp_send_bf16_host, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                                 hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&w->tp_send_bf16_dev, w->tp_send_bf16_host, 0) == hipSuccess;
        ok = ok && hipHostMalloc(&w->tp_recv_bf16_host, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                                 hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&w->tp_recv_bf16_dev, w->tp_recv_bf16_host, 0) == hipSuccess;
        ok = ok && hipHostMalloc(&w->tp_moe_recv_host,
                                 (size_t)C * ERGO_EXPERTS_PER_TOKEN * ERGO_HIDDEN_SIZE * sizeof(uint16_t),
                                 hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&w->tp_moe_recv_dev, w->tp_moe_recv_host, 0) == hipSuccess;
        ok = ok && hipHostMalloc(&w->tp_moe_tok_ids_host, (size_t)C * ERGO_EXPERTS_PER_TOKEN * sizeof(uint32_t),
                                 hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&w->tp_moe_tok_ids_dev, w->tp_moe_tok_ids_host, 0) == hipSuccess;
        ok = ok && hipHostMalloc(&w->tp_moe_rank_ids_host, (size_t)C * ERGO_EXPERTS_PER_TOKEN * sizeof(uint32_t),
                                 hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&w->tp_moe_rank_ids_dev, w->tp_moe_rank_ids_host, 0) == hipSuccess;
        if (ok && w->tp_conn.fd1 >= 0 && w->tp_r1_total_slots > 0u) {
            for (uint32_t i = 0u; i < kTpFillRingSlots; ++i) {
                w->tp_fill_ring_bufs[i] = (uint8_t *)malloc(kStagingSlotBytes);
                if (!w->tp_fill_ring_bufs[i] ||
                    hipEventCreateWithFlags(&w->tp_fill_events[i], hipEventDisableTiming) != hipSuccess) {
                    ok = false;
                } else {
                    /* Pin WB-cached host pages so 34 MiB D2H victim copy is 100% async! */
                    (void)hipHostRegister(w->tp_fill_ring_bufs[i], kStagingSlotBytes,
                                          hipHostRegisterDefault);
                }
            }
            if (ok) {
                pthread_mutex_init(&w->tp_fill_mu, NULL);
                pthread_cond_init(&w->tp_fill_cv, NULL);
                if (pthread_create(&w->tp_fill_thread, NULL, tp_fill_thread_main, w) == 0) {
                    w->tp_fill_running = true;
                } else {
                    pthread_cond_destroy(&w->tp_fill_cv);
                    pthread_mutex_destroy(&w->tp_fill_mu);
                    ok = false;
                }
            }
        }
    }

    if (!ok) {
        set_error(error, error_size, "GPU compute scratch allocation failed");
        ergo_worker_destroy(w);
        return false;
    }

    if (w->cfg.route_trace_path && w->cfg.route_trace_path[0] != '\0') {
        if (!ergo_worker_open_route_trace(w, w->cfg.route_trace_path, error, error_size)) {
            ergo_worker_destroy(w);
            return false;
        }
    }

    *out = w;
    return true;
}

extern "C" bool ergo_worker_attach_mzg2(ergo_worker     *w,
                                        ergo_mzg2_store *store,
                                        bool             take_ownership,
                                        char            *error,
                                        size_t           error_size)
{
    if (!w) {
        set_error(error, error_size, "NULL worker");
        return false;
    }
    if (store && ergo_mzg2_store_max_block_bytes(store) > kStagingSlotBytes) {
        set_error(error, error_size, "MZG2 max block exceeds 36 MiB staging slot");
        return false;
    }
    if (w->owns_mzg2 && w->mzg2_store) {
        ergo_mzg2_store_destroy(w->mzg2_store);
    }
    w->mzg2_store = store;
    w->owns_mzg2 = take_ownership;
    return true;
}

extern "C" void ergo_worker_reset_state(ergo_worker *w)
{
    if (!w) return;
    ergo_rlens_drain_all(w);
    ergo_kv_reset(w->kv);
    w->last_chunk_len = 0u;
    w->logits_valid = false;
    if (w->tp_enabled && w->tp_conn.fd0 >= 0) {
        ergo_tp_msg_hdr rhdr = { ERGO_TP_CMD_RESET_KV, 0u, 0u, 0u, 0u };
        uint32_t st = 0u;
        char dummy[64];
        (void)ergo_tp_send_all(w->tp_conn.fd0, &rhdr, sizeof(rhdr), dummy, sizeof(dummy));
        (void)ergo_tp_recv_all(w->tp_conn.fd0, &st, sizeof(st), dummy, sizeof(dummy));
    }
}

extern "C" bool ergo_worker_reset_expert_cache(ergo_worker *w,
                                               char        *error,
                                               size_t       error_size)
{
    if (!w) {
        set_error(error, error_size, "NULL worker");
        return false;
    }
    if (w->tp_enabled) {
        tp_flush_fill_queue(w);
    }
    if (!w->expert_cache) return true;
    return ergo_expert_cache_reset(w->expert_cache, error, error_size);
}

extern "C" bool ergo_worker_decode_token(ergo_worker      *w,
                                         uint32_t          token_id,
                                         bool              compute_logits,
                                         ergo_step_result *result,
                                         char             *error,
                                         size_t            error_size)
{
    if (!w) {
        set_error(error, error_size, "NULL worker");
        return false;
    }
    if (!run_chunk_internal(w, &token_id, 1u, compute_logits, result, nullptr, error, error_size)) {
        return false;
    }
    w->stats.decode_steps++;
    w->trace_step_counter++;
    return true;
}

extern "C" bool ergo_worker_prefill_tokens(ergo_worker      *w,
                                           const uint32_t   *token_ids,
                                           uint32_t          num_tokens,
                                           bool              compute_logits,
                                           ergo_step_result *result,
                                           char             *error,
                                           size_t            error_size)
{
    if (!w || !token_ids || num_tokens == 0u) {
        set_error(error, error_size, "invalid prefill arguments");
        return false;
    }
    uint32_t off = 0u;
    while (off < num_tokens) {
        const uint32_t n = (num_tokens - off > w->cfg.chunk_tokens)
                               ? w->cfg.chunk_tokens
                               : (num_tokens - off);
        const bool is_last = (off + n == num_tokens);
        if (!run_chunk_internal(w, token_ids + off, n,
                                compute_logits && is_last,
                                is_last ? result : nullptr,
                                nullptr,
                                error, error_size)) {
            return false;
        }
        w->stats.prefill_tokens += n;
        w->stats.prefill_chunks++;
        off += n;
    }
    return true;
}

extern "C" bool ergo_worker_verify_draft(ergo_worker        *w,
                                         const uint32_t     *tokens,
                                         uint32_t            num_tokens,
                                         ergo_sample_params *sample,
                                         uint32_t           *out_tokens,
                                         uint32_t           *out_count,
                                         uint32_t           *out_accepted,
                                         char               *error,
                                         size_t              error_size)
{
    if (!w || !tokens || !out_tokens || !out_count || !out_accepted ||
        num_tokens < 2u || num_tokens > ERGO_SPEC_MAX_BATCH) {
        set_error(error, error_size, "invalid verify_draft arguments (n=%u)", num_tokens);
        return false;
    }
    if (num_tokens > w->cfg.chunk_tokens) {
        set_error(error, error_size, "verify_draft batch %u exceeds chunk_tokens %u",
                  num_tokens, w->cfg.chunk_tokens);
        return false;
    }
    SpecVerifyCtx spec = { sample, out_tokens, out_count, out_accepted };
    if (!run_chunk_internal(w, tokens, num_tokens, true, nullptr, &spec, error, error_size)) {
        return false;
    }
    w->stats.decode_steps += *out_count;
    w->trace_step_counter += *out_count;
    return true;
}

extern "C" bool ergo_worker_can_truncate(const ergo_worker *w, uint64_t target_len)
{
    return w && w->kv && ergo_kv_can_truncate(w->kv, target_len);
}

extern "C" bool ergo_worker_truncate(ergo_worker *w,
                                     uint64_t     target_len,
                                     char        *error,
                                     size_t       error_size)
{
    if (!w || !w->kv) {
        set_error(error, error_size, "NULL worker");
        return false;
    }
    ergo_rlens_drain_all(w);
    if (!ergo_kv_truncate(w->kv, target_len)) {
        set_error(error, error_size,
                  "cannot truncate KV from %llu to %llu (SWA-512 ring overwritten)",
                  (unsigned long long)w->kv->committed_len,
                  (unsigned long long)target_len);
        return false;
    }
    if (w->tp_enabled && w->tp_conn.fd0 >= 0) {
        ergo_tp_msg_hdr thdr = { ERGO_TP_CMD_TRUNCATE_KV, 0u, target_len, 0u, 0u };
        uint32_t st = 1u;
        if (!ergo_tp_send_all(w->tp_conn.fd0, &thdr, sizeof(thdr), error, error_size) ||
            !ergo_tp_recv_all(w->tp_conn.fd0, &st, sizeof(st), error, error_size) ||
            st != 0u) {
            set_error(error, error_size, "Rank 1 truncate failed");
            return false;
        }
    }
    w->logits_valid = false;
    return true;
}

namespace {

struct TpKvPeerCtx {
    int      fd0;
    uint32_t active_layers;
};

bool tp_kv_peer_read(void     *ctx,
                     uint32_t  layer,
                     uint64_t  first_pos,
                     uint64_t  num_tokens,
                     uint16_t *k_r1_out,
                     uint16_t *v_r1_out,
                     char     *error,
                     size_t    error_size)
{
    (void)first_pos;
    const TpKvPeerCtx *c = (const TpKvPeerCtx *)ctx;
    const size_t half_bytes = (size_t)num_tokens * (ERGO_KV_TOKEN_ELEMS / 2u) * sizeof(uint16_t);
    if (layer >= c->active_layers) {
        memset(k_r1_out, 0, half_bytes);
        memset(v_r1_out, 0, half_bytes);
        return true;
    }
    if (!ergo_tp_recv_all(c->fd0, k_r1_out, half_bytes, error, error_size) ||
        !ergo_tp_recv_all(c->fd0, v_r1_out, half_bytes, error, error_size)) {
        return false;
    }
    return true;
}

bool tp_kv_peer_import_begin(void    *ctx,
                             uint64_t committed_len,
                             char    *error,
                             size_t   error_size)
{
    const TpKvPeerCtx *c = (const TpKvPeerCtx *)ctx;
    ergo_tp_msg_hdr ihdr = { ERGO_TP_CMD_IMPORT_KV, 0u, committed_len, c->active_layers, 0u };
    uint32_t st = 1u;
    if (!ergo_tp_send_all(c->fd0, &ihdr, sizeof(ihdr), error, error_size) ||
        !ergo_tp_recv_all(c->fd0, &st, sizeof(st), error, error_size) ||
        st != 0u) {
        set_error(error, error_size, "Rank 1 KV import rejected (status=%u)", st);
        return false;
    }
    return true;
}

bool tp_kv_peer_write(void           *ctx,
                      uint32_t        layer,
                      uint64_t        first_pos,
                      uint64_t        num_tokens,
                      const uint16_t *k_r1_in,
                      const uint16_t *v_r1_in,
                      char           *error,
                      size_t          error_size)
{
    (void)first_pos;
    const TpKvPeerCtx *c = (const TpKvPeerCtx *)ctx;
    if (layer >= c->active_layers) {
        return true;
    }
    const size_t half_bytes = (size_t)num_tokens * (ERGO_KV_TOKEN_ELEMS / 2u) * sizeof(uint16_t);
    return ergo_tp_send_two(c->fd0, k_r1_in, half_bytes, v_r1_in, half_bytes, error, error_size);
}

bool tp_kv_peer_import_finish(void    *ctx,
                              uint64_t committed_len,
                              char    *error,
                              size_t   error_size)
{
    (void)committed_len;
    const TpKvPeerCtx *c = (const TpKvPeerCtx *)ctx;
    uint32_t st = 1u;
    if (!ergo_tp_recv_all(c->fd0, &st, sizeof(st), error, error_size) || st != 0u) {
        set_error(error, error_size, "Rank 1 KV import finish failed (status=%u)", st);
        return false;
    }
    return true;
}

}  // namespace

extern "C" bool ergo_worker_export_kv(const ergo_worker *w,
                                      const char        *path,
                                      char              *error,
                                      size_t             error_size)
{
    if (!w || !w->kv) {
        set_error(error, error_size, "NULL worker");
        return false;
    }
    if (!w->tp_enabled) {
        return ergo_kv_export_file(w->kv, path, error, error_size);
    }
    if (w->tp_conn.fd0 < 0) {
        set_error(error, error_size, "Rank 1 disconnected");
        return false;
    }
    ergo_tp_msg_hdr ehdr = {
        ERGO_TP_CMD_EXPORT_KV, 0u, w->kv->committed_len, w->active_layers, 0u
    };
    uint32_t st = 1u;
    if (!ergo_tp_send_all(w->tp_conn.fd0, &ehdr, sizeof(ehdr), error, error_size) ||
        !ergo_tp_recv_all(w->tp_conn.fd0, &st, sizeof(st), error, error_size) ||
        st != 0u) {
        set_error(error, error_size, "Rank 1 KV export rejected (status=%u)", st);
        return false;
    }
    TpKvPeerCtx ctx = { w->tp_conn.fd0, w->active_layers };
    return ergo_kv_export_file_tp2(w->kv, path, tp_kv_peer_read, &ctx, error, error_size);
}

extern "C" bool ergo_worker_import_kv(ergo_worker *w,
                                      const char  *path,
                                      char        *error,
                                      size_t       error_size)
{
    if (!w || !w->kv) {
        set_error(error, error_size, "NULL worker");
        return false;
    }
    w->logits_valid = false;
    if (!w->tp_enabled) {
        return ergo_kv_import_file(w->kv, path, error, error_size);
    }
    if (w->tp_conn.fd0 < 0) {
        set_error(error, error_size, "Rank 1 disconnected");
        return false;
    }
    TpKvPeerCtx ctx = { w->tp_conn.fd0, w->active_layers };
    return ergo_kv_import_file_tp2(w->kv, path,
                                   tp_kv_peer_import_begin,
                                   tp_kv_peer_write,
                                   tp_kv_peer_import_finish,
                                   &ctx, error, error_size);
}

extern "C" uint32_t ergo_worker_active_layers(const ergo_worker *w)
{
    return w ? w->active_layers : 0u;
}

extern "C" uint64_t ergo_worker_committed_len(const ergo_worker *w)
{
    return (w && w->kv) ? w->kv->committed_len : 0u;
}

extern "C" uint64_t ergo_worker_max_context(const ergo_worker *w)
{
    return (w && w->kv) ? w->kv->max_context : 0u;
}

extern "C" uint64_t ergo_worker_kv_fingerprint(const ergo_worker *w)
{
    return (w && w->kv) ? ergo_kv_fingerprint(w->kv) : 0u;
}

extern "C" bool ergo_worker_using_mzg2(const ergo_worker *w)
{
    return w && w->mzg2_store != nullptr;
}

extern "C" bool ergo_worker_using_bundle(const ergo_worker *w)
{
    return w && w->using_bundle;
}

extern "C" void ergo_worker_get_stats(const ergo_worker *w, ergo_worker_stats *stats)
{
    if (!stats) return;
    memset(stats, 0, sizeof *stats);
    if (!w) return;
    *stats = w->stats;
    if (w->expert_cache) {
        ergo_expert_cache_stats cs;
        ergo_expert_cache_get_stats(w->expert_cache, &cs);
        stats->cache_hits = cs.hits;
        stats->cache_misses = cs.misses;
        stats->cache_admissions = cs.admissions;
        stats->cache_evictions = cs.evictions;
    }
}

extern "C" bool ergo_worker_get_memory_stats(const ergo_worker *w,
                                             ergo_memory_stats *stats)
{
    if (!stats) return false;
    memset(stats, 0, sizeof *stats);
    if (w) stats->estimated_footprint_bytes = w->estimated_footprint_bytes;
    (void)read_proc_kb("/proc/meminfo", "MemAvailable:", &stats->mem_available_bytes);
    (void)read_proc_kb("/proc/self/status", "VmRSS:", &stats->vm_rss_bytes);
    (void)read_proc_kb("/proc/self/status", "VmSwap:", &stats->vm_swap_bytes);
    return true;
}

extern "C" bool ergo_worker_sample_last_logits(ergo_worker        *w,
                                               ergo_sample_params *params,
                                               uint32_t           *out_token,
                                               float              *out_logit,
                                               char               *error,
                                               size_t              error_size)
{
    if (!w || !out_token || !w->logits_valid) {
        set_error(error, error_size, "no logits available to sample");
        return false;
    }
    if (!params || params->temperature <= 0.0f) {
        *out_token = *w->argmax_id_host;
        if (out_logit) *out_logit = *w->argmax_val_host;
        return true;
    }
    if (!w->sample_logits_host) {
        w->sample_logits_host = (float *)malloc((size_t)ERGO_VOCAB_SIZE * sizeof(float));
        w->sample_pairs_host = (SamplePair *)malloc((size_t)ERGO_VOCAB_SIZE * sizeof(SamplePair));
        if (!w->sample_logits_host || !w->sample_pairs_host) {
            set_error(error, error_size, "OOM allocating sampler scratch");
            return false;
        }
    }
    if (hipMemcpy(w->sample_logits_host, w->final_logits_dev,
                  (size_t)ERGO_VOCAB_SIZE * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        set_error(error, error_size, "hipMemcpy logits for sampling failed");
        return false;
    }

    const float inv_temp = 1.0f / params->temperature;
    const float top_p = (params->top_p > 0.0f && params->top_p <= 1.0f) ? params->top_p : 1.0f;
    uint32_t keep = (params->top_k > 0u && params->top_k < ERGO_VOCAB_SIZE)
                        ? params->top_k
                        : ERGO_VOCAB_SIZE;

    /* Fast pre-filter: find max logit, drop entries with (x - max)*inv_temp < -25
     * (exp(-25) < 1.4e-11) before sorting so sorting is microseconds instead of ms! */
    float max_l = w->sample_logits_host[0];
    for (uint32_t i = 1u; i < ERGO_VOCAB_SIZE; i++) {
        if (w->sample_logits_host[i] > max_l) max_l = w->sample_logits_host[i];
    }
    const float cutoff = max_l - 25.0f * params->temperature;
    uint32_t cand = 0u;
    for (uint32_t i = 0u; i < ERGO_VOCAB_SIZE; i++) {
        const float v = w->sample_logits_host[i];
        if (v >= cutoff && isfinite(v)) {
            w->sample_pairs_host[cand].id = i;
            w->sample_pairs_host[cand].val = v;
            cand++;
        }
    }
    if (cand == 0u) {
        *out_token = *w->argmax_id_host;
        if (out_logit) *out_logit = *w->argmax_val_host;
        return true;
    }
    qsort(w->sample_pairs_host, cand, sizeof(SamplePair), compare_sample_desc);
    if (keep < cand) cand = keep;

    double sum_p = 0.0;
    for (uint32_t i = 0u; i < cand; i++) {
        const double p = exp(((double)w->sample_pairs_host[i].val - (double)max_l) * (double)inv_temp);
        w->sample_pairs_host[i].val = (float)p;
        sum_p += p;
    }
    if (top_p < 1.0f && sum_p > 0.0) {
        const double target = sum_p * (double)top_p;
        double cum = 0.0;
        uint32_t new_cand = 0u;
        for (uint32_t i = 0u; i < cand; i++) {
            cum += (double)w->sample_pairs_host[i].val;
            new_cand = i + 1u;
            if (cum >= target) break;
        }
        cand = new_cand;
        sum_p = cum;
    }

    const uint64_t rbits = splitmix64_next(&params->rng_state);
    const double u = ((double)(rbits >> 11u) * (1.0 / 9007199254740992.0)) * sum_p;
    double acc = 0.0;
    uint32_t picked = w->sample_pairs_host[cand - 1u].id;
    for (uint32_t i = 0u; i < cand; i++) {
        acc += (double)w->sample_pairs_host[i].val;
        if (acc >= u) {
            picked = w->sample_pairs_host[i].id;
            break;
        }
    }
    *out_token = picked;
    if (out_logit) *out_logit = w->sample_logits_host[picked];
    return true;
}

extern "C" bool ergo_worker_open_route_trace(ergo_worker *w,
                                             const char  *path,
                                             char        *error,
                                             size_t       error_size)
{
    if (!w || !path || path[0] == '\0') {
        set_error(error, error_size, "invalid route trace path");
        return false;
    }
    ergo_worker_close_route_trace(w);
    FILE *fp = fopen(path, "w");
    if (!fp) {
        set_error(error, error_size, "open route trace %s: %s", path, strerror(errno));
        return false;
    }
    fprintf(fp, "step,phase,layer,pos,e0,e1,e2,e3,e4,e5,e6,e7,hit_mask\n");
    w->route_trace_fp = fp;
    w->trace_step_counter = 0u;
    return true;
}

extern "C" void ergo_worker_close_route_trace(ergo_worker *w)
{
    if (!w || !w->route_trace_fp) return;
    fclose(w->route_trace_fp);
    w->route_trace_fp = nullptr;
}

extern "C" bool ergo_worker_copy_last_hidden(const ergo_worker *w,
                                             float             *out_hidden_f32,
                                             char              *error,
                                             size_t             error_size)
{
    if (!w || !out_hidden_f32 || w->last_chunk_len == 0u) {
        set_error(error, error_size, "no hidden state available");
        return false;
    }
    memcpy(out_hidden_f32,
           w->hidden_host + (size_t)(w->last_chunk_len - 1u) * ERGO_HIDDEN_SIZE,
           (size_t)ERGO_HIDDEN_SIZE * sizeof(float));
    return true;
}

extern "C" bool ergo_worker_copy_logits(const ergo_worker *w,
                                        float             *out_logits_f32,
                                        uint32_t           count,
                                        char              *error,
                                        size_t             error_size)
{
    if (!w || !out_logits_f32 || !w->logits_valid || count == 0u ||
        count > ERGO_VOCAB_SIZE) {
        set_error(error, error_size, "no logits available or invalid count");
        return false;
    }
    if (hipMemcpy(out_logits_f32, w->final_logits_dev,
                  (size_t)count * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        set_error(error, error_size, "hipMemcpy logits failed");
        return false;
    }
    return true;
}

extern "C" void ergo_worker_reset_profile(ergo_worker *w)
{
    if (!w) return;
    memset(&w->decode_profile, 0, sizeof w->decode_profile);
}

extern "C" void ergo_worker_get_profile(const ergo_worker *w,
                                        ergo_decode_profile *out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!w) return;
    *out = w->decode_profile;
}

extern "C" void ergo_worker_reset_prefill_profile(ergo_worker *w)
{
    if (!w) return;
    memset(&w->prefill_profile, 0, sizeof w->prefill_profile);
}

extern "C" void ergo_worker_get_prefill_profile(const ergo_worker    *w,
                                                ergo_prefill_profile *out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!w) return;
    *out = w->prefill_profile;
}

extern "C" void ergo_worker_set_fault_injection(ergo_worker *w,
                                                bool         enabled,
                                                uint32_t     layer,
                                                uint32_t     after_reads)
{
    if (!w) return;
    w->fault_enabled = enabled;
    w->fault_layer = layer;
    w->fault_after_reads = after_reads;
}

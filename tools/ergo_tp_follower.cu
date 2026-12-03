#include "ergo_architecture.h"
#include "ergo_config.h"
#include "ergo_mzg2.h"
#include "ergo_ops.h"
#include "ergo_rocm_ops.h"
#include "ergo_speculate.h"
#include "ergo_tp.h"
#include "k3_io_uring.h"
#include "k3_rocm_ops.h"
#include "k3_safetensors.h"
#include "k3_sha256.h"

#include <hip/hip_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

namespace {

constexpr uint32_t kR1QHeads = ERGO_ATTENTION_HEADS / 2u;            /* 32 */
constexpr uint32_t kR1KVHeads = ERGO_KV_HEADS / 2u;                  /* 4 */
constexpr uint32_t kR1QStride = kR1QHeads * ERGO_HEAD_DIM;           /* 4096 */
constexpr uint32_t kR1KVStride = kR1KVHeads * ERGO_HEAD_DIM;         /* 512 */
constexpr uint32_t kR1QKVWidth = (kR1QHeads + 2u * kR1KVHeads) * ERGO_HEAD_DIM; /* 5120 */
constexpr uint32_t kR1DenseInter = ERGO_DENSE_INTERMEDIATE_SIZE / 2u;   /* 16384 */
constexpr uint32_t kR1SharedInter = ERGO_SHARED_INTERMEDIATE_SIZE / 2u; /* 4096 */
constexpr uint32_t kR1Vocab = ERGO_VOCAB_SIZE / 2u;                  /* 131072 */

constexpr uint64_t kPageAlign = 4096u;
constexpr uint64_t kFillStageBytes = UINT64_C(36) * 1024u * 1024u;   /* 36 MiB */
constexpr uint32_t kR1IoSlots = 4u;                                  /* QD2 ring + 4 staging/temp slots */
constexpr uint32_t kCacheChunkSlots = 64u;                           /* ~2.125 GiB per hipMalloc */
constexpr uint32_t kMaxCacheChunks = 256u;

constexpr uint64_t kCanonicalOff[4] = {
    0u,
    ERGO_EXPERT_UP_PACKED_BYTES,
    ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES,
    ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES +
        ERGO_EXPERT_DOWN_PACKED_BYTES,
};

volatile sig_atomic_t g_stop = 0;
volatile int g_listen_fd0 = -1;
volatile int g_listen_fd1 = -1;

void on_sig(int)
{
    g_stop = 1;
    if (g_listen_fd0 >= 0) (void)shutdown(g_listen_fd0, SHUT_RDWR);
    if (g_listen_fd1 >= 0) (void)shutdown(g_listen_fd1, SHUT_RDWR);
}

struct R1LayerWeights {
    float    *attn_pre_norm;
    uint16_t *wqkv;
    float    *q_norm;
    float    *k_norm;
    uint16_t *wo;
    float    *attn_post_norm;
    float    *attn_branch_coeff;
    float    *attn_residual_coeff;
    float    *ffn_pre_norm;

    /* Layer 0 only */
    float    *ffn_post_norm;
    float    *ffn_branch_coeff;
    float    *ffn_residual_coeff;
    uint16_t *dense_up;
    uint16_t *dense_down;

    /* Layers 1..63 only (already [out, in] in model-static-r1.safetensors!) */
    uint16_t *shared_up;
    uint16_t *shared_down;

    /* Optional Q8_128 */
    int8_t   *wqkv_q8;        float *wqkv_s;
    int8_t   *wo_q8;          float *wo_s;
    int8_t   *dense_up_q8;    float *dense_up_s;
    int8_t   *dense_down_q8;  float *dense_down_s;
    int8_t   *shared_up_q8;   float *shared_up_s;
    int8_t   *shared_down_q8; float *shared_down_s;
};

struct FollowerState {
    uint32_t active_layers;
    uint32_t moe_layers;
    uint64_t max_context;
    uint32_t chunk_tokens;
    bool     static_q8;
    bool     exact_mxfp4_prefill;
    uint8_t  model_sha256[32];

    k3_st_model st_model;
    bool        st_opened;

    float          *final_norm_dev;
    uint16_t       *lm_head_dev;
    R1LayerWeights  layers[ERGO_LAYER_COUNT];

    /* 4-KV-head unified-memory KV cache (2.05 GiB at 64K ctx). */
    uint16_t *kv_k_host[ERGO_LAYER_COUNT];
    uint16_t *kv_v_host[ERGO_LAYER_COUNT];
    uint16_t *kv_k_dev[ERGO_LAYER_COUNT];
    uint16_t *kv_v_dev[ERGO_LAYER_COUNT];
    uint32_t  kv_cap[ERGO_LAYER_COUNT];
    uint64_t  committed_len;

    /* Flat Rank-1 L2 expert cache slots (chunked hipMalloc). */
    uint32_t  r1_total_slots;
    uint32_t  cache_chunk_count;
    uint8_t  *cache_chunks[kMaxCacheChunks];

    /* Compute stream + parallel MoE expert stream + fill stream. */
    hipStream_t main_stream;
    hipStream_t expert_stream;
    hipStream_t fill_stream;
    hipEvent_t  ffn_ready_event;
    hipEvent_t  expert_done_event;

    /* HIP-mapped zero-copy wire & compute buffers. */
    float    *hidden_host;        /* [C, 8192] F32 */
    float    *hidden_dev;
    uint16_t *normed_bf16_dev;    /* [C, 8192] */
    uint16_t *qkv_dev;            /* [C, 5120] */
    uint16_t *q_dev;              /* [C, 4096] */
    uint16_t *k_chunk_dev;        /* [C, 512] */
    uint16_t *v_chunk_dev;        /* [C, 512] */
    uint16_t *attn_out_dev;       /* [C, 4096] */
    uint16_t *branch_out_dev;     /* [C, 8192] */
    float    *attn_scores_dev;
    uint64_t  attn_scores_floats;

    uint16_t *wire_send_bf16_host; /* [C, 8192] */
    uint16_t *wire_send_bf16_dev;
    uint16_t *wire_recv_bf16_host; /* [C, 8192] */
    uint16_t *wire_recv_bf16_dev;

    uint16_t *moe_send_bf16_host;  /* [C * 8, 8192] */
    uint16_t *moe_send_bf16_dev;

    float    *rope_cos_host;       /* [C, 64] */
    float    *rope_cos_dev;
    float    *rope_sin_host;       /* [C, 64] */
    float    *rope_sin_dev;
    float     rope_inv_freq[ERGO_HEAD_DIM / 2u];

    uint16_t *dense_inter_dev;     /* [C, 16384] */
    uint16_t *shared_inter_dev;    /* [C, 4096] */

    uint32_t *prefill_tok_ids_host; /* [C * 8] */
    uint32_t *prefill_tok_ids_dev;
    uint16_t *prefill_gather_dev;   /* [C, 8192] */
    uint16_t *prefill_inter_dev;    /* [C, 4096] */

    float    *logits_host;          /* [131072] F32 */
    float    *logits_dev;

    /* Lazy speculative verification buffers (only allocated on ALL_LOGITS). */
    float    *spec_logits_host;     /* [ERGO_SPEC_MAX_BATCH, 131072] F32 HIP-mapped */
    float    *spec_logits_dev;
    uint16_t *spec_swa_k;           /* 48 * ERGO_SPEC_MAX_BATCH * kR1KVStride BF16 */
    uint16_t *spec_swa_v;

    /* Link1 fill staging buffer (36 MiB HIP-mapped). */
    void     *fill_stage_host;
    void     *fill_stage_dev;
    uint32_t *fill_err_host;
    uint32_t *fill_err_dev;

    /* Live fill stats. */
    uint64_t fills_raw;
    uint64_t fills_mzg2;
    uint64_t fills_err;

    /* Active link1 fd for fill thread. */
    int fill_fd;

    /* Optional local MZG2 NVMe streaming (Dual/Quad-NVMe TP=2+EP=2). */
    ergo_mzg2_store *mzg2_store;
    k3_io_uring     *mzg2_ring;
    k3_io_uring     *mzg2_ring2;
    uint8_t         *io_stage_host[kR1IoSlots];
    uint8_t         *io_stage_dev[kR1IoSlots];
    uint8_t         *io_temp_dev[kR1IoSlots];
    uint32_t        *io_err_host;
    uint32_t        *io_err_dev;
    hipEvent_t       io_slot_done[kR1IoSlots];
    uint64_t         local_nvme_reads;
};

uint8_t *r1_slot_dev_ptr(const FollowerState *f, uint32_t slot)
{
    const uint32_t ci = slot / kCacheChunkSlots;
    const uint32_t ls = slot % kCacheChunkSlots;
    return f->cache_chunks[ci] + (size_t)ls * ERGO_EXPERT_TOTAL_BYTES;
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

void print_mem(const char *tag)
{
    uint64_t avail = 0u, rss = 0u, swap = 0u;
    read_proc_kb("/proc/meminfo", "MemAvailable:", &avail);
    read_proc_kb("/proc/self/status", "VmRSS:", &rss);
    read_proc_kb("/proc/self/status", "VmSwap:", &swap);
    fprintf(stderr, "[ergo-r1] %s: MemAvailable=%.2f GiB VmRSS=%.2f GiB VmSwap=%.2f MiB\n",
            tag,
            (double)avail / (1024.0 * 1024.0 * 1024.0),
            (double)rss / (1024.0 * 1024.0 * 1024.0),
            (double)swap / (1024.0 * 1024.0));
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
        snprintf(error, error_size, "missing/wrong-sized tensor %s (got=%llu exp=%zu)",
                 name, t ? (unsigned long long)t->byte_length : 0ull, expected_bytes);
        return false;
    }
    k3_st_read rd;
    if (!k3_st_read_span(model, t->shard, t->physical_offset, t->byte_length,
                         kPageAlign, &rd, error, error_size)) {
        return false;
    }
    void *dev = nullptr;
    hipError_t st = hipMalloc(&dev, expected_bytes);
    if (st == hipSuccess) st = hipMemcpy(dev, rd.data, expected_bytes, hipMemcpyHostToDevice);
    k3_st_read_release(&rd);
    if (st != hipSuccess) {
        (void)hipFree(dev);
        snprintf(error, error_size, "GPU upload %s (%zu B): %s",
                 name, expected_bytes, hipGetErrorString(st));
        return false;
    }
    *out_dev = dev;
    return true;
}

bool upload_residual_gate(const k3_st_model *model,
                          const char        *name,
                          float            **out_bc,
                          float            **out_rc,
                          char              *error,
                          size_t             error_size)
{
    const size_t bytes = (size_t)ERGO_HIDDEN_SIZE * sizeof(float);
    const k3_st_tensor *t = k3_st_find(model, name);
    if (!t || t->byte_length != bytes) {
        snprintf(error, error_size, "missing residual gate %s", name);
        return false;
    }
    k3_st_read rd;
    if (!k3_st_read_span(model, t->shard, t->physical_offset, t->byte_length,
                         kPageAlign, &rd, error, error_size)) {
        return false;
    }
    float *bc = (float *)malloc(bytes);
    float *rc = (float *)malloc(bytes);
    if (!bc || !rc) {
        free(bc); free(rc); k3_st_read_release(&rd);
        snprintf(error, error_size, "OOM residual gate %s", name);
        return false;
    }
    ergo_residual_gate_prepare(bc, rc, (const float *)rd.data, ERGO_HIDDEN_SIZE);
    k3_st_read_release(&rd);

    float *dbc = nullptr, *drc = nullptr;
    hipError_t st = hipMalloc(&dbc, bytes);
    if (st == hipSuccess) st = hipMalloc(&drc, bytes);
    if (st == hipSuccess) st = hipMemcpy(dbc, bc, bytes, hipMemcpyHostToDevice);
    if (st == hipSuccess) st = hipMemcpy(drc, rc, bytes, hipMemcpyHostToDevice);
    free(bc); free(rc);
    if (st != hipSuccess) {
        (void)hipFree(dbc); (void)hipFree(drc);
        snprintf(error, error_size, "GPU residual gate %s: %s", name, hipGetErrorString(st));
        return false;
    }
    *out_bc = dbc;
    *out_rc = drc;
    return true;
}

bool upload_static_proj(FollowerState *f,
                        const char    *name,
                        uint32_t       rows,
                        uint32_t       cols,
                        uint16_t     **out_bf16,
                        int8_t       **out_q8,
                        float        **out_s,
                        uint16_t      *q8_tmp_dev,
                        char          *error,
                        size_t         error_size)
{
    const size_t bf16_bytes = (size_t)rows * cols * sizeof(uint16_t);
    if (!f->static_q8) {
        return upload_tensor(&f->st_model, name, (void **)out_bf16, bf16_bytes, error, error_size);
    }
    const k3_st_tensor *t = k3_st_find(&f->st_model, name);
    if (!t || t->byte_length != bf16_bytes) {
        snprintf(error, error_size, "missing/wrong-sized Q8 src %s (got=%llu exp=%zu)",
                 name, t ? (unsigned long long)t->byte_length : 0ull, bf16_bytes);
        return false;
    }
    k3_st_read rd;
    if (!k3_st_read_span(&f->st_model, t->shard, t->physical_offset, t->byte_length,
                         kPageAlign, &rd, error, error_size)) {
        return false;
    }
    hipError_t st = hipMemcpy(q8_tmp_dev, rd.data, bf16_bytes, hipMemcpyHostToDevice);
    k3_st_read_release(&rd);
    if (st != hipSuccess) {
        snprintf(error, error_size, "hipMemcpy Q8 src %s: %s", name, hipGetErrorString(st));
        return false;
    }
    const size_t q8_bytes = (size_t)rows * cols;
    const size_t sc_bytes = (size_t)rows * (cols / 128u) * sizeof(float);
    int8_t *dq = nullptr;
    float *ds = nullptr;
    st = hipMalloc(&dq, q8_bytes);
    if (st == hipSuccess) st = hipMalloc(&ds, sc_bytes);
    if (st != hipSuccess ||
        !k3_rocm_bf16_quantize_q8_128(dq, ds, q8_tmp_dev, rows, cols, f->main_stream) ||
        hipStreamSynchronize(f->main_stream) != hipSuccess) {
        (void)hipFree(dq); (void)hipFree(ds);
        snprintf(error, error_size, "Q8 quantize %s failed", name);
        return false;
    }
    *out_q8 = dq;
    *out_s = ds;
    return true;
}

bool static_proj(const FollowerState *f,
                 void                *out,
                 const void          *bf16_w,
                 const int8_t        *q8_w,
                 const float         *q8_s,
                 const void          *in,
                 uint32_t             num_tokens,
                 uint32_t             rows,
                 uint32_t             cols)
{
    if (q8_w && q8_s) {
        if (num_tokens == 1u) {
            return k3_rocm_q8_128_gemv_bf16(out, q8_w, q8_s, in, rows, cols, f->main_stream);
        }
        if (num_tokens >= 16u && (cols % 128u) == 0u) {
            return ergo_rocm_q8_128_gemm_wmma_bf16(out, q8_w, q8_s, in, num_tokens, rows, cols, f->main_stream);
        }
        return k3_rocm_q8_128_gemm_bf16(out, q8_w, q8_s, in, num_tokens, rows, cols, f->main_stream);
    }
    return (num_tokens == 1u)
               ? k3_rocm_bf16_gemv_bf16(out, bf16_w, in, rows, cols, f->main_stream)
               : k3_rocm_bf16_gemm_bf16(out, bf16_w, in, num_tokens, rows, cols, f->main_stream);
}

bool mxfp4_dispatch(const FollowerState *f,
                    void                *out,
                    const void          *packed,
                    const void          *scales,
                    const void          *in,
                    uint32_t             num_tokens,
                    uint32_t             rows,
                    uint32_t             cols)
{
    if (num_tokens == 1u) {
        return k3_rocm_mxfp4_gemv_bf16(out, packed, scales, in, rows, cols, f->main_stream);
    }
    if (f->exact_mxfp4_prefill || num_tokens <= ERGO_SPEC_MAX_BATCH) {
        return k3_rocm_mxfp4_gemv_rows_bf16(out, packed, scales, in, num_tokens, rows, cols, f->main_stream);
    }
    if (num_tokens >= 16u && (cols % 64u) == 0u) {
        return ergo_rocm_mxfp4_gemm_wmma_bf16(out, packed, scales, in, num_tokens, rows, cols, f->main_stream);
    }
    return k3_rocm_mxfp4_gemm_tiled_bf16(out, packed, scales, in, num_tokens, rows, cols, 16u, f->main_stream);
}

void *fill_thread_main(void *arg)
{
    FollowerState *f = (FollowerState *)arg;
    const int fd = f->fill_fd;
    char err[256];

    for (;;) {
        ergo_tp_fill_hdr hdr;
        if (!ergo_tp_recv_all(fd, &hdr, sizeof(hdr), err, sizeof(err))) {
            break;
        }
        if (hdr.cmd == ERGO_TP_FILL_SHUTDOWN) {
            break;
        }
        if (hdr.cmd == ERGO_TP_FILL_RESET) {
            ergo_tp_fill_ack ack = { hdr.seq, 0u, 0u };
            if (!ergo_tp_send_all(fd, &ack, sizeof(ack), err, sizeof(err))) break;
            continue;
        }

        uint32_t status = 0u;
        if (hdr.sparky_slot >= f->r1_total_slots || hdr.payload_bytes > kFillStageBytes) {
            fprintf(stderr, "[ergo-r1/fill] bad fill hdr cmd=%u slot=%u/%u bytes=%llu\n",
                    hdr.cmd, hdr.sparky_slot, f->r1_total_slots,
                    (unsigned long long)hdr.payload_bytes);
            break;
        }
        if (!ergo_tp_recv_all(fd, f->fill_stage_host, (size_t)hdr.payload_bytes, err, sizeof(err))) {
            break;
        }

        uint8_t *dst_slot = r1_slot_dev_ptr(f, hdr.sparky_slot);
        if (hdr.cmd == ERGO_TP_FILL_RAW) {
            if (hdr.payload_bytes != ERGO_EXPERT_TOTAL_BYTES ||
                hipMemcpyAsync(dst_slot, f->fill_stage_host, ERGO_EXPERT_TOTAL_BYTES,
                               hipMemcpyHostToDevice, f->fill_stream) != hipSuccess ||
                hipStreamSynchronize(f->fill_stream) != hipSuccess) {
                status = 1u;
                f->fills_err++;
            } else {
                f->fills_raw++;
            }
        } else if (hdr.cmd == ERGO_TP_FILL_MZG2) {
            if (hipMemcpyAsync(f->fill_stage_dev, f->fill_stage_host, (size_t)hdr.payload_bytes,
                               hipMemcpyHostToDevice, f->fill_stream) != hipSuccess ||
                !ergo_mzg2_decode_block_launch(hdr.layer, hdr.expert_id,
                                               f->fill_stage_host, f->fill_stage_dev,
                                               (uint32_t)hdr.payload_bytes, dst_slot,
                                               f->fill_err_dev, f->fill_stream,
                                               err, sizeof(err)) ||
                hipStreamSynchronize(f->fill_stream) != hipSuccess ||
                *f->fill_err_host != 0u) {
                fprintf(stderr, "[ergo-r1/fill] MZG2 decode error l=%u e=%u err=%s flags=0x%x\n",
                        hdr.layer, hdr.expert_id, err, *f->fill_err_host);
                status = 2u;
                f->fills_err++;
            } else {
                f->fills_mzg2++;
            }
        } else {
            status = 3u;
            f->fills_err++;
        }

        ergo_tp_fill_ack ack = { hdr.seq, hdr.sparky_slot, status };
        if (!ergo_tp_send_all(fd, &ack, sizeof(ack), err, sizeof(err))) {
            break;
        }
    }
    return NULL;
}

bool run_local_nvme_tasks(FollowerState          *f,
                          uint32_t                layer,
                          uint32_t                num_tokens,
                          const ergo_tp_moe_task *tasks,
                          const uint32_t         *row_offs,
                          uint32_t                num_tasks,
                          hipStream_t             stream,
                          char                   *error,
                          size_t                  error_size)
{
    if (num_tasks == 0u) return true;
    if (!f->mzg2_store || !f->mzg2_ring) {
        snprintf(error, error_size, "R1 received LOCAL_NVME task without --mzg2-dir");
        return false;
    }
    ergo_mzg2_span spans[ERGO_ROUTED_EXPERTS_PER_LAYER];
    for (uint32_t i = 0u; i < num_tasks; ++i) {
        if (!ergo_mzg2_store_span(f->mzg2_store, layer, tasks[i].expert_id, &spans[i])) {
            snprintf(error, error_size, "R1 MZG2 span missing layer=%u expert=%u",
                     layer, tasks[i].expert_id);
            return false;
        }
    }

    const uint16_t qd = 2u;
    bool slot_has_event[kR1IoSlots];
    uint8_t slot_parts_left[kR1IoSlots];
    uint32_t slot_job_idx[kR1IoSlots];
    memset(slot_has_event, 0, sizeof slot_has_event);
    memset(slot_parts_left, 0, sizeof slot_parts_left);
    memset(slot_job_idx, 0, sizeof slot_job_idx);
    uint32_t next_j = 0u;
    uint32_t done_j = 0u;
    uint32_t inflight = 0u;
    uint32_t rr_slot = 0u;

    auto drain_ignore = [&]() {
        k3_io_completion tmp[kR1IoSlots];
        char dummy[32];
        while (k3_io_uring_outstanding(f->mzg2_ring) > 0u) {
            uint16_t got = 0u;
            if (!k3_io_uring_wait(f->mzg2_ring, tmp, kR1IoSlots, &got, dummy, sizeof dummy) || got == 0u) break;
        }
        if (f->mzg2_ring2) {
            while (k3_io_uring_outstanding(f->mzg2_ring2) > 0u) {
                uint16_t got = 0u;
                if (!k3_io_uring_wait(f->mzg2_ring2, tmp, kR1IoSlots, &got, dummy, sizeof dummy) || got == 0u) break;
            }
        }
    };

    auto submit_one = [&]() -> bool {
        const uint32_t s = rr_slot % kR1IoSlots;
        rr_slot++;
        if (slot_has_event[s]) {
            if (hipEventSynchronize(f->io_slot_done[s]) != hipSuccess) {
                snprintf(error, error_size, "R1 NVMe slot sync failed");
                return false;
            }
            if (f->io_err_host[s] != 0u) {
                snprintf(error, error_size, "R1 MZG2 decode integrity error flags=0x%x", f->io_err_host[s]);
                return false;
            }
            slot_has_event[s] = false;
        }
        const uint32_t ji = next_j++;
        slot_job_idx[s] = ji;
        const bool dual = (f->mzg2_ring2 != nullptr &&
                           spans[ji].mirror_fd >= 0 &&
                           spans[ji].split_bytes > 0u);
        if (dual) {
            k3_io_request req0;
            req0.fd = spans[ji].direct_fd;
            req0.offset = spans[ji].offset;
            req0.bytes = spans[ji].split_bytes;
            req0.buffer_index = (uint16_t)s;
            req0.user_data = ((uint64_t)ji << 8u) | s;
            k3_io_request req1;
            req1.fd = spans[ji].mirror_fd;
            req1.offset = spans[ji].offset + spans[ji].split_bytes;
            req1.bytes = spans[ji].bytes - spans[ji].split_bytes;
            req1.buffer_index = (uint16_t)s;
            req1.user_data = ((uint64_t)ji << 8u) | s;
            if (!k3_io_uring_submit(f->mzg2_ring, &req0, 1u, error, error_size) ||
                !k3_io_uring_submit_at(f->mzg2_ring2, &req1, spans[ji].split_bytes, error, error_size)) {
                return false;
            }
            slot_parts_left[s] = 2u;
        } else {
            k3_io_request req;
            req.fd = spans[ji].direct_fd;
            req.offset = spans[ji].offset;
            req.bytes = spans[ji].bytes;
            req.buffer_index = (uint16_t)s;
            req.user_data = ((uint64_t)ji << 8u) | s;
            if (!k3_io_uring_submit(f->mzg2_ring, &req, 1u, error, error_size)) {
                return false;
            }
            slot_parts_left[s] = 1u;
        }
        inflight++;
        return true;
    };

    auto launch_slot = [&](uint32_t ji, uint32_t s) -> bool {
        f->local_nvme_reads++;
        const ergo_tp_moe_task *tk = &tasks[ji];
        const bool admit_l2 = (tk->flags & ERGO_TP_MOE_TASK_ADMIT_L2) != 0u;
        if (admit_l2 && tk->sparky_slot >= f->r1_total_slots) {
            snprintf(error, error_size, "R1 bad admit_l2 slot=%u", tk->sparky_slot);
            return false;
        }
        uint8_t *dst_expert = admit_l2 ? r1_slot_dev_ptr(f, tk->sparky_slot) : f->io_temp_dev[s];
        f->io_err_host[s] = 0u;
        if (!ergo_mzg2_decode_block_launch(
                layer,
                tk->expert_id,
                f->io_stage_host[s],
                f->io_stage_dev[s],
                (uint32_t)spans[ji].bytes,
                dst_expert,
                &f->io_err_dev[s],
                (void *)stream,
                error,
                error_size)) {
            return false;
        }
        const uint32_t cnt = tk->row_count;
        const uint32_t roff = row_offs[ji];
        uint16_t *dst_rows = f->moe_send_bf16_dev + (size_t)roff * ERGO_HIDDEN_SIZE;
        if (num_tokens == 1u) {
            if (!ergo_rocm_mxfp4_gemv_bf16_opt(f->prefill_inter_dev,
                                               dst_expert + kCanonicalOff[0],
                                               dst_expert + kCanonicalOff[1],
                                               f->normed_bf16_dev,
                                               ERGO_MOE_INTERMEDIATE_SIZE,
                                               ERGO_HIDDEN_SIZE, true, stream) ||
                !ergo_rocm_mxfp4_gemv_bf16_opt(dst_rows,
                                               dst_expert + kCanonicalOff[2],
                                               dst_expert + kCanonicalOff[3],
                                               f->prefill_inter_dev,
                                               ERGO_HIDDEN_SIZE,
                                               ERGO_MOE_INTERMEDIATE_SIZE, false, stream)) {
                snprintf(error, error_size, "R1 local NVMe decode GEMV failed");
                return false;
            }
        } else {
            if (!k3_rocm_gather_rows_bf16(f->prefill_gather_dev, f->normed_bf16_dev,
                                          f->prefill_tok_ids_dev + roff,
                                          cnt, ERGO_HIDDEN_SIZE, stream) ||
                !mxfp4_dispatch(f, f->prefill_inter_dev,
                                dst_expert + kCanonicalOff[0], dst_expert + kCanonicalOff[1],
                                f->prefill_gather_dev, cnt,
                                ERGO_MOE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE) ||
                !ergo_rocm_relu2_bf16(f->prefill_inter_dev, f->prefill_inter_dev,
                                      (uint64_t)cnt * ERGO_MOE_INTERMEDIATE_SIZE, stream) ||
                !mxfp4_dispatch(f, dst_rows,
                                dst_expert + kCanonicalOff[2], dst_expert + kCanonicalOff[3],
                                f->prefill_inter_dev, cnt,
                                ERGO_HIDDEN_SIZE, ERGO_MOE_INTERMEDIATE_SIZE)) {
                snprintf(error, error_size, "R1 local NVMe prefill GEMM failed");
                return false;
            }
        }
        if (hipEventRecord(f->io_slot_done[s], stream) != hipSuccess) {
            snprintf(error, error_size, "R1 io_slot_done record failed");
            return false;
        }
        slot_has_event[s] = true;
        inflight--;
        done_j++;
        while (next_j < num_tasks && inflight < qd) {
            if (!submit_one()) return false;
        }
        return true;
    };

    while (next_j < num_tasks && inflight < qd) {
        if (!submit_one()) { drain_ignore(); return false; }
    }
    while (done_j < num_tasks) {
        if (k3_io_uring_outstanding(f->mzg2_ring) > 0u) {
            k3_io_completion comps[kR1IoSlots];
            uint16_t got = 0u;
            if (!k3_io_uring_wait(f->mzg2_ring, comps, kR1IoSlots, &got, error, error_size)) {
                drain_ignore();
                return false;
            }
            for (uint16_t ci = 0u; ci < got; ++ci) {
                const uint32_t ji = (uint32_t)(comps[ci].user_data >> 8u);
                const uint32_t s = (uint32_t)(comps[ci].user_data & 0xffu);
                const uint32_t exp = (f->mzg2_ring2 && spans[ji].mirror_fd >= 0 && spans[ji].split_bytes > 0u)
                                         ? spans[ji].split_bytes
                                         : spans[ji].bytes;
                if (comps[ci].result < 0 || (uint32_t)comps[ci].result < exp) {
                    snprintf(error, error_size, "R1 MZG2 drive0 short read res=%d exp=%u", comps[ci].result, exp);
                    drain_ignore();
                    return false;
                }
                if (--slot_parts_left[s] == 0u) {
                    if (!launch_slot(ji, s)) { drain_ignore(); return false; }
                }
            }
        }
        if (f->mzg2_ring2 && k3_io_uring_outstanding(f->mzg2_ring2) > 0u) {
            k3_io_completion comps[kR1IoSlots];
            uint16_t got = 0u;
            if (!k3_io_uring_wait(f->mzg2_ring2, comps, kR1IoSlots, &got, error, error_size)) {
                drain_ignore();
                return false;
            }
            for (uint16_t ci = 0u; ci < got; ++ci) {
                const uint32_t ji = (uint32_t)(comps[ci].user_data >> 8u);
                const uint32_t s = (uint32_t)(comps[ci].user_data & 0xffu);
                const uint32_t exp = spans[ji].bytes - spans[ji].split_bytes;
                if (comps[ci].result < 0 || (uint32_t)comps[ci].result < exp) {
                    snprintf(error, error_size, "R1 MZG2 drive1 short read res=%d exp=%u", comps[ci].result, exp);
                    drain_ignore();
                    return false;
                }
                if (--slot_parts_left[s] == 0u) {
                    if (!launch_slot(ji, s)) { drain_ignore(); return false; }
                }
            }
        }
    }
    for (uint32_t s = 0u; s < kR1IoSlots; ++s) {
        if (slot_has_event[s]) {
            if (hipEventSynchronize(f->io_slot_done[s]) != hipSuccess) {
                snprintf(error, error_size, "R1 final NVMe slot sync failed");
                return false;
            }
            if (f->io_err_host[s] != 0u) {
                snprintf(error, error_size, "R1 MZG2 decode integrity error flags=0x%x", f->io_err_host[s]);
                return false;
            }
        }
    }
    return true;
}

bool run_step(FollowerState *f, int fd0, const ergo_tp_msg_hdr &start_hdr, char *error, size_t error_size)
{
    const uint64_t start_pos = start_hdr.arg0;
    const uint32_t num_tokens = start_hdr.arg1;
    const bool compute_logits = (start_hdr.flags & ERGO_TP_STEP_FLAG_WANT_LOGITS) != 0u;
    const bool all_logits = (start_hdr.flags & ERGO_TP_STEP_FLAG_ALL_LOGITS) != 0u;
    if (num_tokens == 0u || num_tokens > f->chunk_tokens ||
        start_pos + num_tokens > f->max_context ||
        (all_logits && num_tokens > ERGO_SPEC_MAX_BATCH)) {
        snprintf(error, error_size, "bad STEP_START pos=%llu tok=%u flags=0x%x",
                 (unsigned long long)start_pos, num_tokens, start_hdr.flags);
        return false;
    }

    /* For speculative verification, snapshot overwritten SWA ring slots before layers run. */
    if (all_logits) {
        if (!f->spec_swa_k) {
            const size_t swa_elems = (size_t)48u * ERGO_SPEC_MAX_BATCH * kR1KVStride;
            f->spec_swa_k = (uint16_t *)malloc(swa_elems * sizeof(uint16_t));
            f->spec_swa_v = (uint16_t *)malloc(swa_elems * sizeof(uint16_t));
            if (!f->spec_swa_k || !f->spec_swa_v ||
                hipHostMalloc(&f->spec_logits_host,
                              (size_t)ERGO_SPEC_MAX_BATCH * kR1Vocab * sizeof(float),
                              hipHostMallocMapped) != hipSuccess ||
                hipHostGetDevicePointer((void **)&f->spec_logits_dev,
                                        f->spec_logits_host, 0) != hipSuccess) {
                snprintf(error, error_size, "R1 OOM allocating speculative verify buffers");
                return false;
            }
        }
        size_t swa_idx = 0u;
        for (uint32_t l = 0u; l < f->active_layers; ++l) {
            if (ergo_layer_is_global(l)) continue;
            uint16_t *dk = f->spec_swa_k + swa_idx * ERGO_SPEC_MAX_BATCH * kR1KVStride;
            uint16_t *dv = f->spec_swa_v + swa_idx * ERGO_SPEC_MAX_BATCH * kR1KVStride;
            for (uint32_t t = 0u; t < num_tokens; ++t) {
                const uint64_t slot = (start_pos + t) % (uint64_t)f->kv_cap[l];
                memcpy(dk + (size_t)t * kR1KVStride,
                       f->kv_k_host[l] + slot * kR1KVStride,
                       (size_t)kR1KVStride * sizeof(uint16_t));
                memcpy(dv + (size_t)t * kR1KVStride,
                       f->kv_v_host[l] + slot * kR1KVStride,
                       (size_t)kR1KVStride * sizeof(uint16_t));
            }
            swa_idx++;
        }
    }

    /* Receive initial hidden_f32 [num_tokens, 8192] zero-copy into HIP-mapped unified RAM. */
    const size_t hidden_bytes = (size_t)num_tokens * ERGO_HIDDEN_SIZE * sizeof(float);
    const size_t bf16_bytes = (size_t)num_tokens * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
    if (!ergo_tp_recv_all(fd0, f->hidden_host, hidden_bytes, error, error_size)) {
        return false;
    }

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        ergo_rope_cos_sin(f->rope_cos_host + (size_t)t * (ERGO_HEAD_DIM / 2u),
                          f->rope_sin_host + (size_t)t * (ERGO_HEAD_DIM / 2u),
                          f->rope_inv_freq, start_pos + (uint64_t)t);
    }

    ergo_tp_moe_task tasks[ERGO_ROUTED_EXPERTS_PER_LAYER];
    for (uint32_t layer = 0u; layer < f->active_layers; ++layer) {
        const R1LayerWeights *lw = &f->layers[layer];
        const bool is_global = ergo_layer_is_global(layer);
        const bool apply_rope = ergo_layer_uses_rope(layer);
        const uint32_t kv_cap = f->kv_cap[layer];

        /* 1. Attention (local 32 Q / 4 KV heads). */
        if (!ergo_rocm_rmsnorm_f32_to_bf16(f->normed_bf16_dev, f->hidden_dev,
                                           lw->attn_pre_norm, num_tokens,
                                           ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                                           f->main_stream) ||
            !static_proj(f, f->qkv_dev, lw->wqkv, lw->wqkv_q8, lw->wqkv_s,
                         f->normed_bf16_dev, num_tokens, kR1QKVWidth, ERGO_HIDDEN_SIZE) ||
            !ergo_rocm_qkv_norm_rope_tp(f->q_dev, f->k_chunk_dev, f->v_chunk_dev,
                                        f->qkv_dev, lw->q_norm, lw->k_norm,
                                        f->rope_cos_dev, f->rope_sin_dev,
                                        apply_rope, num_tokens, kR1QHeads, kR1KVHeads,
                                        (float)ERGO_RMS_NORM_EPS, f->main_stream)) {
            snprintf(error, error_size, "R1 layer-%u QKV failed", layer);
            return false;
        }
        bool attn_ok = (num_tokens == 1u)
            ? ergo_rocm_attention_decode_tp(f->attn_out_dev, f->q_dev,
                                            f->kv_k_dev[layer], f->kv_v_dev[layer],
                                            f->k_chunk_dev, f->v_chunk_dev,
                                            f->attn_scores_dev, kv_cap,
                                            kR1QHeads, kR1KVHeads, is_global,
                                            start_pos, f->main_stream)
            : ergo_rocm_attention_prefill_tp(f->attn_out_dev, f->q_dev,
                                             f->kv_k_dev[layer], f->kv_v_dev[layer],
                                             f->k_chunk_dev, f->v_chunk_dev,
                                             f->attn_scores_dev, f->attn_scores_floats,
                                             kv_cap, kR1QHeads, kR1KVHeads, is_global,
                                             start_pos, num_tokens, f->main_stream);
        if (!attn_ok ||
            !ergo_rocm_kv_write_chunk_tp(f->kv_k_dev[layer], f->kv_v_dev[layer],
                                         f->k_chunk_dev, f->v_chunk_dev, kv_cap,
                                         kR1KVHeads, is_global, start_pos, num_tokens,
                                         f->main_stream) ||
            !static_proj(f, f->wire_send_bf16_dev, lw->wo, lw->wo_q8, lw->wo_s,
                         f->attn_out_dev, num_tokens, ERGO_HIDDEN_SIZE, kR1QStride) ||
            hipStreamSynchronize(f->main_stream) != hipSuccess) {
            snprintf(error, error_size, "R1 layer-%u attention/wo failed", layer);
            return false;
        }

        /* WO all-reduce exchange on link0 (zero-copy unified RAM!). */
        if (!ergo_tp_exchange_fd(fd0, f->wire_send_bf16_host, f->wire_recv_bf16_host,
                                 bf16_bytes, error, error_size)) {
            return false;
        }
        if (!ergo_rocm_add_post_norm_residual_blend(f->hidden_dev, f->wire_send_bf16_dev,
                                                    f->wire_recv_bf16_dev,
                                                    lw->attn_post_norm, lw->attn_branch_coeff,
                                                    lw->attn_residual_coeff, num_tokens,
                                                    ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                                                    f->main_stream) ||
            !ergo_rocm_rmsnorm_f32_to_bf16(f->normed_bf16_dev, f->hidden_dev,
                                           lw->ffn_pre_norm, num_tokens,
                                           ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                                           f->main_stream)) {
            snprintf(error, error_size, "R1 layer-%u post-attn failed", layer);
            return false;
        }

        /* 2. FFN block */
        if (ergo_layer_is_dense(layer)) {
            if (!static_proj(f, f->dense_inter_dev, lw->dense_up, lw->dense_up_q8, lw->dense_up_s,
                             f->normed_bf16_dev, num_tokens, kR1DenseInter, ERGO_HIDDEN_SIZE) ||
                !ergo_rocm_relu2_bf16(f->dense_inter_dev, f->dense_inter_dev,
                                      (uint64_t)num_tokens * kR1DenseInter, f->main_stream) ||
                !static_proj(f, f->wire_send_bf16_dev, lw->dense_down, lw->dense_down_q8, lw->dense_down_s,
                             f->dense_inter_dev, num_tokens, ERGO_HIDDEN_SIZE, kR1DenseInter) ||
                hipStreamSynchronize(f->main_stream) != hipSuccess) {
                snprintf(error, error_size, "R1 layer-0 dense failed");
                return false;
            }
            if (!ergo_tp_exchange_fd(fd0, f->wire_send_bf16_host, f->wire_recv_bf16_host,
                                     bf16_bytes, error, error_size)) {
                return false;
            }
            if (!ergo_rocm_add_post_norm_residual_blend(f->hidden_dev, f->wire_send_bf16_dev,
                                                        f->wire_recv_bf16_dev,
                                                        lw->ffn_post_norm, lw->ffn_branch_coeff,
                                                        lw->ffn_residual_coeff, num_tokens,
                                                        ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                                                        f->main_stream)) {
                snprintf(error, error_size, "R1 layer-0 post-dense failed");
                return false;
            }
        } else {
            /* Record ffn_ready_event so expert_stream can run remote_hits in parallel
             * with shared_r1 on main_stream once MOE_DISPATCH arrives! */
            if (hipEventRecord(f->ffn_ready_event, f->main_stream) != hipSuccess) {
                snprintf(error, error_size, "R1 layer-%u ffn_ready event failed", layer);
                return false;
            }
            /* Overlap shared_r1 launch immediately BEFORE blocking on MOE_DISPATCH! */
            if (!static_proj(f, f->shared_inter_dev, lw->shared_up, lw->shared_up_q8, lw->shared_up_s,
                             f->normed_bf16_dev, num_tokens, kR1SharedInter, ERGO_HIDDEN_SIZE) ||
                !ergo_rocm_relu2_bf16(f->shared_inter_dev, f->shared_inter_dev,
                                      (uint64_t)num_tokens * kR1SharedInter, f->main_stream) ||
                !static_proj(f, f->wire_send_bf16_dev, lw->shared_down, lw->shared_down_q8, lw->shared_down_s,
                             f->shared_inter_dev, num_tokens, ERGO_HIDDEN_SIZE, kR1SharedInter)) {
                snprintf(error, error_size, "R1 layer-%u shared_r1 launch failed", layer);
                return false;
            }

            ergo_tp_msg_hdr mhdr;
            if (!ergo_tp_recv_all(fd0, &mhdr, sizeof(mhdr), error, error_size)) {
                return false;
            }
            if (mhdr.cmd == ERGO_TP_CMD_STEP_ABORT) {
                (void)hipStreamSynchronize(f->main_stream);
                return true; /* Clean abort requested by Rank 0 */
            }
            if (mhdr.cmd != ERGO_TP_CMD_MOE_DISPATCH || mhdr.arg0 != layer) {
                snprintf(error, error_size, "R1 expected MOE_DISPATCH layer=%u got cmd=%u arg0=%llu",
                         layer, mhdr.cmd, (unsigned long long)mhdr.arg0);
                return false;
            }
            const uint32_t num_exp = mhdr.arg1;
            const uint32_t total_rows = mhdr.arg2;
            if (num_exp > ERGO_ROUTED_EXPERTS_PER_LAYER ||
                total_rows > num_tokens * ERGO_EXPERTS_PER_TOKEN) {
                snprintf(error, error_size, "R1 bad MOE_DISPATCH exp=%u rows=%u", num_exp, total_rows);
                return false;
            }
            bool used_expert_stream = false;
            if (num_exp > 0u) {
                if (!ergo_tp_recv_all(fd0, tasks, (size_t)num_exp * sizeof(ergo_tp_moe_task),
                                      error, error_size)) {
                    return false;
                }
                if (num_tokens > 1u && total_rows > 0u) {
                    if (!ergo_tp_recv_all(fd0, f->prefill_tok_ids_host,
                                          (size_t)total_rows * sizeof(uint32_t),
                                          error, error_size)) {
                        return false;
                    }
                }
                if (num_tokens == 1u) {
                    if (hipStreamWaitEvent(f->expert_stream, f->ffn_ready_event, 0u) != hipSuccess) {
                        snprintf(error, error_size, "R1 layer-%u expert_stream wait failed", layer);
                        return false;
                    }
                    used_expert_stream = true;
                }
                ergo_tp_moe_task nvme_tasks[ERGO_ROUTED_EXPERTS_PER_LAYER];
                uint32_t nvme_row_offs[ERGO_ROUTED_EXPERTS_PER_LAYER];
                uint32_t nvme_n = 0u;
                uint32_t row_off = 0u;
                for (uint32_t ei = 0u; ei < num_exp; ++ei) {
                    const uint32_t cnt = tasks[ei].row_count;
                    if (row_off + cnt > total_rows) {
                        snprintf(error, error_size, "R1 invalid task cnt=%u row_off=%u total=%u",
                                 cnt, row_off, total_rows);
                        return false;
                    }
                    if ((tasks[ei].flags & ERGO_TP_MOE_TASK_LOCAL_NVME) != 0u) {
                        nvme_tasks[nvme_n] = tasks[ei];
                        nvme_row_offs[nvme_n] = row_off;
                        nvme_n++;
                        row_off += cnt;
                        continue;
                    }
                    const uint32_t slot = tasks[ei].sparky_slot;
                    if (slot >= f->r1_total_slots) {
                        snprintf(error, error_size, "R1 invalid task slot=%u cnt=%u", slot, cnt);
                        return false;
                    }
                    const uint8_t *sptr = r1_slot_dev_ptr(f, slot);
                    uint16_t *dst_rows = f->moe_send_bf16_dev + (size_t)row_off * ERGO_HIDDEN_SIZE;
                    if (num_tokens == 1u) {
                        if (!ergo_rocm_mxfp4_gemv_bf16_opt(f->prefill_inter_dev,
                                                           sptr + kCanonicalOff[0],
                                                           sptr + kCanonicalOff[1],
                                                           f->normed_bf16_dev,
                                                           ERGO_MOE_INTERMEDIATE_SIZE,
                                                           ERGO_HIDDEN_SIZE, true,
                                                           f->expert_stream) ||
                            !ergo_rocm_mxfp4_gemv_bf16_opt(dst_rows,
                                                           sptr + kCanonicalOff[2],
                                                           sptr + kCanonicalOff[3],
                                                           f->prefill_inter_dev,
                                                           ERGO_HIDDEN_SIZE,
                                                           ERGO_MOE_INTERMEDIATE_SIZE, false,
                                                           f->expert_stream)) {
                            snprintf(error, error_size, "R1 decode expert launch failed");
                            return false;
                        }
                    } else {
                        if (!k3_rocm_gather_rows_bf16(f->prefill_gather_dev, f->normed_bf16_dev,
                                                      f->prefill_tok_ids_dev + row_off,
                                                      cnt, ERGO_HIDDEN_SIZE, f->main_stream) ||
                            !mxfp4_dispatch(f, f->prefill_inter_dev,
                                            sptr + kCanonicalOff[0], sptr + kCanonicalOff[1],
                                            f->prefill_gather_dev, cnt,
                                            ERGO_MOE_INTERMEDIATE_SIZE, ERGO_HIDDEN_SIZE) ||
                            !ergo_rocm_relu2_bf16(f->prefill_inter_dev, f->prefill_inter_dev,
                                                  (uint64_t)cnt * ERGO_MOE_INTERMEDIATE_SIZE,
                                                  f->main_stream) ||
                            !mxfp4_dispatch(f, dst_rows,
                                            sptr + kCanonicalOff[2], sptr + kCanonicalOff[3],
                                            f->prefill_inter_dev, cnt,
                                            ERGO_HIDDEN_SIZE, ERGO_MOE_INTERMEDIATE_SIZE)) {
                            snprintf(error, error_size, "R1 prefill expert launch failed");
                            return false;
                        }
                    }
                    row_off += cnt;
                }
                if (nvme_n > 0u) {
                    hipStream_t nstream = (num_tokens == 1u) ? f->expert_stream : f->main_stream;
                    if (!run_local_nvme_tasks(f, layer, num_tokens, nvme_tasks, nvme_row_offs,
                                              nvme_n, nstream, error, error_size)) {
                        return false;
                    }
                }
            }
            if (used_expert_stream) {
                if (hipEventRecord(f->expert_done_event, f->expert_stream) != hipSuccess ||
                    hipStreamWaitEvent(f->main_stream, f->expert_done_event, 0u) != hipSuccess) {
                    snprintf(error, error_size, "R1 layer-%u expert_done handoff failed", layer);
                    return false;
                }
            }
            if (hipStreamSynchronize(f->main_stream) != hipSuccess) {
                snprintf(error, error_size, "R1 layer-%u MoE sync failed", layer);
                return false;
            }
            /* Coalesced single sendmsg of shared_r1 + Sparky routed expert rows! */
            const size_t moe_bytes = (size_t)total_rows * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
            if (!ergo_tp_send_two(fd0, f->wire_send_bf16_host, bf16_bytes,
                                  f->moe_send_bf16_host, moe_bytes, error, error_size)) {
                return false;
            }
            /* Receive layer status + authoritative post-MoE hidden_f32 from Rank 0. */
            uint32_t layer_status = 0u;
            if (!ergo_tp_recv_all(fd0, &layer_status, sizeof(layer_status), error, error_size)) {
                return false;
            }
            if (layer_status != 0u) {
                return true; /* Rank 0 aborted step cleanly */
            }
            if (!ergo_tp_recv_all(fd0, f->hidden_host, hidden_bytes, error, error_size)) {
                return false;
            }
        }
    }

    /* 3. Optional final LM head (upper 131,072 vocab rows). */
    if (compute_logits && f->lm_head_dev && f->final_norm_dev) {
        if (all_logits) {
            if (!ergo_rocm_rmsnorm_f32_to_bf16(f->normed_bf16_dev, f->hidden_dev,
                                               f->final_norm_dev, num_tokens,
                                               ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                                               f->main_stream) ||
                !k3_rocm_bf16_gemm_f32(f->spec_logits_dev, f->lm_head_dev,
                                       f->normed_bf16_dev, num_tokens,
                                       kR1Vocab, ERGO_HIDDEN_SIZE, f->main_stream) ||
                hipStreamSynchronize(f->main_stream) != hipSuccess) {
                snprintf(error, error_size, "R1 batched spec lm_head failed");
                return false;
            }
            if (!ergo_tp_send_all(fd0, f->spec_logits_host,
                                  (size_t)num_tokens * kR1Vocab * sizeof(float),
                                  error, error_size)) {
                return false;
            }
        } else {
            const float *last_h = f->hidden_dev + (size_t)(num_tokens - 1u) * ERGO_HIDDEN_SIZE;
            if (!ergo_rocm_rmsnorm_f32_to_bf16(f->normed_bf16_dev, last_h, f->final_norm_dev,
                                               1u, ERGO_HIDDEN_SIZE, (float)ERGO_RMS_NORM_EPS,
                                               f->main_stream) ||
                !k3_rocm_bf16_gemv_f32(f->logits_dev, f->lm_head_dev, f->normed_bf16_dev,
                                       kR1Vocab, ERGO_HIDDEN_SIZE, f->main_stream) ||
                hipStreamSynchronize(f->main_stream) != hipSuccess) {
                snprintf(error, error_size, "R1 final lm_head failed");
                return false;
            }
            if (!ergo_tp_send_all(fd0, f->logits_host, (size_t)kR1Vocab * sizeof(float),
                                  error, error_size)) {
                return false;
            }
        }
    }

    /* 4. Atomic step commit / partial speculative rollback / abort from Rank 0. */
    ergo_tp_msg_hdr end_hdr;
    if (!ergo_tp_recv_all(fd0, &end_hdr, sizeof(end_hdr), error, error_size)) {
        return false;
    }
    if (end_hdr.cmd == ERGO_TP_CMD_STEP_COMMIT) {
        if (all_logits && end_hdr.arg0 < start_pos + num_tokens) {
            const uint32_t keep = (end_hdr.arg0 >= start_pos)
                                      ? (uint32_t)(end_hdr.arg0 - start_pos)
                                      : 0u;
            size_t swa_idx = 0u;
            for (uint32_t l = 0u; l < f->active_layers; ++l) {
                if (ergo_layer_is_global(l)) continue;
                const uint16_t *sk = f->spec_swa_k + swa_idx * ERGO_SPEC_MAX_BATCH * kR1KVStride;
                const uint16_t *sv = f->spec_swa_v + swa_idx * ERGO_SPEC_MAX_BATCH * kR1KVStride;
                for (uint32_t t = keep; t < num_tokens; ++t) {
                    const uint64_t slot = (start_pos + t) % (uint64_t)f->kv_cap[l];
                    memcpy(f->kv_k_host[l] + slot * kR1KVStride,
                           sk + (size_t)t * kR1KVStride,
                           (size_t)kR1KVStride * sizeof(uint16_t));
                    memcpy(f->kv_v_host[l] + slot * kR1KVStride,
                           sv + (size_t)t * kR1KVStride,
                           (size_t)kR1KVStride * sizeof(uint16_t));
                }
                swa_idx++;
            }
        }
        f->committed_len = end_hdr.arg0;
    }
    return true;
}

void destroy_follower(FollowerState *f)
{
    if (!f) return;
    if (f->main_stream) (void)hipStreamSynchronize(f->main_stream);
    if (f->expert_stream) (void)hipStreamSynchronize(f->expert_stream);
    if (f->fill_stream) (void)hipStreamSynchronize(f->fill_stream);
    for (uint32_t l = 0u; l < ERGO_LAYER_COUNT; ++l) {
        R1LayerWeights *lw = &f->layers[l];
        (void)hipFree(lw->attn_pre_norm); (void)hipFree(lw->wqkv);
        (void)hipFree(lw->q_norm); (void)hipFree(lw->k_norm);
        (void)hipFree(lw->wo); (void)hipFree(lw->attn_post_norm);
        (void)hipFree(lw->attn_branch_coeff); (void)hipFree(lw->attn_residual_coeff);
        (void)hipFree(lw->ffn_pre_norm); (void)hipFree(lw->ffn_post_norm);
        (void)hipFree(lw->ffn_branch_coeff); (void)hipFree(lw->ffn_residual_coeff);
        (void)hipFree(lw->dense_up); (void)hipFree(lw->dense_down);
        (void)hipFree(lw->shared_up); (void)hipFree(lw->shared_down);
        (void)hipFree(lw->wqkv_q8); (void)hipFree(lw->wqkv_s);
        (void)hipFree(lw->wo_q8); (void)hipFree(lw->wo_s);
        (void)hipFree(lw->dense_up_q8); (void)hipFree(lw->dense_up_s);
        (void)hipFree(lw->dense_down_q8); (void)hipFree(lw->dense_down_s);
        (void)hipFree(lw->shared_up_q8); (void)hipFree(lw->shared_up_s);
        (void)hipFree(lw->shared_down_q8); (void)hipFree(lw->shared_down_s);
        if (f->kv_k_host[l]) (void)hipHostFree(f->kv_k_host[l]);
        if (f->kv_v_host[l]) (void)hipHostFree(f->kv_v_host[l]);
    }
    for (uint32_t c = 0u; c < f->cache_chunk_count; ++c) {
        (void)hipFree(f->cache_chunks[c]);
    }
    (void)hipFree(f->final_norm_dev);
    (void)hipFree(f->lm_head_dev);
    if (f->hidden_host) (void)hipHostFree(f->hidden_host);
    (void)hipFree(f->normed_bf16_dev);
    (void)hipFree(f->qkv_dev);
    (void)hipFree(f->q_dev);
    (void)hipFree(f->k_chunk_dev);
    (void)hipFree(f->v_chunk_dev);
    (void)hipFree(f->attn_out_dev);
    (void)hipFree(f->branch_out_dev);
    (void)hipFree(f->attn_scores_dev);
    if (f->wire_send_bf16_host) (void)hipHostFree(f->wire_send_bf16_host);
    if (f->wire_recv_bf16_host) (void)hipHostFree(f->wire_recv_bf16_host);
    if (f->moe_send_bf16_host) (void)hipHostFree(f->moe_send_bf16_host);
    if (f->rope_cos_host) (void)hipHostFree(f->rope_cos_host);
    if (f->rope_sin_host) (void)hipHostFree(f->rope_sin_host);
    (void)hipFree(f->dense_inter_dev);
    (void)hipFree(f->shared_inter_dev);
    if (f->prefill_tok_ids_host) (void)hipHostFree(f->prefill_tok_ids_host);
    (void)hipFree(f->prefill_gather_dev);
    (void)hipFree(f->prefill_inter_dev);
    if (f->logits_host) (void)hipHostFree(f->logits_host);
    if (f->spec_logits_host) (void)hipHostFree(f->spec_logits_host);
    free(f->spec_swa_k);
    free(f->spec_swa_v);
    free(f->fill_stage_host); (void)hipFree(f->fill_stage_dev);
    if (f->fill_err_host) (void)hipHostFree(f->fill_err_host);
    k3_io_uring_destroy(f->mzg2_ring2);
    k3_io_uring_destroy(f->mzg2_ring);
    if (f->mzg2_store) ergo_mzg2_store_destroy(f->mzg2_store);
    for (uint32_t s = 0u; s < kR1IoSlots; ++s) {
        if (f->io_stage_host[s]) (void)hipHostFree(f->io_stage_host[s]);
        if (f->io_temp_dev[s]) (void)hipFree(f->io_temp_dev[s]);
        if (f->io_slot_done[s]) (void)hipEventDestroy(f->io_slot_done[s]);
    }
    if (f->io_err_host) (void)hipHostFree(f->io_err_host);
    if (f->ffn_ready_event) (void)hipEventDestroy(f->ffn_ready_event);
    if (f->expert_done_event) (void)hipEventDestroy(f->expert_done_event);
    if (f->main_stream) (void)hipStreamDestroy(f->main_stream);
    if (f->expert_stream) (void)hipStreamDestroy(f->expert_stream);
    if (f->fill_stream) (void)hipStreamDestroy(f->fill_stream);
    if (f->st_opened) k3_st_model_close(&f->st_model);
    free(f);
}

void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s --r1-dir DIR --bind0 IP:PORT [--bind1 IP:PORT]\n"
            "  [--mzg2-dir DIR] [--max-layers N] [--context N] [--chunk N]\n"
            "  [--r1-slots-per-layer N | --r1-total-slots N]\n"
            "  [--static-q8] [--exact-mxfp4-prefill] [--no-pre-touch] [--once]\n",
            prog);
}

}  // namespace

int main(int argc, char **argv)
{
    const char *r1_dir = NULL;
    const char *mzg2_dir = NULL;
    const char *mzg2_dir2 = NULL;
    uint32_t mzg2_split_pct = 80u; /* Default 80/20 for Sparky 9100 PRO + YMTC */
    const char *mzg2_sha256 = NULL;
    const char *bind0 = NULL;
    const char *bind1 = NULL;
    uint32_t max_layers = ERGO_LAYER_COUNT;
    uint64_t max_context = 65536u;
    uint32_t chunk_tokens = 512u;
    uint32_t r1_slots_per_layer = 46u;
    uint32_t r1_total_slots_override = 0u;
    bool static_q8 = false;
    bool exact_mxfp4_prefill = false;
    bool pre_touch = true;
    bool once = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--r1-dir") == 0 && i + 1 < argc) r1_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--mzg2-split-pct") == 0 && i + 1 < argc) mzg2_split_pct = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--mzg2-manifest-sha256") == 0 && i + 1 < argc) mzg2_sha256 = argv[++i];
        else if (strcmp(argv[i], "--bind0") == 0 && i + 1 < argc) bind0 = argv[++i];
        else if (strcmp(argv[i], "--bind1") == 0 && i + 1 < argc) bind1 = argv[++i];
        else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) max_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--context") == 0 && i + 1 < argc) max_context = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) chunk_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--r1-slots-per-layer") == 0 && i + 1 < argc) r1_slots_per_layer = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--r1-total-slots") == 0 && i + 1 < argc) r1_total_slots_override = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--static-q8") == 0) static_q8 = true;
        else if (strcmp(argv[i], "--exact-mxfp4-prefill") == 0) exact_mxfp4_prefill = true;
        else if (strcmp(argv[i], "--no-pre-touch") == 0) pre_touch = false;
        else if (strcmp(argv[i], "--once") == 0) once = true;
        else { usage(argv[0]); return 1; }
    }
    if (!r1_dir || !bind0 || max_layers == 0u || max_layers > ERGO_LAYER_COUNT) {
        usage(argv[0]);
        return 1;
    }

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);

    char h0[64], h1[64], err[512];
    uint16_t p0 = 0u, p1 = 0u;
    if (!ergo_tp_parse_endpoint(bind0, ERGO_TP_DEFAULT_PORT0, h0, sizeof(h0), &p0)) {
        fprintf(stderr, "invalid --bind0: %s\n", bind0);
        return 1;
    }
    if (bind1 && !ergo_tp_parse_endpoint(bind1, ERGO_TP_DEFAULT_PORT1, h1, sizeof(h1), &p1)) {
        fprintf(stderr, "invalid --bind1: %s\n", bind1);
        return 1;
    }

    FollowerState *f = (FollowerState *)calloc(1u, sizeof(FollowerState));
    f->active_layers = max_layers;
    f->moe_layers = (max_layers > 1u) ? (max_layers - 1u) : 0u;
    f->max_context = max_context;
    f->chunk_tokens = chunk_tokens;
    f->static_q8 = static_q8;
    f->exact_mxfp4_prefill = exact_mxfp4_prefill;
    f->r1_total_slots = r1_total_slots_override > 0u
                            ? r1_total_slots_override
                            : (f->moe_layers * r1_slots_per_layer);
    ergo_rope_inv_freq(f->rope_inv_freq);

    /* Validate config.json and compute model_sha256. */
    char cfg_path[1024], st_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", r1_dir);
    snprintf(st_path, sizeof(st_path), "%s/model-static-r1.safetensors", r1_dir);
    if (!ergo_config_validate_file(r1_dir, err, sizeof(err)) ||
        !k3_sha256_file_digest(cfg_path, f->model_sha256, err, sizeof(err))) {
        fprintf(stderr, "[ergo-r1] config error: %s\n", err);
        destroy_follower(f);
        return 1;
    }
    if (!k3_st_model_open_file(&f->st_model, st_path, err, sizeof(err))) {
        fprintf(stderr, "[ergo-r1] open static error: %s\n", err);
        destroy_follower(f);
        return 1;
    }
    f->st_opened = true;

    if (hipStreamCreate(&f->main_stream) != hipSuccess ||
        hipStreamCreate(&f->expert_stream) != hipSuccess ||
        hipStreamCreate(&f->fill_stream) != hipSuccess ||
        hipEventCreateWithFlags(&f->ffn_ready_event, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&f->expert_done_event, hipEventDisableTiming) != hipSuccess) {
        fprintf(stderr, "[ergo-r1] HIP stream create failed\n");
        destroy_follower(f);
        return 1;
    }

    fprintf(stderr, "[ergo-r1] loading %u layers (%s, ctx=%llu, chunk=%u, r1_slots=%u)...\n",
            f->active_layers, f->static_q8 ? "Q8_128" : "BF16",
            (unsigned long long)f->max_context, f->chunk_tokens, f->r1_total_slots);

    /* Load norm.weight and output.weight (upper 131,072 rows). */
    if (k3_st_find(&f->st_model, "norm.weight")) {
        if (!upload_tensor(&f->st_model, "norm.weight", (void **)&f->final_norm_dev,
                           (size_t)ERGO_HIDDEN_SIZE * sizeof(float), err, sizeof(err))) {
            fprintf(stderr, "[ergo-r1] %s\n", err);
            destroy_follower(f);
            return 1;
        }
    }
    if (k3_st_find(&f->st_model, "output.weight")) {
        if (!upload_tensor(&f->st_model, "output.weight", (void **)&f->lm_head_dev,
                           (size_t)kR1Vocab * ERGO_HIDDEN_SIZE * sizeof(uint16_t), err, sizeof(err))) {
            fprintf(stderr, "[ergo-r1] %s\n", err);
            destroy_follower(f);
            return 1;
        }
    }

    uint16_t *q8_tmp = nullptr;
    if (f->static_q8) {
        const size_t max_proj = (size_t)kR1DenseInter * ERGO_HIDDEN_SIZE * sizeof(uint16_t);
        if (hipMalloc(&q8_tmp, max_proj) != hipSuccess) {
            fprintf(stderr, "[ergo-r1] hipMalloc q8_tmp failed\n");
            destroy_follower(f);
            return 1;
        }
    }

    const size_t h_f32 = (size_t)ERGO_HIDDEN_SIZE * sizeof(float);
    const size_t hd_f32 = (size_t)ERGO_HEAD_DIM * sizeof(float);
    for (uint32_t l = 0u; l < f->active_layers; ++l) {
        R1LayerWeights *lw = &f->layers[l];
        char name[192];
        snprintf(name, sizeof(name), "layers.%u.attention_norm.weight", l);
        if (!upload_tensor(&f->st_model, name, (void **)&lw->attn_pre_norm, h_f32, err, sizeof(err))) goto load_fail;
        snprintf(name, sizeof(name), "layers.%u.attention.wqkv.weight", l);
        if (!upload_static_proj(f, name, kR1QKVWidth, ERGO_HIDDEN_SIZE, &lw->wqkv, &lw->wqkv_q8, &lw->wqkv_s, q8_tmp, err, sizeof(err))) goto load_fail;
        snprintf(name, sizeof(name), "layers.%u.attention.q_norm.weight", l);
        if (!upload_tensor(&f->st_model, name, (void **)&lw->q_norm, hd_f32, err, sizeof(err))) goto load_fail;
        snprintf(name, sizeof(name), "layers.%u.attention.k_norm.weight", l);
        if (!upload_tensor(&f->st_model, name, (void **)&lw->k_norm, hd_f32, err, sizeof(err))) goto load_fail;
        snprintf(name, sizeof(name), "layers.%u.attention.wo.weight", l);
        if (!upload_static_proj(f, name, ERGO_HIDDEN_SIZE, kR1QStride, &lw->wo, &lw->wo_q8, &lw->wo_s, q8_tmp, err, sizeof(err))) goto load_fail;
        snprintf(name, sizeof(name), "layers.%u.post_attention_norm.weight", l);
        if (!upload_tensor(&f->st_model, name, (void **)&lw->attn_post_norm, h_f32, err, sizeof(err))) goto load_fail;
        snprintf(name, sizeof(name), "layers.%u.post_attention_residual.scale", l);
        if (!upload_residual_gate(&f->st_model, name, &lw->attn_branch_coeff, &lw->attn_residual_coeff, err, sizeof(err))) goto load_fail;
        snprintf(name, sizeof(name), "layers.%u.ffn_norm.weight", l);
        if (!upload_tensor(&f->st_model, name, (void **)&lw->ffn_pre_norm, h_f32, err, sizeof(err))) goto load_fail;

        if (ergo_layer_is_dense(l)) {
            snprintf(name, sizeof(name), "layers.%u.post_ffn_norm.weight", l);
            if (!upload_tensor(&f->st_model, name, (void **)&lw->ffn_post_norm, h_f32, err, sizeof(err))) goto load_fail;
            snprintf(name, sizeof(name), "layers.%u.post_ffn_residual.scale", l);
            if (!upload_residual_gate(&f->st_model, name, &lw->ffn_branch_coeff, &lw->ffn_residual_coeff, err, sizeof(err))) goto load_fail;
            snprintf(name, sizeof(name), "layers.%u.feed_forward.up.weight", l);
            if (!upload_static_proj(f, name, kR1DenseInter, ERGO_HIDDEN_SIZE, &lw->dense_up, &lw->dense_up_q8, &lw->dense_up_s, q8_tmp, err, sizeof(err))) goto load_fail;
            snprintf(name, sizeof(name), "layers.%u.feed_forward.down.weight", l);
            if (!upload_static_proj(f, name, ERGO_HIDDEN_SIZE, kR1DenseInter, &lw->dense_down, &lw->dense_down_q8, &lw->dense_down_s, q8_tmp, err, sizeof(err))) goto load_fail;
        } else {
            snprintf(name, sizeof(name), "layers.%u.feed_forward.shared_up_proj", l);
            if (!upload_static_proj(f, name, kR1SharedInter, ERGO_HIDDEN_SIZE, &lw->shared_up, &lw->shared_up_q8, &lw->shared_up_s, q8_tmp, err, sizeof(err))) goto load_fail;
            snprintf(name, sizeof(name), "layers.%u.feed_forward.shared_down_proj", l);
            if (!upload_static_proj(f, name, ERGO_HIDDEN_SIZE, kR1SharedInter, &lw->shared_down, &lw->shared_down_q8, &lw->shared_down_s, q8_tmp, err, sizeof(err))) goto load_fail;
        }
#ifdef __linux__
        if ((l & 7u) == 7u && f->st_model.shards[0].fd >= 0) {
            (void)posix_fadvise(f->st_model.shards[0].fd, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
    }
    (void)hipFree(q8_tmp);
#ifdef __linux__
    if (f->st_model.shards[0].fd >= 0) {
        (void)posix_fadvise(f->st_model.shards[0].fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif

    /* Allocate 4-KV-head KV cache for active layers. */
    for (uint32_t l = 0u; l < f->active_layers; ++l) {
        const uint64_t cap = ergo_layer_is_global(l) ? f->max_context : (uint64_t)ERGO_LOCAL_WINDOW;
        f->kv_cap[l] = (uint32_t)cap;
        const size_t bytes = (size_t)cap * kR1KVStride * sizeof(uint16_t);
        if (hipHostMalloc(&f->kv_k_host[l], bytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer((void **)&f->kv_k_dev[l], f->kv_k_host[l], 0) != hipSuccess ||
            hipHostMalloc(&f->kv_v_host[l], bytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer((void **)&f->kv_v_dev[l], f->kv_v_host[l], 0) != hipSuccess) {
            fprintf(stderr, "[ergo-r1] KV alloc failed layer %u\n", l);
            destroy_follower(f);
            return 1;
        }
        if (pre_touch) {
            memset(f->kv_k_host[l], 0, bytes);
            memset(f->kv_v_host[l], 0, bytes);
        }
    }

    /* Allocate flat L2 expert cache pool in 64-slot chunks (~2.125 GiB each). */
    if (f->r1_total_slots > 0u) {
        const uint32_t nchunks = (f->r1_total_slots + kCacheChunkSlots - 1u) / kCacheChunkSlots;
        if (nchunks > kMaxCacheChunks) {
            fprintf(stderr, "[ergo-r1] too many R1 slots (%u)\n", f->r1_total_slots);
            destroy_follower(f);
            return 1;
        }
        for (uint32_t ci = 0u; ci < nchunks; ++ci) {
            const uint32_t rem = f->r1_total_slots - ci * kCacheChunkSlots;
            const uint32_t cnt = (rem < kCacheChunkSlots) ? rem : kCacheChunkSlots;
            const size_t bytes = (size_t)cnt * ERGO_EXPERT_TOTAL_BYTES;
            if (hipMalloc(&f->cache_chunks[ci], bytes) != hipSuccess) {
                fprintf(stderr, "[ergo-r1] L2 cache hipMalloc chunk %u (%zu B) failed\n", ci, bytes);
                destroy_follower(f);
                return 1;
            }
            f->cache_chunk_count = ci + 1u;
            if (pre_touch && hipMemset(f->cache_chunks[ci], 0, bytes) != hipSuccess) {
                fprintf(stderr, "[ergo-r1] L2 cache pre-touch chunk %u failed\n", ci);
                destroy_follower(f);
                return 1;
            }
        }
    }

    /* Allocate compute + wire scratch buffers. */
    {
        const uint32_t C = f->chunk_tokens;
        const uint64_t swa_f = (uint64_t)C * kR1QHeads * ERGO_LOCAL_WINDOW;
        const uint64_t glb_f = (uint64_t)kR1QHeads * f->max_context;
        f->attn_scores_floats = (swa_f > glb_f) ? swa_f : glb_f;
        if (f->attn_scores_floats < 4194304u) f->attn_scores_floats = 4194304u;

        bool ok = true;
        ok = ok && hipHostMalloc(&f->hidden_host, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(float), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->hidden_dev, f->hidden_host, 0) == hipSuccess;
        ok = ok && hipMalloc(&f->normed_bf16_dev, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->qkv_dev, (size_t)C * kR1QKVWidth * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->q_dev, (size_t)C * kR1QStride * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->k_chunk_dev, (size_t)C * kR1KVStride * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->v_chunk_dev, (size_t)C * kR1KVStride * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->attn_out_dev, (size_t)C * kR1QStride * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->branch_out_dev, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->attn_scores_dev, (size_t)f->attn_scores_floats * sizeof(float)) == hipSuccess;

        /* Zero-copy HIP-mapped unified RAM on gfx1151 APU (proven faster than explicit H2D/D2H!). */
        ok = ok && hipHostMalloc(&f->wire_send_bf16_host, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->wire_send_bf16_dev, f->wire_send_bf16_host, 0) == hipSuccess;
        ok = ok && hipHostMalloc(&f->wire_recv_bf16_host, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->wire_recv_bf16_dev, f->wire_recv_bf16_host, 0) == hipSuccess;
        ok = ok && hipHostMalloc(&f->moe_send_bf16_host, (size_t)C * ERGO_EXPERTS_PER_TOKEN * ERGO_HIDDEN_SIZE * sizeof(uint16_t), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->moe_send_bf16_dev, f->moe_send_bf16_host, 0) == hipSuccess;

        ok = ok && hipHostMalloc(&f->rope_cos_host, (size_t)C * (ERGO_HEAD_DIM / 2u) * sizeof(float), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->rope_cos_dev, f->rope_cos_host, 0) == hipSuccess;
        ok = ok && hipHostMalloc(&f->rope_sin_host, (size_t)C * (ERGO_HEAD_DIM / 2u) * sizeof(float), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->rope_sin_dev, f->rope_sin_host, 0) == hipSuccess;

        ok = ok && hipMalloc(&f->dense_inter_dev, (size_t)C * kR1DenseInter * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->shared_inter_dev, (size_t)C * kR1SharedInter * sizeof(uint16_t)) == hipSuccess;

        ok = ok && hipHostMalloc(&f->prefill_tok_ids_host, (size_t)C * ERGO_EXPERTS_PER_TOKEN * sizeof(uint32_t), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->prefill_tok_ids_dev, f->prefill_tok_ids_host, 0) == hipSuccess;
        ok = ok && hipMalloc(&f->prefill_gather_dev, (size_t)C * ERGO_HIDDEN_SIZE * sizeof(uint16_t)) == hipSuccess;
        ok = ok && hipMalloc(&f->prefill_inter_dev, (size_t)C * ERGO_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)) == hipSuccess;

        ok = ok && hipHostMalloc(&f->logits_host, (size_t)kR1Vocab * sizeof(float), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->logits_dev, f->logits_host, 0) == hipSuccess;

        f->fill_stage_host = malloc(kFillStageBytes);
        ok = ok && f->fill_stage_host != nullptr;
        ok = ok && hipMalloc(&f->fill_stage_dev, kFillStageBytes) == hipSuccess;
        ok = ok && hipHostMalloc(&f->fill_err_host, sizeof(uint32_t), hipHostMallocMapped) == hipSuccess;
        ok = ok && hipHostGetDevicePointer((void **)&f->fill_err_dev, f->fill_err_host, 0) == hipSuccess;

        if (!ok) {
            fprintf(stderr, "[ergo-r1] scratch allocation failed\n");
            destroy_follower(f);
            return 1;
        }
    }

    /* Optional local MZG2 NVMe store + QD2 O_DIRECT io_uring ring (Dual-NVMe TP=2+EP=2). */
    if (mzg2_dir) {
        char sha_hex[65];
        sha_hex[0] = '\0';
        if (mzg2_sha256) {
            snprintf(sha_hex, sizeof(sha_hex), "%s", mzg2_sha256);
        } else {
            /* Auto-read source_manifest_sha256 from sibling ../moonshine-bundle.json. */
            char bpath[4200];
            snprintf(bpath, sizeof(bpath), "%s/../moonshine-bundle.json", mzg2_dir);
            FILE *bf = fopen(bpath, "rb");
            if (bf) {
                char buf[4096];
                const size_t n = fread(buf, 1u, sizeof(buf) - 1u, bf);
                buf[n] = '\0';
                fclose(bf);
                const char *k = strstr(buf, "\"source_manifest_sha256\"");
                if (k) {
                    const char *q1 = strchr(k + 24, '"');
                    if (q1) {
                        const char *q2 = strchr(q1 + 1, '"');
                        if (q2 && (size_t)(q2 - (q1 + 1)) == 64u) {
                            memcpy(sha_hex, q1 + 1, 64u);
                            sha_hex[64] = '\0';
                        }
                    }
                }
            }
        }
        if (sha_hex[0] == '\0') {
            fprintf(stderr, "[ergo-r1] --mzg2-dir requires --mzg2-manifest-sha256 or sibling moonshine-bundle.json\n");
            destroy_follower(f);
            return 1;
        }
        if (!ergo_mzg2_store_open_path(&f->mzg2_store, mzg2_dir, sha_hex, false, err, sizeof(err))) {
            fprintf(stderr, "[ergo-r1] --mzg2-dir open failed: %s\n", err);
            destroy_follower(f);
            return 1;
        }
        bool io_ok = hipHostMalloc(&f->io_err_host, kR1IoSlots * sizeof(uint32_t),
                                   hipHostMallocMapped) == hipSuccess &&
                     hipHostGetDevicePointer((void **)&f->io_err_dev, f->io_err_host, 0) == hipSuccess;
        struct iovec iovs[kR1IoSlots];
        for (uint32_t s = 0u; io_ok && s < kR1IoSlots; ++s) {
            io_ok = hipHostMalloc(&f->io_stage_host[s], kFillStageBytes,
                                  hipHostMallocMapped) == hipSuccess &&
                    hipHostGetDevicePointer((void **)&f->io_stage_dev[s],
                                            f->io_stage_host[s], 0) == hipSuccess &&
                    hipMalloc(&f->io_temp_dev[s], ERGO_EXPERT_TOTAL_BYTES) == hipSuccess &&
                    hipEventCreateWithFlags(&f->io_slot_done[s],
                                            hipEventDisableTiming) == hipSuccess;
            if (io_ok) {
                iovs[s].iov_base = f->io_stage_host[s];
                iovs[s].iov_len = kFillStageBytes;
            }
        }
        if (!io_ok || !k3_io_uring_create(&f->mzg2_ring, iovs, kR1IoSlots, err, sizeof(err))) {
            fprintf(stderr, "[ergo-r1] local MZG2 io_uring init failed: %s\n", err);
            destroy_follower(f);
            return 1;
        }
        if (mzg2_dir2) {
            if (!ergo_mzg2_store_attach_mirror(f->mzg2_store, mzg2_dir2, mzg2_split_pct, err, sizeof(err)) ||
                !k3_io_uring_create(&f->mzg2_ring2, iovs, kR1IoSlots, err, sizeof(err))) {
                fprintf(stderr, "[ergo-r1] --mzg2-dir2 init failed: %s\n", err);
                destroy_follower(f);
                return 1;
            }
            fprintf(stderr, "[ergo-r1] local MZG2 2-drive striping enabled: %s + %s (%u/%u)\n",
                    mzg2_dir, mzg2_dir2, mzg2_split_pct, 100u - mzg2_split_pct);
        } else {
            fprintf(stderr, "[ergo-r1] local MZG2 NVMe enabled: %s (Dual-NVMe TP=2+EP=2)\n", mzg2_dir);
        }
    }

    print_mem("ready");

    ergo_tp_conn conn;
    ergo_tp_conn_init(&conn);
    if (!ergo_tp_listen(&conn, h0, p0, bind1 ? h1 : NULL, bind1 ? p1 : 0u,
                        NULL, NULL, err, sizeof(err))) {
        fprintf(stderr, "[ergo-r1] listen failed: %s\n", err);
        destroy_follower(f);
        return 1;
    }
    g_listen_fd0 = conn.listen_fd0;
    g_listen_fd1 = conn.listen_fd1;
    fprintf(stderr, "[ergo-r1] listening on %s:%u%s%s (r1_slots=%u)\n",
            h0, (unsigned)p0, bind1 ? " + " : "", bind1 ? bind1 : "", f->r1_total_slots);

    while (!g_stop) {
        if (!ergo_tp_accept(&conn, err, sizeof(err))) {
            if (g_stop) break;
            fprintf(stderr, "[ergo-r1] accept error: %s\n", err);
            sleep(1);
            continue;
        }
        ergo_tp_handshake local_hs;
        memset(&local_hs, 0, sizeof(local_hs));
        local_hs.magic = ERGO_TP_MAGIC;
        local_hs.version = ERGO_TP_VERSION;
        local_hs.role = 1u;
        local_hs.active_layers = f->active_layers;
        local_hs.chunk_tokens = f->chunk_tokens;
        local_hs.max_context = f->max_context;
        local_hs.q_heads_r0 = kR1QHeads; local_hs.q_heads_r1 = kR1QHeads;
        local_hs.kv_heads_r0 = kR1KVHeads; local_hs.kv_heads_r1 = kR1KVHeads;
        local_hs.shared_inter_r0 = kR1SharedInter; local_hs.shared_inter_r1 = kR1SharedInter;
        local_hs.dense_inter_r0 = kR1DenseInter; local_hs.dense_inter_r1 = kR1DenseInter;
        local_hs.vocab_r0 = kR1Vocab; local_hs.vocab_r1 = kR1Vocab;
        local_hs.static_q8 = f->static_q8 ? 1u : 0u;
        local_hs.wire_bf16 = 1u;
        local_hs.r1_total_slots = (conn.fd1 >= 0) ? f->r1_total_slots : 0u;
        local_hs.has_link1 = (conn.fd1 >= 0) ? 1u : 0u;
        local_hs.r1_has_mzg2 = f->mzg2_store ? (ergo_mzg2_store_has_mirror(f->mzg2_store) ? 2u : 1u) : 0u;
        memcpy(local_hs.model_sha256, f->model_sha256, 32u);

        ergo_tp_handshake peer_hs;
        if (!ergo_tp_do_handshake(&conn, &local_hs, &peer_hs, err, sizeof(err))) {
            fprintf(stderr, "[ergo-r1] handshake rejected: %s\n", err);
            ergo_tp_disconnect_client(&conn);
            if (once) break;
            continue;
        }
        fprintf(stderr, "[ergo-r1] Rank 0 connected (layers=%u link1=%u r1_slots=%u)\n",
                f->active_layers, local_hs.has_link1, local_hs.r1_total_slots);

        f->committed_len = 0u;
        f->fills_raw = 0u;
        f->fills_mzg2 = 0u;
        f->fills_err = 0u;

        pthread_t fill_th;
        bool fill_running = false;
        if (conn.fd1 >= 0) {
            f->fill_fd = conn.fd1;
            if (pthread_create(&fill_th, NULL, fill_thread_main, f) == 0) {
                fill_running = true;
            }
        }

        while (!g_stop) {
            ergo_tp_msg_hdr hdr;
            if (!ergo_tp_recv_all(conn.fd0, &hdr, sizeof(hdr), err, sizeof(err))) {
                fprintf(stderr, "[ergo-r1] Rank 0 disconnected (%s)\n", err);
                break;
            }
            if (hdr.cmd == ERGO_TP_CMD_SHUTDOWN) {
                fprintf(stderr, "[ergo-r1] Rank 0 requested clean shutdown\n");
                break;
            } else if (hdr.cmd == ERGO_TP_CMD_RESET_KV) {
                f->committed_len = 0u;
                uint32_t st = 0u;
                if (!ergo_tp_send_all(conn.fd0, &st, sizeof(st), err, sizeof(err))) break;
            } else if (hdr.cmd == ERGO_TP_CMD_TRUNCATE_KV) {
                uint32_t st = (hdr.arg0 <= f->committed_len) ? 0u : 1u;
                if (st == 0u) f->committed_len = hdr.arg0;
                if (!ergo_tp_send_all(conn.fd0, &st, sizeof(st), err, sizeof(err))) break;
            } else if (hdr.cmd == ERGO_TP_CMD_EXPORT_KV) {
                const bool ok_req = (hdr.arg0 == f->committed_len && hdr.arg1 == f->active_layers);
                uint32_t st = ok_req ? 0u : 1u;
                if (!ergo_tp_send_all(conn.fd0, &st, sizeof(st), err, sizeof(err))) break;
                if (ok_req) {
                    const uint64_t chunk_cap = 256u;
                    const size_t tok_bytes = (size_t)kR1KVStride * sizeof(uint16_t);
                    uint16_t *k_buf = (uint16_t *)malloc((size_t)chunk_cap * tok_bytes);
                    uint16_t *v_buf = (uint16_t *)malloc((size_t)chunk_cap * tok_bytes);
                    bool send_ok = (k_buf != nullptr && v_buf != nullptr);
                    for (uint32_t l = 0u; send_ok && l < f->active_layers; ++l) {
                        const uint64_t live = ergo_layer_is_global(l)
                                                  ? f->committed_len
                                                  : (f->committed_len < ERGO_LOCAL_WINDOW
                                                         ? f->committed_len
                                                         : (uint64_t)ERGO_LOCAL_WINDOW);
                        const uint64_t first = f->committed_len - live;
                        for (uint64_t off = 0u; send_ok && off < live; off += chunk_cap) {
                            const uint64_t n = (live - off < chunk_cap) ? (live - off) : chunk_cap;
                            for (uint64_t t = 0u; t < n; ++t) {
                                const uint64_t pos = first + off + t;
                                const uint64_t slot = ergo_layer_is_global(l)
                                                          ? pos
                                                          : (pos % (uint64_t)f->kv_cap[l]);
                                memcpy(k_buf + (size_t)t * kR1KVStride,
                                       f->kv_k_host[l] + slot * kR1KVStride, tok_bytes);
                                memcpy(v_buf + (size_t)t * kR1KVStride,
                                       f->kv_v_host[l] + slot * kR1KVStride, tok_bytes);
                            }
                            const size_t nbytes = (size_t)n * tok_bytes;
                            if (!ergo_tp_send_two(conn.fd0, k_buf, nbytes, v_buf, nbytes, err, sizeof(err))) {
                                send_ok = false;
                            }
                        }
                    }
                    free(k_buf);
                    free(v_buf);
                    if (!send_ok) {
                        fprintf(stderr, "[ergo-r1] KV export stream error: %s\n", err);
                        break;
                    }
                }
            } else if (hdr.cmd == ERGO_TP_CMD_IMPORT_KV) {
                const bool ok_req = (hdr.arg0 <= f->max_context && hdr.arg1 == f->active_layers);
                uint32_t st = ok_req ? 0u : 1u;
                if (!ergo_tp_send_all(conn.fd0, &st, sizeof(st), err, sizeof(err))) break;
                if (ok_req) {
                    const uint64_t target_len = hdr.arg0;
                    const uint64_t chunk_cap = 256u;
                    const size_t tok_bytes = (size_t)kR1KVStride * sizeof(uint16_t);
                    uint16_t *k_buf = (uint16_t *)malloc((size_t)chunk_cap * tok_bytes);
                    uint16_t *v_buf = (uint16_t *)malloc((size_t)chunk_cap * tok_bytes);
                    bool recv_ok = (k_buf != nullptr && v_buf != nullptr);
                    for (uint32_t l = 0u; recv_ok && l < f->active_layers; ++l) {
                        const uint64_t live = ergo_layer_is_global(l)
                                                  ? target_len
                                                  : (target_len < ERGO_LOCAL_WINDOW
                                                         ? target_len
                                                         : (uint64_t)ERGO_LOCAL_WINDOW);
                        const uint64_t first = target_len - live;
                        for (uint64_t off = 0u; recv_ok && off < live; off += chunk_cap) {
                            const uint64_t n = (live - off < chunk_cap) ? (live - off) : chunk_cap;
                            const size_t nbytes = (size_t)n * tok_bytes;
                            if (!ergo_tp_recv_all(conn.fd0, k_buf, nbytes, err, sizeof(err)) ||
                                !ergo_tp_recv_all(conn.fd0, v_buf, nbytes, err, sizeof(err))) {
                                recv_ok = false;
                                break;
                            }
                            for (uint64_t t = 0u; t < n; ++t) {
                                const uint64_t pos = first + off + t;
                                const uint64_t slot = ergo_layer_is_global(l)
                                                          ? pos
                                                          : (pos % (uint64_t)f->kv_cap[l]);
                                memcpy(f->kv_k_host[l] + slot * kR1KVStride,
                                       k_buf + (size_t)t * kR1KVStride, tok_bytes);
                                memcpy(f->kv_v_host[l] + slot * kR1KVStride,
                                       v_buf + (size_t)t * kR1KVStride, tok_bytes);
                            }
                        }
                    }
                    free(k_buf);
                    free(v_buf);
                    if (!recv_ok) {
                        fprintf(stderr, "[ergo-r1] KV import stream error: %s\n", err);
                        break;
                    }
                    f->committed_len = target_len;
                    uint32_t done_st = 0u;
                    if (!ergo_tp_send_all(conn.fd0, &done_st, sizeof(done_st), err, sizeof(err))) break;
                }
            } else if (hdr.cmd == ERGO_TP_CMD_STEP_START) {
                if (!run_step(f, conn.fd0, hdr, err, sizeof(err))) {
                    fprintf(stderr, "[ergo-r1] step error: %s\n", err);
                    break;
                }
            } else {
                fprintf(stderr, "[ergo-r1] unknown cmd=%u\n", hdr.cmd);
                break;
            }
        }

        if (conn.fd1 >= 0) {
            shutdown(conn.fd1, SHUT_RDWR);
        }
        if (fill_running) {
            pthread_join(fill_th, NULL);
        }
        ergo_tp_disconnect_client(&conn);
        fprintf(stderr, "[ergo-r1] session ended (fills raw=%llu mzg2=%llu err=%llu)\n",
                (unsigned long long)f->fills_raw,
                (unsigned long long)f->fills_mzg2,
                (unsigned long long)f->fills_err);
        print_mem("post-session");
        if (once) break;
    }

    ergo_tp_conn_close(&conn);
    destroy_follower(f);
    return 0;

load_fail:
    fprintf(stderr, "[ergo-r1] load failed: %s\n", err);
    (void)hipFree(q8_tmp);
    destroy_follower(f);
    return 1;
}

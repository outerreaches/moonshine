#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "k3_bundle.h"
#include "k3_mzg2.h"
#include "k3_rocm_ops.h"
#include "k3_striped_io.h"
#include "k3_tp.h"

#include <hip/hip_runtime.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace {

constexpr uint32_t kMoeLayers        = 92u;
constexpr uint32_t kTopK             = 16u;
constexpr uint32_t kLatentDim        = 3584u;
constexpr uint32_t kExpertHidden     = 3072u;
constexpr uint32_t kExpertBytes      = K3_MZG2_EXPERT_BYTES; /* 17,547,264 B */
constexpr uint32_t kStagingBytes     = 18u * 1024u * 1024u;
constexpr uint32_t kMaxChunkTokens   = 8192u;
constexpr uint32_t kMaxExpertBatch   = 1024u;
constexpr uint32_t kMaxPrefillRows   = 16384u;
constexpr uint32_t kR1IoSlots        = 8u;
constexpr uint32_t kR1IoQd           = 4u;
constexpr uint32_t kR1PfMaxQd        = 2u;
constexpr uint32_t kR1PfSlots        = 2u * kR1PfMaxQd;
constexpr uint32_t kExpertsPerChunk  = 128u;
constexpr uint32_t kMaxExpertChunks  = 128u; /* up to 16,384 slots */

/* Canonical K3/K3.1 Pro expert tensor offsets (matches k3_engine.cu). */
constexpr uint64_t kOffW1Packed = UINT64_C(0);
constexpr uint64_t kOffW1Scale  = UINT64_C(5505024);
constexpr uint64_t kOffW2Packed = UINT64_C(5849088);
constexpr uint64_t kOffW2Scale  = UINT64_C(11354112);
constexpr uint64_t kOffW3Packed = UINT64_C(11698176);
constexpr uint64_t kOffW3Scale  = UINT64_C(17203200);

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig)
{
    (void)sig;
    g_stop = 1;
}

static bool read_mem_available_gib(double *out_gib)
{
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return false;
    char line[256];
    bool ok = false;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long kb = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            *out_gib = (double)kb / (1024.0 * 1024.0);
            ok = true;
            break;
        }
    }
    fclose(fp);
    return ok;
}

static void print_mem(const char *tag)
{
    double avail_gib = 0.0;
    (void)read_mem_available_gib(&avail_gib);
    unsigned long long swap_kb = 0, rss_kb = 0;
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            (void)sscanf(line, "VmSwap: %llu kB", &swap_kb);
            (void)sscanf(line, "VmRSS: %llu kB", &rss_kb);
        }
        fclose(fp);
    }
    fprintf(stderr, "[k3-r1] %s: VmRSS=%.2f GiB VmSwap=%.2f MiB MemAvailable=%.2f GiB\n",
            tag, (double)rss_kb / (1024.0 * 1024.0),
            (double)swap_kb / 1024.0, avail_gib);
}

struct K3Follower {
    uint32_t experts_per_layer;
    uint64_t model_layout_crc64;

    /* Resident L2 expert pool */
    uint32_t r1_total_slots;
    uint32_t chunk_count;
    uint8_t *slot_chunks[kMaxExpertChunks];

    /* Compute stream + scratch */
    hipStream_t compute_stream;
    hipStream_t fill_stream;

    uint16_t *d_latent_in;      /* [kMaxChunkTokens, kLatentDim] BF16 */
    uint16_t *d_gathered;       /* [kMaxChunkTokens, kLatentDim] BF16 */
    uint16_t *d_gate;           /* [kMaxChunkTokens, kExpertHidden] BF16 */
    uint16_t *d_up;             /* [kMaxChunkTokens, kExpertHidden] BF16 */
    uint16_t *d_act;            /* [kMaxChunkTokens, kExpertHidden] BF16 */
    uint16_t *d_out_buf;        /* [kMaxPrefillRows, kLatentDim] BF16 */
    uint32_t *d_row_ids;        /* [kMaxPrefillRows] uint32_t */

    /* Host pinned/staging buffers for wire I/O */
    uint16_t *h_latent_in;      /* [kMaxChunkTokens, kLatentDim] BF16 */
    uint16_t *h_out_buf;        /* [kMaxPrefillRows, kLatentDim] BF16 */
    uint32_t *h_row_ids;        /* [kMaxPrefillRows] uint32_t */

    /* Link1 async L2 fill staging */
    void     *fill_stage_host;
    void     *fill_stage_dev;
    uint32_t *fill_err_host;
    uint32_t *fill_err_dev;

    /* Optional local MZG2 store + striped io_uring */
    k3_mzg2_store *mzg2_store;
    k3_striped_io *mzg2_ring;
    void          *io_stage_host[kR1IoSlots];
    void          *io_stage_dev[kR1IoSlots];
    uint8_t       *io_temp_dev[kR1IoSlots];
    uint32_t      *io_err_host;
    uint32_t      *io_err_dev;
    hipEvent_t     io_slot_done[kR1IoSlots];

    /* Disjoint 2-bank Rank-1 R-Lens decode prefetch ring */
    k3_striped_io *pf_ring;
    void          *pf_stage_host[kR1PfSlots];
    void          *pf_stage_dev[kR1PfSlots];
    uint8_t       *pf_temp_dev[kR1PfMaxQd];
    uint32_t      *pf_err_host;
    uint32_t      *pf_err_dev;
    bool           pf_slot_inflight[kR1PfSlots];
    uint32_t       pf_pending_layer;
    uint32_t       pf_pending_count;
    uint16_t       pf_pending_slots[kR1PfMaxQd];
    uint16_t       pf_pending_experts[kR1PfMaxQd];
    uint32_t       pf_pending_bytes[kR1PfMaxQd];

    uint64_t local_nvme_reads;
    uint64_t demand_read_bytes;
    uint64_t l2_hit_execs;
    uint64_t fills_completed;
    uint64_t pf_submitted;
    uint64_t pf_matched;
    uint64_t pf_ready_at_first_check;
    uint64_t pf_wait_count;
    uint64_t pf_wait_ns;
    uint64_t pf_drain_ns;
    uint64_t pf_read_bytes;
    uint64_t pf_matched_bytes;
    uint64_t pf_false_bytes;

    bool     disable_r1_prefetch;
    uint32_t drop_r1_pf_after_sessions;
    char     r1_pf_pattern[64];
    uint32_t sessions_served;
};

static uint64_t follower_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static inline uint8_t *r1_slot_ptr(const K3Follower *f, uint32_t slot)
{
    const uint32_t ci = slot / kExpertsPerChunk;
    const uint32_t off = slot % kExpertsPerChunk;
    return f->slot_chunks[ci] + (uint64_t)off * kExpertBytes;
}

static void follower_reset_counters(K3Follower *f)
{
    if (!f) return;
    f->local_nvme_reads = 0u;
    f->demand_read_bytes = 0u;
    f->l2_hit_execs = 0u;
    f->fills_completed = 0u;
    f->pf_submitted = 0u;
    f->pf_matched = 0u;
    f->pf_ready_at_first_check = 0u;
    f->pf_wait_count = 0u;
    f->pf_wait_ns = 0u;
    f->pf_drain_ns = 0u;
    f->pf_read_bytes = 0u;
    f->pf_matched_bytes = 0u;
    f->pf_false_bytes = 0u;
}

static void follower_pf_drain_all(K3Follower *f)
{
    if (!f || !f->pf_ring) return;
    char dummy[128];
    const uint64_t t0 = follower_now_ns();
    bool waited = false;
    while (k3_striped_io_inflight(f->pf_ring) > 0u) {
        waited = true;
        k3_striped_io_done comps[kR1PfSlots];
        uint16_t got = 0u;
        if (!k3_striped_io_wait(f->pf_ring, comps, kR1PfSlots, &got, dummy, sizeof(dummy))) {
            k3_striped_io_drain_ignore(f->pf_ring);
            break;
        }
        for (uint16_t ci = 0u; ci < got; ++ci) {
            if (comps[ci].slot < kR1PfSlots) {
                f->pf_slot_inflight[comps[ci].slot] = false;
            }
            if (comps[ci].result > 0) {
                f->pf_read_bytes += (uint64_t)comps[ci].result;
                f->pf_false_bytes += (uint64_t)comps[ci].result;
            }
        }
    }
    if (waited) {
        f->pf_drain_ns += (follower_now_ns() - t0);
    }
    for (uint32_t s = 0u; s < kR1PfSlots; ++s) {
        f->pf_slot_inflight[s] = false;
    }
    f->pf_pending_layer = 0u;
    f->pf_pending_count = 0u;
}

static bool follower_pf_drain_bank(K3Follower *f, uint32_t bank,
                                   char *error, size_t error_size)
{
    if (!f || !f->pf_ring) return true;
    const uint32_t base = bank * kR1PfMaxQd;
    const uint64_t t0 = follower_now_ns();
    bool waited = false;
    for (;;) {
        bool any = false;
        for (uint32_t j = 0u; j < kR1PfMaxQd; ++j) {
            if (f->pf_slot_inflight[base + j]) {
                any = true;
                break;
            }
        }
        if (!any) {
            if (waited) f->pf_drain_ns += (follower_now_ns() - t0);
            return true;
        }
        if (k3_striped_io_inflight(f->pf_ring) == 0u) {
            for (uint32_t j = 0u; j < kR1PfMaxQd; ++j) {
                f->pf_slot_inflight[base + j] = false;
            }
            if (waited) f->pf_drain_ns += (follower_now_ns() - t0);
            return true;
        }
        waited = true;
        k3_striped_io_done comps[kR1PfSlots];
        uint16_t got = 0u;
        if (!k3_striped_io_wait(f->pf_ring, comps, kR1PfSlots, &got, error, error_size)) {
            return false;
        }
        for (uint16_t ci = 0u; ci < got; ++ci) {
            if (comps[ci].slot < kR1PfSlots) {
                f->pf_slot_inflight[comps[ci].slot] = false;
            }
            if (comps[ci].result > 0) {
                f->pf_read_bytes += (uint64_t)comps[ci].result;
                f->pf_false_bytes += (uint64_t)comps[ci].result;
            }
        }
    }
}

static void destroy_follower(K3Follower *f)
{
    if (!f) return;
    follower_pf_drain_all(f);
    k3_striped_io_destroy(f->pf_ring);
    k3_striped_io_destroy(f->mzg2_ring);
    k3_mzg2_store_destroy(f->mzg2_store);
    for (uint32_t s = 0u; s < kR1PfSlots; ++s) {
        if (f->pf_stage_host[s]) (void)hipHostFree(f->pf_stage_host[s]);
    }
    for (uint32_t j = 0u; j < kR1PfMaxQd; ++j) {
        if (f->pf_temp_dev[j]) (void)hipFree(f->pf_temp_dev[j]);
    }
    if (f->pf_err_host) (void)hipHostFree(f->pf_err_host);
    for (uint32_t s = 0u; s < kR1IoSlots; ++s) {
        if (f->io_slot_done[s]) (void)hipEventDestroy(f->io_slot_done[s]);
        if (f->io_temp_dev[s]) (void)hipFree(f->io_temp_dev[s]);
        if (f->io_stage_host[s]) (void)hipHostFree(f->io_stage_host[s]);
    }
    if (f->io_err_host) (void)hipHostFree(f->io_err_host);
    if (f->fill_err_host) (void)hipHostFree(f->fill_err_host);
    if (f->fill_stage_host) (void)hipHostFree(f->fill_stage_host);
    if (f->h_row_ids) (void)hipHostFree(f->h_row_ids);
    if (f->h_out_buf) (void)hipHostFree(f->h_out_buf);
    if (f->h_latent_in) (void)hipHostFree(f->h_latent_in);
    if (f->d_act) (void)hipFree(f->d_act);
    if (f->d_up) (void)hipFree(f->d_up);
    if (f->d_gate) (void)hipFree(f->d_gate);
    if (f->d_gathered) (void)hipFree(f->d_gathered);
    for (uint32_t c = 0u; c < f->chunk_count; ++c) {
        if (f->slot_chunks[c]) (void)hipFree(f->slot_chunks[c]);
    }
    if (f->fill_stream) (void)hipStreamDestroy(f->fill_stream);
    if (f->compute_stream) (void)hipStreamDestroy(f->compute_stream);
    free(f);
}

static bool launch_decode_expert(K3Follower *f,
                                 const uint8_t *base,
                                 uint32_t out_index,
                                 hipStream_t stream,
                                 char *error,
                                 size_t error_size)
{
    uint16_t *dst = f->d_out_buf + (uint64_t)out_index * kLatentDim;
    if (!k3_rocm_mxfp4_gemv_bf16(f->d_gate, base + kOffW1Packed, base + kOffW1Scale,
                                 f->d_latent_in, kExpertHidden, kLatentDim, stream) ||
        !k3_rocm_mxfp4_gemv_bf16(f->d_up, base + kOffW3Packed, base + kOffW3Scale,
                                 f->d_latent_in, kExpertHidden, kLatentDim, stream) ||
        !k3_rocm_situ_bf16(f->d_act, f->d_gate, f->d_up, kExpertHidden, 4.0f, 25.0f, stream) ||
        !k3_rocm_mxfp4_gemv_bf16(dst, base + kOffW2Packed, base + kOffW2Scale,
                                 f->d_act, kLatentDim, kExpertHidden, stream)) {
        snprintf(error, error_size, "R1 decode expert kernel launch failed");
        return false;
    }
    return true;
}

static bool launch_prefill_expert(K3Follower *f,
                                  const uint8_t *base,
                                  uint32_t row_off,
                                  uint32_t m_rows,
                                  hipStream_t stream,
                                  char *error,
                                  size_t error_size)
{
    for (uint32_t done = 0u; done < m_rows; ) {
        const uint32_t rem = m_rows - done;
        uint32_t chunk = (rem > kMaxExpertBatch) ? kMaxExpertBatch : rem;
        /* Keep every sub-slice > 32 rows when splitting so every slice
         * dispatches the exact same WMMA 64x128 kernel as unsplit Rank 0. */
        if (rem > kMaxExpertBatch && rem - kMaxExpertBatch <= 32u) {
            chunk = kMaxExpertBatch - 64u;
        }
        uint16_t *dst = f->d_out_buf + (uint64_t)(row_off + done) * kLatentDim;
        const uint32_t *rows = f->d_row_ids + row_off + done;
        if (!k3_rocm_gather_rows_bf16(f->d_gathered, f->d_latent_in, rows,
                                      chunk, kLatentDim, stream) ||
            !k3_rocm_mxfp4_gemm_bf16(f->d_gate, base + kOffW1Packed, base + kOffW1Scale,
                                     f->d_gathered, chunk, kExpertHidden, kLatentDim, stream) ||
            !k3_rocm_mxfp4_gemm_bf16(f->d_up, base + kOffW3Packed, base + kOffW3Scale,
                                     f->d_gathered, chunk, kExpertHidden, kLatentDim, stream) ||
            !k3_rocm_situ_bf16(f->d_act, f->d_gate, f->d_up,
                               (uint64_t)chunk * kExpertHidden, 4.0f, 25.0f, stream) ||
            !k3_rocm_mxfp4_gemm_bf16(dst, base + kOffW2Packed, base + kOffW2Scale,
                                     f->d_act, chunk, kLatentDim, kExpertHidden, stream)) {
            snprintf(error, error_size, "R1 prefill expert kernel launch failed");
            return false;
        }
        done += chunk;
    }
    return true;
}

static bool run_moe_tasks(K3Follower *f,
                          bool is_prefill,
                          uint32_t layer,
                          const k3_tp_moe_task *tasks,
                          const uint32_t *row_offs,
                          uint32_t num_tasks,
                          char *error,
                          size_t error_size)
{
    uint32_t hit_idx[896];
    uint32_t nvme_idx[896];
    uint32_t num_hits = 0u, num_nvme = 0u;

    /* Match any pending Rank-1 R-Lens decode prefetches against LOCAL_NVME tasks. */
    int32_t pf_slot_task[kR1PfSlots];
    uint32_t pf_slot_bytes[kR1PfSlots];
    for (uint32_t s = 0u; s < kR1PfSlots; ++s) {
        pf_slot_task[s] = -1;
        pf_slot_bytes[s] = 0u;
    }
    bool task_pf_matched[kTopK];
    memset(task_pf_matched, 0, sizeof(task_pf_matched));
    uint32_t pf_matched_rem = 0u;
    if (!is_prefill && f->pf_ring && f->pf_pending_layer == layer && f->pf_pending_count > 0u) {
        for (uint32_t j = 0u; j < f->pf_pending_count; ++j) {
            const uint16_t slot = f->pf_pending_slots[j];
            const uint16_t eid = f->pf_pending_experts[j];
            for (uint32_t i = 0u; i < num_tasks && i < kTopK; ++i) {
                if (!task_pf_matched[i] &&
                    (tasks[i].flags & K3_TP_MOE_TASK_LOCAL_NVME) &&
                    tasks[i].expert_id == eid) {
                    task_pf_matched[i] = true;
                    pf_slot_task[slot] = (int32_t)i;
                    pf_slot_bytes[slot] = f->pf_pending_bytes[j];
                    pf_matched_rem++;
                    f->pf_matched++;
                    break;
                }
            }
        }
        f->pf_pending_layer = 0u;
        f->pf_pending_count = 0u;
    }

    for (uint32_t i = 0u; i < num_tasks; ++i) {
        if (tasks[i].flags & K3_TP_MOE_TASK_LOCAL_NVME) {
            if (!is_prefill && i < kTopK && task_pf_matched[i]) {
                continue;
            }
            nvme_idx[num_nvme++] = i;
        } else {
            if (tasks[i].r1_slot >= f->r1_total_slots) {
                snprintf(error, error_size, "R1 invalid L2 slot %u >= %u",
                         tasks[i].r1_slot, f->r1_total_slots);
                return false;
            }
            hit_idx[num_hits++] = i;
        }
    }

    auto launch_one = [&](uint32_t ti, const uint8_t *base) -> bool {
        if (is_prefill) {
            return launch_prefill_expert(f, base, row_offs[ti], tasks[ti].row_count,
                                         f->compute_stream, error, error_size);
        }
        return launch_decode_expert(f, base, ti, f->compute_stream, error, error_size);
    };

    if (num_nvme == 0u && pf_matched_rem == 0u) {
        for (uint32_t h = 0u; h < num_hits; ++h) {
            const uint32_t ti = hit_idx[h];
            f->l2_hit_execs++;
            if (!launch_one(ti, r1_slot_ptr(f, tasks[ti].r1_slot))) return false;
        }
        return true;
    }

    if (!f->mzg2_store || !f->mzg2_ring) {
        snprintf(error, error_size, "R1 received LOCAL_NVME task without --mzg2-dir/--bundle-dir");
        return false;
    }
    k3_mzg2_span spans[896];
    for (uint32_t j = 0u; j < num_nvme; ++j) {
        const uint32_t ti = nvme_idx[j];
        if (!k3_mzg2_store_span(f->mzg2_store, layer, tasks[ti].expert_id, &spans[j])) {
            snprintf(error, error_size, "R1 MZG2 span missing layer=%u expert=%u",
                     layer, tasks[ti].expert_id);
            return false;
        }
    }

    const uint32_t qd = kR1IoQd;
    bool slot_has_event[kR1IoSlots];
    uint32_t free_q[kR1IoSlots];
    uint32_t fq_head = 0u, fq_tail = 0u;
    for (uint32_t s = 0u; s < kR1IoSlots; ++s) {
        slot_has_event[s] = false;
        free_q[fq_tail++ % kR1IoSlots] = s;
    }
    uint32_t next_j = 0u, done_j = 0u, inflight = 0u, hit_launched = 0u;

    auto submit_one = [&]() -> bool {
        const uint32_t s = free_q[fq_head++ % kR1IoSlots];
        if (slot_has_event[s]) {
            if (hipEventSynchronize(f->io_slot_done[s]) != hipSuccess) {
                snprintf(error, error_size, "R1 NVMe slot sync failed");
                return false;
            }
            if (f->io_err_host[s] != 0u) {
                snprintf(error, error_size, "R1 MZG2 decode error flags=0x%x", f->io_err_host[s]);
                return false;
            }
            slot_has_event[s] = false;
        }
        const uint32_t ji = next_j++;
        k3_striped_io_req req;
        req.fd0 = spans[ji].direct_fd;
        req.fd1 = spans[ji].mirror_direct_fd;
        req.offset = spans[ji].offset;
        req.bytes = spans[ji].bytes;
        req.min_bytes = spans[ji].bytes;
        req.split_bytes = spans[ji].split_bytes;
        req.slot = (uint16_t)s;
        req.user_data = ((uint64_t)ji << 8u) | s;
        if (!k3_striped_io_submit(f->mzg2_ring, &req, error, error_size)) {
            return false;
        }
        inflight++;
        return true;
    };

    /* Submit initial QD demand NVMe reads FIRST. */
    while (next_j < num_nvme && inflight < qd) {
        if (!submit_one()) {
            k3_striped_io_drain_ignore(f->mzg2_ring);
            follower_pf_drain_all(f);
            return false;
        }
    }
    const uint32_t upfront_hits = is_prefill ? 2u : num_hits;
    while (hit_launched < num_hits && hit_launched < upfront_hits) {
        const uint32_t ti = hit_idx[hit_launched++];
        f->l2_hit_execs++;
        if (!launch_one(ti, r1_slot_ptr(f, tasks[ti].r1_slot))) {
            k3_striped_io_drain_ignore(f->mzg2_ring);
            follower_pf_drain_all(f);
            return false;
        }
    }

    /* Consume matched Rank-1 R-Lens prefetches immediately (already in RAM or in-flight). */
    uint32_t pf_err_used = 0u;
    if (pf_matched_rem > 0u) {
        bool did_initial_peek = false;
        while (pf_matched_rem > 0u) {
            k3_striped_io_done pf_comps[kR1PfSlots];
            uint16_t pf_got = 0u;
            bool from_peek = false;
            if (!did_initial_peek) {
                did_initial_peek = true;
                if (!k3_striped_io_peek(f->pf_ring, pf_comps, kR1PfSlots, &pf_got,
                                        error, error_size)) {
                    k3_striped_io_drain_ignore(f->mzg2_ring);
                    follower_pf_drain_all(f);
                    return false;
                }
                if (pf_got > 0u) from_peek = true;
            }
            if (!from_peek) {
                const uint64_t tw0 = follower_now_ns();
                if (!k3_striped_io_wait(f->pf_ring, pf_comps, kR1PfSlots, &pf_got,
                                        error, error_size)) {
                    k3_striped_io_drain_ignore(f->mzg2_ring);
                    follower_pf_drain_all(f);
                    return false;
                }
                f->pf_wait_ns += (follower_now_ns() - tw0);
            }
            for (uint16_t ci = 0u; ci < pf_got; ++ci) {
                const uint16_t slot = pf_comps[ci].slot;
                const uint32_t comp_layer = (uint32_t)(pf_comps[ci].user_data >> 8u);
                if (slot < kR1PfSlots) f->pf_slot_inflight[slot] = false;
                if (comp_layer != layer || slot >= kR1PfSlots || pf_slot_task[slot] < 0) {
                    if (pf_comps[ci].result > 0) {
                        f->pf_read_bytes += (uint64_t)pf_comps[ci].result;
                        f->pf_false_bytes += (uint64_t)pf_comps[ci].result;
                    }
                    continue;
                }
                const uint32_t ti = (uint32_t)pf_slot_task[slot];
                pf_slot_task[slot] = -1;
                if (pf_comps[ci].result < 0 || (uint32_t)pf_comps[ci].result < pf_slot_bytes[slot]) {
                    snprintf(error, error_size, "R1 pf MZG2 read failed slot=%u res=%d exp=%u",
                             slot, pf_comps[ci].result, pf_slot_bytes[slot]);
                    k3_striped_io_drain_ignore(f->mzg2_ring);
                    follower_pf_drain_all(f);
                    return false;
                }
                f->pf_read_bytes += (uint64_t)pf_comps[ci].result;
                f->pf_matched_bytes += (uint64_t)pf_comps[ci].result;
                if (from_peek) f->pf_ready_at_first_check++;
                else f->pf_wait_count++;
                const k3_tp_moe_task *tk = &tasks[ti];
                const bool admit_l2 = (tk->flags & K3_TP_MOE_TASK_ADMIT_L2) != 0u;
                const uint32_t err_idx = pf_err_used++;
                uint8_t *dst_ptr = f->pf_temp_dev[err_idx % kR1PfMaxQd];
                if (admit_l2) {
                    if (tk->r1_slot >= f->r1_total_slots) {
                        snprintf(error, error_size, "R1 pf ADMIT_L2 invalid slot %u", tk->r1_slot);
                        k3_striped_io_drain_ignore(f->mzg2_ring);
                        follower_pf_drain_all(f);
                        return false;
                    }
                    dst_ptr = r1_slot_ptr(f, tk->r1_slot);
                }
                f->pf_err_host[err_idx] = 0u;
                if (!k3_mzg2_store_launch(f->mzg2_store, layer, tk->expert_id,
                                          f->pf_stage_host[slot], f->pf_stage_dev[slot],
                                          pf_slot_bytes[slot], dst_ptr, &f->pf_err_dev[err_idx],
                                          f->compute_stream, error, error_size) ||
                    !launch_one(ti, dst_ptr)) {
                    k3_striped_io_drain_ignore(f->mzg2_ring);
                    follower_pf_drain_all(f);
                    return false;
                }
                pf_matched_rem--;
            }
        }
    }

    while (done_j < num_nvme) {
        k3_striped_io_done comps[kR1IoSlots];
        uint16_t got = 0u;
        if (!k3_striped_io_wait(f->mzg2_ring, comps, kR1IoSlots, &got, error, error_size)) {
            k3_striped_io_drain_ignore(f->mzg2_ring);
            return false;
        }
        for (uint16_t ci = 0u; ci < got; ++ci) {
            const uint32_t ji = (uint32_t)(comps[ci].user_data >> 8u);
            const uint32_t s = (uint32_t)(comps[ci].user_data & 0xffu);
            if (comps[ci].result < 0 || (uint32_t)comps[ci].result < spans[ji].bytes) {
                snprintf(error, error_size, "R1 MZG2 read failed res=%d exp=%u",
                         comps[ci].result, spans[ji].bytes);
                k3_striped_io_drain_ignore(f->mzg2_ring);
                return false;
            }
            const uint32_t ti = nvme_idx[ji];
            const k3_tp_moe_task *tk = &tasks[ti];
            const bool admit_l2 = (tk->flags & K3_TP_MOE_TASK_ADMIT_L2) != 0u;
            uint8_t *dst_ptr = f->io_temp_dev[s];
            if (admit_l2) {
                if (tk->r1_slot >= f->r1_total_slots) {
                    snprintf(error, error_size, "R1 ADMIT_L2 invalid slot %u", tk->r1_slot);
                    k3_striped_io_drain_ignore(f->mzg2_ring);
                    return false;
                }
                dst_ptr = r1_slot_ptr(f, tk->r1_slot);
            }
            f->io_err_host[s] = 0u;
            if (!k3_mzg2_store_launch(f->mzg2_store, layer, tk->expert_id,
                                      f->io_stage_host[s], f->io_stage_dev[s],
                                      spans[ji].bytes, dst_ptr, &f->io_err_dev[s],
                                      f->compute_stream, error, error_size)) {
                k3_striped_io_drain_ignore(f->mzg2_ring);
                return false;
            }
            f->local_nvme_reads++;
            f->demand_read_bytes += (uint64_t)comps[ci].result;
            if (!launch_one(ti, dst_ptr)) {
                k3_striped_io_drain_ignore(f->mzg2_ring);
                return false;
            }
            if (hipEventRecord(f->io_slot_done[s], f->compute_stream) != hipSuccess) {
                snprintf(error, error_size, "R1 io_slot_done[%u] hipEventRecord failed", s);
                k3_striped_io_drain_ignore(f->mzg2_ring);
                return false;
            }
            slot_has_event[s] = true;
            free_q[fq_tail++ % kR1IoSlots] = s;
            done_j++;
            inflight--;
            if (next_j < num_nvme) {
                if (!submit_one()) {
                    k3_striped_io_drain_ignore(f->mzg2_ring);
                    return false;
                }
            }
            if (hit_launched < num_hits) {
                const uint32_t hti = hit_idx[hit_launched++];
                f->l2_hit_execs++;
                if (!launch_one(hti, r1_slot_ptr(f, tasks[hti].r1_slot))) {
                    k3_striped_io_drain_ignore(f->mzg2_ring);
                    return false;
                }
            }
        }
    }

    while (hit_launched < num_hits) {
        const uint32_t hti = hit_idx[hit_launched++];
        f->l2_hit_execs++;
        if (!launch_one(hti, r1_slot_ptr(f, tasks[hti].r1_slot))) return false;
    }

    if (hipStreamSynchronize(f->compute_stream) != hipSuccess) {
        snprintf(error, error_size, "R1 final compute stream sync failed");
        return false;
    }
    for (uint32_t s = 0u; s < kR1IoSlots; ++s) {
        if (slot_has_event[s] && f->io_err_host[s] != 0u) {
            snprintf(error, error_size, "R1 MZG2 integrity error flags=0x%x", f->io_err_host[s]);
            return false;
        }
    }
    for (uint32_t j = 0u; j < pf_err_used; ++j) {
        if (f->pf_err_host[j] != 0u) {
            snprintf(error, error_size, "R1 pf MZG2 integrity error flags=0x%x", f->pf_err_host[j]);
            return false;
        }
    }
    return true;
}

struct FillThreadArgs {
    K3Follower *f;
    int         fd1;
};

static void *fill_thread_main(void *arg)
{
    FillThreadArgs *ta = (FillThreadArgs *)arg;
    K3Follower *f = ta->f;
    int fd1 = ta->fd1;
    char err[256];

    for (;;) {
        k3_tp_fill_hdr hdr;
        if (!k3_tp_recv_all(fd1, &hdr, sizeof(hdr), err, sizeof(err))) break;
        k3_tp_fill_ack ack;
        ack.seq = hdr.seq;
        ack.r1_slot = hdr.r1_slot;
        ack.status = 0u;

        if (hdr.cmd == K3_TP_FILL_SHUTDOWN) {
            (void)k3_tp_send_all(fd1, &ack, sizeof(ack), err, sizeof(err));
            break;
        }
        if (hdr.cmd == K3_TP_FILL_RESET) {
            (void)hipStreamSynchronize(f->fill_stream);
            (void)k3_tp_send_all(fd1, &ack, sizeof(ack), err, sizeof(err));
            continue;
        }
        if (hdr.r1_slot >= f->r1_total_slots || hdr.payload_bytes > kStagingBytes) {
            ack.status = 1u;
            (void)k3_tp_send_all(fd1, &ack, sizeof(ack), err, sizeof(err));
            break;
        }
        if (!k3_tp_recv_all(fd1, f->fill_stage_host, (size_t)hdr.payload_bytes,
                            err, sizeof(err))) {
            break;
        }
        uint8_t *dst = r1_slot_ptr(f, hdr.r1_slot);
        if (hdr.cmd == K3_TP_FILL_RAW) {
            if (hdr.payload_bytes != kExpertBytes ||
                hipMemcpyAsync(dst, f->fill_stage_host, kExpertBytes,
                               hipMemcpyHostToDevice, f->fill_stream) != hipSuccess ||
                hipStreamSynchronize(f->fill_stream) != hipSuccess) {
                ack.status = 2u;
            } else {
                f->fills_completed++;
            }
        } else if (hdr.cmd == K3_TP_FILL_MZG2) {
            *f->fill_err_host = 0u;
            if (!f->mzg2_store ||
                !k3_mzg2_store_launch(f->mzg2_store, hdr.layer, hdr.expert_id,
                                      f->fill_stage_host, f->fill_stage_dev,
                                      (uint32_t)hdr.payload_bytes, dst,
                                      f->fill_err_dev, f->fill_stream,
                                      err, sizeof(err)) ||
                hipStreamSynchronize(f->fill_stream) != hipSuccess ||
                *f->fill_err_host != 0u) {
                ack.status = 3u;
            } else {
                f->fills_completed++;
            }
        } else {
            ack.status = 4u;
        }
        if (!k3_tp_send_all(fd1, &ack, sizeof(ack), err, sizeof(err))) break;
    }
    return NULL;
}

static void serve_session(K3Follower *f, k3_tp_conn *conn)
{
    char err[256];
    k3_tp_handshake local_hs;
    memset(&local_hs, 0, sizeof(local_hs));
    local_hs.magic = K3_TP_MAGIC;
    local_hs.version = K3_TP_VERSION;
    local_hs.role = 1u;
    local_hs.moe_layers = kMoeLayers;
    local_hs.experts_per_layer = f->experts_per_layer;
    local_hs.top_k = kTopK;
    local_hs.latent_dim = kLatentDim;
    local_hs.expert_hidden = kExpertHidden;
    local_hs.expert_bytes = kExpertBytes;
    local_hs.r1_total_slots = f->r1_total_slots;
    local_hs.has_link1 = (conn->fd1 >= 0) ? 1u : 0u;
    local_hs.r1_has_mzg2 = (f->mzg2_store != NULL) ? 1u : 0u;
    local_hs.max_prefill_tokens = kMaxChunkTokens;
    local_hs.max_prefill_rows = kMaxPrefillRows;
    bool advertise_r1_pf =
        (f->pf_ring != NULL) &&
        !f->disable_r1_prefetch &&
        (f->drop_r1_pf_after_sessions == 0u ||
         f->sessions_served < f->drop_r1_pf_after_sessions);
    if (f->r1_pf_pattern[0] != '\0' && f->pf_ring != NULL && !f->disable_r1_prefetch) {
        const size_t plen = strlen(f->r1_pf_pattern);
        advertise_r1_pf = (f->r1_pf_pattern[f->sessions_served % plen] == '1');
    }
    f->sessions_served++;
    local_hs.capabilities =
        K3_TP_CAP_PREFILL_WAVES | K3_TP_CAP_PREFILL_REUSE_LATENT |
        K3_TP_CAP_STATS |
        (advertise_r1_pf ? K3_TP_CAP_R1_PREFETCH : 0u);
    local_hs.model_layout_crc64 = f->model_layout_crc64;

    k3_tp_handshake peer_hs;
    if (!k3_tp_do_handshake(conn, &local_hs, &peer_hs, err, sizeof(err))) {
        fprintf(stderr, "[k3-r1] handshake failed: %s\n", err);
        return;
    }
    follower_pf_drain_all(f);
    follower_reset_counters(f);
    fprintf(stderr, "[k3-r1] session connected (slots=%u, link1=%u, mzg2=%u, experts=%u, caps=0x%x)\n",
            f->r1_total_slots, local_hs.has_link1, local_hs.r1_has_mzg2,
            f->experts_per_layer, local_hs.capabilities);

    pthread_t fill_th;
    bool fill_th_active = false;
    FillThreadArgs fta = { f, conn->fd1 };
    if (conn->fd1 >= 0) {
        if (pthread_create(&fill_th, NULL, fill_thread_main, &fta) == 0) {
            fill_th_active = true;
        }
    }

    k3_tp_moe_task tasks[896];
    uint32_t row_offs[896];
    uint32_t cached_latent_layer = 0u;
    uint32_t cached_latent_tokens = 0u;

    while (!g_stop) {
        k3_tp_msg_hdr hdr;
        if (!k3_tp_recv_all(conn->fd0, &hdr, sizeof(hdr), err, sizeof(err))) {
            fprintf(stderr, "[k3-r1] link0 closed: %s\n", err);
            break;
        }
        if (hdr.cmd == K3_TP_CMD_SHUTDOWN) {
            follower_pf_drain_all(f);
            fprintf(stderr,
                    "[k3-r1] session shutdown (dem_nvme=%llu dem_bytes=%.1fM l2_hits=%llu fills=%llu "
                    "pf=%llu/%llu rdy_first=%llu wait=%llu(%.1fms) drain=%.1fms pf_bytes=%.1fM(mat=%.1fM false=%.1fM))\n",
                    (unsigned long long)f->local_nvme_reads,
                    (double)f->demand_read_bytes / (1024.0 * 1024.0),
                    (unsigned long long)f->l2_hit_execs,
                    (unsigned long long)f->fills_completed,
                    (unsigned long long)f->pf_matched,
                    (unsigned long long)f->pf_submitted,
                    (unsigned long long)f->pf_ready_at_first_check,
                    (unsigned long long)f->pf_wait_count,
                    (double)f->pf_wait_ns * 1e-6,
                    (double)f->pf_drain_ns * 1e-6,
                    (double)f->pf_read_bytes / (1024.0 * 1024.0),
                    (double)f->pf_matched_bytes / (1024.0 * 1024.0),
                    (double)f->pf_false_bytes / (1024.0 * 1024.0));
            break;
        }
        if (hdr.cmd == K3_TP_CMD_STATS) {
            if (hdr.flags & K3_TP_STATS_FLAG_DRAIN_PF) {
                follower_pf_drain_all(f);
            }
            k3_tp_follower_stats st;
            memset(&st, 0, sizeof(st));
            st.local_nvme_reads = f->local_nvme_reads;
            st.demand_read_bytes = f->demand_read_bytes;
            st.l2_hit_execs = f->l2_hit_execs;
            st.fills_completed = f->fills_completed;
            st.pf_submitted = f->pf_submitted;
            st.pf_matched = f->pf_matched;
            st.pf_ready_at_first_check = f->pf_ready_at_first_check;
            st.pf_wait_count = f->pf_wait_count;
            st.pf_wait_ns = f->pf_wait_ns;
            st.pf_drain_ns = f->pf_drain_ns;
            st.pf_read_bytes = f->pf_read_bytes;
            st.pf_matched_bytes = f->pf_matched_bytes;
            st.pf_false_bytes = f->pf_false_bytes;
            if (!k3_tp_send_all(conn->fd0, &st, sizeof(st), err, sizeof(err))) break;
            continue;
        }
        if (hdr.cmd == K3_TP_CMD_PING || hdr.cmd == K3_TP_CMD_RESET_CACHE) {
            follower_pf_drain_all(f);
            (void)hipStreamSynchronize(f->compute_stream);
            cached_latent_layer = 0u;
            cached_latent_tokens = 0u;
            uint32_t ok = K3_TP_ACK_OK;
            if (!k3_tp_send_all(conn->fd0, &ok, sizeof(ok), err, sizeof(err))) break;
            continue;
        }
        if (hdr.cmd == K3_TP_CMD_MOE_PREFETCH) {
            const uint32_t layer = (uint32_t)hdr.arg0;
            const uint32_t count = hdr.flags;
            if (layer == 0u || layer > kMoeLayers || count > kR1PfMaxQd) {
                fprintf(stderr, "[k3-r1] invalid MOE_PREFETCH layer=%u count=%u\n", layer, count);
                break;
            }
            if (!f->pf_ring || !f->mzg2_store || count == 0u) {
                continue;
            }
            const uint32_t bank = layer & 1u;
            if (!follower_pf_drain_bank(f, bank, err, sizeof(err))) {
                fprintf(stderr, "[k3-r1] MOE_PREFETCH drain bank failed: %s\n", err);
                break;
            }
            uint16_t eids[kR1PfMaxQd];
            eids[0] = (uint16_t)(hdr.arg1 & 0xffffu);
            if (count >= 2u) eids[1] = (uint16_t)((hdr.arg1 >> 16u) & 0xffffu);
            k3_striped_io_req reqs[kR1PfMaxQd];
            uint32_t n_sub = 0u;
            for (uint32_t j = 0u; j < count; ++j) {
                if (eids[j] >= f->experts_per_layer) continue;
                k3_mzg2_span sp;
                if (!k3_mzg2_store_span(f->mzg2_store, layer, eids[j], &sp)) continue;
                const uint16_t slot = (uint16_t)(bank * kR1PfMaxQd + n_sub);
                reqs[n_sub].fd0 = sp.direct_fd;
                reqs[n_sub].fd1 = sp.mirror_direct_fd;
                reqs[n_sub].offset = sp.offset;
                reqs[n_sub].bytes = sp.bytes;
                reqs[n_sub].min_bytes = sp.bytes;
                reqs[n_sub].split_bytes = sp.split_bytes;
                reqs[n_sub].slot = slot;
                reqs[n_sub].user_data = ((uint64_t)layer << 8u) | (uint64_t)slot;
                f->pf_pending_slots[n_sub] = slot;
                f->pf_pending_experts[n_sub] = eids[j];
                f->pf_pending_bytes[n_sub] = sp.bytes;
                n_sub++;
            }
            if (n_sub > 0u) {
                if (!k3_striped_io_submit_batch(f->pf_ring, reqs, (uint16_t)n_sub,
                                                err, sizeof(err))) {
                    fprintf(stderr, "[k3-r1] MOE_PREFETCH submit failed: %s\n", err);
                    break;
                }
                for (uint32_t j = 0u; j < n_sub; ++j) {
                    f->pf_slot_inflight[f->pf_pending_slots[j]] = true;
                }
                f->pf_pending_layer = layer;
                f->pf_pending_count = n_sub;
                f->pf_submitted += n_sub;
            } else {
                f->pf_pending_layer = 0u;
                f->pf_pending_count = 0u;
            }
            continue;
        }
        if (hdr.cmd == K3_TP_CMD_MOE_DECODE) {
            const uint32_t layer = (uint32_t)hdr.arg0;
            const uint32_t num_tasks = hdr.arg1;
            if (num_tasks == 0u || num_tasks > kTopK || layer == 0u || layer > kMoeLayers) {
                fprintf(stderr, "[k3-r1] invalid MOE_DECODE layer=%u tasks=%u\n", layer, num_tasks);
                break;
            }
            const size_t latent_bytes = (size_t)kLatentDim * sizeof(uint16_t);
            if (!k3_tp_recv_all(conn->fd0, tasks, num_tasks * sizeof(k3_tp_moe_task), err, sizeof(err)) ||
                !k3_tp_recv_all(conn->fd0, f->h_latent_in, latent_bytes, err, sizeof(err))) {
                fprintf(stderr, "[k3-r1] MOE_DECODE recv failed: %s\n", err);
                break;
            }
            cached_latent_layer = 0u;
            cached_latent_tokens = 0u;
            if (!run_moe_tasks(f, false, layer, tasks, NULL, num_tasks, err, sizeof(err)) ||
                hipStreamSynchronize(f->compute_stream) != hipSuccess) {
                fprintf(stderr, "[k3-r1] MOE_DECODE exec failed: %s\n", err);
                break;
            }
            if (!k3_tp_send_all(conn->fd0, f->h_out_buf, (size_t)num_tasks * latent_bytes,
                                err, sizeof(err))) {
                fprintf(stderr, "[k3-r1] MOE_DECODE send failed: %s\n", err);
                break;
            }
            continue;
        }
        if (hdr.cmd == K3_TP_CMD_MOE_PREFILL) {
            follower_pf_drain_all(f);
            const uint32_t layer = (uint32_t)hdr.arg0;
            const uint32_t num_tasks = hdr.arg1;
            const uint32_t num_tokens = hdr.arg2;
            const bool reuse_latent =
                (hdr.flags & K3_TP_PREFILL_FLAG_REUSE_LATENT) != 0u;
            if (num_tasks == 0u || num_tasks > f->experts_per_layer ||
                num_tokens == 0u || num_tokens > kMaxChunkTokens ||
                layer == 0u || layer > kMoeLayers) {
                fprintf(stderr, "[k3-r1] invalid MOE_PREFILL layer=%u tasks=%u tokens=%u\n",
                        layer, num_tasks, num_tokens);
                break;
            }
            if (reuse_latent &&
                (layer != cached_latent_layer || num_tokens != cached_latent_tokens)) {
                fprintf(stderr, "[k3-r1] invalid REUSE_LATENT layer=%u/%u tokens=%u/%u\n",
                        layer, cached_latent_layer, num_tokens, cached_latent_tokens);
                break;
            }
            if (!k3_tp_recv_all(conn->fd0, tasks, num_tasks * sizeof(k3_tp_moe_task), err, sizeof(err))) {
                fprintf(stderr, "[k3-r1] MOE_PREFILL recv tasks failed: %s\n", err);
                break;
            }
            uint32_t total_rows = 0u;
            for (uint32_t i = 0u; i < num_tasks; ++i) {
                row_offs[i] = total_rows;
                total_rows += tasks[i].row_count;
            }
            if (total_rows == 0u || total_rows > kMaxPrefillRows) {
                fprintf(stderr, "[k3-r1] invalid MOE_PREFILL total_rows=%u\n", total_rows);
                break;
            }
            const size_t latent_bytes = (size_t)num_tokens * kLatentDim * sizeof(uint16_t);
            const size_t row_id_bytes = (size_t)total_rows * sizeof(uint32_t);
            const size_t out_bytes = (size_t)total_rows * kLatentDim * sizeof(uint16_t);
            if (!reuse_latent) {
                if (!k3_tp_recv_all(conn->fd0, f->h_latent_in, latent_bytes, err, sizeof(err))) {
                    fprintf(stderr, "[k3-r1] MOE_PREFILL recv latent failed: %s\n", err);
                    break;
                }
                cached_latent_layer = layer;
                cached_latent_tokens = num_tokens;
            }
            if (!k3_tp_recv_all(conn->fd0, f->h_row_ids, row_id_bytes, err, sizeof(err))) {
                fprintf(stderr, "[k3-r1] MOE_PREFILL recv row_ids failed: %s\n", err);
                break;
            }
            if (!run_moe_tasks(f, true, layer, tasks, row_offs, num_tasks, err, sizeof(err)) ||
                hipStreamSynchronize(f->compute_stream) != hipSuccess) {
                fprintf(stderr, "[k3-r1] MOE_PREFILL exec failed: %s\n", err);
                break;
            }
            if (!k3_tp_send_all(conn->fd0, f->h_out_buf, out_bytes, err, sizeof(err))) {
                fprintf(stderr, "[k3-r1] MOE_PREFILL send failed: %s\n", err);
                break;
            }
            continue;
        }
        fprintf(stderr, "[k3-r1] unknown command %u\n", hdr.cmd);
        break;
    }

    follower_pf_drain_all(f);
    if (fill_th_active) {
        if (conn->fd1 >= 0) (void)shutdown(conn->fd1, SHUT_RDWR);
        pthread_join(fill_th, NULL);
    }
    k3_tp_disconnect_client(conn);
}

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --bind0 <ip:port>           Primary RPC bind (default 0.0.0.0:%u)\n"
            "  --bind1 <ip:port>           Optional async L2 fill link (e.g. 10.10.2.2:%u)\n"
            "  --bundle-dir <dir>          K3/K3.1 Pro MZG2 bundle dir (auto-reads manifest)\n"
            "  --mzg2-dir <dir>            Local K3/K3.1 Pro MZG2 sidecar directory\n"
            "  --manifest-sha256 <hex>     Source manifest SHA-256 (with --mzg2-dir)\n"
            "  --mzg2-dir2 <dir>           Second NVMe mirror for 2-drive single-ring striping\n"
            "  --mzg2-split-pct <N>        Drive-0 split %% (10-90, default 64)\n"
            "  --r1-slots <N>              Resident L2 expert slots (0 = auto from MemAvailable)\n"
            "  --experts-per-layer <N>     896 (K3 / K3.1 Pro, default) or 384\n"
            "  --guard-gib <N>             Host RAM headroom guard in GiB (default 14)\n"
            "  --disable-r1-prefetch       Omit K3_TP_CAP_R1_PREFETCH from handshake\n"
            "  --drop-r1-prefetch-after N  Omit K3_TP_CAP_R1_PREFETCH after N sessions\n"
            "  --r1-prefetch-pattern STR   Per-session 0/1 R1-prefetch pattern (e.g. 1010)\n",
            prog, K3_TP_DEFAULT_PORT0, K3_TP_DEFAULT_PORT1);
}

}  // namespace

int main(int argc, char **argv)
{
    const char *bind0 = "0.0.0.0";
    const char *bind1 = NULL;
    const char *bundle_dir = NULL;
    const char *mzg2_dir = NULL;
    const char *mzg2_dir2 = NULL;
    const char *manifest_sha256 = NULL;
    uint32_t mzg2_split_pct = 64u;
    uint32_t r1_slots = 0u;
    uint32_t experts_per_layer = 896u;
    uint32_t guard_gib = 14u;
    bool disable_r1_prefetch = false;
    uint32_t drop_r1_pf_after = 0u;
    const char *r1_pf_pattern = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bind0") == 0 && i + 1 < argc) bind0 = argv[++i];
        else if (strcmp(argv[i], "--bind1") == 0 && i + 1 < argc) bind1 = argv[++i];
        else if (strcmp(argv[i], "--bundle-dir") == 0 && i + 1 < argc) bundle_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--manifest-sha256") == 0 && i + 1 < argc) manifest_sha256 = argv[++i];
        else if (strcmp(argv[i], "--mzg2-split-pct") == 0 && i + 1 < argc) mzg2_split_pct = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--r1-slots") == 0 && i + 1 < argc) r1_slots = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--experts-per-layer") == 0 && i + 1 < argc) experts_per_layer = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--guard-gib") == 0 && i + 1 < argc) guard_gib = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--disable-r1-prefetch") == 0) disable_r1_prefetch = true;
        else if (strcmp(argv[i], "--drop-r1-prefetch-after") == 0 && i + 1 < argc) drop_r1_pf_after = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--r1-prefetch-pattern") == 0 && i + 1 < argc) r1_pf_pattern = argv[++i];
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    char h0[128] = {0}, h1[128] = {0};
    uint16_t p0 = 0u, p1 = 0u;
    if (!k3_tp_parse_endpoint(bind0, K3_TP_DEFAULT_PORT0, h0, sizeof(h0), &p0)) {
        fprintf(stderr, "[k3-r1] invalid --bind0 '%s'\n", bind0);
        return 1;
    }
    if (bind1 && !k3_tp_parse_endpoint(bind1, K3_TP_DEFAULT_PORT1, h1, sizeof(h1), &p1)) {
        fprintf(stderr, "[k3-r1] invalid --bind1 '%s'\n", bind1);
        return 1;
    }

    K3Follower *f = (K3Follower *)calloc(1u, sizeof(*f));
    if (!f) return 1;
    f->experts_per_layer = experts_per_layer;
    f->disable_r1_prefetch = disable_r1_prefetch;
    f->drop_r1_pf_after_sessions = drop_r1_pf_after;
    if (r1_pf_pattern) {
        snprintf(f->r1_pf_pattern, sizeof(f->r1_pf_pattern), "%s", r1_pf_pattern);
    }

    char err[512] = {0};
    k3_bundle bundle;
    memset(&bundle, 0, sizeof(bundle));
    if (bundle_dir) {
        if (!k3_bundle_load(&bundle, bundle_dir, err, sizeof(err))) {
            fprintf(stderr, "[k3-r1] bundle open failed: %s\n", err);
            destroy_follower(f);
            return 1;
        }
        mzg2_dir = bundle.mzg2_path;
        manifest_sha256 = bundle.source_manifest_sha256;
        f->model_layout_crc64 = bundle.source_model_layout_crc64;
    }

    if (hipStreamCreateWithFlags(&f->compute_stream, hipStreamNonBlocking) != hipSuccess ||
        hipStreamCreateWithFlags(&f->fill_stream, hipStreamNonBlocking) != hipSuccess) {
        fprintf(stderr, "[k3-r1] hipStreamCreate failed\n");
        destroy_follower(f);
        return 1;
    }

    /* Allocate compute + mapped zero-copy wire scratch (~125 MiB total). */
    const size_t latent_bytes = (size_t)kMaxChunkTokens * kLatentDim * sizeof(uint16_t);
    const size_t batch_latent_bytes = (size_t)kMaxExpertBatch * kLatentDim * sizeof(uint16_t);
    const size_t inter_bytes = (size_t)kMaxExpertBatch * kExpertHidden * sizeof(uint16_t);
    const size_t out_bytes = (size_t)kMaxPrefillRows * kLatentDim * sizeof(uint16_t);
    const size_t row_bytes = (size_t)kMaxPrefillRows * sizeof(uint32_t);
    if (hipMalloc(&f->d_gathered, batch_latent_bytes) != hipSuccess ||
        hipMalloc(&f->d_gate, inter_bytes) != hipSuccess ||
        hipMalloc(&f->d_up, inter_bytes) != hipSuccess ||
        hipMalloc(&f->d_act, inter_bytes) != hipSuccess ||
        hipHostMalloc(&f->h_latent_in, latent_bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&f->d_latent_in, f->h_latent_in, 0) != hipSuccess ||
        hipHostMalloc(&f->h_out_buf, out_bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&f->d_out_buf, f->h_out_buf, 0) != hipSuccess ||
        hipHostMalloc(&f->h_row_ids, row_bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&f->d_row_ids, f->h_row_ids, 0) != hipSuccess ||
        hipHostMalloc(&f->fill_stage_host, kStagingBytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(&f->fill_stage_dev, f->fill_stage_host, 0) != hipSuccess ||
        hipHostMalloc(&f->fill_err_host, sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&f->fill_err_dev, f->fill_err_host, 0) != hipSuccess) {
        fprintf(stderr, "[k3-r1] scratch allocation failed\n");
        destroy_follower(f);
        return 1;
    }

    /* Open optional local MZG2 store + striped io_uring before sizing L2 pool. */
    if (mzg2_dir) {
        if (!k3_mzg2_store_open_path(&f->mzg2_store, mzg2_dir, manifest_sha256,
                                     err, sizeof(err))) {
            fprintf(stderr, "[k3-r1] MZG2 open failed: %s\n", err);
            destroy_follower(f);
            return 1;
        }
        if (mzg2_dir2) {
            if (!k3_mzg2_store_attach_mirror(f->mzg2_store, mzg2_dir2,
                                             mzg2_split_pct, err, sizeof(err))) {
                fprintf(stderr, "[k3-r1] --mzg2-dir2 attach failed: %s\n", err);
                destroy_follower(f);
                return 1;
            }
        }
        bool io_ok = hipHostMalloc(&f->io_err_host, kR1IoSlots * sizeof(uint32_t),
                                   hipHostMallocMapped) == hipSuccess &&
                     hipHostGetDevicePointer((void **)&f->io_err_dev, f->io_err_host, 0) == hipSuccess;
        struct iovec iovs[kR1IoSlots];
        for (uint32_t s = 0u; io_ok && s < kR1IoSlots; ++s) {
            io_ok = hipHostMalloc(&f->io_stage_host[s], kStagingBytes,
                                  hipHostMallocMapped) == hipSuccess &&
                    hipHostGetDevicePointer(&f->io_stage_dev[s], f->io_stage_host[s], 0) == hipSuccess &&
                    hipMalloc(&f->io_temp_dev[s], kExpertBytes) == hipSuccess &&
                    hipEventCreateWithFlags(&f->io_slot_done[s], hipEventDisableTiming) == hipSuccess;
            if (io_ok) {
                iovs[s].iov_base = f->io_stage_host[s];
                iovs[s].iov_len = kStagingBytes;
            }
        }
        const bool dual = k3_mzg2_store_has_mirror(f->mzg2_store);
        if (!io_ok || !k3_striped_io_create(&f->mzg2_ring, iovs, kR1IoSlots, dual,
                                            err, sizeof(err))) {
            fprintf(stderr, "[k3-r1] striped io_uring init failed: %s\n", err);
            destroy_follower(f);
            return 1;
        }
        /* Allocate disjoint 2-bank Rank-1 R-Lens decode prefetch ring (~107 MiB). */
        bool pf_ok = hipHostMalloc(&f->pf_err_host, kR1PfMaxQd * sizeof(uint32_t),
                                   hipHostMallocMapped) == hipSuccess &&
                     hipHostGetDevicePointer((void **)&f->pf_err_dev, f->pf_err_host, 0) == hipSuccess;
        struct iovec pf_iovs[kR1PfSlots];
        for (uint32_t s = 0u; pf_ok && s < kR1PfSlots; ++s) {
            pf_ok = hipHostMalloc(&f->pf_stage_host[s], kStagingBytes,
                                  hipHostMallocMapped) == hipSuccess &&
                    hipHostGetDevicePointer(&f->pf_stage_dev[s], f->pf_stage_host[s], 0) == hipSuccess;
            if (pf_ok) {
                pf_iovs[s].iov_base = f->pf_stage_host[s];
                pf_iovs[s].iov_len = kStagingBytes;
            }
        }
        for (uint32_t j = 0u; pf_ok && j < kR1PfMaxQd; ++j) {
            pf_ok = hipMalloc(&f->pf_temp_dev[j], kExpertBytes) == hipSuccess;
        }
        if (!pf_ok || !k3_striped_io_create(&f->pf_ring, pf_iovs, kR1PfSlots, dual,
                                            err, sizeof(err))) {
            fprintf(stderr, "[k3-r1] prefetch io_uring init failed: %s\n", err);
            destroy_follower(f);
            return 1;
        }
        fprintf(stderr, "[k3-r1] local MZG2 enabled: %s%s%s (r1_pf_qd=%u)\n",
                mzg2_dir, dual ? " + " : "", dual ? mzg2_dir2 : "", kR1PfMaxQd);
    }

    /* Size and allocate resident L2 expert pool respecting MemAvailable guard. */
    double avail_gib = 0.0;
    if (r1_slots == 0u && read_mem_available_gib(&avail_gib)) {
        double budget_gib = avail_gib - (double)guard_gib;
        if (budget_gib < 1.0) budget_gib = 1.0;
        const double slot_gib = (double)kExpertBytes / (1024.0 * 1024.0 * 1024.0);
        r1_slots = (uint32_t)(budget_gib / slot_gib);
    }
    const uint32_t max_slots = kMaxExpertChunks * kExpertsPerChunk;
    if (r1_slots > max_slots) r1_slots = max_slots;
    if (r1_slots == 0u) r1_slots = 256u;

    uint32_t remaining = r1_slots;
    while (remaining > 0u && f->chunk_count < kMaxExpertChunks) {
        const uint32_t take = remaining > kExpertsPerChunk ? kExpertsPerChunk : remaining;
        if (hipMalloc(&f->slot_chunks[f->chunk_count],
                      (size_t)take * kExpertBytes) != hipSuccess) {
            break;
        }
        f->chunk_count++;
        f->r1_total_slots += take;
        remaining -= take;
    }
    fprintf(stderr, "[k3-r1] allocated %u resident L2 expert slots (%.2f GiB)\n",
            f->r1_total_slots,
            (double)f->r1_total_slots * (double)kExpertBytes / (1024.0 * 1024.0 * 1024.0));
    print_mem("ready");

    k3_tp_conn conn;
    k3_tp_conn_init(&conn);
    if (!k3_tp_listen(&conn, h0, p0, bind1 ? h1 : NULL, bind1 ? p1 : 0u,
                      NULL, NULL, err, sizeof(err))) {
        fprintf(stderr, "[k3-r1] listen failed: %s\n", err);
        destroy_follower(f);
        return 1;
    }
    fprintf(stderr, "[k3-r1] listening on %s:%u%s%s\n",
            h0, (unsigned)p0, bind1 ? " + link1=" : "", bind1 ? bind1 : "");

    while (!g_stop) {
        struct pollfd pfd;
        pfd.fd = conn.listen_fd0;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int prc = poll(&pfd, 1, 250);
        if (prc <= 0) continue;
        if (!k3_tp_accept(&conn, err, sizeof(err))) {
            if (g_stop) break;
            fprintf(stderr, "[k3-r1] accept error: %s\n", err);
            usleep(200000);
            continue;
        }
        serve_session(f, &conn);
    }

    k3_tp_conn_close(&conn);
    destroy_follower(f);
    return 0;
}

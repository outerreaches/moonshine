#include "ergo_mzg2.h"
#include "ergo_worker.h"
#include "k3_io_uring.h"
#include "k3_rocm_ops.h"
#include "k3_safetensors.h"

#include <hip/hip_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double elapsed_s(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

static uint64_t align_up(uint64_t v, uint64_t a)
{
    return (v + a - 1u) / a * a;
}

struct MicroResult {
    double   seconds;
    uint64_t bytes_read;
    double   ms_per_expert;
    double   eff_raw_gibs;
    double   phys_gibs;
};

/*
 * Microbenchmark directly testing concurrent NVMe O_DIRECT QD2 + GPU compute
 * (shared/MXFP4 GEMVs + optional MZG2 GPU rANS decode) on one layer across
 * `count` real experts. Directly catches unified-memory / GPU-decode contention.
 */
static bool bench_layer_micro(const k3_st_model     *st_model,
                              ergo_mzg2_store       *mzg2_store,
                              uint32_t               layer,
                              uint32_t               count,
                              bool                   use_mzg2,
                              bool                   with_concurrent_compute,
                              MicroResult           *out,
                              char                  *error,
                              size_t                 error_size)
{
    const uint32_t kSlots = 4u;
    const uint64_t kSlotBytes = UINT64_C(36) * 1024u * 1024u;
    const uint64_t kSubCap[4] = {
        ERGO_EXPERT_UP_PACKED_BYTES + 8192u,
        ERGO_EXPERT_UP_SCALE_BYTES + 8192u,
        ERGO_EXPERT_DOWN_PACKED_BYTES + 8192u,
        ERGO_EXPERT_DOWN_SCALE_BYTES + 8192u,
    };
    const uint64_t kSubOff[4] = {
        0u, kSubCap[0], kSubCap[0] + kSubCap[1], kSubCap[0] + kSubCap[1] + kSubCap[2]
    };
    const uint64_t kCanonOff[4] = {
        0u,
        ERGO_EXPERT_UP_PACKED_BYTES,
        ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES,
        ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES +
            ERGO_EXPERT_DOWN_PACKED_BYTES,
    };

    void *host_buf[kSlots];
    void *dev_buf[kSlots];
    uint8_t *mzg2_dst[kSlots];
    hipEvent_t ev[kSlots];
    bool ev_armed[kSlots];
    memset(host_buf, 0, sizeof host_buf);
    memset(dev_buf, 0, sizeof dev_buf);
    memset(mzg2_dst, 0, sizeof mzg2_dst);
    memset(ev, 0, sizeof ev);
    memset(ev_armed, 0, sizeof ev_armed);

    hipStream_t stream = nullptr;
    uint32_t *err_h = nullptr, *err_d = nullptr;
    uint16_t *x_dev = nullptr, *inter_dev = nullptr, *y_dev = nullptr;
    k3_io_uring *ring = nullptr;

    auto cleanup = [&]() {
        k3_io_uring_destroy(ring);
        if (stream) (void)hipStreamSynchronize(stream);
        for (uint32_t s = 0u; s < kSlots; s++) {
            if (ev[s]) (void)hipEventDestroy(ev[s]);
            (void)hipFree(mzg2_dst[s]);
            if (host_buf[s]) (void)hipHostFree(host_buf[s]);
        }
        if (err_h) (void)hipHostFree(err_h);
        (void)hipFree(x_dev);
        (void)hipFree(inter_dev);
        (void)hipFree(y_dev);
        if (stream) (void)hipStreamDestroy(stream);
    };

    if (hipStreamCreate(&stream) != hipSuccess ||
        hipHostMalloc(&err_h, kSlots * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&err_d, err_h, 0) != hipSuccess ||
        hipMalloc(&x_dev, ERGO_HIDDEN_SIZE * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&inter_dev, ERGO_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&y_dev, ERGO_HIDDEN_SIZE * sizeof(uint16_t)) != hipSuccess) {
        snprintf(error, error_size, "micro bench alloc failed");
        cleanup();
        return false;
    }
    (void)hipMemset(x_dev, 0x3c, ERGO_HIDDEN_SIZE * sizeof(uint16_t));
    memset(err_h, 0, kSlots * sizeof(uint32_t));

    struct iovec mzg2_iov[kSlots];
    struct iovec raw_iov[kSlots * 4u];
    for (uint32_t s = 0u; s < kSlots; s++) {
        if (hipHostMalloc(&host_buf[s], kSlotBytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&dev_buf[s], host_buf[s], 0) != hipSuccess ||
            hipMalloc(&mzg2_dst[s], ERGO_EXPERT_TOTAL_BYTES) != hipSuccess ||
            hipEventCreateWithFlags(&ev[s], hipEventDisableTiming) != hipSuccess) {
            snprintf(error, error_size, "micro slot alloc failed");
            cleanup();
            return false;
        }
        mzg2_iov[s].iov_base = host_buf[s];
        mzg2_iov[s].iov_len = kSlotBytes;
        for (uint32_t p = 0u; p < 4u; p++) {
            raw_iov[s * 4u + p].iov_base = (uint8_t *)host_buf[s] + kSubOff[p];
            raw_iov[s * 4u + p].iov_len = kSubCap[p];
        }
    }
    if (!k3_io_uring_create(&ring, use_mzg2 ? mzg2_iov : raw_iov,
                            use_mzg2 ? kSlots : (kSlots * 4u),
                            error, error_size)) {
        cleanup();
        return false;
    }

    /* Pseudo-random stride over 256 experts (avoids sequential prefetch bias). */
    uint32_t experts[256];
    for (uint32_t i = 0u; i < count; i++) {
        experts[i] = (i * 37u + 13u) % ERGO_ROUTED_EXPERTS_PER_LAYER;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t total_bytes = 0u;

    if (use_mzg2) {
        uint32_t next_i = 0u, done_i = 0u, inflight = 0u;
        const uint32_t qd = 2u;
        auto submit_one = [&]() -> bool {
            const uint32_t s = next_i % kSlots;
            if (ev_armed[s]) {
                (void)hipEventSynchronize(ev[s]);
                if (err_h[s] != 0u) {
                    snprintf(error, error_size, "MZG2 decode err 0x%x", err_h[s]);
                    return false;
                }
                ev_armed[s] = false;
            }
            ergo_mzg2_span sp;
            if (!ergo_mzg2_store_span(mzg2_store, layer, experts[next_i], &sp)) {
                snprintf(error, error_size, "missing MZG2 span L%u E%u", layer, experts[next_i]);
                return false;
            }
            k3_io_request req;
            req.fd = sp.direct_fd;
            req.offset = sp.offset;
            req.bytes = sp.bytes;
            req.buffer_index = (uint16_t)s;
            req.user_data = ((uint64_t)next_i << 8u) | s;
            if (!k3_io_uring_submit(ring, &req, 1u, error, error_size)) return false;
            next_i++;
            inflight++;
            return true;
        };
        while (next_i < count && inflight < qd) {
            if (!submit_one()) { cleanup(); return false; }
        }
        while (done_i < count) {
            k3_io_completion comps[kSlots];
            uint16_t got = 0u;
            if (!k3_io_uring_wait(ring, comps, kSlots, &got, error, error_size)) {
                cleanup(); return false;
            }
            inflight -= got;
            for (uint16_t c = 0u; c < got; c++) {
                const uint32_t idx = (uint32_t)(comps[c].user_data >> 8u);
                const uint32_t s = (uint32_t)(comps[c].user_data & 0xffu);
                if (comps[c].result <= 0) {
                    snprintf(error, error_size, "MZG2 read failed res=%d", comps[c].result);
                    cleanup(); return false;
                }
                total_bytes += (uint64_t)comps[c].result;
                if (!ergo_mzg2_store_launch(mzg2_store, layer, experts[idx],
                                            host_buf[s], dev_buf[s],
                                            (uint32_t)comps[c].result,
                                            mzg2_dst[s], err_d + s, stream,
                                            error, error_size)) {
                    cleanup(); return false;
                }
                if (with_concurrent_compute) {
                    if (!k3_rocm_mxfp4_gemv_bf16(inter_dev,
                                                 mzg2_dst[s] + kCanonOff[0],
                                                 mzg2_dst[s] + kCanonOff[1],
                                                 x_dev, ERGO_MOE_INTERMEDIATE_SIZE,
                                                 ERGO_HIDDEN_SIZE, stream) ||
                        !k3_rocm_mxfp4_gemv_bf16(y_dev,
                                                 mzg2_dst[s] + kCanonOff[2],
                                                 mzg2_dst[s] + kCanonOff[3],
                                                 inter_dev, ERGO_HIDDEN_SIZE,
                                                 ERGO_MOE_INTERMEDIATE_SIZE, stream)) {
                        snprintf(error, error_size, "MXFP4 GEMV failed");
                        cleanup(); return false;
                    }
                }
                (void)hipEventRecord(ev[s], stream);
                ev_armed[s] = true;
                done_i++;
            }
            while (next_i < count && inflight < qd) {
                if (!submit_one()) { cleanup(); return false; }
            }
        }
        (void)hipStreamSynchronize(stream);
        for (uint32_t s = 0u; s < kSlots; s++) {
            if (ev_armed[s] && err_h[s] != 0u) {
                snprintf(error, error_size, "final MZG2 decode err 0x%x", err_h[s]);
                cleanup(); return false;
            }
        }
    } else {
        /* Raw 4-span O_DIRECT QD2 + optional concurrent MXFP4 GEMV + cache D2D copy. */
        uint32_t next_i = 0u, next_p = 0u, inflight = 0u, done_experts = 0u;
        uint32_t spans_done[256];
        uint64_t head_pads[256][4];
        memset(spans_done, 0, sizeof spans_done);
        memset(head_pads, 0, sizeof head_pads);
        const uint32_t qd = 2u;

        auto submit_raw_one = [&]() -> bool {
            const uint32_t s = next_i % kSlots;
            if (next_p == 0u && ev_armed[s]) {
                (void)hipEventSynchronize(ev[s]);
                ev_armed[s] = false;
            }
            ergo_expert_spans es;
            if (!ergo_resolve_expert_spans(st_model, layer, experts[next_i], &es,
                                           error, error_size)) {
                return false;
            }
            const uint64_t offs[4] = {
                es.up_packed_offset, es.up_scale_offset,
                es.down_packed_offset, es.down_scale_offset
            };
            const uint64_t lens[4] = {
                es.up_packed_bytes, es.up_scale_bytes,
                es.down_packed_bytes, es.down_scale_bytes
            };
            const uint64_t al = offs[next_p] & ~UINT64_C(4095);
            const uint64_t pad = offs[next_p] - al;
            const uint64_t rlen = align_up(pad + lens[next_p], 4096u);
            head_pads[next_i][next_p] = pad;
            k3_io_request req;
            req.fd = st_model->shards[es.shard].direct_fd;
            req.offset = al;
            req.bytes = (uint32_t)rlen;
            req.buffer_index = (uint16_t)(s * 4u + next_p);
            req.user_data = ((uint64_t)next_i << 16u) | ((uint64_t)s << 8u) | next_p;
            if (!k3_io_uring_submit(ring, &req, 1u, error, error_size)) return false;
            inflight++;
            next_p++;
            if (next_p == 4u) {
                next_p = 0u;
                next_i++;
            }
            return true;
        };

        while (next_i < count && inflight < qd) {
            if (!submit_raw_one()) { cleanup(); return false; }
        }
        while (done_experts < count) {
            k3_io_completion comps[16];
            uint16_t got = 0u;
            if (!k3_io_uring_wait(ring, comps, 16u, &got, error, error_size)) {
                cleanup(); return false;
            }
            inflight -= got;
            for (uint16_t c = 0u; c < got; c++) {
                const uint32_t idx = (uint32_t)(comps[c].user_data >> 16u);
                const uint32_t s = (uint32_t)((comps[c].user_data >> 8u) & 0xffu);
                if (comps[c].result <= 0) {
                    snprintf(error, error_size, "raw read failed res=%d", comps[c].result);
                    cleanup(); return false;
                }
                total_bytes += (uint64_t)comps[c].result;
                spans_done[idx]++;
                if (spans_done[idx] == 4u) {
                    const uint8_t *b = (const uint8_t *)dev_buf[s];
                    if (with_concurrent_compute) {
                        if (!k3_rocm_mxfp4_gemv_bf16(inter_dev,
                                                     b + kSubOff[0] + head_pads[idx][0],
                                                     b + kSubOff[1] + head_pads[idx][1],
                                                     x_dev, ERGO_MOE_INTERMEDIATE_SIZE,
                                                     ERGO_HIDDEN_SIZE, stream) ||
                            !k3_rocm_mxfp4_gemv_bf16(y_dev,
                                                     b + kSubOff[2] + head_pads[idx][2],
                                                     b + kSubOff[3] + head_pads[idx][3],
                                                     inter_dev, ERGO_HIDDEN_SIZE,
                                                     ERGO_MOE_INTERMEDIATE_SIZE, stream)) {
                            snprintf(error, error_size, "raw MXFP4 GEMV failed");
                            cleanup(); return false;
                        }
                    }
                    (void)hipEventRecord(ev[s], stream);
                    ev_armed[s] = true;
                    done_experts++;
                }
            }
            while (next_i < count && inflight < qd) {
                if (!submit_raw_one()) { cleanup(); return false; }
            }
        }
        (void)hipStreamSynchronize(stream);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double secs = elapsed_s(t0, t1);
    out->seconds = secs;
    out->bytes_read = total_bytes;
    out->ms_per_expert = secs * 1000.0 / (double)count;
    out->eff_raw_gibs =
        ((double)count * (double)ERGO_EXPERT_TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0)) / secs;
    out->phys_gibs = ((double)total_bytes / (1024.0 * 1024.0 * 1024.0)) / secs;
    cleanup();
    return true;
}

static bool run_negative_mzg2_tests(const char *mzg2_dir,
                                    const char *manifest_sha256,
                                    char       *error,
                                    size_t      error_size)
{
    /* 1. Wrong manifest SHA-256 MUST fail closed. */
    ergo_mzg2_store *bad = nullptr;
    char tmp_err[256];
    if (ergo_mzg2_store_open_path(
            &bad, mzg2_dir,
            "0000000000000000000000000000000000000000000000000000000000000000",
            false, tmp_err, sizeof tmp_err)) {
        ergo_mzg2_store_destroy(bad);
        snprintf(error, error_size, "bad manifest SHA-256 was not rejected");
        return false;
    }

    /* 2. Flip 1 bit in a real Layer 1 payload -> GPU decode MUST flag checksum/state error! */
    ergo_mzg2_store *store = nullptr;
    if (!ergo_mzg2_store_open_path(&store, mzg2_dir, manifest_sha256, false,
                                   error, error_size)) {
        return false;
    }
    ergo_mzg2_span sp;
    if (!ergo_mzg2_store_span(store, 1u, 0u, &sp)) {
        ergo_mzg2_store_destroy(store);
        snprintf(error, error_size, "missing L1 E0 span");
        return false;
    }
    void *bh = nullptr, *bd = nullptr;
    uint32_t *eh = nullptr, *ed = nullptr;
    uint8_t *dst = nullptr;
    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);
    (void)hipHostMalloc(&bh, sp.bytes, hipHostMallocMapped);
    (void)hipHostGetDevicePointer(&bd, bh, 0);
    (void)hipHostMalloc(&eh, sizeof(uint32_t), hipHostMallocMapped);
    (void)hipHostGetDevicePointer((void **)&ed, eh, 0);
    (void)hipMalloc(&dst, ERGO_EXPERT_TOTAL_BYTES);

    ssize_t got = pread(sp.direct_fd, bh, sp.bytes, (off_t)sp.offset);
    if (got != (ssize_t)sp.bytes) {
        snprintf(error, error_size, "pread L1 E0 failed");
        ergo_mzg2_store_destroy(store);
        return false;
    }

    /* Also time isolated GPU decode of one real Layer 1 expert! */
    struct timespec d0, d1;
    for (int warmup = 0; warmup < 3; warmup++) {
        (void)ergo_mzg2_store_launch(store, 1u, 0u, bh, bd, sp.bytes, dst, ed, st,
                                     tmp_err, sizeof tmp_err);
    }
    (void)hipStreamSynchronize(st);
    clock_gettime(CLOCK_MONOTONIC, &d0);
    for (int r = 0; r < 20; r++) {
        (void)ergo_mzg2_store_launch(store, 1u, 0u, bh, bd, sp.bytes, dst, ed, st,
                                     tmp_err, sizeof tmp_err);
    }
    (void)hipStreamSynchronize(st);
    clock_gettime(CLOCK_MONOTONIC, &d1);
    const double dec_ms = elapsed_s(d0, d1) * 1000.0 / 20.0;
    printf("[Isolated GPU rANS decode L1 E0] %.3f ms/expert (%.1f GiB/s decoded, err=0x%x)\n",
           dec_ms, (double)ERGO_EXPERT_TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0) / (dec_ms * 1e-3),
           *eh);
    if (*eh != 0u) {
        snprintf(error, error_size, "clean L1 E0 decode returned error 0x%x", *eh);
        ergo_mzg2_store_destroy(store);
        return false;
    }

    /* Flip 1 bit in payload middle -> MUST trigger non-zero error_flags! */
    const auto *hdr = (const ergo_mzg2_block_header *)bh;
    uint8_t *bytes = (uint8_t *)bh;
    bytes[hdr->payload_offset + 512u] ^= 0x01u;
    if (!ergo_mzg2_store_launch(store, 1u, 0u, bh, bd, sp.bytes, dst, ed, st,
                                tmp_err, sizeof tmp_err) ||
        hipStreamSynchronize(st) != hipSuccess) {
        snprintf(error, error_size, "corrupted launch failed unexpectedly");
        ergo_mzg2_store_destroy(store);
        return false;
    }
    if (*eh == 0u) {
        snprintf(error, error_size, "1-bit corrupted MZG2 payload was NOT caught by GPU!");
        ergo_mzg2_store_destroy(store);
        return false;
    }
    printf("[Negative MZG2 Tests] bad manifest refused + 1-bit payload flip caught (err=0x%x): PASS\n",
           *eh);

    (void)hipFree(dst);
    (void)hipHostFree(eh);
    (void)hipHostFree(bh);
    (void)hipStreamDestroy(st);
    ergo_mzg2_store_destroy(store);
    return true;
}

int main(int argc, char **argv)
{
    const char *root = nullptr;
    const char *index_path = nullptr;
    const char *mzg2_dir = nullptr;
    const char *manifest_sha256 = nullptr;
    uint32_t partial_shards = 5u;
    uint32_t micro_count = 64u;
    uint32_t abba_steps = 16u;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) root = argv[++i];
        else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) index_path = argv[++i];
        else if (strcmp(argv[i], "--mzg2") == 0 && i + 1 < argc) mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--manifest-sha256") == 0 && i + 1 < argc) manifest_sha256 = argv[++i];
        else if (strcmp(argv[i], "--partial") == 0 && i + 1 < argc) partial_shards = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--micro-count") == 0 && i + 1 < argc) micro_count = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--abba-steps") == 0 && i + 1 < argc) abba_steps = (uint32_t)strtoul(argv[++i], NULL, 10);
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!root || !mzg2_dir || !manifest_sha256) {
        fprintf(stderr,
                "usage: %s --root <dir> [--index <path>] --mzg2 <dir> --manifest-sha256 <hex>\n",
                argv[0]);
        return 2;
    }

    char err[512];
    if (!run_negative_mzg2_tests(mzg2_dir, manifest_sha256, err, sizeof err)) {
        fprintf(stderr, "FAIL negative MZG2 tests: %s\n", err);
        return 1;
    }

    /* ---- Part 1: Per-layer Concurrent-Compute Direct-I/O ABBA Microbenchmark ---- */
    ergo_manifest manifest;
    const bool mok = index_path ? ergo_manifest_load_file(&manifest, index_path, err, sizeof err)
                                : ergo_manifest_load(&manifest, root, err, sizeof err);
    k3_st_model st_model;
    if (!mok || !ergo_manifest_open_shard_prefix(&manifest, root, partial_shards,
                                                 &st_model, err, sizeof err)) {
        fprintf(stderr, "open raw shards failed: %s\n", err);
        return 1;
    }
    ergo_mzg2_store *store = nullptr;
    if (!ergo_mzg2_store_open_path(&store, mzg2_dir, manifest_sha256, false,
                                   err, sizeof err)) {
        fprintf(stderr, "open MZG2 failed: %s\n", err);
        return 1;
    }

    printf("\n=== Part 1: Concurrent-Compute Direct-I/O Contention ABBA (%u experts/arm, QD2) ===\n",
           micro_count);
    for (uint32_t layer = 1u; layer <= 2u; layer++) {
        MicroResult a1, b1, b2, a2;
        if (!bench_layer_micro(&st_model, store, layer, micro_count, false, true, &a1, err, sizeof err) ||
            !bench_layer_micro(&st_model, store, layer, micro_count, true,  true, &b1, err, sizeof err) ||
            !bench_layer_micro(&st_model, store, layer, micro_count, true,  true, &b2, err, sizeof err) ||
            !bench_layer_micro(&st_model, store, layer, micro_count, false, true, &a2, err, sizeof err)) {
            fprintf(stderr, "micro bench L%u failed: %s\n", layer, err);
            return 1;
        }
        const double raw_ms = 0.5 * (a1.ms_per_expert + a2.ms_per_expert);
        const double mz2_ms = 0.5 * (b1.ms_per_expert + b2.ms_per_expert);
        const double speedup = raw_ms / mz2_ms;
        printf("Layer %u (%s):\n"
               "  Raw A1=%.2fms (%.2f GiB/s)  A2=%.2fms (%.2f GiB/s)  mean=%.2f ms/exp\n"
               "  MZ2 B1=%.2fms (phys %.2f, eff %.2f GiB/s)  B2=%.2fms (phys %.2f, eff %.2f GiB/s)  mean=%.2f ms/exp\n"
               "  => Speedup = %.3fx (%+.1f%%)\n",
               layer, layer == 1u ? "sparse down_proj" : "dense down_proj",
               a1.ms_per_expert, a1.eff_raw_gibs, a2.ms_per_expert, a2.eff_raw_gibs, raw_ms,
               b1.ms_per_expert, b1.phys_gibs, b1.eff_raw_gibs,
               b2.ms_per_expert, b2.phys_gibs, b2.eff_raw_gibs, mz2_ms,
               speedup, (speedup - 1.0) * 100.0);
    }

    ergo_mzg2_store_destroy(store);
    k3_st_model_close(&st_model);
    ergo_manifest_free(&manifest);

    /* ---- Part 2: End-to-End Real ergo_worker ABBA (L0 Dense + L1 MoE + L2 MoE,
     *              100% MoE layers covered by MZG2, cold-cache + bit-exactness!) ---- */
    printf("\n=== Part 2: End-to-End ergo_worker ABBA (L0-L2, %u cold-miss decode steps, bit-exact check) ===\n",
           abba_steps);
    ergo_worker_config cfg;
    ergo_worker_config_init(&cfg);
    cfg.model_root = root;
    cfg.index_path = index_path;
    cfg.partial_shards = partial_shards;
    cfg.max_layers = 3u; /* L0 dense + L1 MoE + L2 MoE */
    cfg.max_context = 4096u;
    cfg.chunk_tokens = 16u;
    cfg.cache_slots = 0u; /* force 100% misses to expose pure I/O + GPU decode contention */
    cfg.io_qd = 2u;
    cfg.pre_touch = false;
    cfg.skip_lm_head = true;

    ergo_worker *w = nullptr;
    if (!ergo_worker_create(&w, &cfg, err, sizeof err)) {
        fprintf(stderr, "ergo_worker_create failed: %s\n", err);
        return 1;
    }
    ergo_mzg2_store *wstore = nullptr;
    if (!ergo_mzg2_store_open_path(&wstore, mzg2_dir, manifest_sha256, false,
                                   err, sizeof err)) {
        fprintf(stderr, "open worker MZG2 store failed: %s\n", err);
        ergo_worker_destroy(w);
        return 1;
    }

    const uint32_t toks[24] = {
        4536u, 7u, 3630u, 711u, 267u, 11850u, 17901u, 16171u,
        15u, 248u, 7u, 9642u, 314u, 2718u, 1618u, 42u,
        100u, 200u, 300u, 400u, 500u, 600u, 700u, 800u
    };
    const uint32_t n = abba_steps <= 24u ? abba_steps : 24u;
    float *h_raw = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    float *h_mz2 = (float *)malloc(ERGO_HIDDEN_SIZE * sizeof(float));
    uint64_t fp_raw = 0u, fp_mz2 = 0u;
    double arm_ms[4] = {0.0, 0.0, 0.0, 0.0};
    const bool arm_mzg2[4] = {false, true, true, false};

    for (int arm = 0; arm < 4; arm++) {
        if (!ergo_worker_attach_mzg2(w, arm_mzg2[arm] ? wstore : nullptr, false,
                                     err, sizeof err)) {
            fprintf(stderr, "attach_mzg2 failed: %s\n", err);
            return 1;
        }
        ergo_worker_reset_state(w);
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (uint32_t i = 0u; i < n; i++) {
            if (!ergo_worker_decode_token(w, toks[i], false, nullptr, err, sizeof err)) {
                fprintf(stderr, "arm %d decode tok %u failed: %s\n", arm, i, err);
                return 1;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        arm_ms[arm] = elapsed_s(t0, t1) * 1000.0 / (double)n;
        if (arm == 0) {
            fp_raw = ergo_worker_kv_fingerprint(w);
            (void)ergo_worker_copy_last_hidden(w, h_raw, err, sizeof err);
        } else if (arm == 1) {
            fp_mz2 = ergo_worker_kv_fingerprint(w);
            (void)ergo_worker_copy_last_hidden(w, h_mz2, err, sizeof err);
        }
        printf("  Arm %d (%s): %.2f ms/tok  fp=0x%016llx\n",
               arm, arm_mzg2[arm] ? "MZG2" : "RAW ", arm_ms[arm],
               (unsigned long long)ergo_worker_kv_fingerprint(w));
    }

    const bool kv_exact = (fp_raw == fp_mz2);
    const bool hid_exact = (memcmp(h_raw, h_mz2, ERGO_HIDDEN_SIZE * sizeof(float)) == 0);
    const double raw_mean = 0.5 * (arm_ms[0] + arm_ms[3]);
    const double mz2_mean = 0.5 * (arm_ms[1] + arm_ms[2]);
    const double e2e_speedup = raw_mean / mz2_mean;
    printf("End-to-End ABBA summary (L0-L2 all-miss):\n"
           "  RAW mean=%.2f ms/tok  MZG2 mean=%.2f ms/tok  speedup=%.3fx (%+.1f%%)\n"
           "  Bit-exactness: kv_fp_match=%d  hidden_bit_exact=%d\n",
           raw_mean, mz2_mean, e2e_speedup, (e2e_speedup - 1.0) * 100.0,
           kv_exact ? 1 : 0, hid_exact ? 1 : 0);

    free(h_raw);
    free(h_mz2);
    ergo_worker_attach_mzg2(w, nullptr, false, err, sizeof err);
    ergo_mzg2_store_destroy(wstore);
    ergo_worker_destroy(w);

    if (!kv_exact || !hid_exact) {
        fprintf(stderr, "FAIL: MZG2 end-to-end output was NOT bit-identical to RAW!\n");
        return 1;
    }
    printf("ergo_mzg2_contention_gate: PASS (BIT-EXACT)\n");
    return 0;
}

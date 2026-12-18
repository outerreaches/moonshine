#include "ergo_rocm_ops.h"
#include "k3_io_uring.h"
#include "nc5f_architecture.h"
#include "nc5f_gguf.h"
#include "nc5f_mzg2.h"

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

struct BenchResult {
    double   seconds;
    uint64_t bytes_read;
    double   ms_per_expert;
    double   eff_raw_gibs;
    double   phys_gibs;
};

static bool bench_gpu_decode_only(nc5f_mzg2_store *store,
                                  uint32_t         layer,
                                  uint32_t         count,
                                  bool             from_device_copy,
                                  double          *out_ms_per_expert,
                                  double          *out_logical_gibs,
                                  char            *error,
                                  size_t           error_size)
{
    const uint32_t max_blk = nc5f_mzg2_store_max_block_bytes(store);
    const uint32_t kBufs = 8u;
    void *host_b[kBufs] = {};
    void *dev_b[kBufs] = {};
    uint8_t *vram_b[kBufs] = {};
    uint32_t blk_sz[kBufs] = {};
    uint32_t exps[kBufs] = {};
    uint8_t *dst_dev = nullptr;
    uint32_t *err_h = nullptr, *err_d = nullptr;
    hipStream_t stream = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;

    auto cleanup = [&]() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (ev1) (void)hipEventDestroy(ev1);
        if (ev0) (void)hipEventDestroy(ev0);
        for (uint32_t i = 0u; i < kBufs; ++i) {
            if (vram_b[i]) (void)hipFree(vram_b[i]);
            if (host_b[i]) (void)hipHostFree(host_b[i]);
        }
        if (dst_dev) (void)hipFree(dst_dev);
        if (err_h) (void)hipHostFree(err_h);
        if (stream) (void)hipStreamDestroy(stream);
    };

    if (hipStreamCreate(&stream) != hipSuccess ||
        hipEventCreate(&ev0) != hipSuccess ||
        hipEventCreate(&ev1) != hipSuccess ||
        hipMalloc(&dst_dev, NC5F_MZG2_EXPERT_BYTES) != hipSuccess ||
        hipHostMalloc(&err_h, sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&err_d, err_h, 0) != hipSuccess) {
        snprintf(error, error_size, "gpu decode bench alloc failed");
        cleanup();
        return false;
    }

    for (uint32_t i = 0u; i < kBufs; ++i) {
        exps[i] = (i * 37u + 13u) % NC5F_ROUTED_EXPERTS_PER_LAYER;
        nc5f_mzg2_span sp{};
        if (!nc5f_mzg2_store_span(store, layer, exps[i], &sp)) {
            snprintf(error, error_size, "missing span L%u E%u", layer, exps[i]);
            cleanup();
            return false;
        }
        blk_sz[i] = sp.bytes;
        if (hipHostMalloc(&host_b[i], max_blk, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&dev_b[i], host_b[i], 0) != hipSuccess) {
            snprintf(error, error_size, "host alloc failed");
            cleanup();
            return false;
        }
        uint64_t rem = sp.bytes, off = sp.offset;
        uint8_t *p = static_cast<uint8_t *>(host_b[i]);
        while (rem > 0u) {
            ssize_t r = pread(sp.direct_fd, p, rem, static_cast<off_t>(off));
            if (r <= 0) { snprintf(error, error_size, "pread failed"); cleanup(); return false; }
            p += r; off += static_cast<uint64_t>(r); rem -= static_cast<uint64_t>(r);
        }
        if (from_device_copy) {
            if (hipMalloc(&vram_b[i], sp.bytes) != hipSuccess ||
                hipMemcpy(vram_b[i], host_b[i], sp.bytes, hipMemcpyHostToDevice) != hipSuccess) {
                snprintf(error, error_size, "vram copy failed");
                cleanup();
                return false;
            }
        }
    }

    for (uint32_t w = 0u; w < 8u; ++w) {
        uint32_t i = w % kBufs;
        if (!nc5f_mzg2_store_launch(store, layer, exps[i], host_b[i],
                                    from_device_copy ? (const void *)vram_b[i] : dev_b[i],
                                    blk_sz[i], dst_dev, err_d, stream, error, error_size)) {
            cleanup();
            return false;
        }
    }
    (void)hipStreamSynchronize(stream);

    (void)hipEventRecord(ev0, stream);
    for (uint32_t t = 0u; t < count; ++t) {
        uint32_t i = t % kBufs;
        if (!nc5f_mzg2_store_launch(store, layer, exps[i], host_b[i],
                                    from_device_copy ? (const void *)vram_b[i] : dev_b[i],
                                    blk_sz[i], dst_dev, err_d, stream, error, error_size)) {
            cleanup();
            return false;
        }
    }
    (void)hipEventRecord(ev1, stream);
    (void)hipStreamSynchronize(stream);
    if (*err_h != 0u) {
        snprintf(error, error_size, "decode error_flags=0x%x", *err_h);
        cleanup();
        return false;
    }
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, ev0, ev1);
    *out_ms_per_expert = (double)ms / (double)count;
    *out_logical_gibs =
        ((double)count * NC5F_MZG2_EXPERT_BYTES / (1024.0 * 1024.0 * 1024.0)) /
        ((double)ms * 1e-3);
    cleanup();
    return true;
}

static bool bench_nvme_stream(const nc5f_gguf_model *gguf,
                              nc5f_mzg2_store       *mzg2_store,
                              uint32_t               layer,
                              uint32_t               count,
                              bool                   use_mzg2,
                              bool                   with_concurrent_compute,
                              uint32_t               qd,
                              BenchResult           *out,
                              char                  *error,
                              size_t                 error_size)
{
    const uint32_t kSlots = 8u;
    const uint64_t kMzg2SlotBytes = align_up(
        use_mzg2 ? nc5f_mzg2_store_max_block_bytes(mzg2_store) : NC5F_EXPERT_TOTAL_BYTES,
        4096u);
    const uint64_t kRawSubCap = align_up(NC5F_EXPERT_UP_RAW_BYTES + 8192u, 4096u);
    const uint64_t kSlotBytes = use_mzg2 ? kMzg2SlotBytes : (2u * kRawSubCap);

    const uint64_t kCanonOff[4] = {
        0u,
        NC5F_EXPERT_UP_PACKED_BYTES,
        NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES,
        NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES + NC5F_EXPERT_DOWN_PACKED_BYTES,
    };

    void *host_buf[kSlots] = {};
    void *dev_buf[kSlots] = {};
    uint8_t *mzg2_dst[kSlots] = {};
    hipEvent_t ev[kSlots] = {};
    bool ev_armed[kSlots] = {};

    hipStream_t stream = nullptr;
    uint32_t *err_h = nullptr, *err_d = nullptr;
    uint16_t *x_dev = nullptr, *inter_dev = nullptr, *y_dev = nullptr;
    k3_io_uring *ring = nullptr;

    auto cleanup = [&]() {
        k3_io_uring_destroy(ring);
        if (stream) (void)hipStreamSynchronize(stream);
        for (uint32_t s = 0u; s < kSlots; ++s) {
            if (ev[s]) (void)hipEventDestroy(ev[s]);
            if (mzg2_dst[s]) (void)hipFree(mzg2_dst[s]);
            if (host_buf[s]) (void)hipHostFree(host_buf[s]);
        }
        if (err_h) (void)hipHostFree(err_h);
        if (x_dev) (void)hipFree(x_dev);
        if (inter_dev) (void)hipFree(inter_dev);
        if (y_dev) (void)hipFree(y_dev);
        if (stream) (void)hipStreamDestroy(stream);
    };

    if (hipStreamCreate(&stream) != hipSuccess ||
        hipHostMalloc(&err_h, kSlots * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&err_d, err_h, 0) != hipSuccess ||
        hipMalloc(&x_dev, NC5F_MOE_LATENT_SIZE * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&inter_dev, NC5F_MOE_INTERMEDIATE_SIZE * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&y_dev, NC5F_MOE_LATENT_SIZE * sizeof(uint16_t)) != hipSuccess) {
        snprintf(error, error_size, "stream bench alloc failed");
        cleanup();
        return false;
    }
    (void)hipMemset(x_dev, 0x3c, NC5F_MOE_LATENT_SIZE * sizeof(uint16_t));
    memset(err_h, 0, kSlots * sizeof(uint32_t));

    struct iovec mzg2_iov[kSlots];
    struct iovec raw_iov[kSlots * 2u];
    for (uint32_t s = 0u; s < kSlots; ++s) {
        if (hipHostMalloc(&host_buf[s], kSlotBytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&dev_buf[s], host_buf[s], 0) != hipSuccess ||
            hipMalloc(&mzg2_dst[s], NC5F_EXPERT_TOTAL_BYTES) != hipSuccess ||
            hipEventCreateWithFlags(&ev[s], hipEventDisableTiming) != hipSuccess) {
            snprintf(error, error_size, "slot alloc failed");
            cleanup();
            return false;
        }
        mzg2_iov[s].iov_base = host_buf[s];
        mzg2_iov[s].iov_len = kSlotBytes;
        raw_iov[s * 2u + 0u].iov_base = (uint8_t *)host_buf[s];
        raw_iov[s * 2u + 0u].iov_len = kRawSubCap;
        raw_iov[s * 2u + 1u].iov_base = (uint8_t *)host_buf[s] + kRawSubCap;
        raw_iov[s * 2u + 1u].iov_len = kRawSubCap;
    }

    if (!k3_io_uring_create(&ring, use_mzg2 ? mzg2_iov : raw_iov,
                            use_mzg2 ? kSlots : (kSlots * 2u),
                            error, error_size)) {
        cleanup();
        return false;
    }

    uint32_t experts[512];
    for (uint32_t i = 0u; i < count; ++i) {
        experts[i] = (i * 73u + 19u) % NC5F_ROUTED_EXPERTS_PER_LAYER;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t total_bytes = 0u;

    if (use_mzg2) {
        uint32_t next_i = 0u, done_i = 0u, inflight = 0u;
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
            nc5f_mzg2_span sp{};
            if (!nc5f_mzg2_store_span(mzg2_store, layer, experts[next_i], &sp)) {
                snprintf(error, error_size, "missing MZG2 span L%u E%u", layer, experts[next_i]);
                return false;
            }
            k3_io_request req{};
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
            for (uint16_t c = 0u; c < got; ++c) {
                const uint32_t idx = (uint32_t)(comps[c].user_data >> 8u);
                const uint32_t s = (uint32_t)(comps[c].user_data & 0xffu);
                if (comps[c].result <= 0) {
                    snprintf(error, error_size, "MZG2 read failed res=%d", comps[c].result);
                    cleanup(); return false;
                }
                total_bytes += (uint64_t)comps[c].result;
                if (!nc5f_mzg2_store_launch(mzg2_store, layer, experts[idx],
                                            host_buf[s], dev_buf[s],
                                            (uint32_t)comps[c].result,
                                            mzg2_dst[s], err_d + s, stream,
                                            error, error_size)) {
                    cleanup(); return false;
                }
                if (with_concurrent_compute) {
                    if (!ergo_rocm_mxfp4_gemv_bf16_opt(inter_dev,
                                                       mzg2_dst[s] + kCanonOff[0],
                                                       mzg2_dst[s] + kCanonOff[1],
                                                       x_dev, NC5F_MOE_INTERMEDIATE_SIZE,
                                                       NC5F_MOE_LATENT_SIZE, true, stream) ||
                        !ergo_rocm_mxfp4_gemv_bf16_opt(y_dev,
                                                       mzg2_dst[s] + kCanonOff[2],
                                                       mzg2_dst[s] + kCanonOff[3],
                                                       inter_dev, NC5F_MOE_LATENT_SIZE,
                                                       NC5F_MOE_INTERMEDIATE_SIZE, false, stream)) {
                        snprintf(error, error_size, "ergo_rocm_mxfp4_gemv_bf16_opt failed");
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
        for (uint32_t s = 0u; s < kSlots; ++s) {
            if (ev_armed[s] && err_h[s] != 0u) {
                snprintf(error, error_size, "final MZG2 decode err 0x%x", err_h[s]);
                cleanup(); return false;
            }
        }
    } else {
        uint32_t next_i = 0u, next_p = 0u, inflight = 0u, done_experts = 0u;
        uint32_t spans_done[512] = {};
        auto submit_raw_one = [&]() -> bool {
            const uint32_t s = next_i % kSlots;
            if (next_p == 0u && ev_armed[s]) {
                (void)hipEventSynchronize(ev[s]);
                ev_armed[s] = false;
            }
            nc5f_expert_spans es{};
            if (!nc5f_resolve_expert_spans(gguf, layer, experts[next_i], &es, error, error_size)) {
                return false;
            }
            const int dfd = (next_p == 0u) ? es.up_direct_fd : es.down_direct_fd;
            const uint64_t off = (next_p == 0u) ? es.up_offset : es.down_offset;
            const uint64_t len = (next_p == 0u) ? es.up_bytes : es.down_bytes;
            const uint64_t al = off & ~UINT64_C(4095);
            const uint64_t rlen = align_up((off - al) + len, 4096u);
            k3_io_request req{};
            req.fd = dfd;
            req.offset = al;
            req.bytes = (uint32_t)rlen;
            req.buffer_index = (uint16_t)(s * 2u + next_p);
            req.user_data = ((uint64_t)next_i << 16u) | ((uint64_t)s << 8u) | next_p;
            if (!k3_io_uring_submit(ring, &req, 1u, error, error_size)) return false;
            inflight++;
            next_p++;
            if (next_p == 2u) { next_p = 0u; next_i++; }
            return true;
        };
        while (next_i < count && inflight < qd * 2u) {
            if (!submit_raw_one()) { cleanup(); return false; }
        }
        while (done_experts < count) {
            k3_io_completion comps[16];
            uint16_t got = 0u;
            if (!k3_io_uring_wait(ring, comps, 16u, &got, error, error_size)) {
                cleanup(); return false;
            }
            inflight -= got;
            for (uint16_t c = 0u; c < got; ++c) {
                const uint32_t idx = (uint32_t)(comps[c].user_data >> 16u);
                const uint32_t s = (uint32_t)((comps[c].user_data >> 8u) & 0xffu);
                if (comps[c].result <= 0) {
                    snprintf(error, error_size, "raw read failed res=%d", comps[c].result);
                    cleanup(); return false;
                }
                total_bytes += (uint64_t)comps[c].result;
                spans_done[idx]++;
                if (spans_done[idx] == 2u) {
                    if (with_concurrent_compute) {
                        (void)ergo_rocm_mxfp4_gemv_bf16_opt(inter_dev,
                                                            mzg2_dst[s] + kCanonOff[0],
                                                            mzg2_dst[s] + kCanonOff[1],
                                                            x_dev, NC5F_MOE_INTERMEDIATE_SIZE,
                                                            NC5F_MOE_LATENT_SIZE, true, stream);
                        (void)ergo_rocm_mxfp4_gemv_bf16_opt(y_dev,
                                                            mzg2_dst[s] + kCanonOff[2],
                                                            mzg2_dst[s] + kCanonOff[3],
                                                            inter_dev, NC5F_MOE_LATENT_SIZE,
                                                            NC5F_MOE_INTERMEDIATE_SIZE, false, stream);
                    }
                    (void)hipEventRecord(ev[s], stream);
                    ev_armed[s] = true;
                    done_experts++;
                }
            }
            while (next_i < count && inflight < qd * 2u) {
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
        ((double)count * (double)NC5F_EXPERT_TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0)) / secs;
    out->phys_gibs = ((double)total_bytes / (1024.0 * 1024.0 * 1024.0)) / secs;
    cleanup();
    return true;
}

static bool run_negative_tests(const char *mzg2_dir,
                               const char *manifest_sha256,
                               uint32_t    layer,
                               char       *error,
                               size_t      error_size)
{
    char tmp[256];
    nc5f_mzg2_store *bad = nullptr;
    if (nc5f_mzg2_store_open_path(
            &bad, mzg2_dir,
            "0000000000000000000000000000000000000000000000000000000000000000",
            false, tmp, sizeof tmp)) {
        nc5f_mzg2_store_destroy(bad);
        snprintf(error, error_size, "negative test failed: accepted wrong manifest sha256");
        return false;
    }

    nc5f_mzg2_store *store = nullptr;
    if (!nc5f_mzg2_store_open_path(&store, mzg2_dir, manifest_sha256, false, error, error_size)) {
        return false;
    }
    nc5f_mzg2_span sp{};
    if (!nc5f_mzg2_store_span(store, layer, 0u, &sp)) {
        nc5f_mzg2_store_destroy(store);
        snprintf(error, error_size, "missing span L%u E0", layer);
        return false;
    }

    void *blk_h = nullptr, *blk_d = nullptr;
    uint32_t *err_h = nullptr, *err_d = nullptr;
    uint8_t *dst_d = nullptr;
    hipStream_t stream = nullptr;
    bool ok = false;
    if (hipStreamCreate(&stream) == hipSuccess &&
        hipHostMalloc(&blk_h, sp.bytes, hipHostMallocMapped) == hipSuccess &&
        hipHostGetDevicePointer(&blk_d, blk_h, 0) == hipSuccess &&
        hipHostMalloc(&err_h, sizeof(uint32_t), hipHostMallocMapped) == hipSuccess &&
        hipHostGetDevicePointer((void **)&err_d, err_h, 0) == hipSuccess &&
        hipMalloc(&dst_d, NC5F_EXPERT_TOTAL_BYTES) == hipSuccess) {
        ssize_t r = pread(sp.direct_fd, blk_h, sp.bytes, static_cast<off_t>(sp.offset));
        if (r == (ssize_t)sp.bytes) {
            static_cast<uint8_t *>(blk_h)[sp.bytes - 4097u] ^= 0xffu;
            if (nc5f_mzg2_store_launch(store, layer, 0u, blk_h, blk_d, sp.bytes,
                                       dst_d, err_d, stream, tmp, sizeof tmp) &&
                hipStreamSynchronize(stream) == hipSuccess &&
                *err_h != 0u) {
                printf("negative tests: PASS (wrong sha256 rejected; corrupt payload flagged 0x%x)\n",
                       *err_h);
                ok = true;
            } else {
                snprintf(error, error_size, "negative test failed: corrupt payload not caught!");
            }
        }
    }
    if (dst_d) (void)hipFree(dst_d);
    if (err_h) (void)hipHostFree(err_h);
    if (blk_h) (void)hipHostFree(blk_h);
    if (stream) (void)hipStreamDestroy(stream);
    nc5f_mzg2_store_destroy(store);
    return ok;
}

int main(int argc, char **argv)
{
    const char *model_dir = nullptr;
    const char *mzg2_dir = nullptr;
    uint32_t count = 128u;
    uint32_t qd = 2u;
    uint32_t layers[8] = { 3u, 9u, 24u, 45u };
    uint32_t n_layers = 4u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--count") == 0 && i + 1 < argc) count = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--qd") == 0 && i + 1 < argc) qd = (uint32_t)strtoul(argv[++i], nullptr, 10);
    }
    if (!model_dir || !mzg2_dir) {
        fprintf(stderr, "usage: %s --model-dir <gguf-dir> --mzg2-dir <mzg2-dir> [--count 128] [--qd 2]\n", argv[0]);
        return 2;
    }

    char err[512];
    nc5f_gguf_model gguf;
    if (!nc5f_gguf_open_path(&gguf, model_dir, err, sizeof err)) {
        fprintf(stderr, "open gguf failed: %s\n", err);
        return 1;
    }
    if (!run_negative_tests(mzg2_dir, gguf.manifest_sha256, layers[0], err, sizeof err)) {
        fprintf(stderr, "FAIL: %s\n", err);
        nc5f_gguf_close(&gguf);
        return 1;
    }

    nc5f_mzg2_store *store = nullptr;
    if (!nc5f_mzg2_store_open_path(&store, mzg2_dir, gguf.manifest_sha256, false, err, sizeof err)) {
        fprintf(stderr, "open mzg2 store failed: %s\n", err);
        nc5f_gguf_close(&gguf);
        return 1;
    }
    printf("MZG2 store opened: %llu experts, max_block=%u B\n\n",
           (unsigned long long)nc5f_mzg2_store_expert_count(store),
           nc5f_mzg2_store_max_block_bytes(store));

    printf("=== 1. PURE WARM GPU DECODE (count=%u experts, gfx1151) ===\n", count);
    for (uint32_t li = 0u; li < n_layers; ++li) {
        uint32_t L = layers[li];
        nc5f_mzg2_span sp{};
        if (!nc5f_mzg2_store_span(store, L, 0u, &sp)) continue;
        double ms_gtt = 0.0, gib_gtt = 0.0, ms_vram = 0.0, gib_vram = 0.0;
        if (!bench_gpu_decode_only(store, L, count, false, &ms_gtt, &gib_gtt, err, sizeof err) ||
            !bench_gpu_decode_only(store, L, count, true,  &ms_vram, &gib_vram, err, sizeof err)) {
            fprintf(stderr, "GPU decode bench L%u failed: %s\n", L, err);
            nc5f_mzg2_store_destroy(store);
            nc5f_gguf_close(&gguf);
            return 1;
        }
        printf("  L%02u: GTT-mapped=%.3f ms/exp (%.2f GiB/s logical) | VRAM-buf=%.3f ms/exp (%.2f GiB/s logical)\n",
               L, ms_gtt, gib_gtt, ms_vram, gib_vram);
    }

    printf("\n=== 2. CONCURRENT io_uring O_DIRECT (QD=%u) + GPU DECODE + MXFP4 GEMV (count=%u) ===\n", qd, count);
    printf("  Lyr | Mode                  | ms/exp | Eff Logical GiB/s | Phys NVMe GiB/s\n");
    printf("  ----+-----------------------+--------+-------------------+----------------\n");
    for (uint32_t li = 0u; li < n_layers; ++li) {
        uint32_t L = layers[li];
        nc5f_mzg2_span sp{};
        if (!nc5f_mzg2_store_span(store, L, 0u, &sp)) continue;
        BenchResult r_raw{}, r_mzg2_io{}, r_mzg2_conc{};
        if (!bench_nvme_stream(&gguf, store, L, count, false, true,  qd, &r_raw,       err, sizeof err) ||
            !bench_nvme_stream(&gguf, store, L, count, true,  false, qd, &r_mzg2_io,   err, sizeof err) ||
            !bench_nvme_stream(&gguf, store, L, count, true,  true,  qd, &r_mzg2_conc, err, sizeof err)) {
            fprintf(stderr, "NVMe bench L%u failed: %s\n", L, err);
            nc5f_mzg2_store_destroy(store);
            nc5f_gguf_close(&gguf);
            return 1;
        }
        printf("  L%02u | Raw GGUF + GEMV       | %6.3f | %17.2f | %15.2f\n",
               L, r_raw.ms_per_expert, r_raw.eff_raw_gibs, r_raw.phys_gibs);
        printf("  L%02u | MZG2 + Decode only    | %6.3f | %17.2f | %15.2f\n",
               L, r_mzg2_io.ms_per_expert, r_mzg2_io.eff_raw_gibs, r_mzg2_io.phys_gibs);
        printf("  L%02u | MZG2 + Decode + GEMV  | %6.3f | %17.2f | %15.2f  (%.2fx vs raw)\n",
               L, r_mzg2_conc.ms_per_expert, r_mzg2_conc.eff_raw_gibs, r_mzg2_conc.phys_gibs,
               r_raw.ms_per_expert / r_mzg2_conc.ms_per_expert);
    }

    nc5f_mzg2_store_destroy(store);
    nc5f_gguf_close(&gguf);
    return 0;
}

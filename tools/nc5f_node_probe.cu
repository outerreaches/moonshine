#include "k3_io_uring.h"
#include "k3_rocm_ops.h"
#include "nc5f_architecture.h"
#include "nc5f_batch_ops.h"
#include "nc5f_mzg2.h"
#include "nc5f_rocm_ops.h"

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double ms_since(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6;
}

static uint64_t read_proc_kib(const char *key)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0u;
    char line[256];
    uint64_t v = 0u;
    size_t kl = strlen(key);
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, kl) == 0) {
            (void)sscanf(line + kl, "%llu", (unsigned long long *)&v);
            break;
        }
    }
    fclose(f);
    return v;
}

static bool bench_compute(hipStream_t s)
{
    printf("\n=== 1. LIVE FLASH KERNEL COMPUTE & UNIFIED-MEMORY BANDWIDTH (B=1..4) ===\n");
    /* Representative large Flash matrices (exceeding L2 cache by >10x so we measure true LPDDR5X BW):
     * - Q8_128 static: 16384 x 5632 (92.3 MB weights + 2.9 MB scales = 95.2 MB, 166.7x smaller than 15.8 GiB)
     * - BF16   static: 16384 x 5632 (184.5 MB weights)
     * - MXFP4  routed: 32 distinct experts (374.3 MB) -> streamed in round-robin to bypass L2! */
    const uint32_t R = 16384u, C = 5632u;
    const uint32_t N_EXP = 32u;
    int8_t   *q8_w = nullptr;
    float    *q8_s = nullptr;
    uint16_t *bf16_w = nullptr;
    uint16_t *in_x = nullptr, *out_y = nullptr;
    float    *out_f32 = nullptr;
    uint8_t  *exp_pool = nullptr;
    uint16_t *lat_in = nullptr, *exp_inter = nullptr;
    float    *lat_slots = nullptr;

    if (hipMalloc(&q8_w, (size_t)R * C) != hipSuccess ||
        hipMalloc(&q8_s, (size_t)R * (C / 128u) * sizeof(float)) != hipSuccess ||
        hipMalloc(&bf16_w, (size_t)R * C * 2u) != hipSuccess ||
        hipMalloc(&in_x, 4u * C * 2u) != hipSuccess ||
        hipMalloc(&out_y, 4u * R * 2u) != hipSuccess ||
        hipMalloc(&out_f32, 4u * R * sizeof(float)) != hipSuccess ||
        hipMalloc(&exp_pool, (size_t)N_EXP * NC5F_EXPERT_TOTAL_BYTES) != hipSuccess ||
        hipMalloc(&lat_in, 4u * NC5F_MOE_LATENT_SIZE * 2u) != hipSuccess ||
        hipMalloc(&exp_inter, 4u * NC5F_MOE_INTERMEDIATE_SIZE * 2u) != hipSuccess ||
        hipMalloc(&lat_slots, 4u * 10u * NC5F_MOE_LATENT_SIZE * sizeof(float)) != hipSuccess) {
        fprintf(stderr, "compute bench hipMalloc failed\n");
        return false;
    }
    (void)hipMemset(q8_w, 1, (size_t)R * C);
    (void)hipMemset(q8_s, 0, (size_t)R * (C / 128u) * sizeof(float));
    (void)hipMemset(bf16_w, 0x3c, (size_t)R * C * 2u);
    (void)hipMemset(in_x, 0x3c, 4u * C * 2u);
    (void)hipMemset(exp_pool, 0x11, (size_t)N_EXP * NC5F_EXPERT_TOTAL_BYTES);
    (void)hipMemset(lat_in, 0x3c, 4u * NC5F_MOE_LATENT_SIZE * 2u);

    const double q8_bytes = (double)R * C + (double)R * (C / 128u) * 4.0;
    const double bf16_bytes = (double)R * C * 2.0;
    /* Total static weight bytes read per 52-layer forward pass (excluding token_embd lookup):
     * BF16: 30.678 - 2.750 = 27.928 GiB = 29.987 GB
     * Q8_128: (27.928 GiB * 132/256 for Q8+scales + ~0.85 GiB F32 routers/norms) = 15.65 GiB = 16.80 GB */
    const double trunk_q8_gb = 16.80;
    const double trunk_bf16_gb = 29.99;

    double q8_bw[5]{}, bf16_bw[5]{}, exp_ms[5]{};

    for (uint32_t B = 1u; B <= 4u; ++B) {
        /* Warmup */
        for (int i = 0; i < 4; ++i) (void)nc5f_rocm_q8_128_gemm_b_bf16(out_y, q8_w, q8_s, in_x, B, R, C, s);
        (void)hipStreamSynchronize(s);

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        const int iters = 24;
        for (int i = 0; i < iters; ++i) (void)nc5f_rocm_q8_128_gemm_b_bf16(out_y, q8_w, q8_s, in_x, B, R, C, s);
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = ms_since(t0, t1) / iters;
        q8_bw[B] = (q8_bytes / 1e9) / (dt / 1e3);

        for (int i = 0; i < 4; ++i) (void)nc5f_rocm_bf16_gemm_b_bf16(out_y, bf16_w, in_x, B, R, C, s);
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < iters; ++i) (void)nc5f_rocm_bf16_gemm_b_bf16(out_y, bf16_w, in_x, B, R, C, s);
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt_bf = ms_since(t0, t1) / iters;
        bf16_bw[B] = (bf16_bytes / 1e9) / (dt_bf / 1e3);

        nc5f_expert_group grp{};
        grp.count = B;
        for (uint32_t b = 0u; b < B; ++b) { grp.tok_idx[b] = b; grp.k_idx[b] = 0u; grp.weight[b] = 0.316f; }
        for (uint32_t e = 0u; e < 8u; ++e) {
            (void)nc5f_rocm_mxfp4_expert_grouped(exp_inter, lat_slots, exp_pool + (size_t)e * NC5F_EXPERT_TOTAL_BYTES, lat_in, &grp, s);
        }
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (uint32_t e = 0u; e < N_EXP; ++e) {
            (void)nc5f_rocm_mxfp4_expert_grouped(exp_inter, lat_slots, exp_pool + (size_t)e * NC5F_EXPERT_TOTAL_BYTES, lat_in, &grp, s);
        }
        (void)hipStreamSynchronize(s);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        exp_ms[B] = ms_since(t0, t1) / (double)N_EXP;
        double exp_bw = ((double)NC5F_EXPERT_TOTAL_BYTES / 1e9) / (exp_ms[B] / 1e3);

        printf("  B=%u: Q8_128=%.1f GB/s (%.2f ms/mat) | BF16=%.1f GB/s (%.2f ms/mat) | MXFP4_grp=%.3f ms/exp (%.1f GB/s)\n",
               B, q8_bw[B], dt, bf16_bw[B], dt_bf, exp_ms[B], exp_bw);
    }

    /* Compute projected zero-miss trunk + MTP latencies calibrated by measured effective kernel bandwidth:
     * Unique experts/L measured live on prose: B=1: 10.0, B=2: 16.2, B=3: 21.6, B=4: 26.4 (36 MoE layers).
     * MTP blk.52 Q8 draft reads: 1.72 GB static (incl lm_head 1.52 GB) + 10 experts (117 MB). */
    const double uniq_per_l[5] = { 0.0, 10.0, 16.2, 21.6, 26.4 };
    const double mtp_q8_ms = (1.72 / q8_bw[1]) * 1e3 + 10.0 * exp_ms[1];
    const double mtp_bf16_ms = (3.30 / bf16_bw[1]) * 1e3 + 10.0 * exp_ms[1];
    printf("  Derived zero-miss MTP draft: Q8_128 = %.2f ms/draft | BF16 = %.2f ms/draft\n", mtp_q8_ms, mtp_bf16_ms);
    for (uint32_t B = 1u; B <= 4u; ++B) {
        /* Average group count across unique experts for B tokens = (10*B / uniq_per_l[B]).
         * Linear interpolation of exp_ms between floor and ceil group size! */
        double avg_g = (10.0 * B) / uniq_per_l[B];
        uint32_t g0 = (uint32_t)avg_g;
        if (g0 < 1u) g0 = 1u;
        if (g0 > 3u) g0 = 3u;
        double frac = avg_g - (double)g0;
        double per_exp = exp_ms[g0] * (1.0 - frac) + exp_ms[g0 + 1u] * frac;
        double q8_trunk = (trunk_q8_gb / q8_bw[B]) * 1e3 + 36.0 * uniq_per_l[B] * per_exp + 4.5; /* +4.5ms GDP/DSA/norms */
        double bf_trunk = (trunk_bf16_gb / bf16_bw[B]) * 1e3 + 36.0 * uniq_per_l[B] * per_exp + 4.5;
        printf("  Derived zero-miss trunk B=%u (K=%u, uniq=%.1f/L): Q8=%.1f ms | BF16=%.1f ms\n",
               B, B - 1u, uniq_per_l[B], q8_trunk, bf_trunk);
    }

    (void)hipFree(q8_w); (void)hipFree(q8_s); (void)hipFree(bf16_w);
    (void)hipFree(in_x); (void)hipFree(out_y); (void)hipFree(out_f32);
    (void)hipFree(exp_pool); (void)hipFree(lat_in); (void)hipFree(exp_inter); (void)hipFree(lat_slots);
    return true;
}

static bool bench_mzg2_nvme(const char *dir1, const char *dir2, bool mirror, uint32_t layer, uint32_t count, hipStream_t s)
{
    char err[512];
    nc5f_mzg2_store *store = nullptr;
    if (!nc5f_mzg2_store_open_path(&store, dir1, "ec48e133c94280cf4c94cfed5bef540b4ac86528698a498f08a9b116fb700dcc", false, err, sizeof err)) {
        fprintf(stderr, "mzg2 open failed: %s\n", err);
        return false;
    }
    if (dir2 && dir2[0] && mirror) {
        if (!nc5f_mzg2_store_attach_mirror(store, dir2, 50u, err, sizeof err)) {
            fprintf(stderr, "mzg2 attach mirror failed: %s\n", err);
            nc5f_mzg2_store_destroy(store);
            return false;
        }
    }

    const uint32_t qd = 8u;
    const uint64_t slot_bytes = ((nc5f_mzg2_store_max_block_bytes(store) + 4095u) / 4096u) * 4096u;
    void *stage_h[8]{}, *stage_d[8]{};
    struct iovec iovs[16]{};
    for (uint32_t i = 0u; i < qd; ++i) {
        if (hipHostMalloc(&stage_h[i], (size_t)slot_bytes, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(&stage_d[i], stage_h[i], 0) != hipSuccess) return false;
        iovs[i * 2u + 0u] = { stage_h[i], (size_t)slot_bytes };
        iovs[i * 2u + 1u] = { stage_h[i], (size_t)slot_bytes };
    }
    k3_io_uring *ring = nullptr;
    if (!k3_io_uring_create(&ring, iovs, (uint16_t)(qd * 2u), err, sizeof err)) {
        fprintf(stderr, "io_uring create failed: %s\n", err);
        return false;
    }
    uint8_t *dst_pool = nullptr;
    uint32_t *err_h = nullptr, *err_d = nullptr;
    uint16_t *lat_in = nullptr, *inter = nullptr;
    float *lat_out = nullptr;
    if (hipMalloc(&dst_pool, (size_t)qd * NC5F_EXPERT_TOTAL_BYTES) != hipSuccess ||
        hipHostMalloc(&err_h, qd * sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&err_d, err_h, 0) != hipSuccess ||
        hipMalloc(&lat_in, NC5F_MOE_LATENT_SIZE * 2u) != hipSuccess ||
        hipMalloc(&inter, NC5F_MOE_INTERMEDIATE_SIZE * 2u) != hipSuccess ||
        hipMalloc(&lat_out, NC5F_MOE_LATENT_SIZE * sizeof(float)) != hipSuccess) return false;
    memset(err_h, 0, qd * sizeof(uint32_t));
    (void)hipMemset(lat_in, 0x3c, NC5F_MOE_LATENT_SIZE * 2u);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t phys_bytes = 0u;
    for (uint32_t base_e = 0u; base_e < count; base_e += qd) {
        uint32_t n = (count - base_e < qd) ? (count - base_e) : qd;
        k3_io_request reqs[16]{};
        uint64_t boffs[16]{};
        uint32_t exp_sqes[8]{}, done_sqes[8]{}, mbytes[8]{};
        uint16_t n_req = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            nc5f_mzg2_span sp{};
            if (!nc5f_mzg2_store_span(store, layer, (base_e + i) % 512u, &sp)) return false;
            mbytes[i] = sp.bytes;
            phys_bytes += sp.bytes;
            if (sp.mirror_fd >= 0 && sp.split_bytes > 0u) {
                exp_sqes[i] = 2u;
                reqs[n_req] = { sp.direct_fd, sp.offset, sp.split_bytes, (uint16_t)(i * 2u), i };
                boffs[n_req++] = 0u;
                reqs[n_req] = { sp.mirror_fd, sp.offset + sp.split_bytes, sp.bytes - sp.split_bytes, (uint16_t)(i * 2u + 1u), i };
                boffs[n_req++] = sp.split_bytes;
            } else {
                exp_sqes[i] = 1u;
                reqs[n_req] = { sp.direct_fd, sp.offset, sp.bytes, (uint16_t)(i * 2u), i };
                boffs[n_req++] = 0u;
            }
        }
        if (!k3_io_uring_submit_batch_at(ring, reqs, boffs, n_req, err, sizeof err)) return false;
        uint32_t done = 0u;
        while (done < n_req) {
            k3_io_completion comps[16]{};
            uint16_t got = 0u;
            if (!k3_io_uring_wait(ring, comps, 16u, &got, err, sizeof err)) return false;
            done += got;
            for (uint16_t c = 0u; c < got; ++c) {
                uint32_t i = (uint32_t)comps[c].user_data;
                if (++done_sqes[i] == exp_sqes[i]) {
                    uint8_t *dst = dst_pool + (size_t)i * NC5F_EXPERT_TOTAL_BYTES;
                    if (!nc5f_mzg2_store_launch(store, layer, (base_e + i) % 512u, stage_h[i], stage_d[i], mbytes[i], dst, err_d + i, s, err, sizeof err)) return false;
                    (void)nc5f_rocm_fast_mxfp4_gemv_bf16(inter, dst, dst + NC5F_EXPERT_UP_PACKED_BYTES, lat_in, NC5F_MOE_INTERMEDIATE_SIZE, NC5F_MOE_LATENT_SIZE, true, s);
                    (void)nc5f_rocm_fast_mxfp4_gemv_write_f32(lat_out, dst + NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES,
                                                              dst + NC5F_EXPERT_UP_PACKED_BYTES + NC5F_EXPERT_UP_SCALE_BYTES + NC5F_EXPERT_DOWN_PACKED_BYTES,
                                                              inter, NC5F_MOE_LATENT_SIZE, NC5F_MOE_INTERMEDIATE_SIZE, 0.316f, s);
                }
            }
        }
        (void)hipStreamSynchronize(s);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt_s = ms_since(t0, t1) / 1e3;
    double log_gib = (double)count * NC5F_EXPERT_TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0);
    double phys_gib = (double)phys_bytes / (1024.0 * 1024.0 * 1024.0);
    uint32_t errs = 0u;
    for (uint32_t i = 0u; i < qd; ++i) errs |= err_h[i];
    printf("  NVMe MZG2+Decode+GEMV (%s, L%u, %u exp, err=0x%x): %.3f ms/exp | %.2f GiB/s logical | %.2f GiB/s phys\n",
           mirror ? "2x MIRROR" : "1x NVMe", layer, count, errs,
           (dt_s * 1e3) / count, log_gib / dt_s, phys_gib / dt_s);

    k3_io_uring_destroy(ring);
    nc5f_mzg2_store_destroy(store);
    for (uint32_t i = 0u; i < qd; ++i) (void)hipHostFree(stage_h[i]);
    (void)hipHostFree(err_h);
    (void)hipFree(dst_pool); (void)hipFree(lat_in); (void)hipFree(inter); (void)hipFree(lat_out);
    return errs == 0u;
}

int main(int argc, char **argv)
{
    double alloc_gib = 0.0;
    const char *mzg2_dir = nullptr, *mzg2_dir2 = nullptr;
    bool mirror = false;
    uint32_t layer = 9u, count = 128u;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--alloc-gib") == 0 && i + 1 < argc) alloc_gib = atof(argv[++i]);
        else if (strcmp(argv[i], "--mzg2-dir") == 0 && i + 1 < argc) mzg2_dir = argv[++i];
        else if (strcmp(argv[i], "--mzg2-dir2") == 0 && i + 1 < argc) mzg2_dir2 = argv[++i];
        else if (strcmp(argv[i], "--mirror") == 0) mirror = true;
        else if (strcmp(argv[i], "--layer") == 0 && i + 1 < argc) layer = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--count") == 0 && i + 1 < argc) count = (uint32_t)strtoul(argv[++i], nullptr, 10);
    }

    hipDeviceProp_t prop{};
    (void)hipGetDeviceProperties(&prop, 0);
    printf("Device: %s (arch=%s, CUs=%d, mem=%.2f GiB)\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    hipStream_t s = nullptr;
    if (hipStreamCreate(&s) != hipSuccess) return 1;

    if (!bench_compute(s)) return 1;

    if (mzg2_dir) {
        printf("\n=== 2. LIVE NVMe MZG2 + DECODE + MXFP4 GEMV GATE ===\n");
        if (!bench_mzg2_nvme(mzg2_dir, mzg2_dir2, mirror, layer, count, s)) return 1;
    }

    if (alloc_gib > 0.0) {
        printf("\n=== 3. LIVE ZERO-SWAP UNIFIED MEMORY ALLOCATION GATE (%.2f GiB) ===\n", alloc_gib);
        const size_t chunk = 1024ull * 1024ull * 1024ull;
        const size_t n_chunks = (size_t)(alloc_gib + 0.5);
        void **ptrs = (void **)calloc(n_chunks, sizeof(void *));
        size_t got = 0u;
        for (size_t i = 0u; i < n_chunks; ++i) {
            if (hipMalloc(&ptrs[i], chunk) != hipSuccess) {
                fprintf(stderr, "  hipMalloc failed at %zu GiB\n", i);
                break;
            }
            if (hipMemsetAsync(ptrs[i], (int)(i & 0xff), chunk, s) != hipSuccess) break;
            got++;
        }
        (void)hipStreamSynchronize(s);
        printf("  Allocated & touched: %zu / %zu GiB | VmRSS=%.2f GiB | VmSwap=%llu KiB\n",
               got, n_chunks, (double)read_proc_kib("VmRSS:") / (1024.0 * 1024.0),
               (unsigned long long)read_proc_kib("VmSwap:"));
        for (size_t i = 0u; i < got; ++i) (void)hipFree(ptrs[i]);
        free(ptrs);
    }

    (void)hipStreamDestroy(s);
    return 0;
}

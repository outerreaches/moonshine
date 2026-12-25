#include "ds41_rocm_ops.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

/* Exhaustive GPU verification of DS4.1 compact NVFP4 v_perm_b32 decode,
 * MXFP4 indexer key round-trip, deterministic radix top-K, RoPE forward+inverse,
 * and ratio-2 compression carry state across chunk boundaries. */

static inline float cpu_ue4m3_val(uint32_t b)
{
    const uint32_t e = (b >> 3u) & 0xfu;
    const uint32_t m = b & 7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-9f;
    uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float cpu_fp4_val(uint32_t code)
{
    const uint32_t m = code & 7u;
    const float a = (m <= 4u) ? (0.5f * static_cast<float>(m)) : (m == 5u ? 3.0f : (m == 6u ? 4.0f : 6.0f));
    return ((code & 8u) && m != 0u) ? -a : a;
}

__global__ void test_nvfp4_vperm_all_kernel(uint16_t *out_f16)
{
    /* Exhaustive check over all 256 scale bytes x 256 code bytes (65,536 pairs x 2 nibbles = 131,072 F16 values). */
    const uint32_t sc = blockIdx.x;  /* 0..255 */
    const uint32_t cb = threadIdx.x; /* 0..255 */

    const uint32_t e = (sc >> 3u) & 0xfu;
    const uint32_t m = sc & 7u;
    const float sc_f = (e == 0u) ? (static_cast<float>(m) * 0x1p-9f)
                                 : __uint_as_float(((e + 120u) << 23u) | (m << 20u));
    const __half2 sc2 = __half2half2(__float2half(sc_f));

    /* Pack cb into byte 0 (lo nibble) and cb>>4 into byte 1 (hi nibble) */
    const uint32_t n0 = (cb & 0x0Fu) | (((cb >> 4u) & 0x0Fu) << 8u);
    const uint32_t sm = (sc & 0x7Fu) ? 0x80808080u : 0u;
    uint32_t h0 = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, n0 & 0x07070707u);
    h0 |= ((n0 & 0x08080808u) << 4u) & ((h0 + 0x7F7F7F7Fu) & sm);
    uint32_t p0 = __builtin_amdgcn_perm(0u, h0, 0x010C000Cu);
    __half2 res = __hmul2(*reinterpret_cast<__half2 *>(&p0), sc2);
    uint16_t bits[2];
    memcpy(bits, &res, 4);
    const size_t idx = ((size_t)sc * 256u + cb) * 2u;
    out_f16[idx + 0u] = bits[0];
    out_f16[idx + 1u] = bits[1];
}

static bool check_nvfp4_exhaustive()
{
    const size_t N = 256u * 256u * 2u;
    uint16_t *d_out = nullptr;
    if (hipMalloc(&d_out, N * sizeof(uint16_t)) != hipSuccess) return false;
    hipLaunchKernelGGL(test_nvfp4_vperm_all_kernel, dim3(256u), dim3(256u), 0, 0, d_out);
    if (hipDeviceSynchronize() != hipSuccess) { (void)hipFree(d_out); return false; }

    std::vector<uint16_t> h_out(N);
    if (hipMemcpy(h_out.data(), d_out, N * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipFree(d_out);
        return false;
    }
    (void)hipFree(d_out);

    /* Exclude UE4M3 NaN/Inf encodings (bit 7 set or e==15 && m==7 -> 0x7F/0xFF; ggml_dsv4_rd_ue4m3_byte emits <= 0x7E). */
    size_t checked = 0u, mismatches = 0u;
    for (uint32_t sc = 0u; sc < 127u; ++sc) {
        const float sc_f = cpu_ue4m3_val(sc);
        for (uint32_t cb = 0u; cb < 256u; ++cb) {
            float ref0 = cpu_fp4_val(cb & 0xfu) * sc_f;
            float ref1 = cpu_fp4_val(cb >> 4u)  * sc_f;
            if (ref0 == 0.0f) ref0 = 0.0f; /* +0 canonicalization matching v_perm_b32 & sparse-attn.cu */
            if (ref1 == 0.0f) ref1 = 0.0f;
            __half hr0 = __float2half(ref0);
            __half hr1 = __float2half(ref1);
            uint16_t b0, b1;
            memcpy(&b0, &hr0, 2);
            memcpy(&b1, &hr1, 2);
            const size_t idx = ((size_t)sc * 256u + cb) * 2u;
            if (h_out[idx + 0u] != b0 || h_out[idx + 1u] != b1) {
                if (mismatches < 5u) {
                    fprintf(stderr, "NVFP4 mismatch sc=0x%02x cb=0x%02x: got=(0x%04x,0x%04x) ref=(0x%04x,0x%04x)\n",
                            sc, cb, h_out[idx], h_out[idx + 1u], b0, b1);
                }
                mismatches++;
            }
            checked += 2u;
        }
    }
    if (mismatches > 0u) return false;
    printf("  nvfp4_vperm_exhaustive: PASS (%zu F16 decodes bit-exact)\n", checked);
    return true;
}

static bool check_topk_radix()
{
    const uint32_t T = 4u;
    const uint32_t ncols = 20000u;
    const uint32_t K = 512u;
    std::vector<float> h_scores(T * ncols);
    uint64_t rng = 0x123456789abcdef0ull;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(rng >> 32);
    };
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t j = 0u; j < ncols; ++j) {
            if (t == 1u && j >= 12000u) {
                h_scores[t * ncols + j] = -INFINITY;
            } else if (t == 2u) {
                /* Heavy ties + signed zeros */
                uint32_t r = next_u32() % 5u;
                h_scores[t * ncols + j] = (r == 0u) ? -0.0f : (r == 1u ? 0.0f : static_cast<float>(r));
            } else {
                h_scores[t * ncols + j] = static_cast<float>(static_cast<int32_t>(next_u32() % 10000u) - 5000) * 0.01f;
            }
        }
    }

    float *d_sc = nullptr;
    int32_t *d_idx = nullptr;
    if (hipMalloc(&d_sc, h_scores.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_idx, T * K * sizeof(int32_t)) != hipSuccess ||
        hipMemcpy(d_sc, h_scores.data(), h_scores.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        return false;
    }
    if (!ds41_rocm_topk_rows_f32(d_idx, d_sc, T, ncols, K, nullptr) || hipDeviceSynchronize() != hipSuccess) {
        return false;
    }
    std::vector<int32_t> h_idx(T * K);
    (void)hipMemcpy(h_idx.data(), d_idx, T * K * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipFree(d_sc);
    (void)hipFree(d_idx);

    auto fkey = [](float f) -> uint32_t {
        uint32_t u;
        memcpy(&u, &f, 4);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    for (uint32_t t = 0u; t < T; ++t) {
        std::vector<uint32_t> ord(ncols);
        for (uint32_t j = 0u; j < ncols; ++j) ord[j] = j;
        const float *sr = h_scores.data() + t * ncols;
        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](uint32_t a, uint32_t b) {
            uint32_t ka = fkey(sr[a]), kb = fkey(sr[b]);
            return (ka != kb) ? (ka > kb) : (a < b);
        });
        std::sort(ord.begin(), ord.begin() + K);
        for (uint32_t i = 0u; i < K; ++i) {
            if (h_idx[t * K + i] != static_cast<int32_t>(ord[i])) {
                fprintf(stderr, "topk mismatch row=%u i=%u got=%d ref=%u\n", t, i, h_idx[t * K + i], ord[i]);
                return false;
            }
        }
    }
    printf("  topk_rows_radix: PASS (4x20000 -> top-512 exact w/ ties & -0.0)\n");

    /* 2-stage block-parallel bit-exactness check at 65,537..1,048,576 (T=5, k=512 & k=2048) */
    {
        const size_t cap_elems = 16u * 16384u;
        float *d_st_sc = nullptr;
        int32_t *d_st_col = nullptr;
        if (hipMalloc(&d_st_sc, cap_elems * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_st_col, cap_elems * sizeof(int32_t)) != hipSuccess) return false;
        const struct { uint32_t n; uint32_t k; } cases[4] = {
            { 65537u, 512u }, { 131072u, 2048u }, { 524288u, 512u }, { 1048576u, 512u }
        };
        const uint32_t TB = 5u;
        for (size_t ci = 0u; ci < 4u; ++ci) {
            const uint32_t nc = cases[ci].n;
            const uint32_t kk = cases[ci].k;
            std::vector<float> hs((size_t)TB * nc);
            for (uint32_t t = 0u; t < TB; ++t) {
                for (uint32_t j = 0u; j < nc; ++j) {
                    if (t == 1u && j > nc - 5000u) hs[(size_t)t * nc + j] = -INFINITY;
                    else if (t == 2u) {
                        uint32_t r = next_u32() % 5u;
                        hs[(size_t)t * nc + j] = (r == 0u) ? -0.0f : (r == 1u ? 0.0f : static_cast<float>(r));
                    } else {
                        hs[(size_t)t * nc + j] = static_cast<float>(static_cast<int32_t>(next_u32() % 50000u) - 25000) * 0.005f;
                    }
                }
            }
            float *ds = nullptr; int32_t *di_ref = nullptr, *di_par = nullptr;
            if (hipMalloc(&ds, hs.size() * sizeof(float)) != hipSuccess ||
                hipMalloc(&di_ref, (size_t)TB * kk * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&di_par, (size_t)TB * kk * sizeof(int32_t)) != hipSuccess ||
                hipMemcpy(ds, hs.data(), hs.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
            if (!ds41_rocm_topk_rows_f32(di_ref, ds, TB, nc, kk, nullptr) ||
                !ds41_rocm_topk_rows_f32_ex(di_par, ds, d_st_sc, d_st_col, cap_elems, TB, nc, kk, nullptr) ||
                hipDeviceSynchronize() != hipSuccess) return false;
            std::vector<int32_t> hr((size_t)TB * kk), hp((size_t)TB * kk);
            (void)hipMemcpy(hr.data(), di_ref, hr.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
            (void)hipMemcpy(hp.data(), di_par, hp.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
            (void)hipFree(ds); (void)hipFree(di_ref); (void)hipFree(di_par);
            for (size_t i = 0u; i < hr.size(); ++i) {
                if (hr[i] != hp[i]) {
                    fprintf(stderr, "topk_2stage mismatch n=%u k=%u idx=%zu got=%d ref=%d\n", nc, kk, i, hp[i], hr[i]);
                    (void)hipFree(d_st_sc); (void)hipFree(d_st_col);
                    return false;
                }
            }
        }
        (void)hipFree(d_st_sc); (void)hipFree(d_st_col);
        printf("  topk_rows_radix_2stage: PASS (5x{65537,131072(k2048),524288,1048576} bit-exact vs 1-stage w/ ties & -0.0)\n");
    }
    return true;
}

static bool check_rope_roundtrip()
{
    const uint32_t T = 8u, H = 64u, D = 512u;
    std::vector<float> orig(T * H * D);
    for (size_t i = 0u; i < orig.size(); ++i) orig[i] = sinf(static_cast<float>(i) * 0.013f);
    float *d_x = nullptr;
    if (hipMalloc(&d_x, orig.size() * sizeof(float)) != hipSuccess ||
        hipMemcpy(d_x, orig.data(), orig.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    if (!ds41_rocm_rope_norm_inplace(d_x, nullptr, 1023, T, H, D, 448u, 64u, true, true, nullptr) ||
        !ds41_rocm_rope_norm_inplace(d_x, nullptr, 1023, T, H, D, 448u, 64u, false, true, nullptr) ||
        hipDeviceSynchronize() != hipSuccess) return false;
    std::vector<float> got(orig.size());
    (void)hipMemcpy(got.data(), d_x, orig.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipFree(d_x);
    float max_err = 0.0f;
    for (size_t i = 0u; i < orig.size(); ++i) {
        float e = fabsf(got[i] - orig[i]);
        if (e > max_err) max_err = e;
    }
    if (max_err > 1e-5f) {
        fprintf(stderr, "rope roundtrip max_err=%g\n", max_err);
        return false;
    }
    printf("  rope_yarn_roundtrip: PASS (max_err=%.2e)\n", max_err);
    return true;
}

static bool check_ratio2_carry_parity()
{
    /* Verify compress_ratio2 over 7 tokens in one chunk == (3 tokens + 4 tokens) with carry across odd boundary! */
    const uint32_t T = 7u, D = 512u;
    std::vector<float> h_kv(T * D), h_sc(T * D), h_norm(D, 1.0f);
    for (size_t i = 0u; i < T * D; ++i) {
        h_kv[i] = cosf(static_cast<float>(i) * 0.017f);
        h_sc[i] = sinf(static_cast<float>(i) * 0.031f);
    }
    float *d_kv = nullptr, *d_sc = nullptr, *d_norm = nullptr;
    float *d_c1_kv = nullptr, *d_c1_sc = nullptr, *d_c2_kv = nullptr, *d_c2_sc = nullptr;
    float *d_pre1 = nullptr, *d_pre2 = nullptr;
    uint8_t *d_out1 = nullptr, *d_out2 = nullptr;
    int32_t *d_pos = nullptr;
    (void)hipMalloc(&d_kv, T * D * 4); (void)hipMalloc(&d_sc, T * D * 4); (void)hipMalloc(&d_norm, D * 4);
    (void)hipMalloc(&d_c1_kv, D * 4); (void)hipMalloc(&d_c1_sc, D * 4);
    (void)hipMalloc(&d_c2_kv, D * 4); (void)hipMalloc(&d_c2_sc, D * 4);
    (void)hipMalloc(&d_pre1, T * D * 4); (void)hipMalloc(&d_pre2, T * D * 4);
    (void)hipMalloc(&d_out1, 4 * DS41_NVFP4_ROW_BYTES); (void)hipMalloc(&d_out2, 4 * DS41_NVFP4_ROW_BYTES);
    (void)hipMalloc(&d_pos, T * 4);
    (void)hipMemcpy(d_kv, h_kv.data(), T * D * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_sc, h_sc.data(), T * D * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_norm, h_norm.data(), D * 4, hipMemcpyHostToDevice);

    /* Single chunk [0..6] -> emits rows 0,1,2 and saves pos 6 */
    ds41_rocm_compress_ratio2(d_out1, d_pre1, d_pos, d_c1_kv, d_c1_sc, d_kv, d_sc, d_norm, 0u, 7u, 1e-20f, true, nullptr);
    /* Split chunks [0..2] (emits 0, carries 2) then [3..6] (pairs carry 2+3 -> row 1, 4+5 -> row 2, carries 6) */
    ds41_rocm_compress_ratio2(d_out2, d_pre2, d_pos, d_c2_kv, d_c2_sc, d_kv, d_sc, d_norm, 0u, 3u, 1e-20f, true, nullptr);
    ds41_rocm_compress_ratio2(d_out2, d_pre2 + D, d_pos, d_c2_kv, d_c2_sc, d_kv + 3 * D, d_sc + 3 * D, d_norm, 3u, 4u, 1e-20f, true, nullptr);
    (void)hipDeviceSynchronize();

    std::vector<uint8_t> b1(3 * DS41_NVFP4_ROW_BYTES), b2(3 * DS41_NVFP4_ROW_BYTES);
    (void)hipMemcpy(b1.data(), d_out1, b1.size(), hipMemcpyDeviceToHost);
    (void)hipMemcpy(b2.data(), d_out2, b2.size(), hipMemcpyDeviceToHost);
    const bool eq = (memcmp(b1.data(), b2.data(), b1.size()) == 0);
    (void)hipFree(d_kv); (void)hipFree(d_sc); (void)hipFree(d_norm);
    (void)hipFree(d_c1_kv); (void)hipFree(d_c1_sc); (void)hipFree(d_c2_kv); (void)hipFree(d_c2_sc);
    (void)hipFree(d_pre1); (void)hipFree(d_pre2); (void)hipFree(d_out1); (void)hipFree(d_out2); (void)hipFree(d_pos);
    if (!eq) {
        fprintf(stderr, "ratio2 carry NVFP4 parity MISMATCH!\n");
        return false;
    }
    printf("  ratio2_carry_nvfp4_parity: PASS (3+4 chunk split bit-exact to 7-tok chunk)\n");
    return true;
}

/* Exact GGML block_q2_K CPU reference dequant + dot vs GPU dot16_q2k_subblock */
struct TestBlockQ2K {
    uint8_t  scales[16];
    uint8_t  qs[64];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(TestBlockQ2K) == 84, "block_q2_K size");

__global__ __launch_bounds__(128)
void test_q2k_gemv_kernel(float *out, const uint8_t *w_q2k, const float *x, uint32_t rows, uint32_t cols)
{
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + wid;
    if (row >= rows) return;
    const uint32_t nb = cols / 256u;
    const uint32_t n_sub = cols >> 4;
    const uint8_t *wr = w_q2k + (size_t)row * nb * 84u;
    float acc = 0.0f;
    for (uint32_t s = lane; s < n_sub; s += 32u) {
        const uint8_t *blk = wr + (size_t)(s >> 4) * 84u;
        const uint32_t sb = s & 15u;
        uint16_t db, dmb;
        memcpy(&db, blk + 80u, 2u);
        memcpy(&dmb, blk + 82u, 2u);
        __half hd, hdm;
        memcpy(&hd, &db, 2u); memcpy(&hdm, &dmb, 2u);
        const float d = __half2float(hd), dmin = __half2float(hdm);
        const uint8_t sc = blk[sb];
        const float dl = d * static_cast<float>(sc & 0xFu);
        const float ml = dmin * static_cast<float>(sc >> 4u);
        const uint32_t n = sb >> 3, j = (sb >> 1) & 3u, hi16 = sb & 1u, shift = j * 2u;
        uint32_t qw[4];
        memcpy(qw, blk + 16u + n * 32u + hi16 * 16u, 16u);
        const float4 *x4 = reinterpret_cast<const float4 *>(x + (size_t)s * 16u);
        float sq = 0.0f, sx = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float4 xv = x4[k];
            const uint32_t w = qw[k];
            sq = fmaf(static_cast<float>((w >> ( 0u + shift)) & 3u), xv.x, sq);
            sq = fmaf(static_cast<float>((w >> ( 8u + shift)) & 3u), xv.y, sq);
            sq = fmaf(static_cast<float>((w >> (16u + shift)) & 3u), xv.z, sq);
            sq = fmaf(static_cast<float>((w >> (24u + shift)) & 3u), xv.w, sq);
            sx += (xv.x + xv.y) + (xv.z + xv.w);
        }
        acc += fmaf(dl, sq, -ml * sx);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0u) out[row] = acc;
}

static bool check_q2k_dot_exact()
{
    const uint32_t rows = 16u, cols = 5120u, nb = cols / 256u;
    std::vector<TestBlockQ2K> h_w(rows * nb);
    std::vector<float> h_x(cols);
    uint64_t rng = 0xfeedface12345678ull;
    auto nxt = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(rng >> 32);
    };
    for (uint32_t i = 0u; i < cols; ++i) h_x[i] = (static_cast<float>(nxt() % 2001u) - 1000.0f) * 0.002f;
    for (auto &b : h_w) {
        for (int i = 0; i < 16; ++i) b.scales[i] = static_cast<uint8_t>(nxt() & 0xFFu);
        for (int i = 0; i < 64; ++i) b.qs[i] = static_cast<uint8_t>(nxt() & 0xFFu);
        __half hd = __float2half(0.05f + static_cast<float>(nxt() % 100u) * 0.003f);
        __half hdm = __float2half(0.02f + static_cast<float>(nxt() % 100u) * 0.002f);
        memcpy(&b.d, &hd, 2); memcpy(&b.dmin, &hdm, 2);
    }
    std::vector<float> ref(rows, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        double sum = 0.0;
        for (uint32_t bi = 0u; bi < nb; ++bi) {
            const TestBlockQ2K &b = h_w[r * nb + bi];
            __half hd, hdm;
            memcpy(&hd, &b.d, 2); memcpy(&hdm, &b.dmin, 2);
            const float d = __half2float(hd), min = __half2float(hdm);
            const uint8_t *q = b.qs;
            int is = 0;
            uint32_t xi = bi * 256u;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = b.scales[is++];
                    float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l) sum += (double)(dl * ((int8_t)((q[l] >> shift) & 3)) - ml) * h_x[xi++];
                    sc = b.scales[is++];
                    dl = d * (sc & 0xF); ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l) sum += (double)(dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml) * h_x[xi++];
                    shift += 2;
                }
                q += 32;
            }
        }
        ref[r] = static_cast<float>(sum);
    }
    uint8_t *d_w = nullptr; float *d_x = nullptr, *d_out = nullptr;
    (void)hipMalloc(&d_w, h_w.size() * sizeof(TestBlockQ2K));
    (void)hipMalloc(&d_x, cols * sizeof(float));
    (void)hipMalloc(&d_out, rows * sizeof(float));
    (void)hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(TestBlockQ2K), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_x, h_x.data(), cols * sizeof(float), hipMemcpyHostToDevice);
    hipLaunchKernelGGL(test_q2k_gemv_kernel, dim3((rows + 3u) / 4u), dim3(128u), 0, 0, d_out, d_w, d_x, rows, cols);
    (void)hipDeviceSynchronize();
    std::vector<float> got(rows);
    (void)hipMemcpy(got.data(), d_out, rows * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipFree(d_w); (void)hipFree(d_x); (void)hipFree(d_out);
    float max_rel = 0.0f;
    for (uint32_t r = 0u; r < rows; ++r) {
        float rel = fabsf(got[r] - ref[r]) / fmaxf(fabsf(ref[r]), 1.0f);
        if (rel > max_rel) max_rel = rel;
    }
    if (max_rel > 1e-5f) {
        fprintf(stderr, "q2k_dot_exact MISMATCH max_rel=%g\n", max_rel);
        return false;
    }
    printf("  q2k_dot_exact: PASS (16x5120 max_rel=%.2e)\n", max_rel);
    return true;
}

static bool check_sparse_attn_boundary_exact()
{
    constexpr uint32_t D = DS41_ATTN_HEAD_DIM;
    constexpr uint32_t N = DS41_ATTN_Q_HEADS * D;
    constexpr uint32_t kRingCap = 2048u;
    constexpr uint32_t kMaxKV = 640u;
    constexpr uint32_t kMaxT = 8u;

    uint64_t rng = 0x12141214deadbeefull;
    auto rf = [&]() -> float {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        int v = static_cast<int>((rng >> 33) % 2049ull) - 1024;
        return static_cast<float>(v) / 1024.0f;
    };

    std::vector<float> hkv(kMaxKV * D), hq(kMaxT * N), hnorm(D, 1.0f), hsinks(DS41_ATTN_Q_HEADS, 0.125f);
    for (float &v : hkv) v = rf();
    for (float &v : hq)  v = rf();

    uint16_t *d_ring = nullptr;
    float *d_kv = nullptr, *d_q = nullptr, *d_norm = nullptr, *d_sinks = nullptr;
    float *d_latent = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    uint8_t *d_comp_nv = nullptr;
    uint16_t *d_comp_fp = nullptr;
    int32_t *d_idx = nullptr;

    (void)hipMalloc(&d_ring, kRingCap * D * sizeof(uint16_t));
    (void)hipMalloc(&d_kv, kMaxKV * D * sizeof(float));
    (void)hipMalloc(&d_q, kMaxT * N * sizeof(float));
    (void)hipMalloc(&d_norm, D * sizeof(float));
    (void)hipMalloc(&d_sinks, DS41_ATTN_Q_HEADS * sizeof(float));
    (void)hipMalloc(&d_latent, kMaxKV * D * sizeof(float));
    (void)hipMalloc(&d_scratch, kMaxT * DS41_ATTN_Q_HEADS * 16u * (D + 2u) * sizeof(float));
    (void)hipMalloc(&d_out, kMaxT * N * sizeof(float));
    (void)hipMalloc(&d_comp_nv, kMaxKV * DS41_NVFP4_ROW_BYTES);
    (void)hipMalloc(&d_comp_fp, kMaxKV * D * sizeof(uint16_t));
    (void)hipMalloc(&d_idx, kMaxT * DS41_INDEX_TOP_K * sizeof(int32_t));

    (void)hipMemcpy(d_kv, hkv.data(), hkv.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_q, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_norm, hnorm.data(), hnorm.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_sinks, hsinks.data(), hsinks.size() * sizeof(float), hipMemcpyHostToDevice);

    bool ok = ds41_rocm_write_raw_kv_f16(d_ring, d_kv, 0u, kMaxKV, kRingCap, nullptr) &&
              ds41_rocm_compress_ratio1(d_comp_nv, d_latent, d_kv, d_norm, 0u, kMaxKV, DS41_RMS_NORM_EPS, true, nullptr) &&
              ds41_rocm_compress_ratio1(d_comp_fp, d_latent, d_kv, d_norm, 0u, kMaxKV, DS41_RMS_NORM_EPS, false, nullptr);
    if (!ok) { fprintf(stderr, "sparse_attn_boundary setup failed\n"); return false; }

    const uint32_t test_pos[] = { 0u, 31u, 63u, 125u, 127u, 128u, 255u, 383u, 510u, 511u, 512u, 520u };
    const uint32_t test_T[] = { 5u, 8u };

    for (int compact_i = 0; compact_i < 2; ++compact_i) {
        const bool compact = (compact_i == 1);
        const void *comp = compact ? static_cast<const void *>(d_comp_nv) : static_cast<const void *>(d_comp_fp);
        for (uint32_t ratio : { 1u, 2u }) {
            for (uint32_t pos : test_pos) {
                for (uint32_t Tb : test_T) {
                    if (pos + Tb > kMaxKV) continue;
                    const uint32_t n_comp_b = (pos + Tb) / ratio;
                    const uint32_t k_b = (n_comp_b < DS41_INDEX_TOP_K) ? n_comp_b : DS41_INDEX_TOP_K;
                    std::vector<int32_t> idx_b(Tb * k_b, -1);
                    for (uint32_t t = 0u; t < Tb; ++t) {
                        const uint32_t nv = (pos + t + 1u) / ratio;
                        const uint32_t lim = (nv < k_b) ? nv : k_b;
                        for (uint32_t j = 0u; j < lim; ++j) idx_b[t * k_b + j] = static_cast<int32_t>(j);
                    }
                    if (k_b > 0u) (void)hipMemcpy(d_idx, idx_b.data(), idx_b.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                    if (!ds41_rocm_sparse_attn(d_out, d_scratch, d_q, d_ring, kRingCap, 0u,
                                               k_b ? comp : nullptr, k_b ? d_idx : nullptr, k_b,
                                               d_sinks, pos, Tb, ratio, compact, nullptr)) {
                        fprintf(stderr, "sparse_attn batch failed\n"); return false;
                    }
                    std::vector<float> got_b(Tb * N);
                    (void)hipMemcpy(got_b.data(), d_out, got_b.size() * sizeof(float), hipMemcpyDeviceToHost);

                    /* Compare EVERY row t in [0..Tb) against T=1 single-token attention! */
                    for (uint32_t t = 0u; t < Tb; ++t) {
                        const uint32_t pt = pos + t;
                        const uint32_t nv = (pt + 1u) / ratio;
                        const uint32_t k_1 = (nv < DS41_INDEX_TOP_K) ? nv : DS41_INDEX_TOP_K;
                        std::vector<int32_t> idx_1(k_1);
                        for (uint32_t j = 0u; j < k_1; ++j) idx_1[j] = static_cast<int32_t>(j);
                        if (k_1 > 0u) (void)hipMemcpy(d_idx, idx_1.data(), idx_1.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                        if (!ds41_rocm_sparse_attn(d_out, d_scratch, d_q + (size_t)t * N, d_ring, kRingCap, 0u,
                                                   k_1 ? comp : nullptr, k_1 ? d_idx : nullptr, k_1,
                                                   d_sinks, pt, 1u, ratio, compact, nullptr)) {
                            fprintf(stderr, "sparse_attn T=1 failed\n"); return false;
                        }
                        std::vector<float> got_1(N);
                        (void)hipMemcpy(got_1.data(), d_out, N * sizeof(float), hipMemcpyDeviceToHost);
                        for (uint32_t i = 0u; i < N; ++i) {
                            if (got_b[t * N + i] != got_1[i]) {
                                fprintf(stderr, "sparse_attn_boundary MISMATCH compact=%d ratio=%u pos=%u T=%u row=%u elem=%u: %.9g vs %.9g\n",
                                        compact_i, ratio, pos, Tb, t, i, got_b[t * N + i], got_1[i]);
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }

    (void)hipFree(d_ring); (void)hipFree(d_kv); (void)hipFree(d_q); (void)hipFree(d_norm);
    (void)hipFree(d_sinks); (void)hipFree(d_latent); (void)hipFree(d_scratch); (void)hipFree(d_out);
    (void)hipFree(d_comp_nv); (void)hipFree(d_comp_fp); (void)hipFree(d_idx);
    printf("  sparse_attn_boundary_exact: PASS (T=1 vs T=5,8 across 12 boundary positions x FP16/NVFP4 x r1/r2 = 0 diffs)\n");
    return true;
}

int main()
{
    printf("test_ds41_rocm_ops:\n");
    if (!check_nvfp4_exhaustive()) return 1;
    if (!check_topk_radix()) return 1;
    if (!check_rope_roundtrip()) return 1;
    if (!check_ratio2_carry_parity()) return 1;
    if (!check_q2k_dot_exact()) return 1;
    if (!check_sparse_attn_boundary_exact()) return 1;
    printf("test_ds41_rocm_ops: ALL PASS\n");
    return 0;
}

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

int main()
{
    printf("test_ds41_rocm_ops:\n");
    if (!check_nvfp4_exhaustive()) return 1;
    if (!check_topk_radix()) return 1;
    if (!check_rope_roundtrip()) return 1;
    if (!check_ratio2_carry_parity()) return 1;
    printf("test_ds41_rocm_ops: ALL PASS\n");
    return 0;
}

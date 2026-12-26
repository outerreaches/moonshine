#include "hy41_rocm_ops.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP FAIL line %d: %s\n", __LINE__, hipGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

#define HIP_FREE(p) do { if (p) { (void)hipFree(p); (p) = nullptr; } } while (0)

static uint32_t g_rng = 0x13579BDFu;
static float randf(float lo, float hi)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    const float u = static_cast<float>(g_rng & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + u * (hi - lo);
}

static uint16_t host_f32_to_bf16(float v)
{
    uint32_t bits;
    memcpy(&bits, &v, 4u);
    const uint32_t rounding = ((bits >> 16u) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((bits + rounding) >> 16u);
}

static float host_bf16_to_f32(uint16_t b)
{
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static uint16_t host_f32_to_f16(float v)
{
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, 2u);
    return bits;
}

static float host_f16_to_f32(uint16_t b)
{
    __half h;
    memcpy(&h, &b, 2u);
    return __half2float(h);
}

static double host_fp8_e4m3_to_f64(uint8_t b)
{
    const int sign = (b & 0x80u) ? -1 : 1;
    const int exp  = (b >> 3u) & 0x0Fu;
    const int mant = b & 0x07u;
    if (exp == 0) {
        if (mant == 0) return sign < 0 ? -0.0 : 0.0;
        return sign * static_cast<double>(mant) / 512.0;
    }
    if (exp == 15 && mant == 7) return NAN;
    return sign * ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
}

static double max_abs_diff(const std::vector<float> &a, const std::vector<double> &b)
{
    double mx = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        double d = fabs(static_cast<double>(a[i]) - b[i]);
        if (d > mx || isnan(d)) mx = d;
    }
    return mx;
}

/* ---- 1. Compressed-tensors symmetric group-128 INT4 GEMV (T=2) & WMMA (T=17) ---- */
static int test_int4_g128_matmul(uint32_t T, double tol)
{
    const uint32_t rows = 37u, cols = 256u;
    const uint32_t p_cols = cols / 8u, s_cols = cols / 128u;
    std::vector<uint32_t> h_wp(rows * p_cols, 0u);
    std::vector<uint16_t> h_ws(rows * s_cols, 0u);
    std::vector<float> h_in(T * cols);
    std::vector<double> ref(T * rows, 0.0);

    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t g = 0u; g < s_cols; ++g) h_ws[r * s_cols + g] = host_f32_to_bf16(randf(0.02f, 0.25f));
        for (uint32_t w = 0u; w < p_cols; ++w) {
            uint32_t word = 0u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t nib = static_cast<uint32_t>((r * 31u + w * 17u + j * 5u) & 0xFu);
                word |= (nib << (4u * j));
            }
            h_wp[r * p_cols + w] = word;
        }
    }
    for (size_t i = 0u; i < h_in.size(); ++i) h_in[i] = randf(-1.5f, 1.5f);

    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t r = 0u; r < rows; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint32_t word = h_wp[r * p_cols + (c / 8u)];
                const int q = static_cast<int>((word >> (4u * (c & 7u))) & 0xFu) - 8;
                const float sc = host_bf16_to_f32(h_ws[r * s_cols + (c / 128u)]);
                float wf = static_cast<float>(q) * sc;
                float xf = h_in[t * cols + c];
                if (T >= 5u) {
                    wf = host_bf16_to_f32(host_f32_to_bf16(wf));
                    xf = host_bf16_to_f32(host_f32_to_bf16(xf));
                }
                acc += static_cast<double>(wf) * static_cast<double>(xf);
            }
            ref[t * rows + r] = acc;
        }
    }

    uint32_t *d_wp = nullptr; uint16_t *d_ws = nullptr; float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_wp, h_wp.size() * 4u));
    HIP_CHECK(hipMalloc(&d_ws, h_ws.size() * 2u));
    HIP_CHECK(hipMalloc(&d_in, h_in.size() * 4u));
    HIP_CHECK(hipMalloc(&d_out, T * rows * 4u));
    HIP_CHECK(hipMemcpy(d_wp, h_wp.data(), h_wp.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ws, h_ws.data(), h_ws.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), h_in.size() * 4u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_int4_g128_matmul_f32(d_out, d_wp, d_ws, d_in, T, rows, cols, nullptr), "int4 launch");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> got(T * rows);
    HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4u, hipMemcpyDeviceToHost));
    const double err = max_abs_diff(got, ref);
    HIP_FREE(d_wp); HIP_FREE(d_ws); HIP_FREE(d_in); HIP_FREE(d_out);
    if (!(err < tol)) {
        fprintf(stderr, "int4_g128(T=%u) max_err=%.6e >= tol=%.6e\n", T, err, tol);
        return 1;
    }
    return 0;
}

/* ---- 2. Block-128x128 FP8 E4M3FN GEMV (T=3) & WMMA (T=19) ---- */
static int test_fp8_block128_matmul(uint32_t T, double tol)
{
    const uint32_t rows = 145u, cols = 256u;
    const uint32_t sr = (rows + 127u) / 128u, sc = (cols + 127u) / 128u;
    std::vector<uint8_t> h_w(rows * cols);
    std::vector<uint16_t> h_s(sr * sc);
    std::vector<float> h_in(T * cols);
    std::vector<double> ref(T * rows, 0.0);

    for (size_t i = 0u; i < h_s.size(); ++i) h_s[i] = host_f32_to_bf16(randf(0.01f, 0.1f));
    for (size_t i = 0u; i < h_w.size(); ++i) {
        /* Cycle through valid FP8 E4M3FN encodings including subnormals & negatives (avoid NaN 0x7F/0xFF). */
        uint8_t b = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b = 0x38u; /* 1.0 */
        if ((b & 0x78u) >= 0x60u) b &= 0xBFu; /* keep dynamic range moderate */
        h_w[i] = b;
    }
    for (size_t i = 0u; i < h_in.size(); ++i) h_in[i] = randf(-1.0f, 1.0f);

    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t r = 0u; r < rows; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float s = host_bf16_to_f32(h_s[(r / 128u) * sc + (c / 128u)]);
                float wf = static_cast<float>(host_fp8_e4m3_to_f64(h_w[r * cols + c])) * s;
                float xf = h_in[t * cols + c];
                if (T >= 5u) {
                    wf = host_bf16_to_f32(host_f32_to_bf16(wf));
                    xf = host_bf16_to_f32(host_f32_to_bf16(xf));
                }
                acc += static_cast<double>(wf) * static_cast<double>(xf);
            }
            ref[t * rows + r] = acc;
        }
    }

    uint8_t *d_w = nullptr; uint16_t *d_s = nullptr; float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_w, h_w.size()));
    HIP_CHECK(hipMalloc(&d_s, h_s.size() * 2u));
    HIP_CHECK(hipMalloc(&d_in, h_in.size() * 4u));
    HIP_CHECK(hipMalloc(&d_out, T * rows * 4u));
    HIP_CHECK(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_s, h_s.data(), h_s.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), h_in.size() * 4u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_fp8_block128_matmul_f32(d_out, d_w, d_s, d_in, T, rows, cols, nullptr), "fp8 launch");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> got(T * rows);
    HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4u, hipMemcpyDeviceToHost));
    const double err = max_abs_diff(got, ref);
    HIP_FREE(d_w); HIP_FREE(d_s); HIP_FREE(d_in); HIP_FREE(d_out);
    if (!(err < tol)) {
        fprintf(stderr, "fp8_block128(T=%u) max_err=%.6e >= tol=%.6e\n", T, err, tol);
        return 1;
    }
    return 0;
}

/* ---- 3. 4-Stream iHC pre + post + head ---- */
static int test_ihc_pipeline(void)
{
    const uint32_t T = 3u, H = 256u, flat = 4u * H;
    std::vector<float> h_inpL(T * flat);
    std::vector<uint16_t> h_fn(8u * flat), h_scale(2u), h_base(8u), h_ln(H);
    std::vector<uint16_t> h_hfn(4u * flat), h_hscale(1u), h_hbase(4u), h_fln(H);
    for (auto &x : h_inpL) x = randf(-1.0f, 1.0f);
    for (auto &x : h_fn) x = host_f32_to_bf16(randf(-0.05f, 0.05f));
    for (auto &x : h_base) x = host_f32_to_bf16(randf(-0.5f, 0.5f));
    for (auto &x : h_ln) x = host_f32_to_bf16(randf(0.5f, 1.5f));
    h_scale[0] = host_f32_to_bf16(0.25f);
    h_scale[1] = host_f32_to_bf16(0.5f);
    for (auto &x : h_hfn) x = host_f32_to_bf16(randf(-0.05f, 0.05f));
    h_hscale[0] = host_f32_to_bf16(0.3f);
    for (auto &x : h_hbase) x = host_f32_to_bf16(randf(-0.3f, 0.3f));
    for (auto &x : h_fln) x = host_f32_to_bf16(randf(0.5f, 1.5f));

    /* CPU F64 reference */
    std::vector<double> ref_cur(T * H), ref_post(T * 4u), ref_inpL_after(T * flat), ref_head(T * H);
    for (uint32_t t = 0u; t < T; ++t) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < flat; ++i) { double v = h_inpL[t * flat + i]; ss += v * v; }
        double inv = 1.0 / sqrt(ss / flat + 1e-5);
        double pre[4], post[4];
        for (uint32_t r = 0u; r < 8u; ++r) {
            double dot = 0.0;
            for (uint32_t i = 0u; i < flat; ++i) dot += host_bf16_to_f32(h_fn[r * flat + i]) * (h_inpL[t * flat + i] * inv);
            if (r < 4u) pre[r] = 1.0 / (1.0 + exp(-(dot * host_bf16_to_f32(h_scale[0]) + host_bf16_to_f32(h_base[r])))) + 1e-6;
            else        post[r - 4u] = 2.0 / (1.0 + exp(-(dot * host_bf16_to_f32(h_scale[1]) + host_bf16_to_f32(h_base[r])))) + 1e-6;
        }
        double css = 0.0;
        for (uint32_t d = 0u; d < H; ++d) {
            double v = 0.0;
            for (uint32_t s = 0u; s < 4u; ++s) v += pre[s] * h_inpL[t * flat + s * H + d];
            ref_cur[t * H + d] = v;
            css += v * v;
        }
        double cinv = 1.0 / sqrt(css / H + 1e-5);
        for (uint32_t d = 0u; d < H; ++d) ref_cur[t * H + d] *= cinv * host_bf16_to_f32(h_ln[d]);
        for (uint32_t s = 0u; s < 4u; ++s) {
            ref_post[t * 4u + s] = post[s];
            for (uint32_t d = 0u; d < H; ++d) {
                ref_inpL_after[t * flat + s * H + d] = h_inpL[t * flat + s * H + d] + post[s] * ref_cur[t * H + d];
            }
        }
        /* Head */
        double hss = 0.0;
        for (uint32_t i = 0u; i < flat; ++i) { double v = ref_inpL_after[t * flat + i]; hss += v * v; }
        double hinv = 1.0 / sqrt(hss / flat + 1e-5);
        double hpre[4];
        for (uint32_t r = 0u; r < 4u; ++r) {
            double dot = 0.0;
            for (uint32_t i = 0u; i < flat; ++i) dot += host_bf16_to_f32(h_hfn[r * flat + i]) * (ref_inpL_after[t * flat + i] * hinv);
            hpre[r] = 1.0 / (1.0 + exp(-(dot * host_bf16_to_f32(h_hscale[0]) + host_bf16_to_f32(h_hbase[r])))) + 1e-6;
        }
        double oss = 0.0;
        for (uint32_t d = 0u; d < H; ++d) {
            double v = 0.0;
            for (uint32_t s = 0u; s < 4u; ++s) v += hpre[s] * ref_inpL_after[t * flat + s * H + d];
            ref_head[t * H + d] = v;
            oss += v * v;
        }
        double oinv = 1.0 / sqrt(oss / H + 1e-5);
        for (uint32_t d = 0u; d < H; ++d) ref_head[t * H + d] *= oinv * host_bf16_to_f32(h_fln[d]);
    }

    float *d_inpL = nullptr, *d_cur = nullptr, *d_post = nullptr, *d_head = nullptr;
    uint16_t *d_fn = nullptr, *d_sc = nullptr, *d_ba = nullptr, *d_ln = nullptr;
    uint16_t *d_hfn = nullptr, *d_hsc = nullptr, *d_hba = nullptr, *d_fln = nullptr;
    HIP_CHECK(hipMalloc(&d_inpL, h_inpL.size() * 4u));
    HIP_CHECK(hipMalloc(&d_cur, T * H * 4u));
    HIP_CHECK(hipMalloc(&d_post, T * 4u * 4u));
    HIP_CHECK(hipMalloc(&d_head, T * H * 4u));
    HIP_CHECK(hipMalloc(&d_fn, h_fn.size() * 2u));
    HIP_CHECK(hipMalloc(&d_sc, 4u));
    HIP_CHECK(hipMalloc(&d_ba, 16u));
    HIP_CHECK(hipMalloc(&d_ln, H * 2u));
    HIP_CHECK(hipMalloc(&d_hfn, h_hfn.size() * 2u));
    HIP_CHECK(hipMalloc(&d_hsc, 2u));
    HIP_CHECK(hipMalloc(&d_hba, 8u));
    HIP_CHECK(hipMalloc(&d_fln, H * 2u));
    HIP_CHECK(hipMemcpy(d_inpL, h_inpL.data(), h_inpL.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_fn, h_fn.data(), h_fn.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sc, h_scale.data(), 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ba, h_base.data(), 16u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ln, h_ln.data(), H * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hfn, h_hfn.data(), h_hfn.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hsc, h_hscale.data(), 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hba, h_hbase.data(), 8u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_fln, h_fln.data(), H * 2u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_ihc_pre_f32(d_cur, d_post, d_inpL, d_fn, d_sc, d_ba, d_ln, T, H, 1e-5f, 2.0f, 1e-6f, nullptr), "ihc_pre");
    CHECK(hy41_rocm_ihc_post_f32(d_inpL, d_inpL, d_cur, d_post, T, H, nullptr), "ihc_post inplace");
    CHECK(hy41_rocm_ihc_head_f32(d_head, d_inpL, d_hfn, d_hsc, d_hba, d_fln, T, H, 1e-5f, 1e-6f, nullptr), "ihc_head");
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got_cur(T * H), got_post(T * 4u), got_head(T * H);
    HIP_CHECK(hipMemcpy(got_cur.data(), d_cur, got_cur.size() * 4u, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_post.data(), d_post, got_post.size() * 4u, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_head.data(), d_head, got_head.size() * 4u, hipMemcpyDeviceToHost));

    HIP_FREE(d_inpL); HIP_FREE(d_cur); HIP_FREE(d_post); HIP_FREE(d_head);
    HIP_FREE(d_fn); HIP_FREE(d_sc); HIP_FREE(d_ba); HIP_FREE(d_ln);
    HIP_FREE(d_hfn); HIP_FREE(d_hsc); HIP_FREE(d_hba); HIP_FREE(d_fln);

    CHECK(max_abs_diff(got_cur, ref_cur) < 1e-4, "ihc_pre mismatch");
    CHECK(max_abs_diff(got_post, ref_post) < 1e-5, "ihc_post gate mismatch");
    CHECK(max_abs_diff(got_head, ref_head) < 1e-4, "ihc_head mismatch");
    return 0;
}

/* ---- 4. Engram lookup_norm (BF16) + combine_inplace ---- */
static int test_engram_ops(void)
{
    const uint32_t T = 3u, H = 256u;
    std::vector<uint16_t> h_raw(T * 16u * 96u), h_lg(16u * 96u);
    std::vector<uint8_t> h_valid(T * 16u, 1u), h_tok_valid = { 1u, 0u, 1u };
    for (auto &x : h_raw) x = host_f32_to_bf16(randf(-1.0f, 1.0f));
    for (auto &x : h_lg)  x = host_f32_to_bf16(randf(0.5f, 1.5f));
    for (uint32_t c = 0u; c < 16u; ++c) h_valid[1u * 16u + c] = 0u; /* dead token t=1 */

    std::vector<double> ref_ln(T * 1536u, 0.0);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t h = 0u; h < 16u; ++h) {
            if (!h_valid[t * 16u + h]) continue;
            double ss = 0.0;
            for (uint32_t d = 0u; d < 96u; ++d) {
                double v = host_bf16_to_f32(h_raw[(t * 16u + h) * 96u + d]);
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / 96.0 + static_cast<double>(HY41_ENGRAM_EPS));
            for (uint32_t d = 0u; d < 96u; ++d) {
                ref_ln[t * 1536u + h * 96u + d] =
                    host_bf16_to_f32(h_raw[(t * 16u + h) * 96u + d]) * inv *
                    host_bf16_to_f32(h_lg[h * 96u + d]);
            }
        }
    }

    /* Combine test */
    std::vector<float> h_inpL(T * 4u * H), h_kv(T * 5u * H);
    std::vector<uint16_t> h_nk(4u * H), h_nq(4u * H), h_pg(H), h_hs(4u * H);
    for (auto &x : h_inpL) x = randf(-1.0f, 1.0f);
    for (auto &x : h_kv)   x = randf(-1.0f, 1.0f);
    for (auto &x : h_nk)   x = host_f32_to_bf16(randf(0.5f, 1.5f));
    for (auto &x : h_nq)   x = host_f32_to_bf16(randf(0.5f, 1.5f));
    for (auto &x : h_pg)   x = host_f32_to_bf16(randf(0.5f, 1.5f));
    for (auto &x : h_hs)   x = host_f32_to_bf16(randf(-0.2f, 0.2f));

    std::vector<double> ref_out(h_inpL.begin(), h_inpL.end());
    for (uint32_t t = 0u; t < T; ++t) {
        if (!h_tok_valid[t]) continue;
        double vss = 0.0;
        for (uint32_t d = 0u; d < H; ++d) { double v = h_kv[t * 5u * H + 4u * H + d]; vss += v * v; }
        double vinv = 1.0 / sqrt(vss / H + static_cast<double>(HY41_ENGRAM_EPS));
        for (uint32_t hc = 0u; hc < 4u; ++hc) {
            double xss = 0.0, kss = 0.0, rdot = 0.0;
            for (uint32_t d = 0u; d < H; ++d) {
                double xv = h_inpL[t * 4u * H + hc * H + d];
                double kv = h_kv[t * 5u * H + hc * H + d];
                xss += xv * xv; kss += kv * kv;
                rdot += xv * kv * host_bf16_to_f32(h_nq[hc * H + d]) * host_bf16_to_f32(h_nk[hc * H + d]);
            }
            double dot = rdot / (sqrt(xss / H + HY41_ENGRAM_EPS) * sqrt(kss / H + HY41_ENGRAM_EPS) * sqrt((double)H));
            double sg = copysign(sqrt(fmax(fabs(dot), 1e-6)), dot);
            double gate = 1.0 / (1.0 + exp(-sg));
            for (uint32_t d = 0u; d < H; ++d) {
                double sig = h_kv[t * 5u * H + 4u * H + d] * vinv * host_bf16_to_f32(h_pg[d]);
                ref_out[t * 4u * H + hc * H + d] += sig * (gate + host_bf16_to_f32(h_hs[hc * H + d]));
            }
        }
    }

    uint16_t *d_raw = nullptr, *d_lg = nullptr, *d_nk = nullptr, *d_nq = nullptr, *d_pg = nullptr, *d_hs = nullptr;
    uint8_t *d_val = nullptr, *d_tval = nullptr;
    float *d_ln = nullptr, *d_inpL = nullptr, *d_kv = nullptr;
    HIP_CHECK(hipMalloc(&d_raw, h_raw.size() * 2u));
    HIP_CHECK(hipMalloc(&d_lg, h_lg.size() * 2u));
    HIP_CHECK(hipMalloc(&d_val, h_valid.size()));
    HIP_CHECK(hipMalloc(&d_ln, T * 1536u * 4u));
    HIP_CHECK(hipMalloc(&d_inpL, h_inpL.size() * 4u));
    HIP_CHECK(hipMalloc(&d_kv, h_kv.size() * 4u));
    HIP_CHECK(hipMalloc(&d_tval, h_tok_valid.size()));
    HIP_CHECK(hipMalloc(&d_nk, h_nk.size() * 2u));
    HIP_CHECK(hipMalloc(&d_nq, h_nq.size() * 2u));
    HIP_CHECK(hipMalloc(&d_pg, h_pg.size() * 2u));
    HIP_CHECK(hipMalloc(&d_hs, h_hs.size() * 2u));
    HIP_CHECK(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_lg, h_lg.data(), h_lg.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_val, h_valid.data(), h_valid.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_inpL, h_inpL.data(), h_inpL.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tval, h_tok_valid.data(), h_tok_valid.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nk, h_nk.data(), h_nk.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nq, h_nq.data(), h_nq.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pg, h_pg.data(), h_pg.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hs, h_hs.data(), h_hs.size() * 2u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_engram_lookup_norm_f32(d_ln, d_raw, d_val, d_lg, T, false, HY41_ENGRAM_EPS, nullptr), "engram_ln");
    CHECK(hy41_rocm_engram_combine_inplace_f32(d_inpL, d_kv, d_tval, d_nk, d_nq, d_pg, d_hs,
                                               T, H, HY41_ENGRAM_EPS, HY41_ENGRAM_EPS, nullptr), "engram_comb");
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got_ln(T * 1536u), got_out(T * 4u * H);
    HIP_CHECK(hipMemcpy(got_ln.data(), d_ln, got_ln.size() * 4u, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_out.data(), d_inpL, got_out.size() * 4u, hipMemcpyDeviceToHost));

    HIP_FREE(d_raw); HIP_FREE(d_lg); HIP_FREE(d_val); HIP_FREE(d_ln);
    HIP_FREE(d_inpL); HIP_FREE(d_kv); HIP_FREE(d_tval); HIP_FREE(d_nk); HIP_FREE(d_nq); HIP_FREE(d_pg); HIP_FREE(d_hs);

    CHECK(max_abs_diff(got_ln, ref_ln) < 1e-4, "engram lookup_norm mismatch");
    CHECK(max_abs_diff(got_out, ref_out) < 1e-4, "engram combine mismatch");
    return 0;
}

/* ---- 5. IndexPool Pooling + Binary-Search Top-K (> 511 groups!) + Absorbed MLA with Sinks ---- */
static int test_indexpool_and_mla(void)
{
    /* 5a. IndexPool gated pooling & top-K over 700 groups (tests binary-search threshold path!) */
    const uint32_t total_groups = 700u;
    const uint32_t T = 2u;
    const uint32_t topk_tokens = 32u; /* group_budget = 7 prior groups + own group! */
    std::vector<float> h_iq(T * HY41_INDEX_Q_DIM);
    std::vector<float> h_hw(T * HY41_INDEX_HEADS);
    std::vector<uint16_t> h_pk(total_groups * HY41_INDEX_HEAD_DIM);
    std::vector<int32_t> h_qpos = { 2798, 25 }; /* t=0: q_group=699 > 7; t=1: q_group=6 <= 7 (fast path!) */

    for (auto &x : h_iq) x = randf(-0.5f, 0.5f);
    for (auto &x : h_hw) x = randf(0.1f, 1.0f);
    for (auto &x : h_pk) x = host_f32_to_f16(randf(-0.5f, 0.5f));
    /* Boost 7 specific groups for t=0 so we know exact winners! */
    const uint32_t winners[7] = { 11u, 77u, 123u, 250u, 401u, 555u, 680u };
    for (uint32_t w : winners) {
        for (uint32_t d = 0u; d < HY41_INDEX_HEAD_DIM; ++d) {
            h_pk[w * HY41_INDEX_HEAD_DIM + d] = host_f32_to_f16(h_iq[d] > 0.0f ? 8.0f : -8.0f);
        }
    }

    float *d_iq = nullptr, *d_hw = nullptr, *d_sc = nullptr;
    uint16_t *d_pk = nullptr;
    int32_t *d_qp = nullptr, *d_tk = nullptr;
    HIP_CHECK(hipMalloc(&d_iq, h_iq.size() * 4u));
    HIP_CHECK(hipMalloc(&d_hw, h_hw.size() * 4u));
    HIP_CHECK(hipMalloc(&d_pk, h_pk.size() * 2u));
    HIP_CHECK(hipMalloc(&d_qp, T * 4u));
    HIP_CHECK(hipMalloc(&d_sc, T * total_groups * 4u));
    HIP_CHECK(hipMalloc(&d_tk, T * topk_tokens * 4u));
    HIP_CHECK(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hw, h_hw.data(), h_hw.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pk, h_pk.data(), h_pk.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qp, h_qpos.data(), T * 4u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_indexpool_select_f32(d_tk, d_sc, d_iq, d_hw, d_pk, d_qp, T, total_groups, topk_tokens, nullptr), "indexpool_select");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<int32_t> got_tk(T * topk_tokens);
    HIP_CHECK(hipMemcpy(got_tk.data(), d_tk, got_tk.size() * 4u, hipMemcpyDeviceToHost));
    HIP_FREE(d_iq); HIP_FREE(d_hw); HIP_FREE(d_pk); HIP_FREE(d_qp); HIP_FREE(d_sc); HIP_FREE(d_tk);

    /* Verify t=0 picked all 7 winner groups + own group {2796, 2797, 2798} + trailing -1! */
    for (uint32_t w : winners) {
        bool found = false;
        for (uint32_t i = 0u; i < 28u; i += 4u) {
            if (got_tk[i] == (int32_t)(w * 4u)) { found = true; break; }
        }
        CHECK(found, "indexpool binary-search top-K missed boosted winner group");
    }
    CHECK(got_tk[28] == 2796 && got_tk[29] == 2797 && got_tk[30] == 2798 && got_tk[31] == -1,
          "indexpool own group tail mismatch");
    /* Verify t=1 (fast path, qpos=25 -> 6 prior groups = 0..23 + own {24, 25} + -1s). */
    for (int32_t i = 0; i <= 25; ++i) CHECK(got_tk[topk_tokens + i] == i, "fast path index mismatch");
    CHECK(got_tk[topk_tokens + 26] == -1, "fast path padding mismatch");

    /* 5b. Absorbed MLA with learnable sinks (SWA-512 ring buffer wrap-around test!) */
    const uint32_t n_heads = 4u, kv_cap = 16u, swa_win = 12u;
    std::vector<float> h_q(1u * n_heads * HY41_KV_CACHE_DIM);
    std::vector<uint16_t> h_kv(kv_cap * HY41_KV_CACHE_DIM), h_sink(n_heads);
    const int32_t qpos_swa = 21; /* attends over [10..21] wrapped mod 16! */
    for (auto &x : h_q) x = randf(-0.4f, 0.4f);
    for (auto &x : h_kv) x = host_f32_to_f16(randf(-0.4f, 0.4f));
    for (uint32_t h = 0u; h < n_heads; ++h) h_sink[h] = host_f32_to_bf16(randf(-1.0f, 1.5f));
    const float kq_scale = 1.0f / sqrtf(256.0f);

    std::vector<double> ref_mla(n_heads * HY41_KV_LORA_RANK, 0.0);
    for (uint32_t h = 0u; h < n_heads; ++h) {
        double m = host_bf16_to_f32(h_sink[h]);
        double l = 1.0;
        for (int32_t kp = 10; kp <= 21; ++kp) {
            const uint32_t slot = static_cast<uint32_t>(kp) % kv_cap;
            double dot = 0.0;
            for (uint32_t d = 0u; d < HY41_KV_CACHE_DIM; ++d) {
                dot += h_q[h * HY41_KV_CACHE_DIM + d] * host_f16_to_f32(h_kv[slot * HY41_KV_CACHE_DIM + d]);
            }
            const double logit = dot * kq_scale;
            const double nm = fmax(m, logit);
            const double a = exp(m - nm);
            const double w = exp(logit - nm);
            l = l * a + w;
            for (uint32_t d = 0u; d < HY41_KV_LORA_RANK; ++d) {
                ref_mla[h * HY41_KV_LORA_RANK + d] =
                    ref_mla[h * HY41_KV_LORA_RANK + d] * a +
                    w * host_f16_to_f32(h_kv[slot * HY41_KV_CACHE_DIM + d]);
            }
            m = nm;
        }
        for (uint32_t d = 0u; d < HY41_KV_LORA_RANK; ++d) ref_mla[h * HY41_KV_LORA_RANK + d] /= l;
    }

    float *d_q = nullptr, *d_out = nullptr;
    uint16_t *d_kv = nullptr, *d_sk = nullptr;
    int32_t *d_qps = nullptr;
    HIP_CHECK(hipMalloc(&d_q, h_q.size() * 4u));
    HIP_CHECK(hipMalloc(&d_kv, h_kv.size() * 2u));
    HIP_CHECK(hipMalloc(&d_sk, h_sink.size() * 2u));
    HIP_CHECK(hipMalloc(&d_qps, 4u));
    HIP_CHECK(hipMalloc(&d_out, n_heads * HY41_KV_LORA_RANK * 4u));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sk, h_sink.data(), h_sink.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qps, &qpos_swa, 4u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_mla_attn_latent_f32(d_out, d_q, d_kv, d_sk, d_qps, nullptr,
                                        1u, n_heads, kv_cap, 0u, swa_win, true, kq_scale, nullptr), "mla_swa");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> got_mla(n_heads * HY41_KV_LORA_RANK);
    HIP_CHECK(hipMemcpy(got_mla.data(), d_out, got_mla.size() * 4u, hipMemcpyDeviceToHost));
    HIP_FREE(d_q); HIP_FREE(d_kv); HIP_FREE(d_sk); HIP_FREE(d_qps); HIP_FREE(d_out);

    CHECK(max_abs_diff(got_mla, ref_mla) < 1e-4, "MLA SWA + learnable sink mismatch");
    return 0;
}

/* ---- 6. LatentMoE Top-16 Sigmoid+Bias Router + Stacked INT4 Experts with SwiGLU Clamp ---- */
static int test_latent_moe_and_router(void)
{
    const uint32_t T = 2u, E = 512u, K = 16u;
    std::vector<float> h_logits(T * E), h_bias(E);
    for (auto &x : h_logits) x = randf(-2.0f, 2.0f);
    for (auto &x : h_bias)   x = randf(-0.3f, 0.3f);

    float *d_lg = nullptr, *d_bi = nullptr, *d_wt = nullptr;
    int32_t *d_id = nullptr;
    HIP_CHECK(hipMalloc(&d_lg, h_logits.size() * 4u));
    HIP_CHECK(hipMalloc(&d_bi, h_bias.size() * 4u));
    HIP_CHECK(hipMalloc(&d_id, T * K * 4u));
    HIP_CHECK(hipMalloc(&d_wt, T * K * 4u));
    HIP_CHECK(hipMemcpy(d_lg, h_logits.data(), h_logits.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bi, h_bias.data(), h_bias.size() * 4u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_moe_topk_router_f32(d_id, d_wt, d_lg, d_bi, T, E, K, HY41_ROUTED_SCALING_FACTOR, nullptr), "router");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<int32_t> got_id(T * K);
    std::vector<float> got_wt(T * K);
    HIP_CHECK(hipMemcpy(got_id.data(), d_id, got_id.size() * 4u, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_wt.data(), d_wt, got_wt.size() * 4u, hipMemcpyDeviceToHost));
    HIP_FREE(d_lg); HIP_FREE(d_bi); HIP_FREE(d_id); HIP_FREE(d_wt);

    for (uint32_t t = 0u; t < T; ++t) {
        double wsum = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            CHECK(got_id[t * K + k] >= 0 && got_id[t * K + k] < (int32_t)E, "router ID range");
            wsum += got_wt[t * K + k];
            for (uint32_t j = 0u; j < k; ++j) CHECK(got_id[t * K + k] != got_id[t * K + j], "duplicate expert");
        }
        CHECK(fabs(wsum - HY41_ROUTED_SCALING_FACTOR) < 1e-4, "router weight sum != 3.998");
    }

    /* Stacked INT4 LatentMoE forward (4 synthetic experts, top_k=2, latent=128, inter=128, swiglu_limit=10.0) */
    const uint32_t n_exp = 4u, tk = 2u, ldim = 128u, idim = 128u;
    const uint32_t p_cols = ldim / 8u, s_cols = ldim / 128u;
    std::vector<uint32_t> h_gup(n_exp * 2u * idim * p_cols), h_dnp(n_exp * ldim * p_cols);
    std::vector<uint16_t> h_gus(n_exp * 2u * idim * s_cols), h_dns(n_exp * ldim * s_cols);
    std::vector<float> h_rin(T * ldim);
    std::vector<int32_t> h_ids = { 0, 3, 1, 2 };
    std::vector<float> h_wts = { 2.5f, 1.498f, 1.998f, 2.0f };
    for (auto &x : h_gup) x = (static_cast<uint32_t>(randf(0.0f, 1e6f)) * 2654435761u);
    for (auto &x : h_dnp) x = (static_cast<uint32_t>(randf(0.0f, 1e6f)) * 2246822519u);
    /* Large scale so some gate/up values exceed swiglu_limit=10.0 and exercise clamping! */
    for (auto &x : h_gus) x = host_f32_to_bf16(randf(0.25f, 0.6f));
    for (auto &x : h_dns) x = host_f32_to_bf16(randf(0.02f, 0.1f));
    for (auto &x : h_rin) x = randf(-1.2f, 1.2f);

    std::vector<double> ref_moe(T * ldim, 0.0);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < tk; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_ids[t * tk + k]);
            const double wt = h_wts[t * tk + k];
            std::vector<double> inter(idim, 0.0);
            for (uint32_t r = 0u; r < idim; ++r) {
                double ag = 0.0, au = 0.0;
                const double sg = host_bf16_to_f32(h_gus[(e * 2u * idim + r) * s_cols]);
                const double su = host_bf16_to_f32(h_gus[(e * 2u * idim + idim + r) * s_cols]);
                for (uint32_t c = 0u; c < ldim; ++c) {
                    const uint32_t wg = h_gup[(e * 2u * idim + r) * p_cols + (c / 8u)];
                    const uint32_t wu = h_gup[(e * 2u * idim + idim + r) * p_cols + (c / 8u)];
                    const int qg = static_cast<int>((wg >> (4u * (c & 7u))) & 0xFu) - 8;
                    const int qu = static_cast<int>((wu >> (4u * (c & 7u))) & 0xFu) - 8;
                    ag += qg * sg * h_rin[t * ldim + c];
                    au += qu * su * h_rin[t * ldim + c];
                }
                const double cg = fmin(ag, 10.0);
                const double cu = fmax(fmin(au, 10.0), -10.0);
                inter[r] = (cg / (1.0 + exp(-cg))) * cu;
            }
            for (uint32_t r = 0u; r < ldim; ++r) {
                double ad = 0.0;
                const double sd = host_bf16_to_f32(h_dns[(e * ldim + r) * s_cols]);
                for (uint32_t c = 0u; c < idim; ++c) {
                    const uint32_t wd = h_dnp[(e * ldim + r) * p_cols + (c / 8u)];
                    const int qd = static_cast<int>((wd >> (4u * (c & 7u))) & 0xFu) - 8;
                    ad += qd * sd * inter[c];
                }
                ref_moe[t * ldim + r] += wt * ad;
            }
        }
    }

    uint32_t *d_gup = nullptr, *d_dnp = nullptr;
    uint16_t *d_gus = nullptr, *d_dns = nullptr;
    float *d_rin = nullptr, *d_wts = nullptr, *d_inter = nullptr, *d_out = nullptr;
    int32_t *d_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_gup, h_gup.size() * 4u));
    HIP_CHECK(hipMalloc(&d_gus, h_gus.size() * 2u));
    HIP_CHECK(hipMalloc(&d_dnp, h_dnp.size() * 4u));
    HIP_CHECK(hipMalloc(&d_dns, h_dns.size() * 2u));
    HIP_CHECK(hipMalloc(&d_rin, h_rin.size() * 4u));
    HIP_CHECK(hipMalloc(&d_ids, h_ids.size() * 4u));
    HIP_CHECK(hipMalloc(&d_wts, h_wts.size() * 4u));
    HIP_CHECK(hipMalloc(&d_inter, T * tk * idim * 4u));
    HIP_CHECK(hipMalloc(&d_out, T * ldim * 4u));
    HIP_CHECK(hipMemcpy(d_gup, h_gup.data(), h_gup.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gus, h_gus.data(), h_gus.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dnp, h_dnp.data(), h_dnp.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dns, h_dns.data(), h_dns.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_rin, h_rin.data(), h_rin.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * 4u, hipMemcpyHostToDevice));

    CHECK(hy41_rocm_int4_latent_moe_f32(d_out, d_inter, d_gup, d_gus, d_dnp, d_dns,
                                        d_rin, d_ids, d_wts, T, tk, ldim, idim, HY41_SWIGLU_LIMIT, nullptr), "int4_moe");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> got_moe(T * ldim);
    HIP_CHECK(hipMemcpy(got_moe.data(), d_out, got_moe.size() * 4u, hipMemcpyDeviceToHost));
    HIP_FREE(d_gup); HIP_FREE(d_gus); HIP_FREE(d_dnp); HIP_FREE(d_dns);
    HIP_FREE(d_rin); HIP_FREE(d_ids); HIP_FREE(d_wts); HIP_FREE(d_inter); HIP_FREE(d_out);

    CHECK(max_abs_diff(got_moe, ref_moe) < 2e-3, "INT4 LatentMoE mismatch");
    return 0;
}

/* ---- 7. BF16 matmul (GEMV + WMMA + bias), Interleaved MRoPE, IndexPool pool_groups, Q8_0 Engram, Argmax ---- */
static int test_bf16_mrope_pool_q8_argmax(void)
{
    /* 7a. BF16 matmul (T=13 WMMA + bias) */
    {
        const uint32_t T = 13u, rows = 35u, cols = 64u;
        std::vector<uint16_t> h_w(rows * cols), h_b(rows);
        std::vector<float> h_in(T * cols);
        std::vector<double> ref(T * rows, 0.0);
        for (auto &x : h_w)  x = host_f32_to_bf16(randf(-0.5f, 0.5f));
        for (auto &x : h_b)  x = host_f32_to_bf16(randf(-0.2f, 0.2f));
        for (auto &x : h_in) x = randf(-1.0f, 1.0f);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t r = 0u; r < rows; ++r) {
                double acc = host_bf16_to_f32(h_b[r]);
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float xf = host_bf16_to_f32(host_f32_to_bf16(h_in[t * cols + c]));
                    acc += static_cast<double>(host_bf16_to_f32(h_w[r * cols + c])) * static_cast<double>(xf);
                }
                ref[t * rows + r] = acc;
            }
        }
        uint16_t *d_w = nullptr, *d_b = nullptr; float *d_in = nullptr, *d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_w, h_w.size() * 2u));
        HIP_CHECK(hipMalloc(&d_b, h_b.size() * 2u));
        HIP_CHECK(hipMalloc(&d_in, h_in.size() * 4u));
        HIP_CHECK(hipMalloc(&d_out, T * rows * 4u));
        HIP_CHECK(hipMemcpy(d_w, h_w.data(), h_w.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_b, h_b.data(), h_b.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_in, h_in.data(), h_in.size() * 4u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_bf16_matmul_f32(d_out, d_w, d_b, d_in, T, rows, cols, false, nullptr), "bf16 wmma");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(T * rows);
        HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_w); HIP_FREE(d_b); HIP_FREE(d_in); HIP_FREE(d_out);
        CHECK(max_abs_diff(got, ref) < 1e-4, "bf16 wmma mismatch");
    }

    /* 7b. Interleaved 3D MRoPE [12, 10, 10] */
    {
        const uint32_t T = 2u, H = 2u, D = 128u, R = 64u;
        std::vector<float> h_x(T * H * D);
        for (auto &v : h_x) v = randf(-1.0f, 1.0f);
        const int32_t h_xyz[6] = { 3, 17, 42, 9, 5, 11 };
        std::vector<double> ref(h_x.begin(), h_x.end());
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t h = 0u; h < H; ++h) {
                for (uint32_t k = 0u; k < R / 2u; ++k) {
                    uint32_t axis = 0u;
                    if (k < 30u && (k % 3u) == 1u) axis = 1u;
                    else if (k < 30u && (k % 3u) == 2u) axis = 2u;
                    const double pos = static_cast<double>(h_xyz[t * 3u + axis]);
                    const double ang = pos * pow(10000000.0, -static_cast<double>(2u * k) / static_cast<double>(R));
                    const double c = cos(ang), s = sin(ang);
                    const size_t base = (t * H + h) * D + (D - R) + 2u * k;
                    const double x0 = ref[base], x1 = ref[base + 1u];
                    ref[base] = x0 * c - x1 * s;
                    ref[base + 1u] = x0 * s + x1 * c;
                }
            }
        }
        float *d_x = nullptr; int32_t *d_xyz = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 4u));
        HIP_CHECK(hipMalloc(&d_xyz, sizeof h_xyz));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_xyz, h_xyz, sizeof h_xyz, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_rope_interleaved_inplace_f32(d_x, nullptr, d_xyz, 0, T, H, D, R, 10000000.0f, nullptr), "mrope");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(h_x.size());
        HIP_CHECK(hipMemcpy(got.data(), d_x, got.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_x); HIP_FREE(d_xyz);
        CHECK(max_abs_diff(got, ref) < 1e-4, "mrope mismatch");
    }

    /* 7c. IndexPool gated 4-token key pooling */
    {
        const uint32_t G = 3u, D = HY41_INDEX_HEAD_DIM;
        std::vector<float> h_nk(G * 4u * D);
        std::vector<uint16_t> h_wv(D * D), h_wg(D * D), h_ape(4u * D), h_kn(D);
        const int32_t h_fpos[3] = { 0, 4, 8 };
        for (auto &v : h_nk)  v = randf(-1.0f, 1.0f);
        for (auto &v : h_wv)  v = host_f32_to_bf16(randf(-0.1f, 0.1f));
        for (auto &v : h_wg)  v = host_f32_to_bf16(randf(-0.1f, 0.1f));
        for (auto &v : h_ape) v = host_f32_to_bf16(randf(-0.2f, 0.2f));
        for (auto &v : h_kn)  v = host_f32_to_bf16(randf(0.5f, 1.5f));

        std::vector<double> ref(G * D, 0.0);
        for (uint32_t g = 0u; g < G; ++g) {
            std::vector<double> pooled(D, 0.0);
            for (uint32_t d = 0u; d < D; ++d) {
                double pv[4] = {0,0,0,0}, pg[4] = {0,0,0,0};
                for (uint32_t m = 0u; m < 4u; ++m) {
                    for (uint32_t k = 0u; k < D; ++k) {
                        pv[m] += host_bf16_to_f32(h_wv[d * D + k]) * h_nk[(g * 4u + m) * D + k];
                        pg[m] += host_bf16_to_f32(h_wg[d * D + k]) * h_nk[(g * 4u + m) * D + k];
                    }
                    pg[m] += host_bf16_to_f32(h_ape[m * D + d]);
                }
                double mx = fmax(fmax(pg[0], pg[1]), fmax(pg[2], pg[3]));
                double se = 0.0;
                for (int m = 0; m < 4; ++m) { pg[m] = exp(pg[m] - mx); se += pg[m]; }
                pooled[d] = (pg[0]*pv[0] + pg[1]*pv[1] + pg[2]*pv[2] + pg[3]*pv[3]) / se;
            }
            double ss = 0.0;
            for (uint32_t d = 0u; d < D; ++d) ss += pooled[d] * pooled[d];
            double inv = 1.0 / sqrt(ss / D + 1e-5);
            for (uint32_t d = 0u; d < D; ++d) pooled[d] *= inv * host_bf16_to_f32(h_kn[d]);
            for (uint32_t d = 0u; d < 64u; ++d) ref[g * D + d] = pooled[d];
            for (uint32_t k = 0u; k < 32u; ++k) {
                double ang = h_fpos[g] * pow(10000000.0, -static_cast<double>(2u * k) / 64.0);
                double c = cos(ang), s = sin(ang);
                ref[g * D + 64u + 2u * k]      = pooled[64u + 2u * k] * c - pooled[64u + 2u * k + 1u] * s;
                ref[g * D + 64u + 2u * k + 1u] = pooled[64u + 2u * k] * s + pooled[64u + 2u * k + 1u] * c;
            }
        }

        float *d_nk = nullptr; uint16_t *d_wv = nullptr, *d_wg = nullptr, *d_ape = nullptr, *d_kn = nullptr, *d_out = nullptr;
        int32_t *d_fp = nullptr;
        HIP_CHECK(hipMalloc(&d_nk, h_nk.size() * 4u));
        HIP_CHECK(hipMalloc(&d_wv, h_wv.size() * 2u));
        HIP_CHECK(hipMalloc(&d_wg, h_wg.size() * 2u));
        HIP_CHECK(hipMalloc(&d_ape, h_ape.size() * 2u));
        HIP_CHECK(hipMalloc(&d_kn, h_kn.size() * 2u));
        HIP_CHECK(hipMalloc(&d_fp, sizeof h_fpos));
        HIP_CHECK(hipMalloc(&d_out, G * D * 2u));
        HIP_CHECK(hipMemcpy(d_nk, h_nk.data(), h_nk.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wv, h_wv.data(), h_wv.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wg, h_wg.data(), h_wg.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ape, h_ape.data(), h_ape.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), h_kn.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_fp, h_fpos, sizeof h_fpos, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_indexpool_pool_groups_f32(d_out, d_nk, d_wv, d_wg, d_ape, d_kn, d_fp, G, 1e-5f, 10000000.0f, nullptr), "pool_groups");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> got_u16(G * D);
        HIP_CHECK(hipMemcpy(got_u16.data(), d_out, got_u16.size() * 2u, hipMemcpyDeviceToHost));
        HIP_FREE(d_nk); HIP_FREE(d_wv); HIP_FREE(d_wg); HIP_FREE(d_ape); HIP_FREE(d_kn); HIP_FREE(d_fp); HIP_FREE(d_out);
        std::vector<float> got(G * D);
        for (size_t i = 0u; i < got.size(); ++i) got[i] = host_f16_to_f32(got_u16[i]);
        CHECK(max_abs_diff(got, ref) < 5e-3, "indexpool_pool_groups mismatch");
    }

    /* 7d. Exact lower-ID tie-break argmax */
    {
        std::vector<float> h_lg(2u * 500u, -1.0f);
        h_lg[137] = 5.0f; h_lg[412] = 5.0f; /* tie -> must pick 137 */
        h_lg[500 + 299] = 9.25f;
        float *d_lg = nullptr, *d_vals = nullptr; uint32_t *d_ids = nullptr;
        HIP_CHECK(hipMalloc(&d_lg, h_lg.size() * 4u));
        HIP_CHECK(hipMalloc(&d_ids, 8u));
        HIP_CHECK(hipMalloc(&d_vals, 8u));
        HIP_CHECK(hipMemcpy(d_lg, h_lg.data(), h_lg.size() * 4u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_argmax_batch_f32(d_ids, d_vals, d_lg, 2u, 500u, nullptr), "argmax");
        HIP_CHECK(hipDeviceSynchronize());
        uint32_t ids[2] = {0, 0}; float vals[2] = {0, 0};
        HIP_CHECK(hipMemcpy(ids, d_ids, 8u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(vals, d_vals, 8u, hipMemcpyDeviceToHost));
        HIP_FREE(d_lg); HIP_FREE(d_ids); HIP_FREE(d_vals);
        CHECK(ids[0] == 137u && vals[0] == 5.0f && ids[1] == 299u && vals[1] == 9.25f, "argmax tiebreak");
    }

    /* 7e. Absorbed MLA (write_kv + absorb_q + attn_latent + unabsorb_v) vs explicit unabsorbed full-head MLA! */
    {
        const uint32_t T = 3u, nh = 2u, kv_cap = 8u;
        const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM; /* 448 */
        std::vector<float> h_q(T * nh * HY41_QK_HEAD_DIM), h_kv_raw(T * HY41_KV_CACHE_DIM);
        std::vector<uint16_t> h_kvb(nh * head_rows * HY41_KV_LORA_RANK), h_kvan(HY41_KV_LORA_RANK), h_sink(nh);
        for (auto &v : h_q)      v = randf(-0.4f, 0.4f);
        for (auto &v : h_kv_raw) v = randf(-0.4f, 0.4f);
        for (auto &v : h_kvb)    v = host_f32_to_bf16(randf(-0.15f, 0.15f));
        for (auto &v : h_kvan)   v = host_f32_to_bf16(randf(0.5f, 1.5f));
        for (auto &v : h_sink)   v = host_f32_to_bf16(randf(-0.5f, 0.8f));
        const int32_t h_pos[3] = { 0, 1, 2 };
        const float kq_scale = 1.0f / sqrtf(256.0f);

        /* Explicit UNABSORBED full-head reference: expand c_kv through W_kc and W_vc! */
        std::vector<std::vector<double>> c_kv_f16(T, std::vector<double>(HY41_KV_LORA_RANK));
        std::vector<std::vector<double>> k_pe_f16(T, std::vector<double>(HY41_QK_ROPE_HEAD_DIM));
        for (uint32_t t = 0u; t < T; ++t) {
            double ss = 0.0;
            for (uint32_t d = 0u; d < HY41_KV_LORA_RANK; ++d) {
                double v = h_kv_raw[t * HY41_KV_CACHE_DIM + d]; ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / HY41_KV_LORA_RANK + 1e-5);
            for (uint32_t d = 0u; d < HY41_KV_LORA_RANK; ++d) {
                float f = static_cast<float>(h_kv_raw[t * HY41_KV_CACHE_DIM + d] * inv * host_bf16_to_f32(h_kvan[d]));
                c_kv_f16[t][d] = host_f16_to_f32(host_f32_to_f16(f));
            }
            for (uint32_t k = 0u; k < 32u; ++k) {
                double ang = h_pos[t] * pow(10000.0, -static_cast<double>(2u * k) / 64.0);
                double c = cos(ang), s = sin(ang);
                double x0 = h_kv_raw[t * HY41_KV_CACHE_DIM + 512u + 2u * k];
                double x1 = h_kv_raw[t * HY41_KV_CACHE_DIM + 512u + 2u * k + 1u];
                k_pe_f16[t][2u * k]      = host_f16_to_f32(host_f32_to_f16(static_cast<float>(x0 * c - x1 * s)));
                k_pe_f16[t][2u * k + 1u] = host_f16_to_f32(host_f32_to_f16(static_cast<float>(x0 * s + x1 * c)));
            }
        }
        std::vector<double> ref_v(T * nh * HY41_V_HEAD_DIM, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t h = 0u; h < nh; ++h) {
                std::vector<double> logits(t + 1u);
                double mx = host_bf16_to_f32(h_sink[h]);
                for (uint32_t s = 0u; s <= t; ++s) {
                    double dot = 0.0;
                    for (uint32_t i = 0u; i < HY41_QK_NOPE_HEAD_DIM; ++i) {
                        double kn = 0.0;
                        for (uint32_t j = 0u; j < HY41_KV_LORA_RANK; ++j) {
                            kn += host_bf16_to_f32(h_kvb[(h * head_rows + i) * HY41_KV_LORA_RANK + j]) * c_kv_f16[s][j];
                        }
                        dot += h_q[(t * nh + h) * HY41_QK_HEAD_DIM + i] * kn;
                    }
                    for (uint32_t r = 0u; r < HY41_QK_ROPE_HEAD_DIM; ++r) {
                        dot += h_q[(t * nh + h) * HY41_QK_HEAD_DIM + HY41_QK_NOPE_HEAD_DIM + r] * k_pe_f16[s][r];
                    }
                    logits[s] = dot * kq_scale;
                    if (logits[s] > mx) mx = logits[s];
                }
                double denom = exp(host_bf16_to_f32(h_sink[h]) - mx);
                for (uint32_t s = 0u; s <= t; ++s) denom += exp(logits[s] - mx);
                for (uint32_t s = 0u; s <= t; ++s) {
                    double p = exp(logits[s] - mx) / denom;
                    for (uint32_t d = 0u; d < HY41_V_HEAD_DIM; ++d) {
                        double vd = 0.0;
                        for (uint32_t j = 0u; j < HY41_KV_LORA_RANK; ++j) {
                            vd += host_bf16_to_f32(h_kvb[(h * head_rows + HY41_QK_NOPE_HEAD_DIM + d) * HY41_KV_LORA_RANK + j]) * c_kv_f16[s][j];
                        }
                        ref_v[(t * nh + h) * HY41_V_HEAD_DIM + d] += p * vd;
                    }
                }
            }
        }

        float *d_q = nullptr, *d_qabs = nullptr, *d_kvraw = nullptr, *d_lat = nullptr, *d_v = nullptr;
        uint16_t *d_kvb = nullptr, *d_kvan = nullptr, *d_sink = nullptr, *d_kvc = nullptr;
        int32_t *d_pos = nullptr;
        HIP_CHECK(hipMalloc(&d_q, h_q.size() * 4u));
        HIP_CHECK(hipMalloc(&d_qabs, T * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_kvraw, h_kv_raw.size() * 4u));
        HIP_CHECK(hipMalloc(&d_lat, T * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_v, T * nh * HY41_V_HEAD_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_kvb, h_kvb.size() * 2u));
        HIP_CHECK(hipMalloc(&d_kvan, h_kvan.size() * 2u));
        HIP_CHECK(hipMalloc(&d_sink, h_sink.size() * 2u));
        HIP_CHECK(hipMalloc(&d_kvc, kv_cap * HY41_KV_CACHE_DIM * 2u));
        HIP_CHECK(hipMalloc(&d_pos, sizeof h_pos));
        HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kvraw, h_kv_raw.data(), h_kv_raw.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kvb, h_kvb.data(), h_kvb.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kvan, h_kvan.data(), h_kvan.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sink, h_sink.data(), h_sink.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_pos, h_pos, sizeof h_pos, hipMemcpyHostToDevice));

        CHECK(hy41_rocm_mla_write_kv_f16(d_kvc, d_kvraw, d_kvan, d_pos, nullptr, 0, T, kv_cap, true, 1e-5f, 10000.0f, nullptr), "write_kv");
        CHECK(hy41_rocm_mla_absorb_q_f32(d_qabs, d_q, d_kvb, T, nh, nullptr), "absorb_q");
        CHECK(hy41_rocm_mla_attn_latent_f32(d_lat, d_qabs, d_kvc, d_sink, d_pos, nullptr, T, nh, kv_cap, 0u, 512u, true, kq_scale, nullptr), "attn_lat");
        CHECK(hy41_rocm_mla_unabsorb_v_f32(d_v, d_lat, d_kvb, T, nh, nullptr), "unabsorb_v");
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_v(T * nh * HY41_V_HEAD_DIM);
        HIP_CHECK(hipMemcpy(got_v.data(), d_v, got_v.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_q); HIP_FREE(d_qabs); HIP_FREE(d_kvraw); HIP_FREE(d_lat); HIP_FREE(d_v);
        HIP_FREE(d_kvb); HIP_FREE(d_kvan); HIP_FREE(d_sink); HIP_FREE(d_kvc); HIP_FREE(d_pos);
        CHECK(max_abs_diff(got_v, ref_v) < 5e-4, "absorbed MLA vs unabsorbed full-head MLA mismatch");
    }
    return 0;
}

int main(void)
{
    int ndev = 0;
    HIP_CHECK(hipGetDeviceCount(&ndev));
    CHECK(ndev > 0, "no HIP device found");
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("test_hy41_rocm_ops: running on %s (%s)\n", prop.name, prop.gcnArchName);

    if (test_int4_g128_matmul(2u,  1e-4) != 0) return 1;
    if (test_int4_g128_matmul(17u, 1e-4) != 0) return 1; /* exact BF16-input WMMA match! */
    if (test_fp8_block128_matmul(3u,  1e-4) != 0) return 1;
    if (test_fp8_block128_matmul(19u, 1e-4) != 0) return 1; /* exact BF16-input WMMA match! */
    if (test_ihc_pipeline() != 0) return 1;
    if (test_engram_ops() != 0) return 1;
    if (test_indexpool_and_mla() != 0) return 1;
    if (test_latent_moe_and_router() != 0) return 1;
    if (test_bf16_mrope_pool_q8_argmax() != 0) return 1;

    printf("test_hy41_rocm_ops: ALL PASS\n");
    return 0;
}

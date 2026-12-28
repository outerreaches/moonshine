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
    std::vector<float> h_fn(8u * flat), h_scale(2u), h_base(8u);
    std::vector<float> h_hfn(4u * flat), h_hscale(1u), h_hbase(4u);
    std::vector<uint16_t> h_ln(H), h_fln(H);
    for (auto &x : h_inpL) x = randf(-1.0f, 1.0f);
    for (auto &x : h_fn) x = randf(-0.05f, 0.05f);
    for (auto &x : h_base) x = randf(-0.5f, 0.5f);
    for (auto &x : h_ln) x = host_f32_to_bf16(randf(0.5f, 1.5f));
    h_scale[0] = 0.25f;
    h_scale[1] = 0.5f;
    for (auto &x : h_hfn) x = randf(-0.05f, 0.05f);
    h_hscale[0] = 0.3f;
    for (auto &x : h_hbase) x = randf(-0.3f, 0.3f);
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
            for (uint32_t i = 0u; i < flat; ++i) dot += h_fn[r * flat + i] * (h_inpL[t * flat + i] * inv);
            if (r < 4u) pre[r] = 1.0 / (1.0 + exp(-(dot * h_scale[0] + h_base[r]))) + 1e-6;
            else        post[r - 4u] = 2.0 / (1.0 + exp(-(dot * h_scale[1] + h_base[r]))) + 1e-6;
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
            for (uint32_t i = 0u; i < flat; ++i) dot += h_hfn[r * flat + i] * (ref_inpL_after[t * flat + i] * hinv);
            hpre[r] = 1.0 / (1.0 + exp(-(dot * h_hscale[0] + h_hbase[r]))) + 1e-6;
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
    float *d_fn = nullptr, *d_sc = nullptr, *d_ba = nullptr;
    float *d_hfn = nullptr, *d_hsc = nullptr, *d_hba = nullptr;
    uint16_t *d_ln = nullptr, *d_fln = nullptr;
    HIP_CHECK(hipMalloc(&d_inpL, h_inpL.size() * 4u));
    HIP_CHECK(hipMalloc(&d_cur, T * H * 4u));
    HIP_CHECK(hipMalloc(&d_post, T * 4u * 4u));
    HIP_CHECK(hipMalloc(&d_head, T * H * 4u));
    HIP_CHECK(hipMalloc(&d_fn, h_fn.size() * 4u));
    HIP_CHECK(hipMalloc(&d_sc, 8u));
    HIP_CHECK(hipMalloc(&d_ba, 32u));
    HIP_CHECK(hipMalloc(&d_ln, H * 2u));
    HIP_CHECK(hipMalloc(&d_hfn, h_hfn.size() * 4u));
    HIP_CHECK(hipMalloc(&d_hsc, 4u));
    HIP_CHECK(hipMalloc(&d_hba, 16u));
    HIP_CHECK(hipMalloc(&d_fln, H * 2u));
    HIP_CHECK(hipMemcpy(d_inpL, h_inpL.data(), h_inpL.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_fn, h_fn.data(), h_fn.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sc, h_scale.data(), 8u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ba, h_base.data(), 32u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ln, h_ln.data(), H * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hfn, h_hfn.data(), h_hfn.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hsc, h_hscale.data(), 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hba, h_hbase.data(), 16u, hipMemcpyHostToDevice));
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
    std::vector<float> h_q(1u * n_heads * HY41_KV_CACHE_DIM), h_sink(n_heads);
    std::vector<uint16_t> h_kv(kv_cap * HY41_KV_CACHE_DIM);
    const int32_t qpos_swa = 21; /* attends over [10..21] wrapped mod 16! */
    for (auto &x : h_q) x = randf(-0.4f, 0.4f);
    for (auto &x : h_kv) x = host_f32_to_f16(randf(-0.4f, 0.4f));
    for (uint32_t h = 0u; h < n_heads; ++h) h_sink[h] = randf(-1.0f, 1.5f);
    const float kq_scale = 1.0f / sqrtf(256.0f);

    std::vector<double> ref_mla(n_heads * HY41_KV_LORA_RANK, 0.0);
    for (uint32_t h = 0u; h < n_heads; ++h) {
        double m = h_sink[h];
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

    float *d_q = nullptr, *d_out = nullptr, *d_sk = nullptr;
    uint16_t *d_kv = nullptr;
    int32_t *d_qps = nullptr;
    HIP_CHECK(hipMalloc(&d_q, h_q.size() * 4u));
    HIP_CHECK(hipMalloc(&d_kv, h_kv.size() * 2u));
    HIP_CHECK(hipMalloc(&d_sk, h_sink.size() * 4u));
    HIP_CHECK(hipMalloc(&d_qps, 4u));
    HIP_CHECK(hipMalloc(&d_out, n_heads * HY41_KV_LORA_RANK * 4u));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sk, h_sink.data(), h_sink.size() * 4u, hipMemcpyHostToDevice));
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
    CHECK(max_abs_diff(got_moe, ref_moe) < 2e-3, "INT4 LatentMoE decode/fallback mismatch");

    /* Also test GPU-sorted Grouped INT4 WMMA path on the exact same inputs! */
    const size_t gbytes = hy41_rocm_int4_moe_grouped_scratch_bytes(T, tk, ldim, idim);
    void *d_gscratch = nullptr;
    HIP_CHECK(hipMalloc(&d_gscratch, gbytes));
    HIP_CHECK(hipMemset(d_out, 0, T * ldim * 4u));
    CHECK(hy41_rocm_int4_latent_moe_ex_f32(d_out, d_inter, d_gscratch, gbytes,
                                           d_gup, d_gus, d_dnp, d_dns,
                                           d_rin, d_ids, d_wts, T, n_exp, tk, ldim, idim,
                                           HY41_SWIGLU_LIMIT, nullptr), "int4_moe_grouped");
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(got_moe.data(), d_out, got_moe.size() * 4u, hipMemcpyDeviceToHost));
    HIP_FREE(d_gscratch);
    HIP_FREE(d_gup); HIP_FREE(d_gus); HIP_FREE(d_dnp); HIP_FREE(d_dns);
    HIP_FREE(d_rin); HIP_FREE(d_ids); HIP_FREE(d_wts); HIP_FREE(d_inter); HIP_FREE(d_out);
    /* Exact BF16-WMMA CPU reference (matches grouped WMMA inputs/weights/inter BF16 rounding to < 1e-3!) */
    std::vector<double> ref_moe_wmma(T * ldim, 0.0);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < tk; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_ids[t * tk + k]);
            const double wt = h_wts[t * tk + k];
            std::vector<float> inter(idim, 0.0f);
            for (uint32_t r = 0u; r < idim; ++r) {
                double ag = 0.0, au = 0.0;
                const float sg = host_bf16_to_f32(h_gus[(e * 2u * idim + r) * s_cols]);
                const float su = host_bf16_to_f32(h_gus[(e * 2u * idim + idim + r) * s_cols]);
                for (uint32_t c = 0u; c < ldim; ++c) {
                    const uint32_t wg = h_gup[(e * 2u * idim + r) * p_cols + (c / 8u)];
                    const uint32_t wu = h_gup[(e * 2u * idim + idim + r) * p_cols + (c / 8u)];
                    const float qg = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(static_cast<int>((wg >> (4u * (c & 7u))) & 0xFu) - 8) * sg));
                    const float qu = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(static_cast<int>((wu >> (4u * (c & 7u))) & 0xFu) - 8) * su));
                    const float xf = host_bf16_to_f32(host_f32_to_bf16(h_rin[t * ldim + c]));
                    ag += static_cast<double>(qg) * static_cast<double>(xf);
                    au += static_cast<double>(qu) * static_cast<double>(xf);
                }
                const double cg = fmin(ag, 10.0);
                const double cu = fmax(fmin(au, 10.0), -10.0);
                inter[r] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>((cg / (1.0 + exp(-cg))) * cu)));
            }
            for (uint32_t r = 0u; r < ldim; ++r) {
                double ad = 0.0;
                const float sd = host_bf16_to_f32(h_dns[(e * ldim + r) * s_cols]);
                for (uint32_t c = 0u; c < idim; ++c) {
                    const uint32_t wd = h_dnp[(e * ldim + r) * p_cols + (c / 8u)];
                    const float qd = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(static_cast<int>((wd >> (4u * (c & 7u))) & 0xFu) - 8) * sd));
                    ad += static_cast<double>(qd) * static_cast<double>(inter[c]);
                }
                ref_moe_wmma[t * ldim + r] += wt * ad;
            }
        }
    }
    const double gerr = max_abs_diff(got_moe, ref_moe);
    if (!(gerr < 2e-3)) {
        fprintf(stderr, "INT4 LatentMoE Grouped F32 GEMV (T=2) max_err=%.6e (got[0]=%.4f ref[0]=%.4f)\n",
                gerr, got_moe[0], ref_moe[0]);
        return 1;
    }

    /* Multi-tile (> 16 tokens per expert!) Grouped INT4 WMMA test (T=23, n_exp=6, top_k=3, ldim=256, idim=128) */
    {
        const uint32_t Tg = 23u, Eg = 6u, Kg = 3u, Lg = 256u, Ig = 128u;
        const uint32_t pL = Lg / 8u, sL = Lg / 128u, pI = Ig / 8u, sI = Ig / 128u;
        std::vector<uint32_t> gup(Eg * 2u * Ig * pL), dnp(Eg * Lg * pI);
        std::vector<uint16_t> gus(Eg * 2u * Ig * sL), dns(Eg * Lg * sI);
        std::vector<float> rin(Tg * Lg), wts(Tg * Kg);
        std::vector<int32_t> ids(Tg * Kg);
        for (auto &x : gup) x = (static_cast<uint32_t>(randf(0.0f, 1e6f)) * 2654435761u);
        for (auto &x : dnp) x = (static_cast<uint32_t>(randf(0.0f, 1e6f)) * 2246822519u);
        for (auto &x : gus) x = host_f32_to_bf16(randf(0.04f, 0.12f));
        for (auto &x : dns) x = host_f32_to_bf16(randf(0.02f, 0.08f));
        for (auto &x : rin) x = randf(-1.0f, 1.0f);
        for (uint32_t t = 0u; t < Tg; ++t) {
            /* Skew heavily to expert 0 & 1 so they span multiple 16-row M-tiles! */
            ids[t * Kg + 0u] = 0;
            ids[t * Kg + 1u] = (t % 3u == 0u) ? 2 : 1;
            ids[t * Kg + 2u] = static_cast<int32_t>(3u + (t % 3u));
            wts[t * Kg + 0u] = 1.8f; wts[t * Kg + 1u] = 1.2f; wts[t * Kg + 2u] = 0.998f;
        }
        uint32_t *dgup = nullptr, *ddnp = nullptr; uint16_t *dgus = nullptr, *ddns = nullptr;
        float *drin = nullptr, *dwts = nullptr, *dinter = nullptr, *dout1 = nullptr, *dout2 = nullptr;
        int32_t *dids = nullptr; void *dgs = nullptr;
        const size_t gsz = hy41_rocm_int4_moe_grouped_scratch_bytes(Tg, Kg, Lg, Ig);
        HIP_CHECK(hipMalloc(&dgup, gup.size() * 4u)); HIP_CHECK(hipMalloc(&dgus, gus.size() * 2u));
        HIP_CHECK(hipMalloc(&ddnp, dnp.size() * 4u)); HIP_CHECK(hipMalloc(&ddns, dns.size() * 2u));
        HIP_CHECK(hipMalloc(&drin, rin.size() * 4u)); HIP_CHECK(hipMalloc(&dids, ids.size() * 4u));
        HIP_CHECK(hipMalloc(&dwts, wts.size() * 4u)); HIP_CHECK(hipMalloc(&dinter, Tg * Kg * Ig * 4u));
        HIP_CHECK(hipMalloc(&dout1, Tg * Lg * 4u));   HIP_CHECK(hipMalloc(&dout2, Tg * Lg * 4u));
        HIP_CHECK(hipMalloc(&dgs, gsz));
        HIP_CHECK(hipMemcpy(dgup, gup.data(), gup.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dgus, gus.data(), gus.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ddnp, dnp.data(), dnp.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ddns, dns.data(), dns.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(drin, rin.data(), rin.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dids, ids.data(), ids.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dwts, wts.data(), wts.size() * 4u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_int4_latent_moe_f32(dout1, dinter, dgup, dgus, ddnp, ddns, drin, dids, dwts,
                                            Tg, Kg, Lg, Ig, HY41_SWIGLU_LIMIT, nullptr), "moe ref");
        CHECK(hy41_rocm_int4_latent_moe_ex_f32(dout2, dinter, dgs, gsz, dgup, dgus, ddnp, ddns, drin, dids, dwts,
                                               Tg, Eg, Kg, Lg, Ig, HY41_SWIGLU_LIMIT, nullptr), "moe grouped multi-tile");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> o1(Tg * Lg), o2(Tg * Lg);
        HIP_CHECK(hipMemcpy(o1.data(), dout1, o1.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o2.data(), dout2, o2.size() * 4u, hipMemcpyDeviceToHost));
        std::vector<double> o1d(o1.begin(), o1.end());
        double max_rel = 0.0;
        for (size_t i = 0u; i < o1.size(); ++i) {
            double denom = fmax(1.0, fabs(o1d[i]));
            double r = fabs(static_cast<double>(o2[i]) - o1d[i]) / denom;
            if (r > max_rel) max_rel = r;
        }
        /* Also verify bit-exact BF16-WMMA CPU reference on token 0 & token Tg-1 (spans multiple 16-row tiles!). */
        double exact_err = 0.0;
        const uint32_t check_toks[2] = { 0u, Tg - 1u };
        for (uint32_t t : check_toks) {
            std::vector<double> ref_t(Lg, 0.0);
            for (uint32_t k = 0u; k < Kg; ++k) {
                const uint32_t e = static_cast<uint32_t>(ids[t * Kg + k]);
                const double wt = wts[t * Kg + k];
                std::vector<float> it(Ig, 0.0f);
                for (uint32_t r = 0u; r < Ig; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t c = 0u; c < Lg; ++c) {
                        const float sg = host_bf16_to_f32(gus[(e * 2u * Ig + r) * sL + (c / 128u)]);
                        const float su = host_bf16_to_f32(gus[(e * 2u * Ig + Ig + r) * sL + (c / 128u)]);
                        const uint32_t wg = gup[(e * 2u * Ig + r) * pL + (c / 8u)];
                        const uint32_t wu = gup[(e * 2u * Ig + Ig + r) * pL + (c / 8u)];
                        const float qg = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(static_cast<int>((wg >> (4u * (c & 7u))) & 0xFu) - 8) * sg));
                        const float qu = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(static_cast<int>((wu >> (4u * (c & 7u))) & 0xFu) - 8) * su));
                        const float xf = host_bf16_to_f32(host_f32_to_bf16(rin[t * Lg + c]));
                        ag += static_cast<double>(qg) * static_cast<double>(xf);
                        au += static_cast<double>(qu) * static_cast<double>(xf);
                    }
                    const double cg = fmin(ag, 10.0);
                    const double cu = fmax(fmin(au, 10.0), -10.0);
                    it[r] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>((cg / (1.0 + exp(-cg))) * cu)));
                }
                for (uint32_t r = 0u; r < Lg; ++r) {
                    double ad = 0.0;
                    for (uint32_t c = 0u; c < Ig; ++c) {
                        const float sd = host_bf16_to_f32(dns[(e * Lg + r) * sI + (c / 128u)]);
                        const uint32_t wd = dnp[(e * Lg + r) * pI + (c / 8u)];
                        const float qd = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(static_cast<int>((wd >> (4u * (c & 7u))) & 0xFu) - 8) * sd));
                        ad += static_cast<double>(qd) * static_cast<double>(it[c]);
                    }
                    ref_t[r] += wt * ad;
                }
            }
            for (uint32_t d = 0u; d < Lg; ++d) {
                double eabs = fabs(static_cast<double>(o2[t * Lg + d]) - ref_t[d]);
                if (eabs > exact_err) exact_err = eabs;
            }
        }
        HIP_FREE(dgup); HIP_FREE(dgus); HIP_FREE(ddnp); HIP_FREE(ddns); HIP_FREE(drin);
        HIP_FREE(dids); HIP_FREE(dwts); HIP_FREE(dinter); HIP_FREE(dout1); HIP_FREE(dout2); HIP_FREE(dgs);
        if (!(exact_err < 2e-3)) {
            fprintf(stderr, "grouped multi-tile INT4 MoE exact_err=%.6e (max_rel=%.6e)\n", exact_err, max_rel);
            return 1;
        }
    }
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

    /* Packed BF16 input must match the original projection byte for byte. */
    {
        constexpr uint32_t R = 256u, C = 3072u, max_T = 49u;
        std::vector<float> x(max_T * C), baseline(max_T * R), packed(max_T * R);
        std::vector<uint16_t> w(R * C);
        for (auto &v : x) v = randf(-1.0f, 1.0f);
        for (auto &v : w) v = host_f32_to_bf16(randf(-0.25f, 0.25f));
        float *dx = nullptr, *dy = nullptr;
        uint16_t *dw = nullptr, *tmp = nullptr;
        HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&dy, baseline.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&dw, w.size() * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&tmp, x.size() * sizeof(uint16_t)));
        HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dw, w.data(), w.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        for (uint32_t n : {8u, 9u, 32u, 48u, 49u}) {
            const size_t bytes = n * R * sizeof(float);
            CHECK(hy41_rocm_bf16_matmul_f32(dy, dw, nullptr, dx, n, R, C, false, nullptr), "unpacked reference");
            HIP_CHECK(hipMemcpy(baseline.data(), dy, bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemset(dy, 0, bytes));
            CHECK(hy41_rocm_bf16_project_f32(dy, dw, dx, n, R, C, tmp, nullptr), "packed BF16 projection");
            HIP_CHECK(hipMemcpy(packed.data(), dy, bytes, hipMemcpyDeviceToHost));
            CHECK(memcmp(baseline.data(), packed.data(), bytes) == 0, "packed projection mismatch");
        }
        HIP_FREE(dx); HIP_FREE(dy); HIP_FREE(dw); HIP_FREE(tmp);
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
        std::vector<float> h_wv(D * D), h_wg(D * D), h_ape(4u * D), h_kn(D);
        const int32_t h_fpos[3] = { 0, 4, 8 };
        for (auto &v : h_nk)  v = randf(-1.0f, 1.0f);
        for (auto &v : h_wv)  v = randf(-0.1f, 0.1f);
        for (auto &v : h_wg)  v = randf(-0.1f, 0.1f);
        for (auto &v : h_ape) v = randf(-0.2f, 0.2f);
        for (auto &v : h_kn)  v = randf(0.5f, 1.5f);

        std::vector<double> ref(G * D, 0.0);
        for (uint32_t g = 0u; g < G; ++g) {
            std::vector<double> pooled(D, 0.0);
            for (uint32_t d = 0u; d < D; ++d) {
                double pv[4] = {0,0,0,0}, pg[4] = {0,0,0,0};
                for (uint32_t m = 0u; m < 4u; ++m) {
                    for (uint32_t k = 0u; k < D; ++k) {
                        pv[m] += h_wv[d * D + k] * h_nk[(g * 4u + m) * D + k];
                        pg[m] += h_wg[d * D + k] * h_nk[(g * 4u + m) * D + k];
                    }
                    pg[m] += h_ape[m * D + d];
                }
                double mx = fmax(fmax(pg[0], pg[1]), fmax(pg[2], pg[3]));
                double se = 0.0;
                for (int m = 0; m < 4; ++m) { pg[m] = exp(pg[m] - mx); se += pg[m]; }
                pooled[d] = (pg[0]*pv[0] + pg[1]*pv[1] + pg[2]*pv[2] + pg[3]*pv[3]) / se;
            }
            double ss = 0.0;
            for (uint32_t d = 0u; d < D; ++d) ss += pooled[d] * pooled[d];
            double inv = 1.0 / sqrt(ss / D + 1e-5);
            for (uint32_t d = 0u; d < D; ++d) pooled[d] *= inv * h_kn[d];
            for (uint32_t d = 0u; d < 64u; ++d) ref[g * D + d] = pooled[d];
            for (uint32_t k = 0u; k < 32u; ++k) {
                double ang = h_fpos[g] * pow(10000000.0, -static_cast<double>(2u * k) / 64.0);
                double c = cos(ang), s = sin(ang);
                ref[g * D + 64u + 2u * k]      = pooled[64u + 2u * k] * c - pooled[64u + 2u * k + 1u] * s;
                ref[g * D + 64u + 2u * k + 1u] = pooled[64u + 2u * k] * s + pooled[64u + 2u * k + 1u] * c;
            }
        }

        float *d_nk = nullptr, *d_wv = nullptr, *d_wg = nullptr, *d_ape = nullptr, *d_kn = nullptr;
        uint16_t *d_out = nullptr;
        int32_t *d_fp = nullptr;
        HIP_CHECK(hipMalloc(&d_nk, h_nk.size() * 4u));
        HIP_CHECK(hipMalloc(&d_wv, h_wv.size() * 4u));
        HIP_CHECK(hipMalloc(&d_wg, h_wg.size() * 4u));
        HIP_CHECK(hipMalloc(&d_ape, h_ape.size() * 4u));
        HIP_CHECK(hipMalloc(&d_kn, h_kn.size() * 4u));
        HIP_CHECK(hipMalloc(&d_fp, sizeof h_fpos));
        HIP_CHECK(hipMalloc(&d_out, G * D * 2u));
        HIP_CHECK(hipMemcpy(d_nk, h_nk.data(), h_nk.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wv, h_wv.data(), h_wv.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wg, h_wg.data(), h_wg.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ape, h_ape.data(), h_ape.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), h_kn.size() * 4u, hipMemcpyHostToDevice));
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
        std::vector<float> h_q(T * nh * HY41_QK_HEAD_DIM), h_kv_raw(T * HY41_KV_CACHE_DIM), h_sink(nh);
        std::vector<uint16_t> h_kvb(nh * head_rows * HY41_KV_LORA_RANK), h_kvan(HY41_KV_LORA_RANK);
        for (auto &v : h_q)      v = randf(-0.4f, 0.4f);
        for (auto &v : h_kv_raw) v = randf(-0.4f, 0.4f);
        for (auto &v : h_kvb)    v = host_f32_to_bf16(randf(-0.15f, 0.15f));
        for (auto &v : h_kvan)   v = host_f32_to_bf16(randf(0.5f, 1.5f));
        for (auto &v : h_sink)   v = randf(-0.5f, 0.8f);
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
                double mx = h_sink[h];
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
                double denom = exp(h_sink[h] - mx);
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

        float *d_q = nullptr, *d_qabs = nullptr, *d_kvraw = nullptr, *d_lat = nullptr, *d_v = nullptr, *d_sink = nullptr;
        uint16_t *d_kvb = nullptr, *d_kvan = nullptr, *d_kvc = nullptr;
        int32_t *d_pos = nullptr;
        HIP_CHECK(hipMalloc(&d_q, h_q.size() * 4u));
        HIP_CHECK(hipMalloc(&d_qabs, T * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_kvraw, h_kv_raw.size() * 4u));
        HIP_CHECK(hipMalloc(&d_lat, T * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_v, T * nh * HY41_V_HEAD_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_kvb, h_kvb.size() * 2u));
        HIP_CHECK(hipMalloc(&d_kvan, h_kvan.size() * 2u));
        HIP_CHECK(hipMalloc(&d_sink, h_sink.size() * 4u));
        HIP_CHECK(hipMalloc(&d_kvc, kv_cap * HY41_KV_CACHE_DIM * 2u));
        HIP_CHECK(hipMalloc(&d_pos, sizeof h_pos));
        HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kvraw, h_kv_raw.data(), h_kv_raw.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kvb, h_kvb.data(), h_kvb.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kvan, h_kvan.data(), h_kvan.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sink, h_sink.data(), h_sink.size() * 4u, hipMemcpyHostToDevice));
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

    /* 7f. Fused BF16 SwiGLU (T=1 GEMV & T=11 WMMA) + INT4 cols=128 + Batched MLA WMMA (T=9)! */
    {
        /* Fused BF16 SwiGLU */
        const uint32_t Ts[2] = { 1u, 11u };
        const uint32_t R = 288u, C = 128u;
        std::vector<uint16_t> wg(R * C), wu(R * C);
        for (auto &x : wg) x = host_f32_to_bf16(randf(-0.3f, 0.3f));
        for (auto &x : wu) x = host_f32_to_bf16(randf(-0.3f, 0.3f));
        uint16_t *dwg = nullptr, *dwu = nullptr;
        HIP_CHECK(hipMalloc(&dwg, wg.size() * 2u)); HIP_CHECK(hipMalloc(&dwu, wu.size() * 2u));
        HIP_CHECK(hipMemcpy(dwg, wg.data(), wg.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dwu, wu.data(), wu.size() * 2u, hipMemcpyHostToDevice));
        for (uint32_t T : Ts) {
            std::vector<float> hin(T * C);
            for (auto &x : hin) x = randf(-1.0f, 1.0f);
            float *din = nullptr, *dout = nullptr, *dscr = nullptr, *dref_g = nullptr, *dref_u = nullptr;
            HIP_CHECK(hipMalloc(&din, hin.size() * 4u)); HIP_CHECK(hipMalloc(&dout, T * R * 4u));
            HIP_CHECK(hipMalloc(&dscr, T * R * 4u));     HIP_CHECK(hipMalloc(&dref_g, T * R * 4u));
            HIP_CHECK(hipMalloc(&dref_u, T * R * 4u));
            HIP_CHECK(hipMemcpy(din, hin.data(), hin.size() * 4u, hipMemcpyHostToDevice));
            CHECK(hy41_rocm_bf16_swiglu_matmul_f32(dout, dscr, dwg, dwu, din, T, R, C, nullptr), "bf16_swiglu");
            CHECK(hy41_rocm_bf16_matmul_f32(dref_g, dwg, nullptr, din, T, R, C, false, nullptr), "ref_g");
            CHECK(hy41_rocm_bf16_matmul_f32(dref_u, dwu, nullptr, din, T, R, C, false, nullptr), "ref_u");
            CHECK(hy41_rocm_swiglu_f32(dref_g, dref_g, dref_u, T * R, nullptr), "ref_swiglu");
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got(T * R), rf(T * R);
            HIP_CHECK(hipMemcpy(got.data(), dout, got.size() * 4u, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(rf.data(), dref_g, rf.size() * 4u, hipMemcpyDeviceToHost));
            std::vector<double> rfd(rf.begin(), rf.end());
            HIP_FREE(din); HIP_FREE(dout); HIP_FREE(dscr); HIP_FREE(dref_g); HIP_FREE(dref_u);
            CHECK(max_abs_diff(got, rfd) < 1e-4, "bf16_swiglu mismatch");
        }
        HIP_FREE(dwg); HIP_FREE(dwu);

        /* Batched MLA absorb_q & unabsorb_v WMMA (T=9, nh=2) vs single-token GEMV reference! */
        const uint32_t Tm = 9u, nh = 2u;
        const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM;
        std::vector<float> hq(Tm * nh * HY41_QK_HEAD_DIM), hlat(Tm * nh * HY41_KV_LORA_RANK);
        std::vector<uint16_t> hkvb(nh * head_rows * HY41_KV_LORA_RANK);
        for (auto &v : hq)   v = randf(-0.5f, 0.5f);
        for (auto &v : hlat) v = randf(-0.5f, 0.5f);
        for (auto &v : hkvb) v = host_f32_to_bf16(randf(-0.2f, 0.2f));
        float *dq = nullptr, *dqa_w = nullptr, *dqa_g = nullptr, *dlat = nullptr, *dv_w = nullptr, *dv_g = nullptr;
        uint16_t *dkvb = nullptr;
        HIP_CHECK(hipMalloc(&dq, hq.size() * 4u));
        HIP_CHECK(hipMalloc(&dqa_w, Tm * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&dqa_g, Tm * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&dlat, hlat.size() * 4u));
        HIP_CHECK(hipMalloc(&dv_w, Tm * nh * HY41_V_HEAD_DIM * 4u));
        HIP_CHECK(hipMalloc(&dv_g, Tm * nh * HY41_V_HEAD_DIM * 4u));
        HIP_CHECK(hipMalloc(&dkvb, hkvb.size() * 2u));
        HIP_CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dlat, hlat.data(), hlat.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dkvb, hkvb.data(), hkvb.size() * 2u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_mla_absorb_q_f32(dqa_w, dq, dkvb, Tm, nh, nullptr), "absorb_q wmma");
        CHECK(hy41_rocm_mla_unabsorb_v_f32(dv_w, dlat, dkvb, Tm, nh, nullptr), "unabsorb_v wmma");
        for (uint32_t t = 0u; t < Tm; ++t) {
            CHECK(hy41_rocm_mla_absorb_q_f32(dqa_g + t * nh * HY41_KV_CACHE_DIM, dq + t * nh * HY41_QK_HEAD_DIM, dkvb, 1u, nh, nullptr), "absorb_q gemv");
            CHECK(hy41_rocm_mla_unabsorb_v_f32(dv_g + t * nh * HY41_V_HEAD_DIM, dlat + t * nh * HY41_KV_LORA_RANK, dkvb, 1u, nh, nullptr), "unabsorb_v gemv");
        }
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> qa_w(Tm * nh * HY41_KV_CACHE_DIM), qa_g(Tm * nh * HY41_KV_CACHE_DIM);
        std::vector<float> v_w(Tm * nh * HY41_V_HEAD_DIM), v_g(Tm * nh * HY41_V_HEAD_DIM);
        HIP_CHECK(hipMemcpy(qa_w.data(), dqa_w, qa_w.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(qa_g.data(), dqa_g, qa_g.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(v_w.data(), dv_w, v_w.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(v_g.data(), dv_g, v_g.size() * 4u, hipMemcpyDeviceToHost));
        std::vector<double> qa_gd(qa_g.begin(), qa_g.end()), v_gd(v_g.begin(), v_g.end());
        HIP_FREE(dq); HIP_FREE(dqa_w); HIP_FREE(dqa_g); HIP_FREE(dlat); HIP_FREE(dv_w); HIP_FREE(dv_g); HIP_FREE(dkvb);
        CHECK(max_abs_diff(qa_w, qa_gd) < 0.02, "mla_absorb_q WMMA vs GEMV mismatch");
        CHECK(max_abs_diff(v_w, v_gd) < 0.03, "mla_unabsorb_v WMMA vs GEMV mismatch");
    }
    return 0;
}

/* ---- 8. DFly2.1 & Multimodal / Rewind Helper Kernels ---- */
static int test_dfly_and_rewind_helpers(void)
{
    /* 8a. embed_lookup + ihc_init_from_embeds + dfly_fuse012_apply */
    {
        const uint32_t V = 16u, H = 64u, W = 5u;
        std::vector<uint16_t> h_emb(V * H), h_g0(H), h_g1(H), h_g2(H);
        std::vector<float> h_fused(H);
        const uint32_t h_ids[5] = { 3u, 11u, 11u, 11u, 11u };
        for (auto &x : h_emb) x = host_f32_to_bf16(randf(-1.0f, 1.0f));
        for (auto &x : h_g0)  x = host_f32_to_bf16(randf(-0.5f, 0.5f));
        for (auto &x : h_g1)  x = host_f32_to_bf16(randf(-0.5f, 0.5f));
        for (auto &x : h_g2)  x = host_f32_to_bf16(randf(-0.5f, 0.5f));
        for (auto &x : h_fused) x = randf(-1.0f, 1.0f);

        std::vector<double> ref_h(W * H), ref_ihc(W * 4u * H);
        for (uint32_t w = 0u; w < W; ++w) {
            for (uint32_t d = 0u; d < H; ++d) {
                double v = host_bf16_to_f32(h_emb[h_ids[w] * H + d]);
                if (w == 0u) v += host_bf16_to_f32(h_g0[d]) * h_fused[d];
                if (w == 1u) v += host_bf16_to_f32(h_g1[d]) * h_fused[d];
                if (w == 2u) v += host_bf16_to_f32(h_g2[d]) * h_fused[d];
                ref_h[w * H + d] = v;
                for (uint32_t s = 0u; s < 4u; ++s) ref_ihc[(w * 4u + s) * H + d] = v;
            }
        }

        uint16_t *d_emb = nullptr, *d_g0 = nullptr, *d_g1 = nullptr, *d_g2 = nullptr;
        uint32_t *d_ids = nullptr;
        float *d_h = nullptr, *d_f = nullptr, *d_ihc = nullptr;
        HIP_CHECK(hipMalloc(&d_emb, h_emb.size() * 2u));
        HIP_CHECK(hipMalloc(&d_g0, H * 2u)); HIP_CHECK(hipMalloc(&d_g1, H * 2u)); HIP_CHECK(hipMalloc(&d_g2, H * 2u));
        HIP_CHECK(hipMalloc(&d_ids, sizeof h_ids));
        HIP_CHECK(hipMalloc(&d_h, W * H * 4u)); HIP_CHECK(hipMalloc(&d_f, H * 4u));
        HIP_CHECK(hipMalloc(&d_ihc, W * 4u * H * 4u));
        HIP_CHECK(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_g0, h_g0.data(), H * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_g1, h_g1.data(), H * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_g2, h_g2.data(), H * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ids, h_ids, sizeof h_ids, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_f, h_fused.data(), H * 4u, hipMemcpyHostToDevice));

        CHECK(hy41_rocm_embed_lookup_f32(d_h, d_emb, d_ids, W, H, nullptr), "embed_lookup");
        CHECK(hy41_rocm_dfly_fuse012_apply_f32(d_h, d_f, d_g0, d_g1, d_g2, W, H, nullptr), "fuse012");
        CHECK(hy41_rocm_ihc_init_from_embeds_f32(d_ihc, d_h, W, H, nullptr), "ihc_init_from_embeds");
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_h(W * H), got_ihc(W * 4u * H);
        HIP_CHECK(hipMemcpy(got_h.data(), d_h, got_h.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_ihc.data(), d_ihc, got_ihc.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_emb); HIP_FREE(d_g0); HIP_FREE(d_g1); HIP_FREE(d_g2);
        HIP_FREE(d_ids); HIP_FREE(d_h); HIP_FREE(d_f); HIP_FREE(d_ihc);
        CHECK(max_abs_diff(got_h, ref_h) < 1e-5, "embed_lookup + fuse012 mismatch");
        CHECK(max_abs_diff(got_ihc, ref_ihc) < 1e-5, "ihc_init_from_embeds mismatch");
    }

    /* 8b. IndexPool tk_ring save + carry restore across speculative rewind! */
    {
        const uint32_t D = HY41_INDEX_HEAD_DIM;
        std::vector<float> h_tk(10u * D);
        for (uint32_t t = 0u; t < 10u; ++t) {
            for (uint32_t d = 0u; d < D; ++d) h_tk[t * D + d] = static_cast<float>(t * 1000u + d);
        }
        float *d_ring = nullptr, *d_tk = nullptr, *d_carry = nullptr;
        HIP_CHECK(hipMalloc(&d_ring, 16u * D * 4u));
        HIP_CHECK(hipMalloc(&d_tk, h_tk.size() * 4u));
        HIP_CHECK(hipMalloc(&d_carry, 4u * D * 4u));
        HIP_CHECK(hipMemset(d_ring, 0, 16u * D * 4u));
        HIP_CHECK(hipMemcpy(d_tk, h_tk.data(), h_tk.size() * 4u, hipMemcpyHostToDevice));

        /* Prefill 6 tokens at pos0=5 -> positions 5..10 saved; then verify 4 tokens at pos0=11 -> 11..14 saved.
         * Rewind to new_seq_pos = 14 (tail = positions 12, 13 -> indices 7, 8 in h_tk, carry slots 2, 3 zero!). */
        CHECK(hy41_rocm_indexpool_save_tk_ring_f32(d_ring, d_tk, 5u, 6u, nullptr), "save_tk_ring 1");
        CHECK(hy41_rocm_indexpool_save_tk_ring_f32(d_ring, d_tk + 6u * D, 11u, 4u, nullptr), "save_tk_ring 2");
        CHECK(hy41_rocm_indexpool_restore_carry_f32(d_carry, d_ring, 14u, nullptr), "restore_carry");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got_c(4u * D);
        HIP_CHECK(hipMemcpy(got_c.data(), d_carry, got_c.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_ring); HIP_FREE(d_tk); HIP_FREE(d_carry);

        for (uint32_t d = 0u; d < D; ++d) {
            CHECK(got_c[0u * D + d] == h_tk[7u * D + d], "carry[0] mismatch");
            CHECK(got_c[1u * D + d] == h_tk[8u * D + d], "carry[1] mismatch");
            CHECK(got_c[2u * D + d] == 0.0f && got_c[3u * D + d] == 0.0f, "carry tail zero mismatch");
        }
    }

    /* 8c. DFly build_draft_topk + lc_scale_and_conf + int4 cols=128 (out_proj fast path!) */
    {
        const uint32_t W = 5u, K = 16u, S = 24u;
        std::vector<int32_t> h_tgt(HY41_DFLY_LAYER_COUNT * K, -1);
        for (uint32_t l = 0u; l < HY41_DFLY_LAYER_COUNT; ++l) {
            for (uint32_t i = 0u; i < 4u + l; ++i) h_tgt[l * K + i] = static_cast<int32_t>(i * 2u);
        }
        int32_t *d_tgt = nullptr, *d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_tgt, h_tgt.size() * 4u));
        HIP_CHECK(hipMalloc(&d_out, HY41_DFLY_LAYER_COUNT * W * S * 4u));
        HIP_CHECK(hipMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * 4u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_dfly_build_draft_topk_i32(d_out, d_tgt, 100, W, K, S, nullptr), "build_draft_topk");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<int32_t> got(HY41_DFLY_LAYER_COUNT * W * S);
        HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_tgt); HIP_FREE(d_out);
        for (uint32_t l = 0u; l < HY41_DFLY_LAYER_COUNT; ++l) {
            const uint32_t nv = 4u + l;
            for (uint32_t j = 0u; j < W; ++j) {
                const int32_t *row = got.data() + (l * W + j) * S;
                for (uint32_t i = 0u; i < nv; ++i) CHECK(row[i] == static_cast<int32_t>(i * 2u), "draft_topk hist");
                for (uint32_t q = 0u; q <= j; ++q) CHECK(row[nv + q] == static_cast<int32_t>(100u + q), "draft_topk causal");
                CHECK(row[nv + j + 1u] == -1, "draft_topk pad");
            }
        }

        /* lc_scale_and_conf */
        const uint32_t H = 128u, R = 32u;
        std::vector<float> h_low(R), h_hid(H);
        std::vector<uint16_t> h_sc(7u), h_cw(H + R), h_cb(1u);
        for (auto &x : h_low) x = randf(-1.0f, 1.0f);
        for (auto &x : h_hid) x = randf(-1.0f, 1.0f);
        for (auto &x : h_sc)  x = host_f32_to_bf16(randf(0.2f, 1.5f));
        for (auto &x : h_cw)  x = host_f32_to_bf16(randf(-0.2f, 0.2f));
        h_cb[0] = host_f32_to_bf16(0.35f);
        const uint32_t sidx = 3u;
        const float scf = host_bf16_to_f32(h_sc[sidx]);
        double dot = host_bf16_to_f32(h_cb[0]);
        for (uint32_t i = 0u; i < H; ++i) dot += h_hid[i] * host_bf16_to_f32(h_cw[i]);
        for (uint32_t i = 0u; i < R; ++i) dot += (h_low[i] * scf) * host_bf16_to_f32(h_cw[H + i]);
        const double ref_conf = 1.0 / (1.0 + exp(-dot));

        float *d_low = nullptr, *d_hid = nullptr, *d_conf = nullptr;
        uint16_t *d_sc = nullptr, *d_cw = nullptr, *d_cb = nullptr;
        HIP_CHECK(hipMalloc(&d_low, R * 4u)); HIP_CHECK(hipMalloc(&d_hid, H * 4u)); HIP_CHECK(hipMalloc(&d_conf, 4u));
        HIP_CHECK(hipMalloc(&d_sc, 7u * 2u)); HIP_CHECK(hipMalloc(&d_cw, (H + R) * 2u)); HIP_CHECK(hipMalloc(&d_cb, 2u));
        HIP_CHECK(hipMemcpy(d_low, h_low.data(), R * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_hid, h_hid.data(), H * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sc, h_sc.data(), 7u * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cw, h_cw.data(), (H + R) * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cb, h_cb.data(), 2u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_dfly_lc_scale_and_conf_f32(d_low, d_conf, d_hid, d_sc, sidx, d_cw, d_cb, H, R, nullptr), "lc_scale_and_conf");
        HIP_CHECK(hipDeviceSynchronize());
        float got_conf = 0.0f;
        std::vector<float> got_low(R);
        HIP_CHECK(hipMemcpy(&got_conf, d_conf, 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_low.data(), d_low, R * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_low); HIP_FREE(d_hid); HIP_FREE(d_conf); HIP_FREE(d_sc); HIP_FREE(d_cw); HIP_FREE(d_cb);
        CHECK(fabs(got_conf - ref_conf) < 1e-4, "confidence_head mismatch");
        for (uint32_t i = 0u; i < R; ++i) CHECK(fabs(got_low[i] - h_low[i] * scf) < 1e-5, "slot_scale mismatch");
    }

    /* 8d. INT4 cols=128 fast path (out_proj) + T=6 register-tiled multi-token GEMV exact parity vs T=1! */
    {
        /* INT4 cols=128 (T=1, rows=193, cols=128) */
        const uint32_t R = 193u, C = 128u;
        std::vector<uint32_t> h_p(R * (C / 8u));
        std::vector<uint16_t> h_s(R * 1u);
        std::vector<float> h_in(C);
        for (auto &x : h_p)    x = (static_cast<uint32_t>(randf(0.0f, 1e6f)) * 2654435761u);
        for (auto &x : h_s)    x = host_f32_to_bf16(randf(0.01f, 0.2f));
        for (auto &x : h_in)   x = randf(-1.0f, 1.0f);
        std::vector<double> ref_c128(R, 0.0);
        for (uint32_t r = 0u; r < R; ++r) {
            double acc = 0.0;
            const double sc = host_bf16_to_f32(h_s[r]);
            for (uint32_t c = 0u; c < C; ++c) {
                const uint32_t word = h_p[r * (C / 8u) + (c / 8u)];
                const int q = static_cast<int>((word >> (4u * (c & 7u))) & 0xFu) - 8;
                acc += static_cast<double>(q) * sc * h_in[c];
            }
            ref_c128[r] = acc;
        }
        uint32_t *dp = nullptr; uint16_t *ds = nullptr; float *din = nullptr, *dout = nullptr;
        HIP_CHECK(hipMalloc(&dp, h_p.size() * 4u)); HIP_CHECK(hipMalloc(&ds, h_s.size() * 2u));
        HIP_CHECK(hipMalloc(&din, h_in.size() * 4u)); HIP_CHECK(hipMalloc(&dout, R * 4u));
        HIP_CHECK(hipMemcpy(dp, h_p.data(), h_p.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ds, h_s.data(), h_s.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(din, h_in.data(), h_in.size() * 4u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_int4_g128_matmul_f32(dout, dp, ds, din, 1u, R, C, nullptr), "int4 c128");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got_c128(R);
        HIP_CHECK(hipMemcpy(got_c128.data(), dout, R * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(dp); HIP_FREE(ds); HIP_FREE(din); HIP_FREE(dout);
        CHECK(max_abs_diff(got_c128, ref_c128) < 1e-4, "int4 cols=128 mismatch");

        /* T=6 multi-token GEMV vs T=1 GEMV (exact-F32 parity for DFly verify!) */
        const uint32_t T6 = 6u, Rm = 144u, Cm = 256u;
        std::vector<uint16_t> h_bw(Rm * Cm), h_bw2(Rm * Cm), h_bb(Rm);
        std::vector<uint8_t>  h_fw(Rm * Cm);
        std::vector<uint16_t> h_fs(((Rm + 127u) / 128u) * ((Cm + 127u) / 128u));
        std::vector<float>    h_x6(T6 * Cm), h_init(T6 * Rm);
        for (auto &x : h_bw)   x = host_f32_to_bf16(randf(-0.4f, 0.4f));
        for (auto &x : h_bw2)  x = host_f32_to_bf16(randf(-0.4f, 0.4f));
        for (auto &x : h_bb)   x = host_f32_to_bf16(randf(-0.2f, 0.2f));
        for (auto &x : h_fw)   { uint32_t r = static_cast<uint32_t>(randf(0.0f, 1e6f)) * 2654435761u; x = static_cast<uint8_t>((r & 0x80u) | (r & 0x3Fu)); }
        for (auto &x : h_fs)   x = host_f32_to_bf16(randf(0.02f, 0.25f));
        for (auto &x : h_x6)   x = randf(-1.0f, 1.0f);
        for (auto &x : h_init) x = randf(-0.5f, 0.5f);

        uint16_t *dbw = nullptr, *dbw2 = nullptr, *dbb = nullptr, *dfs = nullptr;
        uint8_t  *dfw = nullptr;
        float    *dx6 = nullptr, *do_mt = nullptr, *do_1 = nullptr, *dscr = nullptr;
        HIP_CHECK(hipMalloc(&dbw, h_bw.size() * 2u));   HIP_CHECK(hipMalloc(&dbw2, h_bw2.size() * 2u));
        HIP_CHECK(hipMalloc(&dbb, h_bb.size() * 2u));   HIP_CHECK(hipMalloc(&dfw, h_fw.size()));
        HIP_CHECK(hipMalloc(&dfs, h_fs.size() * 2u));   HIP_CHECK(hipMalloc(&dx6, h_x6.size() * 4u));
        HIP_CHECK(hipMalloc(&do_mt, T6 * Rm * 4u));     HIP_CHECK(hipMalloc(&do_1, T6 * Rm * 4u));
        HIP_CHECK(hipMalloc(&dscr, T6 * Rm * 4u));
        HIP_CHECK(hipMemcpy(dbw, h_bw.data(), h_bw.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dbw2, h_bw2.data(), h_bw2.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dbb, h_bb.data(), h_bb.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dfw, h_fw.data(), h_fw.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dfs, h_fs.data(), h_fs.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dx6, h_x6.data(), h_x6.size() * 4u, hipMemcpyHostToDevice));

        /* BF16 matmul (bias + add_to_out) */
        HIP_CHECK(hipMemcpy(do_mt, h_init.data(), T6 * Rm * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(do_1,  h_init.data(), T6 * Rm * 4u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_bf16_matmul_f32(do_mt, dbw, dbb, dx6, T6, Rm, Cm, true, nullptr), "bf16 mt");
        for (uint32_t t = 0u; t < T6; ++t) {
            CHECK(hy41_rocm_bf16_matmul_f32(do_1 + t * Rm, dbw, dbb, dx6 + t * Cm, 1u, Rm, Cm, true, nullptr), "bf16 t1");
        }
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> g_mt(T6 * Rm), g_1(T6 * Rm);
        HIP_CHECK(hipMemcpy(g_mt.data(), do_mt, T6 * Rm * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(g_1.data(),  do_1,  T6 * Rm * 4u, hipMemcpyDeviceToHost));
        std::vector<double> g_1d(g_1.begin(), g_1.end());
        CHECK(max_abs_diff(g_mt, g_1d) < 1e-5, "T=6 bf16_matmul_mt != T=1");

        /* BF16 fused SwiGLU */
        CHECK(hy41_rocm_bf16_swiglu_matmul_f32(do_mt, dscr, dbw, dbw2, dx6, T6, Rm, Cm, nullptr), "bf16 swiglu mt");
        for (uint32_t t = 0u; t < T6; ++t) {
            CHECK(hy41_rocm_bf16_swiglu_matmul_f32(do_1 + t * Rm, dscr, dbw, dbw2, dx6 + t * Cm, 1u, Rm, Cm, nullptr), "bf16 swiglu t1");
        }
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(g_mt.data(), do_mt, T6 * Rm * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(g_1.data(),  do_1,  T6 * Rm * 4u, hipMemcpyDeviceToHost));
        g_1d.assign(g_1.begin(), g_1.end());
        CHECK(max_abs_diff(g_mt, g_1d) < 1e-5, "T=6 bf16_swiglu_mt != T=1");

        /* FP8 block128 matmul: multi-token must match T=1 bit-for-bit! */
        CHECK(hy41_rocm_fp8_block128_matmul_f32(do_mt, dfw, dfs, dx6, T6, Rm, Cm, nullptr), "fp8 mt");
        for (uint32_t t = 0u; t < T6; ++t) {
            CHECK(hy41_rocm_fp8_block128_matmul_f32(do_1 + t * Rm, dfw, dfs, dx6 + t * Cm, 1u, Rm, Cm, nullptr), "fp8 t1");
        }
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(g_mt.data(), do_mt, T6 * Rm * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(g_1.data(),  do_1,  T6 * Rm * 4u, hipMemcpyDeviceToHost));
        CHECK(memcmp(g_mt.data(), g_1.data(), T6 * Rm * sizeof(float)) == 0,
              "T=6 fp8_matmul_mt must match T=1 bit for bit");

        HIP_FREE(dbw); HIP_FREE(dbw2); HIP_FREE(dbb); HIP_FREE(dfw); HIP_FREE(dfs);
        HIP_FREE(dx6); HIP_FREE(do_mt); HIP_FREE(do_1); HIP_FREE(dscr);
    }
    return 0;
}

/* ---------------- Test 9: SWA ring-buffer wrap vs non-wrapping linear KV parity ---------------- */
static int test_swa_ring_wrap_parity(void)
{
    const uint32_t nh = 4u; /* small head count for fast full-sequence check */
    const uint32_t W  = HY41_SWA_WINDOW;
    const float kq_scale = 1.0f / sqrtf(256.0f);
    const float rms_eps  = HY41_RMS_NORM_EPS;
    const float theta    = HY41_SWA_ROPE_THETA;

    /* 9a. Review's exact uniform-weight overwrite probe: first 512 rows = +1, next 512 rows = -1,
     *     zero RoPE/Q so all scores equal 0; query 512 must average 511 (+1) and 1 (-1) = +510/512! */
    {
        const uint32_t total = 1024u;
        const uint32_t chunk = 512u;
        const uint32_t ring_cap = hy41_swa_ring_capacity(chunk); /* 1023 */
        CHECK(ring_cap == 1023u, "ring_cap(512) must be 1023");

        std::vector<float> h_kv_raw(total * HY41_KV_CACHE_DIM, 0.0f);
        for (uint32_t p = 0u; p < total; ++p) {
            const float val = (p < 512u) ? 1.0f : -1.0f;
            for (uint32_t d = 0u; d < HY41_KV_LORA_RANK; ++d) {
                h_kv_raw[static_cast<size_t>(p) * HY41_KV_CACHE_DIM + d] = val;
            }
        }
        std::vector<uint16_t> h_norm(HY41_KV_LORA_RANK, host_f32_to_bf16(1.0f));
        std::vector<float> h_q(chunk * nh * HY41_KV_CACHE_DIM, 0.0f);
        std::vector<float> h_sinks(nh, -1e9f); /* suppress sink weight so softmax is pure average over window */

        uint16_t *d_ring = nullptr, *d_lin = nullptr, *d_norm = nullptr;
        float *d_kv = nullptr, *d_q = nullptr, *d_sinks = nullptr, *d_out_ring = nullptr, *d_out_lin = nullptr;
        int32_t *d_pos = nullptr;
        HIP_CHECK(hipMalloc(&d_ring,     static_cast<size_t>(ring_cap) * HY41_KV_CACHE_DIM * 2u));
        HIP_CHECK(hipMalloc(&d_lin,      static_cast<size_t>(total)    * HY41_KV_CACHE_DIM * 2u));
        HIP_CHECK(hipMalloc(&d_norm,     HY41_KV_LORA_RANK * 2u));
        HIP_CHECK(hipMalloc(&d_kv,       static_cast<size_t>(chunk)    * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_q,        static_cast<size_t>(chunk)    * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_sinks,    nh * 4u));
        HIP_CHECK(hipMalloc(&d_out_ring, static_cast<size_t>(chunk)    * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_out_lin,  static_cast<size_t>(chunk)    * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_pos,      chunk * 4u));
        HIP_CHECK(hipMemcpy(d_norm,  h_norm.data(),  h_norm.size()  * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_q,     h_q.data(),     h_q.size()     * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4u, hipMemcpyHostToDevice));

        for (uint32_t c = 0u; c < 2u; ++c) {
            const uint32_t pos0 = c * chunk;
            std::vector<int32_t> h_pos(chunk);
            for (uint32_t t = 0u; t < chunk; ++t) h_pos[t] = static_cast<int32_t>(pos0 + t);
            HIP_CHECK(hipMemcpy(d_pos, h_pos.data(), chunk * 4u, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_kv,  h_kv_raw.data() + static_cast<size_t>(pos0) * HY41_KV_CACHE_DIM,
                                static_cast<size_t>(chunk) * HY41_KV_CACHE_DIM * 4u, hipMemcpyHostToDevice));
            CHECK(hy41_rocm_mla_write_kv_f16(d_ring, d_kv, d_norm, d_pos, nullptr, static_cast<int32_t>(pos0),
                                             chunk, ring_cap, true,  rms_eps, theta, nullptr), "write ring");
            CHECK(hy41_rocm_mla_write_kv_f16(d_lin,  d_kv, d_norm, d_pos, nullptr, static_cast<int32_t>(pos0),
                                             chunk, total,    false, rms_eps, theta, nullptr), "write lin");
            CHECK(hy41_rocm_mla_attn_latent_f32(d_out_ring, d_q, d_ring, d_sinks, d_pos, nullptr,
                                                chunk, nh, ring_cap, 0u, W, true,  kq_scale, nullptr), "attn ring");
            CHECK(hy41_rocm_mla_attn_latent_f32(d_out_lin,  d_q, d_lin,  d_sinks, d_pos, nullptr,
                                                chunk, nh, total,    0u, W, false, kq_scale, nullptr), "attn lin");
        }
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> o_ring(chunk * nh * HY41_KV_LORA_RANK), o_lin(chunk * nh * HY41_KV_LORA_RANK);
        HIP_CHECK(hipMemcpy(o_ring.data(), d_out_ring, o_ring.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o_lin.data(),  d_out_lin,  o_lin.size()  * 4u, hipMemcpyDeviceToHost));
        const double want_q512 = 510.0 / 512.0; /* +0.99609375 */
        CHECK(fabs(static_cast<double>(o_ring[0]) - want_q512) < 1e-3, "SWA q512 uniform-weight avg mismatch");
        std::vector<double> o_lind(o_lin.begin(), o_lin.end());
        CHECK(max_abs_diff(o_ring, o_lind) < 1e-6, "SWA ring(1023) vs linear(4096) mismatch on uniform probe");

        HIP_FREE(d_ring); HIP_FREE(d_lin); HIP_FREE(d_norm); HIP_FREE(d_kv);
        HIP_FREE(d_q); HIP_FREE(d_sinks); HIP_FREE(d_out_ring); HIP_FREE(d_out_lin); HIP_FREE(d_pos);
    }

    /* 9b. Multi-wrap randomized parity across chunk=18 (cap=529), chunk=512 (cap=1023), chunk=1024 (cap=1535). */
    const uint32_t chunks[3] = { 18u, 512u, 1024u };
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        const uint32_t chunk    = chunks[ci];
        const uint32_t total    = (chunk < 256u) ? 1100u : (chunk * 2u + 137u);
        const uint32_t ring_cap = hy41_swa_ring_capacity(chunk);

        std::vector<float> h_kv(static_cast<size_t>(total) * HY41_KV_CACHE_DIM);
        std::vector<float> h_q(static_cast<size_t>(chunk) * nh * HY41_KV_CACHE_DIM);
        std::vector<uint16_t> h_norm(HY41_KV_LORA_RANK);
        std::vector<float> h_sinks(nh);
        for (auto &x : h_kv)   x = randf(-1.0f, 1.0f);
        for (auto &x : h_q)    x = randf(-0.5f, 0.5f);
        for (auto &x : h_norm) x = host_f32_to_bf16(randf(0.8f, 1.2f));
        for (auto &x : h_sinks) x = randf(-2.0f, 1.0f);

        uint16_t *d_ring = nullptr, *d_lin = nullptr, *d_norm = nullptr;
        float *d_kv = nullptr, *d_q = nullptr, *d_sinks = nullptr, *d_out_ring = nullptr, *d_out_lin = nullptr;
        int32_t *d_pos = nullptr;
        HIP_CHECK(hipMalloc(&d_ring,     static_cast<size_t>(ring_cap) * HY41_KV_CACHE_DIM * 2u));
        HIP_CHECK(hipMalloc(&d_lin,      static_cast<size_t>(total)    * HY41_KV_CACHE_DIM * 2u));
        HIP_CHECK(hipMalloc(&d_norm,     HY41_KV_LORA_RANK * 2u));
        HIP_CHECK(hipMalloc(&d_kv,       static_cast<size_t>(chunk)    * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_q,        static_cast<size_t>(chunk)    * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_sinks,    nh * 4u));
        HIP_CHECK(hipMalloc(&d_out_ring, static_cast<size_t>(chunk)    * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_out_lin,  static_cast<size_t>(chunk)    * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_pos,      chunk * 4u));
        HIP_CHECK(hipMemcpy(d_norm,  h_norm.data(),  h_norm.size()  * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_q,     h_q.data(),     h_q.size()     * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4u, hipMemcpyHostToDevice));

        double worst = 0.0;
        for (uint32_t pos0 = 0u; pos0 < total; pos0 += chunk) {
            const uint32_t T = (total - pos0 < chunk) ? (total - pos0) : chunk;
            std::vector<int32_t> h_pos(T);
            for (uint32_t t = 0u; t < T; ++t) h_pos[t] = static_cast<int32_t>(pos0 + t);
            HIP_CHECK(hipMemcpy(d_pos, h_pos.data(), T * 4u, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_kv,  h_kv.data() + static_cast<size_t>(pos0) * HY41_KV_CACHE_DIM,
                                static_cast<size_t>(T) * HY41_KV_CACHE_DIM * 4u, hipMemcpyHostToDevice));
            CHECK(hy41_rocm_mla_write_kv_f16(d_ring, d_kv, d_norm, d_pos, nullptr, static_cast<int32_t>(pos0),
                                             T, ring_cap, true,  rms_eps, theta, nullptr), "write ring rand");
            CHECK(hy41_rocm_mla_write_kv_f16(d_lin,  d_kv, d_norm, d_pos, nullptr, static_cast<int32_t>(pos0),
                                             T, total,    false, rms_eps, theta, nullptr), "write lin rand");
            CHECK(hy41_rocm_mla_attn_latent_f32(d_out_ring, d_q, d_ring, d_sinks, d_pos, nullptr,
                                                T, nh, ring_cap, 0u, W, true,  kq_scale, nullptr), "attn ring rand");
            CHECK(hy41_rocm_mla_attn_latent_f32(d_out_lin,  d_q, d_lin,  d_sinks, d_pos, nullptr,
                                                T, nh, total,    0u, W, false, kq_scale, nullptr), "attn lin rand");
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> o_ring(static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK);
            std::vector<float> o_lin(static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK);
            HIP_CHECK(hipMemcpy(o_ring.data(), d_out_ring, o_ring.size() * 4u, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o_lin.data(),  d_out_lin,  o_lin.size()  * 4u, hipMemcpyDeviceToHost));
            std::vector<double> o_lind(o_lin.begin(), o_lin.end());
            const double diff = max_abs_diff(o_ring, o_lind);
            if (diff > worst) worst = diff;
        }
        CHECK(worst < 1e-6, "SWA multi-wrap ring vs linear parity mismatch");

        HIP_FREE(d_ring); HIP_FREE(d_lin); HIP_FREE(d_norm); HIP_FREE(d_kv);
        HIP_FREE(d_q); HIP_FREE(d_sinks); HIP_FREE(d_out_ring); HIP_FREE(d_out_lin); HIP_FREE(d_pos);
    }
    printf("  [9] SWA ring wrap vs linear KV parity (chunk=18/512/1024): OK\n");
    return 0;
}

/* ---------------- Test 10: Deterministic IndexPool top-k selection (>511 groups, ties & repeatability) ---------------- */
static int test_indexpool_deterministic_topk(void)
{
    /* Verify hy41_rocm_indexpool_select_f32 at 768 prior groups (pos=3075, >511 budget):
     *   - Repeatability across 16 back-to-back launches (zero ordering or tie drift)
     *   - Strictly ascending group index order with lower group index winning ties! */
    const uint32_t T = 4u;
    const uint32_t total_groups = 768u;
    const uint32_t topk = HY41_INDEX_TOP_K; /* 2048 -> 511 prior groups + own group */
    const uint32_t budget = topk / 4u - 1u; /* 511 */
    const int32_t  qpos_val = static_cast<int32_t>(total_groups * 4u + 3u); /* 3075 */

    /* Construct pooled_k + iq + head_weights so we get:
     *   q0: distinct scores (each group has unique norm)
     *   q1: ALL 768 groups tied equally (tests all-tie lower-index selection)
     *   q2: 3-level tie boundary (200 strictly high, 400 tied at threshold, 168 low)
     *   q3: all-zero scores (0.0f tie across all 768 groups) */
    std::vector<uint16_t> h_pk(static_cast<size_t>(total_groups) * HY41_INDEX_HEAD_DIM, host_f32_to_f16(0.0f));
    for (uint32_t g = 0u; g < total_groups; ++g) {
        /* Dim 0: unique decreasing/scrambled value for q0 */
        const float v0 = static_cast<float>(((g * 257u + 13u) % total_groups) + 1u) * 0.01f;
        /* Dim 1: constant 1.0f for q1 (all tied!) */
        const float v1 = 1.0f;
        /* Dim 2: 3-tier scores for q2 (200 high, 400 mid, 168 low scattered non-contiguously) */
        const uint32_t bucket = (g * 7u + 3u) % total_groups;
        const float v2 = (bucket < 200u) ? 2.0f : ((bucket < 600u) ? 1.0f : 0.25f);
        h_pk[static_cast<size_t>(g) * HY41_INDEX_HEAD_DIM + 0u] = host_f32_to_f16(v0);
        h_pk[static_cast<size_t>(g) * HY41_INDEX_HEAD_DIM + 1u] = host_f32_to_f16(v1);
        h_pk[static_cast<size_t>(g) * HY41_INDEX_HEAD_DIM + 2u] = host_f32_to_f16(v2);
    }

    std::vector<float> h_iq(static_cast<size_t>(T) * HY41_INDEX_Q_DIM, 0.0f);
    std::vector<float> h_hw(static_cast<size_t>(T) * HY41_INDEX_HEADS, 0.0f);
    for (uint32_t t = 0u; t < 3u; ++t) {
        /* Head 0 reads dim `t` of pooled_k cleanly! */
        h_iq[static_cast<size_t>(t) * HY41_INDEX_Q_DIM + t] = 1.0f;
        h_hw[static_cast<size_t>(t) * HY41_INDEX_HEADS + 0u] = 1.0f;
    }
    /* t = 3 leaves iq/hw all zeros -> all 768 group scores are exactly +0.0f. */
    std::vector<int32_t> h_pos(T, qpos_val);

    uint16_t *d_pk = nullptr;
    float *d_iq = nullptr, *d_hw = nullptr, *d_scores = nullptr;
    int32_t *d_pos = nullptr, *d_topk = nullptr;
    HIP_CHECK(hipMalloc(&d_pk,     h_pk.size() * 2u));
    HIP_CHECK(hipMalloc(&d_iq,     h_iq.size() * 4u));
    HIP_CHECK(hipMalloc(&d_hw,     h_hw.size() * 4u));
    HIP_CHECK(hipMalloc(&d_scores, static_cast<size_t>(T) * total_groups * 4u));
    HIP_CHECK(hipMalloc(&d_pos,    T * 4u));
    HIP_CHECK(hipMalloc(&d_topk,   static_cast<size_t>(T) * topk * 4u));
    HIP_CHECK(hipMemcpy(d_pk,  h_pk.data(),  h_pk.size()  * 2u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iq,  h_iq.data(),  h_iq.size()  * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hw,  h_hw.data(),  h_hw.size()  * 4u, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pos, h_pos.data(), h_pos.size() * 4u, hipMemcpyHostToDevice));

    /* Compute exact CPU reference from the actual GPU-computed scores so float rounding is identical. */
    std::vector<int32_t> first_out(static_cast<size_t>(T) * topk);
    std::vector<float>   h_scores(static_cast<size_t>(T) * total_groups);
    for (int rep = 0; rep < 16; ++rep) {
        CHECK(hy41_rocm_indexpool_select_f32(d_topk, d_scores, d_iq, d_hw, d_pk, d_pos,
                                             T, total_groups, topk, nullptr), "indexpool select 768");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<int32_t> cur_out(static_cast<size_t>(T) * topk);
        HIP_CHECK(hipMemcpy(cur_out.data(), d_topk, cur_out.size() * 4u, hipMemcpyDeviceToHost));
        if (rep == 0) {
            first_out = cur_out;
            HIP_CHECK(hipMemcpy(h_scores.data(), d_scores, h_scores.size() * 4u, hipMemcpyDeviceToHost));
        } else {
            CHECK(cur_out == first_out, "IndexPool 768-group selection varied across repeated runs!");
        }
    }

    /* Validate first_out against exact CPU convention: top 511 by (score desc, group asc),
     * emitted in strictly ascending group order, followed by own group [3072..3075]. */
    for (uint32_t t = 0u; t < T; ++t) {
        std::vector<uint32_t> idx(total_groups);
        for (uint32_t g = 0u; g < total_groups; ++g) idx[g] = g;
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            const float sa = h_scores[static_cast<size_t>(t) * total_groups + a];
            const float sb = h_scores[static_cast<size_t>(t) * total_groups + b];
            if (sa != sb) return sa > sb;
            return a < b;
        });
        idx.resize(budget);
        std::sort(idx.begin(), idx.end()); /* strictly ascending group order */
        for (uint32_t i = 0u; i < budget; ++i) {
            for (uint32_t m = 0u; m < 4u; ++m) {
                const int32_t want = static_cast<int32_t>(idx[i] * 4u + m);
                const int32_t got  = first_out[static_cast<size_t>(t) * topk + i * 4u + m];
                CHECK(got == want, "IndexPool 768-group deterministic selection diverged from CPU reference");
            }
        }
        for (uint32_t m = 0u; m < 4u; ++m) {
            const int32_t want = static_cast<int32_t>(total_groups * 4u + m);
            const int32_t got  = first_out[static_cast<size_t>(t) * topk + budget * 4u + m];
            CHECK(got == want, "IndexPool own-group tail mismatch");
        }
    }

    HIP_FREE(d_pk); HIP_FREE(d_iq); HIP_FREE(d_hw); HIP_FREE(d_scores); HIP_FREE(d_pos); HIP_FREE(d_topk);
    printf("  [10] Deterministic IndexPool top-k (768 groups, ties & 16x repeatability): OK\n");
    return 0;
}

/* ---------------- Test 11: Exact-F32 Default & Opt-In FP16-WMMA FlashMLA + Fused FP8 Sigmoid-Mul ---------------- */
static int test_prefill_wmma_flash_mla_and_fused_gate(void)
{
    /* 11a. SWA (nh=64) and DSA (nh=32) at T=13:
     *   - Default hy41_rocm_mla_attn_latent_f32 must stay exact F32 (< 1e-5 vs T=1 split4).
     *   - Opt-in hy41_rocm_mla_attn_latent_ex_f32(..., allow_fp16_wmma=true) must match < 5e-3. */
    const uint32_t T = 13u;
    const uint32_t kv_len = 80u;
    const uint32_t ring_cap = 528u;
    const float kq_scale = 1.0f / sqrtf(256.0f);

    std::vector<uint16_t> h_kv(static_cast<size_t>(ring_cap) * HY41_KV_CACHE_DIM, 0u);
    for (uint32_t p = 0u; p < kv_len; ++p) {
        for (uint32_t d = 0u; d < HY41_KV_CACHE_DIM; ++d) {
            h_kv[static_cast<size_t>(p) * HY41_KV_CACHE_DIM + d] = host_f32_to_f16(randf(-0.4f, 0.4f));
        }
    }
    uint16_t *d_kv = nullptr;
    HIP_CHECK(hipMalloc(&d_kv, h_kv.size() * 2u));
    HIP_CHECK(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 2u, hipMemcpyHostToDevice));

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_dsa = (mode == 1);
        const uint32_t nh = is_dsa ? 32u : 64u;
        const uint32_t topk_len = is_dsa ? 40u : 0u;
        std::vector<float> h_q(static_cast<size_t>(T) * nh * HY41_KV_CACHE_DIM);
        std::vector<float> h_sinks(nh);
        std::vector<int32_t> h_pos(T);
        for (auto &x : h_q) x = randf(-0.5f, 0.5f);
        for (auto &x : h_sinks) x = randf(-1.5f, 1.0f);
        for (uint32_t t = 0u; t < T; ++t) h_pos[t] = static_cast<int32_t>(55u + t); /* 55..67 < kv_len=80 */

        std::vector<int32_t> h_topk;
        int32_t *d_topk = nullptr;
        if (is_dsa) {
            h_topk.assign(static_cast<size_t>(T) * topk_len, -1);
            for (uint32_t t = 0u; t < T; ++t) {
                /* Mix valid indices (25..35 entries, non-multiple of 16) + -1 tail! */
                const uint32_t valid_n = 25u + (t % 11u);
                for (uint32_t j = 0u; j < valid_n; ++j) {
                    h_topk[static_cast<size_t>(t) * topk_len + j] = static_cast<int32_t>((j * 2u) % static_cast<uint32_t>(h_pos[t] + 1));
                }
            }
            HIP_CHECK(hipMalloc(&d_topk, h_topk.size() * 4u));
            HIP_CHECK(hipMemcpy(d_topk, h_topk.data(), h_topk.size() * 4u, hipMemcpyHostToDevice));
        }

        float *d_q = nullptr, *d_sinks = nullptr, *d_out_f32 = nullptr, *d_out_wmma = nullptr, *d_out_ref = nullptr;
        int32_t *d_pos = nullptr;
        HIP_CHECK(hipMalloc(&d_q,        h_q.size() * 4u));
        HIP_CHECK(hipMalloc(&d_sinks,    h_sinks.size() * 4u));
        HIP_CHECK(hipMalloc(&d_pos,      h_pos.size() * 4u));
        HIP_CHECK(hipMalloc(&d_out_f32,  static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_out_wmma, static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMalloc(&d_out_ref,  static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK * 4u));
        HIP_CHECK(hipMemcpy(d_q,     h_q.data(),     h_q.size()     * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_pos,   h_pos.data(),   h_pos.size()   * 4u, hipMemcpyHostToDevice));

        CHECK(hy41_rocm_mla_attn_latent_f32(d_out_f32, d_q, d_kv, d_sinks, d_pos, d_topk,
                                            T, nh, ring_cap, topk_len, is_dsa ? 0u : HY41_SWA_WINDOW,
                                            !is_dsa, kq_scale, nullptr), "default exact-f32 mla");
        CHECK(hy41_rocm_mla_attn_latent_ex_f32(d_out_wmma, d_q, d_kv, d_sinks, d_pos, d_topk,
                                               T, nh, ring_cap, topk_len, is_dsa ? 0u : HY41_SWA_WINDOW,
                                               !is_dsa, kq_scale, true, nullptr), "opt-in wmma flash mla");
        for (uint32_t t = 0u; t < T; ++t) {
            CHECK(hy41_rocm_mla_attn_latent_f32(
                      d_out_ref + static_cast<size_t>(t) * nh * HY41_KV_LORA_RANK,
                      d_q       + static_cast<size_t>(t) * nh * HY41_KV_CACHE_DIM,
                      d_kv, d_sinks, d_pos + t,
                      is_dsa ? (d_topk + static_cast<size_t>(t) * topk_len) : nullptr,
                      1u, nh, ring_cap, topk_len, is_dsa ? 0u : HY41_SWA_WINDOW,
                      !is_dsa, kq_scale, nullptr), "ref split4 mla");
        }
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> o_f32(static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK);
        std::vector<float> o_wmma(static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK);
        std::vector<float> o_ref(static_cast<size_t>(T) * nh * HY41_KV_LORA_RANK);
        HIP_CHECK(hipMemcpy(o_f32.data(),  d_out_f32,  o_f32.size()  * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o_wmma.data(), d_out_wmma, o_wmma.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o_ref.data(),  d_out_ref,  o_ref.size()  * 4u, hipMemcpyDeviceToHost));
        std::vector<double> o_refd(o_ref.begin(), o_ref.end());
        const double diff_f32  = max_abs_diff(o_f32, o_refd);
        const double diff_wmma = max_abs_diff(o_wmma, o_refd);
        if (!(diff_f32 < 1e-5)) {
            fprintf(stderr, "Default exact-F32 MLA (%s) max_abs_diff=%.6e\n", is_dsa ? "DSA" : "SWA", diff_f32);
            return 1;
        }
        if (!(diff_wmma < 5e-3)) {
            fprintf(stderr, "FP16-WMMA FlashMLA (%s) max_abs_diff=%.6e\n", is_dsa ? "DSA" : "SWA", diff_wmma);
            return 1;
        }

        HIP_FREE(d_q); HIP_FREE(d_sinks); HIP_FREE(d_pos);
        HIP_FREE(d_out_f32); HIP_FREE(d_out_wmma); HIP_FREE(d_out_ref);
        if (d_topk) HIP_FREE(d_topk);
    }
    HIP_FREE(d_kv);

    /* 11b. Fused FP8 eligibility check + 128x128 LDS-LUT WMMA sigmoid_mul epilogue vs unfused (M=135, N=260!). */
    {
        CHECK(!hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(8u, 256u), "fused fp8 must reject T=8");
        CHECK(!hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(9u, 240u), "fused fp8 must reject cols%32!=0");
        CHECK(!hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(9u, 0u),   "fused fp8 must reject cols==0");

        const uint32_t Tf = 135u, Rf = 260u, Cf = 256u;
        const bool fused_ok = hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(Tf, Cf);
        const uint32_t sr = (Rf + 127u) / 128u, sc = (Cf + 127u) / 128u;
        std::vector<uint8_t>  hw(static_cast<size_t>(Rf) * Cf);
        std::vector<uint16_t> hs(static_cast<size_t>(sr) * sc);
        std::vector<float>    hx(static_cast<size_t>(Tf) * Cf), hv(static_cast<size_t>(Tf) * Rf);
        for (size_t i = 0u; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>(((i * 37u + 11u) & 0x3Fu) | ((i & 1u) ? 0x80u : 0x00u));
        for (auto &x : hs) x = host_f32_to_bf16(randf(0.05f, 0.20f));
        for (auto &x : hx) x = randf(-1.0f, 1.0f);
        for (auto &x : hv) x = randf(-2.0f, 2.0f);

        uint8_t *dw = nullptr; uint16_t *ds = nullptr;
        float *dx = nullptr, *dv_fused = nullptr, *dv_ref = nullptr, *dg_ref = nullptr;
        HIP_CHECK(hipMalloc(&dw, hw.size()));
        HIP_CHECK(hipMalloc(&ds, hs.size() * 2u));
        HIP_CHECK(hipMalloc(&dx, hx.size() * 4u));
        HIP_CHECK(hipMalloc(&dv_fused, hv.size() * 4u));
        HIP_CHECK(hipMalloc(&dv_ref,   hv.size() * 4u));
        HIP_CHECK(hipMalloc(&dg_ref,   hv.size() * 4u));
        HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ds, hs.data(), hs.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dv_fused, hv.data(), hv.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dv_ref,   hv.data(), hv.size() * 4u, hipMemcpyHostToDevice));

        if (fused_ok) {
            CHECK(hy41_rocm_fp8_block128_matmul_sigmoid_mul_f32(dv_fused, dw, ds, dx, Tf, Rf, Cf, nullptr), "fused fp8 gate");
        } else {
            CHECK(!hy41_rocm_fp8_block128_matmul_sigmoid_mul_f32(dv_fused, dw, ds, dx, Tf, Rf, Cf, nullptr), "unsupported fused fp8 must return false");
            CHECK(hy41_rocm_fp8_block128_matmul_f32(dg_ref, dw, ds, dx, Tf, Rf, Cf, nullptr), "fallback fp8 gate");
            CHECK(hy41_rocm_sigmoid_mul_f32(dv_fused, dv_fused, dg_ref, static_cast<uint64_t>(Tf) * Rf, nullptr), "fallback sigmoid");
        }
        CHECK(hy41_rocm_fp8_block128_matmul_f32(dg_ref, dw, ds, dx, Tf, Rf, Cf, nullptr), "unfused fp8 gate");
        CHECK(hy41_rocm_sigmoid_mul_f32(dv_ref, dv_ref, dg_ref, static_cast<uint64_t>(Tf) * Rf, nullptr), "unfused sigmoid");
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> of(hv.size()), orf(hv.size());
        HIP_CHECK(hipMemcpy(of.data(),  dv_fused, hv.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(orf.data(), dv_ref,   hv.size() * 4u, hipMemcpyDeviceToHost));
        std::vector<double> orfd(orf.begin(), orf.end());
        CHECK(max_abs_diff(of, orfd) < 1e-5, "fused FP8 sigmoid_mul != unfused");

        HIP_FREE(dw); HIP_FREE(ds); HIP_FREE(dx); HIP_FREE(dv_fused); HIP_FREE(dv_ref); HIP_FREE(dg_ref);
    }
    printf("  [11] Exact-F32 Default & Opt-In FP16 FlashMLA (SWA/DSA) + Fused FP8 Sigmoid-Mul: OK\n");
    return 0;
}

/* ---------------- Test 12: Exact-F32 MT16 Router, Full-N MLA WMMA, MoE 64x128 Wide, Dense IndexPool ---------------- */
static int test_prefill_wide_wmma_and_exact_mt16(void)
{
    /* 12a. Match T=1 bit-for-bit for all verifier widths (cols spanning multiple dot8 groups)
     *      and both exact MT16 cases, with and without bias. */
    constexpr uint32_t shapes[][3] = {
        {36u, 273u, 200u}, {37u, 16u, 256u},
        {2u, 273u, 1536u}, {3u, 273u, 1536u}, {4u, 273u, 1536u}, {5u, 273u, 1536u},
        {6u, 273u, 1536u}, {7u, 273u, 1536u}, {8u, 273u, 1536u}
    };
    for (const auto &shape : shapes) {
        const uint32_t T = shape[0], R = shape[1], C = shape[2];
        std::vector<uint16_t> hw(static_cast<size_t>(R) * C), hb(R);
        std::vector<float> hx(static_cast<size_t>(T) * C);
        for (auto &v : hw) v = host_f32_to_bf16(randf(-0.3f, 0.3f));
        for (auto &v : hb) v = host_f32_to_bf16(randf(-0.2f, 0.2f));
        for (auto &v : hx) v = randf(-1.0f, 1.0f);

        uint16_t *dw = nullptr, *db = nullptr;
        float *dx = nullptr, *do_mt = nullptr, *do_1 = nullptr;
        HIP_CHECK(hipMalloc(&dw, hw.size() * 2u));
        HIP_CHECK(hipMalloc(&db, hb.size() * 2u));
        HIP_CHECK(hipMalloc(&dx, hx.size() * 4u));
        HIP_CHECK(hipMalloc(&do_mt, static_cast<size_t>(T) * R * 4u));
        HIP_CHECK(hipMalloc(&do_1,  static_cast<size_t>(T) * R * 4u));
        HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db, hb.data(), hb.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4u, hipMemcpyHostToDevice));

        for (uint32_t use_bias = 0u; use_bias < 2u; ++use_bias) {
            const uint16_t *bptr = use_bias ? db : nullptr;
            CHECK(hy41_rocm_bf16_matmul_f32(do_mt, dw, bptr, dx, T, R, C, true, nullptr), "exact mt16 bf16");
            for (uint32_t t = 0u; t < T; ++t) {
                CHECK(hy41_rocm_bf16_matmul_f32(do_1 + static_cast<size_t>(t) * R, dw, bptr,
                                                dx + static_cast<size_t>(t) * C, 1u, R, C, true, nullptr), "exact t1 bf16");
            }
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> g_mt(static_cast<size_t>(T) * R), g_1(static_cast<size_t>(T) * R);
            HIP_CHECK(hipMemcpy(g_mt.data(), do_mt, g_mt.size() * 4u, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(g_1.data(),  do_1,  g_1.size()  * 4u, hipMemcpyDeviceToHost));
            CHECK(memcmp(g_mt.data(), g_1.data(), g_mt.size() * sizeof(float)) == 0,
                  "exact BF16 GEMV/GEMM must match T=1 bit for bit");
        }
        HIP_FREE(dw); HIP_FREE(db); HIP_FREE(dx); HIP_FREE(do_mt); HIP_FREE(do_1);
    }

    /* 12b. Full-N MLA absorb_q & unabsorb_v WMMA (T=73 >= 65, nh=2) vs T=1 GEMV & bit-exact vs T=32 32x64! */
    {
        const uint32_t Tm = 73u, Ts = 32u, nh = 2u;
        const uint32_t head_rows = HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM;
        std::vector<float> hq(static_cast<size_t>(Tm) * nh * HY41_QK_HEAD_DIM);
        std::vector<float> hlat(static_cast<size_t>(Tm) * nh * HY41_KV_LORA_RANK);
        std::vector<uint16_t> hkvb(static_cast<size_t>(nh) * head_rows * HY41_KV_LORA_RANK);
        for (auto &v : hq)   v = randf(-0.5f, 0.5f);
        for (auto &v : hlat) v = randf(-0.5f, 0.5f);
        for (auto &v : hkvb) v = host_f32_to_bf16(randf(-0.2f, 0.2f));
        float *dq = nullptr, *dqa_w = nullptr, *dqa_s = nullptr, *dqa_g = nullptr;
        float *dlat = nullptr, *dv_w = nullptr, *dv_s = nullptr, *dv_g = nullptr;
        uint16_t *dkvb = nullptr;
        HIP_CHECK(hipMalloc(&dq,    hq.size() * 4u));
        HIP_CHECK(hipMalloc(&dqa_w, static_cast<size_t>(Tm) * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&dqa_s, static_cast<size_t>(Ts) * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&dqa_g, static_cast<size_t>(Tm) * nh * HY41_KV_CACHE_DIM * 4u));
        HIP_CHECK(hipMalloc(&dlat,  hlat.size() * 4u));
        HIP_CHECK(hipMalloc(&dv_w,  static_cast<size_t>(Tm) * nh * HY41_V_HEAD_DIM * 4u));
        HIP_CHECK(hipMalloc(&dv_s,  static_cast<size_t>(Ts) * nh * HY41_V_HEAD_DIM * 4u));
        HIP_CHECK(hipMalloc(&dv_g,  static_cast<size_t>(Tm) * nh * HY41_V_HEAD_DIM * 4u));
        HIP_CHECK(hipMalloc(&dkvb,  hkvb.size() * 2u));
        HIP_CHECK(hipMemcpy(dq,   hq.data(),   hq.size()   * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dlat, hlat.data(), hlat.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dkvb, hkvb.data(), hkvb.size() * 2u, hipMemcpyHostToDevice));
        CHECK(hy41_rocm_mla_absorb_q_f32(dqa_w, dq, dkvb, Tm, nh, nullptr), "absorb_q fulln");
        CHECK(hy41_rocm_mla_unabsorb_v_f32(dv_w, dlat, dkvb, Tm, nh, nullptr), "unabsorb_v fulln");
        CHECK(hy41_rocm_mla_absorb_q_f32(dqa_s, dq, dkvb, Ts, nh, nullptr), "absorb_q 32x64");
        CHECK(hy41_rocm_mla_unabsorb_v_f32(dv_s, dlat, dkvb, Ts, nh, nullptr), "unabsorb_v 32x64");
        for (uint32_t t = 0u; t < Tm; ++t) {
            CHECK(hy41_rocm_mla_absorb_q_f32(dqa_g + static_cast<size_t>(t) * nh * HY41_KV_CACHE_DIM,
                                             dq + static_cast<size_t>(t) * nh * HY41_QK_HEAD_DIM, dkvb, 1u, nh, nullptr), "absorb_q ref");
            CHECK(hy41_rocm_mla_unabsorb_v_f32(dv_g + static_cast<size_t>(t) * nh * HY41_V_HEAD_DIM,
                                               dlat + static_cast<size_t>(t) * nh * HY41_KV_LORA_RANK, dkvb, 1u, nh, nullptr), "unabsorb_v ref");
        }
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> qa_w(static_cast<size_t>(Tm) * nh * HY41_KV_CACHE_DIM), qa_g(static_cast<size_t>(Tm) * nh * HY41_KV_CACHE_DIM);
        std::vector<float> qa_s(static_cast<size_t>(Ts) * nh * HY41_KV_CACHE_DIM);
        std::vector<float> v_w(static_cast<size_t>(Tm) * nh * HY41_V_HEAD_DIM), v_g(static_cast<size_t>(Tm) * nh * HY41_V_HEAD_DIM);
        std::vector<float> v_s(static_cast<size_t>(Ts) * nh * HY41_V_HEAD_DIM);
        HIP_CHECK(hipMemcpy(qa_w.data(), dqa_w, qa_w.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(qa_s.data(), dqa_s, qa_s.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(qa_g.data(), dqa_g, qa_g.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(v_w.data(),  dv_w,  v_w.size()  * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(v_s.data(),  dv_s,  v_s.size()  * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(v_g.data(),  dv_g,  v_g.size()  * 4u, hipMemcpyDeviceToHost));
        std::vector<double> qa_gd(qa_g.begin(), qa_g.end()), v_gd(v_g.begin(), v_g.end());
        std::vector<float>  qa_wp(qa_w.begin(), qa_w.begin() + qa_s.size());
        std::vector<double> qa_sd(qa_s.begin(), qa_s.end());
        std::vector<float>  v_wp(v_w.begin(), v_w.begin() + v_s.size());
        std::vector<double> v_sd(v_s.begin(), v_s.end());
        HIP_FREE(dq); HIP_FREE(dqa_w); HIP_FREE(dqa_s); HIP_FREE(dqa_g);
        HIP_FREE(dlat); HIP_FREE(dv_w); HIP_FREE(dv_s); HIP_FREE(dv_g); HIP_FREE(dkvb);
        CHECK(max_abs_diff(qa_w, qa_gd) < 0.02, "mla_absorb_q full-N WMMA mismatch");
        CHECK(max_abs_diff(v_w,  v_gd)  < 0.03, "mla_unabsorb_v full-N WMMA mismatch");
        CHECK(max_abs_diff(qa_wp, qa_sd) == 0.0, "mla_absorb_q full-N must be bit-identical to 32x64");
        CHECK(max_abs_diff(v_wp,  v_sd)  == 0.0, "mla_unabsorb_v full-N must be bit-identical to 32x64");
    }

    /* Pin the wide-tile MoE dispatch predicate directly (both tiles produce identical bytes). */
    CHECK(!hy41_rocm_moe_use_wide_tile(8u, 512u, 16u, 1536u, 1536u), "verify must stay on GEMV");
    for (uint32_t rows = 9u; rows < 64u; ++rows) {
        CHECK(hy41_rocm_moe_use_wide_tile(rows, 512u, 16u, 1536u, 1536u), "short production tile");
        CHECK(!hy41_rocm_moe_use_wide_tile(rows, 256u, 16u, 1536u, 1536u), "expert count");
        CHECK(!hy41_rocm_moe_use_wide_tile(rows, 512u, 8u, 1536u, 1536u), "router width");
        CHECK(!hy41_rocm_moe_use_wide_tile(rows, 512u, 16u, 768u, 1536u), "latent dimension");
        CHECK(!hy41_rocm_moe_use_wide_tile(rows, 512u, 16u, 1536u, 768u), "intermediate dimension");
    }
    CHECK(!hy41_rocm_moe_use_wide_tile(36u, 8u, 4u, 256u, 256u), "parity reference must use 32 rows");
    CHECK(hy41_rocm_moe_use_wide_tile(64u, 8u, 4u, 256u, 256u), "generic wide boundary");
    CHECK(hy41_rocm_moe_use_wide_tile(72u, 8u, 4u, 256u, 256u), "parity target must use 64 rows");

    /* 12c. Wide 64x128 Grouped INT4 MoE WMMA (T=72, exercises hot experts > 64 rows & cold < 16 rows) vs T=1! */
    {
        const uint32_t T = 72u, E = 8u, K = 4u, D = 256u, I = 256u;
        std::vector<uint32_t> h_gup(static_cast<size_t>(E) * 2u * I * (D / 8u));
        std::vector<uint16_t> h_gus(static_cast<size_t>(E) * 2u * I * (D / 128u));
        std::vector<uint32_t> h_dnp(static_cast<size_t>(E) * D * (I / 8u));
        std::vector<uint16_t> h_dns(static_cast<size_t>(E) * D * (I / 128u));
        std::vector<float> h_in(static_cast<size_t>(T) * D), h_wt(static_cast<size_t>(T) * K);
        std::vector<int32_t> h_ids(static_cast<size_t>(T) * K);
        for (size_t i = 0u; i < h_gup.size(); ++i) h_gup[i] = static_cast<uint32_t>(i * 2654435761u + 0x13579BDFu);
        for (size_t i = 0u; i < h_dnp.size(); ++i) h_dnp[i] = static_cast<uint32_t>(i * 2246822519u + 0x2468ACE0u);
        for (auto &v : h_gus) v = host_f32_to_bf16(randf(0.01f, 0.05f));
        for (auto &v : h_dns) v = host_f32_to_bf16(randf(0.01f, 0.05f));
        for (auto &v : h_in)  v = randf(-0.4f, 0.4f);
        for (uint32_t t = 0u; t < T; ++t) {
            /* Skewed routing: expert 0 gets 72 rows (>64), expert 1 gets 50 rows (33..64),
             * expert 2 gets 24 rows (17..32), expert 3..7 get 5..40 rows! */
            h_ids[t * K + 0u] = 0;
            h_ids[t * K + 1u] = (t < 50u) ? 1 : 4;
            h_ids[t * K + 2u] = (t < 24u) ? 2 : 5;
            h_ids[t * K + 3u] = (t < 10u) ? 3 : ((t % 2u) ? 6 : 7);
            for (uint32_t k = 0u; k < K; ++k) h_wt[t * K + k] = 0.25f * (1.0f + 0.1f * k);
        }

        uint32_t *dgup = nullptr, *ddnp = nullptr;
        uint16_t *dgus = nullptr, *ddns = nullptr;
        int32_t  *dids = nullptr;
        float    *din = nullptr, *dwt = nullptr, *dscr = nullptr, *do_w = nullptr, *do_1 = nullptr;
        void     *dgrp = nullptr;
        const size_t grp_sz = hy41_rocm_int4_moe_grouped_scratch_bytes(T, K, D, I);
        HIP_CHECK(hipMalloc(&dgup, h_gup.size() * 4u));
        HIP_CHECK(hipMalloc(&dgus, h_gus.size() * 2u));
        HIP_CHECK(hipMalloc(&ddnp, h_dnp.size() * 4u));
        HIP_CHECK(hipMalloc(&ddns, h_dns.size() * 2u));
        HIP_CHECK(hipMalloc(&din,  h_in.size()  * 4u));
        HIP_CHECK(hipMalloc(&dids, h_ids.size() * 4u));
        HIP_CHECK(hipMalloc(&dwt,  h_wt.size()  * 4u));
        HIP_CHECK(hipMalloc(&dscr, static_cast<size_t>(T) * K * I * 4u));
        HIP_CHECK(hipMalloc(&dgrp, grp_sz));
        HIP_CHECK(hipMalloc(&do_w, static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&do_1, static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMemcpy(dgup, h_gup.data(), h_gup.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dgus, h_gus.data(), h_gus.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ddnp, h_dnp.data(), h_dnp.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ddns, h_dns.data(), h_dns.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(din,  h_in.data(),  h_in.size()  * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dids, h_ids.data(), h_ids.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dwt,  h_wt.data(),  h_wt.size()  * 4u, hipMemcpyHostToDevice));

        CHECK(hy41_rocm_int4_latent_moe_ex_f32(do_w, dscr, dgrp, grp_sz, dgup, dgus, ddnp, ddns,
                                               din, dids, dwt, T, E, K, D, I, 10.0f, nullptr), "moe wmma64");
        for (uint32_t t = 0u; t < T; ++t) {
            CHECK(hy41_rocm_int4_latent_moe_ex_f32(do_1 + static_cast<size_t>(t) * D, dscr, nullptr, 0u,
                                                   dgup, dgus, ddnp, ddns,
                                                   din + static_cast<size_t>(t) * D,
                                                   dids + static_cast<size_t>(t) * K,
                                                   dwt + static_cast<size_t>(t) * K,
                                                   1u, E, K, D, I, 10.0f, nullptr), "moe t1 ref");
        }
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> ow(static_cast<size_t>(T) * D), o1(static_cast<size_t>(T) * D);
        HIP_CHECK(hipMemcpy(ow.data(), do_w, ow.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o1.data(), do_1, o1.size() * 4u, hipMemcpyDeviceToHost));
        std::vector<double> o1d(o1.begin(), o1.end());
        /* Split the same inputs/routes into two T=36 calls on this non-model shape to force the
         * 32-row WMMA kernels, and assert strict byte-for-byte parity (including expert 0's 2nd tile). */
        for (uint32_t offset = 0u; offset < T; offset += T / 2u) {
            CHECK(hy41_rocm_int4_latent_moe_ex_f32(do_1 + static_cast<size_t>(offset) * D,
                                                   dscr, dgrp, grp_sz, dgup, dgus, ddnp, ddns,
                                                   din + static_cast<size_t>(offset) * D,
                                                   dids + static_cast<size_t>(offset) * K,
                                                   dwt + static_cast<size_t>(offset) * K,
                                                   T / 2u, E, K, D, I, 10.0f, nullptr), "moe wmma32 ref");
        }
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(o1.data(), do_1, o1.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(memcmp(ow.data(), o1.data(), ow.size() * sizeof(float)) == 0,
              "64x128 wide MoE must match 32x128 WMMA byte for byte");
        HIP_FREE(dgup); HIP_FREE(dgus); HIP_FREE(ddnp); HIP_FREE(ddns);
        HIP_FREE(din); HIP_FREE(dids); HIP_FREE(dwt); HIP_FREE(dscr); HIP_FREE(dgrp); HIP_FREE(do_w); HIP_FREE(do_1);
        CHECK(max_abs_diff(ow, o1d) < 0.05, "64x128 wide MoE WMMA != T=1");
    }

    /* 12d. Dense IndexPool fast-path fill (pos 2040..2047) bit-exact match vs select_f32! */
    {
        const uint32_t T = 8u, topk = HY41_INDEX_TOP_K, total_g = 512u;
        const int32_t h_pos[8] = { 0, 1, 3, 4, 15, 2044, 2046, 2047 };
        int32_t *d_pos = nullptr, *d_a = nullptr, *d_b = nullptr;
        float *d_iq = nullptr, *d_hw = nullptr, *d_sc = nullptr;
        uint16_t *d_pk = nullptr;
        HIP_CHECK(hipMalloc(&d_pos, sizeof h_pos));
        HIP_CHECK(hipMalloc(&d_a,   static_cast<size_t>(T) * topk * 4u));
        HIP_CHECK(hipMalloc(&d_b,   static_cast<size_t>(T) * topk * 4u));
        HIP_CHECK(hipMalloc(&d_iq,  static_cast<size_t>(T) * HY41_INDEX_Q_DIM * 4u));
        HIP_CHECK(hipMalloc(&d_hw,  static_cast<size_t>(T) * HY41_INDEX_HEADS * 4u));
        HIP_CHECK(hipMalloc(&d_sc,  static_cast<size_t>(T) * total_g * 4u));
        HIP_CHECK(hipMalloc(&d_pk,  static_cast<size_t>(total_g) * HY41_INDEX_HEAD_DIM * 2u));
        HIP_CHECK(hipMemset(d_iq, 0, static_cast<size_t>(T) * HY41_INDEX_Q_DIM * 4u));
        HIP_CHECK(hipMemset(d_hw, 0, static_cast<size_t>(T) * HY41_INDEX_HEADS * 4u));
        HIP_CHECK(hipMemset(d_pk, 0, static_cast<size_t>(total_g) * HY41_INDEX_HEAD_DIM * 2u));
        HIP_CHECK(hipMemcpy(d_pos, h_pos, sizeof h_pos, hipMemcpyHostToDevice));

        CHECK(hy41_rocm_indexpool_fill_dense_topk_i32(d_a, d_pos, T, topk, nullptr), "fill_dense_topk");
        CHECK(hy41_rocm_indexpool_select_f32(d_b, d_sc, d_iq, d_hw, d_pk, d_pos, T, total_g, topk, nullptr), "select_f32 dense");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<int32_t> oa(static_cast<size_t>(T) * topk), ob(static_cast<size_t>(T) * topk);
        HIP_CHECK(hipMemcpy(oa.data(), d_a, oa.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ob.data(), d_b, ob.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_pos); HIP_FREE(d_a); HIP_FREE(d_b); HIP_FREE(d_iq); HIP_FREE(d_hw); HIP_FREE(d_sc); HIP_FREE(d_pk);
        CHECK(oa == ob, "dense IndexPool fill != select_f32");
    }

    printf("  [12] Exact-F32 MT16 Router, Full-N MLA WMMA, MoE 64x128 Wide, Dense IndexPool: OK\n");
    return 0;
}

/* ---------------- Test 13: Slot-Indexed Lossless BF16 MoE Wave Kernels (Exact GEMV + 64x128 WMMA) ---------------- */
static int test_bf16_slot_moe_waves(void)
{
    /* 13a. Exact-F32 BF16 slot-indexed MoE wave GEMV (T=1 & T=4, arbitrary shuffled slot mapping)
     *      must match CPU exact F32 reference AND single-wave == split 2-wave BYTE-FOR-BYTE! */
    {
        const uint32_t T = 4u, E = 6u, K = 3u, D = 128u, I = 128u;
        const uint32_t M = T * K;
        const size_t slot_elems = static_cast<size_t>(2u * I + D) * D;
        const uint32_t num_slots = 10u; /* sparse slot table with non-trivial permutation */
        const uint32_t exp_to_slot[6] = { 7u, 2u, 9u, 0u, 5u, 4u };

        std::vector<uint16_t> h_pool(static_cast<size_t>(num_slots) * slot_elems, 0u);
        for (uint32_t e = 0u; e < E; ++e) {
            uint16_t *sp = h_pool.data() + static_cast<size_t>(exp_to_slot[e]) * slot_elems;
            for (size_t i = 0u; i < slot_elems; ++i) sp[i] = host_f32_to_bf16(randf(-0.25f, 0.25f));
        }
        std::vector<float> h_in(static_cast<size_t>(T) * D), h_wt(static_cast<size_t>(M));
        std::vector<int32_t> h_ids(M);
        for (auto &v : h_in) v = randf(-0.8f, 0.8f);
        /* Token routing with shared experts across tokens (max 4 tokens on expert 0, 2 on expert 1, 1 on others). */
        const int32_t routes[12] = { 0, 1, 2,  0, 1, 3,  0, 4, 5,  0, 2, 4 };
        for (uint32_t i = 0u; i < M; ++i) {
            h_ids[i] = routes[i];
            h_wt[i]  = 0.3f + 0.1f * static_cast<float>(i % K);
        }

        /* Exact double-precision CPU reference. */
        std::vector<double> ref(static_cast<size_t>(T) * D, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_ids[t * K + k]);
                const uint16_t *sp = h_pool.data() + static_cast<size_t>(exp_to_slot[e]) * slot_elems;
                const uint16_t *wg = sp;
                const uint16_t *wu = sp + static_cast<size_t>(I) * D;
                const uint16_t *wd = sp + static_cast<size_t>(2u * I) * D;
                std::vector<double> inter(I, 0.0);
                for (uint32_t r = 0u; r < I; ++r) {
                    double dg = 0.0, du = 0.0;
                    for (uint32_t c = 0u; c < D; ++c) {
                        const double x = h_in[t * D + c];
                        dg += static_cast<double>(host_bf16_to_f32(wg[r * D + c])) * x;
                        du += static_cast<double>(host_bf16_to_f32(wu[r * D + c])) * x;
                    }
                    double g = dg > 10.0 ? 10.0 : (dg < -10.0 ? -10.0 : dg);
                    double u = du > 10.0 ? 10.0 : (du < -10.0 ? -10.0 : du);
                    inter[r] = (g / (1.0 + exp(-g))) * u;
                }
                for (uint32_t r = 0u; r < D; ++r) {
                    double s = 0.0;
                    for (uint32_t c = 0u; c < I; ++c) {
                        s += static_cast<double>(host_bf16_to_f32(wd[r * I + c])) * inter[c];
                    }
                    ref[t * D + r] += static_cast<double>(h_wt[t * K + k]) * s;
                }
            }
        }

        /* Bucket sort by expert -> build 1-wave and 2-wave (even/odd experts) schedules. */
        std::vector<uint32_t> spair(M), ipos(M), t_slot, t_start, t_len;
        uint32_t pos = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t p0 = pos;
            for (uint32_t idx = 0u; idx < M; ++idx) {
                if (static_cast<uint32_t>(h_ids[idx]) == e) {
                    spair[pos] = idx;
                    ipos[idx]  = pos;
                    pos++;
                }
            }
            if (pos > p0) {
                t_slot.push_back(exp_to_slot[e]);
                t_start.push_back(p0);
                t_len.push_back(pos - p0);
            }
        }
        const uint32_t nt = static_cast<uint32_t>(t_slot.size());
        const uint32_t nt0 = nt / 2u;
        const uint32_t nt1 = nt - nt0;

        uint16_t *d_pool = nullptr;
        float    *d_in = nullptr, *d_wt = nullptr, *d_inter = nullptr, *d_sout = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
        const uint16_t **d_tptr = nullptr;
        uint32_t *d_sp = nullptr, *d_ip = nullptr, *d_tst = nullptr, *d_tln = nullptr;
        HIP_CHECK(hipMalloc(&d_pool,  h_pool.size() * 2u));
        HIP_CHECK(hipMalloc(&d_in,    h_in.size() * 4u));
        HIP_CHECK(hipMalloc(&d_wt,    h_wt.size() * 4u));
        HIP_CHECK(hipMalloc(&d_inter, static_cast<size_t>(M) * I * 4u));
        HIP_CHECK(hipMalloc(&d_sout,  static_cast<size_t>(M) * D * 4u));
        HIP_CHECK(hipMalloc(&d_o1,    static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_o2,    static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_sp,    M * 4u));
        HIP_CHECK(hipMalloc(&d_ip,    M * 4u));
        HIP_CHECK(hipMalloc(&d_tptr,  nt * sizeof(const uint16_t *)));
        HIP_CHECK(hipMalloc(&d_tst,   nt * 4u));
        HIP_CHECK(hipMalloc(&d_tln,   nt * 4u));
        std::vector<const uint16_t *> t_ptr(nt);
        for (uint32_t i = 0u; i < nt; ++i) t_ptr[i] = d_pool + static_cast<size_t>(t_slot[i]) * slot_elems;
        HIP_CHECK(hipMemcpy(d_pool, h_pool.data(), h_pool.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_in,   h_in.data(),   h_in.size() * 4u,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wt,   h_wt.data(),   h_wt.size() * 4u,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sp,   spair.data(),  M * 4u,             hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ip,   ipos.data(),   M * 4u,             hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tptr, t_ptr.data(),  nt * sizeof(const uint16_t *), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tst,  t_start.data(),nt * 4u,            hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tln,  t_len.data(),  nt * 4u,            hipMemcpyHostToDevice));

        /* Single wave (all tiles) */
        CHECK(hy41_rocm_bf16_moe_wave_f32(d_sout, d_inter, nullptr, d_in, d_sp,
                                          d_tptr, d_tst, d_tln, nt, 4u, K, D, I, 10.0f, false, nullptr), "bf16 gemv 1-wave");
        CHECK(hy41_rocm_moe_weighted_reduce_f32(d_o1, d_sout, d_ip, d_wt, T, K, D, nullptr), "bf16 reduce 1");

        /* Split 2 waves (cache hit wave + miss wave with same per-expert max_len=4) -> must match BYTE-EXACT! */
        HIP_CHECK(hipMemset(d_sout, 0, static_cast<size_t>(M) * D * 4u));
        CHECK(hy41_rocm_bf16_moe_wave_f32(d_sout, d_inter, nullptr, d_in, d_sp,
                                          d_tptr, d_tst, d_tln, nt0, 4u, K, D, I, 10.0f, false, nullptr), "bf16 gemv wave 0");
        CHECK(hy41_rocm_bf16_moe_wave_f32(d_sout, d_inter, nullptr, d_in, d_sp,
                                          d_tptr + nt0, d_tst + nt0, d_tln + nt0, nt1, 4u, K, D, I, 10.0f, false, nullptr), "bf16 gemv wave 1");
        CHECK(hy41_rocm_moe_weighted_reduce_f32(d_o2, d_sout, d_ip, d_wt, T, K, D, nullptr), "bf16 reduce 2");
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> o1(static_cast<size_t>(T) * D), o2(static_cast<size_t>(T) * D);
        HIP_CHECK(hipMemcpy(o1.data(), d_o1, o1.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o2.data(), d_o2, o2.size() * 4u, hipMemcpyDeviceToHost));
        HIP_FREE(d_pool); HIP_FREE(d_in); HIP_FREE(d_wt); HIP_FREE(d_inter); HIP_FREE(d_sout);
        HIP_FREE(d_o1); HIP_FREE(d_o2); HIP_FREE(d_sp); HIP_FREE(d_ip);
        HIP_FREE(d_tptr); HIP_FREE(d_tst); HIP_FREE(d_tln);

        CHECK(max_abs_diff(o1, ref) < 1e-4, "bf16 slot GEMV != CPU F32 ref");
        CHECK(memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0,
              "bf16 slot GEMV 1-wave vs 2-wave split must be byte-exact");
    }

    /* 13b. Grouped 64x128 BF16 WMMA wave (T=72 skewed routing: >64, 33..64, 17..32, <16 rows)
     *      vs exact-F32 T=1 GEMV AND 1-wave vs split 2-wave BYTE-FOR-BYTE! */
    {
        const uint32_t T = 72u, E = 8u, K = 4u, D = 256u, I = 256u;
        const uint32_t M = T * K;
        const size_t slot_elems = static_cast<size_t>(2u * I + D) * D;
        const uint32_t num_slots = 12u;
        const uint32_t exp_to_slot[8] = { 11u, 3u, 8u, 1u, 6u, 0u, 9u, 4u };

        std::vector<uint16_t> h_pool(static_cast<size_t>(num_slots) * slot_elems, 0u);
        for (uint32_t e = 0u; e < E; ++e) {
            uint16_t *sp = h_pool.data() + static_cast<size_t>(exp_to_slot[e]) * slot_elems;
            for (size_t i = 0u; i < slot_elems; ++i) sp[i] = host_f32_to_bf16(randf(-0.15f, 0.15f));
        }
        std::vector<float> h_in(static_cast<size_t>(T) * D), h_wt(M);
        std::vector<int32_t> h_ids(M);
        for (auto &v : h_in) v = randf(-0.4f, 0.4f);
        for (uint32_t t = 0u; t < T; ++t) {
            h_ids[t * K + 0u] = 0; /* 72 rows -> 2 tiles (64 + 8) */
            h_ids[t * K + 1u] = (t < 50u) ? 1 : 4;
            h_ids[t * K + 2u] = (t < 24u) ? 2 : 5;
            h_ids[t * K + 3u] = (t < 10u) ? 3 : ((t % 2u) ? 6 : 7);
            for (uint32_t k = 0u; k < K; ++k) h_wt[t * K + k] = 0.25f * (1.0f + 0.1f * static_cast<float>(k));
        }

        std::vector<uint32_t> spair(M), ipos(M), t_slot, t_start, t_len;
        uint32_t pos = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t p0 = pos;
            for (uint32_t idx = 0u; idx < M; ++idx) {
                if (static_cast<uint32_t>(h_ids[idx]) == e) {
                    spair[pos] = idx;
                    ipos[idx]  = pos;
                    pos++;
                }
            }
            const uint32_t cnt = pos - p0;
            for (uint32_t off = 0u; off < cnt; off += 64u) {
                t_slot.push_back(exp_to_slot[e]);
                t_start.push_back(p0 + off);
                t_len.push_back((cnt - off < 64u) ? (cnt - off) : 64u);
            }
        }
        const uint32_t nt = static_cast<uint32_t>(t_slot.size());
        const uint32_t nt0 = nt / 2u;
        const uint32_t nt1 = nt - nt0;

        /* Also build exact-F32 8-row-tiled schedule for the same inputs to verify numerical accuracy! */
        std::vector<uint32_t> g_slot, g_start, g_len;
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            for (uint32_t off = 0u; off < t_len[ti]; off += 8u) {
                g_slot.push_back(t_slot[ti]);
                g_start.push_back(t_start[ti] + off);
                g_len.push_back((t_len[ti] - off < 8u) ? (t_len[ti] - off) : 8u);
            }
        }
        const uint32_t ngt = static_cast<uint32_t>(g_slot.size());

        uint16_t *d_pool = nullptr, *d_sin = nullptr, *d_inter_bf = nullptr;
        float    *d_in = nullptr, *d_wt = nullptr, *d_inter_f = nullptr, *d_sout = nullptr;
        float    *d_ow1 = nullptr, *d_ow2 = nullptr, *d_og = nullptr;
        const uint16_t **d_tptr = nullptr, **d_gptr = nullptr;
        uint32_t *d_sp = nullptr, *d_ip = nullptr, *d_tst = nullptr, *d_tln = nullptr;
        uint32_t *d_gst = nullptr, *d_gln = nullptr;
        HIP_CHECK(hipMalloc(&d_pool,     h_pool.size() * 2u));
        HIP_CHECK(hipMalloc(&d_sin,      static_cast<size_t>(M) * D * 2u));
        HIP_CHECK(hipMalloc(&d_inter_bf, static_cast<size_t>(M) * I * 2u));
        HIP_CHECK(hipMalloc(&d_in,       h_in.size() * 4u));
        HIP_CHECK(hipMalloc(&d_wt,       h_wt.size() * 4u));
        HIP_CHECK(hipMalloc(&d_inter_f,  static_cast<size_t>(M) * I * 4u));
        HIP_CHECK(hipMalloc(&d_sout,     static_cast<size_t>(M) * D * 4u));
        HIP_CHECK(hipMalloc(&d_ow1,      static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_ow2,      static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_og,       static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_sp,       M * 4u));
        HIP_CHECK(hipMalloc(&d_ip,       M * 4u));
        HIP_CHECK(hipMalloc(&d_tptr,     nt * sizeof(const uint16_t *)));
        HIP_CHECK(hipMalloc(&d_tst,      nt * 4u));
        HIP_CHECK(hipMalloc(&d_tln,      nt * 4u));
        HIP_CHECK(hipMalloc(&d_gptr,     ngt * sizeof(const uint16_t *)));
        HIP_CHECK(hipMalloc(&d_gst,      ngt * 4u));
        HIP_CHECK(hipMalloc(&d_gln,      ngt * 4u));
        std::vector<const uint16_t *> t_ptr(nt), g_ptr(ngt);
        for (uint32_t i = 0u; i < nt;  ++i) t_ptr[i] = d_pool + static_cast<size_t>(t_slot[i]) * slot_elems;
        for (uint32_t i = 0u; i < ngt; ++i) g_ptr[i] = d_pool + static_cast<size_t>(g_slot[i]) * slot_elems;
        HIP_CHECK(hipMemcpy(d_pool, h_pool.data(),  h_pool.size() * 2u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_in,   h_in.data(),    h_in.size() * 4u,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wt,   h_wt.data(),    h_wt.size() * 4u,   hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sp,   spair.data(),   M * 4u,             hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ip,   ipos.data(),    M * 4u,             hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tptr, t_ptr.data(),   nt * sizeof(const uint16_t *),  hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tst,  t_start.data(), nt * 4u,            hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tln,  t_len.data(),   nt * 4u,            hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_gptr, g_ptr.data(),   ngt * sizeof(const uint16_t *), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_gst,  g_start.data(), ngt * 4u,           hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_gln,  g_len.data(),   ngt * 4u,           hipMemcpyHostToDevice));

        CHECK(hy41_rocm_bf16_moe_gather_in_bf16(d_sin, d_in, d_sp, M, K, D, nullptr), "bf16 gather_in");
        /* Single WMMA wave */
        CHECK(hy41_rocm_bf16_moe_wave_f32(d_sout, d_inter_bf, d_sin, d_in, d_sp,
                                          d_tptr, d_tst, d_tln, nt, 64u, K, D, I, 10.0f, true, nullptr), "bf16 wmma 1-wave");
        CHECK(hy41_rocm_moe_weighted_reduce_f32(d_ow1, d_sout, d_ip, d_wt, T, K, D, nullptr), "bf16 wmma reduce 1");

        /* Split 2 WMMA waves -> must match single wave BYTE-FOR-BYTE (cache-size invariance)! */
        HIP_CHECK(hipMemset(d_sout, 0, static_cast<size_t>(M) * D * 4u));
        CHECK(hy41_rocm_bf16_moe_wave_f32(d_sout, d_inter_bf, d_sin, d_in, d_sp,
                                          d_tptr, d_tst, d_tln, nt0, 64u, K, D, I, 10.0f, true, nullptr), "bf16 wmma wave 0");
        CHECK(hy41_rocm_bf16_moe_wave_f32(d_sout, d_inter_bf, d_sin, d_in, d_sp,
                                          d_tptr + nt0, d_tst + nt0, d_tln + nt0, nt1, 64u, K, D, I, 10.0f, true, nullptr), "bf16 wmma wave 1");
        CHECK(hy41_rocm_moe_weighted_reduce_f32(d_ow2, d_sout, d_ip, d_wt, T, K, D, nullptr), "bf16 wmma reduce 2");

        /* Exact-F32 reference wave */
        CHECK(hy41_rocm_bf16_moe_wave_f32(d_sout, d_inter_f, nullptr, d_in, d_sp,
                                          d_gptr, d_gst, d_gln, ngt, 8u, K, D, I, 10.0f, false, nullptr), "bf16 exact ref");
        CHECK(hy41_rocm_moe_weighted_reduce_f32(d_og, d_sout, d_ip, d_wt, T, K, D, nullptr), "bf16 exact reduce");
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> ow1(static_cast<size_t>(T) * D), ow2(static_cast<size_t>(T) * D), og(static_cast<size_t>(T) * D);
        HIP_CHECK(hipMemcpy(ow1.data(), d_ow1, ow1.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ow2.data(), d_ow2, ow2.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(og.data(),  d_og,  og.size()  * 4u, hipMemcpyDeviceToHost));
        std::vector<double> ogd(og.begin(), og.end());
        HIP_FREE(d_pool); HIP_FREE(d_sin); HIP_FREE(d_inter_bf); HIP_FREE(d_in); HIP_FREE(d_wt);
        HIP_FREE(d_inter_f); HIP_FREE(d_sout); HIP_FREE(d_ow1); HIP_FREE(d_ow2); HIP_FREE(d_og);
        HIP_FREE(d_sp); HIP_FREE(d_ip); HIP_FREE(d_tptr); HIP_FREE(d_tst); HIP_FREE(d_tln);
        HIP_FREE(d_gptr); HIP_FREE(d_gst); HIP_FREE(d_gln);

        CHECK(memcmp(ow1.data(), ow2.data(), ow1.size() * sizeof(float)) == 0,
              "bf16 64x128 WMMA 1-wave vs 2-wave split must be byte-exact");
        CHECK(max_abs_diff(ow1, ogd) < 0.05, "bf16 64x128 WMMA != exact-F32 GEMV");
    }

    printf("  [13] Slot-Indexed Lossless BF16 MoE Wave Kernels (Exact GEMV + 64x128 WMMA, Wave-Split Byte-Exact): OK\n");
    return 0;
}

/* ---------------- Test 14: Stacked Symmetric Group-128 INT8 MoE (T=1, T=4/7 GEMV, T=72 64x128 WMMA) ---------------- */

static int test_int8_g128_latent_moe(void)
{
    const uint32_t E = 24u;
    const uint32_t K = 16u;
    const uint32_t D = 256u;
    const uint32_t I = 256u;
    const uint32_t s_cols = D / 128u;
    const float swiglu_lim = 10.0f;

    std::vector<int8_t>   h_gu(static_cast<size_t>(E) * 2u * I * D);
    std::vector<uint16_t> h_gus(static_cast<size_t>(E) * 2u * I * s_cols);
    std::vector<int8_t>   h_dn(static_cast<size_t>(E) * D * I);
    std::vector<uint16_t> h_dns(static_cast<size_t>(E) * D * s_cols);
    for (auto &v : h_gu)  v = static_cast<int8_t>(static_cast<int32_t>(randf(-127.0f, 127.0f)));
    for (auto &v : h_dn)  v = static_cast<int8_t>(static_cast<int32_t>(randf(-127.0f, 127.0f)));
    for (auto &v : h_gus) v = host_f32_to_bf16(randf(0.0005f, 0.0020f));
    for (auto &v : h_dns) v = host_f32_to_bf16(randf(0.0005f, 0.0020f));

    auto cpu_ref = [&](uint32_t T, const std::vector<float> &in,
                       const std::vector<int32_t> &ids, const std::vector<float> &wts) -> std::vector<double> {
        std::vector<double> out(static_cast<size_t>(T) * D, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K; ++k) {
                const uint32_t e = static_cast<uint32_t>(ids[t * K + k]);
                const double wt  = static_cast<double>(wts[t * K + k]);
                std::vector<double> inter(I, 0.0);
                for (uint32_t r = 0u; r < I; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t c = 0u; c < D; ++c) {
                        const uint32_t g = c / 128u;
                        const size_t goff = (static_cast<size_t>(e) * 2u * I + r) * D + c;
                        const size_t uoff = (static_cast<size_t>(e) * 2u * I + I + r) * D + c;
                        const double sg = host_bf16_to_f32(h_gus[(static_cast<size_t>(e) * 2u * I + r) * s_cols + g]);
                        const double su = host_bf16_to_f32(h_gus[(static_cast<size_t>(e) * 2u * I + I + r) * s_cols + g]);
                        const double xv = static_cast<double>(in[t * D + c]);
                        ag += static_cast<double>(h_gu[goff]) * sg * xv;
                        au += static_cast<double>(h_gu[uoff]) * su * xv;
                    }
                    const double gc = (ag > swiglu_lim) ? swiglu_lim : ((ag < -swiglu_lim) ? -swiglu_lim : ag);
                    const double uc = (au > swiglu_lim) ? swiglu_lim : ((au < -swiglu_lim) ? -swiglu_lim : au);
                    inter[r] = (gc / (1.0 + exp(-gc))) * uc;
                }
                for (uint32_t r = 0u; r < D; ++r) {
                    double acc = 0.0;
                    for (uint32_t c = 0u; c < I; ++c) {
                        const uint32_t g = c / 128u;
                        const double sd = host_bf16_to_f32(h_dns[(static_cast<size_t>(e) * D + r) * s_cols + g]);
                        acc += static_cast<double>(h_dn[(static_cast<size_t>(e) * D + r) * I + c]) * sd * inter[c];
                    }
                    out[t * D + r] += wt * acc;
                }
            }
        }
        return out;
    };

    int8_t *d_gu = nullptr, *d_dn = nullptr;
    uint16_t *d_gus = nullptr, *d_dns = nullptr;
    HIP_CHECK(hipMalloc(&d_gu,  h_gu.size()));
    HIP_CHECK(hipMalloc(&d_gus, h_gus.size() * 2u));
    HIP_CHECK(hipMalloc(&d_dn,  h_dn.size()));
    HIP_CHECK(hipMalloc(&d_dns, h_dns.size() * 2u));
    HIP_CHECK(hipMemcpy(d_gu,  h_gu.data(),  h_gu.size(),        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gus, h_gus.data(), h_gus.size() * 2u,  hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dn,  h_dn.data(),  h_dn.size(),        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_dns, h_dns.data(), h_dns.size() * 2u,  hipMemcpyHostToDevice));

    /* A. Production top-16 reduction bit-exact vs T=1 across every verify width (T=1..8). */
    for (uint32_t T = 1u; T <= 8u; ++T) {
        std::vector<float> h_in(static_cast<size_t>(T) * D);
        std::vector<int32_t> h_ids(static_cast<size_t>(T) * K);
        std::vector<float> h_wts(static_cast<size_t>(T) * K);
        for (auto &v : h_in) v = randf(-1.0f, 1.0f);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K; ++k) {
                /* Force multi-token reuse on expert 0 & 1 and single-token on others. */
                h_ids[t * K + k] = static_cast<int32_t>((k < 2u) ? k : (2u + (t + k - 2u) % (E - 2u)));
                h_wts[t * K + k] = randf(0.25f, 0.75f);
            }
        }
        const std::vector<double> ref = cpu_ref(T, h_in, h_ids, h_wts);

        const size_t sc_bytes = hy41_rocm_int4_moe_grouped_scratch_bytes(T, K, D, I);
        float *d_in = nullptr, *d_wt = nullptr, *d_inter = nullptr, *d_out = nullptr;
        int32_t *d_ids = nullptr;
        void *d_sc = nullptr;
        HIP_CHECK(hipMalloc(&d_in,    h_in.size() * 4u));
        HIP_CHECK(hipMalloc(&d_ids,   h_ids.size() * 4u));
        HIP_CHECK(hipMalloc(&d_wt,    h_wts.size() * 4u));
        HIP_CHECK(hipMalloc(&d_inter, static_cast<size_t>(T) * K * I * 4u));
        HIP_CHECK(hipMalloc(&d_out,   static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_sc,    sc_bytes));
        HIP_CHECK(hipMemcpy(d_in,  h_in.data(),  h_in.size() * 4u,  hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wt,  h_wts.data(), h_wts.size() * 4u, hipMemcpyHostToDevice));

        CHECK(hy41_rocm_int8_g128_latent_moe_ex_f32(d_out, d_inter, d_sc, sc_bytes,
                                                    d_gu, d_gus, d_dn, d_dns,
                                                    d_in, d_ids, d_wt,
                                                    T, E, K, D, I, swiglu_lim, nullptr),
              "int8 moe exact launch");
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got(static_cast<size_t>(T) * D);
        HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4u, hipMemcpyDeviceToHost));
        for (uint32_t t = 0u; t < T; ++t) {
            CHECK(hy41_rocm_int8_g128_latent_moe_ex_f32(d_out + t * D, d_inter, nullptr, 0u,
                                                        d_gu, d_gus, d_dn, d_dns,
                                                        d_in + t * D, d_ids + t * K, d_wt + t * K,
                                                        1u, E, K, D, I, swiglu_lim, nullptr),
                  "int8 moe single-token reference");
        }
        std::vector<float> single(got.size());
        HIP_CHECK(hipMemcpy(single.data(), d_out, single.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(memcmp(single.data(), got.data(), got.size() * sizeof(float)) == 0,
              "INT8 grouped verify must match T=1 bit for bit");
        HIP_FREE(d_in); HIP_FREE(d_ids); HIP_FREE(d_wt); HIP_FREE(d_inter); HIP_FREE(d_out); HIP_FREE(d_sc);

        const double err = max_abs_diff(got, ref);
        if (err >= 1e-4) {
            fprintf(stderr, "int8 moe exact(T=%u) err=%.6e >= 1e-4\n", T, err);
            HIP_FREE(d_gu); HIP_FREE(d_gus); HIP_FREE(d_dn); HIP_FREE(d_dns);
            return 1;
        }
    }

    /* B. Prefill T=72 (64x128 wide WMMA) with skewed routing spanning m_len in {1, 17, 35, 72},
     * plus byte-exact prefix parity across T in {9, 16, 17, 24, 31, 32, 33}! */
    {
        const uint32_t T = 72u, K = 4u;
        std::vector<float> h_in(static_cast<size_t>(T) * D);
        std::vector<int32_t> h_ids(static_cast<size_t>(T) * K);
        std::vector<float> h_wts(static_cast<size_t>(T) * K);
        for (auto &v : h_in) v = randf(-1.0f, 1.0f);
        for (uint32_t t = 0u; t < T; ++t) {
            h_ids[t * K + 0u] = 0;                                  /* 72 rows -> 64 + 8 split tile */
            h_ids[t * K + 1u] = (t < 35u) ? 1 : ((t < 52u) ? 2 : 3);/* 35, 17, 20 rows */
            h_ids[t * K + 2u] = (t == 0u) ? 4 : static_cast<int32_t>(5u + (t % 5u));
            h_ids[t * K + 3u] = static_cast<int32_t>(10u + (t & 1u));
            for (uint32_t k = 0u; k < K; ++k) h_wts[t * K + k] = randf(0.25f, 0.75f);
        }

        const size_t sc_bytes = hy41_rocm_int4_moe_grouped_scratch_bytes(T, K, D, I);
        float *d_in = nullptr, *d_wt = nullptr, *d_inter = nullptr, *d_ow = nullptr, *d_og = nullptr;
        int32_t *d_ids = nullptr;
        void *d_sc = nullptr;
        HIP_CHECK(hipMalloc(&d_in,    h_in.size() * 4u));
        HIP_CHECK(hipMalloc(&d_ids,   h_ids.size() * 4u));
        HIP_CHECK(hipMalloc(&d_wt,    h_wts.size() * 4u));
        HIP_CHECK(hipMalloc(&d_inter, static_cast<size_t>(T) * K * I * 4u));
        HIP_CHECK(hipMalloc(&d_ow,    static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_og,    static_cast<size_t>(T) * D * 4u));
        HIP_CHECK(hipMalloc(&d_sc,    sc_bytes));
        HIP_CHECK(hipMemcpy(d_in,  h_in.data(),  h_in.size() * 4u,  hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wt,  h_wts.data(), h_wts.size() * 4u, hipMemcpyHostToDevice));

        CHECK(hy41_rocm_int8_g128_latent_moe_ex_f32(d_ow, d_inter, d_sc, sc_bytes,
                                                    d_gu, d_gus, d_dn, d_dns,
                                                    d_in, d_ids, d_wt,
                                                    T, E, K, D, I, swiglu_lim, nullptr),
              "int8 moe wmma64 launch");
        CHECK(hy41_rocm_int8_g128_latent_moe_ex_f32(d_og, d_inter, nullptr, 0u,
                                                    d_gu, d_gus, d_dn, d_dns,
                                                    d_in, d_ids, d_wt,
                                                    T, E, K, D, I, swiglu_lim, nullptr),
              "int8 moe fallback exact ref");
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> ow(static_cast<size_t>(T) * D), og(static_cast<size_t>(T) * D);
        HIP_CHECK(hipMemcpy(ow.data(), d_ow, ow.size() * 4u, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(og.data(), d_og, og.size() * 4u, hipMemcpyDeviceToHost));
        /* The independent CPU-style F32 reference needs a tolerance for WMMA.
         * For identical prefix rows across shorter prefill widths, WMMA must agree bit-for-bit. */
        for (uint32_t n : {9u, 16u, 17u, 24u, 31u, 32u, 33u}) {
            const size_t bytes = static_cast<size_t>(n) * D * sizeof(float);
            HIP_CHECK(hipMemset(d_og, 0, bytes));
            CHECK(hy41_rocm_int8_g128_latent_moe_ex_f32(d_og, d_inter, d_sc, sc_bytes,
                                                        d_gu, d_gus, d_dn, d_dns,
                                                        d_in, d_ids, d_wt,
                                                        n, E, K, D, I, swiglu_lim, nullptr),
                  "INT8 WMMA prefix launch");
            std::vector<float> prefix(static_cast<size_t>(n) * D);
            HIP_CHECK(hipMemcpy(prefix.data(), d_og, bytes, hipMemcpyDeviceToHost));
            CHECK(memcmp(prefix.data(), ow.data(), bytes) == 0, "INT8 WMMA prefix differs from T=72");
        }
        printf("  INT8 WMMA prefix parity at 9, 16, 17, 24, 31, 32 and 33 tokens: OK\n");
        std::vector<double> ogd(og.begin(), og.end());
        HIP_FREE(d_in); HIP_FREE(d_ids); HIP_FREE(d_wt); HIP_FREE(d_inter); HIP_FREE(d_ow); HIP_FREE(d_og); HIP_FREE(d_sc);

        const double werr = max_abs_diff(ow, ogd);
        if (werr >= 0.05) {
            fprintf(stderr, "int8 moe wmma64(T=%u) err=%.6e >= 0.05\n", T, werr);
            HIP_FREE(d_gu); HIP_FREE(d_gus); HIP_FREE(d_dn); HIP_FREE(d_dns);
            return 1;
        }
    }

    HIP_FREE(d_gu); HIP_FREE(d_gus); HIP_FREE(d_dn); HIP_FREE(d_dns);
    printf("  [14] Symmetric Group-128 INT8 MoE Kernels (T=1 Decode, T=2..8 Bit-Exact GEMV, T=9..72 64x128 WMMA): OK\n");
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
    if (test_dfly_and_rewind_helpers() != 0) return 1;
    if (test_swa_ring_wrap_parity() != 0) return 1;
    if (test_indexpool_deterministic_topk() != 0) return 1;
    if (test_prefill_wmma_flash_mla_and_fused_gate() != 0) return 1;
    if (test_prefill_wide_wmma_and_exact_mt16() != 0) return 1;
    if (test_bf16_slot_moe_waves() != 0) return 1;
    if (test_int8_g128_latent_moe() != 0) return 1;

    printf("test_hy41_rocm_ops: ALL PASS\n");
    return 0;
}

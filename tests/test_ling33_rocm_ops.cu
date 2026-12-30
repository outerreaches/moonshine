#include "ling33_rocm_ops.h"
#include "ling33_architecture.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t host_f32_to_bf16(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

static float host_bf16_to_f32(uint16_t h)
{
    uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float host_fp8_to_f32(uint8_t c)
{
    float s = (c & 0x80u) ? -1.0f : 1.0f;
    uint32_t e = (c >> 3u) & 0x0Fu;
    uint32_t m = c & 0x07u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) return s * (static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, -6);
    return s * (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, static_cast<int>(e) - 7);
}

static float prng(uint64_t &st)
{
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<float>((st >> 40u) & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * 2.0f - 1.0f;
}

static void check_hip(hipError_t e, const char *msg)
{
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", msg, hipGetErrorString(e));
        std::exit(1);
    }
}

static void free_hip(void *p) { check_hip(hipFree(p), "hipFree"); }

static void test_fp8_gemv_mt_wmma()
{
    uint64_t rng = 12345;
    const uint32_t rows = 576u, cols = 512u; /* tests non-128-multiple rows like kv_a_proj_with_mqa! */
    const uint32_t sc_r = (rows + 127u) / 128u;
    const uint32_t sc_c = (cols + 127u) / 128u;

    std::vector<uint8_t> w(rows * cols);
    for (auto &v : w) {
        uint8_t c = static_cast<uint8_t>((rng = rng * 6364136223846793005ULL + 1ULL) >> 56u);
        if ((c & 0x7Fu) == 0x7Fu) c = 0x38u;
        v = c;
    }
    std::vector<float> sc(sc_r * sc_c);
    for (auto &v : sc) v = 0.005f + 0.02f * std::fabs(prng(rng));

    uint8_t *d_w = nullptr;
    float *d_sc = nullptr;
    check_hip(hipMalloc(&d_w, w.size()), "malloc w");
    check_hip(hipMalloc(&d_sc, sc.size() * 4), "malloc sc");
    check_hip(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice), "copy w");
    check_hip(hipMemcpy(d_sc, sc.data(), sc.size() * 4, hipMemcpyHostToDevice), "copy sc");

    for (uint32_t T : { 1u, 5u, 17u }) {
        std::vector<float> x(T * cols), y(T * rows), ref(T * rows, 0.0f);
        for (auto &v : x) v = prng(rng) * 0.25f;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t r = 0u; r < rows; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) {
                    acc += static_cast<double>(host_fp8_to_f32(w[r * cols + c])) *
                           static_cast<double>(sc[(r / 128u) * sc_c + (c / 128u)]) *
                           static_cast<double>(x[t * cols + c]);
                }
                ref[t * rows + r] = static_cast<float>(acc);
            }
        }
        float *d_x = nullptr, *d_y = nullptr;
        check_hip(hipMalloc(&d_x, x.size() * 4), "malloc x");
        check_hip(hipMalloc(&d_y, y.size() * 4), "malloc y");
        check_hip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice), "copy x");
        assert(ling33_rocm_fp8_matmul_f32(d_y, d_w, d_sc, d_x, T, rows, cols, nullptr));
        check_hip(hipDeviceSynchronize(), "sync fp8");
        check_hip(hipMemcpy(y.data(), d_y, y.size() * 4, hipMemcpyDeviceToHost), "copy y");
        free_hip(d_x);
        free_hip(d_y);

        double num = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        for (size_t i = 0; i < y.size(); ++i) {
            num += static_cast<double>(y[i]) * ref[i];
            na  += static_cast<double>(y[i]) * y[i];
            nb  += static_cast<double>(ref[i]) * ref[i];
            max_err = std::max(max_err, std::fabs(static_cast<double>(y[i]) - static_cast<double>(ref[i])));
        }
        const double cos = num / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
        std::printf("  FP8 matmul T=%2u (576x512): cos=%.7f max_err=%.5f\n", T, cos, max_err);
        assert(cos > (T >= 9u ? 0.9999 : 0.999999));
        if (T < 9u) assert(max_err < 1e-4);
    }
    free_hip(d_w);
    free_hip(d_sc);
}

static void test_kda_pipeline()
{
    uint64_t rng = 99999;
    const uint32_t T = 6u, H = 4u, D = 128u, C = H * D;
    std::vector<float> q(T * C), k(T * C), v(T * C), f(T * C), beta(T * H), A_log(H), dt_bias(C), g_out(T * C);
    std::vector<uint16_t> qw(C * 4), ow(D);
    for (auto &x : q) x = prng(rng);
    for (auto &x : k) x = prng(rng);
    for (auto &x : v) x = prng(rng);
    for (auto &x : f) x = prng(rng);
    for (auto &x : beta) x = prng(rng);
    for (auto &x : A_log) x = 0.2f * prng(rng);
    for (auto &x : dt_bias) x = 0.5f * prng(rng);
    for (auto &x : g_out) x = prng(rng);
    for (auto &x : qw) x = host_f32_to_bf16(0.5f * prng(rng));
    for (auto &x : ow) x = host_f32_to_bf16(0.8f + 0.2f * prng(rng));

    std::vector<float> conv_ref(T * C), conv_st(3 * C, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t c = 0u; c < C; ++c) {
            float x = q[t * C + c];
            float y = host_bf16_to_f32(qw[c * 4 + 0]) * conv_st[0 * C + c] +
                      host_bf16_to_f32(qw[c * 4 + 1]) * conv_st[1 * C + c] +
                      host_bf16_to_f32(qw[c * 4 + 2]) * conv_st[2 * C + c] +
                      host_bf16_to_f32(qw[c * 4 + 3]) * x;
            conv_ref[t * C + c] = y / (1.0f + std::exp(-y));
            conv_st[0 * C + c] = conv_st[1 * C + c];
            conv_st[1 * C + c] = conv_st[2 * C + c];
            conv_st[2 * C + c] = x;
        }
    }

    std::vector<float> state_ref(H * D * D, 0.0f), rec_ref(T * C), final_ref(T * C);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t h = 0u; h < H; ++h) {
            const size_t base = t * C + h * D;
            double qn = 0.0, kn = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                qn += static_cast<double>(conv_ref[base + d]) * conv_ref[base + d];
                kn += static_cast<double>(k[base + d]) * k[base + d];
            }
            float qv[128], kv[128], dec[128];
            const float expA = std::exp(A_log[h]);
            const float bval = 1.0f / (1.0f + std::exp(-beta[t * H + h]));
            for (uint32_t d = 0u; d < D; ++d) {
                qv[d] = conv_ref[base + d] / std::sqrt(static_cast<float>(qn) + 1e-6f) / std::sqrt(128.0f);
                kv[d] = k[base + d] / std::sqrt(static_cast<float>(kn) + 1e-6f);
                float gk = -5.0f / (1.0f + std::exp(-expA * (f[base + d] + dt_bias[h * D + d])));
                dec[d] = std::exp(gk);
            }
            for (uint32_t vi = 0u; vi < D; ++vi) {
                float *sr = &state_ref[(h * D + vi) * D];
                double pred = 0.0;
                for (uint32_t ki = 0u; ki < D; ++ki) { sr[ki] *= dec[ki]; pred += sr[ki] * kv[ki]; }
                float delta = bval * (v[base + vi] - static_cast<float>(pred));
                double o = 0.0;
                for (uint32_t ki = 0u; ki < D; ++ki) { sr[ki] += delta * kv[ki]; o += sr[ki] * qv[ki]; }
                rec_ref[base + vi] = static_cast<float>(o);
            }
            double osq = 0.0;
            for (uint32_t d = 0u; d < D; ++d) osq += rec_ref[base + d] * rec_ref[base + d];
            float rstd = 1.0f / std::sqrt(static_cast<float>(osq) / D + 1e-6f);
            for (uint32_t d = 0u; d < D; ++d) {
                float sig = 1.0f / (1.0f + std::exp(-g_out[base + d]));
                final_ref[base + d] = rec_ref[base + d] * rstd * host_bf16_to_f32(ow[d]) * sig;
            }
        }
    }

    float *dq, *dqc, *dcs, *dk, *dv, *df, *db, *dA, *ddt, *dst, *do1, *do2, *dg;
    uint16_t *dqw, *dow;
    check_hip(hipMalloc(&dq, q.size() * 4), "dq");
    check_hip(hipMalloc(&dqc, q.size() * 4), "dqc");
    check_hip(hipMalloc(&dcs, 3 * C * 4), "dcs");
    check_hip(hipMemset(dcs, 0, 3 * C * 4), "zcs");
    check_hip(hipMalloc(&dk, k.size() * 4), "dk");
    check_hip(hipMalloc(&dv, v.size() * 4), "dv");
    check_hip(hipMalloc(&df, f.size() * 4), "df");
    check_hip(hipMalloc(&db, beta.size() * 4), "db");
    check_hip(hipMalloc(&dA, A_log.size() * 4), "dA");
    check_hip(hipMalloc(&ddt, dt_bias.size() * 4), "ddt");
    check_hip(hipMalloc(&dst, state_ref.size() * 4), "dst");
    check_hip(hipMemset(dst, 0, state_ref.size() * 4), "zst");
    check_hip(hipMalloc(&do1, q.size() * 4), "do1");
    check_hip(hipMalloc(&do2, q.size() * 4), "do2");
    check_hip(hipMalloc(&dg, g_out.size() * 4), "dg");
    check_hip(hipMalloc(&dqw, qw.size() * 2), "dqw");
    check_hip(hipMalloc(&dow, ow.size() * 2), "dow");

    check_hip(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(dk, k.data(), k.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(df, f.data(), f.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(db, beta.data(), beta.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(dA, A_log.data(), A_log.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(ddt, dt_bias.data(), dt_bias.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(dg, g_out.data(), g_out.size() * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(dqw, qw.data(), qw.size() * 2, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(dow, ow.data(), ow.size() * 2, hipMemcpyHostToDevice), "cp");

    assert(ling33_rocm_kda_conv1d_silu_f32(dqc, dcs, dq, dqw, T, C, nullptr));
    assert(ling33_rocm_kda_recurrent_f32(do1, dst, dqc, dk, dv, df, db, dA, ddt, T, H, D, -5.0f, nullptr));
    assert(ling33_rocm_kda_o_norm_sigmoid_f32(do2, do1, dg, dow, T, H, D, 1e-6f, nullptr));
    check_hip(hipDeviceSynchronize(), "sync kda");

    std::vector<float> got(T * C);
    check_hip(hipMemcpy(got.data(), do2, got.size() * 4, hipMemcpyDeviceToHost), "cp got");
    double max_err = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - static_cast<double>(final_ref[i])));
    }
    std::printf("  KDA conv1d+recurrent(-5.0)+o_norm(sigmoid) T=%u: max_err=%.7f\n", T, max_err);
    assert(max_err < 1e-5);

    free_hip(dq); free_hip(dqc); free_hip(dcs); free_hip(dk); free_hip(dv); free_hip(df);
    free_hip(db); free_hip(dA); free_hip(ddt); free_hip(dst); free_hip(do1); free_hip(do2);
    free_hip(dg); free_hip(dqw); free_hip(dow);
}

static void test_mla_and_csa_sparse()
{
    uint64_t rng = 314159;
    /* Test CSA block pooling + top-512 selection at > 2052 tokens (2,203 tokens = 550 complete blocks + 3 tail!) */
    const uint32_t total_tok = 2203u;
    const uint32_t n_blocks  = total_tok / 4u; /* 550 complete blocks */
    std::vector<float> raw_wk(n_blocks * 4u * 128u), raw_wkg(n_blocks * 4u * 128u);
    std::vector<uint16_t> ape(4u * 128u), ln_w(128u), ln_b(128u);
    for (auto &x : raw_wk) x = prng(rng) * 0.5f;
    for (auto &x : raw_wkg) x = prng(rng) * 0.5f;
    for (auto &x : ape) x = host_f32_to_bf16(0.1f * prng(rng));
    for (auto &x : ln_w) x = host_f32_to_bf16(0.9f + 0.1f * prng(rng));
    for (auto &x : ln_b) x = host_f32_to_bf16(0.05f * prng(rng));

    uint16_t *d_csa = nullptr, *d_ape = nullptr, *d_lw = nullptr, *d_lb = nullptr;
    float *d_wk = nullptr, *d_wkg = nullptr;
    check_hip(hipMalloc(&d_csa, n_blocks * 128u * 2u), "d_csa");
    check_hip(hipMalloc(&d_wk, raw_wk.size() * 4u), "d_wk");
    check_hip(hipMalloc(&d_wkg, raw_wkg.size() * 4u), "d_wkg");
    check_hip(hipMalloc(&d_ape, ape.size() * 2u), "d_ape");
    check_hip(hipMalloc(&d_lw, ln_w.size() * 2u), "d_lw");
    check_hip(hipMalloc(&d_lb, ln_b.size() * 2u), "d_lb");
    check_hip(hipMemcpy(d_wk, raw_wk.data(), raw_wk.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_wkg, raw_wkg.data(), raw_wkg.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_ape, ape.data(), ape.size() * 2u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_lw, ln_w.data(), ln_w.size() * 2u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_lb, ln_b.data(), ln_b.size() * 2u, hipMemcpyHostToDevice), "cp");

    assert(ling33_rocm_csa_pool_blocks(d_csa, d_wk, d_wkg, d_ape, d_lw, d_lb,
                                       n_blocks, 0u, 1e-6f, 20000000.0f, nullptr));
    check_hip(hipDeviceSynchronize(), "sync pool");
    std::vector<uint16_t> csa_host(n_blocks * 128u);
    check_hip(hipMemcpy(csa_host.data(), d_csa, csa_host.size() * 2u, hipMemcpyDeviceToHost), "cp csa");

    /* Check block 0 pooled + LayerNorm + RoPE (pos=0 -> cos=1, sin=0) against CPU */
    std::vector<float> p0(128u);
    for (uint32_t d = 0u; d < 128u; ++d) {
        float g[4], mx = -1e30f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            g[j] = raw_wkg[j * 128u + d] + host_bf16_to_f32(ape[j * 128u + d]);
            mx = std::max(mx, g[j]);
        }
        float es = 0.0f, acc = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) { float e = std::exp(g[j] - mx); es += e; acc += raw_wk[j * 128u + d] * e; }
        p0[d] = host_bf16_to_f32(host_f32_to_bf16(acc / es));
    }
    double mean = 0.0, var = 0.0;
    for (float v : p0) mean += v;
    mean /= 128.0;
    for (float v : p0) var += (v - mean) * (v - mean);
    var /= 128.0;
    for (uint32_t d = 0u; d < 128u; ++d) {
        float exp_v = static_cast<float>((p0[d] - mean) / std::sqrt(var + 1e-6)) * host_bf16_to_f32(ln_w[d]) + host_bf16_to_f32(ln_b[d]);
        float got_v = host_bf16_to_f32(csa_host[d]);
        assert(std::fabs(got_v - host_bf16_to_f32(host_f32_to_bf16(exp_v))) <= 0.02f);
    }

    /* Test CSA top-512 selection at pos = 2202 (550 complete blocks -> top 512 sorted ascending!) */
    std::vector<float> q_idx(32u * 128u), wt(32u);
    for (auto &x : q_idx) x = prng(rng);
    for (auto &x : wt) x = std::fabs(prng(rng));
    float *d_qi = nullptr, *d_wt = nullptr;
    int32_t *d_topb = nullptr;
    uint32_t *d_topc = nullptr;
    check_hip(hipMalloc(&d_qi, q_idx.size() * 4u), "qi");
    check_hip(hipMalloc(&d_wt, wt.size() * 4u), "wt");
    check_hip(hipMalloc(&d_topb, 512u * 4u), "topb");
    check_hip(hipMalloc(&d_topc, 4u), "topc");
    check_hip(hipMemcpy(d_qi, q_idx.data(), q_idx.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_wt, wt.data(), wt.size() * 4u, hipMemcpyHostToDevice), "cp");
    assert(ling33_rocm_csa_select_blocks(d_topb, d_topc, d_qi, d_wt, d_csa, 1u, total_tok - 1u, nullptr));
    check_hip(hipDeviceSynchronize(), "sync select");

    uint32_t got_cnt = 0u;
    std::vector<int32_t> got_blks(512u);
    check_hip(hipMemcpy(&got_cnt, d_topc, 4u, hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(got_blks.data(), d_topb, 512u * 4u, hipMemcpyDeviceToHost), "cp");
    assert(got_cnt == 512u);
    for (uint32_t i = 1u; i < 512u; ++i) assert(got_blks[i] > got_blks[i - 1u]);

    /* Compare selected set against CPU reference */
    std::vector<std::pair<float, int32_t>> cpu_sc(n_blocks);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        double s = 0.0;
        for (uint32_t h = 0u; h < 32u; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0u; d < 128u; ++d) {
                dot += static_cast<double>(q_idx[h * 128u + d]) * host_bf16_to_f32(csa_host[b * 128u + d]);
            }
            if (dot > 0.0) s += dot * wt[h];
        }
        cpu_sc[b] = { static_cast<float>(s), static_cast<int32_t>(b) };
    }
    std::sort(cpu_sc.begin(), cpu_sc.end(), [](auto a, auto b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::vector<int32_t> ref_blks(512u);
    for (uint32_t i = 0u; i < 512u; ++i) ref_blks[i] = cpu_sc[i].second;
    std::sort(ref_blks.begin(), ref_blks.end());
    uint32_t match = 0u;
    for (uint32_t i = 0u; i < 512u; ++i) if (got_blks[i] == ref_blks[i]) ++match;
    std::printf("  CSA pool(550 blks) + top-512 select (@pos=2202): %u/512 exact ascending blocks\n", match);
    assert(match == 512u);

    free_hip(d_csa); free_hip(d_wk); free_hip(d_wkg); free_hip(d_ape); free_hip(d_lw); free_hip(d_lb);
    free_hip(d_qi); free_hip(d_wt); free_hip(d_topb); free_hip(d_topc);
}

static void test_router_and_swiglu()
{
    uint64_t rng = 777;
    std::vector<float> logits(512), bias(512);
    for (auto &x : logits) x = prng(rng) * 3.0f;
    for (auto &x : bias) x = prng(rng) * 0.5f;

    float sc[512], bsc[512], gsc[8];
    for (int i = 0; i < 512; ++i) {
        sc[i]  = 1.0f / (1.0f + std::exp(-logits[i]));
        bsc[i] = sc[i] + bias[i];
    }
    for (int g = 0; g < 8; ++g) {
        std::vector<float> v(bsc + g * 64, bsc + (g + 1) * 64);
        std::sort(v.begin(), v.end(), std::greater<float>());
        gsc[g] = v[0] + v[1];
    }
    std::vector<int> gidx = { 0, 1, 2, 3, 4, 5, 6, 7 };
    std::sort(gidx.begin(), gidx.end(), [&](int a, int b) { return gsc[a] > gsc[b]; });
    bool keep[8] = {};
    for (int i = 0; i < 4; ++i) keep[gidx[i]] = true;
    std::vector<std::pair<float, uint32_t>> cands;
    for (int g = 0; g < 8; ++g) if (keep[g]) for (int j = 0; j < 64; ++j) cands.push_back({ bsc[g * 64 + j], static_cast<uint32_t>(g * 64 + j) });
    std::sort(cands.begin(), cands.end(), [](auto a, auto b) { return a.first > b.first; });
    float wsum = 0.0f;
    for (int k = 0; k < 8; ++k) wsum += sc[cands[k].second];

    float *dl, *db, *dwt;
    uint32_t *didx;
    check_hip(hipMalloc(&dl, 512 * 4), "dl");
    check_hip(hipMalloc(&db, 512 * 4), "db");
    check_hip(hipMalloc(&didx, 8 * 4), "didx");
    check_hip(hipMalloc(&dwt, 8 * 4), "dwt");
    check_hip(hipMemcpy(dl, logits.data(), 512 * 4, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(db, bias.data(), 512 * 4, hipMemcpyHostToDevice), "cp");
    assert(ling33_rocm_moe_route_f32(didx, dwt, dl, db, 1u, 2.5f, nullptr));
    check_hip(hipDeviceSynchronize(), "sync route");

    uint32_t got_idx[8];
    float got_wt[8];
    check_hip(hipMemcpy(got_idx, didx, 8 * 4, hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(got_wt, dwt, 8 * 4, hipMemcpyDeviceToHost), "cp");
    for (int k = 0; k < 8; ++k) {
        assert(got_idx[k] == cands[k].second);
        float exp_w = sc[cands[k].second] / (wsum + 1e-20f) * 2.5f;
        assert(std::fabs(got_wt[k] - exp_w) < 1e-6f);
    }
    std::printf("  Group-limited top-8 MoE router: 8/8 exact indices & weights\n");
    free_hip(dl); free_hip(db); free_hip(didx); free_hip(dwt);

    /* SwiGLU clamp test (limit=10.0 for L64..71) */
    std::vector<float> g_in = { 25.0f, -5.0f, 3.0f, 12.0f };
    std::vector<float> u_in = { 20.0f, -15.0f, 4.0f, -12.0f };
    std::vector<float> o_got(4);
    float *dg, *du, *dout;
    check_hip(hipMalloc(&dg, 16), "dg");
    check_hip(hipMalloc(&du, 16), "du");
    check_hip(hipMalloc(&dout, 16), "dout");
    check_hip(hipMemcpy(dg, g_in.data(), 16, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(du, u_in.data(), 16, hipMemcpyHostToDevice), "cp");
    assert(ling33_rocm_swiglu_f32(dout, dg, du, 1u, 4u, 10.0f, nullptr));
    check_hip(hipDeviceSynchronize(), "sync swiglu");
    check_hip(hipMemcpy(o_got.data(), dout, 16, hipMemcpyDeviceToHost), "cp");
    for (int i = 0; i < 4; ++i) {
        float g = std::min(g_in[i] / (1.0f + std::exp(-g_in[i])), 10.0f);
        float u = std::max(-10.0f, std::min(10.0f, u_in[i]));
        assert(std::fabs(o_got[i] - g * u) < 1e-5f);
    }
    std::printf("  SwiGLU clamp (limit=10.0): 4/4 exact\n");
    free_hip(dg); free_hip(du); free_hip(dout);
}

static void test_mxfp4_gemv()
{
    static const float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    uint64_t rng = 424242;
    const uint32_t rows = 128u, cols = 512u;
    const uint32_t nblk = cols / 32u;
    std::vector<uint8_t> w(rows * nblk * 17u);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t b = 0u; b < nblk; ++b) {
            uint8_t *bp = &w[(r * nblk + b) * 17u];
            bp[0] = static_cast<uint8_t>(115u + ((rng = rng * 6364136223846793005ULL + 1ULL) >> 61u)); /* E8M0 in [115..122], scale 2^-12..2^-5 */
            for (uint32_t j = 0u; j < 16u; ++j) {
                bp[1u + j] = static_cast<uint8_t>((rng = rng * 6364136223846793005ULL + 1ULL) >> 56u);
            }
        }
    }
    uint8_t *dw = nullptr;
    check_hip(hipMalloc(&dw, w.size()), "dw");
    check_hip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "cp w");
    for (uint32_t T : { 1u, 3u, 17u }) {
        std::vector<float> x(T * cols), y(T * rows), ref(T * rows, 0.0f);
        for (auto &v : x) v = prng(rng) * 0.2f;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t r = 0u; r < rows; ++r) {
                double acc = 0.0;
                for (uint32_t b = 0u; b < nblk; ++b) {
                    const uint8_t *bp = &w[(r * nblk + b) * 17u];
                    const double sc = std::ldexp(1.0, static_cast<int>(bp[0]) - 127);
                    double loc = 0.0;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t pk = bp[1u + j];
                        loc += static_cast<double>(kLut[pk & 0x0Fu]) * x[t * cols + b * 32u + j];
                        loc += static_cast<double>(kLut[pk >> 4u])   * x[t * cols + b * 32u + 16u + j];
                    }
                    acc += loc * sc;
                }
                ref[t * rows + r] = static_cast<float>(acc);
            }
        }
        float *dx = nullptr, *dy = nullptr;
        check_hip(hipMalloc(&dx, x.size() * 4u), "dx");
        check_hip(hipMalloc(&dy, y.size() * 4u), "dy");
        check_hip(hipMemcpy(dx, x.data(), x.size() * 4u, hipMemcpyHostToDevice), "cp x");
        assert(ling33_rocm_mxfp4_matmul_f32(dy, dw, dx, T, rows, cols, nullptr));
        check_hip(hipDeviceSynchronize(), "sync mxfp4");
        check_hip(hipMemcpy(y.data(), dy, y.size() * 4u, hipMemcpyDeviceToHost), "cp y");
        free_hip(dx); free_hip(dy);
        double num = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        for (size_t i = 0; i < y.size(); ++i) {
            num += static_cast<double>(y[i]) * ref[i];
            na  += static_cast<double>(y[i]) * y[i];
            nb  += static_cast<double>(ref[i]) * ref[i];
            max_err = std::max(max_err, std::fabs(static_cast<double>(y[i]) - static_cast<double>(ref[i])));
        }
        const double cos = num / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
        std::printf("  MXFP4 matmul T=%2u (128x512): cos=%.7f max_err=%.6f\n", T, cos, max_err);
        std::fflush(stdout);
        assert(cos > (T >= 9u ? 0.9999 : 0.999999));
        if (T < 9u) assert(max_err < 1e-4);
    }
    free_hip(dw);
}

static void host_rope_interleave(float *v, uint32_t pos, uint32_t rotary_dim, float theta)
{
    for (uint32_t p = 0u; p < rotary_dim / 2u; ++p) {
        const double inv = std::pow(static_cast<double>(theta), -static_cast<double>(2u * p) / static_cast<double>(rotary_dim));
        const double ang = static_cast<double>(pos) * inv;
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float xe = v[2u * p];
        const float xo = v[2u * p + 1u];
        v[2u * p]      = xe * cs - xo * sn;
        v[2u * p + 1u] = xo * cs + xe * sn;
    }
}

static void test_mla_full_absorb_attend_project()
{
    uint64_t rng = 271828;
    const uint32_t H = 64u, seq_len = 23u, T_q = 2u, pos0 = seq_len - T_q; /* 21, 22 -> 5 complete blks (0..4) + tail (20,21,22) */
    const float theta = 20000000.0f;
    const float scale = 1.0f / std::sqrt(192.0f);

    std::vector<float> latent(seq_len * 512u), k_rot(seq_len * 64u);
    std::vector<float> q_raw(T_q * H * 192u), g_raw(T_q * H);
    std::vector<uint16_t> w_kc(H * 128u * 512u), w_vc(H * 512u * 128u);
    for (auto &v : latent) v = prng(rng) * 0.25f;
    for (auto &v : k_rot)  v = prng(rng) * 0.25f;
    for (auto &v : q_raw)  v = prng(rng) * 0.25f;
    for (auto &v : g_raw)  v = prng(rng) * 1.5f;
    for (auto &v : w_kc)   v = host_f32_to_bf16(prng(rng) * 0.1f);
    for (auto &v : w_vc)   v = host_f32_to_bf16(prng(rng) * 0.1f);

    uint16_t *d_kv = nullptr, *d_wkc = nullptr, *d_wvc = nullptr;
    float *d_lat = nullptr, *d_krot = nullptr, *d_qraw = nullptr, *d_qfull = nullptr;
    float *d_ctx = nullptr, *d_out = nullptr, *d_g = nullptr;
    int32_t *d_topb = nullptr;
    uint32_t *d_topc = nullptr;
    check_hip(hipMalloc(&d_kv, seq_len * 576u * 2u), "kv");
    check_hip(hipMalloc(&d_wkc, w_kc.size() * 2u), "wkc");
    check_hip(hipMalloc(&d_wvc, w_vc.size() * 2u), "wvc");
    check_hip(hipMalloc(&d_lat, latent.size() * 4u), "lat");
    check_hip(hipMalloc(&d_krot, k_rot.size() * 4u), "krot");
    check_hip(hipMalloc(&d_qraw, q_raw.size() * 4u), "qraw");
    check_hip(hipMalloc(&d_qfull, T_q * H * 576u * 4u), "qfull");
    check_hip(hipMalloc(&d_ctx, T_q * H * 512u * 4u), "ctx");
    check_hip(hipMalloc(&d_out, T_q * H * 128u * 4u), "out");
    check_hip(hipMalloc(&d_g, g_raw.size() * 4u), "g");
    check_hip(hipMalloc(&d_topb, T_q * 512u * 4u), "topb");
    check_hip(hipMalloc(&d_topc, T_q * 4u), "topc");

    check_hip(hipMemcpy(d_wkc, w_kc.data(), w_kc.size() * 2u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_wvc, w_vc.data(), w_vc.size() * 2u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_lat, latent.data(), latent.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_krot, k_rot.data(), k_rot.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_qraw, q_raw.data(), q_raw.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_g, g_raw.data(), g_raw.size() * 4u, hipMemcpyHostToDevice), "cp");

    assert(ling33_rocm_mla_write_kv_cache(d_kv, d_lat, d_krot, seq_len, 0u, theta, nullptr));
    assert(ling33_rocm_mla_absorb_q_f32(d_qfull, d_qraw, d_wkc, T_q, pos0, theta, nullptr));

    /* Test BOTH dense (top_counts=0) and sparse (select blocks {1, 3} + incomplete tail [20..pos]) */
    std::vector<int32_t> host_topb(T_q * 512u, -1);
    host_topb[0 * 512u + 0] = 1; host_topb[0 * 512u + 1] = 3;
    host_topb[1 * 512u + 0] = 0; host_topb[1 * 512u + 1] = 2; host_topb[1 * 512u + 2] = 4;

    /* CPU reference KV table */
    std::vector<float> ref_kv(seq_len * 576u);
    for (uint32_t p = 0u; p < seq_len; ++p) {
        for (uint32_t i = 0u; i < 512u; ++i) ref_kv[p * 576u + i] = host_bf16_to_f32(host_f32_to_bf16(latent[p * 512u + i]));
        float kr[64];
        std::memcpy(kr, &k_rot[p * 64u], 64u * 4u);
        host_rope_interleave(kr, p, 64u, theta);
        for (uint32_t i = 0u; i < 64u; ++i) ref_kv[p * 576u + 512u + i] = host_bf16_to_f32(host_f32_to_bf16(kr[i]));
    }

    for (int sparse_mode = 0; sparse_mode < 2; ++sparse_mode) {
        std::vector<uint32_t> host_topc = sparse_mode ? std::vector<uint32_t>{ 2u, 3u } : std::vector<uint32_t>{ 0u, 0u };
        check_hip(hipMemcpy(d_topb, host_topb.data(), host_topb.size() * 4u, hipMemcpyHostToDevice), "cp");
        check_hip(hipMemcpy(d_topc, host_topc.data(), host_topc.size() * 4u, hipMemcpyHostToDevice), "cp");
        assert(ling33_rocm_mla_attend_f32(d_ctx, d_qfull, d_kv, d_topb, d_topc, T_q, pos0, scale, nullptr));
        assert(ling33_rocm_mla_project_v_gate_f32(d_out, d_ctx, d_wvc, d_g, T_q, nullptr));
        check_hip(hipDeviceSynchronize(), "sync mla");

        std::vector<float> got_out(T_q * H * 128u);
        check_hip(hipMemcpy(got_out.data(), d_out, got_out.size() * 4u, hipMemcpyDeviceToHost), "cp out");

        /* Check heads 0, 17, 63 against exact CPU reference */
        double max_err = 0.0;
        for (uint32_t t = 0u; t < T_q; ++t) {
            const uint32_t pos = pos0 + t;
            std::vector<uint32_t> vis;
            if (!sparse_mode) {
                for (uint32_t p = 0u; p <= pos; ++p) vis.push_back(p);
            } else {
                for (uint32_t b = 0u; b < host_topc[t]; ++b) {
                    const uint32_t blk = static_cast<uint32_t>(host_topb[t * 512u + b]);
                    for (uint32_t j = 0u; j < 4u; ++j) vis.push_back(blk * 4u + j);
                }
                const uint32_t tail_start = ((pos + 1u) / 4u) * 4u;
                for (uint32_t p = tail_start; p <= pos; ++p) vis.push_back(p);
            }
            for (uint32_t h : { 0u, 17u, 63u }) {
                float qf[576];
                const float *qr = &q_raw[(t * H + h) * 192u];
                for (uint32_t r = 0u; r < 512u; ++r) {
                    double a = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        a += static_cast<double>(qr[d]) * host_bf16_to_f32(w_kc[(h * 128u + d) * 512u + r]);
                    }
                    qf[r] = static_cast<float>(a);
                }
                std::memcpy(qf + 512u, qr + 128u, 64u * 4u);
                host_rope_interleave(qf + 512u, pos, 64u, theta);

                std::vector<double> sc(vis.size());
                double mx = -1e300;
                for (size_t ki = 0; ki < vis.size(); ++ki) {
                    double dot = 0.0;
                    const float *kr = &ref_kv[vis[ki] * 576u];
                    for (uint32_t i = 0u; i < 576u; ++i) dot += static_cast<double>(qf[i]) * kr[i];
                    sc[ki] = dot * scale;
                    if (sc[ki] > mx) mx = sc[ki];
                }
                double es = 0.0;
                std::vector<double> ctx(512u, 0.0);
                for (size_t ki = 0; ki < vis.size(); ++ki) {
                    double w = std::exp(sc[ki] - mx);
                    es += w;
                    const float *kr = &ref_kv[vis[ki] * 576u];
                    for (uint32_t r = 0u; r < 512u; ++r) ctx[r] += w * kr[r];
                }
                for (uint32_t r = 0u; r < 512u; ++r) ctx[r] /= es;

                const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(g_raw[t * H + h])));
                for (uint32_t d = 0u; d < 128u; ++d) {
                    double o = 0.0;
                    for (uint32_t r = 0u; r < 512u; ++r) o += ctx[r] * host_bf16_to_f32(w_vc[(h * 512u + r) * 128u + d]);
                    const double exp_v = o * gate;
                    const double got_v = got_out[(t * H + h) * 128u + d];
                    max_err = std::max(max_err, std::fabs(got_v - exp_v));
                }
            }
        }
        std::printf("  MLA absorb+KV+attend(%s)+w_vc*sigmoid_gate: max_err=%.7f\n",
                    sparse_mode ? "CSA-sparse" : "dense", max_err);
        assert(max_err < 1e-4);
    }

    /* Single-visible-token edge case (n_keys=1, full4=0, exercises trailing-key path only) */
    {
        assert(ling33_rocm_mla_absorb_q_f32(d_qfull, d_qraw, d_wkc, 1u, 0u, theta, nullptr));
        assert(ling33_rocm_mla_attend_f32(d_ctx, d_qfull, d_kv, nullptr, nullptr, 1u, 0u, scale, nullptr));
        check_hip(hipDeviceSynchronize(), "mla single tok");
        std::vector<float> got_ctx(H * 512u);
        check_hip(hipMemcpy(got_ctx.data(), d_ctx, got_ctx.size() * 4u, hipMemcpyDeviceToHost), "cp single ctx");
        double max_err1 = 0.0;
        for (uint32_t h = 0u; h < H; ++h) {
            for (uint32_t r = 0u; r < 512u; ++r) {
                const float g = got_ctx[h * 512u + r];
                assert(std::isfinite(g));
                max_err1 = std::max(max_err1, std::fabs(static_cast<double>(g) - static_cast<double>(ref_kv[r])));
            }
        }
        std::printf("  MLA attend single-token (n_keys=1): max_err=%.7f\n", max_err1);
        assert(max_err1 == 0.0);
    }

    free_hip(d_kv); free_hip(d_wkc); free_hip(d_wvc);
    free_hip(d_lat); free_hip(d_krot); free_hip(d_qraw); free_hip(d_qfull);
    free_hip(d_ctx); free_hip(d_out); free_hip(d_g);
    free_hip(d_topb); free_hip(d_topc);
}

static void test_csa_fast_vs_stock()
{
    uint64_t rng = 20261229;
    constexpr uint32_t kMaxBlks = 131072u; /* 524,288 visible tokens */
    constexpr uint32_t kMaxT    = 1024u;
    std::vector<uint16_t> kv(static_cast<size_t>(kMaxBlks) * 128u);
    std::vector<float> q(kMaxT * 32u * 128u), wt(kMaxT * 32u);
    for (auto &x : kv) x = host_f32_to_bf16(prng(rng));
    for (auto &x : q)  x = prng(rng);
    for (auto &x : wt) x = prng(rng);

    uint16_t *d_kv = nullptr;
    float *d_q = nullptr, *d_wt = nullptr;
    int32_t *d_ba = nullptr, *d_bb = nullptr;
    uint32_t *d_ca = nullptr, *d_cb = nullptr;
    check_hip(hipMalloc(&d_kv, kv.size() * 2u), "csa kv");
    check_hip(hipMalloc(&d_q, q.size() * 4u), "csa q");
    check_hip(hipMalloc(&d_wt, wt.size() * 4u), "csa wt");
    check_hip(hipMalloc(&d_ba, kMaxT * 512u * 4u), "csa ba");
    check_hip(hipMalloc(&d_bb, kMaxT * 512u * 4u), "csa bb");
    check_hip(hipMalloc(&d_ca, kMaxT * 4u), "csa ca");
    check_hip(hipMalloc(&d_cb, kMaxT * 4u), "csa cb");
    check_hip(hipMemcpy(d_kv, kv.data(), kv.size() * 2u, hipMemcpyHostToDevice), "cp kv");
    check_hip(hipMemcpy(d_q, q.data(), q.size() * 4u, hipMemcpyHostToDevice), "cp q");
    check_hip(hipMemcpy(d_wt, wt.data(), wt.size() * 4u, hipMemcpyHostToDevice), "cp wt");

    const size_t sc_bytes = ling33_rocm_csa_fast_scratch_bytes(kMaxBlks);
    assert(sc_bytes > 0u);
    void *d_sc = nullptr;
    check_hip(hipMalloc(&d_sc, sc_bytes), "csa fast scratch");

    struct Case { uint32_t T; uint32_t pos0; bool tie; const char *label; };
    const Case cases[] = {
        { 1u,    2051u,               false, "2052 tok (T=1)" },
        { 1u,    4096u * 4u - 1u,     true,  "16384 tok ALL-TIED (T=1)" },
        { 6u,    2049u,               false, "dense->sparse crossing (T=6)" },
        { 6u,    32768u * 4u - 6u,    false, "131072 tok (T=6 verify)" },
        { 1u,    131072u * 4u - 1u,   false, "524288 tok (T=1 decode)" },
        { 16u,   4096u,               false, "4112 tok fallback (T=16)" },
        { 9u,    8192u - 9u,          true,  "8192 tok ALL-TIED (T=9)" },
        { 9u,    131072u * 4u - 9u,   false, "524288 tok (T=9 prefill)" },
        { 64u,   32768u * 4u - 64u,   false, "131072 tok (T=64 prefill)" },
        { 512u,  32768u * 4u - 512u,  false, "131072 tok (T=512 prefill)" },
        { 1024u, 32768u * 4u - 1024u, false, "131072 tok (T=1024 prefill)" },
        { 512u,  131072u * 4u - 512u, false, "524288 tok (T=512 prefill)" },
    };

    hipEvent_t e0, e1;
    check_hip(hipEventCreate(&e0), "e0");
    check_hip(hipEventCreate(&e1), "e1");

    for (const auto &cs : cases) {
        if (cs.tie) check_hip(hipMemset(d_wt, 0, wt.size() * 4u), "zero wt");
        else check_hip(hipMemcpy(d_wt, wt.data(), wt.size() * 4u, hipMemcpyHostToDevice), "restore wt");

        /* Warmup + measure stock vs fast */
        assert(ling33_rocm_csa_select_blocks(d_ba, d_ca, d_q, d_wt, d_kv, cs.T, cs.pos0, nullptr));
        assert(ling33_rocm_csa_select_blocks_fast(d_bb, d_cb, d_q, d_wt, d_kv, cs.T, cs.pos0, d_sc, sc_bytes, kMaxBlks, nullptr));
        check_hip(hipDeviceSynchronize(), "warm");

        float ms_stock = 0.0f, ms_fast = 0.0f;
        check_hip(hipEventRecord(e0, nullptr), "r0");
        assert(ling33_rocm_csa_select_blocks(d_ba, d_ca, d_q, d_wt, d_kv, cs.T, cs.pos0, nullptr));
        check_hip(hipEventRecord(e1, nullptr), "r1");
        check_hip(hipEventSynchronize(e1), "s1");
        check_hip(hipEventElapsedTime(&ms_stock, e0, e1), "el1");

        check_hip(hipEventRecord(e0, nullptr), "r2");
        assert(ling33_rocm_csa_select_blocks_fast(d_bb, d_cb, d_q, d_wt, d_kv, cs.T, cs.pos0, d_sc, sc_bytes, kMaxBlks, nullptr));
        check_hip(hipEventRecord(e1, nullptr), "r3");
        check_hip(hipEventSynchronize(e1), "s2");
        check_hip(hipEventElapsedTime(&ms_fast, e0, e1), "el2");

        std::vector<uint32_t> ca(cs.T), cb(cs.T);
        std::vector<int32_t> ba(cs.T * 512u), bb(cs.T * 512u);
        check_hip(hipMemcpy(ca.data(), d_ca, cs.T * 4u, hipMemcpyDeviceToHost), "ca");
        check_hip(hipMemcpy(cb.data(), d_cb, cs.T * 4u, hipMemcpyDeviceToHost), "cb");
        check_hip(hipMemcpy(ba.data(), d_ba, cs.T * 512u * 4u, hipMemcpyDeviceToHost), "ba");
        check_hip(hipMemcpy(bb.data(), d_bb, cs.T * 512u * 4u, hipMemcpyDeviceToHost), "bb");

        uint32_t diffs = 0u;
        for (uint32_t t = 0u; t < cs.T; ++t) {
            assert(ca[t] == cb[t]);
            for (uint32_t i = 0u; i < ca[t]; ++i) {
                if (ba[t * 512u + i] != bb[t * 512u + i]) ++diffs;
            }
        }
        std::printf("  CSA fast vs stock [%-28s]: stock=%.3f ms fast=%.3f ms (%.1fx) diffs=%u\n",
                    cs.label, ms_stock, ms_fast, ms_stock / std::max(ms_fast, 1e-4f), diffs);
        assert(diffs == 0u);
    }

    /* Partial-workspace automatic fallback check (must never fail when scratch_bytes < required) */
    {
        constexpr uint32_t kSubBlks = 32768u;
        const size_t req = ling33_rocm_csa_fast_scratch_bytes(kSubBlks);
        const size_t arr_only = static_cast<size_t>(kSubBlks) * 16u; /* 524,288 B */
        assert(req > arr_only);
        assert(ling33_rocm_csa_select_blocks(d_ba, d_ca, d_q, d_wt, d_kv, 1u, kSubBlks * 4u - 1u, nullptr));
        check_hip(hipDeviceSynchronize(), "sub ref");
        uint32_t ref_c = 0u;
        std::vector<int32_t> ref_b(512u), got_b(512u);
        check_hip(hipMemcpy(&ref_c, d_ca, 4u, hipMemcpyDeviceToHost), "rc");
        check_hip(hipMemcpy(ref_b.data(), d_ba, 512u * 4u, hipMemcpyDeviceToHost), "rb");
        for (size_t cap : { size_t(0), arr_only, arr_only + 1u, arr_only + 16384u, req - 1u, req }) {
            assert(ling33_rocm_csa_select_blocks_fast(d_bb, d_cb, d_q, d_wt, d_kv, 1u, kSubBlks * 4u - 1u,
                                                      cap ? d_sc : nullptr, cap, kSubBlks, nullptr));
            check_hip(hipDeviceSynchronize(), "sub fast");
            uint32_t got_c = 0u;
            check_hip(hipMemcpy(&got_c, d_cb, 4u, hipMemcpyDeviceToHost), "gc");
            check_hip(hipMemcpy(got_b.data(), d_bb, 512u * 4u, hipMemcpyDeviceToHost), "gb");
            assert(got_c == ref_c && std::memcmp(ref_b.data(), got_b.data(), 512u * 4u) == 0);
        }
        std::printf("  CSA partial-scratch fallback (6 capacities up to %zu B): ALL EXACT\n", req);
    }

    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    free_hip(d_sc); free_hip(d_kv); free_hip(d_q); free_hip(d_wt);
    free_hip(d_ba); free_hip(d_bb); free_hip(d_ca); free_hip(d_cb);
}

static void test_kda_fused_snaps()
{
    uint64_t rng = 8888;
    constexpr uint32_t T = 6u, H = 4u, D = 128u, C = H * D;
    std::vector<float> q(T * C), k(T * C), v(T * C), fg(T * C), beta(T * H), alog(H), dtb(H * D);
    std::vector<uint16_t> cw(C * 4u);
    for (auto &x : q)    x = prng(rng) * 0.5f;
    for (auto &x : k)    x = prng(rng) * 0.5f;
    for (auto &x : v)    x = prng(rng) * 0.5f;
    for (auto &x : fg)   x = prng(rng) * 0.5f;
    for (auto &x : beta) x = prng(rng);
    for (auto &x : alog) x = -0.5f + prng(rng) * 0.2f;
    for (auto &x : dtb)  x = prng(rng) * 0.2f;
    for (auto &x : cw)   x = host_f32_to_bf16(prng(rng) * 0.3f);

    const size_t st_elems = static_cast<size_t>(H) * D * D;
    const size_t cv_elems = 3u * C;

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_fg = nullptr, *d_b = nullptr;
    float *d_al = nullptr, *d_dt = nullptr;
    float *d_cq1 = nullptr, *d_cq2 = nullptr, *d_oq1 = nullptr, *d_oq2 = nullptr, *d_csnap = nullptr;
    float *d_st1 = nullptr, *d_st2 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_ssnap = nullptr;
    uint16_t *d_cw = nullptr;
    check_hip(hipMalloc(&d_q, q.size() * 4u), "q");
    check_hip(hipMalloc(&d_k, k.size() * 4u), "k");
    check_hip(hipMalloc(&d_v, v.size() * 4u), "v");
    check_hip(hipMalloc(&d_fg, fg.size() * 4u), "fg");
    check_hip(hipMalloc(&d_b, beta.size() * 4u), "b");
    check_hip(hipMalloc(&d_al, alog.size() * 4u), "al");
    check_hip(hipMalloc(&d_dt, dtb.size() * 4u), "dt");
    check_hip(hipMalloc(&d_cw, cw.size() * 2u), "cw");
    check_hip(hipMalloc(&d_cq1, cv_elems * 4u), "cq1");
    check_hip(hipMalloc(&d_cq2, cv_elems * 4u), "cq2");
    check_hip(hipMalloc(&d_oq1, T * C * 4u), "oq1");
    check_hip(hipMalloc(&d_oq2, T * C * 4u), "oq2");
    check_hip(hipMalloc(&d_csnap, (T - 1u) * cv_elems * 4u), "csnap");
    check_hip(hipMalloc(&d_st1, st_elems * 4u), "st1");
    check_hip(hipMalloc(&d_st2, st_elems * 4u), "st2");
    check_hip(hipMalloc(&d_o1, T * C * 4u), "o1");
    check_hip(hipMalloc(&d_o2, T * C * 4u), "o2");
    check_hip(hipMalloc(&d_ssnap, (T - 1u) * st_elems * 4u), "ssnap");

    check_hip(hipMemcpy(d_q, q.data(), q.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_k, k.data(), k.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_v, v.data(), v.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_fg, fg.data(), fg.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_b, beta.data(), beta.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_al, alog.data(), alog.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_dt, dtb.data(), dtb.size() * 4u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemcpy(d_cw, cw.data(), cw.size() * 2u, hipMemcpyHostToDevice), "cp");
    check_hip(hipMemset(d_cq1, 0, cv_elems * 4u), "z");
    check_hip(hipMemset(d_cq2, 0, cv_elems * 4u), "z");
    check_hip(hipMemset(d_st1, 0, st_elems * 4u), "z");
    check_hip(hipMemset(d_st2, 0, st_elems * 4u), "z");

    /* Run fused T=6 with snaps */
    assert(ling33_rocm_kda_conv1d_silu_snaps_f32(d_oq1, d_cq1, d_csnap, cv_elems, d_q, d_cw, T, C, nullptr));
    assert(ling33_rocm_kda_recurrent_snaps_f32(d_o1, d_st1, d_ssnap, st_elems, d_oq1, d_k, d_v, d_fg, d_b, d_al, d_dt, T, H, D, -5.0f, nullptr));
    check_hip(hipDeviceSynchronize(), "fused");

    std::vector<float> csnap_h((T - 1u) * cv_elems), ssnap_h((T - 1u) * st_elems);
    std::vector<float> cf1(cv_elems), sf1(st_elems), o1_h(T * C);
    check_hip(hipMemcpy(csnap_h.data(), d_csnap, csnap_h.size() * 4u, hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(ssnap_h.data(), d_ssnap, ssnap_h.size() * 4u, hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(cf1.data(), d_cq1, cv_elems * 4u, hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(sf1.data(), d_st1, st_elems * 4u, hipMemcpyDeviceToHost), "cp");
    check_hip(hipMemcpy(o1_h.data(), d_o1, T * C * 4u, hipMemcpyDeviceToHost), "cp");

    /* Compare against 6 serial T=1 steps */
    std::vector<float> cv_step(cv_elems), st_step(st_elems), o2_step(C);
    float max_diff = 0.0f;
    for (uint32_t t = 0u; t < T; ++t) {
        assert(ling33_rocm_kda_conv1d_silu_f32(d_oq2 + t * C, d_cq2, d_q + t * C, d_cw, 1u, C, nullptr));
        assert(ling33_rocm_kda_recurrent_f32(d_o2 + t * C, d_st2, d_oq2 + t * C, d_k + t * C, d_v + t * C,
                                             d_fg + t * C, d_b + t * H, d_al, d_dt, 1u, H, D, -5.0f, nullptr));
        check_hip(hipDeviceSynchronize(), "step");
        check_hip(hipMemcpy(cv_step.data(), d_cq2, cv_elems * 4u, hipMemcpyDeviceToHost), "cp");
        check_hip(hipMemcpy(st_step.data(), d_st2, st_elems * 4u, hipMemcpyDeviceToHost), "cp");
        check_hip(hipMemcpy(o2_step.data(), d_o2 + t * C, C * 4u, hipMemcpyDeviceToHost), "cp");
        for (uint32_t i = 0u; i < C; ++i) max_diff = std::max(max_diff, std::fabs(o1_h[t * C + i] - o2_step[i]));
        const float *ref_cv = (t + 1u < T) ? &csnap_h[t * cv_elems] : cf1.data();
        const float *ref_st = (t + 1u < T) ? &ssnap_h[t * st_elems] : sf1.data();
        for (size_t i = 0u; i < cv_elems; ++i) max_diff = std::max(max_diff, std::fabs(ref_cv[i] - cv_step[i]));
        for (size_t i = 0u; i < st_elems; ++i) max_diff = std::max(max_diff, std::fabs(ref_st[i] - st_step[i]));
    }
    std::printf("  KDA fused verify snaps (T=6 vs 6x T=1): max_err=%.7f\n", max_diff);
    assert(max_diff == 0.0f);

    free_hip(d_q); free_hip(d_k); free_hip(d_v); free_hip(d_fg); free_hip(d_b);
    free_hip(d_al); free_hip(d_dt); free_hip(d_cw);
    free_hip(d_cq1); free_hip(d_cq2); free_hip(d_oq1); free_hip(d_oq2); free_hip(d_csnap);
    free_hip(d_st1); free_hip(d_st2); free_hip(d_o1); free_hip(d_o2); free_hip(d_ssnap);
}

int main()
{
    std::puts("=== test_ling33_rocm_ops ===");
    test_fp8_gemv_mt_wmma();
    test_mxfp4_gemv();
    test_kda_pipeline();
    test_kda_fused_snaps();
    test_mla_and_csa_sparse();
    test_csa_fast_vs_stock();
    test_mla_full_absorb_attend_project();
    test_router_and_swiglu();
    std::puts("test_ling33_rocm_ops: ALL PASSED");
    return 0;
}

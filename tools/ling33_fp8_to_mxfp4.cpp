/*
 * Multi-threaded FP8 LING33PACK -> MXFP4 LING33PACK routed-expert converter
 * for inclusionAI/Ling-3.3-flash Phase 2 KLD evaluation.
 *
 * Converts one or more local Phase-1 Lossless FP8 experts/layer-NNN.ling33 files
 * (7.502 GiB/layer) directly into MXFP4 experts/layer-NNN.ling33 (3.984 GiB/layer)
 * at NVMe speed (~2-3 GiB/s on 16-core Zen 5) with zero LAN traffic and SHA-256 verification.
 */

#include "k3_sha256.h"
#include "ling33_architecture.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

namespace {

static float g_fp8_lut[256];

static void init_fp8_lut()
{
    for (int code = 0; code < 256; ++code) {
        const float s = (code & 0x80) ? -1.0f : 1.0f;
        const int exp = (code >> 3) & 0x0F;
        const int mant = code & 0x07;
        if (exp == 0x0F && mant == 0x07) {
            g_fp8_lut[code] = NAN;
        } else if (exp == 0) {
            g_fp8_lut[code] = s * (static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, -6);
        } else {
            g_fp8_lut[code] = s * (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, exp - 7);
        }
    }
}

static double now_s()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static bool quantize_fp8_proj_to_mxfp4(uint8_t       *dst,
                                       const uint8_t *w_fp8,
                                       const float   *sc_f32,
                                       uint32_t       rows,
                                       uint32_t       cols)
{
    static constexpr float kMids[7] = { 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f };
    const uint32_t sc_cols = cols >> 7u;
    const uint32_t nblk_row = cols >> 5u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float   *srow = sc_f32 + static_cast<size_t>(r >> 7u) * sc_cols;
        const uint8_t *wrow = w_fp8  + static_cast<size_t>(r) * cols;
        uint8_t       *orow = dst    + static_cast<size_t>(r) * nblk_row * 17u;
        for (uint32_t b = 0u; b < nblk_row; ++b) {
            const float sc = srow[b >> 2u];
            if (!std::isfinite(sc)) return false;
            const uint8_t *wb = wrow + (b << 5u);
            float vals[32];
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t c = wb[j];
                if ((c & 0x7Fu) == 0x7Fu) return false;
                const float v = g_fp8_lut[c] * sc;
                vals[j] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            uint8_t *ob = orow + static_cast<size_t>(b) * 17u;
            float inv_sc = 0.0f;
            if (amax > 0.0f) {
                int exp = static_cast<int>(std::ceil(std::log2(static_cast<double>(amax) / 6.0)));
                if (exp < -126) exp = -126;
                if (exp > 127)  exp = 127;
                ob[0] = static_cast<uint8_t>(exp + 127);
                inv_sc = static_cast<float>(std::ldexp(1.0, -exp));
            } else {
                ob[0] = 0u;
            }
            uint8_t codes[32];
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float sv = vals[j] * inv_sc;
                const uint8_t sgn = (sv < 0.0f) ? 8u : 0u;
                const float av = std::fabs(sv);
                uint8_t idx = 0u;
                for (int m = 0; m < 7; ++m) {
                    if (av >= kMids[m]) ++idx;
                    else break;
                }
                codes[j] = sgn | idx;
            }
            for (uint32_t j = 0u; j < 16u; ++j) {
                ob[1u + j] = static_cast<uint8_t>((codes[j] & 0x0Fu) | ((codes[16u + j] & 0x0Fu) << 4u));
            }
        }
    }
    return true;
}

static bool write_all(int fd, const void *buf, size_t n, k3_sha256_ctx *sha)
{
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    if (sha) k3_sha256_update(sha, p, n);
    size_t done = 0u;
    while (done < n) {
        const ssize_t w = write(fd, p + done, n - done);
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

static bool convert_one_layer(const std::string &in_path,
                              const std::string &out_path,
                              uint32_t           layer,
                              uint32_t           n_threads)
{
    const double t0 = now_s();
    char err[256] = {};
    ling33_pack_file pf;
    if (!ling33_pack_open(&pf, in_path.c_str(), true, false, err, sizeof err) ||
        !ling33_validate_expert_layer_pack(&pf, layer, err, sizeof err)) {
        std::fprintf(stderr, "invalid input %s: %s\n", in_path.c_str(), err);
        ling33_pack_close(&pf);
        return false;
    }
    if (pf.header.expert_format != LING33_EXPERT_FMT_FP8) {
        std::fprintf(stderr, "%s is not FP8 format\n", in_path.c_str());
        ling33_pack_close(&pf);
        return false;
    }
    const uint8_t *src_slab = static_cast<const uint8_t *>(pf.map_base) + pf.tensors[0].offset;

    std::vector<uint8_t> dst_slab(LING33_MXFP4_LAYER_BYTES);
    std::atomic<uint32_t> next_e{ 0u };
    std::atomic<bool> failed{ false };
    auto worker = [&]() {
        for (;;) {
            const uint32_t e = next_e.fetch_add(1u);
            if (e >= LING33_ROUTED_EXPERTS || failed.load()) break;
            const uint8_t *se = src_slab + static_cast<size_t>(e) * LING33_FP8_EXPERT_SLOT_BYTES;
            uint8_t       *de = dst_slab.data() + static_cast<size_t>(e) * LING33_MXFP4_EXPERT_SLOT_BYTES;
            if (!quantize_fp8_proj_to_mxfp4(de + LING33_MXFP4_EXPERT_GATE_OFF,
                                            se + LING33_FP8_EXPERT_GATE_W_OFF,
                                            reinterpret_cast<const float *>(se + LING33_FP8_EXPERT_GATE_S_OFF),
                                            1280u, 4096u) ||
                !quantize_fp8_proj_to_mxfp4(de + LING33_MXFP4_EXPERT_UP_OFF,
                                            se + LING33_FP8_EXPERT_UP_W_OFF,
                                            reinterpret_cast<const float *>(se + LING33_FP8_EXPERT_UP_S_OFF),
                                            1280u, 4096u) ||
                !quantize_fp8_proj_to_mxfp4(de + LING33_MXFP4_EXPERT_DOWN_OFF,
                                            se + LING33_FP8_EXPERT_DOWN_W_OFF,
                                            reinterpret_cast<const float *>(se + LING33_FP8_EXPERT_DOWN_S_OFF),
                                            4096u, 1280u)) {
                failed.store(true);
                break;
            }
        }
    };
    std::vector<std::thread> pool;
    const uint32_t nt = std::min(n_threads, LING33_ROUTED_EXPERTS);
    for (uint32_t t = 0u; t < nt; ++t) pool.emplace_back(worker);
    for (auto &th : pool) th.join();
    ling33_pack_close(&pf);

    if (failed.load()) {
        std::fprintf(stderr, "NaN/Inf FP8 weight in L%u\n", layer);
        return false;
    }

    const uint64_t data_off = LING33_PACK_ALIGN;
    const uint64_t total_b  = data_off + LING33_MXFP4_LAYER_BYTES;

    ling33_pack_header hdr;
    std::memset(&hdr, 0, sizeof hdr);
    std::memcpy(hdr.magic, LING33_PACK_MAGIC, 8u);
    hdr.version       = LING33_PACK_VERSION;
    hdr.role          = LING33_PACK_ROLE_EXPERT_LAYER;
    hdr.tensor_count  = 1u;
    hdr.flags         = LING33_PACK_FLAG_EXPERTS_MXFP4;
    hdr.data_offset   = data_off;
    hdr.total_bytes   = total_b;
    hdr.layer_index   = layer;
    hdr.expert_format = LING33_EXPERT_FMT_MXFP4;
    hdr.expert_stride = LING33_MXFP4_EXPERT_SLOT_BYTES;

    ling33_pack_tensor te;
    std::memset(&te, 0, sizeof te);
    std::snprintf(te.name, sizeof te.name, "experts.layer.%u.slab", layer);
    te.dtype    = LING33_DTYPE_U8;
    te.ndim     = 2u;
    te.shape[0] = LING33_ROUTED_EXPERTS;
    te.shape[1] = LING33_MXFP4_EXPERT_SLOT_BYTES;
    te.offset   = data_off;
    te.nbytes   = LING33_MXFP4_LAYER_BYTES;

    const std::string tmp = out_path + ".tmp";
    const int ofd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { std::perror("open out"); return false; }

    k3_sha256_ctx sha;
    k3_sha256_init(&sha);
    const std::vector<uint8_t> pad(data_off - sizeof(hdr) - sizeof(te), 0u);
    bool ok = write_all(ofd, &hdr, sizeof hdr, &sha) &&
              write_all(ofd, &te, sizeof te, &sha) &&
              write_all(ofd, pad.data(), pad.size(), &sha) &&
              write_all(ofd, dst_slab.data(), dst_slab.size(), &sha) &&
              fsync(ofd) == 0;
    close(ofd);
    if (!ok || rename(tmp.c_str(), out_path.c_str()) != 0) {
        unlink(tmp.c_str());
        std::fprintf(stderr, "write/rename failed for %s\n", out_path.c_str());
        return false;
    }

    uint8_t digest[32];
    k3_sha256_final(&sha, digest);
    char hex[65];
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) { hex[i * 2] = kHex[digest[i] >> 4]; hex[i * 2 + 1] = kHex[digest[i] & 0x0F]; }
    hex[64] = '\0';
    std::printf("[L%03u] FP8 -> MXFP4 (3.98 GiB) in %.2fs sha256=%.16s...\n", layer, now_s() - t0, hex);
    std::fflush(stdout);
    return true;
}

} /* namespace */

int main(int argc, char **argv)
{
    init_fp8_lut();
    const char *in_dir = nullptr;
    const char *out_dir = nullptr;
    uint32_t l_start = LING33_MOE_FIRST_LAYER;
    uint32_t l_end   = LING33_LAYER_COUNT - 1u;
    uint32_t n_threads = std::max(1u, std::thread::hardware_concurrency());
    bool resume = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--in-dir") == 0 && i + 1 < argc) in_dir = argv[++i];
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--start") == 0 && i + 1 < argc) l_start = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--end") == 0 && i + 1 < argc) l_end = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = std::max(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        else if (std::strcmp(argv[i], "--resume") == 0) resume = true;
        else {
            std::fprintf(stderr, "Usage: %s --in-dir <fp8_experts_dir> --out-dir <mxfp4_experts_dir> [--start 4 --end 71] [--threads N] [--resume]\n", argv[0]);
            return 2;
        }
    }
    if (!in_dir || !out_dir || l_start < LING33_MOE_FIRST_LAYER || l_end >= LING33_LAYER_COUNT || l_start > l_end) {
        std::fprintf(stderr, "invalid arguments\n");
        return 2;
    }

    mkdir(out_dir, 0755);
    const double t0 = now_s();
    for (uint32_t L = l_start; L <= l_end; ++L) {
        char in_p[1024], out_p[1024];
        std::snprintf(in_p,  sizeof in_p,  "%s/layer-%03u.ling33", in_dir, L);
        std::snprintf(out_p, sizeof out_p, "%s/layer-%03u.ling33", out_dir, L);
        if (resume) {
            struct stat st;
            if (stat(out_p, &st) == 0 && static_cast<uint64_t>(st.st_size) == LING33_PACK_ALIGN + LING33_MXFP4_LAYER_BYTES) {
                std::printf("[L%03u] skip existing complete MXFP4 layer\n", L);
                continue;
            }
        }
        if (!convert_one_layer(in_p, out_p, L, n_threads)) return 1;
    }
    std::printf("=== FP8 -> MXFP4 COMPLETE (%u layers in %.1fs) ===\n", l_end - l_start + 1u, now_s() - t0);
    return 0;
}

/*
 * Fast multi-threaded BF16 -> Symmetric Group-128 INT8 expert quantizer for Tencent Hy4.1-flash.
 *
 * Reads a verified lossless BF16 Moonshine bundle (<in>/experts.hy41, 276.75 GiB) one layer at a
 * time (~10 GiB peak RAM, POSIX_FADV_DONTNEED after each layer so VmSwap stays 0), quantizes all
 * 41 MoE layers to 16-byte-aligned symmetric group-128 INT8 + BF16 scales (140.54 GiB, ~43.7 dB
 * SQNR), validates the written experts.hy41 via hy41_pack_validate_experts(), hardlinks lossless
 * static/dfly/vision/engram/tokenizer files, and emits manifest.json with variant="hy41-flash-int8".
 */

#include "hy41_architecture.h"
#include "k3_json.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

static inline uint64_t align_up_u64(uint64_t x, uint64_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

static bool pread_exact(int fd, void *buf, size_t nbytes, uint64_t off)
{
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t r = pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

static bool pwrite_exact(int fd, const void *buf, size_t nbytes, uint64_t off)
{
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t w = pwrite(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

struct quant_stats {
    double sum_sig_sq = 0.0;
    double sum_err_sq = 0.0;
    double max_abs_err = 0.0;
    uint64_t invalid_group = UINT64_MAX;
};

/* Round one group independently of the ordered FP64 statistics below. */
#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target_clones("avx2", "default")))
#endif
static uint16_t quantize_group_i8(const uint16_t *in, int8_t *out, float *vals)
{
    /* Positive BF16 encodings sort in magnitude order, with NaNs above infinity. */
    uint16_t peak = 0u;
    for (uint32_t i = 0; i < HY41_INT8_GROUP_SIZE; ++i) {
        const uint16_t mag = in[i] & 0x7fffu;
        peak = std::max(peak, mag);
        vals[i] = bf16_to_f32(in[i]);
    }
    if (peak >= 0x7f80u) return 0x7f80u;  /* Invalid scale, rejected by caller. */
    if (!peak) {
        memset(out, 0, HY41_INT8_GROUP_SIZE);
        return 0u;
    }
    /* Keep a representable scale even for a group of only BF16 subnormals. */
    const uint16_t scale = std::max<uint16_t>(1u, f32_to_bf16_rne(bf16_to_f32(peak) / 127.0f));
    const float sc = bf16_to_f32(scale);
    if (sc <= 0x1p-128f) {
        /* The reciprocal overflows FP32. The ratio itself is small and finite. */
        for (uint32_t i = 0; i < HY41_INT8_GROUP_SIZE; ++i) {
            const int32_t qi = static_cast<int32_t>(nearbyintf(vals[i] / sc));
            out[i] = static_cast<int8_t>(std::clamp(qi, -127, 127));
        }
    } else {
        const float inv_sc = 1.0f / sc;
        for (uint32_t i = 0; i < HY41_INT8_GROUP_SIZE; ++i) {
            const int32_t qi = static_cast<int32_t>(nearbyintf(vals[i] * inv_sc));
            out[i] = static_cast<int8_t>(std::clamp(qi, -127, 127));
        }
    }
    return scale;
}

static bool quantize_rows_i8_g128(const uint16_t *src_bf16,
                                  int8_t         *dst_i8,
                                  uint16_t       *dst_sc_bf16,
                                  uint64_t        n_rows,
                                  uint32_t        cols,
                                  uint32_t        n_threads,
                                  quant_stats    *out_stats)
{
    const uint32_t g_cols = cols / HY41_INT8_GROUP_SIZE;
    std::vector<quant_stats> tstats(n_threads);
    std::vector<std::thread> pool;
    pool.reserve(n_threads);

    for (uint32_t tid = 0u; tid < n_threads; ++tid) {
        pool.emplace_back([&, tid]() {
            const uint64_t r0 = (n_rows * tid) / n_threads;
            const uint64_t r1 = (n_rows * (tid + 1u)) / n_threads;
            double s_sig = 0.0, s_err = 0.0, m_err = 0.0;
            float vals[HY41_INT8_GROUP_SIZE];

            for (uint64_t r = r0; r < r1; ++r) {
                const uint16_t *in_r  = src_bf16 + r * cols;
                int8_t         *out_r = dst_i8 + r * cols;
                uint16_t       *sc_r  = dst_sc_bf16 + r * g_cols;

                for (uint32_t g = 0u; g < g_cols; ++g) {
                    const uint32_t c0 = g * HY41_INT8_GROUP_SIZE;
                    sc_r[g] = quantize_group_i8(in_r + c0, out_r + c0, vals);
                    if (sc_r[g] >= 0x7f80u) {
                        tstats[tid].invalid_group = r * g_cols + g;
                        return;
                    }
                    const float sc = bf16_to_f32(sc_r[g]);
                    for (uint32_t i = 0u; i < HY41_INT8_GROUP_SIZE; ++i) {
                        const float v = vals[i];
                        const int32_t qi = out_r[c0 + i];
                        const double dq = static_cast<double>(qi) * static_cast<double>(sc);
                        const double dv = static_cast<double>(v);
                        const double de = dv - dq;
                        s_sig += dv * dv;
                        s_err += de * de;
                        const double ae = fabs(de);
                        if (ae > m_err) m_err = ae;
                    }
                }
            }
            tstats[tid].sum_sig_sq  = s_sig;
            tstats[tid].sum_err_sq  = s_err;
            tstats[tid].max_abs_err = m_err;
        });
    }
    for (auto &th : pool) th.join();

    for (const auto &st : tstats) {
        if (st.invalid_group != UINT64_MAX) {
            out_stats->invalid_group = st.invalid_group;
            return false;
        }
        out_stats->sum_sig_sq += st.sum_sig_sq;
        out_stats->sum_err_sq += st.sum_err_sq;
        if (st.max_abs_err > out_stats->max_abs_err) out_stats->max_abs_err = st.max_abs_err;
    }
    return true;
}

/* Stage the complete conversion on the output filesystem. No final path is
 * opened for writing. Publish only after validation, with the manifest last. */
struct staged_bundle {
    std::string dir;
    std::vector<std::string> names;

    bool init(const std::string &out) {
        std::string path = out + "/.hy41-quant-XXXXXX";
        if (!mkdtemp(path.data())) return false;
        dir = path;
        return true;
    }

    std::string file(const char *name) {
        names.emplace_back(name);
        return dir + "/" + name;
    }

    std::vector<std::string> backups;
    bool keep_for_recovery = false;

    bool publish(const std::string &out) {
        /* A single writer owns the output directory. Snapshot existing entries
         * on the same filesystem before the first rename. Preserve symlinks. */
        backups.resize(names.size());
        for (size_t i = 0; i < names.size(); ++i) {
            const std::string dst = out + "/" + names[i];
            struct stat st;
            if (lstat(dst.c_str(), &st) == 0) {
                if (!S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode)) {
                    errno = EINVAL;
                    return false;
                }
                const std::string old = dir + "/.old-" + names[i];
                if (link(dst.c_str(), old.c_str()) != 0) return false;
                backups[i] = old;
            } else if (errno != ENOENT) {
                return false;
            }
        }
        for (size_t i = 0; i < names.size(); ++i) {
            if (rename((dir + "/" + names[i]).c_str(), (out + "/" + names[i]).c_str()) == 0)
                continue;

            const int publish_error = errno;
            while (i > 0) {
                --i;
                const std::string dst = out + "/" + names[i];
                const int rc = backups[i].empty() ? unlink(dst.c_str())
                                                  : rename(backups[i].c_str(), dst.c_str());
                if (rc != 0) {
                    fprintf(stderr, "restoring %s failed (%s), keeping %s for recovery\n",
                            dst.c_str(), strerror(errno), dir.c_str());
                    keep_for_recovery = true;
                }
            }
            errno = publish_error;
            return false;
        }
        return true;
    }

    ~staged_bundle() {
        if (dir.empty() || keep_for_recovery) return;
        for (const auto &path : backups) if (!path.empty()) (void)unlink(path.c_str());
        for (const auto &name : names) (void)unlink((dir + "/" + name).c_str());
        (void)rmdir(dir.c_str());
    }
};

static bool hardlink_or_copy(const std::string &src, const std::string &dst)
{
    /* Link the source file, not a relative symlink interpreted in another directory. */
    if (linkat(AT_FDCWD, src.c_str(), AT_FDCWD, dst.c_str(), AT_SYMLINK_FOLLOW) == 0) return true;

    /* Fallback copy if cross-device */
    std::ifstream ifs(src, std::ios::binary);
    std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
    if (!ifs || !ofs) return false;
    ofs << ifs.rdbuf();
    ofs.close();
    return ofs.good();
}

static bool write_int8_manifest(const std::string &in_manifest,
                                const std::string &out_manifest,
                                uint64_t           experts_total_bytes,
                                const std::string *source_dir = nullptr)
{
    std::ifstream ifs(in_manifest);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string s = oss.str();

    k3_json_document doc{};
    char error[256] = {};
    if (!k3_json_parse(&doc, s.data(), s.size(), error, sizeof error)) {
        fprintf(stderr, "manifest %s parse error %s\n", in_manifest.c_str(), error);
        return false;
    }
    const int32_t variant = k3_json_object_get(&doc, doc.root, "variant");
    const int32_t dtype = k3_json_object_get(&doc, doc.root, "expert_dtype");
    const int32_t flags = k3_json_object_get(&doc, doc.root, "flags");
    const int32_t files = k3_json_object_get(&doc, doc.root, "files");
    const int32_t experts = k3_json_object_get(&doc, files, "experts");
    const int32_t bytes = k3_json_object_get(&doc, experts, "bytes");
    uint32_t old_flags = 0;
    uint64_t old_bytes = 0;
    if (!k3_json_string_equal(&doc, variant, "hy41-flash-bf16") ||
        !k3_json_string_equal(&doc, dtype, "bf16") ||
        !k3_json_u32(&doc, flags, &old_flags) ||
        !k3_json_u64(&doc, bytes, &old_bytes)) {
        fprintf(stderr, "expected a BF16 manifest with flags and files.experts.bytes\n");
        k3_json_document_free(&doc);
        return false;
    }

    if (source_dir) {
        /* Bundle packs use fixed filenames in hy41_worker and hy41_server. */
        for (const char *key : {"experts", "static", "engram", "dfly", "vision"}) {
            const int32_t entry = k3_json_object_get(&doc, files, key);
            if (entry < 0) continue;
            const std::string filename = std::string(key) + ".hy41";
            const std::string src = *source_dir + "/" + filename;
            uint64_t expected = 0;
            struct stat st;
            if (!k3_json_string_equal(&doc, k3_json_object_get(&doc, entry, "path"), filename.c_str()) ||
                !k3_json_u64(&doc, k3_json_object_get(&doc, entry, "bytes"), &expected) ||
                stat(src.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                static_cast<uint64_t>(st.st_size) != expected) {
                fprintf(stderr, "missing or inconsistent pack %s\n", src.c_str());
                k3_json_document_free(&doc);
                return false;
            }
        }
    }

    /* Tokens omit string quotes. Rewrite from the end to keep original offsets valid. */
    struct edit { k3_json_token token; std::string value; };
    std::vector<edit> edits = {
        {doc.tokens[variant], "hy41-flash-int8"},
        {doc.tokens[dtype], "int8_g128"},
        {doc.tokens[flags], std::to_string(old_flags | HY41_PACK_FLAG_INT8_EXPERTS)},
        {doc.tokens[bytes], std::to_string(experts_total_bytes)}
    };
    k3_json_document_free(&doc);
    std::sort(edits.begin(), edits.end(), [](const edit &a, const edit &b) {
        return a.token.start > b.token.start;
    });
    for (const auto &e : edits) s.replace(e.token.start, e.token.end - e.token.start, e.value);

    std::ofstream ofs(out_manifest, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs << s;
    ofs.close();
    return ofs.good();
}

} /* namespace */

int main(int argc, char **argv)
{
    std::string in_dir, out_dir;
    uint32_t n_threads = std::max<uint32_t>(1u, std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc)           in_dir    = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)     out_dir   = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else {
            fprintf(stderr, "Usage: %s --in <bf16-bundle-dir> --out <int8-bundle-dir> [--threads N]\n", argv[0]);
            return 2;
        }
    }
    if (in_dir.empty() || out_dir.empty()) {
        fprintf(stderr, "Usage: %s --in <bf16-bundle-dir> --out <int8-bundle-dir> [--threads N]\n", argv[0]);
        return 2;
    }
    if (n_threads == 0u) n_threads = 1u;

    if (mkdir(out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "mkdir(%s): %s\n", out_dir.c_str(), strerror(errno));
        return 1;
    }

    char err[256];
    hy41_pack_file in_pack;
    const std::string in_exp_path = in_dir + "/experts.hy41";
    if (!hy41_pack_open(&in_pack, in_exp_path.c_str(), false, false, err, sizeof err) ||
        !hy41_pack_validate_experts(&in_pack, HY41_VARIANT_BF16_NATIVE, err, sizeof err)) {
        fprintf(stderr, "input validation failed: %s\n", err);
        hy41_pack_close(&in_pack);
        return 1;
    }

    /* Plan output directory for 41 layers x 4 tensors = 164 tensors (all 4096-B aligned!). */
    const uint32_t n_tensors = HY41_MOE_LAYER_COUNT * 4u;
    std::vector<hy41_pack_tensor> out_tensors(n_tensors);
    const uint64_t hdr_size   = sizeof(hy41_pack_header);
    const uint64_t dir_size   = static_cast<uint64_t>(n_tensors) * sizeof(hy41_pack_tensor);
    const uint64_t data_off   = align_up_u64(hdr_size + dir_size, HY41_PACK_ALIGN);
    uint64_t cursor = data_off;

    auto init_ent = [&](uint32_t idx, const char *name, uint32_t dt, uint64_t s0, uint64_t s1, uint64_t s2) {
        hy41_pack_tensor &t = out_tensors[idx];
        memset(&t, 0, sizeof t);
        snprintf(t.name, sizeof t.name, "%s", name);
        t.dtype    = dt;
        t.ndim     = 3u;
        t.shape[0] = s0;
        t.shape[1] = s1;
        t.shape[2] = s2;
        t.offset   = cursor;
        t.nbytes   = hy41_dtype_nbytes(dt, 3u, t.shape);
        cursor     = align_up_u64(cursor + t.nbytes, HY41_PACK_ALIGN);
    };

    for (uint32_t ml = 0u; ml < HY41_MOE_LAYER_COUNT; ++ml) {
        const uint32_t l = HY41_DENSE_LAYER_COUNT + ml;
        char nm[HY41_PACK_NAME_MAX];
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.gate_up_proj", l);
        init_ent(ml * 4u + 0u, nm, HY41_DTYPE_I8, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_ROUTED_LATENT_SIZE);
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.gate_up_proj_scale", l);
        init_ent(ml * 4u + 1u, nm, HY41_DTYPE_BF16, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_INT8_SCALE_COLS);
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.down_proj", l);
        init_ent(ml * 4u + 2u, nm, HY41_DTYPE_I8, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE);
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.down_proj_scale", l);
        init_ent(ml * 4u + 3u, nm, HY41_DTYPE_BF16, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_INT8_SCALE_COLS);
    }
    const uint64_t total_bytes = cursor;

    const std::string final_exp_path = out_dir + "/experts.hy41";
    struct stat src_stat, dst_stat;
    if (fstat(in_pack.fd, &src_stat) != 0 ||
        (stat(final_exp_path.c_str(), &dst_stat) == 0
            ? (src_stat.st_dev == dst_stat.st_dev && src_stat.st_ino == dst_stat.st_ino)
            : errno != ENOENT)) {
        fprintf(stderr, "input and output experts must be distinct accessible files\n");
        hy41_pack_close(&in_pack);
        return 1;
    }

    staged_bundle stage;
    if (!stage.init(out_dir)) {
        fprintf(stderr, "creating staging directory in %s failed: %s\n", out_dir.c_str(), strerror(errno));
        hy41_pack_close(&in_pack);
        return 1;
    }
    const std::string out_exp_path = stage.file("experts.hy41");
    const char *companion_files[] = {
        "static.hy41", "dfly.hy41", "vision.hy41", "engram.hy41",
        "tokenizer.json", "config.json", "tokenizer_config.json", "chat_template.jinja"
    };
    for (const char *fn : companion_files) {
        const std::string src = in_dir + "/" + fn;
        struct stat st;
        if (stat(src.c_str(), &st) != 0) {
            if (errno == ENOENT && lstat(src.c_str(), &st) != 0 && errno == ENOENT) {
                /* Omitted features must not reappear via auto-discovery on a retry. */
                const std::string old = out_dir + "/" + fn;
                if (lstat(old.c_str(), &st) != 0 && errno == ENOENT) continue;
                fprintf(stderr, "destination has unmatched companion %s, use a fresh directory\n", old.c_str());
            } else {
                fprintf(stderr, "missing link target or unreadable companion %s\n", src.c_str());
            }
            hy41_pack_close(&in_pack);
            return 1;
        }
        if (!S_ISREG(st.st_mode)) {
            fprintf(stderr, "expected regular companion %s\n", src.c_str());
            hy41_pack_close(&in_pack);
            return 1;
        }
        stage.file(fn);
    }
    /* Validate and render the manifest before the first layer read. */
    if (!write_int8_manifest(in_dir + "/manifest.json", stage.file("manifest.json"), total_bytes, &in_dir)) {
        fprintf(stderr, "cannot prepare INT8 manifest for %s\n", out_dir.c_str());
        hy41_pack_close(&in_pack);
        return 1;
    }
    const int out_fd = open(out_exp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (out_fd < 0) {
        fprintf(stderr, "open(%s): %s\n", out_exp_path.c_str(), strerror(errno));
        hy41_pack_close(&in_pack);
        return 1;
    }

    /* Allocate reusable single-layer buffers (~7.2 GiB total, constant across all 41 layers!). */
    const uint64_t gu_elems = static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * HY41_MOE_GATE_UP_ROWS * HY41_ROUTED_LATENT_SIZE;
    const uint64_t gu_s_elems = static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * HY41_MOE_GATE_UP_ROWS * HY41_INT8_SCALE_COLS;
    std::vector<uint16_t> bf16_buf(gu_elems);
    std::vector<int8_t>   i8_buf(gu_elems);
    std::vector<uint16_t> sc_buf(gu_s_elems);

    quant_stats total_stats;
    const auto t_start = std::chrono::steady_clock::now();
    printf("Quantizing %s -> %s (41 layers, %.2f GiB -> %.2f GiB, %u threads)...\n",
           in_exp_path.c_str(), final_exp_path.c_str(),
           static_cast<double>(HY41_BF16_ALL_EXPERTS_BYTES) / (1024.0 * 1024.0 * 1024.0),
           static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
           n_threads);
    fflush(stdout);

    for (uint32_t ml = 0u; ml < HY41_MOE_LAYER_COUNT; ++ml) {
        const uint32_t l = HY41_DENSE_LAYER_COUNT + ml;
        char nm[HY41_PACK_NAME_MAX];

        /* 1. gate_up_proj */
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.gate_up_proj", l);
        const hy41_pack_tensor *tgu = hy41_pack_find(&in_pack, nm);
        if (!tgu || !pread_exact(in_pack.fd, bf16_buf.data(), static_cast<size_t>(tgu->nbytes), tgu->offset)) {
            fprintf(stderr, "pread failed for %s\n", nm);
            close(out_fd); hy41_pack_close(&in_pack); return 1;
        }
        (void)posix_fadvise(in_pack.fd, static_cast<off_t>(tgu->offset), static_cast<off_t>(tgu->nbytes), POSIX_FADV_DONTNEED);
        if (!quantize_rows_i8_g128(bf16_buf.data(), i8_buf.data(), sc_buf.data(),
                                   static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * HY41_MOE_GATE_UP_ROWS,
                                   HY41_ROUTED_LATENT_SIZE, n_threads, &total_stats)) {
            fprintf(stderr, "non-finite weight in %s group %llu\n", nm,
                    static_cast<unsigned long long>(total_stats.invalid_group));
            close(out_fd); hy41_pack_close(&in_pack); return 1;
        }
        const hy41_pack_tensor &ogu = out_tensors[ml * 4u + 0u];
        const hy41_pack_tensor &ogs = out_tensors[ml * 4u + 1u];
        if (!pwrite_exact(out_fd, i8_buf.data(), static_cast<size_t>(ogu.nbytes), ogu.offset) ||
            !pwrite_exact(out_fd, sc_buf.data(), static_cast<size_t>(ogs.nbytes), ogs.offset)) {
            fprintf(stderr, "pwrite failed for layer %u gate_up\n", l);
            close(out_fd); hy41_pack_close(&in_pack); return 1;
        }
        (void)posix_fadvise(out_fd, static_cast<off_t>(ogu.offset), static_cast<off_t>(ogu.nbytes + ogs.nbytes + 4096u), POSIX_FADV_DONTNEED);

        /* 2. down_proj */
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.down_proj", l);
        const hy41_pack_tensor *tdn = hy41_pack_find(&in_pack, nm);
        if (!tdn || !pread_exact(in_pack.fd, bf16_buf.data(), static_cast<size_t>(tdn->nbytes), tdn->offset)) {
            fprintf(stderr, "pread failed for %s\n", nm);
            close(out_fd); hy41_pack_close(&in_pack); return 1;
        }
        (void)posix_fadvise(in_pack.fd, static_cast<off_t>(tdn->offset), static_cast<off_t>(tdn->nbytes), POSIX_FADV_DONTNEED);
        if (!quantize_rows_i8_g128(bf16_buf.data(), i8_buf.data(), sc_buf.data(),
                                   static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * HY41_ROUTED_LATENT_SIZE,
                                   HY41_MOE_INTERMEDIATE_SIZE, n_threads, &total_stats)) {
            fprintf(stderr, "non-finite weight in %s group %llu\n", nm,
                    static_cast<unsigned long long>(total_stats.invalid_group));
            close(out_fd); hy41_pack_close(&in_pack); return 1;
        }
        const hy41_pack_tensor &odn = out_tensors[ml * 4u + 2u];
        const hy41_pack_tensor &ods = out_tensors[ml * 4u + 3u];
        if (!pwrite_exact(out_fd, i8_buf.data(), static_cast<size_t>(odn.nbytes), odn.offset) ||
            !pwrite_exact(out_fd, sc_buf.data(), static_cast<size_t>(ods.nbytes), ods.offset)) {
            fprintf(stderr, "pwrite failed for layer %u down\n", l);
            close(out_fd); hy41_pack_close(&in_pack); return 1;
        }
        (void)posix_fadvise(out_fd, static_cast<off_t>(odn.offset), static_cast<off_t>(odn.nbytes + ods.nbytes + 4096u), POSIX_FADV_DONTNEED);

        if (((ml + 1u) % 5u) == 0u || ml + 1u == HY41_MOE_LAYER_COUNT) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            const double rel_l2 = sqrt(total_stats.sum_err_sq / total_stats.sum_sig_sq);
            const double sqnr_db = -20.0 * log10(rel_l2);
            printf("  [%2u/%u] %.1fs | running SQNR=%.2f dB relL2=%.6f maxAbs=%.6f\n",
                   ml + 1u, HY41_MOE_LAYER_COUNT, elapsed, sqnr_db, rel_l2, total_stats.max_abs_err);
            fflush(stdout);
        }
    }

    /* Pad file to exact total_bytes and write header + directory. */
    if (ftruncate(out_fd, static_cast<off_t>(total_bytes)) != 0) {
        fprintf(stderr, "ftruncate(%llu): %s\n", static_cast<unsigned long long>(total_bytes), strerror(errno));
        close(out_fd); hy41_pack_close(&in_pack); return 1;
    }
    hy41_pack_header hdr;
    memset(&hdr, 0, sizeof hdr);
    memcpy(hdr.magic, HY41_PACK_MAGIC, 8u);
    hdr.version      = HY41_PACK_VERSION;
    hdr.role         = HY41_PACK_ROLE_EXPERTS;
    hdr.tensor_count = n_tensors;
    hdr.flags        = HY41_PACK_FLAG_INT8_EXPERTS;
    hdr.data_offset  = data_off;
    hdr.total_bytes  = total_bytes;
    if (!pwrite_exact(out_fd, &hdr, sizeof hdr, 0u) ||
        !pwrite_exact(out_fd, out_tensors.data(), static_cast<size_t>(dir_size), sizeof hdr)) {
        fprintf(stderr, "header/directory write failed\n");
        close(out_fd); hy41_pack_close(&in_pack); return 1;
    }
    const int sync_result = fsync(out_fd);
    const int close_result = close(out_fd);
    hy41_pack_close(&in_pack);
    if (sync_result != 0 || close_result != 0) {
        fprintf(stderr, "failed to finish writing %s\n", out_exp_path.c_str());
        return 1;
    }

    /* Self-validate written experts.hy41! */
    hy41_pack_file verify_pack;
    if (!hy41_pack_open(&verify_pack, out_exp_path.c_str(), false, false, err, sizeof err) ||
        !hy41_pack_validate_experts(&verify_pack, HY41_VARIANT_INT8_G128, err, sizeof err)) {
        fprintf(stderr, "SELF-VALIDATION FAILED: %s\n", err);
        hy41_pack_close(&verify_pack);
        return 1;
    }
    hy41_pack_close(&verify_pack);

    for (const auto &fn : stage.names) {
        if (fn == "experts.hy41" || fn == "manifest.json") continue;
        if (!hardlink_or_copy(in_dir + "/" + fn, stage.dir + "/" + fn)) {
            fprintf(stderr, "failed linking/copying %s\n", fn.c_str());
            return 1;
        }
    }
    if (!stage.publish(out_dir)) {
        fprintf(stderr, "publishing %s failed: %s\n", out_dir.c_str(), strerror(errno));
        return 1;
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double rel_l2 = sqrt(total_stats.sum_err_sq / total_stats.sum_sig_sq);
    const double sqnr_db = -20.0 * log10(rel_l2);
    printf("DONE in %.1fs | %s validated [PASS] | ALL 41 layers SQNR=%.2f dB relL2=%.6f maxAbs=%.6f\n",
           elapsed, final_exp_path.c_str(), sqnr_db, rel_l2, total_stats.max_abs_err);
    return 0;
}

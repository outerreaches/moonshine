/*
 * Multi-threaded SafeTensors -> LING33PACK (ROLE_DSPARK) converter for
 * inclusionAI/Ling-3.3-flash-dspark (LingV3ForCausalLMDSparkMLA).
 *
 * Features:
 *   - Validates all 1,204 BF16/F32 tensors in draft_model.safetensors fail-closed.
 *   - Pre-splits dspark.layers.{0,1,2}.attention.kv_b_proj.weight [16384, 512] into
 *     absorbed BF16 w_kc [64, 128, 512] and w_vc [64, 512, 128] matching SGLang.
 *   - Packs all 3 layers x 128 routed experts into contiguous slabs in either:
 *       * mxfp4 (default): 3.71 GiB total (0.72 GiB BF16 static + 2.99 GiB MXFP4 routed)
 *       * bf16  (lossless): 11.97 GiB total
 *   - Zero external dependencies (C++17 + k3_json + k3_sha256 + pthreads).
 */

#include "k3_json.h"
#include "k3_sha256.h"
#include "ling33_architecture.h"

#include <fcntl.h>
#include <sys/mman.h>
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
#include <unordered_map>
#include <vector>

namespace {

struct StTensor {
    std::string name;
    uint32_t    dtype = 0u;
    uint32_t    ndim = 0u;
    uint64_t    shape[4] = { 0u, 0u, 0u, 0u };
    uint64_t    off = 0u;
    uint64_t    nbytes = 0u;
};

struct OutEntry {
    std::string          name;
    uint32_t             dtype = 0u;
    uint32_t             ndim = 0u;
    uint64_t             shape[4] = { 0u, 0u, 0u, 0u };
    const uint8_t       *ext_ptr = nullptr; /* points into mmap if non-null */
    std::vector<uint8_t> owned;             /* used if transformed/packed */
    uint64_t             nbytes = 0u;
    uint64_t             file_off = 0u;
};

static double now_s()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static uint64_t align_up(uint64_t x, uint64_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static inline float bf16_to_f32(uint16_t h)
{
    uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static bool quantize_bf16_to_mxfp4(uint8_t *dst, const uint16_t *src, size_t n_elems)
{
    if ((n_elems & 31u) != 0u) return false;
    static constexpr float kMids[7] = { 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f };
    const size_t n_blks = n_elems >> 5u;
    for (size_t b = 0u; b < n_blks; ++b) {
        const uint16_t *sb = src + (b << 5u);
        float vals[32];
        float amax = 0.0f;
        for (size_t j = 0u; j < 32u; ++j) {
            const float v = bf16_to_f32(sb[j]);
            if (!std::isfinite(v)) return false;
            vals[j] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        uint8_t *ob = dst + b * 17u;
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
        for (size_t j = 0u; j < 32u; ++j) {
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
        for (size_t j = 0u; j < 16u; ++j) {
            ob[1u + j] = static_cast<uint8_t>((codes[j] & 0x0Fu) | ((codes[16u + j] & 0x0Fu) << 4u));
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

static bool parse_safetensors_header(const uint8_t *base,
                                     size_t         file_size,
                                     uint64_t      *out_data_base,
                                     std::unordered_map<std::string, StTensor> &out_map)
{
    if (file_size < 16u) return false;
    uint64_t hdr_len = 0u;
    std::memcpy(&hdr_len, base, 8u);
    if (hdr_len == 0u || 8u + hdr_len > file_size) return false;
    *out_data_base = 8u + hdr_len;

    k3_json_document doc;
    char jerr[256];
    if (!k3_json_parse(&doc, reinterpret_cast<const char *>(base + 8u), hdr_len, jerr, sizeof jerr)) {
        std::fprintf(stderr, "JSON parse error: %s\n", jerr);
        return false;
    }
    if (doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        return false;
    }
    for (int32_t ktok = doc.tokens[doc.root].first_child; ktok >= 0; ) {
        const int32_t vtok = doc.tokens[ktok].next_sibling;
        if (vtok < 0) { k3_json_document_free(&doc); return false; }
        const int32_t next_ktok = doc.tokens[vtok].next_sibling;

        char *key = nullptr;
        if (!k3_json_string_dup(&doc, ktok, &key, jerr, sizeof jerr)) {
            k3_json_document_free(&doc);
            return false;
        }
        std::string sname(key);
        std::free(key);
        if (sname == "__metadata__") { ktok = next_ktok; continue; }
        if (doc.tokens[vtok].type != K3_JSON_OBJECT) { k3_json_document_free(&doc); return false; }

        const int32_t jdtype = k3_json_object_get(&doc, vtok, "dtype");
        const int32_t jshape = k3_json_object_get(&doc, vtok, "shape");
        const int32_t joffs  = k3_json_object_get(&doc, vtok, "data_offsets");
        if (jdtype < 0 || jshape < 0 || joffs < 0 ||
            doc.tokens[jshape].type != K3_JSON_ARRAY ||
            doc.tokens[joffs].type != K3_JSON_ARRAY || doc.tokens[joffs].size != 2u) {
            k3_json_document_free(&doc);
            return false;
        }
        StTensor st;
        st.name = sname;
        if (k3_json_string_equal(&doc, jdtype, "BF16")) st.dtype = LING33_DTYPE_BF16;
        else if (k3_json_string_equal(&doc, jdtype, "F32")) st.dtype = LING33_DTYPE_F32;
        else {
            std::fprintf(stderr, "unexpected dtype for %s\n", sname.c_str());
            k3_json_document_free(&doc);
            return false;
        }
        st.ndim = static_cast<uint32_t>(doc.tokens[jshape].size);
        if (st.ndim == 0u || st.ndim > 4u) { k3_json_document_free(&doc); return false; }
        for (uint32_t d = 0u; d < st.ndim; ++d) {
            const int32_t dt = k3_json_array_get(&doc, jshape, d);
            if (dt < 0 || !k3_json_u64(&doc, dt, &st.shape[d])) { k3_json_document_free(&doc); return false; }
        }
        uint64_t s0 = 0u, s1 = 0u;
        const int32_t o0 = k3_json_array_get(&doc, joffs, 0u);
        const int32_t o1 = k3_json_array_get(&doc, joffs, 1u);
        if (o0 < 0 || o1 < 0 || !k3_json_u64(&doc, o0, &s0) || !k3_json_u64(&doc, o1, &s1) ||
            s1 < s0 || *out_data_base + s1 > file_size) {
            k3_json_document_free(&doc);
            return false;
        }
        st.off = *out_data_base + s0;
        st.nbytes = s1 - s0;
        out_map.emplace(st.name, st);
        ktok = next_ktok;
    }
    k3_json_document_free(&doc);
    return true;
}

static bool require_tensor(const std::unordered_map<std::string, StTensor> &map,
                           const std::string &name,
                           uint32_t dtype,
                           std::initializer_list<uint64_t> shape,
                           StTensor &out)
{
    auto it = map.find(name);
    if (it == map.end()) {
        std::fprintf(stderr, "missing required DSpark tensor: %s\n", name.c_str());
        return false;
    }
    const StTensor &t = it->second;
    if (t.dtype != dtype || t.ndim != shape.size()) {
        std::fprintf(stderr, "dtype/ndim mismatch for %s\n", name.c_str());
        return false;
    }
    uint32_t idx = 0u;
    for (uint64_t dim : shape) {
        if (t.shape[idx++] != dim) {
            std::fprintf(stderr, "shape mismatch for %s\n", name.c_str());
            return false;
        }
    }
    const uint64_t exp_b = ling33_dtype_nbytes(t.dtype, t.ndim, t.shape);
    if (t.nbytes != exp_b) {
        std::fprintf(stderr, "byte-length mismatch for %s\n", name.c_str());
        return false;
    }
    out = t;
    return true;
}

} /* namespace */

int main(int argc, char **argv)
{
    const char *in_path = nullptr;
    const char *out_path = nullptr;
    bool use_mxfp4 = true;
    uint32_t n_threads = std::max(1u, std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (std::strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            const char *f = argv[++i];
            if (std::strcmp(f, "mxfp4") == 0) use_mxfp4 = true;
            else if (std::strcmp(f, "bf16") == 0) use_mxfp4 = false;
            else { std::fprintf(stderr, "bad --format %s (expected mxfp4|bf16)\n", f); return 2; }
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = std::max(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        } else {
            std::fprintf(stderr, "Usage: %s --in <draft_model.safetensors> --out <dspark.ling33> [--format mxfp4|bf16] [--threads N]\n", argv[0]);
            return 2;
        }
    }
    if (!in_path || !out_path) {
        std::fprintf(stderr, "Usage: %s --in <draft_model.safetensors> --out <dspark.ling33> [--format mxfp4|bf16] [--threads N]\n", argv[0]);
        return 2;
    }

    const double t0 = now_s();
    const int ifd = open(in_path, O_RDONLY);
    if (ifd < 0) { std::perror("open input"); return 1; }
    struct stat st_in;
    if (fstat(ifd, &st_in) != 0 || st_in.st_size < 16) {
        std::perror("fstat input");
        close(ifd);
        return 1;
    }
    const size_t in_size = static_cast<size_t>(st_in.st_size);
    void *mapped = mmap(nullptr, in_size, PROT_READ, MAP_PRIVATE, ifd, 0);
    close(ifd);
    if (mapped == MAP_FAILED) { std::perror("mmap input"); return 1; }
    const uint8_t *base = static_cast<const uint8_t *>(mapped);

    uint64_t data_base = 0u;
    std::unordered_map<std::string, StTensor> smap;
    if (!parse_safetensors_header(base, in_size, &data_base, smap)) {
        std::fprintf(stderr, "failed parsing %s\n", in_path);
        munmap(mapped, in_size);
        return 1;
    }
    if (smap.size() != 1204u) {
        std::fprintf(stderr, "expected 1,204 DSpark tensors, found %zu\n", smap.size());
        munmap(mapped, in_size);
        return 1;
    }

    std::vector<OutEntry> entries;
    entries.reserve(64u);

    auto add_direct = [&](const std::string &name, uint32_t dtype, std::initializer_list<uint64_t> shape) -> bool {
        StTensor t;
        if (!require_tensor(smap, name, dtype, shape, t)) return false;
        OutEntry e;
        e.name = name;
        e.dtype = t.dtype;
        e.ndim = t.ndim;
        std::memcpy(e.shape, t.shape, sizeof e.shape);
        e.ext_ptr = base + t.off;
        e.nbytes = t.nbytes;
        entries.push_back(std::move(e));
        return true;
    };

    bool ok = true;
    ok = ok && add_direct("dspark.target_proj.weight",          LING33_DTYPE_BF16, { 4096u, 12288u });
    ok = ok && add_direct("dspark.target_norm.weight",          LING33_DTYPE_BF16, { 4096u });
    ok = ok && add_direct("dspark.final_layernorm.weight",      LING33_DTYPE_BF16, { 4096u });
    ok = ok && add_direct("dspark.markov_head.markov_w1.weight",LING33_DTYPE_BF16, { 157184u, 256u });
    ok = ok && add_direct("dspark.markov_head.markov_w2.weight",LING33_DTYPE_BF16, { 157184u, 256u });
    ok = ok && add_direct("dspark.confidence_head.proj.weight", LING33_DTYPE_BF16, { 1u, 4352u });
    ok = ok && add_direct("dspark.confidence_head.proj.bias",   LING33_DTYPE_BF16, { 1u });

    const uint64_t bf16_proj_b   = 1280ull * 4096ull * 2ull; /* 10,485,760 B */
    const uint64_t bf16_slot_b   = 3ull * bf16_proj_b;       /* 31,457,280 B (7,680 * 4096) */
    const uint64_t expert_slot_b = use_mxfp4 ? LING33_MXFP4_EXPERT_SLOT_BYTES : bf16_slot_b;
    const uint64_t proj_b        = use_mxfp4 ? LING33_MXFP4_PROJ_BYTES : bf16_proj_b;

    for (uint32_t L = 0u; L < LING33_DSPARK_LAYER_COUNT && ok; ++L) {
        const std::string p = "dspark.layers." + std::to_string(L) + ".";
        ok = ok && add_direct(p + "input_layernorm.weight",                LING33_DTYPE_BF16, { 4096u });
        ok = ok && add_direct(p + "post_attention_layernorm.weight",       LING33_DTYPE_BF16, { 4096u });
        ok = ok && add_direct(p + "attention.q_a_proj.weight",             LING33_DTYPE_BF16, { 1536u, 4096u });
        ok = ok && add_direct(p + "attention.q_a_layernorm.weight",        LING33_DTYPE_BF16, { 1536u });
        ok = ok && add_direct(p + "attention.q_b_proj.weight",             LING33_DTYPE_BF16, { 12288u, 1536u });
        ok = ok && add_direct(p + "attention.kv_a_proj_with_mqa.weight",   LING33_DTYPE_BF16, { 576u, 4096u });
        ok = ok && add_direct(p + "attention.kv_a_layernorm.weight",       LING33_DTYPE_BF16, { 512u });
        ok = ok && add_direct(p + "attention.g_proj.weight",               LING33_DTYPE_BF16, { 64u, 4096u });
        ok = ok && add_direct(p + "attention.dense.weight",                LING33_DTYPE_BF16, { 4096u, 8192u });
        ok = ok && add_direct(p + "mlp.gate.weight",                       LING33_DTYPE_BF16, { 128u, 4096u });
        ok = ok && add_direct(p + "mlp.gate.expert_bias",                  LING33_DTYPE_F32,  { 128u });
        ok = ok && add_direct(p + "mlp.shared_experts.gate_proj.weight",   LING33_DTYPE_BF16, { 1280u, 4096u });
        ok = ok && add_direct(p + "mlp.shared_experts.up_proj.weight",     LING33_DTYPE_BF16, { 1280u, 4096u });
        ok = ok && add_direct(p + "mlp.shared_experts.down_proj.weight",   LING33_DTYPE_BF16, { 4096u, 1280u });
        if (!ok) break;

        /* Pre-split kv_b_proj [16384, 512] -> w_kc [64, 128, 512] and w_vc [64, 512, 128] (exact SGLang match) */
        StTensor kvb;
        if (!require_tensor(smap, p + "attention.kv_b_proj.weight", LING33_DTYPE_BF16, { 16384u, 512u }, kvb)) {
            ok = false;
            break;
        }
        const uint16_t *kvb_src = reinterpret_cast<const uint16_t *>(base + kvb.off);
        OutEntry e_wkc, e_wvc;
        e_wkc.name = p + "attention.w_kc.weight";
        e_wkc.dtype = LING33_DTYPE_BF16; e_wkc.ndim = 3u;
        e_wkc.shape[0] = 64u; e_wkc.shape[1] = 128u; e_wkc.shape[2] = 512u;
        e_wkc.nbytes = 64ull * 128ull * 512ull * 2ull;
        e_wkc.owned.resize(e_wkc.nbytes);

        e_wvc.name = p + "attention.w_vc.weight";
        e_wvc.dtype = LING33_DTYPE_BF16; e_wvc.ndim = 3u;
        e_wvc.shape[0] = 64u; e_wvc.shape[1] = 512u; e_wvc.shape[2] = 128u;
        e_wvc.nbytes = 64ull * 512ull * 128ull * 2ull;
        e_wvc.owned.resize(e_wvc.nbytes);

        uint16_t *wkc_dst = reinterpret_cast<uint16_t *>(e_wkc.owned.data());
        uint16_t *wvc_dst = reinterpret_cast<uint16_t *>(e_wvc.owned.data());
        for (uint32_t h = 0u; h < 64u; ++h) {
            const uint16_t *h_base = kvb_src + static_cast<size_t>(h) * 256u * 512u;
            /* First 128 rows of head h -> w_kc[h, 0..127, 0..511] */
            std::memcpy(wkc_dst + static_cast<size_t>(h) * 128u * 512u, h_base, 128u * 512u * 2u);
            /* Last 128 rows of head h [d, r] transposed -> w_vc[h, r, d] */
            const uint16_t *v_base = h_base + 128u * 512u;
            uint16_t *vd = wvc_dst + static_cast<size_t>(h) * 512u * 128u;
            for (uint32_t d = 0u; d < 128u; ++d) {
                for (uint32_t r = 0u; r < 512u; ++r) {
                    vd[r * 128u + d] = v_base[d * 512u + r];
                }
            }
        }
        entries.push_back(std::move(e_wkc));
        entries.push_back(std::move(e_wvc));

        /* Validate all 128 routed experts x 3 projections for layer L */
        std::vector<const uint16_t *> g_ptrs(128u), u_ptrs(128u), d_ptrs(128u);
        for (uint32_t e = 0u; e < LING33_DSPARK_ROUTED_EXPERTS && ok; ++e) {
            const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            StTensor tg, tu, td;
            ok = ok && require_tensor(smap, ep + "gate_proj.weight", LING33_DTYPE_BF16, { 1280u, 4096u }, tg);
            ok = ok && require_tensor(smap, ep + "up_proj.weight",   LING33_DTYPE_BF16, { 1280u, 4096u }, tu);
            ok = ok && require_tensor(smap, ep + "down_proj.weight", LING33_DTYPE_BF16, { 4096u, 1280u }, td);
            if (ok) {
                g_ptrs[e] = reinterpret_cast<const uint16_t *>(base + tg.off);
                u_ptrs[e] = reinterpret_cast<const uint16_t *>(base + tu.off);
                d_ptrs[e] = reinterpret_cast<const uint16_t *>(base + td.off);
            }
        }
        if (!ok) break;

        OutEntry e_slab;
        e_slab.name = p + "experts.slab";
        e_slab.dtype = LING33_DTYPE_U8;
        e_slab.ndim = 2u;
        e_slab.shape[0] = LING33_DSPARK_ROUTED_EXPERTS;
        e_slab.shape[1] = expert_slot_b;
        e_slab.nbytes = static_cast<uint64_t>(LING33_DSPARK_ROUTED_EXPERTS) * expert_slot_b;
        e_slab.owned.resize(e_slab.nbytes);

        std::atomic<uint32_t> next_e{ 0u };
        std::atomic<bool> failed{ false };
        auto worker = [&]() {
            for (;;) {
                const uint32_t e = next_e.fetch_add(1u);
                if (e >= LING33_DSPARK_ROUTED_EXPERTS || failed.load()) break;
                uint8_t *dst = e_slab.owned.data() + static_cast<size_t>(e) * expert_slot_b;
                if (use_mxfp4) {
                    if (!quantize_bf16_to_mxfp4(dst + 0u * proj_b, g_ptrs[e], 1280u * 4096u) ||
                        !quantize_bf16_to_mxfp4(dst + 1u * proj_b, u_ptrs[e], 1280u * 4096u) ||
                        !quantize_bf16_to_mxfp4(dst + 2u * proj_b, d_ptrs[e], 4096u * 1280u)) {
                        failed.store(true);
                        break;
                    }
                } else {
                    std::memcpy(dst + 0u * proj_b, g_ptrs[e], bf16_proj_b);
                    std::memcpy(dst + 1u * proj_b, u_ptrs[e], bf16_proj_b);
                    std::memcpy(dst + 2u * proj_b, d_ptrs[e], bf16_proj_b);
                }
            }
        };
        std::vector<std::thread> pool;
        const uint32_t nt = std::min(n_threads, LING33_DSPARK_ROUTED_EXPERTS);
        for (uint32_t t = 0u; t < nt; ++t) pool.emplace_back(worker);
        for (auto &th : pool) th.join();
        if (failed.load()) {
            std::fprintf(stderr, "non-finite BF16 weight detected while packing L%u experts\n", L);
            ok = false;
            break;
        }
        entries.push_back(std::move(e_slab));
    }

    if (!ok) {
        munmap(mapped, in_size);
        return 1;
    }

    /* Compute 4096-B aligned LING33PACK layout */
    const uint64_t hdr_bytes = sizeof(ling33_pack_header);
    const uint64_t dir_bytes = static_cast<uint64_t>(entries.size()) * sizeof(ling33_pack_tensor);
    const uint64_t data_off  = align_up(hdr_bytes + dir_bytes, LING33_PACK_ALIGN);
    uint64_t cur = data_off;
    for (auto &e : entries) {
        e.file_off = cur;
        cur = align_up(cur + e.nbytes, LING33_PACK_ALIGN);
    }
    const uint64_t total_bytes = cur;

    ling33_pack_header hdr;
    std::memset(&hdr, 0, sizeof hdr);
    std::memcpy(hdr.magic, LING33_PACK_MAGIC, 8u);
    hdr.version       = LING33_PACK_VERSION;
    hdr.role          = LING33_PACK_ROLE_DSPARK;
    hdr.tensor_count  = static_cast<uint32_t>(entries.size());
    hdr.flags         = use_mxfp4 ? LING33_PACK_FLAG_EXPERTS_MXFP4 : LING33_PACK_FLAG_EXPERTS_BF16;
    hdr.data_offset   = data_off;
    hdr.total_bytes   = total_bytes;
    hdr.layer_index   = 0u;
    hdr.expert_format = use_mxfp4 ? static_cast<uint32_t>(LING33_EXPERT_FMT_MXFP4) : 2u;
    hdr.expert_stride = expert_slot_b;

    const std::string tmp_path = std::string(out_path) + ".tmp";
    const int ofd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) {
        std::perror("open output");
        munmap(mapped, in_size);
        return 1;
    }

    k3_sha256_ctx sha;
    k3_sha256_init(&sha);
    const std::vector<uint8_t> zeros(LING33_PACK_ALIGN, 0u);

    ok = write_all(ofd, &hdr, sizeof hdr, &sha);
    for (size_t i = 0u; i < entries.size() && ok; ++i) {
        ling33_pack_tensor te;
        std::memset(&te, 0, sizeof te);
        std::strncpy(te.name, entries[i].name.c_str(), LING33_PACK_NAME_MAX - 1u);
        te.dtype  = entries[i].dtype;
        te.ndim   = entries[i].ndim;
        std::memcpy(te.shape, entries[i].shape, sizeof te.shape);
        te.offset = entries[i].file_off;
        te.nbytes = entries[i].nbytes;
        ok = write_all(ofd, &te, sizeof te, &sha);
    }
    const uint64_t pre_pad = data_off - (hdr_bytes + dir_bytes);
    if (ok && pre_pad > 0u) ok = write_all(ofd, zeros.data(), pre_pad, &sha);

    for (size_t i = 0u; i < entries.size() && ok; ++i) {
        const uint8_t *ptr = entries[i].ext_ptr ? entries[i].ext_ptr : entries[i].owned.data();
        ok = write_all(ofd, ptr, entries[i].nbytes, &sha);
        const uint64_t pad = align_up(entries[i].file_off + entries[i].nbytes, LING33_PACK_ALIGN) -
                             (entries[i].file_off + entries[i].nbytes);
        if (ok && pad > 0u) ok = write_all(ofd, zeros.data(), pad, &sha);
    }

    if (ok && fsync(ofd) != 0) ok = false;
    close(ofd);
    munmap(mapped, in_size);
    if (!ok) {
        unlink(tmp_path.c_str());
        std::fprintf(stderr, "write failed for %s\n", out_path);
        return 1;
    }
    if (rename(tmp_path.c_str(), out_path) != 0) {
        unlink(tmp_path.c_str());
        std::perror("rename");
        return 1;
    }

    uint8_t digest[32];
    k3_sha256_final(&sha, digest);
    char hex[65];
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[i * 2]     = kHex[digest[i] >> 4];
        hex[i * 2 + 1] = kHex[digest[i] & 0x0F];
    }
    hex[64] = '\0';
    const double dt = now_s() - t0;
    std::printf("wrote %s (%s, %.2f GiB, %zu tensors, sha256=%s) in %.2fs\n",
                out_path, use_mxfp4 ? "mxfp4" : "bf16",
                static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                entries.size(), hex, dt);
    return 0;
}

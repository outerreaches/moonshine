#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "hy41_worker.h"

#include "ergo_expert_cache.h"
#include "hy41_rocm_ops.h"
#include "hy41_tokenizer.h"
#include "k3_io_uring.h"
#include "k3_json.h"
#include "nc5f_spec_sample.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kDefaultMaxContext    = 32768u;
constexpr uint32_t kMaxKvSlots           = 8u;
constexpr uint32_t kEngramIoMaxSlots     = 512u;
constexpr size_t   kEngramIoSlotBytes    = 8192u; /* 2 x 4096 B handles any page-straddling row */
constexpr uint32_t kSyntheticVocab       = 1024u;
constexpr uint32_t kSyntheticEngRows     = 256u;
constexpr uint32_t kDflyDraftTopkStride   = HY41_INDEX_TOP_K + HY41_DFLY_BLOCK_SIZE; /* 2056 */
constexpr uint32_t kDefaultDflyMaxDraft   = 7u;
constexpr uint32_t kBf16WaveExperts       = 8u; /* 8 experts/wave x 2 halves = 16 double-buffered slots */
constexpr uint32_t kBf16StageSlots        = kBf16WaveExperts * 2u; /* 16 x 13.5 MiB = 216 MiB */
constexpr uint32_t kBf16IoUringBuffers    = kBf16StageSlots * 2u;  /* 2 iovs/slot: gate_up(9M) + down(4.5M) */
constexpr uint64_t kBf16SafetyMarginBytes = UINT64_C(22) * 1024u * 1024u * 1024u;
constexpr double   kBf16CacheHalfLife     = 16.0;

static bool set_err(char *error, size_t size, const char *fmt, ...)
{
    if (error && size > 0u) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return false;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
}

static uint64_t align_up_u64(uint64_t x, uint64_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static uint64_t read_proc_mem_available_bytes(void)
{
    FILE *fp = fopen("/proc/meminfo", "rb");
    if (!fp) return 0u;
    char line[256];
    uint64_t avail_kb = 0u;
    while (fgets(line, sizeof line, fp)) {
        if (strncmp(line, "MemAvailable:", 13u) == 0) {
            (void)sscanf(line + 13u, " %" SCNu64, &avail_kb);
            break;
        }
    }
    fclose(fp);
    return avail_kb * 1024u;
}

static bool pwrite_exact(int fd, const void *buf, size_t nbytes, uint64_t off)
{
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    size_t done = 0u;
    while (done < nbytes) {
        ssize_t w = pwrite(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

static uint64_t kv_crc64_ecma(uint64_t crc, const void *data, size_t len)
{
    /* Reflected CRC64 with the v1 polynomial, seed and final complement.
     * Each successive slice adds one trailing zero byte to the previous one. */
    struct crc_tables {
        uint64_t t[8][256];
        crc_tables() {
            for (uint64_t i = 0u; i < 256u; ++i) {
                uint64_t c = i;
                for (int b = 0; b < 8; ++b) {
                    c = (c & 1u) ? (UINT64_C(0xC96C5795D7870F42) ^ (c >> 1u)) : (c >> 1u);
                }
                t[0][i] = c;
            }
            for (unsigned j = 1; j < 8; ++j) {
                for (unsigned i = 0; i < 256; ++i) {
                    const uint64_t c = t[j - 1][i];
                    t[j][i] = t[0][c & 0xffu] ^ (c >> 8u);
                }
            }
        }
    };
    static const crc_tables tables;
    const auto &t = tables.t;
    const uint8_t *p = static_cast<const uint8_t *>(data);
    crc = ~crc;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (len >= 8u) {
        uint64_t x;
        memcpy(&x, p, sizeof x);
        x ^= crc;
        crc = t[7][ x         & 0xffu] ^ t[6][(x >>  8u) & 0xffu] ^
              t[5][(x >> 16u) & 0xffu] ^ t[4][(x >> 24u) & 0xffu] ^
              t[3][(x >> 32u) & 0xffu] ^ t[2][(x >> 40u) & 0xffu] ^
              t[1][(x >> 48u) & 0xffu] ^ t[0][ x >> 56u];
        p += 8u;
        len -= 8u;
    }
#endif
    for (size_t i = 0u; i < len; ++i) {
        crc = t[0][(crc ^ p[i]) & 0xffu] ^ (crc >> 8u);
    }
    return ~crc;
}

static bool pread_exact(int fd, void *buf, size_t nbytes, uint64_t off)
{
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t got = 0u;
    while (got < nbytes) {
        ssize_t r = pread(fd, p + got, nbytes - got, static_cast<off_t>(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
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
    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
    float f;
    memcpy(&f, &bits, 4u);
    return f;
}

static int32_t dfly_target_layer_to_plane(uint32_t layer)
{
    for (uint32_t dl = 0u; dl < HY41_DFLY_LAYER_COUNT; ++dl) {
        if (static_cast<uint32_t>(hy41_dfly_target_kv_layer(dl)) == layer) {
            return static_cast<int32_t>(dl);
        }
    }
    return -1;
}

struct hy41_mat_ref {
    const void     *weight;
    const uint16_t *scale_bf16;
    bool            is_fp8;
};

struct hy41_layer_weights {
    const uint16_t *input_layernorm;
    const uint16_t *post_attention_layernorm;

    /* iHC attn & mlp (native FP32) */
    const float    *hc_attn_fn;
    const float    *hc_attn_scale;
    const float    *hc_attn_base;
    const float    *hc_mlp_fn;
    const float    *hc_mlp_scale;
    const float    *hc_mlp_base;

    /* Gated MLA */
    const uint16_t *q_a_proj;
    const uint16_t *q_a_layernorm;
    hy41_mat_ref    q_b_proj;
    const uint16_t *kv_a_proj_with_mqa;
    const uint16_t *kv_a_layernorm;
    const uint16_t *kv_b_proj;
    const float    *learnable_sink_param;
    hy41_mat_ref    linear_gate;
    hy41_mat_ref    o_proj;
    const uint16_t *post_proj_norm;

    /* IndexPool (DSA layers only; pooling weights & key_norm are native FP32) */
    const uint16_t *idx_query_proj;
    const uint16_t *idx_head_weight_proj;
    const uint16_t *idx_token_key_proj;
    const uint16_t *idx_token_key_norm;
    const float    *idx_key_val_proj;
    const float    *idx_key_gate_proj;
    const float    *idx_intra_group_ape;
    const float    *idx_key_norm;

    /* Dense L0 */
    const uint16_t *dense_gate_proj;
    const uint16_t *dense_up_proj;
    const uint16_t *dense_down_proj;
    const uint16_t *dense_post_fc2_norm;

    /* LatentMoE L1..41 */
    const uint16_t *moe_gate_weight;
    const float    *moe_gate_bias_f32;
    const uint16_t *moe_routed_down;
    const uint16_t *moe_routed_up;
    const uint16_t *moe_shared_gate;
    const uint16_t *moe_shared_up;
    const uint16_t *moe_shared_down;
    const uint16_t *moe_combine_norm;
    const uint32_t *moe_exp_gate_up_packed;
    const int8_t   *moe_exp_gate_up_i8;
    const uint16_t *moe_exp_gate_up_scale;
    const uint32_t *moe_exp_down_packed;
    const int8_t   *moe_exp_down_i8;
    const uint16_t *moe_exp_down_scale;

    /* Engram spine (layers 1, 11, 21, 31) */
    const uint16_t *engram_lookup_gamma;
    const uint16_t *engram_kv_proj_w;
    const uint16_t *engram_kv_proj_b;
    const uint16_t *engram_norm_key;
    const uint16_t *engram_norm_query;
    const uint16_t *engram_pre_gamma;
    const uint16_t *engram_per_hc_scales;
};

struct hy41_dfly_layer_weights {
    const uint16_t *input_layernorm;
    const uint16_t *post_attention_layernorm;
    const uint16_t *q_a_proj;
    const uint16_t *q_a_layernorm;
    hy41_mat_ref    q_b_proj;
    const uint16_t *kv_a_proj_with_mqa;
    const uint16_t *kv_a_layernorm;
    const uint16_t *kv_b_proj;
    const float    *learnable_sink_f32;
    hy41_mat_ref    linear_gate;
    hy41_mat_ref    o_proj;
    const uint16_t *post_proj_norm;
    hy41_mat_ref    mlp_gate_proj;
    hy41_mat_ref    mlp_up_proj;
    hy41_mat_ref    mlp_down_proj;
};

struct hy41_dfly_weights {
    hy41_dfly_layer_weights layers[HY41_DFLY_LAYER_COUNT];
    const uint16_t *final_norm;
    hy41_mat_ref    lm_head;
    const uint16_t *mtp_eh_proj;
    const uint16_t *mtp_enorm;
    const uint16_t *mtp_hnorm;
    const uint16_t *mtp_gate;
    const uint16_t *mtp_gate1;
    const uint16_t *mtp_gate2;
    const uint16_t *conf_w;
    const uint16_t *conf_b;
    const uint16_t *lc_hidden_norm;
    const uint16_t *lc_embed_norm;
    const uint16_t *lc_slot_scale;
    const uint32_t *lc_gate_packed;
    const uint16_t *lc_gate_scale;
    const uint32_t *lc_up_packed;
    const uint16_t *lc_up_scale;
    const uint32_t *lc_down_packed;
    const uint16_t *lc_down_scale;
    const uint32_t *lc_out_packed;
    const uint16_t *lc_out_scale;
    bool            lc_is_bf16;
    const uint16_t *lc_gate_bf16;
    const uint16_t *lc_up_bf16;
    const uint16_t *lc_down_bf16;
    const uint16_t *lc_out_bf16;
};

struct hy41_kv_slot_state {
    uint32_t  capacity;            /* physical context limit, retained on reset */
    uint16_t *dsa_kv_cache[HY41_DSA_LAYER_COUNT];        /* [max_context, 576] FP16 */
    uint16_t *dsa_indexpool_cache[HY41_DSA_LAYER_COUNT]; /* [max_groups, 128] FP16 */
    float    *dsa_indexpool_carry[HY41_DSA_LAYER_COUNT]; /* [4, 128] F32 */
    float    *dsa_tk_ring[HY41_DSA_LAYER_COUNT];         /* [16, 128] F32 for exact rewind */
    uint16_t *swa_kv_cache[HY41_SWA_LAYER_COUNT];        /* [swa_ring_cap, 576] FP16 */
    float    *dfly_target_hidden;                        /* [3072] F32 (last committed token) */
    int32_t  *dfly_target_topk;                          /* [5, 2048] int32 */

    uint32_t  seq_pos;
    uint32_t  tk_ring_pos[16]; /* exact logical pos stored in dsa_tk_ring[slot], or UINT32_MAX */
    uint32_t *swa_ring_pos;    /* [swa_ring_cap] exact logical pos in swa_kv_cache[slot], or UINT32_MAX */
    int32_t   mrope_delta;
    int32_t   mrope_ring[16][3];
    uint32_t  engram_prev[2];
    bool      dfly_state_valid;
    uint32_t  dfly_state_seq_pos;
};

static bool linear_f32(float              *out,
                       const hy41_mat_ref &mat,
                       const float        *in,
                       uint32_t            T,
                       uint32_t            rows,
                       uint32_t            cols,
                       hipStream_t         stream,
                       float              *pack_scratch = nullptr)
{
    if (mat.is_fp8) {
        return hy41_rocm_fp8_block128_matmul_f32(
            out, static_cast<const uint8_t *>(mat.weight), mat.scale_bf16, in, T, rows, cols, stream);
    }
    if (pack_scratch && T >= 9u) {
        return hy41_rocm_bf16_project_f32(out, static_cast<const uint16_t *>(mat.weight), in, T, rows, cols,
                                          reinterpret_cast<uint16_t *>(pack_scratch), stream);
    }
    return hy41_rocm_bf16_matmul_f32(
        out, static_cast<const uint16_t *>(mat.weight), nullptr, in, T, rows, cols, false, stream);
}

static bool load_manifest_json(const char       *manifest_path,
                               hy41_engram_meta *engram,
                               hy41_variant     *out_variant,
                               bool             *out_engram_q8_0,
                               bool             *out_fp8_attn,
                               char             *error,
                               size_t            error_size)
{
    FILE *fp = fopen(manifest_path, "rb");
    if (!fp) return set_err(error, error_size, "fopen(%s): %s", manifest_path, strerror(errno));
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return set_err(error, error_size, "fseek failed"); }
    long sz = ftell(fp);
    if (sz <= 0 || sz > (16L * 1024L * 1024L)) {
        fclose(fp);
        return set_err(error, error_size, "invalid manifest size %ld", sz);
    }
    rewind(fp);
    char *buf = static_cast<char *>(malloc(static_cast<size_t>(sz) + 1u));
    if (!buf) { fclose(fp); return set_err(error, error_size, "OOM reading manifest"); }
    const size_t nr = fread(buf, 1u, static_cast<size_t>(sz), fp);
    fclose(fp);
    if (nr != static_cast<size_t>(sz)) { free(buf); return set_err(error, error_size, "short read on manifest"); }
    buf[sz] = '\0';

    k3_json_document doc;
    if (!k3_json_parse(&doc, buf, static_cast<size_t>(sz), error, error_size)) {
        free(buf);
        return false;
    }

    const int32_t magic_tok = k3_json_object_get(&doc, doc.root, "magic");
    if (magic_tok < 0 || !k3_json_string_equal(&doc, magic_tok, HY41_BUNDLE_MANIFEST_MAGIC)) {
        k3_json_document_free(&doc); free(buf);
        return set_err(error, error_size, "manifest magic mismatch");
    }

    const int32_t var_tok = k3_json_object_get(&doc, doc.root, "variant");
    if (var_tok >= 0 && k3_json_string_equal(&doc, var_tok, "hy41-flash-int4")) {
        *out_variant = HY41_VARIANT_INT4_NATIVE;
        *out_fp8_attn = true;
    } else if (var_tok >= 0 && k3_json_string_equal(&doc, var_tok, "hy41-flash-bf16")) {
        *out_variant = HY41_VARIANT_BF16_NATIVE;
        *out_fp8_attn = false;
    } else if (var_tok >= 0 && k3_json_string_equal(&doc, var_tok, "hy41-flash-int8")) {
        *out_variant = HY41_VARIANT_INT8_G128;
        *out_fp8_attn = false;
    } else {
        k3_json_document_free(&doc); free(buf);
        return set_err(error, error_size, "unsupported variant in manifest.json");
    }

    const int32_t edt_tok = k3_json_object_get(&doc, doc.root, "engram_dtype");
    *out_engram_q8_0 = (edt_tok >= 0 && k3_json_string_equal(&doc, edt_tok, "q8_0"));

    hy41_engram_meta_init_defaults(engram);
    const int32_t eng_obj = k3_json_object_get(&doc, doc.root, "engram");
    if (eng_obj >= 0 && doc.tokens[eng_obj].type == K3_JSON_OBJECT) {
        uint32_t u = 0u;
        int32_t t;
        if ((t = k3_json_object_get(&doc, eng_obj, "pad_id")) >= 0 && k3_json_u32(&doc, t, &u)) engram->pad_id = u;
        if ((t = k3_json_object_get(&doc, eng_obj, "compressed_pad_id")) >= 0 && k3_json_u32(&doc, t, &u)) engram->compressed_pad_id = u;
        if ((t = k3_json_object_get(&doc, eng_obj, "compressed_vocab_size")) >= 0 && k3_json_u32(&doc, t, &u)) engram->compressed_vocab_size = u;

        const int32_t mults = k3_json_object_get(&doc, eng_obj, "multipliers");
        if (mults < 0 || doc.tokens[mults].type != K3_JSON_ARRAY) {
            k3_json_document_free(&doc); free(buf);
            return set_err(error, error_size, "manifest missing engram.multipliers");
        }
        for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
            const int32_t row = k3_json_array_get(&doc, mults, el);
            if (row < 0 || doc.tokens[row].type != K3_JSON_ARRAY) {
                k3_json_document_free(&doc); free(buf);
                return set_err(error, error_size, "manifest engram.multipliers[%u] missing", el);
            }
            for (uint32_t s = 0u; s < HY41_ENGRAM_MAX_NGRAM; ++s) {
                const int32_t mv = k3_json_array_get(&doc, row, s);
                uint64_t val = 0u;
                if (mv < 0 || !k3_json_u64(&doc, mv, &val) || val == 0u) {
                    k3_json_document_free(&doc); free(buf);
                    return set_err(error, error_size, "manifest engram.multipliers[%u][%u] invalid", el, s);
                }
                engram->multipliers[el][s] = val;
            }
        }
    }

    k3_json_document_free(&doc);
    free(buf);
    return true;
}

} /* namespace */

struct hy41_worker {
    hipStream_t        stream;
    hy41_variant       variant;
    bool               synthetic;
    bool               fp8_attn;
    bool               engram_enabled;
    bool               engram_q8_0;
    bool               engram_direct_io;
    bool               dfly_enabled;
    bool               fast_prefill_attn;
    float              engram_kq_eps;
    uint32_t           vocab_size;
    uint32_t           max_context;
    uint32_t           chunk_size;
    uint32_t           swa_ring_cap;

    /* Multi-slot GPU KV pool */
    uint32_t           kv_slots;
    uint32_t           secondary_context;
    uint32_t           active_slot;
    hy41_kv_slot_state slots[kMaxKvSlots];
    uint64_t           kv_gpu_bytes;

    /* GPU weight arenas */
    uint8_t           *static_arena;
    uint64_t           static_arena_bytes;
    uint8_t           *experts_arena;
    uint8_t           *int8_expert_slab[HY41_MOE_LAYER_COUNT]; /* 41 x ~3.43 GiB per-layer slabs */
    uint64_t           experts_arena_bytes;
    uint8_t           *dfly_arena;
    uint64_t           dfly_arena_bytes;
    float             *dfly_sinks_f32; /* [5, 32] F32 converted from BF16 */

    /* Lossless BF16 experts: 41 per-layer GPU slabs (<= 6.75 GiB each) + Global DLFU + zero-copy mapped NVMe streaming */
    bool               bf16_all_resident;
    bool               bf16_has_wmma;
    bool               bf16_exp_pack_open;
    uint32_t           bf16_slots_per_layer; /* 512 if resident, else DLFU slots/layer */
    uint32_t           bf16_cache_slots;     /* 41 * bf16_slots_per_layer */
    uint32_t           bf16_max_tiles;
    hy41_pack_file     bf16_exp_pack;
    uint64_t           bf16_exp_gu_off[HY41_MOE_LAYER_COUNT];
    uint64_t           bf16_exp_dn_off[HY41_MOE_LAYER_COUNT];
    uint16_t          *bf16_cache_slab[HY41_MOE_LAYER_COUNT]; /* 41 x (bf16_slots_per_layer x 13.5 MiB) */
    ergo_expert_cache *bf16_cache;
    hipStream_t        bf16_copy_stream;
    hipEvent_t         bf16_copy_ev[2];       /* H2D admitted copies done for half 0/1 */
    hipEvent_t         bf16_stage_done_ev[2]; /* GPU wave + H2D finished using stage_host/dev for half 0/1 */
    uint8_t           *bf16_stage_host[kBf16StageSlots]; /* 16 x 13.5 MiB 4096-B aligned mapped buffers */
    uint16_t          *bf16_stage_dev[kBf16StageSlots];  /* GPU device pointers for zero-copy unadmitted misses */
    k3_io_uring       *bf16_ring;
    int32_t           *bf16_topk_ids_host;   /* pinned [C * 16] */
    uint32_t          *bf16_sorted_pair_idx_h; /* mapped [C * 16] */
    uint32_t          *bf16_sorted_pair_idx_d;
    uint32_t          *bf16_inv_pair_pos_h;    /* mapped [C * 16] */
    uint32_t          *bf16_inv_pair_pos_d;
    const uint16_t   **bf16_tile_ptr_h;        /* mapped [bf16_max_tiles] */
    const uint16_t   **bf16_tile_ptr_d;
    uint32_t          *bf16_tile_start_h;      /* mapped [bf16_max_tiles] */
    uint32_t          *bf16_tile_start_d;
    uint32_t          *bf16_tile_len_h;        /* mapped [bf16_max_tiles] */
    uint32_t          *bf16_tile_len_d;
    uint16_t          *bf16_sorted_in_bf16;    /* [C * 16, 1536] BF16 */
    float             *bf16_sorted_out_f32;    /* [C * 16, 1536] F32 */
    uint64_t           bf16_expert_hits;
    uint64_t           bf16_expert_misses;
    double             bf16_expert_io_ms;
    uint64_t           bf16_prefill_hits;
    uint64_t           bf16_prefill_misses;
    double             bf16_prefill_io_ms;
    uint64_t           bf16_decode_hits;
    uint64_t           bf16_decode_misses;
    double             bf16_decode_io_ms;
    uint64_t           bf16_admitted_copies;
    double             bf16_stage_wait_ms;

    /* Global weights */
    const uint16_t    *embed_tokens;
    const float       *hc_head_fn;
    const float       *hc_head_scale;
    const float       *hc_head_base;
    const uint16_t    *final_norm;
    const uint16_t    *lm_head;

    hy41_layer_weights layers[HY41_LAYER_COUNT];
    hy41_dfly_weights  dfly;

    /* SSD Engram state */
    hy41_engram_meta   engram_meta;
    hy41_pack_file     engram_pack;
    bool               engram_pack_open;
    uint64_t           engram_table_off[HY41_ENGRAM_LAYER_COUNT];
    uint32_t           engram_row_bytes;
    uint16_t          *synthetic_engram_table_host;
    k3_io_uring       *engram_ring;
    uint16_t           engram_io_slots;
    uint8_t           *engram_io_buf;

    /* 4 per-layer mapped Engram staging slices */
    uint8_t           *engram_rows_host[HY41_ENGRAM_LAYER_COUNT];
    uint8_t           *engram_rows_dev[HY41_ENGRAM_LAYER_COUNT];
    uint8_t           *engram_valid_host[HY41_ENGRAM_LAYER_COUNT];
    uint8_t           *engram_valid_dev[HY41_ENGRAM_LAYER_COUNT];
    uint8_t           *engram_tok_valid_host[HY41_ENGRAM_LAYER_COUNT];
    uint8_t           *engram_tok_valid_dev[HY41_ENGRAM_LAYER_COUNT];
    int64_t           *engram_hash_host; /* [chunk_size, 4, 16] */

    /* Activation scratch buffers (sized for chunk_size) */
    uint32_t          *tok_ids_host;
    uint32_t          *tok_ids_dev;
    int32_t           *pos_host;
    int32_t           *pos_dev;
    int32_t           *pos_xyz_host;          /* [C, 3] */
    int32_t           *pos_xyz_dev;
    int32_t           *idx_first_pos_xyz_host;/* [(C/4 + 2), 3] */
    int32_t           *idx_first_pos_xyz_dev;

    float             *inpL;             /* [C, 4, 3072] */
    float             *cur;              /* [C, 3072] */
    float             *hc_post;          /* [C, 4] */
    float             *engram_normed;    /* [C, 1536] */
    float             *engram_kv;        /* [C, 15360] */

    float             *qr;               /* [C, 1024] */
    float             *q_full;           /* [C, 64 * 256] */
    float             *q_absorbed;       /* [C, 64 * 576] */
    float             *kv_raw;           /* [C, 576] */
    float             *attn_latent;      /* [C, 64 * 512] */
    float             *attn_v;           /* [C, 64 * 256] */
    float             *attn_gate;        /* [C, 64 * 256] */
    float             *attn_o;           /* [C, 3072] */

    float             *idx_tk;           /* [C, 128] */
    float             *idx_groups_f32;   /* [(C/4 + 2), 4, 128] */
    int32_t           *idx_first_pos;    /* [C/4 + 2] */
    float             *idx_iq;           /* [C, 16, 128] */
    float             *idx_hw;           /* [C, 16] */
    size_t             attn_workspace_floats; /* capacity of attn_latent, shared with IndexPool */
    int32_t           *idx_topk;         /* [C, 2048] */

    float             *dense_g;          /* [C, 13824] */
    float             *dense_u;          /* [C, 13824] */
    float             *router_logits;    /* [C, 512] */
    int32_t           *topk_ids;         /* [C, 16] */
    float             *topk_weights;     /* [C, 16] */
    float             *routed_in;        /* [C, 1536] */
    float             *moe_inter;        /* [C, 16, 1536] */
    void              *moe_grouped_scratch;
    size_t             moe_grouped_scratch_bytes;
    float             *routed_lat;       /* [C, 1536] */
    float             *routed_out;       /* [C, 3072] */
    float             *shared_g;         /* [C, 1536] */
    float             *shared_u;         /* [C, 1536] */
    float             *shared_out;       /* [C, 3072] */

    float             *final_h;          /* [1, 3072] */
    float             *rewind_carry_stage[HY41_DSA_LAYER_COUNT]; /* 12 x [4, 128] = 24 KiB atomic rewind staging */
    float             *logits_dev;       /* [1, vocab_size] */
    uint32_t          *argmax_id_dev;    /* [1] */
    float             *argmax_val_dev;   /* [1] */

    /* DFly2.1 + verify scratch (allocated when dfly_enabled) */
    float             *dfly_hidden;      /* [7, 3072] */
    float             *dfly_fused;       /* [3072] */
    float             *dfly_concat;      /* [6144] */
    float             *dfly_mlp_g;       /* [7, 9216] */
    float             *dfly_mlp_u;       /* [7, 9216] */
    float             *dfly_base_logits; /* [7, vocab_size] */
    float             *dfly_lc_g;        /* [3072] */
    float             *dfly_lc_u;        /* [3072] */
    float             *dfly_lc_low;      /* [128] */
    float             *dfly_lc_delta;    /* [vocab_size] */
    int32_t           *dfly_draft_topk;  /* [5, 7, 2056] */
    uint32_t          *dfly_draft_ids_host; /* mapped [8] */
    uint32_t          *dfly_draft_ids_dev;
    float             *dfly_confs_host;  /* mapped [8] */
    float             *dfly_confs_dev;
    float             *verify_final_h;   /* [8, 3072] */
    int32_t           *verify_topk;      /* [5, 8, 2048] */
    float             *verify_logits_dev;/* [8, vocab_size] */
    uint32_t          *verify_argmax_id_host;  /* mapped [8] */
    uint32_t          *verify_argmax_id_dev;
    float             *verify_argmax_val_host; /* mapped [8] */
    float             *verify_argmax_val_dev;
    std::vector<float> *host_tmp_logits; /* lazily allocated for temp > 0 spec sampling */

    uint64_t           scratch_gpu_bytes;
};

static bool alloc_caches_and_scratch(hy41_worker *w, char *error, size_t error_size)
{
    const uint32_t C = w->chunk_size;
    const uint32_t max_groups = (w->max_context + HY41_INDEX_COMPRESS_RATIO - 1u) / HY41_INDEX_COMPRESS_RATIO;
    w->swa_ring_cap = hy41_swa_ring_capacity(C);
    uint64_t kv_bytes = 0u, sc_bytes = 0u;

    auto dalloc = [&](auto **ptr, size_t bytes, uint64_t *acct) -> bool {
        if (hipMalloc(reinterpret_cast<void **>(ptr), bytes) != hipSuccess) return false;
        *acct += bytes;
        return true;
    };
    auto malloc_mapped = [&](auto **h, auto **d, size_t bytes) -> bool {
        return hipHostMalloc(reinterpret_cast<void **>(h), bytes, hipHostMallocMapped) == hipSuccess &&
               hipHostGetDevicePointer(reinterpret_cast<void **>(d), *h, 0) == hipSuccess;
    };

    /* Allocate KV / IndexPool / rewind ring / DFly state for each of w->kv_slots independent slots. */
    for (uint32_t sl = 0u; sl < w->kv_slots; ++sl) {
        hy41_kv_slot_state &ks = w->slots[sl];
        ks.capacity = sl && w->secondary_context ? w->secondary_context : w->max_context;
        const uint32_t groups = (ks.capacity + HY41_INDEX_COMPRESS_RATIO - 1u) / HY41_INDEX_COMPRESS_RATIO;
        for (uint32_t s = 0u; s < HY41_DSA_LAYER_COUNT; ++s) {
            if (!dalloc(&ks.dsa_kv_cache[s],        static_cast<size_t>(ks.capacity) * HY41_KV_CACHE_DIM * 2u, &kv_bytes) ||
                !dalloc(&ks.dsa_indexpool_cache[s], static_cast<size_t>(groups) * HY41_INDEX_HEAD_DIM * 2u, &kv_bytes) ||
                !dalloc(&ks.dsa_indexpool_carry[s], 4u * HY41_INDEX_HEAD_DIM * sizeof(float), &kv_bytes) ||
                !dalloc(&ks.dsa_tk_ring[s],         16u * HY41_INDEX_HEAD_DIM * sizeof(float), &kv_bytes)) {
                return set_err(error, error_size, "hipMalloc DSA KV/IndexPool cache failed (kv_slot=%u dsa=%u)", sl, s);
            }
        }
        for (uint32_t s = 0u; s < HY41_SWA_LAYER_COUNT; ++s) {
            if (!dalloc(&ks.swa_kv_cache[s], static_cast<size_t>(w->swa_ring_cap) * HY41_KV_CACHE_DIM * 2u, &kv_bytes)) {
                return set_err(error, error_size, "hipMalloc SWA KV cache failed (kv_slot=%u swa=%u)", sl, s);
            }
        }
        ks.swa_ring_pos = static_cast<uint32_t *>(malloc(static_cast<size_t>(w->swa_ring_cap) * sizeof(uint32_t)));
        if (!ks.swa_ring_pos) {
            return set_err(error, error_size, "OOM allocating SWA ring position table (kv_slot=%u)", sl);
        }
        if (w->dfly_enabled) {
            if (!dalloc(&ks.dfly_target_hidden, static_cast<size_t>(HY41_HIDDEN_SIZE) * sizeof(float), &kv_bytes) ||
                !dalloc(&ks.dfly_target_topk,   static_cast<size_t>(HY41_DFLY_LAYER_COUNT) * HY41_INDEX_TOP_K * sizeof(int32_t), &kv_bytes)) {
                return set_err(error, error_size, "hipMalloc DFly slot state failed (kv_slot=%u)", sl);
            }
        }
    }
    w->kv_gpu_bytes = kv_bytes;

    /* Scratch activations */
    const uint32_t max_emit_g = (C / 4u) + 2u;
    bool ok = true;
    ok = ok && malloc_mapped(&w->tok_ids_host,           &w->tok_ids_dev,           static_cast<size_t>(C) * sizeof(uint32_t));
    ok = ok && malloc_mapped(&w->pos_host,               &w->pos_dev,               static_cast<size_t>(C) * sizeof(int32_t));
    ok = ok && malloc_mapped(&w->pos_xyz_host,           &w->pos_xyz_dev,           static_cast<size_t>(C) * 3u * sizeof(int32_t));
    ok = ok && malloc_mapped(&w->idx_first_pos_xyz_host, &w->idx_first_pos_xyz_dev, static_cast<size_t>(max_emit_g) * 3u * sizeof(int32_t));
    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        ok = ok && malloc_mapped(&w->engram_rows_host[el],      &w->engram_rows_dev[el],      static_cast<size_t>(C) * HY41_ENGRAM_COLS_PER_LAYER * HY41_ENGRAM_BF16_ROW_BYTES);
        ok = ok && malloc_mapped(&w->engram_valid_host[el],     &w->engram_valid_dev[el],     static_cast<size_t>(C) * HY41_ENGRAM_COLS_PER_LAYER);
        ok = ok && malloc_mapped(&w->engram_tok_valid_host[el], &w->engram_tok_valid_dev[el], static_cast<size_t>(C));
    }
    w->engram_hash_host = static_cast<int64_t *>(calloc(static_cast<size_t>(C) * HY41_ENGRAM_LAYER_COUNT * HY41_ENGRAM_COLS_PER_LAYER, sizeof(int64_t)));
    ok = ok && (w->engram_hash_host != nullptr);

    ok = ok && dalloc(&w->inpL,           static_cast<size_t>(C) * HY41_HC_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->cur,            static_cast<size_t>(C) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->hc_post,        static_cast<size_t>(C) * HY41_HC_MULT * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->engram_normed,  static_cast<size_t>(C) * HY41_ENGRAM_FLAT_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->engram_kv,      static_cast<size_t>(C) * HY41_ENGRAM_KV_OUT_DIM * sizeof(float), &sc_bytes);

    ok = ok && dalloc(&w->qr,             static_cast<size_t>(C) * HY41_Q_LORA_RANK * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->q_full,         static_cast<size_t>(C) * HY41_SWA_HEADS * HY41_QK_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->q_absorbed,     static_cast<size_t>(C) * HY41_SWA_HEADS * HY41_KV_CACHE_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->kv_raw,         static_cast<size_t>(C) * HY41_KV_CACHE_DIM * sizeof(float), &sc_bytes);
    w->attn_workspace_floats = hy41_attn_workspace_floats(C, max_groups);
    ok = ok && dalloc(&w->attn_latent,    w->attn_workspace_floats * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->attn_v,         static_cast<size_t>(C) * HY41_SWA_HEADS * HY41_V_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->attn_gate,      static_cast<size_t>(C) * HY41_SWA_HEADS * HY41_V_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->attn_o,         static_cast<size_t>(C) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);

    ok = ok && dalloc(&w->idx_tk,         static_cast<size_t>(C) * HY41_INDEX_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_groups_f32, static_cast<size_t>(max_emit_g) * 4u * HY41_INDEX_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_first_pos,  static_cast<size_t>(max_emit_g) * sizeof(int32_t), &sc_bytes);
    ok = ok && dalloc(&w->idx_iq,         static_cast<size_t>(C) * HY41_INDEX_Q_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_hw,         static_cast<size_t>(C) * HY41_INDEX_HEADS * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_topk,       static_cast<size_t>(C) * HY41_INDEX_TOP_K * sizeof(int32_t), &sc_bytes);

    ok = ok && dalloc(&w->dense_g,        static_cast<size_t>(C) * HY41_DENSE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->dense_u,        static_cast<size_t>(C) * HY41_DENSE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->router_logits,  static_cast<size_t>(C) * HY41_ROUTED_EXPERTS * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->topk_ids,       static_cast<size_t>(C) * HY41_EXPERTS_PER_TOK * sizeof(int32_t), &sc_bytes);
    ok = ok && dalloc(&w->topk_weights,   static_cast<size_t>(C) * HY41_EXPERTS_PER_TOK * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->routed_in,      static_cast<size_t>(C) * HY41_ROUTED_LATENT_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->moe_inter,      static_cast<size_t>(C) * HY41_EXPERTS_PER_TOK * HY41_MOE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    if (w->variant == HY41_VARIANT_BF16_NATIVE) {
        const uint32_t max_M = C * HY41_EXPERTS_PER_TOK;
        w->bf16_max_tiles = HY41_ROUTED_EXPERTS + (max_M + 7u) / 8u + 16u;
        ok = ok && (hipHostMalloc(reinterpret_cast<void **>(&w->bf16_topk_ids_host),
                                  static_cast<size_t>(max_M) * sizeof(int32_t), hipHostMallocDefault) == hipSuccess);
        ok = ok && malloc_mapped(&w->bf16_sorted_pair_idx_h, &w->bf16_sorted_pair_idx_d, static_cast<size_t>(max_M) * sizeof(uint32_t));
        ok = ok && malloc_mapped(&w->bf16_inv_pair_pos_h,    &w->bf16_inv_pair_pos_d,    static_cast<size_t>(max_M) * sizeof(uint32_t));
        ok = ok && malloc_mapped(&w->bf16_tile_ptr_h,        &w->bf16_tile_ptr_d,        static_cast<size_t>(w->bf16_max_tiles) * sizeof(const uint16_t *));
        ok = ok && malloc_mapped(&w->bf16_tile_start_h,      &w->bf16_tile_start_d,      static_cast<size_t>(w->bf16_max_tiles) * sizeof(uint32_t));
        ok = ok && malloc_mapped(&w->bf16_tile_len_h,        &w->bf16_tile_len_d,        static_cast<size_t>(w->bf16_max_tiles) * sizeof(uint32_t));
        ok = ok && dalloc(&w->bf16_sorted_in_bf16, static_cast<size_t>(max_M) * HY41_ROUTED_LATENT_SIZE * sizeof(uint16_t), &sc_bytes);
        ok = ok && dalloc(&w->bf16_sorted_out_f32, static_cast<size_t>(max_M) * HY41_ROUTED_LATENT_SIZE * sizeof(float), &sc_bytes);
    } else {
        w->moe_grouped_scratch_bytes = hy41_rocm_int4_moe_grouped_scratch_bytes(C, HY41_EXPERTS_PER_TOK, HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE);
        if (w->moe_grouped_scratch_bytes > 0u) {
            ok = ok && dalloc(&w->moe_grouped_scratch, w->moe_grouped_scratch_bytes, &sc_bytes);
        }
    }
    ok = ok && dalloc(&w->routed_lat,     static_cast<size_t>(C) * HY41_ROUTED_LATENT_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->routed_out,     static_cast<size_t>(C) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->shared_g,       static_cast<size_t>(C) * HY41_MOE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->shared_u,       static_cast<size_t>(C) * HY41_MOE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->shared_out,     static_cast<size_t>(C) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);

    ok = ok && dalloc(&w->final_h,        static_cast<size_t>(HY41_HIDDEN_SIZE) * sizeof(float), &sc_bytes);
    for (uint32_t ds = 0u; ds < HY41_DSA_LAYER_COUNT; ++ds) {
        ok = ok && dalloc(&w->rewind_carry_stage[ds], 4u * HY41_INDEX_HEAD_DIM * sizeof(float), &sc_bytes);
    }
    ok = ok && dalloc(&w->logits_dev,     static_cast<size_t>(w->vocab_size) * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->argmax_id_dev,  sizeof(uint32_t), &sc_bytes);
    ok = ok && dalloc(&w->argmax_val_dev, sizeof(float), &sc_bytes);

    if (w->dfly_enabled) {
        ok = ok && dalloc(&w->dfly_hidden,      static_cast<size_t>(HY41_DFLY_LC_NUM_SLOTS) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_fused,       static_cast<size_t>(HY41_HIDDEN_SIZE) * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_concat,      static_cast<size_t>(2u * HY41_HIDDEN_SIZE) * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_mlp_g,       static_cast<size_t>(HY41_DFLY_LC_NUM_SLOTS) * HY41_DFLY_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_mlp_u,       static_cast<size_t>(HY41_DFLY_LC_NUM_SLOTS) * HY41_DFLY_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_base_logits, static_cast<size_t>(HY41_DFLY_LC_NUM_SLOTS) * w->vocab_size * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_lc_g,        static_cast<size_t>(HY41_DFLY_LC_INTERMEDIATE) * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_lc_u,        static_cast<size_t>(HY41_DFLY_LC_INTERMEDIATE) * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_lc_low,      static_cast<size_t>(HY41_DFLY_LC_RANK) * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_lc_delta,    static_cast<size_t>(w->vocab_size) * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->dfly_draft_topk,  static_cast<size_t>(HY41_DFLY_LAYER_COUNT) * HY41_DFLY_LC_NUM_SLOTS * kDflyDraftTopkStride * sizeof(int32_t), &sc_bytes);
        ok = ok && malloc_mapped(&w->dfly_draft_ids_host, &w->dfly_draft_ids_dev, HY41_DFLY_BLOCK_SIZE * sizeof(uint32_t));
        ok = ok && malloc_mapped(&w->dfly_confs_host,     &w->dfly_confs_dev,     HY41_DFLY_BLOCK_SIZE * sizeof(float));

        ok = ok && dalloc(&w->verify_final_h,    static_cast<size_t>(HY41_DFLY_BLOCK_SIZE) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);
        ok = ok && dalloc(&w->verify_topk,       static_cast<size_t>(HY41_DFLY_LAYER_COUNT) * HY41_DFLY_BLOCK_SIZE * HY41_INDEX_TOP_K * sizeof(int32_t), &sc_bytes);
        ok = ok && dalloc(&w->verify_logits_dev, static_cast<size_t>(HY41_DFLY_BLOCK_SIZE) * w->vocab_size * sizeof(float), &sc_bytes);
        ok = ok && malloc_mapped(&w->verify_argmax_id_host,  &w->verify_argmax_id_dev,  HY41_DFLY_BLOCK_SIZE * sizeof(uint32_t));
        ok = ok && malloc_mapped(&w->verify_argmax_val_host, &w->verify_argmax_val_dev, HY41_DFLY_BLOCK_SIZE * sizeof(float));
    }

    w->scratch_gpu_bytes = sc_bytes;
    if (!ok) return set_err(error, error_size, "GPU scratch allocation failed");
    return true;
}

static bool load_pack_into_gpu_arena(const hy41_pack_file  *pack,
                                     uint8_t              **out_arena,
                                     uint64_t              *out_bytes,
                                     std::vector<uint64_t> &out_offsets,
                                     char                  *error,
                                     size_t                 error_size)
{
    const uint32_t n = pack->header.tensor_count;
    out_offsets.resize(n);
    uint64_t cursor = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        cursor = align_up_u64(cursor, 256u);
        out_offsets[i] = cursor;
        cursor += pack->tensors[i].nbytes;
    }
    uint8_t *arena = nullptr;
    if (hipMalloc(reinterpret_cast<void **>(&arena), static_cast<size_t>(cursor)) != hipSuccess) {
        return set_err(error, error_size, "hipMalloc arena (%.2f GiB) failed",
                       static_cast<double>(cursor) / (1024.0 * 1024.0 * 1024.0));
    }
    constexpr size_t kBounce = 64u * 1024u * 1024u;
    void *bounce = nullptr;
    if (hipHostMalloc(&bounce, kBounce, hipHostMallocDefault) != hipSuccess) {
        (void)hipFree(arena);
        return set_err(error, error_size, "hipHostMalloc bounce failed");
    }

    bool ok = true;
    for (uint32_t i = 0u; i < n && ok; ++i) {
        const hy41_pack_tensor &t = pack->tensors[i];
        uint64_t done = 0u;
        while (done < t.nbytes) {
            const size_t chunk = (t.nbytes - done > kBounce) ? kBounce : static_cast<size_t>(t.nbytes - done);
            if (!pread_exact(pack->fd, bounce, chunk, t.offset + done) ||
                hipMemcpy(arena + out_offsets[i] + done, bounce, chunk, hipMemcpyHostToDevice) != hipSuccess) {
                set_err(error, error_size, "failed streaming tensor '%s' to GPU", t.name);
                ok = false;
                break;
            }
            done += chunk;
        }
        (void)posix_fadvise(pack->fd, static_cast<off_t>(t.offset), static_cast<off_t>(t.nbytes), POSIX_FADV_DONTNEED);
    }

    (void)hipHostFree(bounce);
    if (!ok) {
        (void)hipFree(arena);
        return false;
    }
    *out_arena = arena;
    *out_bytes = cursor;
    return true;
}

static bool load_dfly_pack(hy41_worker *w, const char *dfly_path, char *error, size_t error_size)
{
    hy41_pack_file pack;
    if (!hy41_pack_open(&pack, dfly_path, false, false, error, error_size)) {
        hy41_pack_close(&pack);
        return false;
    }
    const bool quant = (hy41_pack_find(&pack, "model.dfly_layers.0.self_attn.q_b_proj.weight_scale") != nullptr);
    if (!hy41_pack_validate_dfly(&pack, quant, error, error_size)) {
        hy41_pack_close(&pack);
        return false;
    }

    /* Read 5 x 32 BF16 learnable_sink_param tensors and convert to F32 for MLA kernel. */
    float sinks_host[HY41_DFLY_LAYER_COUNT * HY41_DFLY_HEADS];
    for (uint32_t dl = 0u; dl < HY41_DFLY_LAYER_COUNT; ++dl) {
        char nm[HY41_PACK_NAME_MAX];
        snprintf(nm, sizeof nm, "model.dfly_layers.%u.self_attn.learnable_sink_param", dl);
        const hy41_pack_tensor *t = hy41_pack_find(&pack, nm);
        uint16_t bf[HY41_DFLY_HEADS];
        if (!t || !pread_exact(pack.fd, bf, sizeof bf, t->offset)) {
            hy41_pack_close(&pack);
            return set_err(error, error_size, "failed reading DFly sink param for layer %u", dl);
        }
        for (uint32_t h = 0u; h < HY41_DFLY_HEADS; ++h) {
            sinks_host[dl * HY41_DFLY_HEADS + h] = host_bf16_to_f32(bf[h]);
        }
    }
    if (hipMalloc(reinterpret_cast<void **>(&w->dfly_sinks_f32), sizeof sinks_host) != hipSuccess ||
        hipMemcpy(w->dfly_sinks_f32, sinks_host, sizeof sinks_host, hipMemcpyHostToDevice) != hipSuccess) {
        hy41_pack_close(&pack);
        return set_err(error, error_size, "hipMalloc/Memcpy DFly sinks failed");
    }

    std::vector<uint64_t> offs;
    if (!load_pack_into_gpu_arena(&pack, &w->dfly_arena, &w->dfly_arena_bytes, offs, error, error_size)) {
        hy41_pack_close(&pack);
        return false;
    }

    auto resolve = [&](const char *name) -> const void * {
        for (uint32_t i = 0u; i < pack.header.tensor_count; ++i) {
            if (strcmp(pack.tensors[i].name, name) == 0) return w->dfly_arena + offs[i];
        }
        return nullptr;
    };
    auto resolve_fmt = [&](const char *fmt, uint32_t l) -> const void * {
        char nm[HY41_PACK_NAME_MAX];
        snprintf(nm, sizeof nm, fmt, l);
        return resolve(nm);
    };

    hy41_dfly_weights &df = w->dfly;
    for (uint32_t l = 0u; l < HY41_DFLY_LAYER_COUNT; ++l) {
        hy41_dfly_layer_weights &dl = df.layers[l];
        dl.input_layernorm          = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.input_layernorm.weight", l));
        dl.post_attention_layernorm = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.post_attention_layernorm.weight", l));
        dl.q_a_proj                 = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.q_a_proj.weight", l));
        dl.q_a_layernorm            = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.q_a_layernorm.weight", l));
        dl.q_b_proj                 = { resolve_fmt("model.dfly_layers.%u.self_attn.q_b_proj.weight", l),
                                        quant ? static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.q_b_proj.weight_scale", l)) : nullptr, quant };
        dl.kv_a_proj_with_mqa       = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.kv_a_proj_with_mqa.weight", l));
        dl.kv_a_layernorm           = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.kv_a_layernorm.weight", l));
        dl.kv_b_proj                = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.kv_b_proj.weight", l));
        dl.learnable_sink_f32       = w->dfly_sinks_f32 + l * HY41_DFLY_HEADS;
        dl.linear_gate              = { resolve_fmt("model.dfly_layers.%u.self_attn.linear_gate.weight", l),
                                        quant ? static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.linear_gate.weight_scale", l)) : nullptr, quant };
        dl.o_proj                   = { resolve_fmt("model.dfly_layers.%u.self_attn.o_proj.weight", l),
                                        quant ? static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.o_proj.weight_scale", l)) : nullptr, quant };
        dl.post_proj_norm           = static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.self_attn.post_proj_norm.weight", l));
        dl.mlp_gate_proj            = { resolve_fmt("model.dfly_layers.%u.mlp.gate_proj.weight", l),
                                        quant ? static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.mlp.gate_proj.weight_scale", l)) : nullptr, quant };
        dl.mlp_up_proj              = { resolve_fmt("model.dfly_layers.%u.mlp.up_proj.weight", l),
                                        quant ? static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.mlp.up_proj.weight_scale", l)) : nullptr, quant };
        dl.mlp_down_proj            = { resolve_fmt("model.dfly_layers.%u.mlp.down_proj.weight", l),
                                        quant ? static_cast<const uint16_t *>(resolve_fmt("model.dfly_layers.%u.mlp.down_proj.weight_scale", l)) : nullptr, quant };
    }
    df.final_norm     = static_cast<const uint16_t *>(resolve("model.dfly_layers.final_norm.weight"));
    if (quant) {
        df.lm_head    = { resolve("model.dfly_layers.lm_head.weight"),
                          static_cast<const uint16_t *>(resolve("model.dfly_layers.lm_head.weight_scale")), true };
    } else {
        const void *own_lm = resolve("model.dfly_layers.lm_head.weight");
        df.lm_head    = { own_lm ? own_lm : static_cast<const void *>(w->lm_head), nullptr, false };
    }
    df.mtp_eh_proj    = static_cast<const uint16_t *>(resolve("model.dfly_layers.mtp_fusion.eh_proj.weight"));
    df.mtp_enorm      = static_cast<const uint16_t *>(resolve("model.dfly_layers.mtp_fusion.enorm.weight"));
    df.mtp_hnorm      = static_cast<const uint16_t *>(resolve("model.dfly_layers.mtp_fusion.hnorm.weight"));
    df.mtp_gate       = static_cast<const uint16_t *>(resolve("model.dfly_layers.mtp_fusion.gate"));
    df.mtp_gate1      = static_cast<const uint16_t *>(resolve("model.dfly_layers.mtp_fusion.gate1"));
    df.mtp_gate2      = static_cast<const uint16_t *>(resolve("model.dfly_layers.mtp_fusion.gate2"));
    df.conf_w         = static_cast<const uint16_t *>(resolve("model.dfly_layers.confidence_head.proj.weight"));
    df.conf_b         = static_cast<const uint16_t *>(resolve("model.dfly_layers.confidence_head.proj.bias"));
    df.lc_hidden_norm = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.hidden_norm.weight"));
    df.lc_embed_norm  = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.embed_norm.weight"));
    df.lc_slot_scale  = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.slot_scale"));
    df.lc_is_bf16     = !quant;
    if (quant) {
        df.lc_gate_packed = static_cast<const uint32_t *>(resolve("model.dfly_layers.logit_correction.gate_proj.weight_packed"));
        df.lc_gate_scale  = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.gate_proj.weight_scale"));
        df.lc_up_packed   = static_cast<const uint32_t *>(resolve("model.dfly_layers.logit_correction.up_proj.weight_packed"));
        df.lc_up_scale    = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.up_proj.weight_scale"));
        df.lc_down_packed = static_cast<const uint32_t *>(resolve("model.dfly_layers.logit_correction.down_proj.weight_packed"));
        df.lc_down_scale  = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.down_proj.weight_scale"));
        df.lc_out_packed  = static_cast<const uint32_t *>(resolve("model.dfly_layers.logit_correction.out_proj.weight_packed"));
        df.lc_out_scale   = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.out_proj.weight_scale"));
    } else {
        df.lc_gate_bf16   = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.gate_proj.weight"));
        df.lc_up_bf16     = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.up_proj.weight"));
        df.lc_down_bf16   = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.down_proj.weight"));
        df.lc_out_bf16    = static_cast<const uint16_t *>(resolve("model.dfly_layers.logit_correction.out_proj.weight"));
    }

    hy41_pack_close(&pack);
    w->dfly_enabled = true;
    return true;
}

static inline uint16_t *bf16_cache_slot_ptr(const hy41_worker *w, uint32_t slot)
{
    const uint32_t slab  = slot / w->bf16_slots_per_layer;
    const uint32_t local = slot % w->bf16_slots_per_layer;
    return w->bf16_cache_slab[slab] +
           static_cast<size_t>(local) * (HY41_BF16_EXPERT_TOTAL_BYTES / sizeof(uint16_t));
}

static bool init_bf16_experts(hy41_worker *w,
                              const char  *bundle_dir,
                              uint32_t     expert_cache_gib,
                              bool         use_direct_io,
                              char        *error,
                              size_t       error_size)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/experts.hy41", bundle_dir);
    if (!hy41_pack_open(&w->bf16_exp_pack, path, false, use_direct_io, error, error_size) ||
        !hy41_pack_validate_experts(&w->bf16_exp_pack, HY41_VARIANT_BF16_NATIVE, error, error_size)) {
        hy41_pack_close(&w->bf16_exp_pack);
        return false;
    }
    w->bf16_exp_pack_open = true;

    for (uint32_t ml = 0u; ml < HY41_MOE_LAYER_COUNT; ++ml) {
        const uint32_t l = HY41_DENSE_LAYER_COUNT + ml;
        char nm[HY41_PACK_NAME_MAX];
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.gate_up_proj", l);
        const hy41_pack_tensor *tgu = hy41_pack_find(&w->bf16_exp_pack, nm);
        snprintf(nm, sizeof nm, "model.layers.%u.mlp.experts.down_proj", l);
        const hy41_pack_tensor *tdn = hy41_pack_find(&w->bf16_exp_pack, nm);
        if (!tgu || !tdn) {
            return set_err(error, error_size, "BF16 experts.hy41 missing layer %u tensors", l);
        }
        w->bf16_exp_gu_off[ml] = tgu->offset;
        w->bf16_exp_dn_off[ml] = tdn->offset;
    }

    hipDeviceProp_t prop;
    w->bf16_has_wmma = (hipGetDeviceProperties(&prop, 0) == hipSuccess && prop.major == 11);

    const uint64_t per_layer_slot_bytes = static_cast<uint64_t>(HY41_MOE_LAYER_COUNT) * HY41_BF16_EXPERT_TOTAL_BYTES;
    const uint64_t streaming_fixed_bytes = static_cast<uint64_t>(kBf16StageSlots) * HY41_BF16_EXPERT_TOTAL_BYTES;
    uint64_t spl = 0u;
    if (expert_cache_gib > 0u) {
        const uint64_t budget = static_cast<uint64_t>(expert_cache_gib) * (UINT64_C(1024) * 1024u * 1024u);
        spl = budget / per_layer_slot_bytes;
        if (spl < 1u) spl = 1u;
    } else {
        const uint64_t avail = read_proc_mem_available_bytes();
        const uint64_t reserve = kBf16SafetyMarginBytes + streaming_fixed_bytes;
        if (avail <= reserve + per_layer_slot_bytes) {
            return set_err(error, error_size,
                           "insufficient MemAvailable (%.2f GiB) for BF16 expert cache; specify --expert-cache-gib explicitly",
                           static_cast<double>(avail) / (1024.0 * 1024.0 * 1024.0));
        }
        spl = (avail - reserve) / per_layer_slot_bytes;
        if (spl < 16u) spl = 16u;
    }
    if (spl > HY41_ROUTED_EXPERTS) spl = HY41_ROUTED_EXPERTS;

    w->bf16_slots_per_layer = static_cast<uint32_t>(spl);
    w->bf16_cache_slots     = HY41_MOE_LAYER_COUNT * w->bf16_slots_per_layer;
    w->bf16_all_resident    = (w->bf16_slots_per_layer == HY41_ROUTED_EXPERTS);

    /* Allocate 41 per-layer GPU slabs (<= 6.75 GiB each) to avoid single >100 GiB KFD BOs! */
    const uint64_t slab_bytes = static_cast<uint64_t>(w->bf16_slots_per_layer) * HY41_BF16_EXPERT_TOTAL_BYTES;
    for (uint32_t ml = 0u; ml < HY41_MOE_LAYER_COUNT; ++ml) {
        hipError_t st = hipMalloc(reinterpret_cast<void **>(&w->bf16_cache_slab[ml]), static_cast<size_t>(slab_bytes));
        if (st != hipSuccess) {
            return set_err(error, error_size,
                           "hipMalloc BF16 expert slab %u/%u (%.2f GiB, %u/512 slots/layer): %s",
                           ml + 1u, HY41_MOE_LAYER_COUNT,
                           static_cast<double>(slab_bytes) / (1024.0 * 1024.0 * 1024.0),
                           w->bf16_slots_per_layer, hipGetErrorString(st));
        }
    }
    w->experts_arena_bytes = static_cast<uint64_t>(HY41_MOE_LAYER_COUNT) * slab_bytes;

    if (w->bf16_all_resident) {
        /* 100%-resident fast path: pack gate_up(9M)+down(4.5M) contiguously per (ml, e) slot into GPU! */
        void *bounce = nullptr;
        if (hipHostMalloc(&bounce, static_cast<size_t>(HY41_BF16_EXPERT_TOTAL_BYTES), hipHostMallocDefault) != hipSuccess) {
            return set_err(error, error_size, "hipHostMalloc BF16 resident bounce failed");
        }
        uint8_t *bp = static_cast<uint8_t *>(bounce);
        for (uint32_t ml = 0u; ml < HY41_MOE_LAYER_COUNT; ++ml) {
            uint8_t *slab_u8 = reinterpret_cast<uint8_t *>(w->bf16_cache_slab[ml]);
            for (uint32_t e = 0u; e < HY41_ROUTED_EXPERTS; ++e) {
                const uint64_t gu_off = w->bf16_exp_gu_off[ml] + static_cast<uint64_t>(e) * HY41_BF16_EXPERT_GATE_UP_BYTES;
                const uint64_t dn_off = w->bf16_exp_dn_off[ml] + static_cast<uint64_t>(e) * HY41_BF16_EXPERT_DOWN_BYTES;
                if (!pread_exact(w->bf16_exp_pack.fd, bp, static_cast<size_t>(HY41_BF16_EXPERT_GATE_UP_BYTES), gu_off) ||
                    !pread_exact(w->bf16_exp_pack.fd, bp + HY41_BF16_EXPERT_GATE_UP_BYTES,
                                 static_cast<size_t>(HY41_BF16_EXPERT_DOWN_BYTES), dn_off) ||
                    hipMemcpy(slab_u8 + static_cast<uint64_t>(e) * HY41_BF16_EXPERT_TOTAL_BYTES, bp,
                              static_cast<size_t>(HY41_BF16_EXPERT_TOTAL_BYTES), hipMemcpyHostToDevice) != hipSuccess) {
                    (void)hipHostFree(bounce);
                    return set_err(error, error_size, "failed loading resident BF16 expert (layer=%u e=%u)",
                                   ml + HY41_DENSE_LAYER_COUNT, e);
                }
            }
            (void)posix_fadvise(w->bf16_exp_pack.fd, static_cast<off_t>(w->bf16_exp_gu_off[ml]),
                                static_cast<off_t>(HY41_ROUTED_EXPERTS * HY41_BF16_EXPERT_GATE_UP_BYTES), POSIX_FADV_DONTNEED);
            (void)posix_fadvise(w->bf16_exp_pack.fd, static_cast<off_t>(w->bf16_exp_dn_off[ml]),
                                static_cast<off_t>(HY41_ROUTED_EXPERTS * HY41_BF16_EXPERT_DOWN_BYTES), POSIX_FADV_DONTNEED);
        }
        (void)hipHostFree(bounce);
        hy41_pack_close(&w->bf16_exp_pack);
        w->bf16_exp_pack_open = false;
        return true;
    }

    /* Cached + pipelined NVMe streaming path (Global DLFU + O_DIRECT + io_uring + zero-copy mapped staging). */
    if (!ergo_expert_cache_create(&w->bf16_cache,
                                  static_cast<uint16_t>(HY41_MOE_LAYER_COUNT),
                                  static_cast<uint16_t>(HY41_ROUTED_EXPERTS),
                                  static_cast<uint16_t>(w->bf16_slots_per_layer),
                                  ERGO_CACHE_POLICY_GLOBAL_DLFU,
                                  kBf16CacheHalfLife,
                                  true,
                                  error,
                                  error_size)) {
        return false;
    }

    if (hipStreamCreateWithFlags(&w->bf16_copy_stream, hipStreamNonBlocking) != hipSuccess) {
        return set_err(error, error_size, "hipStreamCreateWithFlags(bf16_copy_stream) failed");
    }
    for (int h = 0; h < 2; ++h) {
        if (hipEventCreateWithFlags(&w->bf16_copy_ev[h], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&w->bf16_stage_done_ev[h], hipEventDisableTiming) != hipSuccess) {
            return set_err(error, error_size, "hipEventCreateWithFlags(bf16) failed");
        }
    }

    /* 16 x 13.5 MiB 4096-B aligned HIP-mapped staging buffers (zero-copy GPU access for unadmitted misses!). */
    struct iovec iovs[kBf16IoUringBuffers];
    for (uint32_t st = 0u; st < kBf16StageSlots; ++st) {
        if (hipHostMalloc(reinterpret_cast<void **>(&w->bf16_stage_host[st]),
                          static_cast<size_t>(HY41_BF16_EXPERT_TOTAL_BYTES), hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void **>(&w->bf16_stage_dev[st]),
                                    w->bf16_stage_host[st], 0) != hipSuccess ||
            (reinterpret_cast<uintptr_t>(w->bf16_stage_host[st]) & 4095u) != 0u) {
            return set_err(error, error_size, "hipHostMallocMapped BF16 staging buffer %u failed", st);
        }
        iovs[st * 2u + 0u] = { w->bf16_stage_host[st], static_cast<size_t>(HY41_BF16_EXPERT_GATE_UP_BYTES) };
        iovs[st * 2u + 1u] = { w->bf16_stage_host[st] + HY41_BF16_EXPERT_GATE_UP_BYTES,
                               static_cast<size_t>(HY41_BF16_EXPERT_DOWN_BYTES) };
    }

    if (use_direct_io && w->bf16_exp_pack.direct_fd >= 0) {
        char ring_err[128];
        if (!k3_io_uring_create(&w->bf16_ring, iovs, static_cast<uint16_t>(kBf16IoUringBuffers), ring_err, sizeof ring_err)) {
            w->bf16_ring = nullptr;
        }
    }
    return true;
}

static void drain_bf16_ring_best_effort(hy41_worker *w)
{
    if (!w || !w->bf16_ring) return;
    k3_io_completion comps[kBf16IoUringBuffers];
    char dummy[64];
    while (k3_io_uring_outstanding(w->bf16_ring) > 0u) {
        uint16_t got = 0u;
        if (!k3_io_uring_wait(w->bf16_ring, comps, static_cast<uint16_t>(kBf16IoUringBuffers), &got, dummy, sizeof dummy)) {
            break;
        }
    }
}

static bool bf16_moe_layer_forward(hy41_worker *w,
                                   uint32_t     layer,
                                   uint32_t     T,
                                   bool         is_prefill,
                                   char        *error,
                                   size_t       error_size)
{
    const uint32_t ml = layer - HY41_DENSE_LAYER_COUNT;
    const uint32_t M  = T * HY41_EXPERTS_PER_TOK;
    hipStream_t s     = w->stream;

    /* 1. D2H topk_ids and sync w->stream: guarantees all prior layers and this layer's router/routed_down
     *    are 100% finished on GPU, so any evicted cache slot selected below is strictly idle on GPU! */
    if (hipMemcpyAsync(w->bf16_topk_ids_host, w->topk_ids, static_cast<size_t>(M) * sizeof(int32_t),
                       hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipStreamSynchronize(s) != hipSuccess) {
        return set_err(error, error_size, "BF16 MoE topk_ids D2H sync failed at layer %u", layer);
    }

    /* 2. Deterministic CPU bucket sort by expert ID [0..511]. */
    uint32_t exp_cnt[HY41_ROUTED_EXPERTS];
    uint32_t exp_off[HY41_ROUTED_EXPERTS];
    uint32_t exp_cur[HY41_ROUTED_EXPERTS];
    memset(exp_cnt, 0, sizeof exp_cnt);
    for (uint32_t idx = 0u; idx < M; ++idx) {
        const int32_t e = w->bf16_topk_ids_host[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < HY41_ROUTED_EXPERTS) {
            exp_cnt[e]++;
        }
    }
    uint32_t run_off = 0u;
    uint16_t active_ids[HY41_ROUTED_EXPERTS];
    uint16_t n_active = 0u;
    for (uint32_t e = 0u; e < HY41_ROUTED_EXPERTS; ++e) {
        exp_off[e] = run_off;
        exp_cur[e] = run_off;
        run_off += exp_cnt[e];
        if (exp_cnt[e] > 0u) active_ids[n_active++] = static_cast<uint16_t>(e);
    }
    if (n_active == 0u) {
        return set_err(error, error_size, "BF16 MoE: zero active experts routed at layer %u", layer);
    }
    for (uint32_t idx = 0u; idx < M; ++idx) {
        const int32_t e = w->bf16_topk_ids_host[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < HY41_ROUTED_EXPERTS) {
            const uint32_t pos = exp_cur[e]++;
            w->bf16_sorted_pair_idx_h[pos] = idx;
            w->bf16_inv_pair_pos_h[idx]    = pos;
        }
    }

    const bool use_wmma = (T >= 9u) && w->bf16_has_wmma;
    const uint32_t tile_m = use_wmma ? 64u : 8u;
    void *sorted_inter_buf = static_cast<void *>(w->moe_inter);

    uint32_t tile_cursor = 0u;
    auto append_expert_tiles = [&](uint32_t e, const uint16_t *w_ptr, uint32_t &wave_max_len) -> uint32_t {
        uint32_t added = 0u;
        const uint32_t cnt = exp_cnt[e];
        const uint32_t p0  = exp_off[e];
        for (uint32_t off = 0u; off < cnt; off += tile_m) {
            const uint32_t len = (cnt - off < tile_m) ? (cnt - off) : tile_m;
            const uint32_t ti = tile_cursor++;
            w->bf16_tile_ptr_h[ti]   = w_ptr;
            w->bf16_tile_start_h[ti] = p0 + off;
            w->bf16_tile_len_h[ti]   = len;
            if (len > wave_max_len) wave_max_len = len;
            added++;
        }
        return added;
    };

    /* 3. Fast path: 100%-resident pool (zero cache overhead, single GPU wave). */
    /* Keep phase counters separate from width-based dispatch and cache admission. */
    uint64_t &phase_hits   = is_prefill ? w->bf16_prefill_hits : w->bf16_decode_hits;
    uint64_t &phase_misses = is_prefill ? w->bf16_prefill_misses : w->bf16_decode_misses;
    if (w->bf16_all_resident) {
        uint32_t wave_max_len = 0u;
        for (uint16_t i = 0u; i < n_active; ++i) {
            const uint32_t e = active_ids[i];
            append_expert_tiles(e, bf16_cache_slot_ptr(w, ml * HY41_ROUTED_EXPERTS + e), wave_max_len);
        }
        w->bf16_expert_hits += n_active;
        phase_hits += n_active;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (use_wmma) {
            if (!hy41_rocm_bf16_moe_gather_in_bf16(w->bf16_sorted_in_bf16, w->routed_in,
                                                   w->bf16_sorted_pair_idx_d, M, HY41_EXPERTS_PER_TOK,
                                                   HY41_ROUTED_LATENT_SIZE, s)) {
                return set_err(error, error_size, "BF16 MoE gather_in_bf16 failed at layer %u", layer);
            }
        }
        if (!hy41_rocm_bf16_moe_wave_f32(w->bf16_sorted_out_f32, sorted_inter_buf,
                                         use_wmma ? w->bf16_sorted_in_bf16 : nullptr,
                                         w->routed_in, w->bf16_sorted_pair_idx_d,
                                         w->bf16_tile_ptr_d, w->bf16_tile_start_d, w->bf16_tile_len_d,
                                         tile_cursor, wave_max_len, HY41_EXPERTS_PER_TOK,
                                         HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE,
                                         HY41_SWIGLU_LIMIT, use_wmma, s) ||
            !hy41_rocm_moe_weighted_reduce_f32(w->routed_lat, w->bf16_sorted_out_f32,
                                               w->bf16_inv_pair_pos_d, w->topk_weights,
                                               T, HY41_EXPERTS_PER_TOK, HY41_ROUTED_LATENT_SIZE, s)) {
            return set_err(error, error_size, "BF16 MoE resident wave/reduce failed at layer %u", layer);
        }
        return true;
    }

    /* 4. Cached + pipelined NVMe streaming path: plan Global DLFU hits & admissions! */
    uint32_t admit_slot[HY41_ROUTED_EXPERTS];
    uint16_t miss_ids[HY41_ROUTED_EXPERTS];
    uint16_t n_misses = 0u;
    uint32_t hit_tiles = 0u;
    uint32_t hit_max_len = 0u;

    if (T >= 9u) {
        double exp_scores[HY41_ROUTED_EXPERTS];
        uint8_t prot_mask[HY41_ROUTED_EXPERTS];
        memset(exp_scores, 0, sizeof exp_scores);
        memset(prot_mask, 0, sizeof prot_mask);

        const double decay_step = pow(2.0, -1.0 / kBf16CacheHalfLife);
        double tok_w[HY41_MAX_PREFILL_CHUNK];
        tok_w[T - 1u] = 1.0;
        for (int32_t t = static_cast<int32_t>(T) - 2; t >= 0; --t) {
            tok_w[t] = tok_w[t + 1] * decay_step;
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const double tw = tok_w[t];
            for (uint32_t k = 0u; k < HY41_EXPERTS_PER_TOK; ++k) {
                const int32_t e = w->bf16_topk_ids_host[t * HY41_EXPERTS_PER_TOK + k];
                if (e >= 0 && static_cast<uint32_t>(e) < HY41_ROUTED_EXPERTS) {
                    exp_scores[e] += tw;
                }
            }
        }
        for (uint16_t i = 0u; i < n_active; ++i) {
            const uint16_t e = active_ids[i];
            const uint32_t sl = ergo_expert_cache_lookup(w->bf16_cache, static_cast<uint16_t>(ml), e);
            if (sl != ERGO_EXPERT_CACHE_NO_SLOT) {
                prot_mask[e] = 1u;
                hit_tiles += append_expert_tiles(e, bf16_cache_slot_ptr(w, sl), hit_max_len);
                w->bf16_expert_hits++;
                phase_hits++;
            } else {
                miss_ids[n_misses++] = e; /* already ascending LBA order! */
                w->bf16_expert_misses++;
                phase_misses++;
            }
        }
        if (!ergo_expert_cache_plan_prefill_warm(w->bf16_cache, static_cast<uint16_t>(ml),
                                                 exp_scores, static_cast<uint16_t>(HY41_ROUTED_EXPERTS),
                                                 prot_mask, admit_slot, error, error_size)) {
            return false;
        }
    } else {
        ergo_expert_cache_access accesses[HY41_ROUTED_EXPERTS];
        if (!ergo_expert_cache_plan(w->bf16_cache, static_cast<uint16_t>(ml),
                                    active_ids, n_active, accesses, error, error_size)) {
            return false;
        }
        for (uint16_t i = 0u; i < n_active; ++i) {
            const uint16_t e = active_ids[i];
            if (accesses[i].hit) {
                hit_tiles += append_expert_tiles(e, bf16_cache_slot_ptr(w, accesses[i].source_slot), hit_max_len);
                w->bf16_expert_hits++;
                phase_hits++;
            } else {
                admit_slot[e] = accesses[i].admit ? accesses[i].destination_slot : ERGO_EXPERT_CACHE_NO_SLOT;
                miss_ids[n_misses++] = e; /* already ascending LBA order! */
                w->bf16_expert_misses++;
                phase_misses++;
            }
        }
    }

    auto abort_and_fail = [&](const char *msg) -> bool {
        drain_bf16_ring_best_effort(w);
        if (w->bf16_copy_stream) (void)hipStreamSynchronize(w->bf16_copy_stream);
        (void)hipStreamSynchronize(s);
        ergo_expert_cache_abort(w->bf16_cache);
        if (error && error_size && !error[0]) snprintf(error, error_size, "%s", msg);
        return false;
    };

    const bool use_uring = (w->bf16_ring != nullptr && w->bf16_exp_pack.direct_fd >= 0);
    struct bf16_pending_read {
        uint64_t foff;
        uint32_t expected;
        uint8_t *dst;
    };
    bf16_pending_read pending_reads[kBf16IoUringBuffers];

    auto submit_wave_io = [&](uint32_t wave_idx) -> bool {
        const uint32_t base_i = wave_idx * kBf16WaveExperts;
        const uint32_t cnt    = (n_misses - base_i < kBf16WaveExperts) ? (n_misses - base_i) : kBf16WaveExperts;
        const uint32_t half   = wave_idx & 1u;
        if (use_uring) {
            k3_io_request reqs[kBf16WaveExperts * 2u];
            uint16_t nreq = 0u;
            /* Order wave SQEs by ascending file offset: all gate_up_proj (9 MiB) reads first,
             * then all down_proj (4.5 MiB) reads, preserving exact bi0/bi1 staging buffer IDs. */
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t e   = miss_ids[base_i + j];
                const uint32_t st  = half * kBf16WaveExperts + j;
                const uint16_t bi0 = static_cast<uint16_t>(st * 2u + 0u);
                uint8_t *sbuf      = w->bf16_stage_host[st];
                const uint64_t gu_off = w->bf16_exp_gu_off[ml] + static_cast<uint64_t>(e) * HY41_BF16_EXPERT_GATE_UP_BYTES;
                pending_reads[bi0] = { gu_off, static_cast<uint32_t>(HY41_BF16_EXPERT_GATE_UP_BYTES), sbuf };
                reqs[nreq++] = { w->bf16_exp_pack.direct_fd, gu_off, static_cast<uint32_t>(HY41_BF16_EXPERT_GATE_UP_BYTES), bi0, bi0 };
            }
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t e   = miss_ids[base_i + j];
                const uint32_t st  = half * kBf16WaveExperts + j;
                const uint16_t bi1 = static_cast<uint16_t>(st * 2u + 1u);
                uint8_t *sbuf      = w->bf16_stage_host[st];
                const uint64_t dn_off = w->bf16_exp_dn_off[ml] + static_cast<uint64_t>(e) * HY41_BF16_EXPERT_DOWN_BYTES;
                pending_reads[bi1] = { dn_off, static_cast<uint32_t>(HY41_BF16_EXPERT_DOWN_BYTES), sbuf + HY41_BF16_EXPERT_GATE_UP_BYTES };
                reqs[nreq++] = { w->bf16_exp_pack.direct_fd, dn_off, static_cast<uint32_t>(HY41_BF16_EXPERT_DOWN_BYTES), bi1, bi1 };
            }
            return k3_io_uring_submit(w->bf16_ring, reqs, nreq, error, error_size);
        }
        /* Buffered pread fallback (synchronous for this wave). */
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t e  = miss_ids[base_i + j];
            const uint32_t st = half * kBf16WaveExperts + j;
            uint8_t *sbuf     = w->bf16_stage_host[st];
            const uint64_t gu_off = w->bf16_exp_gu_off[ml] + static_cast<uint64_t>(e) * HY41_BF16_EXPERT_GATE_UP_BYTES;
            const uint64_t dn_off = w->bf16_exp_dn_off[ml] + static_cast<uint64_t>(e) * HY41_BF16_EXPERT_DOWN_BYTES;
            if (!pread_exact(w->bf16_exp_pack.fd, sbuf, static_cast<size_t>(HY41_BF16_EXPERT_GATE_UP_BYTES), gu_off) ||
                !pread_exact(w->bf16_exp_pack.fd, sbuf + HY41_BF16_EXPERT_GATE_UP_BYTES,
                             static_cast<size_t>(HY41_BF16_EXPERT_DOWN_BYTES), dn_off)) {
                return set_err(error, error_size, "BF16 expert pread failed at layer %u expert %u", layer, e);
            }
        }
        return true;
    };

    auto reap_wave_io = [&](uint32_t wave_idx) -> bool {
        if (!use_uring) return true;
        const uint32_t base_i = wave_idx * kBf16WaveExperts;
        const uint32_t cnt    = (n_misses - base_i < kBf16WaveExperts) ? (n_misses - base_i) : kBf16WaveExperts;
        const uint32_t half   = wave_idx & 1u;
        const uint16_t lo_bi  = static_cast<uint16_t>(half * kBf16WaveExperts * 2u);
        const uint16_t hi_bi  = static_cast<uint16_t>(lo_bi + cnt * 2u);
        uint32_t need         = cnt * 2u;
        k3_io_completion comps[kBf16IoUringBuffers];
        while (need > 0u) {
            uint16_t got = 0u;
            if (!k3_io_uring_wait(w->bf16_ring, comps, static_cast<uint16_t>(kBf16IoUringBuffers), &got, error, error_size)) {
                return false;
            }
            for (uint16_t c = 0u; c < got; ++c) {
                const uint16_t bi = comps[c].buffer_index;
                if (bi < lo_bi || bi >= hi_bi) {
                    return set_err(error, error_size, "BF16 expert io_uring unexpected buffer_index %u (expected [%u,%u))",
                                   bi, lo_bi, hi_bi);
                }
                if (comps[c].result < 0) {
                    return set_err(error, error_size, "BF16 expert io_uring read failed (%d) at layer %u",
                                   comps[c].result, layer);
                }
                const bf16_pending_read &pr = pending_reads[bi];
                if (static_cast<uint32_t>(comps[c].result) < pr.expected) {
                    const uint32_t done = static_cast<uint32_t>(comps[c].result);
                    if (!pread_exact(w->bf16_exp_pack.fd, pr.dst + done, pr.expected - done, pr.foff + done)) {
                        return set_err(error, error_size, "BF16 expert short-read tail failed at layer %u", layer);
                    }
                }
                need--;
            }
        }
        return true;
    };

    /* 5. Submit Miss Wave 0 NVMe reads BEFORE launching Hit Wave so NVMe overlaps Hit Wave GPU compute! */
    const uint32_t n_waves = (n_misses + kBf16WaveExperts - 1u) / kBf16WaveExperts;
    double io_t0 = 0.0;
    auto add_io_ms = [&](double dt) {
        w->bf16_expert_io_ms += dt;
        if (is_prefill) w->bf16_prefill_io_ms += dt;
        else            w->bf16_decode_io_ms  += dt;
    };
    if (n_waves > 0u && use_uring) {
        io_t0 = now_ms();
        if (!submit_wave_io(0u)) return abort_and_fail("submit_wave_io(0) failed");
        add_io_ms(now_ms() - io_t0);
    }

    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (use_wmma) {
        if (!hy41_rocm_bf16_moe_gather_in_bf16(w->bf16_sorted_in_bf16, w->routed_in,
                                               w->bf16_sorted_pair_idx_d, M, HY41_EXPERTS_PER_TOK,
                                               HY41_ROUTED_LATENT_SIZE, s)) {
            return abort_and_fail("BF16 MoE gather_in_bf16 failed");
        }
    }
    if (hit_tiles > 0u) {
        if (!hy41_rocm_bf16_moe_wave_f32(w->bf16_sorted_out_f32, sorted_inter_buf,
                                         use_wmma ? w->bf16_sorted_in_bf16 : nullptr,
                                         w->routed_in, w->bf16_sorted_pair_idx_d,
                                         w->bf16_tile_ptr_d, w->bf16_tile_start_d, w->bf16_tile_len_d,
                                         hit_tiles, hit_max_len, HY41_EXPERTS_PER_TOK,
                                         HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE,
                                         HY41_SWIGLU_LIMIT, use_wmma, s)) {
            return abort_and_fail("BF16 MoE hit wave failed");
        }
    }

    /* 6. Double-buffered pipelined Miss Waves (NVMe[wi+1] || H2D[wi] || GPU[wi-1])!
     *    Admitted misses copy asynchronously into their permanent GPU cache slab;
     *    unadmitted misses compute zero-copy directly from mapped bf16_stage_dev[st]! */
    for (uint32_t wi = 0u; wi < n_waves; ++wi) {
        const uint32_t base_i = wi * kBf16WaveExperts;
        const uint32_t cnt    = (n_misses - base_i < kBf16WaveExperts) ? (n_misses - base_i) : kBf16WaveExperts;
        const uint32_t half   = wi & 1u;

        io_t0 = now_ms();
        if (use_uring) {
            if (!reap_wave_io(wi)) return abort_and_fail("reap_wave_io failed");
        } else {
            if (wi >= 2u) {
                const double wt0 = now_ms();
                if (hipEventSynchronize(w->bf16_stage_done_ev[half]) != hipSuccess) {
                    return abort_and_fail("hipEventSynchronize(stage_done_ev) failed");
                }
                w->bf16_stage_wait_ms += (now_ms() - wt0);
            }
            if (!submit_wave_io(wi)) return abort_and_fail("buffered wave read failed");
        }

        /* Overlap next wave's NVMe reads into the opposite half while we H2D + compute wave `wi`! */
        if (use_uring && wi + 1u < n_waves) {
            const uint32_t next_half = (wi + 1u) & 1u;
            if (wi + 1u >= 2u) {
                const double wt0 = now_ms();
                if (hipEventSynchronize(w->bf16_stage_done_ev[next_half]) != hipSuccess) {
                    return abort_and_fail("hipEventSynchronize(stage_done_ev) failed");
                }
                w->bf16_stage_wait_ms += (now_ms() - wt0);
            }
            if (!submit_wave_io(wi + 1u)) return abort_and_fail("submit_wave_io(next) failed");
        }
        add_io_ms(now_ms() - io_t0);

        /* Enqueue H2D copies ONLY for admitted misses; unadmitted misses read zero-copy from stage_dev[st]! */
        const uint32_t wave_tile_off = tile_cursor;
        uint32_t wave_max_len = 0u;
        bool has_admit = false;
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t e  = miss_ids[base_i + j];
            const uint32_t st = half * kBf16WaveExperts + j;
            const uint16_t *w_ptr = nullptr;
            if (admit_slot[e] != ERGO_EXPERT_CACHE_NO_SLOT) {
                uint16_t *dst_ptr = bf16_cache_slot_ptr(w, admit_slot[e]);
                if (hipMemcpyAsync(dst_ptr, w->bf16_stage_host[st],
                                   static_cast<size_t>(HY41_BF16_EXPERT_TOTAL_BYTES),
                                   hipMemcpyHostToDevice, w->bf16_copy_stream) != hipSuccess) {
                    return abort_and_fail("hipMemcpyAsync(BF16 expert H2D) failed");
                }
                w_ptr = dst_ptr;
                has_admit = true;
                w->bf16_admitted_copies++;
            } else {
                w_ptr = w->bf16_stage_dev[st];
            }
            append_expert_tiles(e, w_ptr, wave_max_len);
        }
        const uint32_t wave_tiles = tile_cursor - wave_tile_off;

        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (has_admit) {
            if (hipEventRecord(w->bf16_copy_ev[half], w->bf16_copy_stream) != hipSuccess ||
                hipStreamWaitEvent(s, w->bf16_copy_ev[half], 0) != hipSuccess) {
                return abort_and_fail("hipEventRecord/StreamWaitEvent(copy_ev) failed");
            }
        }
        if (!hy41_rocm_bf16_moe_wave_f32(w->bf16_sorted_out_f32, sorted_inter_buf,
                                         use_wmma ? w->bf16_sorted_in_bf16 : nullptr,
                                         w->routed_in, w->bf16_sorted_pair_idx_d,
                                         w->bf16_tile_ptr_d + wave_tile_off,
                                         w->bf16_tile_start_d + wave_tile_off,
                                         w->bf16_tile_len_d + wave_tile_off,
                                         wave_tiles, wave_max_len, HY41_EXPERTS_PER_TOK,
                                         HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE,
                                         HY41_SWIGLU_LIMIT, use_wmma, s)) {
            return abort_and_fail("BF16 MoE miss wave failed");
        }
        /* Record stage_done_ev[half] on w->stream AFTER compute (transitively covers both H2D & zero-copy GPU reads). */
        if (hipEventRecord(w->bf16_stage_done_ev[half], s) != hipSuccess) {
            return abort_and_fail("hipEventRecord(stage_done_ev) failed");
        }
    }

    if (!ergo_expert_cache_commit(w->bf16_cache, error, error_size)) {
        return abort_and_fail("ergo_expert_cache_commit failed");
    }
    if (!hy41_rocm_moe_weighted_reduce_f32(w->routed_lat, w->bf16_sorted_out_f32,
                                           w->bf16_inv_pair_pos_d, w->topk_weights,
                                           T, HY41_EXPERTS_PER_TOK, HY41_ROUTED_LATENT_SIZE, s)) {
        return set_err(error, error_size, "BF16 MoE weighted reduce failed at layer %u", layer);
    }
    return true;
}

struct engram_pending_copy {
    uint32_t el;
    uint32_t slot;
    uint32_t in_buf_off;
    uint16_t buf_idx;
};

struct engram_inflight {
    engram_pending_copy pending[kEngramIoMaxSlots];
    uint16_t            submitted;
    bool                active;
};

static void fill_engram_valid_masks(hy41_worker *w, uint32_t T)
{
    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        for (uint32_t t = 0u; t < T; ++t) {
            const int64_t *hrow = w->engram_hash_host +
                                  (static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER;
            uint8_t any = 0u;
            for (uint32_t c = 0u; c < HY41_ENGRAM_COLS_PER_LAYER; ++c) {
                const uint8_t ok = (hrow[c] >= 0) ? 1u : 0u;
                w->engram_valid_host[el][t * HY41_ENGRAM_COLS_PER_LAYER + c] = ok;
                any |= ok;
            }
            w->engram_tok_valid_host[el][t] = any;
        }
    }
}

static bool engram_submit_all_layers_async(hy41_worker     *w,
                                           uint32_t         T,
                                           engram_inflight *out,
                                           char            *error,
                                           size_t           error_size)
{
    out->submitted = 0u;
    out->active = false;
    if (w->synthetic || !w->engram_ring || w->engram_pack.direct_fd < 0) return true;
    const uint32_t max_reads = T * HY41_ENGRAM_LAYER_COUNT * HY41_ENGRAM_COLS_PER_LAYER;
    if (max_reads > w->engram_io_slots) return true;

    const uint32_t rb = w->engram_row_bytes;
    k3_io_request reqs[kEngramIoMaxSlots];
    uint16_t batch = 0u;

    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        const uint64_t base_off = w->engram_table_off[el];
        const uint32_t total_slots = T * HY41_ENGRAM_COLS_PER_LAYER;
        for (uint32_t s = 0u; s < total_slots; ++s) {
            if (!w->engram_valid_host[el][s]) continue;
            const uint32_t t = s / HY41_ENGRAM_COLS_PER_LAYER;
            const uint32_t c = s % HY41_ENGRAM_COLS_PER_LAYER;
            const int64_t rid = w->engram_hash_host[(static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER + c];
            const uint64_t foff = base_off + static_cast<uint64_t>(rid) * rb;
            const uint64_t aoff = foff & ~UINT64_C(4095);
            const uint32_t diff = static_cast<uint32_t>(foff - aoff);
            const uint32_t alen = static_cast<uint32_t>(align_up_u64(diff + rb, 4096u));
            reqs[batch] = { w->engram_pack.direct_fd, aoff, alen, batch, batch };
            out->pending[batch] = { el, s, diff, batch };
            batch++;
        }
    }
    out->active = true;
    out->submitted = batch;
    if (batch == 0u) return true;
    return k3_io_uring_submit(w->engram_ring, reqs, batch, error, error_size);
}

static bool engram_reap_all_layers_async(hy41_worker     *w,
                                         engram_inflight *in,
                                         uint64_t        *out_rows_read,
                                         char            *error,
                                         size_t           error_size)
{
    if (!in->active || in->submitted == 0u) return true;
    const uint32_t rb = w->engram_row_bytes;
    k3_io_completion comps[kEngramIoMaxSlots];
    uint16_t reaped = 0u;
    while (reaped < in->submitted) {
        uint16_t got = 0u;
        if (!k3_io_uring_wait(w->engram_ring, comps, in->submitted, &got, error, error_size)) return false;
        for (uint16_t i = 0u; i < got; ++i) {
            if (comps[i].result < 0) {
                return set_err(error, error_size, "engram async io_uring read failed: %d", comps[i].result);
            }
            const uint16_t bi = static_cast<uint16_t>(comps[i].user_data);
            const engram_pending_copy &pc = in->pending[bi];
            memcpy(w->engram_rows_host[pc.el] + static_cast<size_t>(pc.slot) * rb,
                   w->engram_io_buf + static_cast<size_t>(pc.buf_idx) * kEngramIoSlotBytes + pc.in_buf_off,
                   rb);
            reaped++;
        }
    }
    if (out_rows_read) *out_rows_read += in->submitted;
    return true;
}

static bool gather_all_engram_layers_to_host(hy41_worker *w,
                                             uint32_t     T,
                                             uint64_t    *out_rows_read,
                                             char        *error,
                                             size_t       error_size)
{
    const uint32_t rb = w->engram_row_bytes;
    const uint32_t total_slots = T * HY41_ENGRAM_COLS_PER_LAYER;
    uint64_t n_valid_reads = 0u;

    if (w->synthetic) {
        for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
            for (uint32_t s = 0u; s < total_slots; ++s) {
                if (!w->engram_valid_host[el][s]) continue;
                const uint32_t t = s / HY41_ENGRAM_COLS_PER_LAYER;
                const uint32_t c = s % HY41_ENGRAM_COLS_PER_LAYER;
                const int64_t rid = w->engram_hash_host[(static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER + c];
                const uint32_t wrapped = static_cast<uint32_t>(rid % kSyntheticEngRows);
                memcpy(w->engram_rows_host[el] + static_cast<size_t>(s) * rb,
                       w->synthetic_engram_table_host + static_cast<size_t>(wrapped) * HY41_ENGRAM_HEAD_DIM,
                       rb);
                n_valid_reads++;
            }
        }
        if (out_rows_read) *out_rows_read += n_valid_reads;
        return true;
    }

    const bool use_uring = (w->engram_ring != nullptr && w->engram_pack.direct_fd >= 0);
    if (use_uring) {
        engram_pending_copy pending[kEngramIoMaxSlots];
        k3_io_request reqs[kEngramIoMaxSlots];
        k3_io_completion comps[kEngramIoMaxSlots];
        const uint16_t max_batch = w->engram_io_slots;
        const uint32_t grand_total = HY41_ENGRAM_LAYER_COUNT * total_slots;

        uint32_t cursor = 0u;
        while (cursor < grand_total) {
            uint16_t batch = 0u;
            while (cursor < grand_total && batch < max_batch) {
                const uint32_t idx = cursor++;
                const uint32_t el  = idx / total_slots;
                const uint32_t s   = idx % total_slots;
                if (!w->engram_valid_host[el][s]) continue;
                const uint32_t t = s / HY41_ENGRAM_COLS_PER_LAYER;
                const uint32_t c = s % HY41_ENGRAM_COLS_PER_LAYER;
                const int64_t rid = w->engram_hash_host[(static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER + c];
                const uint64_t foff = w->engram_table_off[el] + static_cast<uint64_t>(rid) * rb;
                const uint64_t aoff = foff & ~UINT64_C(4095);
                const uint32_t diff = static_cast<uint32_t>(foff - aoff);
                const uint32_t alen = static_cast<uint32_t>(align_up_u64(diff + rb, 4096u));
                reqs[batch] = { w->engram_pack.direct_fd, aoff, alen, batch, batch };
                pending[batch] = { el, s, diff, batch };
                batch++;
            }
            if (batch == 0u) break;
            if (!k3_io_uring_submit(w->engram_ring, reqs, batch, error, error_size)) return false;
            uint16_t reaped = 0u;
            while (reaped < batch) {
                uint16_t got = 0u;
                if (!k3_io_uring_wait(w->engram_ring, comps, batch, &got, error, error_size)) return false;
                for (uint16_t i = 0u; i < got; ++i) {
                    if (comps[i].result < 0) {
                        return set_err(error, error_size, "engram io_uring read failed: %d", comps[i].result);
                    }
                    const uint16_t bi = static_cast<uint16_t>(comps[i].user_data);
                    const engram_pending_copy &pc = pending[bi];
                    memcpy(w->engram_rows_host[pc.el] + static_cast<size_t>(pc.slot) * rb,
                           w->engram_io_buf + static_cast<size_t>(pc.buf_idx) * kEngramIoSlotBytes + pc.in_buf_off,
                           rb);
                    n_valid_reads++;
                    reaped++;
                }
            }
        }
    } else {
        for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
            const uint64_t base_off = w->engram_table_off[el];
            for (uint32_t s = 0u; s < total_slots; ++s) {
                if (!w->engram_valid_host[el][s]) continue;
                const uint32_t t = s / HY41_ENGRAM_COLS_PER_LAYER;
                const uint32_t c = s % HY41_ENGRAM_COLS_PER_LAYER;
                const int64_t rid = w->engram_hash_host[(static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER + c];
                const uint64_t foff = base_off + static_cast<uint64_t>(rid) * rb;
                if (!pread_exact(w->engram_pack.fd, w->engram_rows_host[el] + static_cast<size_t>(s) * rb, rb, foff)) {
                    return set_err(error, error_size, "engram pread failed at layer %u row %" PRId64, el, rid);
                }
                n_valid_reads++;
            }
        }
    }

    if (out_rows_read) *out_rows_read += n_valid_reads;
    return true;
}

static void reset_slot_state(hy41_worker *w, uint32_t sl)
{
    hy41_kv_slot_state &ks = w->slots[sl];
    ks.seq_pos            = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) ks.tk_ring_pos[i] = UINT32_MAX;
    if (ks.swa_ring_pos) {
        for (uint32_t i = 0u; i < w->swa_ring_cap; ++i) ks.swa_ring_pos[i] = UINT32_MAX;
    }
    ks.mrope_delta        = 0;
    memset(ks.mrope_ring, 0, sizeof ks.mrope_ring);
    ks.engram_prev[0]     = w->engram_meta.pad_id;
    ks.engram_prev[1]     = w->engram_meta.pad_id;
    ks.dfly_state_valid   = false;
    ks.dfly_state_seq_pos = 0u;
    for (uint32_t s = 0u; s < HY41_DSA_LAYER_COUNT; ++s) {
        if (ks.dsa_indexpool_carry[s]) {
            (void)hipMemsetAsync(ks.dsa_indexpool_carry[s], 0, 4u * HY41_INDEX_HEAD_DIM * sizeof(float), w->stream);
        }
        if (ks.dsa_tk_ring[s]) {
            (void)hipMemsetAsync(ks.dsa_tk_ring[s], 0, 16u * HY41_INDEX_HEAD_DIM * sizeof(float), w->stream);
        }
    }
}

static bool restore_indexpool_carries_atomic(hy41_worker        *w,
                                             hy41_kv_slot_state &ks,
                                             uint32_t            new_seq_pos,
                                             char               *error,
                                             size_t              error_size)
{
    /* Stage all 12 DSA IndexPool carry restores into dedicated staging buffers first so a failure
     * on any layer leaves every live carry buffer completely untouched! */
    for (uint32_t ds = 0u; ds < HY41_DSA_LAYER_COUNT; ++ds) {
        if (!hy41_rocm_indexpool_restore_carry_f32(w->rewind_carry_stage[ds], ks.dsa_tk_ring[ds], new_seq_pos, w->stream)) {
            return set_err(error, error_size, "indexpool carry restore failed at dsa slot %u", ds);
        }
    }
    for (uint32_t ds = 0u; ds < HY41_DSA_LAYER_COUNT; ++ds) {
        float *tmp = ks.dsa_indexpool_carry[ds];
        ks.dsa_indexpool_carry[ds] = w->rewind_carry_stage[ds];
        w->rewind_carry_stage[ds]  = tmp;
    }
    return true;
}

/* Each score row sees the full key history. Tile only the independent queries.
 * The next score pass and MLA both run after top-k on this stream. Only the
 * separate idx_topk array has to survive until attention and DFly capture. */
static bool select_indexpool_tiled(hy41_worker *w, const uint16_t *pool,
                                   uint32_t T, uint32_t groups, hipStream_t stream)
{
    if (!groups || w->attn_workspace_floats < groups) return false;
    const size_t rows = w->attn_workspace_floats / groups;
    for (size_t row = 0; row < T; row += rows) {
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(T - row, rows));
        if (!hy41_rocm_indexpool_select_f32(w->idx_topk + row * HY41_INDEX_TOP_K, w->attn_latent,
                                           w->idx_iq + row * HY41_INDEX_Q_DIM,
                                           w->idx_hw + row * HY41_INDEX_HEADS, pool, w->pos_dev + row,
                                           n, groups, HY41_INDEX_TOP_K, stream)) return false;
    }
    return true;
}

/* Forward a single chunk of T tokens (1 <= T <= chunk_size) on active slot.
 *   - compute_last_logits: computes final head + logits + argmax for token T-1 (and saves DFly state).
 *   - compute_all_logits:  verify mode (T <= 8), computes final head + logits + argmax for ALL T tokens
 *                          and captures verify_topk for target layers {25,29,33,37,41}. */
static bool forward_chunk(hy41_worker    *w,
                          const uint32_t *tokens,
                          const float    *vis_embeds_host_opt,
                          uint32_t        vis_embed_count,
                          uint32_t       *vis_cursor_opt,
                          const int32_t  *pos_xyz_host_opt,
                          uint32_t        T,
                          bool            compute_last_logits,
                          bool            compute_all_logits,
                          bool            is_prefill,
                          double         *io_ms_acc,
                          uint64_t       *engram_rows_acc,
                          char           *error,
                          size_t          error_size)
{
    hy41_kv_slot_state &ks = w->slots[w->active_slot];
    const uint32_t pos0 = ks.seq_pos;
    if (T == 0u || T > w->chunk_size || (HY41_SWA_WINDOW - 1u) + T > w->swa_ring_cap) {
        return set_err(error, error_size, "invalid chunk size T=%u (chunk=%u, swa_ring_cap=%u)",
                       T, w->chunk_size, w->swa_ring_cap);
    }
    if (pos0 + T > ks.capacity) {
        return set_err(error, error_size, "context overflow (%u + %u > max_context %u)", pos0, T, ks.capacity);
    }

    const bool use_mrope_xyz = (pos_xyz_host_opt != nullptr) || (ks.mrope_delta != 0);
    for (uint32_t t = 0u; t < T; ++t) {
        w->tok_ids_host[t] = (tokens[t] < w->vocab_size) ? tokens[t] : 0u;
        const int32_t lp   = static_cast<int32_t>(pos0 + t);
        w->pos_host[t]     = lp;
        int32_t rx, ry, rz;
        if (pos_xyz_host_opt) {
            rx = pos_xyz_host_opt[t * 3u + 0u];
            ry = pos_xyz_host_opt[t * 3u + 1u];
            rz = pos_xyz_host_opt[t * 3u + 2u];
        } else {
            rx = ry = rz = lp + ks.mrope_delta;
        }
        ks.mrope_ring[(pos0 + t) & 15u][0] = rx;
        ks.mrope_ring[(pos0 + t) & 15u][1] = ry;
        ks.mrope_ring[(pos0 + t) & 15u][2] = rz;
        if (use_mrope_xyz) {
            w->pos_xyz_host[t * 3u + 0u] = rx;
            w->pos_xyz_host[t * 3u + 1u] = ry;
            w->pos_xyz_host[t * 3u + 2u] = rz;
        }
    }

    const uint32_t first_g    = pos0 >> 2u;
    const uint32_t end_groups = (pos0 + T) >> 2u;
    const uint32_t n_emit     = (end_groups > first_g) ? (end_groups - first_g) : 0u;
    if (use_mrope_xyz && n_emit > 0u) {
        for (uint32_t gi = 0u; gi < n_emit; ++gi) {
            const uint32_t g_pos0 = (first_g + gi) << 2u;
            if (g_pos0 >= pos0) {
                const uint32_t lt = g_pos0 - pos0;
                w->idx_first_pos_xyz_host[gi * 3u + 0u] = w->pos_xyz_host[lt * 3u + 0u];
                w->idx_first_pos_xyz_host[gi * 3u + 1u] = w->pos_xyz_host[lt * 3u + 1u];
                w->idx_first_pos_xyz_host[gi * 3u + 2u] = w->pos_xyz_host[lt * 3u + 2u];
            } else {
                w->idx_first_pos_xyz_host[gi * 3u + 0u] = ks.mrope_ring[g_pos0 & 15u][0];
                w->idx_first_pos_xyz_host[gi * 3u + 1u] = ks.mrope_ring[g_pos0 & 15u][1];
                w->idx_first_pos_xyz_host[gi * 3u + 2u] = ks.mrope_ring[g_pos0 & 15u][2];
            }
        }
    }
    const int32_t *pos_xyz_dev_use = use_mrope_xyz ? w->pos_xyz_dev : nullptr;
    const int32_t *idx_xyz_dev_use = use_mrope_xyz ? w->idx_first_pos_xyz_dev : nullptr;

    engram_inflight eng_flight;
    eng_flight.submitted = 0u;
    eng_flight.active = false;
    bool engram_ready = false;

    if (w->engram_enabled) {
        uint32_t next_prev[2];
        hy41_engram_hash_batch(&w->engram_meta, tokens, nullptr, pos0, T, ks.engram_prev, w->engram_hash_host, next_prev);
        ks.engram_prev[0] = next_prev[0];
        ks.engram_prev[1] = next_prev[1];
        fill_engram_valid_masks(w, T);
        const double t_sub = now_ms();
        if (!engram_submit_all_layers_async(w, T, &eng_flight, error, error_size)) return false;
        if (io_ms_acc && eng_flight.active) *io_ms_acc += (now_ms() - t_sub);
    }

    hipStream_t s = w->stream;

    /* 1. Token embeddings (+ optional multimodal visual splice) -> 4-stream iHC state inpL[T, 4, 3072]. */
    if (!hy41_rocm_ihc_init_embed_f32(w->inpL, w->embed_tokens, w->tok_ids_dev, T, HY41_HIDDEN_SIZE, s)) {
        return set_err(error, error_size, "ihc_init_embed failed");
    }
    if (vis_embeds_host_opt && vis_cursor_opt) {
        uint32_t t = 0u;
        while (t < T) {
            if (tokens[t] == HY41_TOKEN_IMAGE_PAD || tokens[t] == HY41_TOKEN_VIDEO_PAD) {
                uint32_t r = t + 1u;
                while (r < T && (tokens[r] == HY41_TOKEN_IMAGE_PAD || tokens[r] == HY41_TOKEN_VIDEO_PAD)) ++r;
                const uint32_t rlen = r - t;
                if (*vis_cursor_opt + rlen > vis_embed_count) {
                    return set_err(error, error_size, "visual embedding count mismatch (need >= %u, have %u)",
                                   *vis_cursor_opt + rlen, vis_embed_count);
                }
                const float *vsrc = vis_embeds_host_opt + static_cast<size_t>(*vis_cursor_opt) * HY41_HIDDEN_SIZE;
                if (hipMemcpyAsync(w->cur, vsrc, static_cast<size_t>(rlen) * HY41_HIDDEN_SIZE * sizeof(float),
                                   hipMemcpyHostToDevice, s) != hipSuccess ||
                    !hy41_rocm_ihc_init_from_embeds_f32(w->inpL + static_cast<size_t>(t) * HY41_HC_DIM,
                                                        w->cur, rlen, HY41_HIDDEN_SIZE, s)) {
                    return set_err(error, error_size, "multimodal embedding splice failed");
                }
                *vis_cursor_opt += rlen;
                t = r;
            } else {
                ++t;
            }
        }
    }

    /* 2. Run all 42 transformer layers with ZERO mid-pass hipStreamSynchronize! */
    const bool do_prof = (getenv("HY41_PROFILE") != nullptr && getenv("HY41_PROFILE")[0] == '1');
    double p_engram = 0, p_ihc = 0, p_qkv = 0, p_absorb = 0, p_idx = 0, p_attn = 0, p_unabs = 0, p_gate_o = 0, p_moe_pre = 0, p_moe_int4 = 0, p_moe_post = 0, p_dense = 0, p_head = 0;
    auto ptick = [&](double &acc) {
        if (!do_prof) return;
        (void)hipStreamSynchronize(s);
        acc -= now_ms();
    };
    auto ptock = [&](double &acc) {
        if (!do_prof) return;
        (void)hipStreamSynchronize(s);
        acc += now_ms();
    };
    const float kq_scale = 1.0f / sqrtf(static_cast<float>(HY41_QK_HEAD_DIM));
    if (w->bf16_cache != nullptr && T >= 9u) {
        ergo_expert_cache_advance_prefill_epoch(w->bf16_cache, T);
    }

    for (uint32_t l = 0u; l < HY41_LAYER_COUNT; ++l) {
        const hy41_layer_weights &lw = w->layers[l];

        /* 2a. Optional 4-layer SSD Engram (layers 1, 11, 21, 31) before attention iHC pre. */
        const int32_t eslot = hy41_layer_engram_slot(l);
        if (w->engram_enabled && eslot >= 0) {
            if (!engram_ready) {
                const double t0 = now_ms();
                if (eng_flight.active) {
                    if (!engram_reap_all_layers_async(w, &eng_flight, engram_rows_acc, error, error_size)) return false;
                } else {
                    if (!gather_all_engram_layers_to_host(w, T, engram_rows_acc, error, error_size)) return false;
                }
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                if (io_ms_acc) *io_ms_acc += (now_ms() - t0);
                engram_ready = true;
            }
            ptick(p_engram);
            if (!hy41_rocm_engram_lookup_norm_f32(w->engram_normed, w->engram_rows_dev[eslot], w->engram_valid_dev[eslot],
                                                  lw.engram_lookup_gamma, T, w->engram_q8_0, HY41_ENGRAM_EPS, s) ||
                !hy41_rocm_bf16_matmul_f32(w->engram_kv, lw.engram_kv_proj_w, lw.engram_kv_proj_b,
                                           w->engram_normed, T, HY41_ENGRAM_KV_OUT_DIM, HY41_ENGRAM_FLAT_DIM, false, s) ||
                !hy41_rocm_engram_combine_inplace_f32(w->inpL, w->engram_kv, w->engram_tok_valid_dev[eslot],
                                                      lw.engram_norm_key, lw.engram_norm_query,
                                                      lw.engram_pre_gamma, lw.engram_per_hc_scales,
                                                      T, HY41_HIDDEN_SIZE, w->engram_kq_eps, HY41_ENGRAM_EPS, s)) {
                return set_err(error, error_size, "engram GPU ops failed at layer %u", l);
            }
            ptock(p_engram);
        }

        /* 2b. Attention iHC pre + input_layernorm -> cur[T, 3072], hc_post[T, 4]. */
        ptick(p_ihc);
        if (!hy41_rocm_ihc_pre_f32(w->cur, w->hc_post, w->inpL, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                   lw.input_layernorm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS,
                                   HY41_HC_MAGNITUDE, HY41_HC_EPS, s)) {
            return set_err(error, error_size, "ihc_pre(attn) failed at layer %u", l);
        }
        ptock(p_ihc);

        /* 2c. Gated MLA (32-head Sparse DSA + IndexPool vs 64-head SWA-512). */
        const bool is_dsa = hy41_layer_is_dsa(l);
        const uint32_t nh = hy41_layer_num_heads(l);
        const float theta = hy41_layer_rope_theta(l);
        const int32_t dsa_slot = hy41_layer_dsa_slot(l);
        const int32_t swa_slot = hy41_layer_swa_slot(l);
        uint16_t *kv_cache = is_dsa ? ks.dsa_kv_cache[dsa_slot] : ks.swa_kv_cache[swa_slot];
        const uint32_t kv_cap = is_dsa ? ks.capacity : w->swa_ring_cap;

        /* Reuse attn_gate until gate projection, then q_full after Q absorption.
         * Both hold C x 16384 floats, enough for any of these BF16 inputs. */
        ptick(p_qkv);
        if (!hy41_rocm_bf16_matmul_f32(w->qr, lw.q_a_proj, nullptr, w->cur, T, HY41_Q_LORA_RANK, HY41_HIDDEN_SIZE, false, s) ||
            !hy41_rocm_rmsnorm_f32(w->qr, w->qr, lw.q_a_layernorm, T, HY41_Q_LORA_RANK, HY41_RMS_NORM_EPS, s) ||
            !linear_f32(w->q_full, lw.q_b_proj, w->qr, T, nh * HY41_QK_HEAD_DIM, HY41_Q_LORA_RANK, s, w->attn_gate) ||
            !hy41_rocm_rope_interleaved_inplace_f32(w->q_full, w->pos_dev, pos_xyz_dev_use, static_cast<int32_t>(pos0),
                                                    T, nh, HY41_QK_HEAD_DIM, HY41_QK_ROPE_HEAD_DIM, theta, s) ||
            !hy41_rocm_bf16_matmul_f32(w->kv_raw, lw.kv_a_proj_with_mqa, nullptr, w->cur, T, HY41_KV_CACHE_DIM, HY41_HIDDEN_SIZE, false, s) ||
            !hy41_rocm_mla_write_kv_f16(kv_cache, w->kv_raw, lw.kv_a_layernorm, w->pos_dev, pos_xyz_dev_use,
                                        static_cast<int32_t>(pos0), T, kv_cap, !is_dsa, HY41_RMS_NORM_EPS, theta, s)) {
            return set_err(error, error_size, "MLA Q/KV prep failed at layer %u", l);
        }
        ptock(p_qkv);
        ptick(p_absorb);
        if (!hy41_rocm_mla_absorb_q_f32(w->q_absorbed, w->q_full, lw.kv_b_proj, T, nh, s)) {
            return set_err(error, error_size, "MLA absorb_q failed at layer %u", l);
        }
        ptock(p_absorb);

        if (is_dsa) {
            ptick(p_idx);
            if (!hy41_rocm_bf16_matmul_f32(w->idx_tk, lw.idx_token_key_proj, nullptr, w->cur, T, HY41_INDEX_HEAD_DIM, HY41_HIDDEN_SIZE, false, s) ||
                !hy41_rocm_rmsnorm_f32(w->idx_tk, w->idx_tk, lw.idx_token_key_norm, T, HY41_INDEX_HEAD_DIM, HY41_RMS_NORM_EPS, s) ||
                !hy41_rocm_indexpool_save_tk_ring_f32(ks.dsa_tk_ring[dsa_slot], w->idx_tk, pos0, T, s) ||
                !hy41_rocm_indexpool_assemble_groups_f32(w->idx_groups_f32, w->idx_first_pos,
                                                         ks.dsa_indexpool_carry[dsa_slot], w->idx_tk, pos0, T, s)) {
                return set_err(error, error_size, "IndexPool key update failed at layer %u", l);
            }
            if (n_emit > 0u) {
                uint16_t *dst_pool = ks.dsa_indexpool_cache[dsa_slot] + static_cast<size_t>(first_g) * HY41_INDEX_HEAD_DIM;
                if (!hy41_rocm_indexpool_pool_groups_mrope_f32(dst_pool, w->idx_groups_f32, lw.idx_key_val_proj,
                                                               lw.idx_key_gate_proj, lw.idx_intra_group_ape, lw.idx_key_norm,
                                                               w->idx_first_pos, idx_xyz_dev_use, n_emit, HY41_RMS_NORM_EPS, theta, s)) {
                    return set_err(error, error_size, "IndexPool pool_groups failed at layer %u", l);
                }
            }
            if (pos0 + T <= HY41_INDEX_TOP_K) {
                /* Bit-exact dense fast path: all causal tokens [0..qpos] fit inside top-2048,
                 * so IndexPool scores are unused; fill w->idx_topk once for all 12 DSA layers! */
                if (dsa_slot == 0) {
                    if (!hy41_rocm_indexpool_fill_dense_topk_i32(w->idx_topk, w->pos_dev, T, HY41_INDEX_TOP_K, s)) {
                        return set_err(error, error_size, "DSA dense IndexPool fill failed at layer %u", l);
                    }
                }
            } else {
                if (!hy41_rocm_bf16_matmul_f32(w->idx_iq, lw.idx_query_proj, nullptr, w->qr, T, HY41_INDEX_Q_DIM, HY41_Q_LORA_RANK, false, s) ||
                    !hy41_rocm_rope_interleaved_inplace_f32(w->idx_iq, w->pos_dev, pos_xyz_dev_use, static_cast<int32_t>(pos0),
                                                            T, HY41_INDEX_HEADS, HY41_INDEX_HEAD_DIM, HY41_INDEX_ROPE_DIM, theta, s) ||
                    !hy41_rocm_bf16_matmul_f32(w->idx_hw, lw.idx_head_weight_proj, nullptr, w->cur, T, HY41_INDEX_HEADS, HY41_HIDDEN_SIZE, true, s) ||
                    !select_indexpool_tiled(w, ks.dsa_indexpool_cache[dsa_slot], T, end_groups, s)) {
                    return set_err(error, error_size, "DSA IndexPool failed at layer %u", l);
                }
            }
            /* Capture IndexPool top-k for DFly2.1 target layers {25, 29, 33, 37, 41}. */
            if (w->dfly_enabled && (compute_all_logits || compute_last_logits)) {
                const int32_t dplane = dfly_target_layer_to_plane(l);
                if (dplane >= 0) {
                    if (compute_all_logits) {
                        if (hipMemcpyAsync(w->verify_topk + static_cast<size_t>(dplane) * HY41_DFLY_BLOCK_SIZE * HY41_INDEX_TOP_K,
                                           w->idx_topk,
                                           static_cast<size_t>(T) * HY41_INDEX_TOP_K * sizeof(int32_t),
                                           hipMemcpyDeviceToDevice, s) != hipSuccess) {
                            return set_err(error, error_size, "DFly verify_topk capture failed at layer %u", l);
                        }
                    } else {
                        if (hipMemcpyAsync(ks.dfly_target_topk + static_cast<size_t>(dplane) * HY41_INDEX_TOP_K,
                                           w->idx_topk + static_cast<size_t>(T - 1u) * HY41_INDEX_TOP_K,
                                           HY41_INDEX_TOP_K * sizeof(int32_t),
                                           hipMemcpyDeviceToDevice, s) != hipSuccess) {
                            return set_err(error, error_size, "DFly target_topk capture failed at layer %u", l);
                        }
                    }
                }
            }
            ptock(p_idx);
            ptick(p_attn);
            if (!hy41_rocm_mla_attn_latent_ex_f32(w->attn_latent, w->q_absorbed, kv_cache, lw.learnable_sink_param,
                                                  w->pos_dev, w->idx_topk, T, nh, kv_cap, HY41_INDEX_TOP_K, 0u, false,
                                                  kq_scale, w->fast_prefill_attn, s)) {
                return set_err(error, error_size, "DSA MLA failed at layer %u", l);
            }
            ptock(p_attn);
        } else {
            ptick(p_attn);
            if (!hy41_rocm_mla_attn_latent_ex_f32(w->attn_latent, w->q_absorbed, kv_cache, lw.learnable_sink_param,
                                                  w->pos_dev, nullptr, T, nh, kv_cap, 0u, HY41_SWA_WINDOW, true,
                                                  kq_scale, w->fast_prefill_attn, s)) {
                return set_err(error, error_size, "SWA MLA failed at layer %u", l);
            }
            ptock(p_attn);
        }

        /* Unabsorb V -> elementwise sigmoid(linear_gate) -> o_proj -> post_proj_norm -> iHC post. */
        ptick(p_unabs);
        if (!hy41_rocm_mla_unabsorb_v_f32(w->attn_v, w->attn_latent, lw.kv_b_proj, T, nh, s)) {
            return set_err(error, error_size, "MLA unabsorb_v failed at layer %u", l);
        }
        ptock(p_unabs);
        ptick(p_gate_o);
        bool gate_ok = false;
        if (lw.linear_gate.is_fp8 &&
            hy41_rocm_fp8_block128_matmul_sigmoid_mul_supported(T, HY41_HIDDEN_SIZE)) {
            gate_ok = hy41_rocm_fp8_block128_matmul_sigmoid_mul_f32(
                w->attn_v, static_cast<const uint8_t *>(lw.linear_gate.weight),
                lw.linear_gate.scale_bf16, w->cur, T, nh * HY41_V_HEAD_DIM, HY41_HIDDEN_SIZE, s);
        } else {
            gate_ok = linear_f32(w->attn_gate, lw.linear_gate, w->cur, T, nh * HY41_V_HEAD_DIM, HY41_HIDDEN_SIZE, s, w->q_full) &&
                      hy41_rocm_sigmoid_mul_f32(w->attn_v, w->attn_v, w->attn_gate,
                                                static_cast<uint64_t>(T) * nh * HY41_V_HEAD_DIM, s);
        }
        if (!gate_ok ||
            !linear_f32(w->attn_o, lw.o_proj, w->attn_v, T, HY41_HIDDEN_SIZE, nh * HY41_V_HEAD_DIM, s, w->q_full) ||
            !hy41_rocm_rmsnorm_f32(w->attn_o, w->attn_o, lw.post_proj_norm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s)) {
            return set_err(error, error_size, "MLA gate/out failed at layer %u", l);
        }
        ptock(p_gate_o);
        ptick(p_ihc);
        if (!hy41_rocm_ihc_post_f32(w->inpL, w->inpL, w->attn_o, w->hc_post, T, HY41_HIDDEN_SIZE, s) ||
            !hy41_rocm_ihc_pre_f32(w->cur, w->hc_post, w->inpL, lw.hc_mlp_fn, lw.hc_mlp_scale, lw.hc_mlp_base,
                                   lw.post_attention_layernorm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS,
                                   HY41_HC_MAGNITUDE, HY41_HC_EPS, s)) {
            return set_err(error, error_size, "ihc_post(attn)/pre(mlp) failed at layer %u", l);
        }
        ptock(p_ihc);

        /* 2e. Dense L0 vs LatentMoE L1..41 + sandwich norm + iHC post. */
        if (hy41_layer_is_dense(l)) {
            ptick(p_dense);
            if (!hy41_rocm_bf16_swiglu_matmul_f32(w->dense_g, w->dense_u, lw.dense_gate_proj, lw.dense_up_proj,
                                                  w->cur, T, HY41_DENSE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, s) ||
                !hy41_rocm_bf16_matmul_f32(w->attn_o, lw.dense_down_proj, nullptr, w->dense_g, T, HY41_HIDDEN_SIZE, HY41_DENSE_INTERMEDIATE_SIZE, false, s) ||
                !hy41_rocm_rmsnorm_f32(w->attn_o, w->attn_o, lw.dense_post_fc2_norm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s)) {
                return set_err(error, error_size, "Dense L0 MLP failed");
            }
            ptock(p_dense);
        } else {
            ptick(p_moe_pre);
            if (!hy41_rocm_bf16_matmul_f32(w->router_logits, lw.moe_gate_weight, nullptr, w->cur, T, HY41_ROUTED_EXPERTS, HY41_HIDDEN_SIZE, true, s) ||
                !hy41_rocm_moe_topk_router_f32(w->topk_ids, w->topk_weights, w->router_logits, lw.moe_gate_bias_f32,
                                               T, HY41_ROUTED_EXPERTS, HY41_EXPERTS_PER_TOK, HY41_ROUTED_SCALING_FACTOR, s) ||
                !hy41_rocm_bf16_matmul_f32(w->routed_in, lw.moe_routed_down, nullptr, w->cur, T, HY41_ROUTED_LATENT_SIZE, HY41_HIDDEN_SIZE, false, s)) {
                return set_err(error, error_size, "LatentMoE pre failed at layer %u", l);
            }
            ptock(p_moe_pre);
            ptick(p_moe_int4);
            if (w->variant == HY41_VARIANT_BF16_NATIVE) {
                if (!bf16_moe_layer_forward(w, l, T, is_prefill, error, error_size)) {
                    return false;
                }
            } else if (w->variant == HY41_VARIANT_INT8_G128) {
                if (!hy41_rocm_int8_g128_latent_moe_ex_f32(w->routed_lat, w->moe_inter,
                                                           w->moe_grouped_scratch, w->moe_grouped_scratch_bytes,
                                                           lw.moe_exp_gate_up_i8, lw.moe_exp_gate_up_scale,
                                                           lw.moe_exp_down_i8, lw.moe_exp_down_scale,
                                                           w->routed_in, w->topk_ids, w->topk_weights,
                                                           T, HY41_ROUTED_EXPERTS, HY41_EXPERTS_PER_TOK,
                                                           HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE,
                                                           HY41_SWIGLU_LIMIT, s)) {
                    return set_err(error, error_size, "LatentMoE int8 failed at layer %u", l);
                }
            } else {
                if (!hy41_rocm_int4_latent_moe_ex_f32(w->routed_lat, w->moe_inter,
                                                      w->moe_grouped_scratch, w->moe_grouped_scratch_bytes,
                                                      lw.moe_exp_gate_up_packed, lw.moe_exp_gate_up_scale,
                                                      lw.moe_exp_down_packed, lw.moe_exp_down_scale,
                                                      w->routed_in, w->topk_ids, w->topk_weights,
                                                      T, HY41_ROUTED_EXPERTS, HY41_EXPERTS_PER_TOK,
                                                      HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE,
                                                      HY41_SWIGLU_LIMIT, s)) {
                    return set_err(error, error_size, "LatentMoE int4 failed at layer %u", l);
                }
            }
            ptock(p_moe_int4);
            ptick(p_moe_post);
            if (!hy41_rocm_bf16_matmul_f32(w->routed_out, lw.moe_routed_up, nullptr, w->routed_lat, T, HY41_HIDDEN_SIZE, HY41_ROUTED_LATENT_SIZE, false, s) ||
                !hy41_rocm_bf16_swiglu_matmul_f32(w->shared_g, w->shared_u, lw.moe_shared_gate, lw.moe_shared_up,
                                                  w->cur, T, HY41_MOE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, s) ||
                !hy41_rocm_bf16_matmul_f32(w->shared_out, lw.moe_shared_down, nullptr, w->shared_g, T, HY41_HIDDEN_SIZE, HY41_MOE_INTERMEDIATE_SIZE, false, s) ||
                !hy41_rocm_add_inplace_f32(w->routed_out, w->shared_out, static_cast<uint64_t>(T) * HY41_HIDDEN_SIZE, s) ||
                !hy41_rocm_rmsnorm_f32(w->attn_o, w->routed_out, lw.moe_combine_norm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s)) {
                return set_err(error, error_size, "LatentMoE post failed at layer %u", l);
            }
            ptock(p_moe_post);
        }

        ptick(p_ihc);
        if (!hy41_rocm_ihc_post_f32(w->inpL, w->inpL, w->attn_o, w->hc_post, T, HY41_HIDDEN_SIZE, s)) {
            return set_err(error, error_size, "ihc_post(mlp) failed at layer %u", l);
        }
        ptock(p_ihc);
    }

    /* 3. Final iHC head + final RMSNorm + lm_head logits + argmax! */
    if (compute_all_logits) {
        ptick(p_head);
        const bool exact_lm = (T <= 4u) || (getenv("HY41_EXACT_VERIFY") != nullptr && getenv("HY41_EXACT_VERIFY")[0] == '1');
        if (!hy41_rocm_ihc_head_f32(w->verify_final_h, w->inpL, w->hc_head_fn, w->hc_head_scale, w->hc_head_base,
                                    w->final_norm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, HY41_HC_EPS, s) ||
            !hy41_rocm_bf16_matmul_f32(w->verify_logits_dev, w->lm_head, nullptr, w->verify_final_h, T, w->vocab_size, HY41_HIDDEN_SIZE, exact_lm, s) ||
            !hy41_rocm_argmax_batch_f32(w->verify_argmax_id_dev, w->verify_argmax_val_dev, w->verify_logits_dev, T, w->vocab_size, s)) {
            return set_err(error, error_size, "verify head / lm_head / argmax failed");
        }
        ptock(p_head);
    } else if (compute_last_logits) {
        ptick(p_head);
        const float *last_inpL = w->inpL + static_cast<size_t>(T - 1u) * HY41_HC_DIM;
        if (!hy41_rocm_ihc_head_f32(w->final_h, last_inpL, w->hc_head_fn, w->hc_head_scale, w->hc_head_base,
                                    w->final_norm, 1u, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, HY41_HC_EPS, s) ||
            !hy41_rocm_bf16_matmul_f32(w->logits_dev, w->lm_head, nullptr, w->final_h, 1u, w->vocab_size, HY41_HIDDEN_SIZE, true, s) ||
            !hy41_rocm_argmax_batch_f32(w->argmax_id_dev, w->argmax_val_dev, w->logits_dev, 1u, w->vocab_size, s)) {
            return set_err(error, error_size, "final head / lm_head / argmax failed");
        }
        if (w->dfly_enabled) {
            if (hipMemcpyAsync(ks.dfly_target_hidden, w->final_h, HY41_HIDDEN_SIZE * sizeof(float),
                               hipMemcpyDeviceToDevice, s) != hipSuccess) {
                return set_err(error, error_size, "DFly target_hidden capture failed");
            }
            ks.dfly_state_valid   = true;
            ks.dfly_state_seq_pos = pos0 + T;
        }
        ptock(p_head);
    }
    if (do_prof) {
        fprintf(stderr,
                "[PROF T=%u pos0=%u] eng=%.1f ihc=%.1f qkv=%.1f abs=%.1f idx=%.1f attn=%.1f unabs=%.1f gate_o=%.1f dense=%.1f m_pre=%.1f m_moe=%.1f m_post=%.1f head=%.1f (sum=%.1f ms)\n",
                T, pos0, p_engram, p_ihc, p_qkv, p_absorb, p_idx, p_attn, p_unabs, p_gate_o,
                p_dense, p_moe_pre, p_moe_int4, p_moe_post, p_head,
                p_engram + p_ihc + p_qkv + p_absorb + p_idx + p_attn + p_unabs + p_gate_o +
                p_dense + p_moe_pre + p_moe_int4 + p_moe_post + p_head);
    }

    const uint32_t end_pos = pos0 + T;
    const uint32_t tk_start = (T > 16u) ? (end_pos - 16u) : pos0;
    for (uint32_t p = tk_start; p < end_pos; ++p) {
        ks.tk_ring_pos[p & 15u] = p;
    }
    if (ks.swa_ring_pos) {
        const uint32_t swa_start = (T > w->swa_ring_cap) ? (end_pos - w->swa_ring_cap) : pos0;
        for (uint32_t p = swa_start; p < end_pos; ++p) {
            ks.swa_ring_pos[p % w->swa_ring_cap] = p;
        }
    }
    ks.seq_pos = end_pos;
    return true;
}

/* Exact DFly2.1 proposal: fuse012 -> 5 KV-Share/Index-Share layers -> final_norm -> FP8 lm_head ->
 * 7-step INT4 logit_correction + confidence_head. Returns the prefix retained for verification. */
static bool dfly_propose(hy41_worker             *w,
                         uint32_t                 bonus_token,
                         uint32_t                 W,
                         bool                     greedy,
                         const hy41_spec_params  *params,
                         uint32_t                *out_drafts,
                         uint32_t                *out_count,
                         nc5f_sparse_dist        *out_q_dists_opt,
                         char                    *error,
                         size_t                   error_size)
{
    hy41_kv_slot_state &ks = w->slots[w->active_slot];
    const uint32_t anchor  = ks.seq_pos;
    hipStream_t s          = w->stream;
    const hy41_dfly_weights &df = w->dfly;

    /* 1. Prepare block_ids = [bonus_token, MASK, ..., MASK] and positions [anchor .. anchor+W-1]. */
    const bool use_mrope = (ks.mrope_delta != 0);
    for (uint32_t j = 0u; j < W; ++j) {
        const uint32_t tid = (j == 0u) ? bonus_token : HY41_DFLY_MASK_TOKEN_ID;
        w->tok_ids_host[j] = (tid < w->vocab_size) ? tid : 0u;
        w->pos_host[j]     = static_cast<int32_t>(anchor + j);
        if (use_mrope) {
            const int32_t rp = static_cast<int32_t>(anchor + j) + ks.mrope_delta;
            w->pos_xyz_host[j * 3u + 0u] = rp;
            w->pos_xyz_host[j * 3u + 1u] = rp;
            w->pos_xyz_host[j * 3u + 2u] = rp;
        }
    }
    const int32_t *pos_xyz_use = use_mrope ? w->pos_xyz_dev : nullptr;

    /* 2. Build causal draft top-k rows [5, W, 2056] from captured target top-k [5, 2048]. */
    if (!hy41_rocm_dfly_build_draft_topk_i32(w->dfly_draft_topk, ks.dfly_target_topk,
                                             static_cast<int32_t>(anchor), W, HY41_INDEX_TOP_K,
                                             kDflyDraftTopkStride, s)) {
        return set_err(error, error_size, "dfly_build_draft_topk failed");
    }

    /* 3. Embed block_ids + fuse012 injection using target_hidden. */
    if (!hy41_rocm_embed_lookup_f32(w->dfly_hidden, w->embed_tokens, w->tok_ids_dev, W, HY41_HIDDEN_SIZE, s) ||
        !hy41_rocm_rmsnorm_f32(w->dfly_concat, w->dfly_hidden, df.mtp_enorm, 1u, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
        !hy41_rocm_rmsnorm_f32(w->dfly_concat + HY41_HIDDEN_SIZE, ks.dfly_target_hidden, df.mtp_hnorm, 1u, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
        !hy41_rocm_bf16_matmul_f32(w->dfly_fused, df.mtp_eh_proj, nullptr, w->dfly_concat, 1u, HY41_HIDDEN_SIZE, 2u * HY41_HIDDEN_SIZE, false, s) ||
        !hy41_rocm_dfly_fuse012_apply_f32(w->dfly_hidden, w->dfly_fused, df.mtp_gate, df.mtp_gate1, df.mtp_gate2, W, HY41_HIDDEN_SIZE, s)) {
        return set_err(error, error_size, "dfly embed / fuse012 failed");
    }

    /* 4. Run 5 DFly layers sharing target DSA KV caches {25, 29, 33, 37, 41}. */
    const float kq_scale = 1.0f / sqrtf(static_cast<float>(HY41_QK_HEAD_DIM));
    for (uint32_t dl = 0u; dl < HY41_DFLY_LAYER_COUNT; ++dl) {
        const hy41_dfly_layer_weights &lw = df.layers[dl];
        const int32_t tgt_layer = hy41_dfly_target_kv_layer(dl);
        const int32_t dsa_slot  = hy41_layer_dsa_slot(static_cast<uint32_t>(tgt_layer));
        uint16_t *kv_cache      = ks.dsa_kv_cache[dsa_slot];
        const int32_t *dl_topk  = w->dfly_draft_topk + static_cast<size_t>(dl) * W * kDflyDraftTopkStride;

        if (!hy41_rocm_rmsnorm_f32(w->cur, w->dfly_hidden, lw.input_layernorm, W, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
            !hy41_rocm_bf16_matmul_f32(w->qr, lw.q_a_proj, nullptr, w->cur, W, HY41_Q_LORA_RANK, HY41_HIDDEN_SIZE, false, s) ||
            !hy41_rocm_rmsnorm_f32(w->qr, w->qr, lw.q_a_layernorm, W, HY41_Q_LORA_RANK, HY41_RMS_NORM_EPS, s) ||
            !linear_f32(w->q_full, lw.q_b_proj, w->qr, W, HY41_DFLY_HEADS * HY41_QK_HEAD_DIM, HY41_Q_LORA_RANK, s) ||
            !hy41_rocm_rope_interleaved_inplace_f32(w->q_full, w->pos_dev, pos_xyz_use, static_cast<int32_t>(anchor),
                                                    W, HY41_DFLY_HEADS, HY41_QK_HEAD_DIM, HY41_QK_ROPE_HEAD_DIM, HY41_DSA_ROPE_THETA, s) ||
            !hy41_rocm_bf16_matmul_f32(w->kv_raw, lw.kv_a_proj_with_mqa, nullptr, w->cur, W, HY41_KV_CACHE_DIM, HY41_HIDDEN_SIZE, false, s) ||
            !hy41_rocm_mla_write_kv_f16(kv_cache, w->kv_raw, lw.kv_a_layernorm, w->pos_dev, pos_xyz_use,
                                        static_cast<int32_t>(anchor), W, ks.capacity, false, HY41_RMS_NORM_EPS, HY41_DSA_ROPE_THETA, s) ||
            !hy41_rocm_mla_absorb_q_f32(w->q_absorbed, w->q_full, lw.kv_b_proj, W, HY41_DFLY_HEADS, s) ||
            !hy41_rocm_mla_attn_latent_f32(w->attn_latent, w->q_absorbed, kv_cache, lw.learnable_sink_f32,
                                           w->pos_dev, dl_topk, W, HY41_DFLY_HEADS, ks.capacity,
                                           kDflyDraftTopkStride, 0u, false, kq_scale, s) ||
            !hy41_rocm_mla_unabsorb_v_f32(w->attn_v, w->attn_latent, lw.kv_b_proj, W, HY41_DFLY_HEADS, s) ||
            !linear_f32(w->attn_gate, lw.linear_gate, w->cur, W, HY41_DFLY_HEADS * HY41_V_HEAD_DIM, HY41_HIDDEN_SIZE, s) ||
            !hy41_rocm_sigmoid_mul_f32(w->attn_v, w->attn_v, w->attn_gate, static_cast<uint64_t>(W) * HY41_DFLY_HEADS * HY41_V_HEAD_DIM, s) ||
            !linear_f32(w->attn_o, lw.o_proj, w->attn_v, W, HY41_HIDDEN_SIZE, HY41_DFLY_HEADS * HY41_V_HEAD_DIM, s) ||
            !hy41_rocm_rmsnorm_f32(w->attn_o, w->attn_o, lw.post_proj_norm, W, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
            !hy41_rocm_add_inplace_f32(w->dfly_hidden, w->attn_o, static_cast<uint64_t>(W) * HY41_HIDDEN_SIZE, s)) {
            return set_err(error, error_size, "dfly attn failed at layer %u", dl);
        }

        if (!hy41_rocm_rmsnorm_f32(w->cur, w->dfly_hidden, lw.post_attention_layernorm, W, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
            !linear_f32(w->dfly_mlp_g, lw.mlp_gate_proj, w->cur, W, HY41_DFLY_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, s) ||
            !linear_f32(w->dfly_mlp_u, lw.mlp_up_proj, w->cur, W, HY41_DFLY_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, s) ||
            !hy41_rocm_swiglu_f32(w->dfly_mlp_g, w->dfly_mlp_g, w->dfly_mlp_u, static_cast<uint64_t>(W) * HY41_DFLY_INTERMEDIATE_SIZE, s) ||
            !linear_f32(w->attn_o, lw.mlp_down_proj, w->dfly_mlp_g, W, HY41_HIDDEN_SIZE, HY41_DFLY_INTERMEDIATE_SIZE, s) ||
            !hy41_rocm_add_inplace_f32(w->dfly_hidden, w->attn_o, static_cast<uint64_t>(W) * HY41_HIDDEN_SIZE, s)) {
            return set_err(error, error_size, "dfly mlp failed at layer %u", dl);
        }
    }

    /* 5. Final norm + batched private FP8 lm_head -> dfly_base_logits[W, vocab_size]. */
    if (!hy41_rocm_rmsnorm_f32(w->dfly_hidden, w->dfly_hidden, df.final_norm, W, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
        !linear_f32(w->dfly_base_logits, df.lm_head, w->dfly_hidden, W, w->vocab_size, HY41_HIDDEN_SIZE, s)) {
        return set_err(error, error_size, "dfly final_norm / lm_head failed");
    }

    /* 6. Autoregressive rank-128 INT4 logit_correction + confidence_head across steps 0..W-1!
     *    In greedy mode this runs with ZERO mid-loop CPU-GPU syncs! */
    if (!greedy) {
        if (!w->host_tmp_logits) w->host_tmp_logits = new std::vector<float>();
        if (w->host_tmp_logits->size() < w->vocab_size) w->host_tmp_logits->resize(w->vocab_size);
    }

    for (uint32_t step = 0u; step < W; ++step) {
        const float *slot_h   = w->dfly_hidden + static_cast<size_t>(step) * HY41_HIDDEN_SIZE;
        float       *step_lg  = w->dfly_base_logits + static_cast<size_t>(step) * w->vocab_size;
        const uint32_t *prev_dev = (step == 0u) ? w->tok_ids_dev : (w->dfly_draft_ids_dev + (step - 1u));

        if (!hy41_rocm_rmsnorm_f32(w->dfly_concat, slot_h, df.lc_hidden_norm, 1u, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
            !hy41_rocm_embed_lookup_f32(w->dfly_fused, w->embed_tokens, prev_dev, 1u, HY41_HIDDEN_SIZE, s) ||
            !hy41_rocm_rmsnorm_f32(w->dfly_concat + HY41_HIDDEN_SIZE, w->dfly_fused, df.lc_embed_norm, 1u, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s)) {
            return set_err(error, error_size, "dfly logit_correction prep failed at step %u", step);
        }

        const bool lc_proj_ok = df.lc_is_bf16
            ? (hy41_rocm_bf16_matmul_f32(w->dfly_lc_g, df.lc_gate_bf16, nullptr, w->dfly_concat, 1u, HY41_DFLY_LC_INTERMEDIATE, 2u * HY41_HIDDEN_SIZE, true, s) &&
               hy41_rocm_bf16_matmul_f32(w->dfly_lc_u, df.lc_up_bf16, nullptr, w->dfly_concat, 1u, HY41_DFLY_LC_INTERMEDIATE, 2u * HY41_HIDDEN_SIZE, true, s) &&
               hy41_rocm_swiglu_f32(w->dfly_lc_g, w->dfly_lc_g, w->dfly_lc_u, HY41_DFLY_LC_INTERMEDIATE, s) &&
               hy41_rocm_bf16_matmul_f32(w->dfly_lc_low, df.lc_down_bf16, nullptr, w->dfly_lc_g, 1u, HY41_DFLY_LC_RANK, HY41_DFLY_LC_INTERMEDIATE, true, s) &&
               hy41_rocm_dfly_lc_scale_and_conf_f32(w->dfly_lc_low, w->dfly_confs_dev + step, slot_h, df.lc_slot_scale, step,
                                                    df.conf_w, df.conf_b, HY41_HIDDEN_SIZE, HY41_DFLY_LC_RANK, s) &&
               hy41_rocm_bf16_matmul_f32(w->dfly_lc_delta, df.lc_out_bf16, nullptr, w->dfly_lc_low, 1u, w->vocab_size, HY41_DFLY_LC_RANK, true, s))
            : (hy41_rocm_int4_g128_matmul_f32(w->dfly_lc_g, df.lc_gate_packed, df.lc_gate_scale, w->dfly_concat, 1u, HY41_DFLY_LC_INTERMEDIATE, 2u * HY41_HIDDEN_SIZE, s) &&
               hy41_rocm_int4_g128_matmul_f32(w->dfly_lc_u, df.lc_up_packed, df.lc_up_scale, w->dfly_concat, 1u, HY41_DFLY_LC_INTERMEDIATE, 2u * HY41_HIDDEN_SIZE, s) &&
               hy41_rocm_swiglu_f32(w->dfly_lc_g, w->dfly_lc_g, w->dfly_lc_u, HY41_DFLY_LC_INTERMEDIATE, s) &&
               hy41_rocm_int4_g128_matmul_f32(w->dfly_lc_low, df.lc_down_packed, df.lc_down_scale, w->dfly_lc_g, 1u, HY41_DFLY_LC_RANK, HY41_DFLY_LC_INTERMEDIATE, s) &&
               hy41_rocm_dfly_lc_scale_and_conf_f32(w->dfly_lc_low, w->dfly_confs_dev + step, slot_h, df.lc_slot_scale, step,
                                                    df.conf_w, df.conf_b, HY41_HIDDEN_SIZE, HY41_DFLY_LC_RANK, s) &&
               hy41_rocm_int4_g128_matmul_f32(w->dfly_lc_delta, df.lc_out_packed, df.lc_out_scale, w->dfly_lc_low, 1u, w->vocab_size, HY41_DFLY_LC_RANK, s));

        if (!lc_proj_ok ||
            !hy41_rocm_add_inplace_f32(step_lg, w->dfly_lc_delta, w->vocab_size, s)) {
            return set_err(error, error_size, "dfly logit_correction failed at step %u", step);
        }

        if (greedy) {
            if (!hy41_rocm_argmax_batch_f32(w->dfly_draft_ids_dev + step, w->argmax_val_dev, step_lg, 1u, w->vocab_size, s)) {
                return set_err(error, error_size, "dfly argmax failed at step %u", step);
            }
        } else {
            if (hipMemcpyAsync(w->host_tmp_logits->data(), step_lg, static_cast<size_t>(w->vocab_size) * sizeof(float),
                               hipMemcpyDeviceToHost, s) != hipSuccess ||
                hipStreamSynchronize(s) != hipSuccess) {
                return set_err(error, error_size, "dfly sampled logits sync failed at step %u", step);
            }
            /* The sync above also publishes confidence, which depends only on the
             * hidden state and the preceding token. No later proposal survives this
             * cutoff. Keep drawing the full block when RNG replay is required. */
            if (params->skip_trimmed_sampling && params->conf_thresh > 0.0f &&
                !(w->dfly_confs_host[step] >= params->conf_thresh)) {
                W = step;
                break;
            }
            if (!nc5f_sparse_dist_from_dense(w->host_tmp_logits->data(), w->vocab_size,
                                             params->temperature, params->top_k, params->top_p,
                                             &out_q_dists_opt[step])) {
                return set_err(error, error_size, "dfly sparse_dist failed at step %u", step);
            }
            const uint32_t sampled = nc5f_sparse_dist_sample(&out_q_dists_opt[step], params->rng_state, nullptr);
            w->dfly_draft_ids_host[step] = sampled;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
        }
    }

    if (greedy) {
        if (hipStreamSynchronize(s) != hipSuccess) {
            return set_err(error, error_size, "dfly propose stream sync failed");
        }
    }
    uint32_t count = 0u;
    while (count < W && (!(params->conf_thresh > 0.0f) || w->dfly_confs_host[count] >= params->conf_thresh)) {
        out_drafts[count] = w->dfly_draft_ids_host[count];
        ++count;
    }
    *out_count = count;
    return true;
}

extern "C" {

void hy41_worker_config_init(hy41_worker_config *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    cfg->max_context      = kDefaultMaxContext;
    cfg->chunk_size       = HY41_DEFAULT_PREFILL_CHUNK;
    cfg->kv_slots          = 1u;
    cfg->engram_direct_io  = true;
    cfg->fast_prefill_attn = true;
}

void hy41_spec_params_init(hy41_spec_params *p)
{
    if (!p) return;
    memset(p, 0, sizeof *p);
    p->max_draft   = kDefaultDflyMaxDraft;
    p->conf_thresh = 0.50f;
    p->temperature = 0.0f;
    p->top_p       = 1.0f;
    p->top_k       = 0u;
    p->rng_state   = nullptr;
}

bool hy41_worker_create(hy41_worker             **out,
                        const hy41_worker_config *cfg,
                        char                     *error,
                        size_t                    error_size)
{
    if (!out || !cfg || !cfg->bundle_dir) return set_err(error, error_size, "invalid hy41_worker_create args");
    *out = nullptr;

    hy41_worker *w = static_cast<hy41_worker *>(calloc(1u, sizeof *w));
    if (!w) return set_err(error, error_size, "OOM allocating hy41_worker");
    w->vocab_size       = HY41_VOCAB_SIZE;
    w->max_context      = (cfg->max_context > 0u && cfg->max_context <= HY41_MAX_CONTEXT) ? cfg->max_context : kDefaultMaxContext;
    w->chunk_size       = hy41_normalize_prefill_chunk(cfg->chunk_size);
    w->kv_slots         = (cfg->kv_slots > 0u && cfg->kv_slots <= kMaxKvSlots) ? cfg->kv_slots : 1u;
    if (cfg->secondary_context && (w->kv_slots < 2u || cfg->secondary_context > w->max_context)) {
        free(w);
        return set_err(error, error_size, "secondary_context requires multiple slots and must not exceed max_context");
    }
    w->secondary_context = cfg->secondary_context;
    w->active_slot      = 0u;
    w->engram_kq_eps     = cfg->engram_bf16_eps ? HY41_ENGRAM_BF16_EPS : HY41_ENGRAM_EPS;
    w->engram_direct_io  = cfg->engram_direct_io;
    w->fast_prefill_attn = cfg->fast_prefill_attn;
    if (hipStreamCreate(&w->stream) != hipSuccess) {
        free(w);
        return set_err(error, error_size, "hipStreamCreate failed");
    }

    char path[1024];
    snprintf(path, sizeof path, "%s/manifest.json", cfg->bundle_dir);
    if (!load_manifest_json(path, &w->engram_meta, &w->variant, &w->engram_q8_0, &w->fp8_attn, error, error_size)) {
        hy41_worker_destroy(w);
        return false;
    }
    if (w->variant != HY41_VARIANT_INT4_NATIVE &&
        w->variant != HY41_VARIANT_BF16_NATIVE &&
        w->variant != HY41_VARIANT_INT8_G128) {
        hy41_worker_destroy(w);
        return set_err(error, error_size, "hy41_worker requires native INT4, symmetric INT8-g128, or lossless BF16 bundle");
    }
    w->engram_row_bytes = w->engram_q8_0 ? HY41_ENGRAM_Q8_0_ROW_BYTES : HY41_ENGRAM_BF16_ROW_BYTES;

    /* 1. Open, validate, and stream static.hy41 to GPU arena. */
    hy41_pack_file static_pack;
    snprintf(path, sizeof path, "%s/static.hy41", cfg->bundle_dir);
    if (!hy41_pack_open(&static_pack, path, false, false, error, error_size) ||
        !hy41_pack_validate_static(&static_pack, w->fp8_attn, error, error_size)) {
        hy41_pack_close(&static_pack);
        hy41_worker_destroy(w);
        return false;
    }
    const hy41_pack_tensor *tmap = hy41_pack_find(&static_pack, "engram.token_map");
    if (!tmap || !pread_exact(static_pack.fd, w->engram_meta.token_map, sizeof w->engram_meta.token_map, tmap->offset)) {
        hy41_pack_close(&static_pack);
        hy41_worker_destroy(w);
        return set_err(error, error_size, "failed reading engram.token_map from static.hy41");
    }

    std::vector<uint64_t> static_offs;
    if (!load_pack_into_gpu_arena(&static_pack, &w->static_arena, &w->static_arena_bytes, static_offs, error, error_size)) {
        hy41_pack_close(&static_pack);
        hy41_worker_destroy(w);
        return false;
    }

    auto resolve_s = [&](const char *name) -> const void * {
        for (uint32_t i = 0u; i < static_pack.header.tensor_count; ++i) {
            if (strcmp(static_pack.tensors[i].name, name) == 0) {
                return w->static_arena + static_offs[i];
            }
        }
        return nullptr;
    };
    auto resolve_s_fmt = [&](const char *fmt, uint32_t l) -> const void * {
        char nm[HY41_PACK_NAME_MAX];
        snprintf(nm, sizeof nm, fmt, l);
        return resolve_s(nm);
    };

    w->embed_tokens  = static_cast<const uint16_t *>(resolve_s("model.embed_tokens.weight"));
    w->hc_head_fn    = static_cast<const float    *>(resolve_s("model.hc_head.hc_head_fn"));
    w->hc_head_scale = static_cast<const float    *>(resolve_s("model.hc_head.hc_head_scale"));
    w->hc_head_base  = static_cast<const float    *>(resolve_s("model.hc_head.hc_head_base"));
    w->final_norm    = static_cast<const uint16_t *>(resolve_s("model.norm.weight"));
    w->lm_head       = static_cast<const uint16_t *>(resolve_s("lm_head.weight"));

    for (uint32_t l = 0u; l < HY41_LAYER_COUNT; ++l) {
        hy41_layer_weights &lw = w->layers[l];
        const bool fp8_l = w->fp8_attn && (l > 0u);
        lw.input_layernorm          = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.input_layernorm.weight", l));
        lw.post_attention_layernorm = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.post_attention_layernorm.weight", l));
        lw.hc_attn_fn               = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.hc_attn_layer.hc_pre.hc_fn", l));
        lw.hc_attn_scale            = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.hc_attn_layer.hc_pre.hc_scale", l));
        lw.hc_attn_base             = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.hc_attn_layer.hc_pre.hc_base", l));
        lw.hc_mlp_fn                = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.hc_mlp_layer.hc_pre.hc_fn", l));
        lw.hc_mlp_scale             = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.hc_mlp_layer.hc_pre.hc_scale", l));
        lw.hc_mlp_base              = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.hc_mlp_layer.hc_pre.hc_base", l));

        lw.q_a_proj          = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.q_a_proj.weight", l));
        lw.q_a_layernorm     = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.q_a_layernorm.weight", l));
        lw.q_b_proj          = { resolve_s_fmt("model.layers.%u.self_attn.q_b_proj.weight", l),
                                 fp8_l ? static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.q_b_proj.weight_scale", l)) : nullptr,
                                 fp8_l };
        lw.kv_a_proj_with_mqa= static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.kv_a_proj_with_mqa.weight", l));
        lw.kv_a_layernorm    = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.kv_a_layernorm.weight", l));
        lw.kv_b_proj         = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.kv_b_proj.weight", l));
        lw.learnable_sink_param = static_cast<const float *>(resolve_s_fmt("model.layers.%u.self_attn.learnable_sink_param", l));
        lw.linear_gate       = { resolve_s_fmt("model.layers.%u.self_attn.linear_gate.weight", l),
                                 fp8_l ? static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.linear_gate.weight_scale", l)) : nullptr,
                                 fp8_l };
        lw.o_proj            = { resolve_s_fmt("model.layers.%u.self_attn.o_proj.weight", l),
                                 fp8_l ? static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.o_proj.weight_scale", l)) : nullptr,
                                 fp8_l };
        lw.post_proj_norm    = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.post_proj_norm.weight", l));

        if (hy41_layer_is_dsa(l)) {
            lw.idx_query_proj       = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.query_projection.weight", l));
            lw.idx_head_weight_proj = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.head_weight_projection.weight", l));
            lw.idx_token_key_proj   = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.token_key_projection.weight", l));
            lw.idx_token_key_norm   = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.token_key_norm.weight", l));
            lw.idx_key_val_proj     = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.key_value_projection.weight", l));
            lw.idx_key_gate_proj    = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.key_gate_projection.weight", l));
            lw.idx_intra_group_ape  = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.intra_group_ape", l));
            lw.idx_key_norm         = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.self_attn.compressed_indexer.key_norm.weight", l));
        }
        if (hy41_layer_is_dense(l)) {
            lw.dense_gate_proj      = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.gate_proj.weight", l));
            lw.dense_up_proj        = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.up_proj.weight", l));
            lw.dense_down_proj      = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.down_proj.weight", l));
            lw.dense_post_fc2_norm  = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.post_fc2_norm.weight", l));
        } else {
            lw.moe_gate_weight      = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.gate.weight", l));
            lw.moe_gate_bias_f32    = static_cast<const float    *>(resolve_s_fmt("model.layers.%u.mlp.gate.e_score_correction_bias", l));
            lw.moe_routed_down      = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.routed_expert_down_proj.weight", l));
            lw.moe_routed_up        = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.routed_expert_up_proj.weight", l));
            lw.moe_shared_gate      = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.shared_experts.gate_proj.weight", l));
            lw.moe_shared_up        = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.shared_experts.up_proj.weight", l));
            lw.moe_shared_down      = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.shared_experts.down_proj.weight", l));
            lw.moe_combine_norm     = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.mlp.combine_output_norm.weight", l));
        }
        if (hy41_layer_engram_slot(l) >= 0) {
            lw.engram_lookup_gamma  = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.engram_layer.lookup_gamma", l));
            lw.engram_kv_proj_w     = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.engram_layer.kv_proj.weight", l));
            lw.engram_kv_proj_b     = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.engram_layer.kv_proj.bias", l));
            lw.engram_norm_key      = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.engram_layer.norm_key", l));
            lw.engram_norm_query    = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.engram_layer.norm_query", l));
            lw.engram_pre_gamma     = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.engram_layer.unified_pre_gamma", l));
            lw.engram_per_hc_scales = static_cast<const uint16_t *>(resolve_s_fmt("model.layers.%u.engram_layer.unified_per_hc_scales", l));
        }
    }
    hy41_pack_close(&static_pack);

    /* 2. For INT4: stream 71.35 GiB experts.hy41 to GPU arena (100% resident).
     *    For BF16: defer expert pool allocation until after dfly + KV + scratch so MemAvailable auto-sizing is exact! */
    if (w->variant == HY41_VARIANT_INT4_NATIVE) {
        hy41_pack_file exp_pack;
        snprintf(path, sizeof path, "%s/experts.hy41", cfg->bundle_dir);
        if (!hy41_pack_open(&exp_pack, path, false, false, error, error_size) ||
            !hy41_pack_validate_experts(&exp_pack, w->variant, error, error_size)) {
            hy41_pack_close(&exp_pack);
            hy41_worker_destroy(w);
            return false;
        }
        std::vector<uint64_t> exp_offs;
        if (!load_pack_into_gpu_arena(&exp_pack, &w->experts_arena, &w->experts_arena_bytes, exp_offs, error, error_size)) {
            hy41_pack_close(&exp_pack);
            hy41_worker_destroy(w);
            return false;
        }
        auto resolve_e = [&](const char *fmt, uint32_t l) -> const void * {
            char nm[HY41_PACK_NAME_MAX];
            snprintf(nm, sizeof nm, fmt, l);
            for (uint32_t i = 0u; i < exp_pack.header.tensor_count; ++i) {
                if (strcmp(exp_pack.tensors[i].name, nm) == 0) return w->experts_arena + exp_offs[i];
            }
            return nullptr;
        };
        for (uint32_t l = HY41_DENSE_LAYER_COUNT; l < HY41_LAYER_COUNT; ++l) {
            w->layers[l].moe_exp_gate_up_packed = static_cast<const uint32_t *>(resolve_e("model.layers.%u.mlp.experts.gate_up_proj_packed", l));
            w->layers[l].moe_exp_gate_up_scale  = static_cast<const uint16_t *>(resolve_e("model.layers.%u.mlp.experts.gate_up_proj_scale", l));
            w->layers[l].moe_exp_down_packed    = static_cast<const uint32_t *>(resolve_e("model.layers.%u.mlp.experts.down_proj_packed", l));
            w->layers[l].moe_exp_down_scale     = static_cast<const uint16_t *>(resolve_e("model.layers.%u.mlp.experts.down_proj_scale", l));
        }
        hy41_pack_close(&exp_pack);
        w->bf16_slots_per_layer = HY41_ROUTED_EXPERTS;
    } else if (w->variant == HY41_VARIANT_INT8_G128) {
        /* Stream 140.54 GiB symmetric group-128 INT8 experts into 41 per-layer GPU slabs (~3.43 GiB each,
         * avoiding any single >100 GiB KFD BO!). */
        hy41_pack_file exp_pack;
        snprintf(path, sizeof path, "%s/experts.hy41", cfg->bundle_dir);
        if (!hy41_pack_open(&exp_pack, path, false, false, error, error_size) ||
            !hy41_pack_validate_experts(&exp_pack, w->variant, error, error_size)) {
            hy41_pack_close(&exp_pack);
            hy41_worker_destroy(w);
            return false;
        }
        /* Double-buffered async H2D streaming: overlaps NVMe pread with GPU copies across 41 slabs. */
        constexpr size_t kBounce = 64u * 1024u * 1024u;
        void *bounce[2] = { nullptr, nullptr };
        hipStream_t load_stream = nullptr;
        hipEvent_t  copy_ev[2]  = { nullptr, nullptr };
        bool        ev_pending[2] = { false, false };
        if (hipHostMalloc(&bounce[0], kBounce, hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(&bounce[1], kBounce, hipHostMallocDefault) != hipSuccess ||
            hipStreamCreateWithFlags(&load_stream, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&copy_ev[0], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&copy_ev[1], hipEventDisableTiming) != hipSuccess) {
            if (copy_ev[0]) (void)hipEventDestroy(copy_ev[0]);
            if (copy_ev[1]) (void)hipEventDestroy(copy_ev[1]);
            if (load_stream) (void)hipStreamDestroy(load_stream);
            if (bounce[0]) (void)hipHostFree(bounce[0]);
            if (bounce[1]) (void)hipHostFree(bounce[1]);
            hy41_pack_close(&exp_pack);
            hy41_worker_destroy(w);
            return set_err(error, error_size, "INT8 async loader staging init failed");
        }
        uint64_t total_slab_bytes = 0u;
        uint32_t bslot = 0u;
        bool ok = true;
        for (uint32_t ml = 0u; ml < HY41_MOE_LAYER_COUNT && ok; ++ml) {
            const uint32_t l = HY41_DENSE_LAYER_COUNT + ml;
            const char *fmts[4] = {
                "model.layers.%u.mlp.experts.gate_up_proj",
                "model.layers.%u.mlp.experts.gate_up_proj_scale",
                "model.layers.%u.mlp.experts.down_proj",
                "model.layers.%u.mlp.experts.down_proj_scale"
            };
            const hy41_pack_tensor *ts[4];
            uint64_t loffs[4];
            uint64_t cursor = 0u;
            for (int k = 0; k < 4; ++k) {
                char nm[HY41_PACK_NAME_MAX];
                snprintf(nm, sizeof nm, fmts[k], l);
                ts[k] = hy41_pack_find(&exp_pack, nm);
                if (!ts[k]) {
                    set_err(error, error_size, "INT8 experts.hy41 missing '%s'", nm);
                    ok = false;
                    break;
                }
                cursor = align_up_u64(cursor, 256u);
                loffs[k] = cursor;
                cursor += ts[k]->nbytes;
            }
            if (!ok) break;
            hipError_t st = hipMalloc(reinterpret_cast<void **>(&w->int8_expert_slab[ml]), static_cast<size_t>(cursor));
            if (st != hipSuccess) {
                set_err(error, error_size, "hipMalloc INT8 expert slab %u/%u (%.2f GiB): %s",
                        ml + 1u, HY41_MOE_LAYER_COUNT,
                        static_cast<double>(cursor) / (1024.0 * 1024.0 * 1024.0), hipGetErrorString(st));
                ok = false;
                break;
            }
            total_slab_bytes += cursor;
            for (int k = 0; k < 4 && ok; ++k) {
                uint64_t done = 0u;
                while (done < ts[k]->nbytes) {
                    const size_t chunk = (ts[k]->nbytes - done > kBounce) ? kBounce : static_cast<size_t>(ts[k]->nbytes - done);
                    if (ev_pending[bslot] && hipEventSynchronize(copy_ev[bslot]) != hipSuccess) {
                        set_err(error, error_size, "INT8 async H2D sync failed on '%s'", ts[k]->name);
                        ok = false;
                        break;
                    }
                    ev_pending[bslot] = false;
                    if (!pread_exact(exp_pack.fd, bounce[bslot], chunk, ts[k]->offset + done) ||
                        hipMemcpyAsync(w->int8_expert_slab[ml] + loffs[k] + done, bounce[bslot], chunk,
                                       hipMemcpyHostToDevice, load_stream) != hipSuccess ||
                        hipEventRecord(copy_ev[bslot], load_stream) != hipSuccess) {
                        set_err(error, error_size, "failed async streaming INT8 tensor '%s' to GPU", ts[k]->name);
                        ok = false;
                        break;
                    }
                    ev_pending[bslot] = true;
                    bslot ^= 1u;
                    done += chunk;
                }
                (void)posix_fadvise(exp_pack.fd, static_cast<off_t>(ts[k]->offset), static_cast<off_t>(ts[k]->nbytes), POSIX_FADV_DONTNEED);
            }
            w->layers[l].moe_exp_gate_up_i8    = reinterpret_cast<const int8_t   *>(w->int8_expert_slab[ml] + loffs[0]);
            w->layers[l].moe_exp_gate_up_scale = reinterpret_cast<const uint16_t *>(w->int8_expert_slab[ml] + loffs[1]);
            w->layers[l].moe_exp_down_i8       = reinterpret_cast<const int8_t   *>(w->int8_expert_slab[ml] + loffs[2]);
            w->layers[l].moe_exp_down_scale    = reinterpret_cast<const uint16_t *>(w->int8_expert_slab[ml] + loffs[3]);
        }
        if (hipStreamSynchronize(load_stream) != hipSuccess && ok) {
            set_err(error, error_size, "INT8 async loader final stream sync failed");
            ok = false;
        }
        (void)hipEventDestroy(copy_ev[0]);
        (void)hipEventDestroy(copy_ev[1]);
        (void)hipStreamDestroy(load_stream);
        (void)hipHostFree(bounce[0]);
        (void)hipHostFree(bounce[1]);
        hy41_pack_close(&exp_pack);
        if (!ok) {
            hy41_worker_destroy(w);
            return false;
        }
        w->experts_arena_bytes  = total_slab_bytes;
        w->bf16_slots_per_layer = HY41_ROUTED_EXPERTS;
    }

    /* 3. Optional DFly2.1 speculative drafter (auto-load dfly.hy41 if present & not disabled). */
    if (!cfg->disable_dfly) {
        snprintf(path, sizeof path, "%s/dfly.hy41", cfg->bundle_dir);
        struct stat st;
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) {
            if (!load_dfly_pack(w, path, error, error_size)) {
                hy41_worker_destroy(w);
                return false;
            }
        }
    }

    /* 4. Open 4-layer SSD Engram sidecar (zero RAM footprint). */
    if (!cfg->disable_engram) {
        if (cfg->engram_path_override && cfg->engram_path_override[0]) {
            snprintf(path, sizeof path, "%s", cfg->engram_path_override);
        } else {
            snprintf(path, sizeof path, "%s/engram.hy41", cfg->bundle_dir);
        }
        if (!hy41_pack_open(&w->engram_pack, path, false, cfg->engram_direct_io, error, error_size) ||
            !hy41_pack_validate_engram(&w->engram_pack, w->engram_q8_0, error, error_size)) {
            hy41_worker_destroy(w);
            return false;
        }
        w->engram_pack_open = true;
        w->engram_enabled = true;
        const uint32_t elayers[4] = { 1u, 11u, 21u, 31u };
        for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
            char nm[HY41_PACK_NAME_MAX];
            snprintf(nm, sizeof nm, "model.layers.%u.engram_layer.multi_head_embedding.embedding.weight", elayers[el]);
            const hy41_pack_tensor *et = hy41_pack_find(&w->engram_pack, nm);
            w->engram_table_off[el] = et->offset;
        }
        if (cfg->engram_direct_io && w->engram_pack.direct_fd >= 0) {
            const uint16_t try_slots[2] = { static_cast<uint16_t>(kEngramIoMaxSlots), 64u };
            for (int ti = 0; ti < 2 && !w->engram_ring; ++ti) {
                const uint16_t ns = try_slots[ti];
                uint8_t *buf = nullptr;
                if (posix_memalign(reinterpret_cast<void **>(&buf), 4096u, static_cast<size_t>(ns) * kEngramIoSlotBytes) == 0) {
                    struct iovec iovs[kEngramIoMaxSlots];
                    for (uint16_t i = 0u; i < ns; ++i) {
                        iovs[i] = { buf + static_cast<size_t>(i) * kEngramIoSlotBytes, kEngramIoSlotBytes };
                    }
                    char ring_err[128];
                    if (k3_io_uring_create(&w->engram_ring, iovs, ns, ring_err, sizeof ring_err)) {
                        w->engram_io_buf   = buf;
                        w->engram_io_slots = ns;
                    } else {
                        free(buf);
                    }
                }
            }
        }
    }

    if (!alloc_caches_and_scratch(w, error, error_size)) {
        hy41_worker_destroy(w);
        return false;
    }
    if (w->variant == HY41_VARIANT_BF16_NATIVE) {
        if (!init_bf16_experts(w, cfg->bundle_dir, cfg->expert_cache_gib, cfg->engram_direct_io, error, error_size)) {
            hy41_worker_destroy(w);
            return false;
        }
    }

    for (uint32_t sl = 0u; sl < w->kv_slots; ++sl) reset_slot_state(w, sl);
    if (cfg->verbose) {
        if (w->variant == HY41_VARIANT_BF16_NATIVE) {
            fprintf(stderr,
                    "[hy41] loaded %s (BF16): static=%.2f GiB experts=%.2f GiB(%u/512 %s, %s) dfly=%.2f GiB(%s) "
                    "kv=%.2f GiB(slots=%u,ctx=%u,secondary=%u) scratch=%.2f MiB attn=%s engram=%s(%s)\n",
                    cfg->bundle_dir,
                    static_cast<double>(w->static_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(w->experts_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                    w->bf16_slots_per_layer,
                    w->bf16_all_resident ? "resident" : "DLFU",
                    w->bf16_all_resident ? "VRAM" : ((w->bf16_ring && w->bf16_exp_pack.direct_fd >= 0) ? "O_DIRECT+io_uring" : "pread"),
                    static_cast<double>(w->dfly_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                    w->dfly_enabled ? "on" : "off",
                    static_cast<double>(w->kv_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
                    w->kv_slots, w->max_context, w->secondary_context ? w->secondary_context : w->max_context,
                    static_cast<double>(w->scratch_gpu_bytes) / (1024.0 * 1024.0),
                    w->fast_prefill_attn ? "fp16-wmma" : "f32",
                    w->engram_enabled ? (w->engram_q8_0 ? "q8_0" : "bf16") : "disabled",
                    (w->engram_ring && w->engram_pack.direct_fd >= 0) ? "O_DIRECT+io_uring" : "pread");
        } else {
            fprintf(stderr,
                    "[hy41] loaded %s%s: static=%.2f GiB experts=%.2f GiB dfly=%.2f GiB(%s) "
                    "kv=%.2f GiB(slots=%u,ctx=%u,secondary=%u) scratch=%.2f MiB attn=%s engram=%s(%s)\n",
                    cfg->bundle_dir,
                    (w->variant == HY41_VARIANT_INT8_G128) ? " (INT8-g128)" : "",
                    static_cast<double>(w->static_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(w->experts_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(w->dfly_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                    w->dfly_enabled ? "on" : "off",
                    static_cast<double>(w->kv_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
                    w->kv_slots, w->max_context, w->secondary_context ? w->secondary_context : w->max_context,
                    static_cast<double>(w->scratch_gpu_bytes) / (1024.0 * 1024.0),
                    w->fast_prefill_attn ? "fp16-wmma" : "f32",
                    w->engram_enabled ? (w->engram_q8_0 ? "q8_0" : "bf16") : "disabled",
                    (w->engram_ring && w->engram_pack.direct_fd >= 0) ? "O_DIRECT+io_uring" : "pread");
        }
    }

    *out = w;
    return true;
}

bool hy41_worker_create_synthetic(hy41_worker **out,
                                  uint32_t      max_context,
                                  uint32_t      chunk_size,
                                  char         *error,
                                  size_t        error_size)
{
    return hy41_worker_create_synthetic_ex(out, max_context, chunk_size, true, error, error_size);
}

bool hy41_worker_create_synthetic_ex(hy41_worker **out,
                                     uint32_t      max_context,
                                     uint32_t      chunk_size,
                                     bool          fast_prefill_attn,
                                     char         *error,
                                     size_t        error_size)
{
    if (!out) return set_err(error, error_size, "invalid synthetic args");
    *out = nullptr;

    hy41_worker *w = static_cast<hy41_worker *>(calloc(1u, sizeof *w));
    if (!w) return set_err(error, error_size, "OOM");
    w->synthetic        = true;
    w->variant          = HY41_VARIANT_INT4_NATIVE;
    w->fp8_attn         = true;
    w->fast_prefill_attn = fast_prefill_attn;
    w->engram_enabled   = true;
    w->engram_q8_0      = false;
    w->engram_row_bytes = HY41_ENGRAM_BF16_ROW_BYTES;
    w->engram_kq_eps    = HY41_ENGRAM_EPS;
    w->vocab_size       = kSyntheticVocab;
    w->max_context      = max_context ? max_context : 2048u;
    w->chunk_size       = (chunk_size > 0u) ? hy41_normalize_prefill_chunk(chunk_size) : 32u;
    w->kv_slots         = 2u; /* exercises multi-slot isolation too */
    w->active_slot      = 0u;
    if (hipStreamCreate(&w->stream) != hipSuccess) { free(w); return set_err(error, error_size, "hipStreamCreate failed"); }

    hy41_engram_meta_init_defaults(&w->engram_meta);
    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        w->engram_meta.multipliers[el][0] = UINT64_C(62742304940187) + el * 2u;
        w->engram_meta.multipliers[el][1] = UINT64_C(30423196829293) + el * 2u;
        w->engram_meta.multipliers[el][2] = UINT64_C(18572685455693) + el * 2u;
    }

    struct syn_slot { const void **dst; uint64_t bytes; uint64_t off; int kind; };
    std::vector<syn_slot> slots;
    auto add_slot = [&](auto **ptr, uint64_t bytes, int kind) {
        slots.push_back({ reinterpret_cast<const void **>(ptr), bytes, 0u, kind });
    };

    const uint16_t *t_embed = nullptr, *t_fnorm = nullptr, *t_lm = nullptr;
    const float    *t_hfn = nullptr, *t_hsc = nullptr, *t_hba = nullptr;
    const uint16_t *t_norm_h = nullptr;
    const float    *t_hc_fn = nullptr, *t_hc_sc = nullptr, *t_hc_ba = nullptr;
    const uint16_t *t_qa = nullptr, *t_qan = nullptr, *t_kva = nullptr, *t_kvan = nullptr;
    const uint16_t *t_qb_bf16 = nullptr, *t_lg_bf16 = nullptr, *t_op_bf16 = nullptr;
    const uint8_t  *t_qb_dsa = nullptr, *t_lg_dsa = nullptr, *t_op_dsa = nullptr;
    const uint16_t *t_qbs_dsa = nullptr, *t_lgs_dsa = nullptr, *t_ops_dsa = nullptr;
    const uint16_t *t_kvb_dsa = nullptr;
    const float    *t_sink_dsa = nullptr;
    const uint8_t  *t_qb_swa = nullptr, *t_lg_swa = nullptr, *t_op_swa = nullptr;
    const uint16_t *t_qbs_swa = nullptr, *t_lgs_swa = nullptr, *t_ops_swa = nullptr;
    const uint16_t *t_kvb_swa = nullptr;
    const float    *t_sink_swa = nullptr;
    const uint16_t *t_iq = nullptr, *t_ihw = nullptr, *t_itk = nullptr, *t_itkn = nullptr;
    const float    *t_ikv = nullptr, *t_ikg = nullptr, *t_iape = nullptr, *t_ikn = nullptr;
    const uint16_t *t_dg = nullptr, *t_du = nullptr, *t_dd = nullptr;
    const uint16_t *t_mg = nullptr, *t_mrd = nullptr, *t_mru = nullptr, *t_msg = nullptr, *t_msu = nullptr, *t_msd = nullptr;
    const float    *t_mgb = nullptr;
    const uint16_t *t_elg = nullptr, *t_ekvw = nullptr, *t_ekvb = nullptr, *t_enk = nullptr, *t_enq = nullptr, *t_epg = nullptr, *t_ehs = nullptr;

    add_slot(&t_embed,   static_cast<uint64_t>(kSyntheticVocab) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_lm,      static_cast<uint64_t>(kSyntheticVocab) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_hfn,     static_cast<uint64_t>(HY41_HC_MULT) * HY41_HC_DIM * 4u, 6);
    add_slot(&t_hsc,     4u, 8);
    add_slot(&t_hba,     HY41_HC_MULT * 4u, 6);
    add_slot(&t_fnorm,   HY41_HIDDEN_SIZE * 2u, 1);
    add_slot(&t_norm_h,  HY41_HIDDEN_SIZE * 2u, 1);
    add_slot(&t_hc_fn,   static_cast<uint64_t>(HY41_HC_MIX_DIM) * HY41_HC_DIM * 4u, 6);
    add_slot(&t_hc_sc,   8u, 8);
    add_slot(&t_hc_ba,   HY41_HC_MIX_DIM * 4u, 6);

    add_slot(&t_qa,      static_cast<uint64_t>(HY41_Q_LORA_RANK) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_qan,     HY41_Q_LORA_RANK * 2u, 1);
    add_slot(&t_kva,     static_cast<uint64_t>(HY41_KV_CACHE_DIM) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_kvan,    HY41_KV_LORA_RANK * 2u, 1);

    add_slot(&t_qb_bf16, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_QK_HEAD_DIM) * HY41_Q_LORA_RANK * 2u, 0);
    add_slot(&t_lg_bf16, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_V_HEAD_DIM) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_op_bf16, static_cast<uint64_t>(HY41_HIDDEN_SIZE) * (HY41_DSA_HEADS * HY41_V_HEAD_DIM) * 2u, 0);

    add_slot(&t_qb_dsa,  static_cast<uint64_t>(HY41_DSA_HEADS * HY41_QK_HEAD_DIM) * HY41_Q_LORA_RANK, 2);
    add_slot(&t_qbs_dsa, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_QK_HEAD_DIM / 128u) * (HY41_Q_LORA_RANK / 128u) * 2u, 5);
    add_slot(&t_lg_dsa,  static_cast<uint64_t>(HY41_DSA_HEADS * HY41_V_HEAD_DIM) * HY41_HIDDEN_SIZE, 2);
    add_slot(&t_lgs_dsa, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_V_HEAD_DIM / 128u) * (HY41_HIDDEN_SIZE / 128u) * 2u, 5);
    add_slot(&t_op_dsa,  static_cast<uint64_t>(HY41_HIDDEN_SIZE) * (HY41_DSA_HEADS * HY41_V_HEAD_DIM), 2);
    add_slot(&t_ops_dsa, static_cast<uint64_t>(HY41_HIDDEN_SIZE / 128u) * (HY41_DSA_HEADS * HY41_V_HEAD_DIM / 128u) * 2u, 5);
    add_slot(&t_kvb_dsa, static_cast<uint64_t>(HY41_DSA_HEADS * 448u) * HY41_KV_LORA_RANK * 2u, 0);
    add_slot(&t_sink_dsa, HY41_DSA_HEADS * 4u, 6);

    add_slot(&t_qb_swa,  static_cast<uint64_t>(HY41_SWA_HEADS * HY41_QK_HEAD_DIM) * HY41_Q_LORA_RANK, 2);
    add_slot(&t_qbs_swa, static_cast<uint64_t>(HY41_SWA_HEADS * HY41_QK_HEAD_DIM / 128u) * (HY41_Q_LORA_RANK / 128u) * 2u, 5);
    add_slot(&t_lg_swa,  static_cast<uint64_t>(HY41_SWA_HEADS * HY41_V_HEAD_DIM) * HY41_HIDDEN_SIZE, 2);
    add_slot(&t_lgs_swa, static_cast<uint64_t>(HY41_SWA_HEADS * HY41_V_HEAD_DIM / 128u) * (HY41_HIDDEN_SIZE / 128u) * 2u, 5);
    add_slot(&t_op_swa,  static_cast<uint64_t>(HY41_HIDDEN_SIZE) * (HY41_SWA_HEADS * HY41_V_HEAD_DIM), 2);
    add_slot(&t_ops_swa, static_cast<uint64_t>(HY41_HIDDEN_SIZE / 128u) * (HY41_SWA_HEADS * HY41_V_HEAD_DIM / 128u) * 2u, 5);
    add_slot(&t_kvb_swa, static_cast<uint64_t>(HY41_SWA_HEADS * 448u) * HY41_KV_LORA_RANK * 2u, 0);
    add_slot(&t_sink_swa, HY41_SWA_HEADS * 4u, 6);

    add_slot(&t_iq,      static_cast<uint64_t>(HY41_INDEX_Q_DIM) * HY41_Q_LORA_RANK * 2u, 0);
    add_slot(&t_ihw,     static_cast<uint64_t>(HY41_INDEX_HEADS) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_itk,     static_cast<uint64_t>(HY41_INDEX_HEAD_DIM) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_itkn,    HY41_INDEX_HEAD_DIM * 2u, 1);
    add_slot(&t_ikv,     static_cast<uint64_t>(HY41_INDEX_HEAD_DIM) * HY41_INDEX_HEAD_DIM * 4u, 6);
    add_slot(&t_ikg,     static_cast<uint64_t>(HY41_INDEX_HEAD_DIM) * HY41_INDEX_HEAD_DIM * 4u, 6);
    add_slot(&t_iape,    4u * HY41_INDEX_HEAD_DIM * 4u, 6);
    add_slot(&t_ikn,     HY41_INDEX_HEAD_DIM * 4u, 7);

    add_slot(&t_dg,      static_cast<uint64_t>(HY41_DENSE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_du,      static_cast<uint64_t>(HY41_DENSE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_dd,      static_cast<uint64_t>(HY41_HIDDEN_SIZE) * HY41_DENSE_INTERMEDIATE_SIZE * 2u, 0);

    add_slot(&t_mg,      static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_mgb,     static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * 4u, 3);
    add_slot(&t_mrd,     static_cast<uint64_t>(HY41_ROUTED_LATENT_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_mru,     static_cast<uint64_t>(HY41_HIDDEN_SIZE) * HY41_ROUTED_LATENT_SIZE * 2u, 0);
    add_slot(&t_msg,     static_cast<uint64_t>(HY41_MOE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_msu,     static_cast<uint64_t>(HY41_MOE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_msd,     static_cast<uint64_t>(HY41_HIDDEN_SIZE) * HY41_MOE_INTERMEDIATE_SIZE * 2u, 0);

    add_slot(&t_elg,     static_cast<uint64_t>(HY41_ENGRAM_COLS_PER_LAYER) * HY41_ENGRAM_HEAD_DIM * 2u, 1);
    add_slot(&t_ekvw,    static_cast<uint64_t>(HY41_ENGRAM_KV_OUT_DIM) * HY41_ENGRAM_FLAT_DIM * 2u, 0);
    add_slot(&t_ekvb,    static_cast<uint64_t>(HY41_ENGRAM_KV_OUT_DIM) * 2u, 0);
    add_slot(&t_enk,     static_cast<uint64_t>(HY41_HC_MULT) * HY41_HIDDEN_SIZE * 2u, 1);
    add_slot(&t_enq,     static_cast<uint64_t>(HY41_HC_MULT) * HY41_HIDDEN_SIZE * 2u, 1);
    add_slot(&t_epg,     static_cast<uint64_t>(HY41_HIDDEN_SIZE) * 2u, 1);
    add_slot(&t_ehs,     static_cast<uint64_t>(HY41_HC_MULT) * HY41_HIDDEN_SIZE * 2u, 0);

    uint64_t s_tot = 0u;
    for (auto &sl : slots) { s_tot = align_up_u64(s_tot, 256u); sl.off = s_tot; s_tot += sl.bytes; }
    std::vector<uint8_t> h_static(static_cast<size_t>(s_tot), 0u);
    uint32_t rng = 0x2468ACE1u;
    auto next_f = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.02f;
    };
    const uint16_t bf16_one   = host_f32_to_bf16(1.0f);
    const uint16_t bf16_scale = host_f32_to_bf16(0.01f);
    for (auto &sl : slots) {
        uint8_t *p = h_static.data() + sl.off;
        if (sl.kind == 0) {
            uint16_t *q = reinterpret_cast<uint16_t *>(p);
            const size_t n = sl.bytes / 2u;
            for (size_t i = 0u; i < n; ++i) q[i] = host_f32_to_bf16(next_f());
        } else if (sl.kind == 1) {
            uint16_t *q = reinterpret_cast<uint16_t *>(p);
            const size_t n = sl.bytes / 2u;
            for (size_t i = 0u; i < n; ++i) q[i] = bf16_one;
        } else if (sl.kind == 2) {
            for (uint64_t i = 0u; i < sl.bytes; ++i) p[i] = (i & 1u) ? 0x34u : 0xB4u;
        } else if (sl.kind == 5) {
            uint16_t *q = reinterpret_cast<uint16_t *>(p);
            const size_t n = sl.bytes / 2u;
            for (size_t i = 0u; i < n; ++i) q[i] = bf16_scale;
        } else if (sl.kind == 6) {
            float *q = reinterpret_cast<float *>(p);
            const size_t n = sl.bytes / 4u;
            for (size_t i = 0u; i < n; ++i) q[i] = next_f();
        } else if (sl.kind == 7) {
            float *q = reinterpret_cast<float *>(p);
            const size_t n = sl.bytes / 4u;
            for (size_t i = 0u; i < n; ++i) q[i] = 1.0f;
        } else if (sl.kind == 8) {
            float *q = reinterpret_cast<float *>(p);
            const size_t n = sl.bytes / 4u;
            for (size_t i = 0u; i < n; ++i) q[i] = 0.01f;
        }
    }

    if (hipMalloc(reinterpret_cast<void **>(&w->static_arena), static_cast<size_t>(s_tot)) != hipSuccess ||
        hipMemcpy(w->static_arena, h_static.data(), static_cast<size_t>(s_tot), hipMemcpyHostToDevice) != hipSuccess) {
        hy41_worker_destroy(w);
        return set_err(error, error_size, "synthetic static arena alloc failed");
    }
    w->static_arena_bytes = s_tot;
    for (auto &sl : slots) *sl.dst = w->static_arena + sl.off;

    const uint64_t gup_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_GATE_UP_PACKED_BYTES;
    const uint64_t gus_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_GATE_UP_SCALE_BYTES;
    const uint64_t dnp_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_DOWN_PACKED_BYTES;
    const uint64_t dns_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_DOWN_SCALE_BYTES;
    const uint64_t e_tot = gup_b + gus_b + dnp_b + dns_b;
    if (hipMalloc(reinterpret_cast<void **>(&w->experts_arena), static_cast<size_t>(e_tot)) != hipSuccess) {
        hy41_worker_destroy(w);
        return set_err(error, error_size, "synthetic experts arena alloc failed");
    }
    (void)hipMemset(w->experts_arena, 0x97, static_cast<size_t>(gup_b));
    std::vector<uint16_t> h_sc(static_cast<size_t>(gus_b / 2u), host_f32_to_bf16(0.005f));
    (void)hipMemcpy(w->experts_arena + gup_b, h_sc.data(), static_cast<size_t>(gus_b), hipMemcpyHostToDevice);
    (void)hipMemset(w->experts_arena + gup_b + gus_b, 0x79, static_cast<size_t>(dnp_b));
    (void)hipMemcpy(w->experts_arena + gup_b + gus_b + dnp_b, h_sc.data(), static_cast<size_t>(dns_b), hipMemcpyHostToDevice);
    w->experts_arena_bytes = e_tot;

    const uint32_t *t_gup = reinterpret_cast<const uint32_t *>(w->experts_arena);
    const uint16_t *t_gus = reinterpret_cast<const uint16_t *>(w->experts_arena + gup_b);
    const uint32_t *t_dnp = reinterpret_cast<const uint32_t *>(w->experts_arena + gup_b + gus_b);
    const uint16_t *t_dns = reinterpret_cast<const uint16_t *>(w->experts_arena + gup_b + gus_b + dnp_b);

    w->embed_tokens  = t_embed;
    w->hc_head_fn    = t_hfn;
    w->hc_head_scale = t_hsc;
    w->hc_head_base  = t_hba;
    w->final_norm    = t_fnorm;
    w->lm_head       = t_lm;

    for (uint32_t l = 0u; l < HY41_LAYER_COUNT; ++l) {
        hy41_layer_weights &lw = w->layers[l];
        lw.input_layernorm = lw.post_attention_layernorm = lw.post_proj_norm = t_norm_h;
        lw.hc_attn_fn = lw.hc_mlp_fn = t_hc_fn;
        lw.hc_attn_scale = lw.hc_mlp_scale = t_hc_sc;
        lw.hc_attn_base = lw.hc_mlp_base = t_hc_ba;
        lw.q_a_proj = t_qa; lw.q_a_layernorm = t_qan;
        lw.kv_a_proj_with_mqa = t_kva; lw.kv_a_layernorm = t_kvan;
        if (l == 0u) {
            lw.q_b_proj = { t_qb_bf16, nullptr, false };
            lw.linear_gate = { t_lg_bf16, nullptr, false };
            lw.o_proj = { t_op_bf16, nullptr, false };
            lw.kv_b_proj = t_kvb_dsa;
            lw.learnable_sink_param = t_sink_dsa;
        } else if (hy41_layer_is_dsa(l)) {
            lw.q_b_proj = { t_qb_dsa, t_qbs_dsa, true };
            lw.linear_gate = { t_lg_dsa, t_lgs_dsa, true };
            lw.o_proj = { t_op_dsa, t_ops_dsa, true };
            lw.kv_b_proj = t_kvb_dsa;
            lw.learnable_sink_param = t_sink_dsa;
        } else {
            lw.q_b_proj = { t_qb_swa, t_qbs_swa, true };
            lw.linear_gate = { t_lg_swa, t_lgs_swa, true };
            lw.o_proj = { t_op_swa, t_ops_swa, true };
            lw.kv_b_proj = t_kvb_swa;
            lw.learnable_sink_param = t_sink_swa;
        }
        if (hy41_layer_is_dsa(l)) {
            lw.idx_query_proj = t_iq; lw.idx_head_weight_proj = t_ihw;
            lw.idx_token_key_proj = t_itk; lw.idx_token_key_norm = t_itkn;
            lw.idx_key_val_proj = t_ikv; lw.idx_key_gate_proj = t_ikg;
            lw.idx_intra_group_ape = t_iape; lw.idx_key_norm = t_ikn;
        }
        if (hy41_layer_is_dense(l)) {
            lw.dense_gate_proj = t_dg; lw.dense_up_proj = t_du; lw.dense_down_proj = t_dd;
            lw.dense_post_fc2_norm = t_norm_h;
        } else {
            lw.moe_gate_weight = t_mg; lw.moe_gate_bias_f32 = t_mgb;
            lw.moe_routed_down = t_mrd; lw.moe_routed_up = t_mru;
            lw.moe_shared_gate = t_msg; lw.moe_shared_up = t_msu; lw.moe_shared_down = t_msd;
            lw.moe_combine_norm = t_norm_h;
            lw.moe_exp_gate_up_packed = t_gup; lw.moe_exp_gate_up_scale = t_gus;
            lw.moe_exp_down_packed = t_dnp; lw.moe_exp_down_scale = t_dns;
        }
        if (hy41_layer_engram_slot(l) >= 0) {
            lw.engram_lookup_gamma = t_elg; lw.engram_kv_proj_w = t_ekvw; lw.engram_kv_proj_b = t_ekvb;
            lw.engram_norm_key = t_enk; lw.engram_norm_query = t_enq;
            lw.engram_pre_gamma = t_epg; lw.engram_per_hc_scales = t_ehs;
        }
    }

    w->synthetic_engram_table_host = static_cast<uint16_t *>(malloc(kSyntheticEngRows * HY41_ENGRAM_HEAD_DIM * 2u));
    if (!w->synthetic_engram_table_host) { hy41_worker_destroy(w); return set_err(error, error_size, "OOM"); }
    for (size_t i = 0u; i < kSyntheticEngRows * HY41_ENGRAM_HEAD_DIM; ++i) {
        w->synthetic_engram_table_host[i] = host_f32_to_bf16(next_f());
    }

    if (!alloc_caches_and_scratch(w, error, error_size)) {
        hy41_worker_destroy(w);
        return false;
    }

    for (uint32_t sl = 0u; sl < w->kv_slots; ++sl) reset_slot_state(w, sl);
    *out = w;
    return true;
}

void hy41_worker_destroy(hy41_worker *w)
{
    if (!w) return;
    if (w->stream) (void)hipStreamSynchronize(w->stream);
    if (w->bf16_copy_stream) (void)hipStreamSynchronize(w->bf16_copy_stream);
    drain_bf16_ring_best_effort(w);
    if (w->bf16_ring) k3_io_uring_destroy(w->bf16_ring);
    for (uint32_t st = 0u; st < kBf16StageSlots; ++st) {
        if (w->bf16_stage_host[st]) (void)hipHostFree(w->bf16_stage_host[st]);
    }
    for (int h = 0; h < 2; ++h) {
        if (w->bf16_copy_ev[h])       (void)hipEventDestroy(w->bf16_copy_ev[h]);
        if (w->bf16_stage_done_ev[h]) (void)hipEventDestroy(w->bf16_stage_done_ev[h]);
    }
    if (w->bf16_copy_stream) (void)hipStreamDestroy(w->bf16_copy_stream);
    if (w->bf16_cache) ergo_expert_cache_destroy(w->bf16_cache);
    if (w->bf16_exp_pack_open) hy41_pack_close(&w->bf16_exp_pack);

    if (w->engram_ring) k3_io_uring_destroy(w->engram_ring);
    free(w->engram_io_buf);
    if (w->engram_pack_open) hy41_pack_close(&w->engram_pack);
    free(w->synthetic_engram_table_host);
    free(w->engram_hash_host);
    delete w->host_tmp_logits;

    auto hfree = [](void *p) { if (p) (void)hipHostFree(p); };
    auto dfree = [](void *p) { if (p) (void)hipFree(p); };

    hfree(w->bf16_topk_ids_host);
    hfree(w->bf16_sorted_pair_idx_h); hfree(w->bf16_inv_pair_pos_h);
    hfree(w->bf16_tile_ptr_h); hfree(w->bf16_tile_start_h); hfree(w->bf16_tile_len_h);
    hfree(w->tok_ids_host); hfree(w->pos_host); hfree(w->pos_xyz_host); hfree(w->idx_first_pos_xyz_host);
    hfree(w->dfly_draft_ids_host); hfree(w->dfly_confs_host);
    hfree(w->verify_argmax_id_host); hfree(w->verify_argmax_val_host);
    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        hfree(w->engram_rows_host[el]);
        hfree(w->engram_valid_host[el]);
        hfree(w->engram_tok_valid_host[el]);
    }

    for (uint32_t sl = 0u; sl < kMaxKvSlots; ++sl) {
        hy41_kv_slot_state &ks = w->slots[sl];
        for (uint32_t s = 0u; s < HY41_DSA_LAYER_COUNT; ++s) {
            dfree(ks.dsa_kv_cache[s]); dfree(ks.dsa_indexpool_cache[s]);
            dfree(ks.dsa_indexpool_carry[s]); dfree(ks.dsa_tk_ring[s]);
        }
        for (uint32_t s = 0u; s < HY41_SWA_LAYER_COUNT; ++s) dfree(ks.swa_kv_cache[s]);
        free(ks.swa_ring_pos);
        ks.swa_ring_pos = nullptr;
        dfree(ks.dfly_target_hidden); dfree(ks.dfly_target_topk);
    }

    dfree(w->inpL); dfree(w->cur); dfree(w->hc_post); dfree(w->engram_normed); dfree(w->engram_kv);
    dfree(w->qr); dfree(w->q_full); dfree(w->q_absorbed); dfree(w->kv_raw);
    dfree(w->attn_latent); dfree(w->attn_v); dfree(w->attn_gate); dfree(w->attn_o);
    dfree(w->idx_tk); dfree(w->idx_groups_f32); dfree(w->idx_first_pos);
    dfree(w->idx_iq); dfree(w->idx_hw); dfree(w->idx_topk);
    dfree(w->dense_g); dfree(w->dense_u); dfree(w->router_logits);
    dfree(w->topk_ids); dfree(w->topk_weights); dfree(w->routed_in); dfree(w->moe_inter);
    dfree(w->moe_grouped_scratch);
    dfree(w->routed_lat); dfree(w->routed_out); dfree(w->shared_g); dfree(w->shared_u); dfree(w->shared_out);
    dfree(w->final_h);
    for (uint32_t ds = 0u; ds < HY41_DSA_LAYER_COUNT; ++ds) dfree(w->rewind_carry_stage[ds]);
    dfree(w->logits_dev); dfree(w->argmax_id_dev); dfree(w->argmax_val_dev);

    dfree(w->dfly_hidden); dfree(w->dfly_fused); dfree(w->dfly_concat);
    dfree(w->dfly_mlp_g); dfree(w->dfly_mlp_u); dfree(w->dfly_base_logits);
    dfree(w->dfly_lc_g); dfree(w->dfly_lc_u); dfree(w->dfly_lc_low); dfree(w->dfly_lc_delta);
    dfree(w->dfly_draft_topk);
    dfree(w->verify_final_h); dfree(w->verify_topk); dfree(w->verify_logits_dev);

    dfree(w->bf16_sorted_in_bf16); dfree(w->bf16_sorted_out_f32);
    for (uint32_t ml = 0u; ml < HY41_MOE_LAYER_COUNT; ++ml) {
        dfree(w->bf16_cache_slab[ml]);
        dfree(w->int8_expert_slab[ml]);
    }
    dfree(w->dfly_sinks_f32); dfree(w->dfly_arena);
    dfree(w->experts_arena); dfree(w->static_arena);
    if (w->stream) (void)hipStreamDestroy(w->stream);
    free(w);
}

bool hy41_worker_select_slot(hy41_worker *w, uint32_t slot)
{
    if (!w || slot >= w->kv_slots) return false;
    w->active_slot = slot;
    return true;
}

bool hy41_worker_promote_slot(hy41_worker *w, uint32_t source, char *error, size_t error_size)
{
    if (!w || w->active_slot != 0u || source == 0u || source >= w->kv_slots) {
        return set_err(error, error_size, "invalid secondary slot promotion");
    }
    hy41_kv_slot_state &src = w->slots[source];
    hy41_kv_slot_state &dst = w->slots[0];
    const uint32_t n = src.seq_pos;
    if (!n || n > dst.capacity) return set_err(error, error_size, "invalid promotion length %u", n);

    /* Only the two sequence-sized buffers are tied to the physical slot.
     * Move ownership of all fixed-size state (including SWA and DFly) together. */
    const size_t kv_bytes = static_cast<size_t>(n) * HY41_KV_CACHE_DIM * sizeof(uint16_t);
    const size_t idx_bytes = static_cast<size_t>(n / HY41_INDEX_COMPRESS_RATIO) * HY41_INDEX_HEAD_DIM * sizeof(uint16_t);
    bool ok = true;
    for (uint32_t i = 0u; ok && i < HY41_DSA_LAYER_COUNT; ++i) {
        ok = hipMemcpyAsync(dst.dsa_kv_cache[i], src.dsa_kv_cache[i], kv_bytes,
                            hipMemcpyDeviceToDevice, w->stream) == hipSuccess &&
             (!idx_bytes || hipMemcpyAsync(dst.dsa_indexpool_cache[i], src.dsa_indexpool_cache[i], idx_bytes,
                                           hipMemcpyDeviceToDevice, w->stream) == hipSuccess);
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess || !ok) {
        reset_slot_state(w, 0u);
        return set_err(error, error_size, "GPU KV promotion failed");
    }
    std::swap(src, dst);
    std::swap(src.capacity, dst.capacity);
    std::swap(src.dsa_kv_cache, dst.dsa_kv_cache);
    std::swap(src.dsa_indexpool_cache, dst.dsa_indexpool_cache);
    reset_slot_state(w, source);
    return true;
}

void hy41_worker_reset(hy41_worker *w)
{
    if (!w) return;
    reset_slot_state(w, w->active_slot);
}

bool hy41_worker_rewind(hy41_worker    *w,
                        uint32_t        new_seq_pos,
                        const uint32_t  prev_engram_tokens_opt[2],
                        char           *error,
                        size_t          error_size)
{
    if (!w) return set_err(error, error_size, "invalid worker for rewind");
    hy41_kv_slot_state &ks = w->slots[w->active_slot];
    if (new_seq_pos == ks.seq_pos) return true;
    if (new_seq_pos > ks.seq_pos) {
        return set_err(error, error_size, "cannot rewind forward (%u > %u)", new_seq_pos, ks.seq_pos);
    }
    if (new_seq_pos == 0u) {
        reset_slot_state(w, w->active_slot);
        return true;
    }
    if (ks.mrope_delta != 0) {
        return set_err(error, error_size, "cannot rewind multimodal MRoPE slot");
    }
    if (w->engram_enabled && !prev_engram_tokens_opt) {
        return set_err(error, error_size, "rewind requires prev_engram_tokens when Engram is enabled");
    }
    /* Verify every unaligned DSA token-key row in [carry_base .. new_seq_pos-1] is intact in dsa_tk_ring. */
    const uint32_t carry_base = new_seq_pos & ~3u;
    for (uint32_t p = carry_base; p < new_seq_pos; ++p) {
        if (ks.tk_ring_pos[p & 15u] != p) {
            return set_err(error, error_size, "cannot rewind to %u: DSA token-key row at pos %u overwritten",
                           new_seq_pos, p);
        }
    }
    /* Verify every SWA KV row in [swa_min .. new_seq_pos-1] needed for the next token is physically intact. */
    const uint32_t swa_min = (new_seq_pos >= HY41_SWA_WINDOW - 1u) ? (new_seq_pos - (HY41_SWA_WINDOW - 1u)) : 0u;
    if (ks.swa_ring_pos) {
        for (uint32_t p = swa_min; p < new_seq_pos; ++p) {
            if (ks.swa_ring_pos[p % w->swa_ring_cap] != p) {
                return set_err(error, error_size, "cannot rewind to %u: SWA KV row at pos %u overwritten (cap=%u)",
                               new_seq_pos, p, w->swa_ring_cap);
            }
        }
    }

    if (!restore_indexpool_carries_atomic(w, ks, new_seq_pos, error, error_size)) {
        return false;
    }
    ks.seq_pos = new_seq_pos;
    if (prev_engram_tokens_opt) {
        ks.engram_prev[0] = (new_seq_pos >= 2u) ? prev_engram_tokens_opt[0] : w->engram_meta.pad_id;
        ks.engram_prev[1] = prev_engram_tokens_opt[1];
    }
    ks.dfly_state_valid   = false;
    ks.dfly_state_seq_pos = 0u;
    return true;
}

void hy41_worker_get_info(const hy41_worker *w, hy41_worker_info *info)
{
    if (!w || !info) return;
    const hy41_kv_slot_state &ks = w->slots[w->active_slot];
    memset(info, 0, sizeof *info);
    info->variant                = w->variant;
    info->engram_enabled         = w->engram_enabled;
    info->engram_q8_0            = w->engram_q8_0;
    info->engram_using_direct_io = (w->engram_ring != nullptr && w->engram_pack.direct_fd >= 0);
    info->dfly_enabled           = w->dfly_enabled;
    info->fast_prefill_attn      = w->fast_prefill_attn;
    info->max_context            = w->max_context;
    info->chunk_size             = w->chunk_size;
    info->kv_slots               = w->kv_slots;
    info->active_slot            = w->active_slot;
    info->seq_pos                = ks.seq_pos;
    info->mrope_delta            = ks.mrope_delta;
    info->static_gpu_bytes       = w->static_arena_bytes;
    info->experts_gpu_bytes      = w->experts_arena_bytes;
    info->dfly_gpu_bytes         = w->dfly_arena_bytes;
    info->kv_gpu_bytes                 = w->kv_gpu_bytes;
    info->scratch_gpu_bytes            = w->scratch_gpu_bytes;
    info->expert_cache_slots_per_layer = w->bf16_slots_per_layer;
    info->expert_cache_hits            = w->bf16_expert_hits;
    info->expert_cache_misses          = w->bf16_expert_misses;
    info->expert_io_ms                 = w->bf16_expert_io_ms;
    info->expert_prefill_hits          = w->bf16_prefill_hits;
    info->expert_prefill_misses        = w->bf16_prefill_misses;
    info->expert_prefill_io_ms         = w->bf16_prefill_io_ms;
    info->expert_decode_hits           = w->bf16_decode_hits;
    info->expert_decode_misses         = w->bf16_decode_misses;
    info->expert_decode_io_ms          = w->bf16_decode_io_ms;
    info->expert_admitted_copies       = w->bf16_admitted_copies;
    info->expert_stage_wait_ms         = w->bf16_stage_wait_ms;
}

bool hy41_worker_forward_multimodal(hy41_worker        *w,
                                    const uint32_t     *tokens,
                                    uint32_t            token_count,
                                    const float        *vis_embeds_host_opt,
                                    uint32_t            vis_embed_count,
                                    const int32_t      *pos_xyz_host_opt,
                                    bool                set_mrope_delta,
                                    int32_t             mrope_delta_after,
                                    float              *out_logits_last_opt,
                                    uint32_t           *out_argmax_id_opt,
                                    float              *out_argmax_val_opt,
                                    hy41_forward_stats *stats_opt,
                                    char               *error,
                                    size_t              error_size)
{
    if (!w || !tokens || token_count == 0u) return set_err(error, error_size, "invalid forward args");
    const hy41_kv_slot_state &active = w->slots[w->active_slot];
    if (token_count > active.capacity - active.seq_pos) {
        return set_err(error, error_size, "context overflow (%u + %u > max_context %u)",
                       active.seq_pos, token_count, active.capacity);
    }
    const double t_start = now_ms();
    double io_ms = 0.0;
    uint64_t engram_rows = 0u;
    const bool want_logits = (out_logits_last_opt != nullptr || out_argmax_id_opt != nullptr || out_argmax_val_opt != nullptr);
    uint32_t vis_cursor = 0u;
    /* Credit the whole input to one phase, including short final chunks.
     * A single token continuing an existing slot is ordinary decode. */
    const bool is_prefill = token_count > 1u || w->slots[w->active_slot].seq_pos == 0u;

    uint32_t done = 0u;
    while (done < token_count) {
        const uint32_t T = (token_count - done > w->chunk_size) ? w->chunk_size : (token_count - done);
        const bool is_last = (done + T == token_count);
        const int32_t *chunk_xyz = pos_xyz_host_opt ? (pos_xyz_host_opt + static_cast<size_t>(done) * 3u) : nullptr;
        if (!forward_chunk(w, tokens + done, vis_embeds_host_opt, vis_embed_count,
                           vis_embeds_host_opt ? &vis_cursor : nullptr,
                           chunk_xyz, T, want_logits && is_last, false, is_prefill,
                           &io_ms, &engram_rows, error, error_size)) {
            return false;
        }
        if (!is_last && hipStreamSynchronize(w->stream) != hipSuccess) {
            return set_err(error, error_size, "stream sync between chunks failed");
        }
        done += T;
    }

    if (vis_embeds_host_opt && vis_cursor != vis_embed_count) {
        return set_err(error, error_size, "multimodal visual embedding count mismatch (consumed %u, provided %u)",
                       vis_cursor, vis_embed_count);
    }
    if (set_mrope_delta) {
        w->slots[w->active_slot].mrope_delta = mrope_delta_after;
    }

    if (out_logits_last_opt) {
        if (hipMemcpyAsync(out_logits_last_opt, w->logits_dev, static_cast<size_t>(w->vocab_size) * sizeof(float),
                           hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            return set_err(error, error_size, "copy logits to host failed");
        }
    }
    uint32_t am_id = 0u;
    float am_val = 0.0f;
    if (out_argmax_id_opt || out_argmax_val_opt) {
        if (hipMemcpyAsync(&am_id,  w->argmax_id_dev,  sizeof am_id,  hipMemcpyDeviceToHost, w->stream) != hipSuccess ||
            hipMemcpyAsync(&am_val, w->argmax_val_dev, sizeof am_val, hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            return set_err(error, error_size, "copy argmax to host failed");
        }
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        return set_err(error, error_size, "final stream sync failed");
    }
    if (out_argmax_id_opt)  *out_argmax_id_opt  = am_id;
    if (out_argmax_val_opt) *out_argmax_val_opt = am_val;

    if (stats_opt) {
        stats_opt->tokens_processed = token_count;
        stats_opt->total_ms         = now_ms() - t_start;
        stats_opt->engram_io_ms     = io_ms;
        stats_opt->engram_rows_read = engram_rows;
    }
    return true;
}

bool hy41_worker_forward(hy41_worker        *w,
                         const uint32_t     *tokens,
                         uint32_t            token_count,
                         float              *out_logits_last_opt,
                         uint32_t           *out_argmax_id_opt,
                         float              *out_argmax_val_opt,
                         hy41_forward_stats *stats_opt,
                         char               *error,
                         size_t              error_size)
{
    return hy41_worker_forward_multimodal(w, tokens, token_count, nullptr, 0u, nullptr, false, 0,
                                          out_logits_last_opt, out_argmax_id_opt, out_argmax_val_opt,
                                          stats_opt, error, error_size);
}

bool hy41_worker_spec_decode_step(hy41_worker            *w,
                                  uint32_t                bonus_token,
                                  const hy41_spec_params *params,
                                  hy41_spec_step_result  *res,
                                  char                   *error,
                                  size_t                  error_size)
{
    if (!w || !res) return set_err(error, error_size, "invalid spec_decode_step args");
    memset(res, 0, sizeof *res);

    hy41_spec_params dp;
    if (params) dp = *params;
    else        hy41_spec_params_init(&dp);

    const bool greedy = (dp.temperature <= 0.0f);
    if (!greedy && !dp.rng_state) {
        return set_err(error, error_size, "spec_decode_step: temperature > 0 requires rng_state");
    }

    hy41_kv_slot_state &ks = w->slots[w->active_slot];
    const uint32_t anchor  = ks.seq_pos;

    /* Fallback to plain 1-token forward when DFly is unavailable, unseeded, chunk=1, or near max_context. */
    if (!w->dfly_enabled || !ks.dfly_state_valid || ks.dfly_state_seq_pos != anchor ||
        anchor == 0u || anchor + 2u > ks.capacity || w->chunk_size <= 1u) {
        uint32_t next_id = 0u;
        hy41_forward_stats st;
        memset(&st, 0, sizeof st);
        float *lg_ptr = nullptr;
        if (!greedy) {
            if (!w->host_tmp_logits) w->host_tmp_logits = new std::vector<float>();
            if (w->host_tmp_logits->size() < w->vocab_size) w->host_tmp_logits->resize(w->vocab_size);
            lg_ptr = w->host_tmp_logits->data();
        }
        if (!hy41_worker_forward(w, &bonus_token, 1u, lg_ptr, greedy ? &next_id : nullptr, nullptr, &st, error, error_size)) {
            return false;
        }
        if (!greedy) {
            nc5f_sparse_dist p;
            memset(&p, 0, sizeof p);
            if (!nc5f_sparse_dist_from_dense(lg_ptr, w->vocab_size, dp.temperature, dp.top_k, dp.top_p, &p)) {
                return set_err(error, error_size, "fallback sparse_dist failed");
            }
            next_id = nc5f_sparse_dist_sample(&p, dp.rng_state, nullptr);
            nc5f_sparse_dist_free(&p);
        }
        res->out_tokens[0]    = next_id;
        res->emitted_count    = 1u;
        res->drafted_count    = 0u;
        res->accepted_count   = 0u;
        res->draft_ms         = 0.0;
        res->verify_ms        = st.total_ms;
        res->engram_io_ms     = st.engram_io_ms;
        res->engram_rows_read = st.engram_rows_read;
        return true;
    }

    uint32_t W = (dp.max_draft > 0u) ? dp.max_draft : kDefaultDflyMaxDraft;
    if (W > HY41_DFLY_LC_NUM_SLOTS)       W = HY41_DFLY_LC_NUM_SLOTS;
    if (W > w->chunk_size - 1u)           W = w->chunk_size - 1u;
    if (anchor + 1u + W > ks.capacity) W = ks.capacity - anchor - 1u;

    /* 1. Propose W draft tokens with DFly2.1! */
    uint32_t drafts[HY41_DFLY_LC_NUM_SLOTS] = {};
    uint32_t K = 0u;
    nc5f_sparse_dist q_dists[HY41_DFLY_LC_NUM_SLOTS];
    memset(q_dists, 0, sizeof q_dists);

    const double t_draft0 = now_ms();
    if (!dfly_propose(w, bonus_token, W, greedy, &dp, drafts, &K, greedy ? nullptr : q_dists, error, error_size)) {
        for (uint32_t j = 0u; j < W; ++j) nc5f_sparse_dist_free(&q_dists[j]);
        return false;
    }
    res->draft_ms = now_ms() - t_draft0;

    /* 2. Target verify forward over verify_ids = [bonus_token, draft_0 .. draft_{K-1}] (V_T = 1 + K <= 8). */
    const uint32_t V_T = 1u + K;
    uint32_t verify_ids[HY41_DFLY_BLOCK_SIZE];
    verify_ids[0] = bonus_token;
    for (uint32_t j = 0u; j < K; ++j) verify_ids[1u + j] = drafts[j];

    const uint32_t prev_engram_before[2] = { ks.engram_prev[0], ks.engram_prev[1] };
    double io_ms = 0.0;
    uint64_t engram_rows = 0u;
    const double t_ver0 = now_ms();

    if (!forward_chunk(w, verify_ids, nullptr, 0u, nullptr, nullptr, V_T, false, true, false,
                       &io_ms, &engram_rows, error, error_size)) {
        for (uint32_t j = 0u; j < W; ++j) nc5f_sparse_dist_free(&q_dists[j]);
        return false;
    }

    if (!greedy) {
        if (!w->host_tmp_logits) w->host_tmp_logits = new std::vector<float>();
        const size_t need = static_cast<size_t>(V_T) * w->vocab_size;
        if (w->host_tmp_logits->size() < need) w->host_tmp_logits->resize(need);
        if (hipMemcpyAsync(w->host_tmp_logits->data(), w->verify_logits_dev, need * sizeof(float),
                           hipMemcpyDeviceToHost, w->stream) != hipSuccess) {
            for (uint32_t j = 0u; j < W; ++j) nc5f_sparse_dist_free(&q_dists[j]);
            return set_err(error, error_size, "copy verify logits to host failed");
        }
    }
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        for (uint32_t j = 0u; j < W; ++j) nc5f_sparse_dist_free(&q_dists[j]);
        return set_err(error, error_size, "verify stream sync failed");
    }

    /* 3. Exact lossless acceptance (greedy argmax match OR Leviathan rejection sampling).
     *    Stop before committing EOS/EOT (HY41_TOKEN_END / HY41_TOKEN_EOT, shared with the
     *    stream parser via hy41_token_is_stop) into KV so multi-turn KV prefix reuse never
     *    gets polluted by post-stop speculative tokens. */
    uint32_t accepted = 0u;
    uint32_t next_bonus = 0u;
    if (greedy) {
        while (accepted < K && w->verify_argmax_id_host[accepted] == drafts[accepted]) {
            if (hy41_token_is_stop(drafts[accepted])) break;
            ++accepted;
        }
        next_bonus = w->verify_argmax_id_host[accepted];
    } else {
        bool all_acc = true;
        for (uint32_t j = 0u; j < K; ++j) {
            nc5f_sparse_dist p_j;
            memset(&p_j, 0, sizeof p_j);
            const float *row_lg = w->host_tmp_logits->data() + static_cast<size_t>(j) * w->vocab_size;
            if (!nc5f_sparse_dist_from_dense(row_lg, w->vocab_size, dp.temperature, dp.top_k, dp.top_p, &p_j)) {
                for (uint32_t u = 0u; u < W; ++u) nc5f_sparse_dist_free(&q_dists[u]);
                return set_err(error, error_size, "verify sparse_dist failed at row %u", j);
            }
            uint32_t tok = 0u;
            const bool acc = nc5f_spec_accept_or_resample(&p_j, &q_dists[j], drafts[j], dp.rng_state, &tok);
            nc5f_sparse_dist_free(&p_j);
            if (acc) {
                if (hy41_token_is_stop(drafts[j])) {
                    next_bonus = drafts[j];
                    all_acc = false;
                    break;
                }
                accepted = j + 1u;
            } else {
                next_bonus = tok;
                all_acc = false;
                break;
            }
        }
        if (all_acc) {
            nc5f_sparse_dist p_last;
            memset(&p_last, 0, sizeof p_last);
            const float *row_lg = w->host_tmp_logits->data() + static_cast<size_t>(K) * w->vocab_size;
            if (!nc5f_sparse_dist_from_dense(row_lg, w->vocab_size, dp.temperature, dp.top_k, dp.top_p, &p_last)) {
                for (uint32_t u = 0u; u < W; ++u) nc5f_sparse_dist_free(&q_dists[u]);
                return set_err(error, error_size, "verify bonus sparse_dist failed");
            }
            next_bonus = nc5f_sparse_dist_sample(&p_last, dp.rng_state, nullptr);
            nc5f_sparse_dist_free(&p_last);
        }
    }
    for (uint32_t j = 0u; j < W; ++j) nc5f_sparse_dist_free(&q_dists[j]);

    /* 4. Exact rewind of seq_pos, IndexPool carry (12 DSA layers), Engram prev, and DFly state! */
    const uint32_t new_seq_pos = anchor + 1u + accepted;
    ks.seq_pos = new_seq_pos;
    if (accepted >= 1u) {
        ks.engram_prev[0] = verify_ids[accepted - 1u];
        ks.engram_prev[1] = verify_ids[accepted];
    } else {
        ks.engram_prev[0] = prev_engram_before[1];
        ks.engram_prev[1] = verify_ids[0];
    }

    hipStream_t s = w->stream;
    if (accepted < K) {
        if (!restore_indexpool_carries_atomic(w, ks, new_seq_pos, error, error_size)) {
            return false;
        }
    }
    if (hipMemcpyAsync(ks.dfly_target_hidden,
                       w->verify_final_h + static_cast<size_t>(accepted) * HY41_HIDDEN_SIZE,
                       HY41_HIDDEN_SIZE * sizeof(float), hipMemcpyDeviceToDevice, s) != hipSuccess) {
        return set_err(error, error_size, "dfly target_hidden rewind copy failed");
    }
    for (uint32_t dl = 0u; dl < HY41_DFLY_LAYER_COUNT; ++dl) {
        if (hipMemcpyAsync(ks.dfly_target_topk + static_cast<size_t>(dl) * HY41_INDEX_TOP_K,
                           w->verify_topk + (static_cast<size_t>(dl) * HY41_DFLY_BLOCK_SIZE + accepted) * HY41_INDEX_TOP_K,
                           HY41_INDEX_TOP_K * sizeof(int32_t), hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return set_err(error, error_size, "dfly target_topk rewind copy failed");
        }
    }
    ks.dfly_state_valid   = true;
    ks.dfly_state_seq_pos = new_seq_pos;

    res->verify_ms        = now_ms() - t_ver0;
    res->engram_io_ms     = io_ms;
    res->engram_rows_read = engram_rows;
    res->drafted_count    = K;
    res->accepted_count   = accepted;
    for (uint32_t j = 0u; j < accepted; ++j) res->out_tokens[j] = drafts[j];
    res->out_tokens[accepted] = next_bonus;
    res->emitted_count        = 1u + accepted;
    return true;
}

} /* extern "C" */

/* ---------------- Tiered RAM & Delta-Append NVMe KV Slot Parking ---------------- */

struct hy41_kv_snapshot {
    hy41_variant variant;
    uint32_t     seq_pos;
    uint32_t     swa_count;
    bool         dfly_valid;
    uint32_t     dfly_state_seq_pos;
    int32_t      mrope_delta;
    uint32_t     engram_prev[2];
    uint32_t     tk_ring_pos[16];
    int32_t      mrope_ring[16][3];
    uint64_t     payload_bytes;
    uint8_t     *payload;
    /* Offsets into payload */
    size_t       off_dsa_kv;
    size_t       off_dsa_idx;
    size_t       off_carry;
    size_t       off_tk_ring;
    size_t       off_swa;
    size_t       off_dfly_hidden;
    size_t       off_dfly_topk;
};

namespace {

constexpr size_t kKvDiskChunkBytes = 16u * 1024u * 1024u;
constexpr uint32_t kKvDiskVersion  = 1u;

struct kv_disk_frame_hdr {
    char     magic[8];       /* "H41KVFR1" */
    uint32_t pos0;
    uint32_t pos1;
    uint32_t grp0;
    uint32_t grp1;
    uint64_t payload_bytes;
    uint64_t payload_crc64;
    uint64_t hdr_crc64;
};

struct kv_disk_meta_hdr {
    char     magic[8];       /* "H41KVM01" */
    uint32_t version;
    uint32_t variant;
    uint32_t seq_pos;
    uint32_t swa_count;
    uint32_t frame_count;
    uint32_t dfly_valid;
    uint32_t dfly_state_seq_pos;
    int32_t  mrope_delta;
    uint32_t engram_prev[2];
    uint32_t tk_ring_pos[16];
    int32_t  mrope_ring[16][3];
    uint64_t kv_file_bytes;
    uint64_t kv_frames_crc64;
    uint64_t tail_bytes;
    uint64_t tail_crc64;
    uint64_t hdr_crc64;
};

static uint64_t kv_tail_payload_bytes(uint32_t swa_count, bool dfly_valid)
{
    const uint64_t carry   = static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * 4u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const uint64_t tk_ring = static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * 16u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const uint64_t swa     = static_cast<uint64_t>(HY41_SWA_LAYER_COUNT) * swa_count * HY41_KV_CACHE_DIM * 2u;
    const uint64_t dfly    = dfly_valid
        ? (static_cast<uint64_t>(HY41_HIDDEN_SIZE) * sizeof(float) +
           static_cast<uint64_t>(HY41_DFLY_LAYER_COUNT) * HY41_INDEX_TOP_K * sizeof(int32_t))
        : 0u;
    return carry + tk_ring + swa + dfly;
}

static uint64_t kv_frame_payload_bytes(uint32_t pos0, uint32_t pos1)
{
    const uint64_t n_tok = static_cast<uint64_t>(pos1 - pos0);
    const uint64_t n_grp = static_cast<uint64_t>((pos1 >> 2u) - (pos0 >> 2u));
    return static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * n_tok * HY41_KV_CACHE_DIM * 2u +
           static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * n_grp * HY41_INDEX_HEAD_DIM * 2u;
}

static bool validate_live_swa_window(const hy41_worker *w, const hy41_kv_slot_state &ks, uint32_t swa_count,
                                     char *error, size_t error_size)
{
    if (swa_count == 0u) return true;
    const uint32_t swa_start = ks.seq_pos - swa_count;
    if (!ks.swa_ring_pos) return set_err(error, error_size, "missing SWA ring position table");
    for (uint32_t p = swa_start; p < ks.seq_pos; ++p) {
        if (ks.swa_ring_pos[p % w->swa_ring_cap] != p) {
            return set_err(error, error_size, "SWA ring missing live position %u (seq_pos=%u)", p, ks.seq_pos);
        }
    }
    return true;
}

static bool copy_swa_gpu_to_host(const hy41_worker *w, const hy41_kv_slot_state &ks, uint32_t swa_count,
                                 uint8_t *dst_host, hipStream_t s)
{
    if (swa_count == 0u) return true;
    const uint32_t swa_start = ks.seq_pos - swa_count;
    const uint32_t r0        = swa_start % w->swa_ring_cap;
    const uint32_t first_n   = std::min(swa_count, w->swa_ring_cap - r0);
    const uint32_t second_n  = swa_count - first_n;
    const size_t   row_bytes = static_cast<size_t>(HY41_KV_CACHE_DIM) * 2u;
    const size_t   lyr_bytes = static_cast<size_t>(swa_count) * row_bytes;
    for (uint32_t l = 0u; l < HY41_SWA_LAYER_COUNT; ++l) {
        uint8_t *out_l = dst_host + static_cast<size_t>(l) * lyr_bytes;
        const uint8_t *src_l = reinterpret_cast<const uint8_t *>(ks.swa_kv_cache[l]);
        if (hipMemcpyAsync(out_l, src_l + static_cast<size_t>(r0) * row_bytes,
                           static_cast<size_t>(first_n) * row_bytes, hipMemcpyDeviceToHost, s) != hipSuccess) {
            return false;
        }
        if (second_n > 0u) {
            if (hipMemcpyAsync(out_l + static_cast<size_t>(first_n) * row_bytes, src_l,
                               static_cast<size_t>(second_n) * row_bytes, hipMemcpyDeviceToHost, s) != hipSuccess) {
                return false;
            }
        }
    }
    return true;
}

static bool copy_swa_host_to_gpu(hy41_worker *w, hy41_kv_slot_state &ks, uint32_t seq_pos, uint32_t swa_count,
                                 const uint8_t *src_host, hipStream_t s)
{
    for (uint32_t i = 0u; i < w->swa_ring_cap; ++i) ks.swa_ring_pos[i] = UINT32_MAX;
    if (swa_count == 0u) return true;
    const uint32_t swa_start = seq_pos - swa_count;
    const uint32_t r0        = swa_start % w->swa_ring_cap;
    const uint32_t first_n   = std::min(swa_count, w->swa_ring_cap - r0);
    const uint32_t second_n  = swa_count - first_n;
    const size_t   row_bytes = static_cast<size_t>(HY41_KV_CACHE_DIM) * 2u;
    const size_t   lyr_bytes = static_cast<size_t>(swa_count) * row_bytes;
    for (uint32_t l = 0u; l < HY41_SWA_LAYER_COUNT; ++l) {
        const uint8_t *in_l = src_host + static_cast<size_t>(l) * lyr_bytes;
        uint8_t *dst_l = reinterpret_cast<uint8_t *>(ks.swa_kv_cache[l]);
        if (hipMemcpyAsync(dst_l + static_cast<size_t>(r0) * row_bytes, in_l,
                           static_cast<size_t>(first_n) * row_bytes, hipMemcpyHostToDevice, s) != hipSuccess) {
            return false;
        }
        if (second_n > 0u) {
            if (hipMemcpyAsync(dst_l, in_l + static_cast<size_t>(first_n) * row_bytes,
                               static_cast<size_t>(second_n) * row_bytes, hipMemcpyHostToDevice, s) != hipSuccess) {
                return false;
            }
        }
    }
    for (uint32_t p = swa_start; p < seq_pos; ++p) {
        ks.swa_ring_pos[p % w->swa_ring_cap] = p;
    }
    return true;
}

static bool write_meta_file_atomic(const std::string      &meta_path,
                                   const kv_disk_meta_hdr &hdr_in,
                                   const uint8_t          *tail_buf,
                                   size_t                  tail_bytes,
                                   uint64_t               *out_meta_file_bytes,
                                   char                   *error,
                                   size_t                  error_size)
{
    kv_disk_meta_hdr hdr = hdr_in;
    hdr.tail_bytes = static_cast<uint64_t>(tail_bytes);
    hdr.tail_crc64 = kv_crc64_ecma(0u, tail_buf, tail_bytes);
    hdr.hdr_crc64  = 0u;
    hdr.hdr_crc64  = kv_crc64_ecma(0u, &hdr, offsetof(kv_disk_meta_hdr, hdr_crc64));

    const std::string tmp_path = meta_path + ".tmp";
    const int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return set_err(error, error_size, "open(%s): %s", tmp_path.c_str(), strerror(errno));

    const bool ok = pwrite_exact(fd, &hdr, sizeof hdr, 0u) &&
                    (tail_bytes == 0u || pwrite_exact(fd, tail_buf, tail_bytes, sizeof hdr));
    const uint64_t total = sizeof hdr + static_cast<uint64_t>(tail_bytes);
    (void)posix_fadvise(fd, 0, static_cast<off_t>(total), POSIX_FADV_DONTNEED);
    const int close_rc = close(fd);
    if (!ok || close_rc != 0) {
        (void)unlink(tmp_path.c_str());
        return set_err(error, error_size, "write(%s) failed: %s", tmp_path.c_str(), strerror(errno));
    }
    if (rename(tmp_path.c_str(), meta_path.c_str()) != 0) {
        (void)unlink(tmp_path.c_str());
        return set_err(error, error_size, "rename(%s -> %s): %s", tmp_path.c_str(), meta_path.c_str(), strerror(errno));
    }
    if (out_meta_file_bytes) *out_meta_file_bytes = total;
    return true;
}

static bool disk_backing_matches(const std::string &kv_path, const hy41_kv_disk_state &disk)
{
    if (disk.synced_pos == 0u || disk.frame_count == 0u || disk.kv_file_bytes == 0u) return false;
    struct stat st;
    return stat(kv_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
           static_cast<uint64_t>(st.st_size) == disk.kv_file_bytes;
}

static bool disk_meta_exists(const std::string &meta_path)
{
    struct stat st;
    return stat(meta_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= static_cast<off_t>(sizeof(kv_disk_meta_hdr));
}

} /* namespace */

extern "C" {

void hy41_kv_snapshot_free(hy41_kv_snapshot *snap)
{
    if (!snap) return;
    free(snap->payload);
    free(snap);
}

uint64_t hy41_kv_snapshot_bytes(const hy41_kv_snapshot *snap)
{
    return snap ? snap->payload_bytes : 0u;
}

bool hy41_worker_export_slot_ram(hy41_worker       *w,
                                 hy41_kv_snapshot **out_snap,
                                 char              *error,
                                 size_t             error_size)
{
    if (!w || !out_snap) return set_err(error, error_size, "invalid args to export_slot_ram");
    *out_snap = nullptr;
    const hy41_kv_slot_state &ks = w->slots[w->active_slot];
    if (ks.seq_pos == 0u) return set_err(error, error_size, "cannot export empty KV slot");
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        return set_err(error, error_size, "stream sync failed before KV export");
    }

    const uint32_t seq_pos   = ks.seq_pos;
    const uint32_t n_groups  = seq_pos >> 2u;
    const uint32_t swa_count = std::min(seq_pos, HY41_SWA_WINDOW);
    if (!validate_live_swa_window(w, ks, swa_count, error, error_size)) return false;

    const bool has_dfly = (w->dfly_enabled && ks.dfly_state_valid && ks.dfly_target_hidden && ks.dfly_target_topk);
    const uint64_t dsa_kv_bytes  = static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * seq_pos * HY41_KV_CACHE_DIM * 2u;
    const uint64_t dsa_idx_bytes = static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * n_groups * HY41_INDEX_HEAD_DIM * 2u;
    const uint64_t carry_bytes   = static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * 4u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const uint64_t tk_bytes      = static_cast<uint64_t>(HY41_DSA_LAYER_COUNT) * 16u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const uint64_t swa_bytes     = static_cast<uint64_t>(HY41_SWA_LAYER_COUNT) * swa_count * HY41_KV_CACHE_DIM * 2u;
    const uint64_t dfly_h_bytes  = has_dfly ? static_cast<uint64_t>(HY41_HIDDEN_SIZE) * sizeof(float) : 0u;
    const uint64_t dfly_t_bytes  = has_dfly ? static_cast<uint64_t>(HY41_DFLY_LAYER_COUNT) * HY41_INDEX_TOP_K * sizeof(int32_t) : 0u;
    const uint64_t total_bytes   = dsa_kv_bytes + dsa_idx_bytes + carry_bytes + tk_bytes + swa_bytes + dfly_h_bytes + dfly_t_bytes;

    hy41_kv_snapshot *snap = static_cast<hy41_kv_snapshot *>(calloc(1u, sizeof *snap));
    if (!snap) return set_err(error, error_size, "OOM allocating KV snapshot header");
    snap->payload = static_cast<uint8_t *>(malloc(static_cast<size_t>(total_bytes)));
    if (!snap->payload) {
        free(snap);
        return set_err(error, error_size, "OOM allocating %" PRIu64 " B RAM KV snapshot", total_bytes);
    }

    snap->variant            = w->variant;
    snap->seq_pos            = seq_pos;
    snap->swa_count          = swa_count;
    snap->dfly_valid         = has_dfly;
    snap->dfly_state_seq_pos = has_dfly ? ks.dfly_state_seq_pos : 0u;
    snap->mrope_delta        = ks.mrope_delta;
    snap->engram_prev[0]     = ks.engram_prev[0];
    snap->engram_prev[1]     = ks.engram_prev[1];
    memcpy(snap->tk_ring_pos, ks.tk_ring_pos, sizeof snap->tk_ring_pos);
    memcpy(snap->mrope_ring, ks.mrope_ring, sizeof snap->mrope_ring);
    snap->payload_bytes      = total_bytes;

    size_t off = 0u;
    snap->off_dsa_kv      = off; off += static_cast<size_t>(dsa_kv_bytes);
    snap->off_dsa_idx     = off; off += static_cast<size_t>(dsa_idx_bytes);
    snap->off_carry       = off; off += static_cast<size_t>(carry_bytes);
    snap->off_tk_ring     = off; off += static_cast<size_t>(tk_bytes);
    snap->off_swa         = off; off += static_cast<size_t>(swa_bytes);
    snap->off_dfly_hidden = off; off += static_cast<size_t>(dfly_h_bytes);
    snap->off_dfly_topk   = off;

    hipStream_t s = w->stream;
    const size_t dsa_kv_l  = static_cast<size_t>(seq_pos) * HY41_KV_CACHE_DIM * 2u;
    const size_t dsa_idx_l = static_cast<size_t>(n_groups) * HY41_INDEX_HEAD_DIM * 2u;
    const size_t carry_l   = 4u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const size_t tk_l      = 16u * HY41_INDEX_HEAD_DIM * sizeof(float);

    bool ok = true;
    for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok; ++l) {
        ok = ok && (hipMemcpyAsync(snap->payload + snap->off_dsa_kv + static_cast<size_t>(l) * dsa_kv_l,
                                   ks.dsa_kv_cache[l], dsa_kv_l, hipMemcpyDeviceToHost, s) == hipSuccess);
        if (dsa_idx_l > 0u) {
            ok = ok && (hipMemcpyAsync(snap->payload + snap->off_dsa_idx + static_cast<size_t>(l) * dsa_idx_l,
                                       ks.dsa_indexpool_cache[l], dsa_idx_l, hipMemcpyDeviceToHost, s) == hipSuccess);
        }
        ok = ok && (hipMemcpyAsync(snap->payload + snap->off_carry + static_cast<size_t>(l) * carry_l,
                                   ks.dsa_indexpool_carry[l], carry_l, hipMemcpyDeviceToHost, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(snap->payload + snap->off_tk_ring + static_cast<size_t>(l) * tk_l,
                                   ks.dsa_tk_ring[l], tk_l, hipMemcpyDeviceToHost, s) == hipSuccess);
    }
    ok = ok && copy_swa_gpu_to_host(w, ks, swa_count, snap->payload + snap->off_swa, s);
    if (has_dfly && ok) {
        ok = ok && (hipMemcpyAsync(snap->payload + snap->off_dfly_hidden, ks.dfly_target_hidden,
                                   static_cast<size_t>(dfly_h_bytes), hipMemcpyDeviceToHost, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(snap->payload + snap->off_dfly_topk, ks.dfly_target_topk,
                                   static_cast<size_t>(dfly_t_bytes), hipMemcpyDeviceToHost, s) == hipSuccess);
    }
    if (!ok || hipStreamSynchronize(s) != hipSuccess) {
        hy41_kv_snapshot_free(snap);
        return set_err(error, error_size, "hipMemcpyAsync failed during RAM KV export");
    }
    *out_snap = snap;
    return true;
}

bool hy41_worker_import_slot_ram(hy41_worker            *w,
                                 const hy41_kv_snapshot *snap,
                                 char                   *error,
                                 size_t                  error_size)
{
    if (!w || !snap || !snap->payload) return set_err(error, error_size, "invalid args to import_slot_ram");
    if (snap->variant != w->variant) return set_err(error, error_size, "KV snapshot variant mismatch");
    const uint32_t capacity = w->slots[w->active_slot].capacity;
    if (snap->seq_pos == 0u || snap->seq_pos > capacity) {
        return set_err(error, error_size, "KV snapshot seq_pos=%u exceeds max_context=%u", snap->seq_pos, capacity);
    }
    const uint32_t seq_pos   = snap->seq_pos;
    const uint32_t n_groups  = seq_pos >> 2u;
    const uint32_t swa_count = std::min(seq_pos, HY41_SWA_WINDOW);
    if (snap->swa_count != swa_count) return set_err(error, error_size, "KV snapshot SWA count mismatch");

    hy41_kv_slot_state &ks = w->slots[w->active_slot];
    reset_slot_state(w, w->active_slot);
    hipStream_t s = w->stream;

    const size_t dsa_kv_l  = static_cast<size_t>(seq_pos) * HY41_KV_CACHE_DIM * 2u;
    const size_t dsa_idx_l = static_cast<size_t>(n_groups) * HY41_INDEX_HEAD_DIM * 2u;
    const size_t carry_l   = 4u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const size_t tk_l      = 16u * HY41_INDEX_HEAD_DIM * sizeof(float);

    bool ok = true;
    for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok; ++l) {
        ok = ok && (hipMemcpyAsync(ks.dsa_kv_cache[l], snap->payload + snap->off_dsa_kv + static_cast<size_t>(l) * dsa_kv_l,
                                   dsa_kv_l, hipMemcpyHostToDevice, s) == hipSuccess);
        if (dsa_idx_l > 0u) {
            ok = ok && (hipMemcpyAsync(ks.dsa_indexpool_cache[l], snap->payload + snap->off_dsa_idx + static_cast<size_t>(l) * dsa_idx_l,
                                       dsa_idx_l, hipMemcpyHostToDevice, s) == hipSuccess);
        }
        ok = ok && (hipMemcpyAsync(ks.dsa_indexpool_carry[l], snap->payload + snap->off_carry + static_cast<size_t>(l) * carry_l,
                                   carry_l, hipMemcpyHostToDevice, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(ks.dsa_tk_ring[l], snap->payload + snap->off_tk_ring + static_cast<size_t>(l) * tk_l,
                                   tk_l, hipMemcpyHostToDevice, s) == hipSuccess);
    }
    ok = ok && copy_swa_host_to_gpu(w, ks, seq_pos, swa_count, snap->payload + snap->off_swa, s);

    const bool restore_dfly = (snap->dfly_valid && w->dfly_enabled && ks.dfly_target_hidden && ks.dfly_target_topk);
    if (restore_dfly && ok) {
        const size_t dfly_h = static_cast<size_t>(HY41_HIDDEN_SIZE) * sizeof(float);
        const size_t dfly_t = static_cast<size_t>(HY41_DFLY_LAYER_COUNT) * HY41_INDEX_TOP_K * sizeof(int32_t);
        ok = ok && (hipMemcpyAsync(ks.dfly_target_hidden, snap->payload + snap->off_dfly_hidden,
                                   dfly_h, hipMemcpyHostToDevice, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(ks.dfly_target_topk, snap->payload + snap->off_dfly_topk,
                                   dfly_t, hipMemcpyHostToDevice, s) == hipSuccess);
    }
    if (!ok || hipStreamSynchronize(s) != hipSuccess) {
        reset_slot_state(w, w->active_slot);
        return set_err(error, error_size, "hipMemcpyAsync failed during RAM KV import");
    }

    ks.seq_pos            = seq_pos;
    ks.mrope_delta        = snap->mrope_delta;
    ks.engram_prev[0]     = snap->engram_prev[0];
    ks.engram_prev[1]     = snap->engram_prev[1];
    memcpy(ks.tk_ring_pos, snap->tk_ring_pos, sizeof ks.tk_ring_pos);
    memcpy(ks.mrope_ring, snap->mrope_ring, sizeof ks.mrope_ring);
    ks.dfly_state_valid   = restore_dfly;
    ks.dfly_state_seq_pos = restore_dfly ? snap->dfly_state_seq_pos : 0u;
    return true;
}

bool hy41_worker_park_slot_disk(hy41_worker        *w,
                                const char         *base_path,
                                hy41_kv_disk_state *io_disk,
                                uint64_t           *out_written_bytes,
                                uint64_t           *out_saved_bytes,
                                char               *error,
                                size_t              error_size)
{
    if (out_written_bytes) *out_written_bytes = 0u;
    if (out_saved_bytes)   *out_saved_bytes   = 0u;
    if (!w || !base_path || !base_path[0] || !io_disk) {
        return set_err(error, error_size, "invalid args to park_slot_disk");
    }
    const hy41_kv_slot_state &ks = w->slots[w->active_slot];
    if (ks.seq_pos == 0u) return set_err(error, error_size, "cannot park empty KV slot to disk");
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        return set_err(error, error_size, "stream sync failed before disk KV park");
    }

    const uint32_t seq_pos   = ks.seq_pos;
    const uint32_t swa_count = std::min(seq_pos, HY41_SWA_WINDOW);
    if (!validate_live_swa_window(w, ks, swa_count, error, error_size)) return false;

    const std::string kv_path   = std::string(base_path) + ".kv";
    const std::string meta_path = std::string(base_path) + ".meta";

    /* Verify existing backing file before clean-skip or delta-append. */
    const bool have_kv = disk_backing_matches(kv_path, *io_disk) && (io_disk->synced_pos <= seq_pos);
    if (!have_kv) {
        memset(io_disk, 0, sizeof *io_disk);
    }

    /* Clean-skip: exact same state is already synced on disk -> 0 bytes written! */
    if (have_kv && io_disk->meta_synced && io_disk->synced_pos == seq_pos && disk_meta_exists(meta_path)) {
        if (out_saved_bytes) {
            *out_saved_bytes = kv_frame_payload_bytes(0u, seq_pos) +
                               kv_tail_payload_bytes(swa_count, w->dfly_enabled && ks.dfly_state_valid);
        }
        return true;
    }

    const uint32_t pos0        = have_kv ? io_disk->synced_pos : 0u;
    const uint32_t prev_frames = have_kv ? io_disk->frame_count : 0u;
    const uint64_t prev_kv_sz  = have_kv ? io_disk->kv_file_bytes : 0u;
    const uint64_t prev_crc    = have_kv ? io_disk->frames_crc64 : 0u;

    uint64_t written = 0u;
    uint64_t saved   = (pos0 > 0u) ? kv_frame_payload_bytes(0u, pos0) : 0u;

    uint32_t new_frames = prev_frames;
    uint64_t new_kv_sz  = prev_kv_sz;
    uint64_t new_crc    = prev_crc;

    /* 1. Append delta frame [pos0..seq_pos) to <base>.kv using <= 16 MiB bounce buffer. */
    if (seq_pos > pos0) {
        const uint32_t grp0 = pos0 >> 2u;
        const uint32_t grp1 = seq_pos >> 2u;
        const uint64_t fbytes = kv_frame_payload_bytes(pos0, seq_pos);
        std::vector<uint8_t> bounce(kKvDiskChunkBytes);

        const int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (have_kv ? 0 : O_TRUNC);
        const int fd = open(kv_path.c_str(), flags, 0644);
        if (fd < 0) return set_err(error, error_size, "open(%s): %s", kv_path.c_str(), strerror(errno));

        kv_disk_frame_hdr fhdr;
        memset(&fhdr, 0, sizeof fhdr);
        memcpy(fhdr.magic, "H41KVFR1", 8u);
        fhdr.pos0          = pos0;
        fhdr.pos1          = seq_pos;
        fhdr.grp0          = grp0;
        fhdr.grp1          = grp1;
        fhdr.payload_bytes = fbytes;

        uint64_t cur_off = prev_kv_sz + sizeof fhdr;
        uint64_t pcrc    = 0u;
        bool ok = true;

        /* Stream DSA KV rows [pos0..seq_pos) for all 12 layers */
        const size_t kv_row_b  = static_cast<size_t>(HY41_KV_CACHE_DIM) * 2u;
        const uint32_t kv_step = static_cast<uint32_t>(std::max<size_t>(1u, kKvDiskChunkBytes / kv_row_b));
        for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok; ++l) {
            uint32_t p = pos0;
            while (p < seq_pos && ok) {
                const uint32_t n = std::min(kv_step, seq_pos - p);
                const size_t nb  = static_cast<size_t>(n) * kv_row_b;
                const uint8_t *src = reinterpret_cast<const uint8_t *>(ks.dsa_kv_cache[l]) + static_cast<size_t>(p) * kv_row_b;
                if (hipMemcpy(bounce.data(), src, nb, hipMemcpyDeviceToHost) != hipSuccess ||
                    !pwrite_exact(fd, bounce.data(), nb, cur_off)) {
                    ok = false;
                    break;
                }
                pcrc = kv_crc64_ecma(pcrc, bounce.data(), nb);
                cur_off += nb;
                p += n;
            }
        }
        /* Stream IndexPool groups [grp0..grp1) for all 12 layers */
        const size_t idx_row_b  = static_cast<size_t>(HY41_INDEX_HEAD_DIM) * 2u;
        const uint32_t idx_step = static_cast<uint32_t>(std::max<size_t>(1u, kKvDiskChunkBytes / idx_row_b));
        for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok && grp1 > grp0; ++l) {
            uint32_t g = grp0;
            while (g < grp1 && ok) {
                const uint32_t n = std::min(idx_step, grp1 - g);
                const size_t nb  = static_cast<size_t>(n) * idx_row_b;
                const uint8_t *src = reinterpret_cast<const uint8_t *>(ks.dsa_indexpool_cache[l]) + static_cast<size_t>(g) * idx_row_b;
                if (hipMemcpy(bounce.data(), src, nb, hipMemcpyDeviceToHost) != hipSuccess ||
                    !pwrite_exact(fd, bounce.data(), nb, cur_off)) {
                    ok = false;
                    break;
                }
                pcrc = kv_crc64_ecma(pcrc, bounce.data(), nb);
                cur_off += nb;
                g += n;
            }
        }

        fhdr.payload_crc64 = pcrc;
        fhdr.hdr_crc64     = kv_crc64_ecma(0u, &fhdr, offsetof(kv_disk_frame_hdr, hdr_crc64));
        if (ok) ok = pwrite_exact(fd, &fhdr, sizeof fhdr, prev_kv_sz);

        const uint64_t frame_total = sizeof fhdr + fbytes;
        (void)posix_fadvise(fd, static_cast<off_t>(prev_kv_sz), static_cast<off_t>(frame_total), POSIX_FADV_DONTNEED);
        if (!ok) {
            if (have_kv) (void)ftruncate(fd, static_cast<off_t>(prev_kv_sz));
            (void)close(fd);
            if (!have_kv) (void)unlink(kv_path.c_str());
            return set_err(error, error_size, "failed appending KV delta frame [%u..%u) to %s", pos0, seq_pos, kv_path.c_str());
        }
        if (close(fd) != 0) {
            if (!have_kv) (void)unlink(kv_path.c_str());
            return set_err(error, error_size, "close(%s): %s", kv_path.c_str(), strerror(errno));
        }

        written    += frame_total;
        new_frames  = prev_frames + 1u;
        new_kv_sz   = prev_kv_sz + frame_total;
        uint64_t pair[2] = { fhdr.hdr_crc64, fhdr.payload_crc64 };
        new_crc     = kv_crc64_ecma(prev_crc, pair, sizeof pair);
    }

    /* 2. Gather bounded tail (<= 17 MiB: carry + tk_ring + SWA-512 + optional DFly) & atomically write <base>.meta. */
    const bool has_dfly = (w->dfly_enabled && ks.dfly_state_valid && ks.dfly_target_hidden && ks.dfly_target_topk);
    const uint64_t tail_bytes = kv_tail_payload_bytes(swa_count, has_dfly);
    std::vector<uint8_t> tail(static_cast<size_t>(tail_bytes));

    const size_t carry_l = 4u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const size_t tk_l    = 16u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const size_t swa_off = static_cast<size_t>(HY41_DSA_LAYER_COUNT) * (carry_l + tk_l);
    const size_t swa_sz  = static_cast<size_t>(HY41_SWA_LAYER_COUNT) * swa_count * HY41_KV_CACHE_DIM * 2u;

    hipStream_t s = w->stream;
    bool ok = true;
    for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok; ++l) {
        ok = ok && (hipMemcpyAsync(tail.data() + static_cast<size_t>(l) * carry_l,
                                   ks.dsa_indexpool_carry[l], carry_l, hipMemcpyDeviceToHost, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(tail.data() + static_cast<size_t>(HY41_DSA_LAYER_COUNT) * carry_l + static_cast<size_t>(l) * tk_l,
                                   ks.dsa_tk_ring[l], tk_l, hipMemcpyDeviceToHost, s) == hipSuccess);
    }
    ok = ok && copy_swa_gpu_to_host(w, ks, swa_count, tail.data() + swa_off, s);
    if (has_dfly && ok) {
        const size_t dfly_h = static_cast<size_t>(HY41_HIDDEN_SIZE) * sizeof(float);
        const size_t dfly_t = static_cast<size_t>(HY41_DFLY_LAYER_COUNT) * HY41_INDEX_TOP_K * sizeof(int32_t);
        ok = ok && (hipMemcpyAsync(tail.data() + swa_off + swa_sz, ks.dfly_target_hidden, dfly_h, hipMemcpyDeviceToHost, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(tail.data() + swa_off + swa_sz + dfly_h, ks.dfly_target_topk, dfly_t, hipMemcpyDeviceToHost, s) == hipSuccess);
    }
    if (!ok || hipStreamSynchronize(s) != hipSuccess) {
        if (new_kv_sz > prev_kv_sz) {
            if (have_kv) (void)truncate(kv_path.c_str(), static_cast<off_t>(prev_kv_sz));
            else         (void)unlink(kv_path.c_str());
        }
        return set_err(error, error_size, "hipMemcpyAsync failed gathering KV tail for disk park");
    }

    kv_disk_meta_hdr mhdr;
    memset(&mhdr, 0, sizeof mhdr);
    memcpy(mhdr.magic, "H41KVM01", 8u);
    mhdr.version            = kKvDiskVersion;
    mhdr.variant            = static_cast<uint32_t>(w->variant);
    mhdr.seq_pos            = seq_pos;
    mhdr.swa_count          = swa_count;
    mhdr.frame_count        = new_frames;
    mhdr.dfly_valid         = has_dfly ? 1u : 0u;
    mhdr.dfly_state_seq_pos = has_dfly ? ks.dfly_state_seq_pos : 0u;
    mhdr.mrope_delta        = ks.mrope_delta;
    mhdr.engram_prev[0]     = ks.engram_prev[0];
    mhdr.engram_prev[1]     = ks.engram_prev[1];
    memcpy(mhdr.tk_ring_pos, ks.tk_ring_pos, sizeof mhdr.tk_ring_pos);
    memcpy(mhdr.mrope_ring, ks.mrope_ring, sizeof mhdr.mrope_ring);
    mhdr.kv_file_bytes      = new_kv_sz;
    mhdr.kv_frames_crc64    = new_crc;

    uint64_t meta_bytes = 0u;
    if (!write_meta_file_atomic(meta_path, mhdr, tail.data(), tail.size(), &meta_bytes, error, error_size)) {
        if (new_kv_sz > prev_kv_sz) {
            if (have_kv) (void)truncate(kv_path.c_str(), static_cast<off_t>(prev_kv_sz));
            else         (void)unlink(kv_path.c_str());
        }
        return false;
    }

    written += meta_bytes;
    io_disk->synced_pos    = seq_pos;
    io_disk->frame_count   = new_frames;
    io_disk->kv_file_bytes = new_kv_sz;
    io_disk->frames_crc64  = new_crc;
    io_disk->total_bytes   = new_kv_sz + meta_bytes;
    io_disk->meta_synced   = true;
    if (out_written_bytes) *out_written_bytes = written;
    if (out_saved_bytes)   *out_saved_bytes   = saved;
    return true;
}

bool hy41_kv_snapshot_spill_disk(const hy41_kv_snapshot *snap,
                                 const char             *base_path,
                                 hy41_kv_disk_state     *io_disk,
                                 uint64_t               *out_written_bytes,
                                 uint64_t               *out_saved_bytes,
                                 char                   *error,
                                 size_t                  error_size)
{
    if (out_written_bytes) *out_written_bytes = 0u;
    if (out_saved_bytes)   *out_saved_bytes   = 0u;
    if (!snap || !snap->payload || !base_path || !base_path[0] || !io_disk) {
        return set_err(error, error_size, "invalid args to kv_snapshot_spill_disk");
    }
    const uint32_t seq_pos   = snap->seq_pos;
    const uint32_t swa_count = snap->swa_count;
    const std::string kv_path   = std::string(base_path) + ".kv";
    const std::string meta_path = std::string(base_path) + ".meta";

    const bool have_kv = disk_backing_matches(kv_path, *io_disk) && (io_disk->synced_pos <= seq_pos);
    if (!have_kv) memset(io_disk, 0, sizeof *io_disk);

    if (have_kv && io_disk->meta_synced && io_disk->synced_pos == seq_pos && disk_meta_exists(meta_path)) {
        if (out_saved_bytes) {
            *out_saved_bytes = kv_frame_payload_bytes(0u, seq_pos) + kv_tail_payload_bytes(swa_count, snap->dfly_valid);
        }
        return true;
    }

    const uint32_t pos0        = have_kv ? io_disk->synced_pos : 0u;
    const uint32_t prev_frames = have_kv ? io_disk->frame_count : 0u;
    const uint64_t prev_kv_sz  = have_kv ? io_disk->kv_file_bytes : 0u;
    const uint64_t prev_crc    = have_kv ? io_disk->frames_crc64 : 0u;

    uint64_t written = 0u;
    uint64_t saved   = (pos0 > 0u) ? kv_frame_payload_bytes(0u, pos0) : 0u;
    uint32_t new_frames = prev_frames;
    uint64_t new_kv_sz  = prev_kv_sz;
    uint64_t new_crc    = prev_crc;

    if (seq_pos > pos0) {
        const uint32_t grp0   = pos0 >> 2u;
        const uint32_t grp1   = seq_pos >> 2u;
        const uint32_t n_grp  = seq_pos >> 2u;
        const uint64_t fbytes = kv_frame_payload_bytes(pos0, seq_pos);
        const int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (have_kv ? 0 : O_TRUNC);
        const int fd = open(kv_path.c_str(), flags, 0644);
        if (fd < 0) return set_err(error, error_size, "open(%s): %s", kv_path.c_str(), strerror(errno));

        kv_disk_frame_hdr fhdr;
        memset(&fhdr, 0, sizeof fhdr);
        memcpy(fhdr.magic, "H41KVFR1", 8u);
        fhdr.pos0          = pos0;
        fhdr.pos1          = seq_pos;
        fhdr.grp0          = grp0;
        fhdr.grp1          = grp1;
        fhdr.payload_bytes = fbytes;

        uint64_t cur_off = prev_kv_sz + sizeof fhdr;
        uint64_t pcrc    = 0u;
        bool ok = true;

        const size_t kv_row_b  = static_cast<size_t>(HY41_KV_CACHE_DIM) * 2u;
        const size_t dsa_kv_l  = static_cast<size_t>(seq_pos) * kv_row_b;
        const size_t delta_kv  = static_cast<size_t>(seq_pos - pos0) * kv_row_b;
        for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok; ++l) {
            const uint8_t *src = snap->payload + snap->off_dsa_kv + static_cast<size_t>(l) * dsa_kv_l +
                                 static_cast<size_t>(pos0) * kv_row_b;
            ok = pwrite_exact(fd, src, delta_kv, cur_off);
            if (ok) {
                pcrc = kv_crc64_ecma(pcrc, src, delta_kv);
                cur_off += delta_kv;
            }
        }
        const size_t idx_row_b = static_cast<size_t>(HY41_INDEX_HEAD_DIM) * 2u;
        const size_t dsa_idx_l = static_cast<size_t>(n_grp) * idx_row_b;
        const size_t delta_idx = static_cast<size_t>(grp1 - grp0) * idx_row_b;
        for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok && delta_idx > 0u; ++l) {
            const uint8_t *src = snap->payload + snap->off_dsa_idx + static_cast<size_t>(l) * dsa_idx_l +
                                 static_cast<size_t>(grp0) * idx_row_b;
            ok = pwrite_exact(fd, src, delta_idx, cur_off);
            if (ok) {
                pcrc = kv_crc64_ecma(pcrc, src, delta_idx);
                cur_off += delta_idx;
            }
        }

        fhdr.payload_crc64 = pcrc;
        fhdr.hdr_crc64     = kv_crc64_ecma(0u, &fhdr, offsetof(kv_disk_frame_hdr, hdr_crc64));
        if (ok) ok = pwrite_exact(fd, &fhdr, sizeof fhdr, prev_kv_sz);

        const uint64_t frame_total = sizeof fhdr + fbytes;
        (void)posix_fadvise(fd, static_cast<off_t>(prev_kv_sz), static_cast<off_t>(frame_total), POSIX_FADV_DONTNEED);
        if (!ok) {
            if (have_kv) (void)ftruncate(fd, static_cast<off_t>(prev_kv_sz));
            (void)close(fd);
            if (!have_kv) (void)unlink(kv_path.c_str());
            return set_err(error, error_size, "failed spilling KV delta frame [%u..%u) to %s", pos0, seq_pos, kv_path.c_str());
        }
        if (close(fd) != 0) {
            if (!have_kv) (void)unlink(kv_path.c_str());
            return set_err(error, error_size, "close(%s): %s", kv_path.c_str(), strerror(errno));
        }

        written    += frame_total;
        new_frames  = prev_frames + 1u;
        new_kv_sz   = prev_kv_sz + frame_total;
        uint64_t pair[2] = { fhdr.hdr_crc64, fhdr.payload_crc64 };
        new_crc     = kv_crc64_ecma(prev_crc, pair, sizeof pair);
    }

    /* Tail bytes sit contiguously in snap->payload starting at off_carry! */
    const uint64_t tail_bytes = kv_tail_payload_bytes(swa_count, snap->dfly_valid);
    kv_disk_meta_hdr mhdr;
    memset(&mhdr, 0, sizeof mhdr);
    memcpy(mhdr.magic, "H41KVM01", 8u);
    mhdr.version            = kKvDiskVersion;
    mhdr.variant            = static_cast<uint32_t>(snap->variant);
    mhdr.seq_pos            = seq_pos;
    mhdr.swa_count          = swa_count;
    mhdr.frame_count        = new_frames;
    mhdr.dfly_valid         = snap->dfly_valid ? 1u : 0u;
    mhdr.dfly_state_seq_pos = snap->dfly_state_seq_pos;
    mhdr.mrope_delta        = snap->mrope_delta;
    mhdr.engram_prev[0]     = snap->engram_prev[0];
    mhdr.engram_prev[1]     = snap->engram_prev[1];
    memcpy(mhdr.tk_ring_pos, snap->tk_ring_pos, sizeof mhdr.tk_ring_pos);
    memcpy(mhdr.mrope_ring, snap->mrope_ring, sizeof mhdr.mrope_ring);
    mhdr.kv_file_bytes      = new_kv_sz;
    mhdr.kv_frames_crc64    = new_crc;

    uint64_t meta_bytes = 0u;
    if (!write_meta_file_atomic(meta_path, mhdr, snap->payload + snap->off_carry,
                                static_cast<size_t>(tail_bytes), &meta_bytes, error, error_size)) {
        if (new_kv_sz > prev_kv_sz) {
            if (have_kv) (void)truncate(kv_path.c_str(), static_cast<off_t>(prev_kv_sz));
            else         (void)unlink(kv_path.c_str());
        }
        return false;
    }

    written += meta_bytes;
    io_disk->synced_pos    = seq_pos;
    io_disk->frame_count   = new_frames;
    io_disk->kv_file_bytes = new_kv_sz;
    io_disk->frames_crc64  = new_crc;
    io_disk->total_bytes   = new_kv_sz + meta_bytes;
    io_disk->meta_synced   = true;
    if (out_written_bytes) *out_written_bytes = written;
    if (out_saved_bytes)   *out_saved_bytes   = saved;
    return true;
}

bool hy41_worker_restore_slot_disk(hy41_worker        *w,
                                   const char         *base_path,
                                   hy41_kv_disk_state *out_disk,
                                   char               *error,
                                   size_t              error_size)
{
    if (!w || !base_path || !base_path[0]) return set_err(error, error_size, "invalid args to restore_slot_disk");

    const std::string kv_path   = std::string(base_path) + ".kv";
    const std::string meta_path = std::string(base_path) + ".meta";

    /* 1. Read & verify <base>.meta (header CRC64 + tail CRC64 + schema bounds). */
    const int mfd = open(meta_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (mfd < 0) return set_err(error, error_size, "open(%s): %s", meta_path.c_str(), strerror(errno));

    struct stat mst;
    if (fstat(mfd, &mst) != 0 || !S_ISREG(mst.st_mode) || mst.st_size < static_cast<off_t>(sizeof(kv_disk_meta_hdr))) {
        (void)close(mfd);
        return set_err(error, error_size, "invalid meta file %s", meta_path.c_str());
    }
    kv_disk_meta_hdr mhdr;
    if (!pread_exact(mfd, &mhdr, sizeof mhdr, 0u)) {
        (void)close(mfd);
        return set_err(error, error_size, "failed reading meta header %s", meta_path.c_str());
    }
    const uint64_t exp_hcrc = kv_crc64_ecma(0u, &mhdr, offsetof(kv_disk_meta_hdr, hdr_crc64));
    if (memcmp(mhdr.magic, "H41KVM01", 8u) != 0 || mhdr.version != kKvDiskVersion ||
        mhdr.hdr_crc64 != exp_hcrc || mhdr.variant != static_cast<uint32_t>(w->variant) ||
        mhdr.seq_pos == 0u || mhdr.seq_pos > w->slots[w->active_slot].capacity ||
        mhdr.swa_count != std::min(mhdr.seq_pos, HY41_SWA_WINDOW) ||
        mhdr.frame_count == 0u || mhdr.frame_count > mhdr.seq_pos ||
        mhdr.dfly_valid > 1u) {
        (void)close(mfd);
        return set_err(error, error_size, "meta header validation failed for %s", meta_path.c_str());
    }
    const uint64_t exp_tail = kv_tail_payload_bytes(mhdr.swa_count, mhdr.dfly_valid != 0u);
    if (mhdr.tail_bytes != exp_tail || static_cast<uint64_t>(mst.st_size) != sizeof mhdr + exp_tail) {
        (void)close(mfd);
        return set_err(error, error_size, "meta tail size mismatch for %s", meta_path.c_str());
    }
    std::vector<uint8_t> tail(static_cast<size_t>(exp_tail));
    const bool tail_ok = (exp_tail == 0u) || pread_exact(mfd, tail.data(), tail.size(), sizeof mhdr);
    (void)posix_fadvise(mfd, 0, mst.st_size, POSIX_FADV_DONTNEED);
    (void)close(mfd);
    if (!tail_ok || kv_crc64_ecma(0u, tail.data(), tail.size()) != mhdr.tail_crc64) {
        return set_err(error, error_size, "meta tail CRC mismatch for %s", meta_path.c_str());
    }

    /* 2. Stream and CRC-verify all delta frames from <base>.kv into the active GPU slot. */
    const int kfd = open(kv_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (kfd < 0) return set_err(error, error_size, "open(%s): %s", kv_path.c_str(), strerror(errno));

    struct stat kst;
    if (fstat(kfd, &kst) != 0 || !S_ISREG(kst.st_mode) || static_cast<uint64_t>(kst.st_size) < mhdr.kv_file_bytes) {
        (void)close(kfd);
        return set_err(error, error_size, "invalid kv file %s", kv_path.c_str());
    }

    hy41_kv_slot_state &ks = w->slots[w->active_slot];
    reset_slot_state(w, w->active_slot);
    if (hipStreamSynchronize(w->stream) != hipSuccess) {
        (void)close(kfd);
        return set_err(error, error_size, "stream sync failed before disk KV restore");
    }

    std::vector<uint8_t> bounce(kKvDiskChunkBytes);
    uint64_t off       = 0u;
    uint32_t exp_pos   = 0u;
    uint64_t chain_crc = 0u;
    bool ok = true;

    const size_t kv_row_b   = static_cast<size_t>(HY41_KV_CACHE_DIM) * 2u;
    const uint32_t kv_step  = static_cast<uint32_t>(std::max<size_t>(1u, kKvDiskChunkBytes / kv_row_b));
    const size_t idx_row_b  = static_cast<size_t>(HY41_INDEX_HEAD_DIM) * 2u;
    const uint32_t idx_step = static_cast<uint32_t>(std::max<size_t>(1u, kKvDiskChunkBytes / idx_row_b));

    for (uint32_t fi = 0u; fi < mhdr.frame_count && ok; ++fi) {
        if (off + sizeof(kv_disk_frame_hdr) > mhdr.kv_file_bytes) { ok = false; break; }
        kv_disk_frame_hdr fhdr;
        if (!pread_exact(kfd, &fhdr, sizeof fhdr, off)) { ok = false; break; }
        const uint64_t f_hcrc = kv_crc64_ecma(0u, &fhdr, offsetof(kv_disk_frame_hdr, hdr_crc64));
        if (memcmp(fhdr.magic, "H41KVFR1", 8u) != 0 || fhdr.hdr_crc64 != f_hcrc ||
            fhdr.pos0 != exp_pos || fhdr.pos1 <= fhdr.pos0 || fhdr.pos1 > mhdr.seq_pos ||
            fhdr.grp0 != (fhdr.pos0 >> 2u) || fhdr.grp1 != (fhdr.pos1 >> 2u) ||
            fhdr.payload_bytes != kv_frame_payload_bytes(fhdr.pos0, fhdr.pos1) ||
            off + sizeof fhdr + fhdr.payload_bytes > mhdr.kv_file_bytes) {
            ok = false;
            break;
        }

        uint64_t cur_off = off + sizeof fhdr;
        uint64_t pcrc    = 0u;
        for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok; ++l) {
            uint32_t p = fhdr.pos0;
            while (p < fhdr.pos1 && ok) {
                const uint32_t n = std::min(kv_step, fhdr.pos1 - p);
                const size_t nb  = static_cast<size_t>(n) * kv_row_b;
                uint8_t *dst = reinterpret_cast<uint8_t *>(ks.dsa_kv_cache[l]) + static_cast<size_t>(p) * kv_row_b;
                if (!pread_exact(kfd, bounce.data(), nb, cur_off) ||
                    hipMemcpy(dst, bounce.data(), nb, hipMemcpyHostToDevice) != hipSuccess) {
                    ok = false;
                    break;
                }
                pcrc = kv_crc64_ecma(pcrc, bounce.data(), nb);
                cur_off += nb;
                p += n;
            }
        }
        for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok && fhdr.grp1 > fhdr.grp0; ++l) {
            uint32_t g = fhdr.grp0;
            while (g < fhdr.grp1 && ok) {
                const uint32_t n = std::min(idx_step, fhdr.grp1 - g);
                const size_t nb  = static_cast<size_t>(n) * idx_row_b;
                uint8_t *dst = reinterpret_cast<uint8_t *>(ks.dsa_indexpool_cache[l]) + static_cast<size_t>(g) * idx_row_b;
                if (!pread_exact(kfd, bounce.data(), nb, cur_off) ||
                    hipMemcpy(dst, bounce.data(), nb, hipMemcpyHostToDevice) != hipSuccess) {
                    ok = false;
                    break;
                }
                pcrc = kv_crc64_ecma(pcrc, bounce.data(), nb);
                cur_off += nb;
                g += n;
            }
        }
        if (!ok || pcrc != fhdr.payload_crc64) { ok = false; break; }
        uint64_t pair[2] = { fhdr.hdr_crc64, fhdr.payload_crc64 };
        chain_crc = kv_crc64_ecma(chain_crc, pair, sizeof pair);
        exp_pos   = fhdr.pos1;
        off       = cur_off;
    }

    (void)posix_fadvise(kfd, 0, static_cast<off_t>(mhdr.kv_file_bytes), POSIX_FADV_DONTNEED);
    (void)close(kfd);

    if (!ok || exp_pos != mhdr.seq_pos || off != mhdr.kv_file_bytes || chain_crc != mhdr.kv_frames_crc64) {
        reset_slot_state(w, w->active_slot);
        return set_err(error, error_size, "kv frame stream verification failed for %s", kv_path.c_str());
    }

    /* 3. Upload bounded tail (carry + tk_ring + SWA-512 + optional DFly) and commit metadata. */
    const size_t carry_l = 4u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const size_t tk_l    = 16u * HY41_INDEX_HEAD_DIM * sizeof(float);
    const size_t swa_off = static_cast<size_t>(HY41_DSA_LAYER_COUNT) * (carry_l + tk_l);
    const size_t swa_sz  = static_cast<size_t>(HY41_SWA_LAYER_COUNT) * mhdr.swa_count * HY41_KV_CACHE_DIM * 2u;

    hipStream_t s = w->stream;
    for (uint32_t l = 0u; l < HY41_DSA_LAYER_COUNT && ok; ++l) {
        ok = ok && (hipMemcpyAsync(ks.dsa_indexpool_carry[l], tail.data() + static_cast<size_t>(l) * carry_l,
                                   carry_l, hipMemcpyHostToDevice, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(ks.dsa_tk_ring[l],
                                   tail.data() + static_cast<size_t>(HY41_DSA_LAYER_COUNT) * carry_l + static_cast<size_t>(l) * tk_l,
                                   tk_l, hipMemcpyHostToDevice, s) == hipSuccess);
    }
    ok = ok && copy_swa_host_to_gpu(w, ks, mhdr.seq_pos, mhdr.swa_count, tail.data() + swa_off, s);

    const bool restore_dfly = (mhdr.dfly_valid != 0u && w->dfly_enabled && ks.dfly_target_hidden && ks.dfly_target_topk);
    if (restore_dfly && ok) {
        const size_t dfly_h = static_cast<size_t>(HY41_HIDDEN_SIZE) * sizeof(float);
        const size_t dfly_t = static_cast<size_t>(HY41_DFLY_LAYER_COUNT) * HY41_INDEX_TOP_K * sizeof(int32_t);
        ok = ok && (hipMemcpyAsync(ks.dfly_target_hidden, tail.data() + swa_off + swa_sz,
                                   dfly_h, hipMemcpyHostToDevice, s) == hipSuccess);
        ok = ok && (hipMemcpyAsync(ks.dfly_target_topk, tail.data() + swa_off + swa_sz + dfly_h,
                                   dfly_t, hipMemcpyHostToDevice, s) == hipSuccess);
    }
    if (!ok || hipStreamSynchronize(s) != hipSuccess) {
        reset_slot_state(w, w->active_slot);
        return set_err(error, error_size, "hipMemcpyAsync failed uploading KV tail from %s", meta_path.c_str());
    }

    ks.seq_pos            = mhdr.seq_pos;
    ks.mrope_delta        = mhdr.mrope_delta;
    ks.engram_prev[0]     = mhdr.engram_prev[0];
    ks.engram_prev[1]     = mhdr.engram_prev[1];
    memcpy(ks.tk_ring_pos, mhdr.tk_ring_pos, sizeof ks.tk_ring_pos);
    memcpy(ks.mrope_ring, mhdr.mrope_ring, sizeof ks.mrope_ring);
    ks.dfly_state_valid   = restore_dfly;
    ks.dfly_state_seq_pos = restore_dfly ? mhdr.dfly_state_seq_pos : 0u;

    if (out_disk) {
        out_disk->synced_pos    = mhdr.seq_pos;
        out_disk->frame_count   = mhdr.frame_count;
        out_disk->kv_file_bytes = mhdr.kv_file_bytes;
        out_disk->frames_crc64  = mhdr.kv_frames_crc64;
        out_disk->total_bytes   = mhdr.kv_file_bytes + static_cast<uint64_t>(mst.st_size);
        out_disk->meta_synced   = true;
    }
    return true;
}

} /* extern "C" */

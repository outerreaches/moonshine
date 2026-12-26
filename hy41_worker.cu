#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "hy41_worker.h"

#include "hy41_rocm_ops.h"
#include "k3_io_uring.h"
#include "k3_json.h"

#include <hip/hip_runtime.h>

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
#include <vector>

namespace {

constexpr uint32_t kDefaultMaxContext  = 32768u;
constexpr uint32_t kDefaultChunkSize   = 64u;
constexpr uint32_t kMaxChunkSize       = 512u;
constexpr uint32_t kEngramIoBatchSlots = 64u;
constexpr size_t   kEngramIoSlotBytes  = 8192u; /* 2 x 4096 B handles any page-straddling row */
constexpr uint32_t kSwaRingMargin      = 16u;
constexpr uint32_t kSyntheticVocab     = 1024u;
constexpr uint32_t kSyntheticEngRows   = 256u;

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
    const uint16_t *moe_exp_gate_up_scale;
    const uint32_t *moe_exp_down_packed;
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

static bool linear_f32(float              *out,
                       const hy41_mat_ref &mat,
                       const float        *in,
                       uint32_t            T,
                       uint32_t            rows,
                       uint32_t            cols,
                       hipStream_t         stream)
{
    if (mat.is_fp8) {
        return hy41_rocm_fp8_block128_matmul_f32(
            out, static_cast<const uint8_t *>(mat.weight), mat.scale_bf16, in, T, rows, cols, stream);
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
    float              engram_kq_eps;
    uint32_t           vocab_size;
    uint32_t           max_context;
    uint32_t           chunk_size;
    uint32_t           swa_ring_cap;

    /* Sequence state */
    uint32_t           seq_pos;
    uint32_t           engram_prev[2];

    /* GPU weight arenas */
    uint8_t           *static_arena;
    uint64_t           static_arena_bytes;
    uint8_t           *experts_arena;
    uint64_t           experts_arena_bytes;

    /* Global weights */
    const uint16_t    *embed_tokens;
    const float       *hc_head_fn;
    const float       *hc_head_scale;
    const float       *hc_head_base;
    const uint16_t    *final_norm;
    const uint16_t    *lm_head;

    hy41_layer_weights layers[HY41_LAYER_COUNT];

    /* SSD Engram state */
    hy41_engram_meta   engram_meta;
    hy41_pack_file     engram_pack;
    bool               engram_pack_open;
    uint64_t           engram_table_off[HY41_ENGRAM_LAYER_COUNT];
    uint32_t           engram_row_bytes;
    uint16_t          *synthetic_engram_table_host; /* only in synthetic mode */
    k3_io_uring       *engram_ring;
    uint8_t           *engram_io_buf; /* kEngramIoBatchSlots * kEngramIoSlotBytes (4K aligned) */

    /* Mapped Engram staging buffers (CPU write -> GPU read) */
    uint8_t           *engram_rows_host;
    uint8_t           *engram_rows_dev;
    uint8_t           *engram_valid_host;
    uint8_t           *engram_valid_dev;
    uint8_t           *engram_tok_valid_host;
    uint8_t           *engram_tok_valid_dev;
    int64_t           *engram_hash_host; /* [chunk_size, 4, 16] */

    /* KV & IndexPool Caches */
    uint16_t          *dsa_kv_cache[HY41_DSA_LAYER_COUNT];       /* [max_context, 576] FP16 */
    uint16_t          *dsa_indexpool_cache[HY41_DSA_LAYER_COUNT];/* [max_groups, 128] FP16 */
    float             *dsa_indexpool_carry[HY41_DSA_LAYER_COUNT];/* [4, 128] F32 */
    uint16_t          *swa_kv_cache[HY41_SWA_LAYER_COUNT];       /* [swa_ring_cap, 576] FP16 */
    uint64_t           kv_gpu_bytes;

    /* Activation scratch buffers (sized for chunk_size) */
    uint32_t          *tok_ids_host;
    uint32_t          *tok_ids_dev;
    int32_t           *pos_host;
    int32_t           *pos_dev;

    float             *inpL;             /* [C, 4, 3072] */
    float             *cur;              /* [C, 3072] */
    float             *hc_post;          /* [C, 4] */
    float             *engram_normed;    /* [C, 1536] */
    float             *engram_kv;        /* [C, 15360] */

    float             *qr;               /* [C, 1024] */
    float             *q_full;           /* [C, 64 * 256] (max across SWA 64 heads) */
    float             *q_absorbed;       /* [C, 64 * 576] */
    float             *kv_raw;           /* [C, 576] */
    float             *attn_latent;      /* [C, 64 * 512] */
    float             *attn_v;           /* [C, 64 * 256] */
    float             *attn_gate;        /* [C, 64 * 256] */
    float             *attn_o;           /* [C, 3072] */

    float             *idx_tk;           /* [C, 128] */
    float             *idx_groups_f32;   /* [(C/4 + 1), 4, 128] */
    int32_t           *idx_first_pos;    /* [C/4 + 1] */
    float             *idx_iq;           /* [C, 16, 128] */
    float             *idx_hw;           /* [C, 16] */
    float             *idx_scores;       /* [C, max_groups] */
    int32_t           *idx_topk;         /* [C, 2048] */

    float             *dense_g;          /* [C, 13824] */
    float             *dense_u;          /* [C, 13824] */
    float             *router_logits;    /* [C, 512] */
    int32_t           *topk_ids;         /* [C, 16] */
    float             *topk_weights;     /* [C, 16] */
    float             *routed_in;        /* [C, 1536] */
    float             *moe_inter;        /* [C, 16, 1536] */
    float             *routed_lat;       /* [C, 1536] */
    float             *routed_out;       /* [C, 3072] */
    float             *shared_g;         /* [C, 1536] */
    float             *shared_u;         /* [C, 1536] */
    float             *shared_out;       /* [C, 3072] */

    float             *final_h;          /* [1, 3072] */
    float             *logits_dev;       /* [1, vocab_size] */
    uint32_t          *argmax_id_dev;    /* [1] */
    float             *argmax_val_dev;   /* [1] */
    uint64_t           scratch_gpu_bytes;
};

static bool alloc_caches_and_scratch(hy41_worker *w, char *error, size_t error_size)
{
    const uint32_t C = w->chunk_size;
    const uint32_t max_groups = (w->max_context + HY41_INDEX_COMPRESS_RATIO - 1u) / HY41_INDEX_COMPRESS_RATIO;
    w->swa_ring_cap = HY41_SWA_WINDOW + kSwaRingMargin;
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

    /* 12 DSA KV + IndexPool caches */
    for (uint32_t s = 0u; s < HY41_DSA_LAYER_COUNT; ++s) {
        if (!dalloc(&w->dsa_kv_cache[s],        static_cast<size_t>(w->max_context) * HY41_KV_CACHE_DIM * 2u, &kv_bytes) ||
            !dalloc(&w->dsa_indexpool_cache[s], static_cast<size_t>(max_groups) * HY41_INDEX_HEAD_DIM * 2u, &kv_bytes) ||
            !dalloc(&w->dsa_indexpool_carry[s], 4u * HY41_INDEX_HEAD_DIM * sizeof(float), &kv_bytes)) {
            return set_err(error, error_size, "hipMalloc DSA KV/IndexPool cache failed (slot %u)", s);
        }
    }
    /* 30 SWA-512 ring KV caches */
    for (uint32_t s = 0u; s < HY41_SWA_LAYER_COUNT; ++s) {
        if (!dalloc(&w->swa_kv_cache[s], static_cast<size_t>(w->swa_ring_cap) * HY41_KV_CACHE_DIM * 2u, &kv_bytes)) {
            return set_err(error, error_size, "hipMalloc SWA KV cache failed (slot %u)", s);
        }
    }
    w->kv_gpu_bytes = kv_bytes;

    /* Scratch activations */
    const uint32_t max_emit_g = (C / 4u) + 2u;
    bool ok = true;
    ok = ok && malloc_mapped(&w->tok_ids_host, &w->tok_ids_dev, static_cast<size_t>(C) * sizeof(uint32_t));
    ok = ok && malloc_mapped(&w->pos_host,     &w->pos_dev,     static_cast<size_t>(C) * sizeof(int32_t));
    ok = ok && malloc_mapped(&w->engram_rows_host,      &w->engram_rows_dev,      static_cast<size_t>(C) * HY41_ENGRAM_COLS_PER_LAYER * HY41_ENGRAM_BF16_ROW_BYTES);
    ok = ok && malloc_mapped(&w->engram_valid_host,     &w->engram_valid_dev,     static_cast<size_t>(C) * HY41_ENGRAM_COLS_PER_LAYER);
    ok = ok && malloc_mapped(&w->engram_tok_valid_host, &w->engram_tok_valid_dev, static_cast<size_t>(C));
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
    ok = ok && dalloc(&w->attn_latent,    static_cast<size_t>(C) * HY41_SWA_HEADS * HY41_KV_LORA_RANK * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->attn_v,         static_cast<size_t>(C) * HY41_SWA_HEADS * HY41_V_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->attn_gate,      static_cast<size_t>(C) * HY41_SWA_HEADS * HY41_V_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->attn_o,         static_cast<size_t>(C) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);

    ok = ok && dalloc(&w->idx_tk,         static_cast<size_t>(C) * HY41_INDEX_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_groups_f32, static_cast<size_t>(max_emit_g) * 4u * HY41_INDEX_HEAD_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_first_pos,  static_cast<size_t>(max_emit_g) * sizeof(int32_t), &sc_bytes);
    ok = ok && dalloc(&w->idx_iq,         static_cast<size_t>(C) * HY41_INDEX_Q_DIM * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_hw,         static_cast<size_t>(C) * HY41_INDEX_HEADS * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_scores,     static_cast<size_t>(C) * max_groups * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->idx_topk,       static_cast<size_t>(C) * HY41_INDEX_TOP_K * sizeof(int32_t), &sc_bytes);

    ok = ok && dalloc(&w->dense_g,        static_cast<size_t>(C) * HY41_DENSE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->dense_u,        static_cast<size_t>(C) * HY41_DENSE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->router_logits,  static_cast<size_t>(C) * HY41_ROUTED_EXPERTS * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->topk_ids,       static_cast<size_t>(C) * HY41_EXPERTS_PER_TOK * sizeof(int32_t), &sc_bytes);
    ok = ok && dalloc(&w->topk_weights,   static_cast<size_t>(C) * HY41_EXPERTS_PER_TOK * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->routed_in,      static_cast<size_t>(C) * HY41_ROUTED_LATENT_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->moe_inter,      static_cast<size_t>(C) * HY41_EXPERTS_PER_TOK * HY41_MOE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->routed_lat,     static_cast<size_t>(C) * HY41_ROUTED_LATENT_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->routed_out,     static_cast<size_t>(C) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->shared_g,       static_cast<size_t>(C) * HY41_MOE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->shared_u,       static_cast<size_t>(C) * HY41_MOE_INTERMEDIATE_SIZE * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->shared_out,     static_cast<size_t>(C) * HY41_HIDDEN_SIZE * sizeof(float), &sc_bytes);

    ok = ok && dalloc(&w->final_h,        static_cast<size_t>(HY41_HIDDEN_SIZE) * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->logits_dev,     static_cast<size_t>(w->vocab_size) * sizeof(float), &sc_bytes);
    ok = ok && dalloc(&w->argmax_id_dev,  sizeof(uint32_t), &sc_bytes);
    ok = ok && dalloc(&w->argmax_val_dev, sizeof(float), &sc_bytes);

    w->scratch_gpu_bytes = sc_bytes;
    if (!ok) return set_err(error, error_size, "GPU scratch allocation failed");
    return true;
}

static bool load_pack_into_gpu_arena(const hy41_pack_file *pack,
                                     uint8_t             **out_arena,
                                     uint64_t             *out_bytes,
                                     std::vector<uint64_t> &out_offsets,
                                     char                 *error,
                                     size_t                error_size)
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
        /* Advise OS not to pin streamed weight pages in page cache. */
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

static bool gather_engram_layer_to_host(hy41_worker *w,
                                        uint32_t     el,
                                        uint32_t     T,
                                        uint64_t    *out_rows_read,
                                        char        *error,
                                        size_t       error_size)
{
    const uint32_t rb = w->engram_row_bytes;
    const uint32_t total_slots = T * HY41_ENGRAM_COLS_PER_LAYER;
    uint64_t n_valid_reads = 0u;

    /* Fill valid masks first. */
    for (uint32_t t = 0u; t < T; ++t) {
        const int64_t *hrow = w->engram_hash_host +
                              (static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER;
        uint8_t any = 0u;
        for (uint32_t c = 0u; c < HY41_ENGRAM_COLS_PER_LAYER; ++c) {
            const uint8_t ok = (hrow[c] >= 0) ? 1u : 0u;
            w->engram_valid_host[t * HY41_ENGRAM_COLS_PER_LAYER + c] = ok;
            any |= ok;
        }
        w->engram_tok_valid_host[t] = any;
    }

    /* Synthetic in-memory table path (weight-free testing). */
    if (w->synthetic) {
        for (uint32_t s = 0u; s < total_slots; ++s) {
            if (!w->engram_valid_host[s]) continue;
            const uint32_t t = s / HY41_ENGRAM_COLS_PER_LAYER;
            const uint32_t c = s % HY41_ENGRAM_COLS_PER_LAYER;
            const int64_t rid = w->engram_hash_host[(static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER + c];
            const uint32_t wrapped = static_cast<uint32_t>(rid % kSyntheticEngRows);
            memcpy(w->engram_rows_host + static_cast<size_t>(s) * rb,
                   w->synthetic_engram_table_host + static_cast<size_t>(wrapped) * HY41_ENGRAM_HEAD_DIM,
                   rb);
            n_valid_reads++;
        }
        if (out_rows_read) *out_rows_read += n_valid_reads;
        return true;
    }

    const uint64_t base_off = w->engram_table_off[el];
    const bool use_uring = (w->engram_ring != nullptr && w->engram_pack.direct_fd >= 0);

    if (use_uring) {
        /* Batched parallel O_DIRECT io_uring reads (up to 64 in flight in ONE syscall!). */
        struct pending_copy {
            uint32_t slot;
            uint32_t in_buf_off;
            uint16_t buf_idx;
        };
        pending_copy pending[kEngramIoBatchSlots];
        k3_io_request reqs[kEngramIoBatchSlots];
        k3_io_completion comps[kEngramIoBatchSlots];

        uint32_t cursor = 0u;
        while (cursor < total_slots) {
            uint16_t batch = 0u;
            while (cursor < total_slots && batch < kEngramIoBatchSlots) {
                const uint32_t s = cursor++;
                if (!w->engram_valid_host[s]) continue;
                const uint32_t t = s / HY41_ENGRAM_COLS_PER_LAYER;
                const uint32_t c = s % HY41_ENGRAM_COLS_PER_LAYER;
                const int64_t rid = w->engram_hash_host[(static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER + c];
                const uint64_t foff = base_off + static_cast<uint64_t>(rid) * rb;
                const uint64_t aoff = foff & ~UINT64_C(4095);
                const uint32_t diff = static_cast<uint32_t>(foff - aoff);
                const uint32_t alen = static_cast<uint32_t>(align_up_u64(diff + rb, 4096u));
                reqs[batch] = { w->engram_pack.direct_fd, aoff, alen, batch, batch };
                pending[batch] = { s, diff, batch };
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
                    const pending_copy &pc = pending[bi];
                    memcpy(w->engram_rows_host + static_cast<size_t>(pc.slot) * rb,
                           w->engram_io_buf + static_cast<size_t>(pc.buf_idx) * kEngramIoSlotBytes + pc.in_buf_off,
                           rb);
                    n_valid_reads++;
                    reaped++;
                }
            }
        }
    } else {
        /* Buffered pread fallback. */
        for (uint32_t s = 0u; s < total_slots; ++s) {
            if (!w->engram_valid_host[s]) continue;
            const uint32_t t = s / HY41_ENGRAM_COLS_PER_LAYER;
            const uint32_t c = s % HY41_ENGRAM_COLS_PER_LAYER;
            const int64_t rid = w->engram_hash_host[(static_cast<size_t>(t) * HY41_ENGRAM_LAYER_COUNT + el) * HY41_ENGRAM_COLS_PER_LAYER + c];
            const uint64_t foff = base_off + static_cast<uint64_t>(rid) * rb;
            if (!pread_exact(w->engram_pack.fd, w->engram_rows_host + static_cast<size_t>(s) * rb, rb, foff)) {
                return set_err(error, error_size, "engram pread failed at layer %u row %" PRId64, el, rid);
            }
            n_valid_reads++;
        }
    }

    if (out_rows_read) *out_rows_read += n_valid_reads;
    return true;
}

extern "C" {

void hy41_worker_config_init(hy41_worker_config *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    cfg->max_context      = kDefaultMaxContext;
    cfg->chunk_size       = kDefaultChunkSize;
    cfg->engram_direct_io = true;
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
    w->chunk_size       = (cfg->chunk_size > 0u && cfg->chunk_size <= kMaxChunkSize) ? cfg->chunk_size : kDefaultChunkSize;
    w->engram_kq_eps    = cfg->engram_bf16_eps ? HY41_ENGRAM_BF16_EPS : HY41_ENGRAM_EPS;
    w->engram_direct_io = cfg->engram_direct_io;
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
    if (w->variant != HY41_VARIANT_INT4_NATIVE) {
        hy41_worker_destroy(w);
        return set_err(error, error_size, "hy41_worker currently requires native INT4 expert pack (Hy4.1-flash-INT4)");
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
    /* Read engram.token_map directly into host engram_meta before streaming static tensors. */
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

    /* 2. Open, validate, and stream 71.35 GiB experts.hy41 to GPU arena (100% resident!). */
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

    /* 3. Open 4-layer SSD Engram sidecar (zero RAM footprint!). */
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
            if (posix_memalign(reinterpret_cast<void **>(&w->engram_io_buf), 4096u,
                               kEngramIoBatchSlots * kEngramIoSlotBytes) == 0) {
                struct iovec iovs[kEngramIoBatchSlots];
                for (uint32_t i = 0u; i < kEngramIoBatchSlots; ++i) {
                    iovs[i] = { w->engram_io_buf + static_cast<size_t>(i) * kEngramIoSlotBytes, kEngramIoSlotBytes };
                }
                char ring_err[128];
                if (!k3_io_uring_create(&w->engram_ring, iovs, kEngramIoBatchSlots, ring_err, sizeof ring_err)) {
                    w->engram_ring = nullptr; /* fall back cleanly to pread */
                }
            }
        }
    }

    if (!alloc_caches_and_scratch(w, error, error_size)) {
        hy41_worker_destroy(w);
        return false;
    }

    hy41_worker_reset(w);
    if (cfg->verbose) {
        fprintf(stderr,
                "[hy41] loaded %s: static=%.2f GiB experts=%.2f GiB kv=%.2f GiB scratch=%.2f MiB engram=%s(%s)\n",
                cfg->bundle_dir,
                static_cast<double>(w->static_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(w->experts_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(w->kv_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(w->scratch_gpu_bytes) / (1024.0 * 1024.0),
                w->engram_enabled ? (w->engram_q8_0 ? "q8_0" : "bf16") : "disabled",
                (w->engram_ring && w->engram_pack.direct_fd >= 0) ? "O_DIRECT+io_uring" : "pread");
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
    if (!out) return set_err(error, error_size, "invalid synthetic args");
    *out = nullptr;

    hy41_worker *w = static_cast<hy41_worker *>(calloc(1u, sizeof *w));
    if (!w) return set_err(error, error_size, "OOM");
    w->synthetic        = true;
    w->variant          = HY41_VARIANT_INT4_NATIVE;
    w->fp8_attn         = true;
    w->engram_enabled   = true;
    w->engram_q8_0      = false;
    w->engram_row_bytes = HY41_ENGRAM_BF16_ROW_BYTES;
    w->engram_kq_eps    = HY41_ENGRAM_EPS;
    w->vocab_size       = kSyntheticVocab;
    w->max_context      = max_context ? max_context : 2048u;
    w->chunk_size       = (chunk_size > 0u && chunk_size <= kMaxChunkSize) ? chunk_size : 32u;
    if (hipStreamCreate(&w->stream) != hipSuccess) { free(w); return set_err(error, error_size, "hipStreamCreate failed"); }

    hy41_engram_meta_init_defaults(&w->engram_meta);
    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        w->engram_meta.multipliers[el][0] = UINT64_C(62742304940187) + el * 2u;
        w->engram_meta.multipliers[el][1] = UINT64_C(30423196829293) + el * 2u;
        w->engram_meta.multipliers[el][2] = UINT64_C(18572685455693) + el * 2u;
    }

    /* Allocate ONE shared set of realistic weights (1 DSA template + 1 SWA template + 1 Dense + 1 MoE + 1 Engram + globals)
     * so all 42 layers execute full real geometry in < 2.2 GiB GPU RAM (and all 512 experts backed cleanly)! */
    struct syn_slot { const void **dst; uint64_t bytes; uint64_t off; int kind; };
    /* kind: 0=bf16_small, 1=bf16_ones, 2=fp8, 3=f32_zero, 5=bf16_scale, 6=f32_small, 7=f32_ones, 8=f32_scale */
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

    /* L0 BF16 DSA */
    add_slot(&t_qb_bf16, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_QK_HEAD_DIM) * HY41_Q_LORA_RANK * 2u, 0);
    add_slot(&t_lg_bf16, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_V_HEAD_DIM) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_op_bf16, static_cast<uint64_t>(HY41_HIDDEN_SIZE) * (HY41_DSA_HEADS * HY41_V_HEAD_DIM) * 2u, 0);

    /* DSA FP8 + kv_b */
    add_slot(&t_qb_dsa,  static_cast<uint64_t>(HY41_DSA_HEADS * HY41_QK_HEAD_DIM) * HY41_Q_LORA_RANK, 2);
    add_slot(&t_qbs_dsa, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_QK_HEAD_DIM / 128u) * (HY41_Q_LORA_RANK / 128u) * 2u, 5);
    add_slot(&t_lg_dsa,  static_cast<uint64_t>(HY41_DSA_HEADS * HY41_V_HEAD_DIM) * HY41_HIDDEN_SIZE, 2);
    add_slot(&t_lgs_dsa, static_cast<uint64_t>(HY41_DSA_HEADS * HY41_V_HEAD_DIM / 128u) * (HY41_HIDDEN_SIZE / 128u) * 2u, 5);
    add_slot(&t_op_dsa,  static_cast<uint64_t>(HY41_HIDDEN_SIZE) * (HY41_DSA_HEADS * HY41_V_HEAD_DIM), 2);
    add_slot(&t_ops_dsa, static_cast<uint64_t>(HY41_HIDDEN_SIZE / 128u) * (HY41_DSA_HEADS * HY41_V_HEAD_DIM / 128u) * 2u, 5);
    add_slot(&t_kvb_dsa, static_cast<uint64_t>(HY41_DSA_HEADS * 448u) * HY41_KV_LORA_RANK * 2u, 0);
    add_slot(&t_sink_dsa, HY41_DSA_HEADS * 4u, 6);

    /* SWA FP8 + kv_b */
    add_slot(&t_qb_swa,  static_cast<uint64_t>(HY41_SWA_HEADS * HY41_QK_HEAD_DIM) * HY41_Q_LORA_RANK, 2);
    add_slot(&t_qbs_swa, static_cast<uint64_t>(HY41_SWA_HEADS * HY41_QK_HEAD_DIM / 128u) * (HY41_Q_LORA_RANK / 128u) * 2u, 5);
    add_slot(&t_lg_swa,  static_cast<uint64_t>(HY41_SWA_HEADS * HY41_V_HEAD_DIM) * HY41_HIDDEN_SIZE, 2);
    add_slot(&t_lgs_swa, static_cast<uint64_t>(HY41_SWA_HEADS * HY41_V_HEAD_DIM / 128u) * (HY41_HIDDEN_SIZE / 128u) * 2u, 5);
    add_slot(&t_op_swa,  static_cast<uint64_t>(HY41_HIDDEN_SIZE) * (HY41_SWA_HEADS * HY41_V_HEAD_DIM), 2);
    add_slot(&t_ops_swa, static_cast<uint64_t>(HY41_HIDDEN_SIZE / 128u) * (HY41_SWA_HEADS * HY41_V_HEAD_DIM / 128u) * 2u, 5);
    add_slot(&t_kvb_swa, static_cast<uint64_t>(HY41_SWA_HEADS * 448u) * HY41_KV_LORA_RANK * 2u, 0);
    add_slot(&t_sink_swa, HY41_SWA_HEADS * 4u, 6);

    /* IndexPool */
    add_slot(&t_iq,      static_cast<uint64_t>(HY41_INDEX_Q_DIM) * HY41_Q_LORA_RANK * 2u, 0);
    add_slot(&t_ihw,     static_cast<uint64_t>(HY41_INDEX_HEADS) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_itk,     static_cast<uint64_t>(HY41_INDEX_HEAD_DIM) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_itkn,    HY41_INDEX_HEAD_DIM * 2u, 1);
    add_slot(&t_ikv,     static_cast<uint64_t>(HY41_INDEX_HEAD_DIM) * HY41_INDEX_HEAD_DIM * 4u, 6);
    add_slot(&t_ikg,     static_cast<uint64_t>(HY41_INDEX_HEAD_DIM) * HY41_INDEX_HEAD_DIM * 4u, 6);
    add_slot(&t_iape,    4u * HY41_INDEX_HEAD_DIM * 4u, 6);
    add_slot(&t_ikn,     HY41_INDEX_HEAD_DIM * 4u, 7);

    /* Dense L0 */
    add_slot(&t_dg,      static_cast<uint64_t>(HY41_DENSE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_du,      static_cast<uint64_t>(HY41_DENSE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_dd,      static_cast<uint64_t>(HY41_HIDDEN_SIZE) * HY41_DENSE_INTERMEDIATE_SIZE * 2u, 0);

    /* MoE spine */
    add_slot(&t_mg,      static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_mgb,     static_cast<uint64_t>(HY41_ROUTED_EXPERTS) * 4u, 3);
    add_slot(&t_mrd,     static_cast<uint64_t>(HY41_ROUTED_LATENT_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_mru,     static_cast<uint64_t>(HY41_HIDDEN_SIZE) * HY41_ROUTED_LATENT_SIZE * 2u, 0);
    add_slot(&t_msg,     static_cast<uint64_t>(HY41_MOE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_msu,     static_cast<uint64_t>(HY41_MOE_INTERMEDIATE_SIZE) * HY41_HIDDEN_SIZE * 2u, 0);
    add_slot(&t_msd,     static_cast<uint64_t>(HY41_HIDDEN_SIZE) * HY41_MOE_INTERMEDIATE_SIZE * 2u, 0);

    /* Engram spine */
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
            /* FP8 E4M3FN small values (~ +/- 0.5..1.5) */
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

    /* 1 shared 512-expert layer of INT4 weights (1.74 GiB) backing all 41 MoE layers! */
    const uint64_t gup_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_GATE_UP_PACKED_BYTES;
    const uint64_t gus_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_GATE_UP_SCALE_BYTES;
    const uint64_t dnp_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_DOWN_PACKED_BYTES;
    const uint64_t dns_b = HY41_ROUTED_EXPERTS * HY41_INT4_EXPERT_DOWN_SCALE_BYTES;
    const uint64_t e_tot = gup_b + gus_b + dnp_b + dns_b;
    if (hipMalloc(reinterpret_cast<void **>(&w->experts_arena), static_cast<size_t>(e_tot)) != hipSuccess) {
        hy41_worker_destroy(w);
        return set_err(error, error_size, "synthetic experts arena alloc failed");
    }
    /* Fill packed INT4 nibbles with 0x97979797 (+1/-1 alternating) and scales with 0.005 BF16! */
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

    /* Compact host Engram table (256 rows x 96 BF16). */
    w->synthetic_engram_table_host = static_cast<uint16_t *>(malloc(kSyntheticEngRows * HY41_ENGRAM_HEAD_DIM * 2u));
    if (!w->synthetic_engram_table_host) { hy41_worker_destroy(w); return set_err(error, error_size, "OOM"); }
    for (size_t i = 0u; i < kSyntheticEngRows * HY41_ENGRAM_HEAD_DIM; ++i) {
        w->synthetic_engram_table_host[i] = host_f32_to_bf16(next_f());
    }

    if (!alloc_caches_and_scratch(w, error, error_size)) {
        hy41_worker_destroy(w);
        return false;
    }

    hy41_worker_reset(w);
    *out = w;
    return true;
}

void hy41_worker_destroy(hy41_worker *w)
{
    if (!w) return;
    if (w->stream) (void)hipStreamSynchronize(w->stream);
    if (w->engram_ring) k3_io_uring_destroy(w->engram_ring);
    free(w->engram_io_buf);
    if (w->engram_pack_open) hy41_pack_close(&w->engram_pack);
    free(w->synthetic_engram_table_host);
    free(w->engram_hash_host);

    auto hfree = [](void *p) { if (p) (void)hipHostFree(p); };
    auto dfree = [](void *p) { if (p) (void)hipFree(p); };

    hfree(w->tok_ids_host); hfree(w->pos_host);
    hfree(w->engram_rows_host); hfree(w->engram_valid_host); hfree(w->engram_tok_valid_host);

    for (uint32_t s = 0u; s < HY41_DSA_LAYER_COUNT; ++s) {
        dfree(w->dsa_kv_cache[s]); dfree(w->dsa_indexpool_cache[s]); dfree(w->dsa_indexpool_carry[s]);
    }
    for (uint32_t s = 0u; s < HY41_SWA_LAYER_COUNT; ++s) dfree(w->swa_kv_cache[s]);

    dfree(w->inpL); dfree(w->cur); dfree(w->hc_post); dfree(w->engram_normed); dfree(w->engram_kv);
    dfree(w->qr); dfree(w->q_full); dfree(w->q_absorbed); dfree(w->kv_raw);
    dfree(w->attn_latent); dfree(w->attn_v); dfree(w->attn_gate); dfree(w->attn_o);
    dfree(w->idx_tk); dfree(w->idx_groups_f32); dfree(w->idx_first_pos);
    dfree(w->idx_iq); dfree(w->idx_hw); dfree(w->idx_scores); dfree(w->idx_topk);
    dfree(w->dense_g); dfree(w->dense_u); dfree(w->router_logits);
    dfree(w->topk_ids); dfree(w->topk_weights); dfree(w->routed_in); dfree(w->moe_inter);
    dfree(w->routed_lat); dfree(w->routed_out); dfree(w->shared_g); dfree(w->shared_u); dfree(w->shared_out);
    dfree(w->final_h); dfree(w->logits_dev); dfree(w->argmax_id_dev); dfree(w->argmax_val_dev);
    dfree(w->experts_arena); dfree(w->static_arena);
    if (w->stream) (void)hipStreamDestroy(w->stream);
    free(w);
}

void hy41_worker_reset(hy41_worker *w)
{
    if (!w) return;
    w->seq_pos        = 0u;
    w->engram_prev[0] = w->engram_meta.pad_id;
    w->engram_prev[1] = w->engram_meta.pad_id;
    for (uint32_t s = 0u; s < HY41_DSA_LAYER_COUNT; ++s) {
        if (w->dsa_indexpool_carry[s]) {
            (void)hipMemsetAsync(w->dsa_indexpool_carry[s], 0, 4u * HY41_INDEX_HEAD_DIM * sizeof(float), w->stream);
        }
    }
}

void hy41_worker_get_info(const hy41_worker *w, hy41_worker_info *info)
{
    if (!w || !info) return;
    memset(info, 0, sizeof *info);
    info->variant                = w->variant;
    info->engram_enabled         = w->engram_enabled;
    info->engram_q8_0            = w->engram_q8_0;
    info->engram_using_direct_io = (w->engram_ring != nullptr && w->engram_pack.direct_fd >= 0);
    info->max_context            = w->max_context;
    info->chunk_size             = w->chunk_size;
    info->seq_pos                = w->seq_pos;
    info->static_gpu_bytes       = w->static_arena_bytes;
    info->experts_gpu_bytes      = w->experts_arena_bytes;
    info->kv_gpu_bytes           = w->kv_gpu_bytes;
    info->scratch_gpu_bytes      = w->scratch_gpu_bytes;
}

static bool forward_chunk(hy41_worker *w,
                          const uint32_t *tokens,
                          uint32_t        T,
                          bool            compute_last_logits,
                          double         *io_ms_acc,
                          uint64_t       *engram_rows_acc,
                          char           *error,
                          size_t          error_size)
{
    const uint32_t pos0 = w->seq_pos;
    if (pos0 + T > w->max_context) {
        return set_err(error, error_size, "context overflow (%u + %u > max_context %u)", pos0, T, w->max_context);
    }

    for (uint32_t t = 0u; t < T; ++t) {
        w->tok_ids_host[t] = (tokens[t] < w->vocab_size) ? tokens[t] : 0u;
        w->pos_host[t]     = static_cast<int32_t>(pos0 + t);
    }
    if (w->engram_enabled) {
        uint32_t next_prev[2];
        hy41_engram_hash_batch(&w->engram_meta, tokens, nullptr, pos0, T, w->engram_prev, w->engram_hash_host, next_prev);
        w->engram_prev[0] = next_prev[0];
        w->engram_prev[1] = next_prev[1];
    }

    hipStream_t s = w->stream;

    /* 1. Token embeddings -> 4-stream iHC state inpL[T, 4, 3072]. */
    if (!hy41_rocm_ihc_init_embed_f32(w->inpL, w->embed_tokens, w->tok_ids_dev, T, HY41_HIDDEN_SIZE, s)) {
        return set_err(error, error_size, "ihc_init_embed failed");
    }

    /* 2. Run all 42 transformer layers! */
    const float kq_scale = 1.0f / sqrtf(static_cast<float>(HY41_QK_HEAD_DIM));
    const uint32_t end_groups = (pos0 + T) >> 2u;

    for (uint32_t l = 0u; l < HY41_LAYER_COUNT; ++l) {
        const hy41_layer_weights &lw = w->layers[l];

        /* 2a. Optional 4-layer SSD Engram (layers 1, 11, 21, 31) before attention iHC pre. */
        const int32_t eslot = hy41_layer_engram_slot(l);
        if (w->engram_enabled && eslot >= 0) {
            /* Synchronize before overwriting host-mapped engram staging buffer! */
            if (hipStreamSynchronize(s) != hipSuccess) return set_err(error, error_size, "stream sync before engram failed");
            const double t0 = now_ms();
            if (!gather_engram_layer_to_host(w, static_cast<uint32_t>(eslot), T, engram_rows_acc, error, error_size)) {
                return false;
            }
            if (io_ms_acc) *io_ms_acc += (now_ms() - t0);

            if (!hy41_rocm_engram_lookup_norm_f32(w->engram_normed, w->engram_rows_dev, w->engram_valid_dev,
                                                  lw.engram_lookup_gamma, T, w->engram_q8_0, HY41_ENGRAM_EPS, s) ||
                !hy41_rocm_bf16_matmul_f32(w->engram_kv, lw.engram_kv_proj_w, lw.engram_kv_proj_b,
                                           w->engram_normed, T, HY41_ENGRAM_KV_OUT_DIM, HY41_ENGRAM_FLAT_DIM, false, s) ||
                !hy41_rocm_engram_combine_inplace_f32(w->inpL, w->engram_kv, w->engram_tok_valid_dev,
                                                      lw.engram_norm_key, lw.engram_norm_query,
                                                      lw.engram_pre_gamma, lw.engram_per_hc_scales,
                                                      T, HY41_HIDDEN_SIZE, w->engram_kq_eps, HY41_ENGRAM_EPS, s)) {
                return set_err(error, error_size, "engram GPU ops failed at layer %u", l);
            }
        }

        /* 2b. Attention iHC pre + input_layernorm -> cur[T, 3072], hc_post[T, 4]. */
        if (!hy41_rocm_ihc_pre_f32(w->cur, w->hc_post, w->inpL, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                   lw.input_layernorm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS,
                                   HY41_HC_MAGNITUDE, HY41_HC_EPS, s)) {
            return set_err(error, error_size, "ihc_pre(attn) failed at layer %u", l);
        }

        /* 2c. Gated MLA (32-head Sparse DSA + IndexPool vs 64-head SWA-512). */
        const bool is_dsa = hy41_layer_is_dsa(l);
        const uint32_t nh = hy41_layer_num_heads(l);
        const float theta = hy41_layer_rope_theta(l);
        const int32_t dsa_slot = hy41_layer_dsa_slot(l);
        const int32_t swa_slot = hy41_layer_swa_slot(l);
        uint16_t *kv_cache = is_dsa ? w->dsa_kv_cache[dsa_slot] : w->swa_kv_cache[swa_slot];
        const uint32_t kv_cap = is_dsa ? w->max_context : w->swa_ring_cap;

        if (!hy41_rocm_bf16_matmul_f32(w->qr, lw.q_a_proj, nullptr, w->cur, T, HY41_Q_LORA_RANK, HY41_HIDDEN_SIZE, false, s) ||
            !hy41_rocm_rmsnorm_f32(w->qr, w->qr, lw.q_a_layernorm, T, HY41_Q_LORA_RANK, HY41_RMS_NORM_EPS, s) ||
            !linear_f32(w->q_full, lw.q_b_proj, w->qr, T, nh * HY41_QK_HEAD_DIM, HY41_Q_LORA_RANK, s) ||
            !hy41_rocm_rope_interleaved_inplace_f32(w->q_full, w->pos_dev, nullptr, static_cast<int32_t>(pos0),
                                                    T, nh, HY41_QK_HEAD_DIM, HY41_QK_ROPE_HEAD_DIM, theta, s) ||
            !hy41_rocm_bf16_matmul_f32(w->kv_raw, lw.kv_a_proj_with_mqa, nullptr, w->cur, T, HY41_KV_CACHE_DIM, HY41_HIDDEN_SIZE, false, s) ||
            !hy41_rocm_mla_write_kv_f16(kv_cache, w->kv_raw, lw.kv_a_layernorm, w->pos_dev, nullptr,
                                        static_cast<int32_t>(pos0), T, kv_cap, !is_dsa, HY41_RMS_NORM_EPS, theta, s) ||
            !hy41_rocm_mla_absorb_q_f32(w->q_absorbed, w->q_full, lw.kv_b_proj, T, nh, s)) {
            return set_err(error, error_size, "MLA Q/KV prep failed at layer %u", l);
        }

        if (is_dsa) {
            /* Update IndexPool pooled keys for any 4-token groups completed in [pos0 .. pos0+T). */
            const uint32_t first_g = pos0 >> 2u;
            const uint32_t n_emit  = (end_groups > first_g) ? (end_groups - first_g) : 0u;
            if (!hy41_rocm_bf16_matmul_f32(w->idx_tk, lw.idx_token_key_proj, nullptr, w->cur, T, HY41_INDEX_HEAD_DIM, HY41_HIDDEN_SIZE, false, s) ||
                !hy41_rocm_rmsnorm_f32(w->idx_tk, w->idx_tk, lw.idx_token_key_norm, T, HY41_INDEX_HEAD_DIM, HY41_RMS_NORM_EPS, s) ||
                !hy41_rocm_indexpool_assemble_groups_f32(w->idx_groups_f32, w->idx_first_pos,
                                                         w->dsa_indexpool_carry[dsa_slot], w->idx_tk, pos0, T, s)) {
                return set_err(error, error_size, "IndexPool key update failed at layer %u", l);
            }
            if (n_emit > 0u) {
                uint16_t *dst_pool = w->dsa_indexpool_cache[dsa_slot] + static_cast<size_t>(first_g) * HY41_INDEX_HEAD_DIM;
                if (!hy41_rocm_indexpool_pool_groups_f32(dst_pool, w->idx_groups_f32, lw.idx_key_val_proj,
                                                         lw.idx_key_gate_proj, lw.idx_intra_group_ape, lw.idx_key_norm,
                                                         w->idx_first_pos, n_emit, HY41_RMS_NORM_EPS, theta, s)) {
                    return set_err(error, error_size, "IndexPool pool_groups failed at layer %u", l);
                }
            }
            /* Compute IndexPool queries & head weights, then select top-2048 tokens! */
            if (!hy41_rocm_bf16_matmul_f32(w->idx_iq, lw.idx_query_proj, nullptr, w->qr, T, HY41_INDEX_Q_DIM, HY41_Q_LORA_RANK, false, s) ||
                !hy41_rocm_rope_interleaved_inplace_f32(w->idx_iq, w->pos_dev, nullptr, static_cast<int32_t>(pos0),
                                                        T, HY41_INDEX_HEADS, HY41_INDEX_HEAD_DIM, HY41_INDEX_ROPE_DIM, theta, s) ||
                !hy41_rocm_bf16_matmul_f32(w->idx_hw, lw.idx_head_weight_proj, nullptr, w->cur, T, HY41_INDEX_HEADS, HY41_HIDDEN_SIZE, true, s) ||
                !hy41_rocm_indexpool_select_f32(w->idx_topk, w->idx_scores, w->idx_iq, w->idx_hw,
                                                w->dsa_indexpool_cache[dsa_slot], w->pos_dev,
                                                T, end_groups, HY41_INDEX_TOP_K, s) ||
                !hy41_rocm_mla_attn_latent_f32(w->attn_latent, w->q_absorbed, kv_cache, lw.learnable_sink_param,
                                               w->pos_dev, w->idx_topk, T, nh, kv_cap, HY41_INDEX_TOP_K, 0u, false, kq_scale, s)) {
                return set_err(error, error_size, "DSA IndexPool/MLA failed at layer %u", l);
            }
        } else {
            if (!hy41_rocm_mla_attn_latent_f32(w->attn_latent, w->q_absorbed, kv_cache, lw.learnable_sink_param,
                                               w->pos_dev, nullptr, T, nh, kv_cap, 0u, HY41_SWA_WINDOW, true, kq_scale, s)) {
                return set_err(error, error_size, "SWA MLA failed at layer %u", l);
            }
        }

        /* Unabsorb V -> elementwise sigmoid(linear_gate) -> o_proj -> post_proj_norm -> iHC post. */
        if (!hy41_rocm_mla_unabsorb_v_f32(w->attn_v, w->attn_latent, lw.kv_b_proj, T, nh, s) ||
            !linear_f32(w->attn_gate, lw.linear_gate, w->cur, T, nh * HY41_V_HEAD_DIM, HY41_HIDDEN_SIZE, s) ||
            !hy41_rocm_sigmoid_mul_f32(w->attn_v, w->attn_v, w->attn_gate, static_cast<uint64_t>(T) * nh * HY41_V_HEAD_DIM, s) ||
            !linear_f32(w->attn_o, lw.o_proj, w->attn_v, T, HY41_HIDDEN_SIZE, nh * HY41_V_HEAD_DIM, s) ||
            !hy41_rocm_rmsnorm_f32(w->attn_o, w->attn_o, lw.post_proj_norm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s) ||
            !hy41_rocm_ihc_post_f32(w->inpL, w->inpL, w->attn_o, w->hc_post, T, HY41_HIDDEN_SIZE, s)) {
            return set_err(error, error_size, "MLA gate/out/iHC post failed at layer %u", l);
        }

        /* 2d. MLP iHC pre + post_attention_layernorm -> cur[T, 3072], hc_post[T, 4]. */
        if (!hy41_rocm_ihc_pre_f32(w->cur, w->hc_post, w->inpL, lw.hc_mlp_fn, lw.hc_mlp_scale, lw.hc_mlp_base,
                                   lw.post_attention_layernorm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS,
                                   HY41_HC_MAGNITUDE, HY41_HC_EPS, s)) {
            return set_err(error, error_size, "ihc_pre(mlp) failed at layer %u", l);
        }

        /* 2e. Dense L0 vs LatentMoE L1..41 + sandwich norm + iHC post. */
        if (hy41_layer_is_dense(l)) {
            if (!hy41_rocm_bf16_matmul_f32(w->dense_g, lw.dense_gate_proj, nullptr, w->cur, T, HY41_DENSE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, false, s) ||
                !hy41_rocm_bf16_matmul_f32(w->dense_u, lw.dense_up_proj,   nullptr, w->cur, T, HY41_DENSE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, false, s) ||
                !hy41_rocm_swiglu_f32(w->dense_g, w->dense_g, w->dense_u, static_cast<uint64_t>(T) * HY41_DENSE_INTERMEDIATE_SIZE, s) ||
                !hy41_rocm_bf16_matmul_f32(w->attn_o, lw.dense_down_proj, nullptr, w->dense_g, T, HY41_HIDDEN_SIZE, HY41_DENSE_INTERMEDIATE_SIZE, false, s) ||
                !hy41_rocm_rmsnorm_f32(w->attn_o, w->attn_o, lw.dense_post_fc2_norm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s)) {
                return set_err(error, error_size, "Dense L0 MLP failed");
            }
        } else {
            if (!hy41_rocm_bf16_matmul_f32(w->router_logits, lw.moe_gate_weight, nullptr, w->cur, T, HY41_ROUTED_EXPERTS, HY41_HIDDEN_SIZE, true, s) ||
                !hy41_rocm_moe_topk_router_f32(w->topk_ids, w->topk_weights, w->router_logits, lw.moe_gate_bias_f32,
                                               T, HY41_ROUTED_EXPERTS, HY41_EXPERTS_PER_TOK, HY41_ROUTED_SCALING_FACTOR, s) ||
                !hy41_rocm_bf16_matmul_f32(w->routed_in, lw.moe_routed_down, nullptr, w->cur, T, HY41_ROUTED_LATENT_SIZE, HY41_HIDDEN_SIZE, false, s) ||
                !hy41_rocm_int4_latent_moe_f32(w->routed_lat, w->moe_inter,
                                               lw.moe_exp_gate_up_packed, lw.moe_exp_gate_up_scale,
                                               lw.moe_exp_down_packed, lw.moe_exp_down_scale,
                                               w->routed_in, w->topk_ids, w->topk_weights,
                                               T, HY41_EXPERTS_PER_TOK, HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE,
                                               HY41_SWIGLU_LIMIT, s) ||
                !hy41_rocm_bf16_matmul_f32(w->routed_out, lw.moe_routed_up, nullptr, w->routed_lat, T, HY41_HIDDEN_SIZE, HY41_ROUTED_LATENT_SIZE, false, s) ||
                /* Shared expert (full H=3072, unclamped SwiGLU) */
                !hy41_rocm_bf16_matmul_f32(w->shared_g, lw.moe_shared_gate, nullptr, w->cur, T, HY41_MOE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, false, s) ||
                !hy41_rocm_bf16_matmul_f32(w->shared_u, lw.moe_shared_up,   nullptr, w->cur, T, HY41_MOE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, false, s) ||
                !hy41_rocm_swiglu_f32(w->shared_g, w->shared_g, w->shared_u, static_cast<uint64_t>(T) * HY41_MOE_INTERMEDIATE_SIZE, s) ||
                !hy41_rocm_bf16_matmul_f32(w->shared_out, lw.moe_shared_down, nullptr, w->shared_g, T, HY41_HIDDEN_SIZE, HY41_MOE_INTERMEDIATE_SIZE, false, s) ||
                !hy41_rocm_add_inplace_f32(w->routed_out, w->shared_out, static_cast<uint64_t>(T) * HY41_HIDDEN_SIZE, s) ||
                !hy41_rocm_rmsnorm_f32(w->attn_o, w->routed_out, lw.moe_combine_norm, T, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, s)) {
                return set_err(error, error_size, "LatentMoE failed at layer %u", l);
            }
        }

        if (!hy41_rocm_ihc_post_f32(w->inpL, w->inpL, w->attn_o, w->hc_post, T, HY41_HIDDEN_SIZE, s)) {
            return set_err(error, error_size, "ihc_post(mlp) failed at layer %u", l);
        }
    }

    /* 3. Final iHC head + final RMSNorm + exact FP32 lm_head logits on the LAST token only! */
    if (compute_last_logits) {
        const float *last_inpL = w->inpL + static_cast<size_t>(T - 1u) * HY41_HC_DIM;
        if (!hy41_rocm_ihc_head_f32(w->final_h, last_inpL, w->hc_head_fn, w->hc_head_scale, w->hc_head_base,
                                    w->final_norm, 1u, HY41_HIDDEN_SIZE, HY41_RMS_NORM_EPS, HY41_HC_EPS, s) ||
            !hy41_rocm_bf16_matmul_f32(w->logits_dev, w->lm_head, nullptr, w->final_h, 1u, w->vocab_size, HY41_HIDDEN_SIZE, true, s) ||
            !hy41_rocm_argmax_batch_f32(w->argmax_id_dev, w->argmax_val_dev, w->logits_dev, 1u, w->vocab_size, s)) {
            return set_err(error, error_size, "final head / lm_head / argmax failed");
        }
    }

    w->seq_pos += T;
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
    if (!w || !tokens || token_count == 0u) return set_err(error, error_size, "invalid forward args");
    const double t_start = now_ms();
    double io_ms = 0.0;
    uint64_t engram_rows = 0u;
    const bool want_logits = (out_logits_last_opt != nullptr || out_argmax_id_opt != nullptr || out_argmax_val_opt != nullptr);

    uint32_t done = 0u;
    while (done < token_count) {
        const uint32_t T = (token_count - done > w->chunk_size) ? w->chunk_size : (token_count - done);
        const bool is_last = (done + T == token_count);
        if (!forward_chunk(w, tokens + done, T, want_logits && is_last, &io_ms, &engram_rows, error, error_size)) {
            return false;
        }
        /* Synchronize between chunks so host-mapped tok_ids/pos buffers are safe to reuse. */
        if (!is_last && hipStreamSynchronize(w->stream) != hipSuccess) {
            return set_err(error, error_size, "stream sync between chunks failed");
        }
        done += T;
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

} /* extern "C" */

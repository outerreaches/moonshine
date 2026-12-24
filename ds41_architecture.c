#include "ds41_architecture.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (!error || error_size == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

uint32_t ds41_layer_compress_ratio(uint32_t layer)
{
    if (layer >= DS41_LAYER_COUNT) return 0u;
    if (layer < 2u) return 0u;
    if (layer < 20u) return 2u;
    return 1u;
}

bool ds41_layer_is_kv_source(uint32_t layer)
{
    return layer == 2u || layer == 8u || layer == 14u || layer == 20u;
}

bool ds41_layer_has_comp_gate(uint32_t layer)
{
    return layer == 2u || layer == 8u || layer == 14u;
}

int32_t ds41_layer_kv_source(uint32_t layer)
{
    if (layer < 2u || layer >= DS41_LAYER_COUNT) return -1;
    if (layer < 8u) return 2;
    if (layer < 14u) return 8;
    if (layer < 20u) return 14;
    return 20;
}

int32_t ds41_layer_kv_source_slot(uint32_t layer)
{
    switch (layer) {
    case 2u:  return 0;
    case 8u:  return 1;
    case 14u: return 2;
    case 20u: return 3;
    default:  return -1;
    }
}

bool ds41_layer_is_index_source(uint32_t layer)
{
    return layer == 2u || layer == 8u || layer == 14u || layer == 20u ||
           layer == 24u || layer == 28u || layer == 32u || layer == 36u;
}

int32_t ds41_layer_topk_source(uint32_t layer)
{
    if (layer < 2u || layer >= DS41_LAYER_COUNT) return -1;
    if (layer < 8u) return 2;
    if (layer < 14u) return 8;
    if (layer < 20u) return 14;
    if (layer < 24u) return 20;
    if (layer < 28u) return 24;
    if (layer < 32u) return 28;
    if (layer < 36u) return 32;
    return 36;
}

int32_t ds41_layer_engram_index(uint32_t layer)
{
    if (layer == 1u) return 0;
    if (layer == 14u) return 1;
    return -1;
}

static bool expect_tensor(const nc5f_gguf_tensor *t,
                          uint32_t                type,
                          uint32_t                nd,
                          uint64_t                d0,
                          uint64_t                d1,
                          uint64_t                d2)
{
    if (!t || t->ggml_type != type || t->n_dims != nd) return false;
    if (t->ne[0] != d0) return false;
    if (nd >= 2u && t->ne[1] != d1) return false;
    if (nd >= 3u && t->ne[2] != d2) return false;
    uint64_t expected_bytes = nc5f_gguf_tensor_bytes(type, nd, t->ne);
    return expected_bytes != 0u && t->byte_length == expected_bytes;
}

bool ds41_architecture_validate_tensor(const nc5f_gguf_tensor *t)
{
    if (!t || !t->name) return false;
    const char *name = t->name;

    if (strcmp(name, "token_embd.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_HIDDEN_SIZE, DS41_VOCAB_SIZE, 1u);
    if (strcmp(name, "output.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_HIDDEN_SIZE, DS41_VOCAB_SIZE, 1u);
    if (strcmp(name, "output_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_HIDDEN_SIZE, 1u, 1u);

    if (strncmp(name, "blk.", 4u) != 0) return false;
    char *end = NULL;
    unsigned long layer_ul = strtoul(name + 4u, &end, 10);
    if (!end || end == name + 4u || *end != '.' || layer_ul >= DS41_LAYER_COUNT) return false;
    const uint32_t layer = (uint32_t)layer_ul;
    const char *sub = end + 1u;

    /* Common attention tensors (all 40 layers). */
    if (strcmp(sub, "attn_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_HIDDEN_SIZE, 1u, 1u);
    if (strcmp(sub, "attn_sinks.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_ATTN_Q_HEADS, 1u, 1u);
    if (strcmp(sub, "attn_q_a_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_ATTN_Q_LORA_RANK, 1u, 1u);
    if (strcmp(sub, "attn_kv_a_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_ATTN_HEAD_DIM, 1u, 1u);
    if (strcmp(sub, "attn_q_a.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_HIDDEN_SIZE, DS41_ATTN_Q_LORA_RANK, 1u);
    if (strcmp(sub, "attn_q_b.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_ATTN_Q_LORA_RANK, DS41_ATTN_Q_DIM, 1u);
    if (strcmp(sub, "attn_kv.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_HIDDEN_SIZE, DS41_ATTN_HEAD_DIM, 1u);
    if (strcmp(sub, "attn_output_a.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_ATTN_O_GROUP_DIM, DS41_ATTN_O_PROJ_DIM, 1u);
    if (strcmp(sub, "attn_output_b.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_ATTN_O_PROJ_DIM, DS41_HIDDEN_SIZE, 1u);

    /* 4-stream Sinkhorn HyperConnections (all 40 layers). */
    if (strcmp(sub, "hc_attn_fn.weight") == 0 || strcmp(sub, "hc_ffn_fn.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 2u, DS41_HC_DIM, DS41_HC_MIX_DIM, 1u);
    if (strcmp(sub, "hc_attn_base.weight") == 0 || strcmp(sub, "hc_ffn_base.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_HC_MIX_DIM, 1u, 1u);
    if (strcmp(sub, "hc_attn_scale.weight") == 0 || strcmp(sub, "hc_ffn_scale.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, 3u, 1u, 1u);

    /* FFN static & routed tensors (all 40 layers). */
    if (strcmp(sub, "ffn_norm.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_HIDDEN_SIZE, 1u, 1u);
    if (strcmp(sub, "ffn_gate_inp.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_HIDDEN_SIZE, DS41_ROUTED_EXPERTS_PER_LAYER, 1u);
    if (strcmp(sub, "exp_probs_b.bias") == 0 || strcmp(sub, "exp_probs_b_vl.bias") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_ROUTED_EXPERTS_PER_LAYER, 1u, 1u);
    if (strcmp(sub, "ffn_gate_shexp.weight") == 0 || strcmp(sub, "ffn_up_shexp.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_HIDDEN_SIZE, DS41_MOE_INTERMEDIATE_SIZE, 1u);
    if (strcmp(sub, "ffn_down_shexp.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, 1u);
    if (strcmp(sub, "ffn_gate_exps.weight") == 0 || strcmp(sub, "ffn_up_exps.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_MXFP4, 3u,
                             DS41_HIDDEN_SIZE, DS41_MOE_INTERMEDIATE_SIZE, DS41_ROUTED_EXPERTS_PER_LAYER);
    if (strcmp(sub, "ffn_down_exps.weight") == 0)
        return expect_tensor(t, NC5F_GGML_TYPE_MXFP4, 3u,
                             DS41_MOE_INTERMEDIATE_SIZE, DS41_HIDDEN_SIZE, DS41_ROUTED_EXPERTS_PER_LAYER);

    /* KV compressor & index key owner tensors (layers 2, 8, 14, 20). */
    if (ds41_layer_is_kv_source(layer)) {
        if (strcmp(sub, "attn_compressor_kv.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_HIDDEN_SIZE, DS41_ATTN_HEAD_DIM, 1u);
        if (strcmp(sub, "attn_compressor_norm.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_ATTN_HEAD_DIM, 1u, 1u);
        if (strcmp(sub, "attn_compressor_gate.weight") == 0)
            return ds41_layer_has_comp_gate(layer) &&
                   expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_HIDDEN_SIZE, DS41_ATTN_HEAD_DIM, 1u);
        if (strcmp(sub, "indexer.attn_k.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_ATTN_HEAD_DIM, DS41_INDEX_HEAD_DIM, 1u);
        if (strcmp(sub, "indexer.k_norm.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_F32, 1u, DS41_INDEX_HEAD_DIM, 1u, 1u);
    }

    /* Indexer query sources (layers 2, 8, 14, 20, 24, 28, 32, 36). */
    if (ds41_layer_is_index_source(layer)) {
        if (strcmp(sub, "indexer.attn_q_b.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_ATTN_Q_LORA_RANK, DS41_INDEX_Q_DIM, 1u);
        if (strcmp(sub, "indexer.proj.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_HIDDEN_SIZE, DS41_INDEX_HEADS, 1u);
    }

    /* Engram projection weights (layers 1 and 14; tables live in Shard 2). */
    if (ds41_layer_engram_index(layer) >= 0) {
        if (strcmp(sub, "engram_q.weight") == 0 || strcmp(sub, "engram_k.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_BF16, 2u, DS41_HIDDEN_SIZE, DS41_HC_MULT, 1u);
        if (strcmp(sub, "engram_wkv.weight") == 0)
            return expect_tensor(t, NC5F_GGML_TYPE_Q8_0, 2u, DS41_ENGRAM_FLAT_DIM, DS41_ENGRAM_WKV_OUT_DIM, 1u);
    }

    return false;
}

bool ds41_architecture_validate(const nc5f_gguf_model    *model,
                                ds41_architecture_report *report,
                                char                     *error,
                                size_t                    error_size)
{
    if (!model) {
        set_err(error, error_size, "null model");
        return false;
    }
    ds41_architecture_report r;
    memset(&r, 0, sizeof r);

    uint32_t per_layer_count[DS41_LAYER_COUNT];
    memset(per_layer_count, 0, sizeof per_layer_count);

    for (size_t i = 0u; i < model->tensor_count; ++i) {
        const nc5f_gguf_tensor *t = &model->tensors[i];
        if (!ds41_architecture_validate_tensor(t)) {
            set_err(error, error_size,
                    "DS41 contract violation on tensor %s (type=%s dims=%u ne=%llu,%llu,%llu bytes=%llu)",
                    t->name ? t->name : "<null>",
                    nc5f_gguf_type_name(t->ggml_type), t->n_dims,
                    (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                    (unsigned long long)t->ne[2], (unsigned long long)t->byte_length);
            return false;
        }
        r.total_bytes += t->byte_length;
        if (strncmp(t->name, "blk.", 4u) != 0) {
            r.global_count++;
            r.static_bytes += t->byte_length;
        } else {
            uint32_t layer = (uint32_t)strtoul(t->name + 4u, NULL, 10);
            per_layer_count[layer]++;
            if (strstr(t->name, "_exps.weight") != NULL) {
                r.routed_stack_count++;
                r.routed_bytes += t->byte_length;
            } else {
                r.static_layer_count++;
                r.static_bytes += t->byte_length;
            }
        }
    }

    for (uint32_t l = 0u; l < DS41_LAYER_COUNT; ++l) {
        uint32_t expected = 22u + (model->static_only ? 0u : 3u);
        if (ds41_layer_is_kv_source(l)) expected += 4u;
        if (ds41_layer_has_comp_gate(l)) expected += 1u;
        if (ds41_layer_is_index_source(l)) expected += 2u;
        if (ds41_layer_engram_index(l) >= 0) expected += 3u;
        if (per_layer_count[l] != expected) {
            set_err(error, error_size, "DS41 layer %u tensor count mismatch: got %u expected %u",
                    l, per_layer_count[l], expected);
            return false;
        }
    }

    const size_t exp_tensors = model->static_only ? DS41_STATIC_TENSOR_COUNT : DS41_TOTAL_TENSOR_COUNT;
    const uint64_t exp_routed = model->static_only ? 0u : DS41_ROUTED_TENSOR_BYTES;
    const uint64_t exp_total = model->static_only ? DS41_STATIC_TENSOR_BYTES : DS41_TOTAL_TENSOR_BYTES;

    if (r.global_count != DS41_GLOBAL_TENSOR_COUNT ||
        model->tensor_count != exp_tensors ||
        r.total_bytes != exp_total ||
        r.routed_bytes != exp_routed ||
        r.static_bytes != DS41_STATIC_TENSOR_BYTES) {
        set_err(error, error_size,
                "DS41 aggregate contract mismatch: tensors=%zu (exp %zu) total=%llu (exp %llu)",
                model->tensor_count, exp_tensors,
                (unsigned long long)r.total_bytes, (unsigned long long)exp_total);
        return false;
    }

    if (report) *report = r;
    return true;
}

bool ds41_architecture_validate_engram_shard(const nc5f_gguf_model *engram_model,
                                             char                  *error,
                                             size_t                 error_size)
{
    if (!engram_model || engram_model->tensor_count != 2u) {
        set_err(error, error_size, "DS41 engram shard must contain exactly 2 tensors");
        return false;
    }
    const nc5f_gguf_tensor *t1 = nc5f_gguf_find_tensor(engram_model, "blk.1.engram_embd.weight");
    const nc5f_gguf_tensor *t14 = nc5f_gguf_find_tensor(engram_model, "blk.14.engram_embd.weight");
    if (!expect_tensor(t1, NC5F_GGML_TYPE_Q8_0, 2u, DS41_ENGRAM_KEY_LEN, DS41_ENGRAM_L1_ROWS, 1u) ||
        !expect_tensor(t14, NC5F_GGML_TYPE_Q8_0, 2u, DS41_ENGRAM_KEY_LEN, DS41_ENGRAM_L14_ROWS, 1u)) {
        set_err(error, error_size, "DS41 engram shard tensor shape/type mismatch");
        return false;
    }
    return true;
}

bool ds41_resolve_expert_spans(const nc5f_gguf_model *model,
                               uint32_t               layer,
                               uint32_t               expert,
                               ds41_expert_spans     *spans,
                               char                  *error,
                               size_t                 error_size)
{
    if (!model || !spans || layer >= DS41_LAYER_COUNT || expert >= DS41_ROUTED_EXPERTS_PER_LAYER) {
        set_err(error, error_size, "invalid DS41 layer (%u) or expert (%u)", layer, expert);
        return false;
    }
    char g_name[64], u_name[64], d_name[64];
    snprintf(g_name, sizeof g_name, "blk.%u.ffn_gate_exps.weight", layer);
    snprintf(u_name, sizeof u_name, "blk.%u.ffn_up_exps.weight", layer);
    snprintf(d_name, sizeof d_name, "blk.%u.ffn_down_exps.weight", layer);
    const nc5f_gguf_tensor *gt = nc5f_gguf_find_tensor(model, g_name);
    const nc5f_gguf_tensor *up = nc5f_gguf_find_tensor(model, u_name);
    const nc5f_gguf_tensor *dn = nc5f_gguf_find_tensor(model, d_name);
    if (!gt || !up || !dn) {
        set_err(error, error_size, "missing DS41 routed expert tensors for layer %u", layer);
        return false;
    }
    const uint64_t expected_stack = DS41_EXPERT_MAT_RAW_BYTES * DS41_ROUTED_EXPERTS_PER_LAYER;
    if (gt->byte_length != expected_stack || up->byte_length != expected_stack || dn->byte_length != expected_stack) {
        set_err(error, error_size, "unexpected DS41 expert stack size for layer %u", layer);
        return false;
    }
    spans->gate_shard = gt->shard;
    spans->up_shard = up->shard;
    spans->down_shard = dn->shard;
    spans->gate_fd = model->shards[gt->shard].fd;
    spans->gate_direct_fd = model->shards[gt->shard].direct_fd;
    spans->up_fd = model->shards[up->shard].fd;
    spans->up_direct_fd = model->shards[up->shard].direct_fd;
    spans->down_fd = model->shards[dn->shard].fd;
    spans->down_direct_fd = model->shards[dn->shard].direct_fd;
    spans->gate_offset = gt->byte_offset + (uint64_t)expert * DS41_EXPERT_MAT_RAW_BYTES;
    spans->up_offset = up->byte_offset + (uint64_t)expert * DS41_EXPERT_MAT_RAW_BYTES;
    spans->down_offset = dn->byte_offset + (uint64_t)expert * DS41_EXPERT_MAT_RAW_BYTES;
    spans->mat_bytes = DS41_EXPERT_MAT_RAW_BYTES;
    return true;
}

void ds41_deinterleave_mxfp4_matrix(const uint8_t *gguf_mxfp4,
                                    uint64_t       n_blocks,
                                    uint8_t       *out_packed,
                                    uint8_t       *out_scales,
                                    uint64_t      *out_negzero_fixed)
{
    /* GGUF block_mxfp4 layout: 1 byte E8M0 scale followed by 16 bytes split-half nibbles
     * (qs[j] & 0xf = elem j for j=0..15, qs[j] >> 4 = elem j+16).
     * Repack to standard OCP adjacent-pair layout (dst[k] = elem[2k] | (elem[2k+1] << 4))
     * while canonicalizing -0.0 (0x8) -> +0.0 (0x0) (zero-gauge lossless for FP4 E2M1). */
    uint64_t fixed = 0u;
    for (uint64_t b = 0u; b < n_blocks; ++b) {
        const uint8_t *blk = gguf_mxfp4 + b * 17u;
        out_scales[b] = blk[0];
        const uint8_t *qs = blk + 1u;
        uint8_t *dst = out_packed + b * 16u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint8_t e0 = qs[2u * k]      & 0x0fu;
            uint8_t e1 = qs[2u * k + 1u] & 0x0fu;
            if (e0 == 0x08u) { e0 = 0u; fixed++; }
            if (e1 == 0x08u) { e1 = 0u; fixed++; }
            dst[k] = (uint8_t)(e0 | (e1 << 4u));

            uint8_t h0 = (qs[2u * k]      >> 4u) & 0x0fu;
            uint8_t h1 = (qs[2u * k + 1u] >> 4u) & 0x0fu;
            if (h0 == 0x08u) { h0 = 0u; fixed++; }
            if (h1 == 0x08u) { h1 = 0u; fixed++; }
            dst[8u + k] = (uint8_t)(h0 | (h1 << 4u));
        }
    }
    if (out_negzero_fixed) *out_negzero_fixed = fixed;
}

/* ---- Minimal streaming GGUF KV reader for deepseek41.engram.* ---- */

enum {
    KV_U8 = 0u, KV_I8 = 1u, KV_U16 = 2u, KV_I16 = 3u,
    KV_U32 = 4u, KV_I32 = 5u, KV_F32 = 6u, KV_BOOL = 7u,
    KV_STR = 8u, KV_ARR = 9u, KV_U64 = 10u, KV_I64 = 11u, KV_F64 = 12u,
};

typedef struct {
    int      fd;
    uint64_t file_bytes;
    uint64_t pos;
    uint8_t  buf[65536];
    uint64_t buf_start;
    size_t   buf_len;
} kv_reader;

static bool kv_pread(int fd, void *dst, size_t n, uint64_t off)
{
    uint8_t *p = (uint8_t *)dst;
    while (n > 0u) {
        ssize_t r = pread(fd, p, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += (size_t)r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
    return true;
}

static bool kv_read(kv_reader *kr, void *dst, size_t n)
{
    if (n > kr->file_bytes || kr->pos > kr->file_bytes - n) return false;
    uint8_t *out = (uint8_t *)dst;
    while (n > 0u) {
        if (kr->pos >= kr->buf_start && kr->pos < kr->buf_start + kr->buf_len) {
            size_t avail = (size_t)(kr->buf_start + kr->buf_len - kr->pos);
            size_t take = (n < avail) ? n : avail;
            memcpy(out, kr->buf + (kr->pos - kr->buf_start), take);
            out += take;
            kr->pos += take;
            n -= take;
        } else if (n >= sizeof(kr->buf)) {
            if (!kv_pread(kr->fd, out, n, kr->pos)) return false;
            kr->pos += n;
            return true;
        } else {
            size_t want = sizeof(kr->buf);
            if (want > kr->file_bytes - kr->pos) want = (size_t)(kr->file_bytes - kr->pos);
            if (!kv_pread(kr->fd, kr->buf, want, kr->pos)) return false;
            kr->buf_start = kr->pos;
            kr->buf_len = want;
        }
    }
    return true;
}

static bool kv_skip(kv_reader *kr, uint64_t n)
{
    if (n > kr->file_bytes || kr->pos > kr->file_bytes - n) return false;
    kr->pos += n;
    return true;
}

static size_t kv_scalar_size(uint32_t t)
{
    switch (t) {
    case KV_U8: case KV_I8: case KV_BOOL:   return 1u;
    case KV_U16: case KV_I16:               return 2u;
    case KV_U32: case KV_I32: case KV_F32:  return 4u;
    case KV_U64: case KV_I64: case KV_F64:  return 8u;
    default:                                return 0u;
    }
}

static bool kv_skip_val(kv_reader *kr, uint32_t t, int depth)
{
    if (depth > 8) return false;
    if (t == KV_STR) {
        uint64_t len = 0u;
        return kv_read(kr, &len, 8u) && kv_skip(kr, len);
    }
    if (t == KV_ARR) {
        uint32_t et = 0u;
        uint64_t cnt = 0u;
        if (!kv_read(kr, &et, 4u) || !kv_read(kr, &cnt, 8u)) return false;
        size_t ss = kv_scalar_size(et);
        if (ss > 0u) return (cnt <= UINT64_MAX / ss) && kv_skip(kr, cnt * ss);
        for (uint64_t i = 0u; i < cnt; ++i) {
            if (!kv_skip_val(kr, et, depth + 1)) return false;
        }
        return true;
    }
    size_t ss = kv_scalar_size(t);
    return ss > 0u && kv_skip(kr, ss);
}

static bool kv_read_u64_arr(kv_reader *kr, uint64_t *dst, size_t expected_n)
{
    uint32_t et = 0u;
    uint64_t cnt = 0u;
    if (!kv_read(kr, &et, 4u) || !kv_read(kr, &cnt, 8u) || cnt != expected_n) return false;
    if (et == KV_U64 || et == KV_I64) {
        return kv_read(kr, dst, expected_n * sizeof(uint64_t));
    }
    if (et == KV_U32 || et == KV_I32) {
        for (size_t i = 0u; i < expected_n; ++i) {
            uint32_t v = 0u;
            if (!kv_read(kr, &v, 4u)) return false;
            dst[i] = (uint64_t)v;
        }
        return true;
    }
    return false;
}

bool ds41_load_engram_meta_from_gguf(const char       *gguf_path,
                                     ds41_engram_meta *out,
                                     char             *error,
                                     size_t            error_size)
{
    if (!gguf_path || !out) {
        set_err(error, error_size, "invalid ds41_load_engram_meta_from_gguf args");
        return false;
    }
    memset(out, 0, sizeof *out);
    int fd = open(gguf_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_err(error, error_size, "open(%s) failed: %s", gguf_path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        close(fd);
        set_err(error, error_size, "invalid GGUF file: %s", gguf_path);
        return false;
    }

    kv_reader kr;
    memset(&kr, 0, sizeof kr);
    kr.fd = fd;
    kr.file_bytes = (uint64_t)st.st_size;

    char magic[4];
    uint32_t ver = 0u;
    uint64_t n_tensors = 0u, n_kv = 0u;
    if (!kv_read(&kr, magic, 4u) || memcmp(magic, "GGUF", 4u) != 0 ||
        !kv_read(&kr, &ver, 4u) || ver != 3u ||
        !kv_read(&kr, &n_tensors, 8u) || !kv_read(&kr, &n_kv, 8u)) {
        close(fd);
        set_err(error, error_size, "bad GGUF header in %s", gguf_path);
        return false;
    }

    uint32_t got_mask = 0u;
    for (uint64_t k = 0u; k < n_kv; ++k) {
        uint64_t klen = 0u;
        if (!kv_read(&kr, &klen, 8u) || klen > 4096u) {
            close(fd);
            set_err(error, error_size, "bad KV key length in %s", gguf_path);
            return false;
        }
        char key[4097];
        if (!kv_read(&kr, key, (size_t)klen)) {
            close(fd);
            set_err(error, error_size, "truncated KV key in %s", gguf_path);
            return false;
        }
        key[klen] = '\0';
        uint32_t vtype = 0u;
        if (!kv_read(&kr, &vtype, 4u)) {
            close(fd);
            set_err(error, error_size, "truncated KV type in %s", gguf_path);
            return false;
        }

        if (strcmp(key, "deepseek41.engram.pad_id") == 0 && (vtype == KV_U32 || vtype == KV_I32)) {
            if (!kv_read(&kr, &out->pad_id, 4u)) { close(fd); return false; }
            got_mask |= 1u << 0;
        } else if (strcmp(key, "deepseek41.engram.layer_ids") == 0 && vtype == KV_ARR) {
            uint64_t tmp[DS41_ENGRAM_LAYER_COUNT];
            if (!kv_read_u64_arr(&kr, tmp, DS41_ENGRAM_LAYER_COUNT)) {
                close(fd);
                set_err(error, error_size, "invalid engram.layer_ids");
                return false;
            }
            for (uint32_t i = 0u; i < DS41_ENGRAM_LAYER_COUNT; ++i) out->layer_ids[i] = (uint32_t)tmp[i];
            got_mask |= 1u << 1;
        } else if (strcmp(key, "deepseek41.engram.multipliers") == 0 && vtype == KV_ARR) {
            if (!kv_read_u64_arr(&kr, out->multipliers, DS41_ENGRAM_LAYER_COUNT * DS41_ENGRAM_MAX_NGRAM)) {
                close(fd);
                set_err(error, error_size, "invalid engram.multipliers");
                return false;
            }
            got_mask |= 1u << 2;
        } else if (strcmp(key, "deepseek41.engram.primes") == 0 && vtype == KV_ARR) {
            if (!kv_read_u64_arr(&kr, out->primes, DS41_ENGRAM_LAYER_COUNT * DS41_ENGRAM_COLS_PER_LAYER)) {
                close(fd);
                set_err(error, error_size, "invalid engram.primes");
                return false;
            }
            got_mask |= 1u << 3;
        } else if (strcmp(key, "deepseek41.engram.offsets") == 0 && vtype == KV_ARR) {
            if (!kv_read_u64_arr(&kr, out->offsets, DS41_ENGRAM_LAYER_COUNT * DS41_ENGRAM_COLS_PER_LAYER)) {
                close(fd);
                set_err(error, error_size, "invalid engram.offsets");
                return false;
            }
            got_mask |= 1u << 4;
        } else if (strcmp(key, "deepseek41.engram.token_map") == 0 && vtype == KV_ARR) {
            uint32_t et = 0u;
            uint64_t cnt = 0u;
            if (!kv_read(&kr, &et, 4u) || !kv_read(&kr, &cnt, 8u) ||
                (et != KV_I32 && et != KV_U32) || cnt != DS41_VOCAB_SIZE ||
                !kv_read(&kr, out->token_map, DS41_VOCAB_SIZE * sizeof(int32_t))) {
                close(fd);
                set_err(error, error_size, "invalid engram.token_map");
                return false;
            }
            got_mask |= 1u << 5;
        } else {
            if (!kv_skip_val(&kr, vtype, 0)) {
                close(fd);
                set_err(error, error_size, "failed skipping KV %s", key);
                return false;
            }
        }
    }
    close(fd);
    if (got_mask != 0x3fu) {
        set_err(error, error_size, "missing engram KV fields in %s (mask=0x%x)", gguf_path, got_mask);
        return false;
    }
    if (out->layer_ids[0] != 1u || out->layer_ids[1] != 14u) {
        set_err(error, error_size, "unexpected engram layer_ids (%u, %u)", out->layer_ids[0], out->layer_ids[1]);
        return false;
    }
    for (uint32_t i = 0u; i < DS41_ENGRAM_LAYER_COUNT * DS41_ENGRAM_COLS_PER_LAYER; ++i) {
        if (out->primes[i] == 0u) {
            set_err(error, error_size, "engram prime[%u] == 0", i);
            return false;
        }
        const uint64_t max_rows = (i < DS41_ENGRAM_COLS_PER_LAYER) ? DS41_ENGRAM_L1_ROWS : DS41_ENGRAM_L14_ROWS;
        if (out->offsets[i] + out->primes[i] > max_rows) {
            set_err(error, error_size, "engram bucket %u exceeds table rows", i);
            return false;
        }
    }
    return true;
}

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ling33_architecture.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static bool set_err(char *error, size_t error_size, const char *fmt, ...)
{
    if (error && error_size > 0u) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, error_size, fmt, ap);
        va_end(ap);
    }
    return false;
}

static const uint32_t kDsparkTargetLayers[LING33_DSPARK_LAYER_COUNT] = { 55u, 63u, 71u };

/* ---------------- Layer Topology Queries ---------------- */

bool ling33_layer_is_mla(uint32_t layer)
{
    return layer < LING33_LAYER_COUNT && (layer % 8u) == 7u;
}

bool ling33_layer_is_kda(uint32_t layer)
{
    return layer < LING33_LAYER_COUNT && (layer % 8u) != 7u;
}

bool ling33_layer_is_dense(uint32_t layer)
{
    return layer < LING33_DENSE_LAYER_COUNT;
}

bool ling33_layer_is_moe(uint32_t layer)
{
    return layer >= LING33_MOE_FIRST_LAYER && layer < LING33_LAYER_COUNT;
}

float ling33_layer_swiglu_limit(uint32_t layer)
{
    if (layer >= LING33_SWIGLU_CLAMP_FIRST_LAYER && layer < LING33_LAYER_COUNT) {
        return LING33_SWIGLU_LIMIT;
    }
    return 0.0f;
}

int32_t ling33_layer_mla_slot(uint32_t layer)
{
    if (!ling33_layer_is_mla(layer)) return -1;
    return (int32_t)(layer / 8u);
}

int32_t ling33_layer_kda_slot(uint32_t layer)
{
    if (!ling33_layer_is_kda(layer)) return -1;
    return (int32_t)(layer - (layer / 8u));
}

int32_t ling33_layer_moe_slot(uint32_t layer)
{
    if (!ling33_layer_is_moe(layer)) return -1;
    return (int32_t)(layer - LING33_MOE_FIRST_LAYER);
}

int32_t ling33_dspark_target_layer(uint32_t idx)
{
    if (idx >= LING33_DSPARK_LAYER_COUNT) return -1;
    return (int32_t)kDsparkTargetLayers[idx];
}

uint64_t ling33_expert_slot_bytes(ling33_expert_format fmt)
{
    switch (fmt) {
        case LING33_EXPERT_FMT_FP8:   return LING33_FP8_EXPERT_SLOT_BYTES;
        case LING33_EXPERT_FMT_MXFP4: return LING33_MXFP4_EXPERT_SLOT_BYTES;
        default: return 0u;
    }
}

/* ---------------- Dtype & Memory Budget ---------------- */

const char *ling33_dtype_name(uint32_t dtype)
{
    switch (dtype) {
        case LING33_DTYPE_F32:     return "F32";
        case LING33_DTYPE_BF16:    return "BF16";
        case LING33_DTYPE_F16:     return "F16";
        case LING33_DTYPE_F8_E4M3: return "F8_E4M3";
        case LING33_DTYPE_MXFP4:   return "MXFP4";
        case LING33_DTYPE_U8:      return "U8";
        case LING33_DTYPE_I32:     return "I32";
        default:                   return "UNKNOWN";
    }
}

uint64_t ling33_dtype_nbytes(uint32_t dtype, uint32_t ndim, const uint64_t shape[4])
{
    if (ndim == 0u || ndim > 4u || !shape) return 0u;
    uint64_t ne = 1u;
    for (uint32_t i = 0u; i < ndim; ++i) {
        if (shape[i] == 0u) return 0u;
        if (ne > UINT64_MAX / shape[i]) return 0u;
        ne *= shape[i];
    }
    if (dtype == LING33_DTYPE_MXFP4) {
        if ((shape[ndim - 1u] % 32u) != 0u) return 0u;
        const uint64_t blocks = ne / 32u;
        if (blocks > UINT64_MAX / 17u) return 0u;
        return blocks * 17u;
    }
    uint64_t bpe = 0u;
    switch (dtype) {
        case LING33_DTYPE_F32:
        case LING33_DTYPE_I32:     bpe = 4u; break;
        case LING33_DTYPE_BF16:
        case LING33_DTYPE_F16:     bpe = 2u; break;
        case LING33_DTYPE_F8_E4M3:
        case LING33_DTYPE_U8:      bpe = 1u; break;
        default: return 0u;
    }
    if (ne > UINT64_MAX / bpe) return 0u;
    return ne * bpe;
}

void ling33_estimate_memory_budget(ling33_memory_budget *out,
                                   uint32_t              max_ctx,
                                   uint32_t              kv_slots,
                                   uint32_t              slots_per_layer,
                                   ling33_expert_format  expert_fmt,
                                   bool                  disk_embed,
                                   bool                  enable_dspark,
                                   uint64_t              dspark_bytes_override,
                                   uint64_t              target_gtt_bytes)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (kv_slots == 0u) kv_slots = 1u;

    /* Exact resident static spine size (17.04 GiB resident, 15.84 GiB with --disk-embed). */
    const uint64_t full_static = UINT64_C(18297233408);
    const uint64_t embed_bytes = (uint64_t)LING33_VOCAB_SIZE * LING33_HIDDEN_SIZE * 2u;
    out->static_bytes = disk_embed ? (full_static - embed_bytes) : full_static;

    /* 9 MLA layers x (512 + 64) BF16 KV cache + 9 CSA compressed block key cache (max_ctx / 4 * 128 BF16). */
    const uint64_t kv_per_tok_all_layers =
        (uint64_t)LING33_MLA_LAYER_COUNT * LING33_KV_CACHE_DIM * 2u; /* 10,368 B/tok */
    const uint64_t csa_blocks = ((uint64_t)max_ctx + LING33_CSA_COMPRESS_RATIO - 1u) /
                                LING33_CSA_COMPRESS_RATIO;
    const uint64_t csa_per_slot =
        (uint64_t)LING33_MLA_LAYER_COUNT * csa_blocks * LING33_CSA_HEAD_DIM * 2u;
    out->kv_cache_bytes  = kv_per_tok_all_layers * max_ctx * kv_slots;
    out->csa_cache_bytes = csa_per_slot * kv_slots;
    /* 63 KDA layers: 252 MiB F32 recurrent state + ~12 MiB conv1d state per active slot. */
    const uint64_t kda_conv_per_slot =
        (uint64_t)LING33_KDA_LAYER_COUNT * 3u * LING33_KDA_PROJ_DIM *
        (LING33_KDA_CONV_KERNEL - 1u) * 2u;
    out->kda_state_bytes = (LING33_KDA_TOTAL_STATE_BYTES + kda_conv_per_slot) * kv_slots;

    if (enable_dspark) {
        out->dspark_bytes = dspark_bytes_override ? dspark_bytes_override : (UINT64_C(4) << 30);
    }
    /* Activation + prefill + io_uring bounce scratch (~1.5 GiB). */
    out->scratch_bytes = UINT64_C(1536) << 20;

    const uint64_t slot_sz = ling33_expert_slot_bytes(expert_fmt);
    out->slots_per_layer      = slots_per_layer;
    out->total_cached_experts = slots_per_layer * LING33_MOE_LAYER_COUNT;
    out->expert_cache_bytes   = (uint64_t)out->total_cached_experts * slot_sz;

    out->total_gtt_bytes = out->static_bytes + out->kv_cache_bytes + out->csa_cache_bytes +
                           out->kda_state_bytes + out->dspark_bytes + out->scratch_bytes +
                           out->expert_cache_bytes;
    out->fits_target_gtt = (target_gtt_bytes == 0u) || (out->total_gtt_bytes <= target_gtt_bytes);
}

/* ---------------- LING33PACK Container API ---------------- */

static int cmp_tensor_name(const void *a, const void *b)
{
    const ling33_pack_tensor *ta = (const ling33_pack_tensor *)a;
    const ling33_pack_tensor *tb = (const ling33_pack_tensor *)b;
    return strcmp(ta->name, tb->name);
}

static int cmp_key_tensor(const void *key, const void *elem)
{
    const char *k = (const char *)key;
    const ling33_pack_tensor *t = (const ling33_pack_tensor *)elem;
    return strcmp(k, t->name);
}

static bool read_exact(int fd, void *buf, size_t len, uint64_t off)
{
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

bool ling33_pack_open(ling33_pack_file *pack,
                      const char       *path,
                      bool              do_mmap,
                      bool              open_direct,
                      char             *error,
                      size_t            error_size)
{
    if (!pack || !path) {
        return set_err(error, error_size, "ling33_pack_open: null argument");
    }
    memset(pack, 0, sizeof(*pack));
    pack->fd = -1;
    pack->direct_fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return set_err(error, error_size, "open(%s) failed: %s", path, strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return set_err(error, error_size, "not a regular file: %s", path);
    }
    const uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < sizeof(ling33_pack_header)) {
        close(fd);
        return set_err(error, error_size, "file too small for LING33PACK header: %s", path);
    }

    ling33_pack_header hdr;
    if (!read_exact(fd, &hdr, sizeof(hdr), 0u)) {
        close(fd);
        return set_err(error, error_size, "failed to read LING33PACK header: %s", path);
    }
    if (memcmp(hdr.magic, LING33_PACK_MAGIC, 8u) != 0) {
        close(fd);
        return set_err(error, error_size, "bad LING33PACK magic in %s", path);
    }
    if (hdr.version != LING33_PACK_VERSION) {
        close(fd);
        return set_err(error, error_size, "unsupported LING33PACK version %u in %s", hdr.version, path);
    }
    if (hdr.total_bytes != file_size) {
        close(fd);
        return set_err(error, error_size,
                       "LING33PACK size mismatch in %s: header=%" PRIu64 " actual=%" PRIu64,
                       path, hdr.total_bytes, file_size);
    }
    if ((hdr.data_offset & (LING33_PACK_ALIGN - 1u)) != 0u || hdr.data_offset > file_size) {
        close(fd);
        return set_err(error, error_size, "bad data_offset %" PRIu64 " in %s", hdr.data_offset, path);
    }
    if (hdr.tensor_count == 0u || hdr.tensor_count > 1000000u) {
        close(fd);
        return set_err(error, error_size, "bad tensor_count %u in %s", hdr.tensor_count, path);
    }
    const uint64_t dir_bytes = (uint64_t)hdr.tensor_count * sizeof(ling33_pack_tensor);
    if (sizeof(hdr) + dir_bytes > hdr.data_offset) {
        close(fd);
        return set_err(error, error_size, "tensor directory overlaps data_offset in %s", path);
    }

    ling33_pack_tensor *tensors = (ling33_pack_tensor *)malloc((size_t)dir_bytes);
    if (!tensors) {
        close(fd);
        return set_err(error, error_size, "malloc failed for %u tensor entries", hdr.tensor_count);
    }
    if (!read_exact(fd, tensors, (size_t)dir_bytes, sizeof(hdr))) {
        free(tensors);
        close(fd);
        return set_err(error, error_size, "failed to read tensor directory in %s", path);
    }

    for (uint32_t i = 0u; i < hdr.tensor_count; ++i) {
        const ling33_pack_tensor *t = &tensors[i];
        if (!memchr(t->name, '\0', LING33_PACK_NAME_MAX) || t->name[0] == '\0') {
            free(tensors);
            close(fd);
            return set_err(error, error_size, "unterminated/empty tensor name at %u in %s", i, path);
        }
        if ((t->offset & (LING33_PACK_ALIGN - 1u)) != 0u || t->offset < hdr.data_offset) {
            set_err(error, error_size, "misaligned tensor offset for %s in %s", t->name, path);
            free(tensors);
            close(fd);
            return false;
        }
        const uint64_t expect_n = ling33_dtype_nbytes(t->dtype, t->ndim, t->shape);
        if (expect_n == 0u || expect_n != t->nbytes) {
            set_err(error, error_size,
                    "nbytes mismatch for %s in %s (got %" PRIu64 " expect %" PRIu64 ")",
                    t->name, path, t->nbytes, expect_n);
            free(tensors);
            close(fd);
            return false;
        }
        if (t->offset > file_size || t->nbytes > file_size - t->offset) {
            set_err(error, error_size, "tensor %s out of file bounds in %s", t->name, path);
            free(tensors);
            close(fd);
            return false;
        }
    }

    qsort(tensors, hdr.tensor_count, sizeof(ling33_pack_tensor), cmp_tensor_name);
    for (uint32_t i = 1u; i < hdr.tensor_count; ++i) {
        if (strcmp(tensors[i - 1u].name, tensors[i].name) == 0) {
            set_err(error, error_size, "duplicate tensor %s in %s", tensors[i].name, path);
            free(tensors);
            close(fd);
            return false;
        }
    }

    void *map_base = NULL;
    if (do_mmap) {
        map_base = mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map_base == MAP_FAILED) {
            free(tensors);
            close(fd);
            return set_err(error, error_size, "mmap(%s) failed: %s", path, strerror(errno));
        }
    }

    int direct_fd = -1;
    if (open_direct) {
        direct_fd = open(path, O_RDONLY | O_DIRECT);
        if (direct_fd < 0) {
            if (map_base) munmap(map_base, (size_t)file_size);
            free(tensors);
            close(fd);
            return set_err(error, error_size, "open(%s, O_DIRECT) failed: %s", path, strerror(errno));
        }
    }

    pack->fd        = fd;
    pack->direct_fd = direct_fd;
    pack->map_base  = map_base;
    pack->map_size  = do_mmap ? (size_t)file_size : 0u;
    pack->header    = hdr;
    pack->tensors   = tensors;
    return true;
}

void ling33_pack_close(ling33_pack_file *pack)
{
    if (!pack) return;
    if (pack->map_base && pack->map_size > 0u) {
        munmap(pack->map_base, pack->map_size);
    }
    if (pack->direct_fd >= 0) close(pack->direct_fd);
    if (pack->fd >= 0) close(pack->fd);
    free(pack->tensors);
    memset(pack, 0, sizeof(*pack));
    pack->fd = -1;
    pack->direct_fd = -1;
}

const ling33_pack_tensor *ling33_pack_find(const ling33_pack_file *pack, const char *name)
{
    if (!pack || !pack->tensors || !name) return NULL;
    return (const ling33_pack_tensor *)bsearch(
        name, pack->tensors, pack->header.tensor_count, sizeof(ling33_pack_tensor), cmp_key_tensor);
}

/* ---------------- Strict Contract Validators ---------------- */

static bool check_tensor(const ling33_pack_file *pack,
                         const char             *name,
                         uint32_t                dtype,
                         uint32_t                ndim,
                         uint64_t                d0,
                         uint64_t                d1,
                         uint64_t                d2,
                         char                   *error,
                         size_t                  error_size)
{
    const ling33_pack_tensor *t = ling33_pack_find(pack, name);
    if (!t) {
        return set_err(error, error_size, "missing required tensor: %s", name);
    }
    if (t->dtype != dtype || t->ndim != ndim ||
        (ndim >= 1u && t->shape[0] != d0) ||
        (ndim >= 2u && t->shape[1] != d1) ||
        (ndim >= 3u && t->shape[2] != d2)) {
        return set_err(error, error_size,
                       "contract mismatch for %s: got %s ndim=%u [%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
                       name, ling33_dtype_name(t->dtype), t->ndim,
                       t->shape[0], t->shape[1], t->shape[2]);
    }
    return true;
}

static bool check_fp8_pair(const ling33_pack_file *pack,
                           const char             *prefix,
                           uint64_t                rows,
                           uint64_t                cols,
                           char                   *error,
                           size_t                  error_size)
{
    char wn[LING33_PACK_NAME_MAX];
    char sn[LING33_PACK_NAME_MAX];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    snprintf(sn, sizeof(sn), "%s.weight_scale_inv", prefix);
    const uint64_t sr = (rows + LING33_FP8_BLOCK_SIZE - 1u) / LING33_FP8_BLOCK_SIZE;
    const uint64_t sc = (cols + LING33_FP8_BLOCK_SIZE - 1u) / LING33_FP8_BLOCK_SIZE;
    return check_tensor(pack, wn, LING33_DTYPE_F8_E4M3, 2u, rows, cols, 0u, error, error_size) &&
           check_tensor(pack, sn, LING33_DTYPE_F32, 2u, sr, sc, 0u, error, error_size);
}

bool ling33_validate_static_pack(const ling33_pack_file *pack,
                                 char                   *error,
                                 size_t                  error_size)
{
    if (!pack || pack->header.role != LING33_PACK_ROLE_STATIC) {
        return set_err(error, error_size, "expected LING33_PACK_ROLE_STATIC");
    }
    if (pack->header.tensor_count != LING33_HF_STATIC_TENSORS) {
        return set_err(error, error_size, "static tensor count mismatch: got %u expect %u",
                       pack->header.tensor_count, LING33_HF_STATIC_TENSORS);
    }
    if (!check_tensor(pack, "model.word_embeddings.weight", LING33_DTYPE_BF16, 2u,
                      LING33_VOCAB_SIZE, LING33_HIDDEN_SIZE, 0u, error, error_size) ||
        !check_tensor(pack, "model.norm.weight", LING33_DTYPE_BF16, 1u,
                      LING33_HIDDEN_SIZE, 0u, 0u, error, error_size) ||
        !check_tensor(pack, "lm_head.weight", LING33_DTYPE_BF16, 2u,
                      LING33_VOCAB_SIZE, LING33_HIDDEN_SIZE, 0u, error, error_size)) {
        return false;
    }

    char name[LING33_PACK_NAME_MAX];
    for (uint32_t L = 0u; L < LING33_LAYER_COUNT; ++L) {
        snprintf(name, sizeof(name), "model.layers.%u.input_layernorm.weight", L);
        if (!check_tensor(pack, name, LING33_DTYPE_BF16, 1u, LING33_HIDDEN_SIZE, 0u, 0u, error, error_size)) return false;
        snprintf(name, sizeof(name), "model.layers.%u.post_attention_layernorm.weight", L);
        if (!check_tensor(pack, name, LING33_DTYPE_BF16, 1u, LING33_HIDDEN_SIZE, 0u, 0u, error, error_size)) return false;

        if (ling33_layer_is_kda(L)) {
            static const char *const kProj8k[] = { "q_proj", "k_proj", "v_proj", "f_proj", "g_proj" };
            for (size_t i = 0u; i < 5u; ++i) {
                snprintf(name, sizeof(name), "model.layers.%u.attention.%s", L, kProj8k[i]);
                if (!check_fp8_pair(pack, name, LING33_KDA_PROJ_DIM, LING33_HIDDEN_SIZE, error, error_size)) return false;
            }
            snprintf(name, sizeof(name), "model.layers.%u.attention.o_proj", L);
            if (!check_fp8_pair(pack, name, LING33_HIDDEN_SIZE, LING33_KDA_PROJ_DIM, error, error_size)) return false;

            snprintf(name, sizeof(name), "model.layers.%u.attention.b_proj.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_KDA_HEADS, LING33_HIDDEN_SIZE, 0u, error, error_size)) return false;
            static const char *const kConv[] = { "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight" };
            for (size_t i = 0u; i < 3u; ++i) {
                snprintf(name, sizeof(name), "model.layers.%u.attention.%s", L, kConv[i]);
                if (!check_tensor(pack, name, LING33_DTYPE_BF16, 3u, LING33_KDA_PROJ_DIM, 1u, LING33_KDA_CONV_KERNEL, error, error_size)) return false;
            }
            snprintf(name, sizeof(name), "model.layers.%u.attention.A_log", L);
            if (!check_tensor(pack, name, LING33_DTYPE_F32, 1u, LING33_KDA_HEADS, 0u, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.dt_bias", L);
            if (!check_tensor(pack, name, LING33_DTYPE_F32, 1u, LING33_KDA_PROJ_DIM, 0u, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.o_norm.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 1u, LING33_KDA_HEAD_DIM, 0u, 0u, error, error_size)) return false;
        } else {
            snprintf(name, sizeof(name), "model.layers.%u.attention.q_a_proj", L);
            if (!check_fp8_pair(pack, name, LING33_Q_LORA_RANK, LING33_HIDDEN_SIZE, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.q_a_layernorm.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 1u, LING33_Q_LORA_RANK, 0u, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.q_b_proj", L);
            if (!check_fp8_pair(pack, name, LING33_MLA_HEADS * LING33_QK_HEAD_DIM, LING33_Q_LORA_RANK, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.kv_a_proj_with_mqa", L);
            if (!check_fp8_pair(pack, name, LING33_KV_CACHE_DIM, LING33_HIDDEN_SIZE, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.kv_a_layernorm.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 1u, LING33_KV_LORA_RANK, 0u, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.w_kc", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 3u, LING33_MLA_HEADS, LING33_QK_NOPE_HEAD_DIM, LING33_KV_LORA_RANK, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.w_vc", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 3u, LING33_MLA_HEADS, LING33_KV_LORA_RANK, LING33_V_HEAD_DIM, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.g_proj.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_MLA_HEADS, LING33_HIDDEN_SIZE, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.dense", L);
            if (!check_fp8_pair(pack, name, LING33_HIDDEN_SIZE, LING33_MLA_HEADS * LING33_V_HEAD_DIM, error, error_size)) return false;

            snprintf(name, sizeof(name), "model.layers.%u.attention.indexer.wq_b.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_CSA_HEADS * LING33_CSA_HEAD_DIM, LING33_Q_LORA_RANK, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.indexer.wk.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_CSA_HEAD_DIM, LING33_HIDDEN_SIZE, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.indexer.wk_gate.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_CSA_HEAD_DIM, LING33_HIDDEN_SIZE, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.indexer.wk_gate_ape", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_CSA_COMPRESS_RATIO, LING33_CSA_HEAD_DIM, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.indexer.weights_proj.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_CSA_HEADS, LING33_HIDDEN_SIZE, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.indexer.k_norm.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 1u, LING33_CSA_HEAD_DIM, 0u, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.attention.indexer.k_norm.bias", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 1u, LING33_CSA_HEAD_DIM, 0u, 0u, error, error_size)) return false;
        }

        if (ling33_layer_is_dense(L)) {
            snprintf(name, sizeof(name), "model.layers.%u.mlp.gate_proj", L);
            if (!check_fp8_pair(pack, name, LING33_DENSE_INTERMEDIATE, LING33_HIDDEN_SIZE, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.mlp.up_proj", L);
            if (!check_fp8_pair(pack, name, LING33_DENSE_INTERMEDIATE, LING33_HIDDEN_SIZE, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.mlp.down_proj", L);
            if (!check_fp8_pair(pack, name, LING33_HIDDEN_SIZE, LING33_DENSE_INTERMEDIATE, error, error_size)) return false;
        } else {
            snprintf(name, sizeof(name), "model.layers.%u.mlp.gate.weight", L);
            if (!check_tensor(pack, name, LING33_DTYPE_BF16, 2u, LING33_ROUTED_EXPERTS, LING33_HIDDEN_SIZE, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.mlp.gate.expert_bias", L);
            if (!check_tensor(pack, name, LING33_DTYPE_F32, 1u, LING33_ROUTED_EXPERTS, 0u, 0u, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_experts.gate_proj", L);
            if (!check_fp8_pair(pack, name, LING33_SHARED_INTERMEDIATE, LING33_HIDDEN_SIZE, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_experts.up_proj", L);
            if (!check_fp8_pair(pack, name, LING33_SHARED_INTERMEDIATE, LING33_HIDDEN_SIZE, error, error_size)) return false;
            snprintf(name, sizeof(name), "model.layers.%u.mlp.shared_experts.down_proj", L);
            if (!check_fp8_pair(pack, name, LING33_HIDDEN_SIZE, LING33_SHARED_INTERMEDIATE, error, error_size)) return false;
        }
    }
    return true;
}

bool ling33_validate_expert_layer_pack(const ling33_pack_file *pack,
                                       uint32_t                expected_layer,
                                       char                   *error,
                                       size_t                  error_size)
{
    if (!pack || pack->header.role != LING33_PACK_ROLE_EXPERT_LAYER) {
        return set_err(error, error_size, "expected LING33_PACK_ROLE_EXPERT_LAYER");
    }
    if (!ling33_layer_is_moe(expected_layer)) {
        return set_err(error, error_size, "layer %u is not an MoE layer", expected_layer);
    }
    if (pack->header.layer_index != expected_layer) {
        return set_err(error, error_size, "expert pack layer mismatch: got %u expect %u",
                       pack->header.layer_index, expected_layer);
    }
    const ling33_expert_format fmt = (ling33_expert_format)pack->header.expert_format;
    const uint64_t exp_stride = ling33_expert_slot_bytes(fmt);
    if (exp_stride == 0u || pack->header.expert_stride != exp_stride) {
        return set_err(error, error_size, "invalid expert format=%u stride=%" PRIu64,
                       pack->header.expert_format, pack->header.expert_stride);
    }
    if (pack->header.tensor_count != 1u) {
        return set_err(error, error_size, "expected 1 slab tensor in expert pack, got %u",
                       pack->header.tensor_count);
    }
    char slab_name[LING33_PACK_NAME_MAX];
    snprintf(slab_name, sizeof(slab_name), "experts.layer.%u.slab", expected_layer);
    return check_tensor(pack, slab_name, LING33_DTYPE_U8, 2u,
                        LING33_ROUTED_EXPERTS, exp_stride, 0u, error, error_size);
}

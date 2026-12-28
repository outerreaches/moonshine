#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "hy41_architecture.h"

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

/* Exact swa_pattern from tencent/Hy4.1-flash config.json (0 = DSA sparse, 1 = SWA-512). */
static const uint8_t kHy41SwaPattern[HY41_LAYER_COUNT] = {
    0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
    1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0
};

static const uint32_t kHy41EngramLayers0[HY41_ENGRAM_LAYER_COUNT] = { 1u, 11u, 21u, 31u };
static const uint32_t kHy41EngramLayers1[HY41_ENGRAM_LAYER_COUNT] = { 2u, 12u, 22u, 32u };
static const uint32_t kHy41DflyTargetKv[HY41_DFLY_LAYER_COUNT]    = { 25u, 29u, 33u, 37u, 41u };

/* Exact 4 x 16 Engram head vocab primes from tencent/Hy4.1-flash config.json. */
static const uint64_t kHy41EngramPrimes[HY41_ENGRAM_LAYER_COUNT][HY41_ENGRAM_COLS_PER_LAYER] = {
    /* Layer 1 (1-based 2): sum = 164,994,380 */
    {
        10312007u, 10312021u, 10312039u, 10312069u, 10312091u, 10312121u, 10312123u, 10312147u,
        10312177u, 10312187u, 10312207u, 10312213u, 10312229u, 10312241u, 10312249u, 10312259u
    },
    /* Layer 11 (1-based 12): sum = 164,999,008 */
    {
        10312277u, 10312283u, 10312301u, 10312343u, 10312373u, 10312397u, 10312409u, 10312453u,
        10312457u, 10312483u, 10312507u, 10312513u, 10312531u, 10312543u, 10312567u, 10312571u
    },
    /* Layer 21 (1-based 22): sum = 165,004,086 */
    {
        10312613u, 10312619u, 10312633u, 10312657u, 10312681u, 10312699u, 10312723u, 10312747u,
        10312759u, 10312789u, 10312811u, 10312823u, 10312867u, 10312873u, 10312889u, 10312903u
    },
    /* Layer 31 (1-based 32): sum = 165,008,942 */
    {
        10312909u, 10312919u, 10312927u, 10312957u, 10312979u, 10313011u, 10313021u, 10313057u,
        10313063u, 10313117u, 10313123u, 10313129u, 10313161u, 10313179u, 10313189u, 10313201u
    }
};

/* ---------------- Layer Topology Queries ---------------- */

bool hy41_layer_is_swa(uint32_t layer)
{
    return layer < HY41_LAYER_COUNT && kHy41SwaPattern[layer] != 0u;
}

bool hy41_layer_is_dsa(uint32_t layer)
{
    return layer < HY41_LAYER_COUNT && kHy41SwaPattern[layer] == 0u;
}

bool hy41_layer_is_dense(uint32_t layer)
{
    return layer < HY41_DENSE_LAYER_COUNT;
}

uint32_t hy41_layer_num_heads(uint32_t layer)
{
    if (layer >= HY41_LAYER_COUNT) return 0u;
    return kHy41SwaPattern[layer] ? HY41_SWA_HEADS : HY41_DSA_HEADS;
}

float hy41_layer_rope_theta(uint32_t layer)
{
    if (layer >= HY41_LAYER_COUNT) return 0.0f;
    return kHy41SwaPattern[layer] ? HY41_SWA_ROPE_THETA : HY41_DSA_ROPE_THETA;
}

int32_t hy41_layer_dsa_slot(uint32_t layer)
{
    if (!hy41_layer_is_dsa(layer)) return -1;
    int32_t slot = 0;
    for (uint32_t i = 0u; i < layer; ++i) {
        if (kHy41SwaPattern[i] == 0u) ++slot;
    }
    return slot;
}

int32_t hy41_layer_swa_slot(uint32_t layer)
{
    if (!hy41_layer_is_swa(layer)) return -1;
    int32_t slot = 0;
    for (uint32_t i = 0u; i < layer; ++i) {
        if (kHy41SwaPattern[i] != 0u) ++slot;
    }
    return slot;
}

int32_t hy41_layer_engram_slot(uint32_t layer)
{
    for (uint32_t i = 0u; i < HY41_ENGRAM_LAYER_COUNT; ++i) {
        if (kHy41EngramLayers0[i] == layer) return (int32_t)i;
    }
    return -1;
}

int32_t hy41_dfly_target_kv_layer(uint32_t dfly_layer)
{
    if (dfly_layer >= HY41_DFLY_LAYER_COUNT) return -1;
    return (int32_t)kHy41DflyTargetKv[dfly_layer];
}

bool hy41_token_is_engram_dead(uint32_t token_id)
{
    return token_id >= HY41_VOCAB_SIZE ||
           token_id == HY41_ENGRAM_PAD_ID ||
           token_id == HY41_TOKEN_IMAGE_PAD ||
           token_id == HY41_TOKEN_VIDEO_PAD;
}

/* ---------------- Dtype Helpers ---------------- */

const char *hy41_dtype_name(uint32_t dtype)
{
    switch (dtype) {
        case HY41_DTYPE_F32:     return "F32";
        case HY41_DTYPE_BF16:    return "BF16";
        case HY41_DTYPE_F16:     return "F16";
        case HY41_DTYPE_F8_E4M3: return "F8_E4M3";
        case HY41_DTYPE_I32:     return "I32";
        case HY41_DTYPE_I64:     return "I64";
        case HY41_DTYPE_Q8_0:    return "Q8_0";
        case HY41_DTYPE_U8:      return "U8";
        case HY41_DTYPE_I8:      return "I8";
        default:                 return "UNKNOWN";
    }
}

uint64_t hy41_dtype_nbytes(uint32_t dtype, uint32_t ndim, const uint64_t shape[4])
{
    if (ndim == 0u || ndim > 4u || !shape) return 0u;
    uint64_t nelems = 1u;
    for (uint32_t i = 0u; i < ndim; ++i) {
        if (shape[i] == 0u) return 0u;
        if (nelems > UINT64_MAX / shape[i]) return 0u;
        nelems *= shape[i];
    }
    if (dtype == HY41_DTYPE_Q8_0) {
        if ((shape[ndim - 1u] % 32u) != 0u) return 0u;
        uint64_t blocks = nelems / 32u;
        if (blocks > UINT64_MAX / 34u) return 0u;
        return blocks * 34u;
    }
    uint64_t elem_size = 0u;
    switch (dtype) {
        case HY41_DTYPE_F32:
        case HY41_DTYPE_I32:     elem_size = 4u; break;
        case HY41_DTYPE_BF16:
        case HY41_DTYPE_F16:     elem_size = 2u; break;
        case HY41_DTYPE_F8_E4M3:
        case HY41_DTYPE_U8:
        case HY41_DTYPE_I8:      elem_size = 1u; break;
        case HY41_DTYPE_I64:     elem_size = 8u; break;
        default:                 return 0u;
    }
    if (nelems > UINT64_MAX / elem_size) return 0u;
    return nelems * elem_size;
}

/* ---------------- Engram Defaults & Hash Engine ---------------- */

void hy41_engram_meta_init_defaults(hy41_engram_meta *meta)
{
    if (!meta) return;
    memset(meta, 0, sizeof *meta);
    meta->pad_id                = HY41_ENGRAM_PAD_ID;
    meta->compressed_pad_id     = HY41_ENGRAM_PAD_ID;
    meta->compressed_vocab_size = HY41_VOCAB_SIZE;
    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        meta->layer_ids_0based[el] = kHy41EngramLayers0[el];
        meta->layer_ids_1based[el] = kHy41EngramLayers1[el];
        for (uint32_t s = 0u; s < HY41_ENGRAM_MAX_NGRAM; ++s) {
            meta->multipliers[el][s] = 1u;
        }
        uint64_t acc = 0u;
        for (uint32_t c = 0u; c < HY41_ENGRAM_COLS_PER_LAYER; ++c) {
            meta->primes[el][c]  = kHy41EngramPrimes[el][c];
            meta->offsets[el][c] = acc;
            acc += kHy41EngramPrimes[el][c];
        }
        meta->layer_rows[el] = acc;
    }
    for (uint32_t id = 0u; id < HY41_VOCAB_SIZE; ++id) {
        meta->token_map[id] = (int32_t)id;
    }
}

static int64_t hy41_map_engram_tok(const hy41_engram_meta *meta, uint32_t tok)
{
    if (tok < HY41_VOCAB_SIZE && meta->token_map[tok] >= 0) {
        return (int64_t)meta->token_map[tok];
    }
    return (int64_t)meta->compressed_pad_id;
}

void hy41_engram_hash_batch(const hy41_engram_meta *meta,
                            const uint32_t         *tokens,
                            const uint32_t         *positions_opt,
                            uint32_t                pos0,
                            uint32_t                T,
                            const uint32_t          prev_tokens_opt[2],
                            int64_t                *out_row_ids,
                            uint32_t                out_next_prev_opt[2])
{
    if (!meta || !tokens || !out_row_ids || T == 0u) return;

    const uint32_t hist0 = prev_tokens_opt ? prev_tokens_opt[0] : meta->pad_id; /* t-2 */
    const uint32_t hist1 = prev_tokens_opt ? prev_tokens_opt[1] : meta->pad_id; /* t-1 */
    const int64_t  cpad  = (int64_t)meta->compressed_pad_id;

    for (uint32_t t = 0u; t < T; ++t) {
        int64_t *dst = out_row_ids + (size_t)t * (HY41_ENGRAM_LAYER_COUNT * HY41_ENGRAM_COLS_PER_LAYER);
        const uint32_t cur = tokens[t];
        if (hy41_token_is_engram_dead(cur)) {
            for (uint32_t k = 0u; k < HY41_ENGRAM_LAYER_COUNT * HY41_ENGRAM_COLS_PER_LAYER; ++k) {
                dst[k] = -1;
            }
            continue;
        }

        const uint32_t pos = positions_opt ? positions_opt[t] : (pos0 + t);
        uint32_t raw_s[HY41_ENGRAM_MAX_NGRAM];
        raw_s[0] = cur;
        if (t >= 1u)      raw_s[1] = tokens[t - 1u];
        else              raw_s[1] = hist1;
        if (t >= 2u)      raw_s[2] = tokens[t - 2u];
        else if (t == 1u) raw_s[2] = hist1;
        else              raw_s[2] = hist0;

        int64_t comp[HY41_ENGRAM_MAX_NGRAM];
        for (uint32_t s = 0u; s < HY41_ENGRAM_MAX_NGRAM; ++s) {
            comp[s] = (pos < s) ? cpad : hy41_map_engram_tok(meta, raw_s[s]);
        }

        for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
            int64_t *ldst = dst + (size_t)el * HY41_ENGRAM_COLS_PER_LAYER;
            const uint64_t p0 = (uint64_t)comp[0] * meta->multipliers[el][0];
            const uint64_t p1 = (uint64_t)comp[1] * meta->multipliers[el][1];
            const uint64_t p2 = (uint64_t)comp[2] * meta->multipliers[el][2];

            /* 2-gram rolling XOR hash: p0 ^ p1 */
            const uint64_t h2 = p0 ^ p1;
            for (uint32_t h = 0u; h < HY41_ENGRAM_HEADS_PER_NGRAM; ++h) {
                const uint64_t prime = meta->primes[el][h];
                ldst[h] = (int64_t)((h2 % prime) + meta->offsets[el][h]);
            }

            /* 3-gram rolling XOR hash: (p0 ^ p1) ^ p2 */
            const uint64_t h3 = h2 ^ p2;
            for (uint32_t h = 0u; h < HY41_ENGRAM_HEADS_PER_NGRAM; ++h) {
                const uint32_t col   = HY41_ENGRAM_HEADS_PER_NGRAM + h;
                const uint64_t prime = meta->primes[el][col];
                ldst[col] = (int64_t)((h3 % prime) + meta->offsets[el][col]);
            }
        }
    }

    if (out_next_prev_opt) {
        if (T >= 2u) {
            out_next_prev_opt[0] = tokens[T - 2u];
            out_next_prev_opt[1] = tokens[T - 1u];
        } else {
            out_next_prev_opt[0] = hist1;
            out_next_prev_opt[1] = tokens[0];
        }
    }
}

/* ---------------- HY41PACK Container Reader & Validators ---------------- */

static bool read_exact(int fd, void *buf, size_t nbytes, uint64_t off)
{
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0u;
    while (got < nbytes) {
        ssize_t r = pread(fd, p + got, nbytes - got, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += (size_t)r;
    }
    return true;
}

bool hy41_pack_open(hy41_pack_file *pack,
                    const char     *path,
                    bool            do_mmap,
                    bool            open_direct,
                    char           *error,
                    size_t          error_size)
{
    if (!pack || !path) return set_err(error, error_size, "hy41_pack_open: invalid argument");
    memset(pack, 0, sizeof *pack);
    pack->fd        = -1;
    pack->direct_fd = -1;

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return set_err(error, error_size, "hy41_pack_open(%s): %s", path, strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return set_err(error, error_size, "fstat(%s): %s", path, strerror(errno));
    }
    const uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < sizeof(hy41_pack_header)) {
        close(fd);
        return set_err(error, error_size, "hy41_pack(%s): file too small (%" PRIu64 " B)", path, file_size);
    }

    hy41_pack_header hdr;
    if (!read_exact(fd, &hdr, sizeof hdr, 0u)) {
        close(fd);
        return set_err(error, error_size, "hy41_pack(%s): failed to read header", path);
    }
    if (memcmp(hdr.magic, HY41_PACK_MAGIC, 8u) != 0) {
        close(fd);
        return set_err(error, error_size, "hy41_pack(%s): bad magic", path);
    }
    if (hdr.version != HY41_PACK_VERSION) {
        close(fd);
        return set_err(error, error_size, "hy41_pack(%s): unsupported version %u", path, hdr.version);
    }
    if (hdr.role > HY41_PACK_ROLE_VISION) {
        close(fd);
        return set_err(error, error_size, "hy41_pack(%s): unknown role %u", path, hdr.role);
    }
    if (hdr.total_bytes != file_size) {
        close(fd);
        return set_err(error, error_size,
                       "hy41_pack(%s): size mismatch (header=%" PRIu64 ", file=%" PRIu64 ")",
                       path, hdr.total_bytes, file_size);
    }
    if (hdr.tensor_count > 65536u) {
        close(fd);
        return set_err(error, error_size, "hy41_pack(%s): excessive tensor_count %u", path, hdr.tensor_count);
    }
    const uint64_t dir_bytes = (uint64_t)hdr.tensor_count * sizeof(hy41_pack_tensor);
    const uint64_t dir_end   = sizeof(hy41_pack_header) + dir_bytes;
    if (hdr.data_offset < dir_end || (hdr.data_offset % HY41_PACK_ALIGN) != 0u || hdr.data_offset > file_size) {
        close(fd);
        return set_err(error, error_size,
                       "hy41_pack(%s): invalid data_offset %" PRIu64 " (dir_end=%" PRIu64 ", file=%" PRIu64 ")",
                       path, hdr.data_offset, dir_end, file_size);
    }

    hy41_pack_tensor *tensors = NULL;
    if (hdr.tensor_count > 0u) {
        tensors = (hy41_pack_tensor *)calloc(hdr.tensor_count, sizeof *tensors);
        if (!tensors) {
            close(fd);
            return set_err(error, error_size, "hy41_pack(%s): OOM allocating directory", path);
        }
        if (!read_exact(fd, tensors, (size_t)dir_bytes, sizeof(hy41_pack_header))) {
            free(tensors);
            close(fd);
            return set_err(error, error_size, "hy41_pack(%s): failed to read tensor directory", path);
        }
        uint64_t prev_end = hdr.data_offset;
        for (uint32_t i = 0u; i < hdr.tensor_count; ++i) {
            const hy41_pack_tensor *t = &tensors[i];
            if (t->name[HY41_PACK_NAME_MAX - 1u] != '\0' || t->name[0] == '\0') {
                free(tensors);
                close(fd);
                return set_err(error, error_size, "hy41_pack(%s): malformed tensor name at %u", path, i);
            }
            const uint64_t expected_bytes = hy41_dtype_nbytes(t->dtype, t->ndim, t->shape);
            if (expected_bytes == 0u || expected_bytes != t->nbytes) {
                set_err(error, error_size,
                        "hy41_pack(%s): tensor '%s' nbytes=%" PRIu64 " != expected %" PRIu64,
                        path, t->name, t->nbytes, expected_bytes);
                free(tensors);
                close(fd);
                return false;
            }
            if ((t->offset % HY41_PACK_ALIGN) != 0u || t->offset < prev_end ||
                t->nbytes > file_size || t->offset > file_size - t->nbytes) {
                set_err(error, error_size,
                        "hy41_pack(%s): tensor '%s' span [%" PRIu64 ", +%" PRIu64 ") invalid/overlapping",
                        path, t->name, t->offset, t->nbytes);
                free(tensors);
                close(fd);
                return false;
            }
            prev_end = t->offset + t->nbytes;
        }
    }

    void *mapped = NULL;
    if (do_mmap && file_size > 0u) {
        mapped = mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            free(tensors);
            close(fd);
            return set_err(error, error_size, "mmap(%s): %s", path, strerror(errno));
        }
    }

    int direct_fd = -1;
    if (open_direct) {
        direct_fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        /* O_DIRECT may not be supported on tmpfs/synthetic tests; keep direct_fd = -1 cleanly. */
    }

    pack->fd        = fd;
    pack->direct_fd = direct_fd;
    pack->map_base  = mapped;
    pack->map_size  = mapped ? (size_t)file_size : 0u;
    pack->header    = hdr;
    pack->tensors   = tensors;
    return true;
}

void hy41_pack_close(hy41_pack_file *pack)
{
    if (!pack) return;
    if (pack->map_base && pack->map_size > 0u) {
        munmap(pack->map_base, pack->map_size);
    }
    if (pack->direct_fd >= 0) close(pack->direct_fd);
    if (pack->fd >= 0)        close(pack->fd);
    free(pack->tensors);
    memset(pack, 0, sizeof *pack);
    pack->fd        = -1;
    pack->direct_fd = -1;
}

const hy41_pack_tensor *hy41_pack_find(const hy41_pack_file *pack, const char *name)
{
    if (!pack || !name || !pack->tensors) return NULL;
    for (uint32_t i = 0u; i < pack->header.tensor_count; ++i) {
        if (strcmp(pack->tensors[i].name, name) == 0) {
            return &pack->tensors[i];
        }
    }
    return NULL;
}

static bool expect_tensor(const hy41_pack_file *pack,
                          const char           *name,
                          uint32_t              dtype,
                          uint32_t              ndim,
                          uint64_t              s0,
                          uint64_t              s1,
                          uint64_t              s2,
                          uint64_t              s3,
                          char                 *error,
                          size_t                error_size)
{
    const hy41_pack_tensor *t = hy41_pack_find(pack, name);
    if (!t) {
        return set_err(error, error_size, "missing required tensor '%s'", name);
    }
    if (t->dtype != dtype || t->ndim != ndim) {
        return set_err(error, error_size,
                       "tensor '%s': got dtype=%s ndim=%u, expected dtype=%s ndim=%u",
                       name, hy41_dtype_name(t->dtype), t->ndim, hy41_dtype_name(dtype), ndim);
    }
    const uint64_t want[4] = { s0, s1, s2, s3 };
    for (uint32_t i = 0u; i < ndim; ++i) {
        if (t->shape[i] != want[i]) {
            return set_err(error, error_size,
                           "tensor '%s': shape[%u]=%" PRIu64 ", expected %" PRIu64,
                           name, i, t->shape[i], want[i]);
        }
    }
    return true;
}

static bool expect_tensor_fmt(const hy41_pack_file *pack,
                              uint32_t              dtype,
                              uint32_t              ndim,
                              uint64_t              s0,
                              uint64_t              s1,
                              uint64_t              s2,
                              uint64_t              s3,
                              char                 *error,
                              size_t                error_size,
                              const char           *fmt,
                              ...)
{
    char name[HY41_PACK_NAME_MAX];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    if (n <= 0 || (size_t)n >= sizeof name) {
        return set_err(error, error_size, "tensor name formatting overflow");
    }
    return expect_tensor(pack, name, dtype, ndim, s0, s1, s2, s3, error, error_size);
}

bool hy41_pack_validate_static(const hy41_pack_file *pack,
                               bool                  expect_fp8_attn,
                               char                 *error,
                               size_t                error_size)
{
    if (!pack || pack->header.role != HY41_PACK_ROLE_STATIC) {
        return set_err(error, error_size, "static pack: wrong role");
    }
    /* Global tensors */
    if (!expect_tensor(pack, "model.embed_tokens.weight", HY41_DTYPE_BF16, 2u, HY41_VOCAB_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.hc_head.hc_head_fn", HY41_DTYPE_F32, 2u, HY41_HC_MULT, HY41_HC_DIM, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.hc_head.hc_head_scale", HY41_DTYPE_F32, 1u, 1u, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.hc_head.hc_head_base", HY41_DTYPE_F32, 1u, HY41_HC_MULT, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.norm.weight", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "lm_head.weight", HY41_DTYPE_BF16, 2u, HY41_VOCAB_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size) ||
        !expect_tensor(pack, "engram.token_map", HY41_DTYPE_I32, 1u, HY41_VOCAB_SIZE, 0, 0, 0, error, error_size)) {
        return false;
    }

    for (uint32_t l = 0u; l < HY41_LAYER_COUNT; ++l) {
        const uint32_t nh       = hy41_layer_num_heads(l);
        const uint32_t q_dim    = nh * HY41_QK_HEAD_DIM;
        const uint32_t v_dim    = nh * HY41_V_HEAD_DIM;
        const uint32_t kvb_rows = nh * (HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM);
        const bool     fp8_l    = expect_fp8_attn && (l > 0u);
        const uint32_t attn_dt  = fp8_l ? HY41_DTYPE_F8_E4M3 : HY41_DTYPE_BF16;

        /* Norms + iHC (iHC gates are stored in native FP32) */
        if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.layers.%u.input_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.layers.%u.post_attention_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_F32, 2u, HY41_HC_MIX_DIM, HY41_HC_DIM, 0, 0, error, error_size, "model.layers.%u.hc_attn_layer.hc_pre.hc_fn", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_F32, 1u, 2u, 0, 0, 0, error, error_size, "model.layers.%u.hc_attn_layer.hc_pre.hc_scale", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_F32, 1u, HY41_HC_MIX_DIM, 0, 0, 0, error, error_size, "model.layers.%u.hc_attn_layer.hc_pre.hc_base", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_F32, 2u, HY41_HC_MIX_DIM, HY41_HC_DIM, 0, 0, error, error_size, "model.layers.%u.hc_mlp_layer.hc_pre.hc_fn", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_F32, 1u, 2u, 0, 0, 0, error, error_size, "model.layers.%u.hc_mlp_layer.hc_pre.hc_scale", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_F32, 1u, HY41_HC_MIX_DIM, 0, 0, 0, error, error_size, "model.layers.%u.hc_mlp_layer.hc_pre.hc_base", l)) {
            return false;
        }

        /* Gated MLA */
        if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_Q_LORA_RANK, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.self_attn.q_a_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_Q_LORA_RANK, 0, 0, 0, error, error_size, "model.layers.%u.self_attn.q_a_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, attn_dt, 2u, q_dim, HY41_Q_LORA_RANK, 0, 0, error, error_size, "model.layers.%u.self_attn.q_b_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_KV_CACHE_DIM, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.self_attn.kv_a_proj_with_mqa.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_KV_LORA_RANK, 0, 0, 0, error, error_size, "model.layers.%u.self_attn.kv_a_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, kvb_rows, HY41_KV_LORA_RANK, 0, 0, error, error_size, "model.layers.%u.self_attn.kv_b_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_F32, 1u, nh, 0, 0, 0, error, error_size, "model.layers.%u.self_attn.learnable_sink_param", l) ||
            !expect_tensor_fmt(pack, attn_dt, 2u, v_dim, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.self_attn.linear_gate.weight", l) ||
            !expect_tensor_fmt(pack, attn_dt, 2u, HY41_HIDDEN_SIZE, v_dim, 0, 0, error, error_size, "model.layers.%u.self_attn.o_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.layers.%u.self_attn.post_proj_norm.weight", l)) {
            return false;
        }
        if (fp8_l) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, q_dim / 128u, HY41_Q_LORA_RANK / 128u, 0, 0, error, error_size, "model.layers.%u.self_attn.q_b_proj.weight_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, v_dim / 128u, HY41_HIDDEN_SIZE / 128u, 0, 0, error, error_size, "model.layers.%u.self_attn.linear_gate.weight_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HIDDEN_SIZE / 128u, v_dim / 128u, 0, 0, error, error_size, "model.layers.%u.self_attn.o_proj.weight_scale", l)) {
                return false;
            }
        }

        /* IndexPool on the 12 DSA layers (pooling matrices/APE/key_norm are native FP32) */
        if (hy41_layer_is_dsa(l)) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_INDEX_Q_DIM, HY41_Q_LORA_RANK, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.query_projection.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_INDEX_HEADS, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.head_weight_projection.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_INDEX_HEAD_DIM, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.token_key_projection.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_INDEX_HEAD_DIM, 0, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.token_key_norm.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_F32, 2u, HY41_INDEX_HEAD_DIM, HY41_INDEX_HEAD_DIM, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.key_value_projection.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_F32, 2u, HY41_INDEX_HEAD_DIM, HY41_INDEX_HEAD_DIM, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.key_gate_projection.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_F32, 2u, HY41_INDEX_COMPRESS_RATIO, HY41_INDEX_HEAD_DIM, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.intra_group_ape", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_F32, 1u, HY41_INDEX_HEAD_DIM, 0, 0, 0, error, error_size, "model.layers.%u.self_attn.compressed_indexer.key_norm.weight", l)) {
                return false;
            }
        }

        /* Dense L0 vs LatentMoE L1..41 static spine */
        if (hy41_layer_is_dense(l)) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_DENSE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.gate_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_DENSE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.up_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HIDDEN_SIZE, HY41_DENSE_INTERMEDIATE_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.down_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.layers.%u.mlp.post_fc2_norm.weight", l)) {
                return false;
            }
        } else {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_ROUTED_EXPERTS, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.gate.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_F32, 1u, HY41_ROUTED_EXPERTS, 0, 0, 0, error, error_size, "model.layers.%u.mlp.gate.e_score_correction_bias", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_ROUTED_LATENT_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.routed_expert_down_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HIDDEN_SIZE, HY41_ROUTED_LATENT_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.routed_expert_up_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_MOE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.shared_experts.gate_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_MOE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.shared_experts.up_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HIDDEN_SIZE, HY41_MOE_INTERMEDIATE_SIZE, 0, 0, error, error_size, "model.layers.%u.mlp.shared_experts.down_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.layers.%u.mlp.combine_output_norm.weight", l)) {
                return false;
            }
        }

        /* Engram small spine weights on layers {1, 11, 21, 31} */
        if (hy41_layer_engram_slot(l) >= 0) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_ENGRAM_COLS_PER_LAYER, HY41_ENGRAM_HEAD_DIM, 0, 0, error, error_size, "model.layers.%u.engram_layer.lookup_gamma", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_ENGRAM_KV_OUT_DIM, HY41_ENGRAM_FLAT_DIM, 0, 0, error, error_size, "model.layers.%u.engram_layer.kv_proj.weight", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_ENGRAM_KV_OUT_DIM, 0, 0, 0, error, error_size, "model.layers.%u.engram_layer.kv_proj.bias", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HC_MULT, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.engram_layer.norm_key", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HC_MULT, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.engram_layer.norm_query", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.layers.%u.engram_layer.unified_pre_gamma", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HC_MULT, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.layers.%u.engram_layer.unified_per_hc_scales", l)) {
                return false;
            }
        }
    }

    return true;
}

bool hy41_pack_validate_experts(const hy41_pack_file *pack,
                                hy41_variant          variant,
                                char                 *error,
                                size_t                error_size)
{
    if (!pack || pack->header.role != HY41_PACK_ROLE_EXPERTS) {
        return set_err(error, error_size, "experts pack: wrong role");
    }
    for (uint32_t l = HY41_DENSE_LAYER_COUNT; l < HY41_LAYER_COUNT; ++l) {
        if (variant == HY41_VARIANT_INT4_NATIVE) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_I32, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_INT4_PACKED_COLS, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj_packed", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_INT4_SCALE_COLS, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_I32, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_INT4_PACKED_COLS, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj_packed", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_INT4_SCALE_COLS, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj_scale", l)) {
                return false;
            }
        } else if (variant == HY41_VARIANT_BF16_NATIVE) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_ROUTED_LATENT_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj", l)) {
                return false;
            }
        } else if (variant == HY41_VARIANT_FP8_PACKED) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_F8_E4M3, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_ROUTED_LATENT_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS / 128u, HY41_ROUTED_LATENT_SIZE / 128u, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_F8_E4M3, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE / 128u, HY41_MOE_INTERMEDIATE_SIZE / 128u, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj_scale", l)) {
                return false;
            }
        } else if (variant == HY41_VARIANT_Q8_PACKED) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_Q8_0, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_ROUTED_LATENT_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_Q8_0, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj", l)) {
                return false;
            }
        } else if (variant == HY41_VARIANT_INT8_G128) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_I8, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_ROUTED_LATENT_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_MOE_GATE_UP_ROWS, HY41_INT8_SCALE_COLS, 0, error, error_size, "model.layers.%u.mlp.experts.gate_up_proj_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_I8, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_MOE_INTERMEDIATE_SIZE, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 3u, HY41_ROUTED_EXPERTS, HY41_ROUTED_LATENT_SIZE, HY41_INT8_SCALE_COLS, 0, error, error_size, "model.layers.%u.mlp.experts.down_proj_scale", l)) {
                return false;
            }
        } else {
            return set_err(error, error_size, "experts pack: unknown variant %u", (unsigned)variant);
        }
    }
    return true;
}

bool hy41_pack_validate_engram(const hy41_pack_file *pack,
                               bool                  expect_q8_0,
                               char                 *error,
                               size_t                error_size)
{
    if (!pack || pack->header.role != HY41_PACK_ROLE_ENGRAM) {
        return set_err(error, error_size, "engram pack: wrong role");
    }
    const uint32_t dt = expect_q8_0 ? HY41_DTYPE_Q8_0 : HY41_DTYPE_BF16;
    const uint64_t expected_rows[HY41_ENGRAM_LAYER_COUNT] = {
        HY41_ENGRAM_L1_ROWS, HY41_ENGRAM_L11_ROWS, HY41_ENGRAM_L21_ROWS, HY41_ENGRAM_L31_ROWS
    };
    for (uint32_t el = 0u; el < HY41_ENGRAM_LAYER_COUNT; ++el) {
        if (!expect_tensor_fmt(pack, dt, 2u, expected_rows[el], HY41_ENGRAM_HEAD_DIM, 0, 0, error, error_size,
                               "model.layers.%u.engram_layer.multi_head_embedding.embedding.weight",
                               kHy41EngramLayers0[el])) {
            return false;
        }
    }
    return true;
}

bool hy41_pack_validate_dfly(const hy41_pack_file *pack,
                             bool                  expect_quantized,
                             char                 *error,
                             size_t                error_size)
{
    if (!pack || pack->header.role != HY41_PACK_ROLE_DFLY) {
        return set_err(error, error_size, "dfly pack: wrong role");
    }
    const uint32_t q_dt = expect_quantized ? HY41_DTYPE_F8_E4M3 : HY41_DTYPE_BF16;
    for (uint32_t l = 0u; l < HY41_DFLY_LAYER_COUNT; ++l) {
        const uint32_t nh       = HY41_DFLY_HEADS;
        const uint32_t q_dim    = nh * HY41_QK_HEAD_DIM;
        const uint32_t v_dim    = nh * HY41_V_HEAD_DIM;
        const uint32_t kvb_rows = nh * (HY41_QK_NOPE_HEAD_DIM + HY41_V_HEAD_DIM);
        if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.dfly_layers.%u.input_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.dfly_layers.%u.post_attention_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_Q_LORA_RANK, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.q_a_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_Q_LORA_RANK, 0, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.q_a_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, q_dt, 2u, q_dim, HY41_Q_LORA_RANK, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.q_b_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_KV_CACHE_DIM, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.kv_a_proj_with_mqa.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_KV_LORA_RANK, 0, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.kv_a_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, kvb_rows, HY41_KV_LORA_RANK, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.kv_b_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, nh, 0, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.learnable_sink_param", l) ||
            !expect_tensor_fmt(pack, q_dt, 2u, v_dim, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.linear_gate.weight", l) ||
            !expect_tensor_fmt(pack, q_dt, 2u, HY41_HIDDEN_SIZE, v_dim, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.o_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.post_proj_norm.weight", l) ||
            !expect_tensor_fmt(pack, q_dt, 2u, HY41_DFLY_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.dfly_layers.%u.mlp.gate_proj.weight", l) ||
            !expect_tensor_fmt(pack, q_dt, 2u, HY41_DFLY_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size, "model.dfly_layers.%u.mlp.up_proj.weight", l) ||
            !expect_tensor_fmt(pack, q_dt, 2u, HY41_HIDDEN_SIZE, HY41_DFLY_INTERMEDIATE_SIZE, 0, 0, error, error_size, "model.dfly_layers.%u.mlp.down_proj.weight", l)) {
            return false;
        }
        if (expect_quantized) {
            if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, q_dim / 128u, HY41_Q_LORA_RANK / 128u, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.q_b_proj.weight_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, v_dim / 128u, HY41_HIDDEN_SIZE / 128u, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.linear_gate.weight_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HIDDEN_SIZE / 128u, v_dim / 128u, 0, 0, error, error_size, "model.dfly_layers.%u.self_attn.o_proj.weight_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_DFLY_INTERMEDIATE_SIZE / 128u, HY41_HIDDEN_SIZE / 128u, 0, 0, error, error_size, "model.dfly_layers.%u.mlp.gate_proj.weight_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_DFLY_INTERMEDIATE_SIZE / 128u, HY41_HIDDEN_SIZE / 128u, 0, 0, error, error_size, "model.dfly_layers.%u.mlp.up_proj.weight_scale", l) ||
                !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_HIDDEN_SIZE / 128u, HY41_DFLY_INTERMEDIATE_SIZE / 128u, 0, 0, error, error_size, "model.dfly_layers.%u.mlp.down_proj.weight_scale", l)) {
                return false;
            }
        }
    }
    if (!expect_tensor(pack, "model.dfly_layers.final_norm.weight", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        (expect_quantized && !expect_tensor(pack, "model.dfly_layers.lm_head.weight", q_dt, 2u, HY41_VOCAB_SIZE, HY41_HIDDEN_SIZE, 0, 0, error, error_size)) ||
        (expect_quantized && !expect_tensor(pack, "model.dfly_layers.lm_head.weight_scale", HY41_DTYPE_BF16, 2u, HY41_VOCAB_SIZE / 128u, HY41_HIDDEN_SIZE / 128u, 0, 0, error, error_size)) ||
        !expect_tensor(pack, "model.dfly_layers.mtp_fusion.eh_proj.weight", HY41_DTYPE_BF16, 2u, HY41_HIDDEN_SIZE, 2u * HY41_HIDDEN_SIZE, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.mtp_fusion.enorm.weight", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.mtp_fusion.hnorm.weight", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.mtp_fusion.gate", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.mtp_fusion.gate1", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.mtp_fusion.gate2", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.confidence_head.proj.weight", HY41_DTYPE_BF16, 2u, 1u, HY41_DFLY_CONF_DIM, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.confidence_head.proj.bias", HY41_DTYPE_BF16, 1u, 1u, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.logit_correction.hidden_norm.weight", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.logit_correction.embed_norm.weight", HY41_DTYPE_BF16, 1u, HY41_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "model.dfly_layers.logit_correction.slot_scale", HY41_DTYPE_BF16, 1u, HY41_DFLY_LC_NUM_SLOTS, 0, 0, 0, error, error_size)) {
        return false;
    }
    if (expect_quantized) {
        if (!expect_tensor(pack, "model.dfly_layers.logit_correction.gate_proj.weight_packed", HY41_DTYPE_I32, 2u, HY41_DFLY_LC_INTERMEDIATE, (2u * HY41_HIDDEN_SIZE) / 8u, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.gate_proj.weight_scale",  HY41_DTYPE_BF16, 2u, HY41_DFLY_LC_INTERMEDIATE, (2u * HY41_HIDDEN_SIZE) / 128u, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.up_proj.weight_packed",   HY41_DTYPE_I32, 2u, HY41_DFLY_LC_INTERMEDIATE, (2u * HY41_HIDDEN_SIZE) / 8u, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.up_proj.weight_scale",    HY41_DTYPE_BF16, 2u, HY41_DFLY_LC_INTERMEDIATE, (2u * HY41_HIDDEN_SIZE) / 128u, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.down_proj.weight_packed", HY41_DTYPE_I32, 2u, HY41_DFLY_LC_RANK, HY41_DFLY_LC_INTERMEDIATE / 8u, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.down_proj.weight_scale",  HY41_DTYPE_BF16, 2u, HY41_DFLY_LC_RANK, HY41_DFLY_LC_INTERMEDIATE / 128u, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.out_proj.weight_packed",  HY41_DTYPE_I32, 2u, HY41_VOCAB_SIZE, HY41_DFLY_LC_RANK / 8u, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.out_proj.weight_scale",   HY41_DTYPE_BF16, 2u, HY41_VOCAB_SIZE, HY41_DFLY_LC_RANK / 128u, 0, 0, error, error_size)) {
            return false;
        }
    } else {
        if (!expect_tensor(pack, "model.dfly_layers.logit_correction.gate_proj.weight", HY41_DTYPE_BF16, 2u, HY41_DFLY_LC_INTERMEDIATE, 2u * HY41_HIDDEN_SIZE, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.up_proj.weight",   HY41_DTYPE_BF16, 2u, HY41_DFLY_LC_INTERMEDIATE, 2u * HY41_HIDDEN_SIZE, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.down_proj.weight", HY41_DTYPE_BF16, 2u, HY41_DFLY_LC_RANK, HY41_DFLY_LC_INTERMEDIATE, 0, 0, error, error_size) ||
            !expect_tensor(pack, "model.dfly_layers.logit_correction.out_proj.weight",  HY41_DTYPE_BF16, 2u, HY41_VOCAB_SIZE, HY41_DFLY_LC_RANK, 0, 0, error, error_size)) {
            return false;
        }
    }
    return true;
}

bool hy41_pack_validate_vision(const hy41_pack_file *pack,
                               char                 *error,
                               size_t                error_size)
{
    if (!pack || pack->header.role != HY41_PACK_ROLE_VISION) {
        return set_err(error, error_size, "vision pack: wrong role");
    }
    if (!expect_tensor(pack, "vit.embeddings.patch_embedding.weight", HY41_DTYPE_BF16, 4u, HY41_VIT_HIDDEN_SIZE, 3u, HY41_VIT_PATCH_SIZE, HY41_VIT_PATCH_SIZE, error, error_size) ||
        !expect_tensor(pack, "vit.embeddings.patch_embedding.bias",   HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "vit.embeddings.position_embedding.weight", HY41_DTYPE_BF16, 2u, 16385u, HY41_VIT_HIDDEN_SIZE, 0, 0, error, error_size) ||
        !expect_tensor(pack, "vit.perceive.norm.weight", HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "vit.perceive.proj.0.weight", HY41_DTYPE_BF16, 4u, HY41_VIT_HIDDEN_SIZE * 4u, HY41_VIT_HIDDEN_SIZE, HY41_VIT_SPATIAL_MERGE, HY41_VIT_SPATIAL_MERGE, error, error_size) ||
        !expect_tensor(pack, "vit.perceive.proj.0.bias",   HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE * 4u, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "vit.perceive.proj.2.weight", HY41_DTYPE_BF16, 4u, HY41_VIT_OUT_HIDDEN_SIZE, HY41_VIT_HIDDEN_SIZE * 4u, 1u, 1u, error, error_size) ||
        !expect_tensor(pack, "vit.perceive.proj.2.bias",   HY41_DTYPE_BF16, 1u, HY41_VIT_OUT_HIDDEN_SIZE, 0, 0, 0, error, error_size) ||
        !expect_tensor(pack, "vit.perceive.image_newline", HY41_DTYPE_BF16, 1u, HY41_VIT_OUT_HIDDEN_SIZE, 0, 0, 0, error, error_size)) {
        return false;
    }
    for (uint32_t l = 0u; l < HY41_VIT_LAYER_COUNT; ++l) {
        if (!expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.input_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.input_layernorm.bias", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.post_attention_layernorm.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.post_attention_layernorm.bias", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_VIT_HIDDEN_SIZE, HY41_VIT_HIDDEN_SIZE, 0, 0, error, error_size, "vit.layers.%u.self_attn.q_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.self_attn.q_proj.bias", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_VIT_HIDDEN_SIZE, HY41_VIT_HIDDEN_SIZE, 0, 0, error, error_size, "vit.layers.%u.self_attn.k_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.self_attn.k_proj.bias", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_VIT_HIDDEN_SIZE, HY41_VIT_HIDDEN_SIZE, 0, 0, error, error_size, "vit.layers.%u.self_attn.v_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.self_attn.v_proj.bias", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_VIT_HIDDEN_SIZE, HY41_VIT_HIDDEN_SIZE, 0, 0, error, error_size, "vit.layers.%u.self_attn.o_proj.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.self_attn.o_proj.bias", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_VIT_INTERMEDIATE_SIZE, HY41_VIT_HIDDEN_SIZE, 0, 0, error, error_size, "vit.layers.%u.mlp.dense_h_to_4h.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_INTERMEDIATE_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.mlp.dense_h_to_4h.bias", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 2u, HY41_VIT_HIDDEN_SIZE, HY41_VIT_INTERMEDIATE_SIZE, 0, 0, error, error_size, "vit.layers.%u.mlp.dense_4h_to_h.weight", l) ||
            !expect_tensor_fmt(pack, HY41_DTYPE_BF16, 1u, HY41_VIT_HIDDEN_SIZE, 0, 0, 0, error, error_size, "vit.layers.%u.mlp.dense_4h_to_h.bias", l)) {
            return false;
        }
    }
    return true;
}

uint32_t hy41_normalize_prefill_chunk(uint32_t max_chunk_tokens)
{
    return (max_chunk_tokens > 0u && max_chunk_tokens <= HY41_MAX_PREFILL_CHUNK)
               ? max_chunk_tokens : HY41_DEFAULT_PREFILL_CHUNK;
}

uint32_t hy41_swa_ring_capacity(uint32_t max_chunk_tokens)
{
    const uint32_t chunk     = hy41_normalize_prefill_chunk(max_chunk_tokens);
    const uint32_t max_write = (chunk > HY41_DFLY_BLOCK_SIZE) ? chunk : HY41_DFLY_BLOCK_SIZE;
    const uint32_t need      = (HY41_SWA_WINDOW - 1u) + max_write;
    const uint32_t min_cap   = HY41_SWA_WINDOW + HY41_SWA_RING_MIN_MARGIN;
    return (need > min_cap) ? need : min_cap;
}

/* ---------------- Memory Budget Estimator ---------------- */

static uint64_t scratch_span_256(uint64_t bytes)
{
    return (bytes + UINT64_C(255)) & ~UINT64_C(255);
}

uint64_t hy41_estimate_scratch_bytes(hy41_variant variant,
                                     uint32_t     max_context,
                                     uint32_t     max_chunk_tokens,
                                     bool         with_dfly)
{
    if (max_context == 0u || max_context > HY41_MAX_CONTEXT) return 0u;
    const uint64_t C = (uint64_t)hy41_normalize_prefill_chunk(max_chunk_tokens);
    const uint64_t max_groups = ((uint64_t)max_context + HY41_INDEX_COMPRESS_RATIO - 1u) / HY41_INDEX_COMPRESS_RATIO;
    const uint64_t max_emit_g = (C / 4u) + 2u;
    const uint64_t max_M      = C * HY41_EXPERTS_PER_TOK;

    /* Mapped host/device staging (tok_ids, pos, pos_xyz, idx_first_pos_xyz, 4x Engram slices). */
    uint64_t mapped = C * (4u + 4u + 12u) + max_emit_g * 12u +
                      HY41_ENGRAM_LAYER_COUNT * C * (HY41_ENGRAM_COLS_PER_LAYER * HY41_ENGRAM_BF16_ROW_BYTES +
                                                     HY41_ENGRAM_COLS_PER_LAYER + 1u);

    /* Per-chunk device activation scratch (exact match to alloc_caches_and_scratch in hy41_worker.cu). */
    const uint64_t per_tok_f32 =
        HY41_HC_DIM + HY41_HIDDEN_SIZE + HY41_HC_MULT + HY41_ENGRAM_FLAT_DIM + HY41_ENGRAM_KV_OUT_DIM +
        HY41_Q_LORA_RANK + HY41_SWA_HEADS * HY41_QK_HEAD_DIM + HY41_SWA_HEADS * HY41_KV_CACHE_DIM +
        HY41_KV_CACHE_DIM + 2u * HY41_SWA_HEADS * HY41_V_HEAD_DIM +
        HY41_HIDDEN_SIZE +
        HY41_INDEX_HEAD_DIM + HY41_INDEX_Q_DIM + HY41_INDEX_HEADS + HY41_INDEX_TOP_K +
        2u * HY41_DENSE_INTERMEDIATE_SIZE + HY41_ROUTED_EXPERTS + 2u * HY41_EXPERTS_PER_TOK +
        HY41_ROUTED_LATENT_SIZE + HY41_EXPERTS_PER_TOK * HY41_MOE_INTERMEDIATE_SIZE +
        HY41_ROUTED_LATENT_SIZE + 2u * HY41_HIDDEN_SIZE + 2u * HY41_MOE_INTERMEDIATE_SIZE;
    uint64_t dev = C * per_tok_f32 * 4u + max_emit_g * (4u * HY41_INDEX_HEAD_DIM + 1u) * 4u;
    dev += hy41_attn_workspace_floats((uint32_t)C, (uint32_t)max_groups) * 4u;

    /* MoE grouped/wave scratch + BF16 double-buffered staging buffers. */
    if (variant == HY41_VARIANT_BF16_NATIVE) {
        const uint64_t max_tiles = HY41_ROUTED_EXPERTS + (max_M + 7u) / 8u + 16u;
        mapped += max_M * (4u + 4u + 4u) + max_tiles * (8u + 4u + 4u);
        mapped += 16u * HY41_BF16_EXPERT_TOTAL_BYTES; /* 16 x 13.5 MiB mapped NVMe staging */
        dev    += max_M * HY41_ROUTED_LATENT_SIZE * (2u + 4u);
    } else {
        const uint64_t max_tiles = (max_M < (512u + (max_M + 15u) / 16u)) ? max_M : (512u + (max_M + 15u) / 16u);
        /* Mirror make_moe_grouped_layout. Each array starts at a 256-byte boundary. */
        dev += 2u * scratch_span_256(max_M * 4u) +
               3u * scratch_span_256(max_tiles * 4u) + scratch_span_256(4u) +
               scratch_span_256(max_M * HY41_ROUTED_LATENT_SIZE * 2u) +
               scratch_span_256(max_M * HY41_MOE_INTERMEDIATE_SIZE * 2u) +
               scratch_span_256(max_M * HY41_ROUTED_LATENT_SIZE * 4u);
    }

    /* Fixed final head + atomic IndexPool rewind staging + logits/argmax. */
    dev += (HY41_HIDDEN_SIZE + HY41_DSA_LAYER_COUNT * 4u * HY41_INDEX_HEAD_DIM + HY41_VOCAB_SIZE + 2u) * 4u;

    if (with_dfly) {
        const uint64_t dfly_topk_stride = HY41_INDEX_TOP_K + HY41_DFLY_BLOCK_SIZE;
        dev += ((HY41_DFLY_LC_NUM_SLOTS + 3u) * HY41_HIDDEN_SIZE +
                2u * HY41_DFLY_LC_NUM_SLOTS * HY41_DFLY_INTERMEDIATE_SIZE +
                (HY41_DFLY_LC_NUM_SLOTS + 1u + HY41_DFLY_BLOCK_SIZE) * HY41_VOCAB_SIZE +
                2u * HY41_DFLY_LC_INTERMEDIATE + HY41_DFLY_LC_RANK +
                HY41_DFLY_LAYER_COUNT * HY41_DFLY_LC_NUM_SLOTS * dfly_topk_stride +
                HY41_DFLY_BLOCK_SIZE * HY41_HIDDEN_SIZE +
                HY41_DFLY_LAYER_COUNT * HY41_DFLY_BLOCK_SIZE * HY41_INDEX_TOP_K) * 4u;
        mapped += 4u * HY41_DFLY_BLOCK_SIZE * 4u;
    }
    return dev + mapped;
}

bool hy41_estimate_memory_budget(hy41_variant        variant,
                                 bool                engram_q8_0,
                                 uint32_t            max_context,
                                 uint32_t            n_slots,
                                 uint32_t            max_chunk_tokens,
                                 bool                with_dfly,
                                 bool                with_vision_resident,
                                 uint64_t            target_ram_bytes,
                                 hy41_memory_budget *out)
{
    if (!out || max_context == 0u || max_context > HY41_MAX_CONTEXT || n_slots == 0u) return false;
    memset(out, 0, sizeof *out);

    /* Static and DFly arenas for the reference bundles, with the worker's 256-byte
     * tensor alignment. File headers, directories and disk padding stay on disk.
     * FP8/Q8 repacks use the nearest reference backbone as an estimate. */
    const bool fp8_attn = (variant == HY41_VARIANT_INT4_NATIVE || variant == HY41_VARIANT_FP8_PACKED);
    out->static_bytes = fp8_attn ? UINT64_C(9846883328) : UINT64_C(14015512576);

    switch (variant) {
        case HY41_VARIANT_INT4_NATIVE:
            out->experts_bytes = HY41_INT4_ALL_EXPERTS_BYTES;
            break;
        case HY41_VARIANT_BF16_NATIVE:
            /* 41 * 512 * (3072*1536 + 1536*1536) * 2 B */
            out->experts_bytes = HY41_BF16_ALL_EXPERTS_BYTES;
            break;
        case HY41_VARIANT_FP8_PACKED:
            /* 41 * 512 * (3072*1536 + 1536*1536) * (1 + 2/16384) B */
            out->experts_bytes = UINT64_C(148584579072);
            break;
        case HY41_VARIANT_Q8_PACKED:
            /* 41 * 512 * (3072*1536 + 1536*1536) / 32 * 34 B */
            out->experts_bytes = UINT64_C(157851844608);
            break;
        case HY41_VARIANT_INT8_G128:
            out->experts_bytes = HY41_INT8_ALL_EXPERTS_BYTES;
            break;
        default:
            return false;
    }

    out->dfly_bytes       = with_dfly ? (fp8_attn ? UINT64_C(1277714176) : UINT64_C(1704231936)) : 0u;
    out->vision_bytes     = with_vision_resident ? UINT64_C(933879808) : 0u;
    out->engram_ssd_bytes = engram_q8_0 ? HY41_ENGRAM_TOTAL_Q8_0_BYTES : HY41_ENGRAM_TOTAL_BF16_BYTES;

    /* 12 DSA layers: FP16 [576] = 1,152 B/tok/layer. */
    out->kv_cache_bytes = (uint64_t)n_slots * (uint64_t)max_context * HY41_DSA_LAYER_COUNT * (HY41_KV_CACHE_DIM * 2u);
    /* 12 IndexPool pooled-key caches: (max_context / 4) * 128 * 2 B per DSA layer. */
    const uint64_t n_groups = ((uint64_t)max_context + HY41_INDEX_COMPRESS_RATIO - 1u) / HY41_INDEX_COMPRESS_RATIO;
    out->indexpool_cache_bytes = (uint64_t)n_slots * n_groups * HY41_DSA_LAYER_COUNT * (HY41_INDEX_HEAD_DIM * 2u);
    /* Each slot also keeps four FP32 carry rows and a 16-row rewind ring per
     * DSA layer. The worker charges DFly hidden state and top-k snapshots to KV. */
    out->indexpool_cache_bytes += (uint64_t)n_slots * HY41_DSA_LAYER_COUNT *
                                  (4u + 16u) * HY41_INDEX_HEAD_DIM * sizeof(float);
    if (with_dfly) {
        out->kv_cache_bytes += (uint64_t)n_slots * (HY41_HIDDEN_SIZE * sizeof(float) +
                               HY41_DFLY_LAYER_COUNT * HY41_INDEX_TOP_K * sizeof(int32_t));
    }
    /* 30 SWA layers: sliding ring buffer sized for simultaneous chunk writes without overwrite. */
    const uint64_t swa_ring = hy41_swa_ring_capacity(max_chunk_tokens);
    out->swa_cache_bytes = (uint64_t)n_slots * swa_ring * HY41_SWA_LAYER_COUNT * (HY41_KV_CACHE_DIM * 2u);
    /* Exact chunk/context device + mapped scratch + 512 MiB HIP/KFD runtime headroom. */
    uint64_t exact_scratch = hy41_estimate_scratch_bytes(variant, max_context, max_chunk_tokens, with_dfly);
    /* The footprint above includes every BF16 expert. init_bf16_experts returns
     * before allocating mapped streaming buffers for this resident case. */
    if (variant == HY41_VARIANT_BF16_NATIVE) exact_scratch -= 16u * HY41_BF16_EXPERT_TOTAL_BYTES;
    out->scratch_overhead_bytes = exact_scratch + UINT64_C(536870912);

    out->total_ram_bytes = out->static_bytes + out->experts_bytes + out->dfly_bytes +
                           out->vision_bytes + out->kv_cache_bytes + out->indexpool_cache_bytes +
                           out->swa_cache_bytes + out->scratch_overhead_bytes;
    out->fits_target_ram = (target_ram_bytes == 0u) || (out->total_ram_bytes <= target_ram_bytes);
    return true;
}

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ds41_tokenizer.h"

#include "ds41_architecture.h"
#include "k3_json.h"

#include <unicode/uregex.h>
#include <unicode/utext.h>
#include <unicode/utypes.h>

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    DS41_VOCAB_HASH_CAP = 1u << 18, /* 262,144 slots for 127,997 normal tokens (~49% load) */
    DS41_MERGE_HASH_CAP = 1u << 19, /* 524,288 slots for 127,741 BPE merges (~24% load) */
    DS41_PRE_PASSES     = 3u
};

/* Exact DeepSeek-V4.1 (joyai-llm / deepseek3-llm) 3-pass cascading pre-tokenizer regexes
 * matching llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM. */
static const char *DS41_PRE_PATTERNS[DS41_PRE_PASSES] = {
    "\\p{N}{1,3}",
    "[\\u4E00-\\u9FA5\\u3040-\\u309F\\u30A0-\\u30FF]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
    "[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
    " ?[\\p{P}\\p{S}]+[\\r\\n]*|"
    "\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|"
    "\\s+"
};

typedef struct {
    uint32_t offset;
    uint32_t size;
    uint8_t  token_type; /* 1=normal, 3=control, 4=user-defined */
    bool     is_special;
} ds41_vocab_piece;

typedef struct {
    uint64_t hash;
    uint32_t token_id;
    bool     used;
} ds41_vocab_entry;

typedef struct {
    uint64_t key; /* ((uint64_t)left_id << 32) | right_id */
    uint32_t rank;
    uint32_t merged_id;
    bool     used;
} ds41_merge_entry;

struct ds41_tokenizer {
    uint32_t            vocab_size;
    uint8_t            *piece_data;
    size_t              piece_data_size;
    size_t              piece_data_cap;
    ds41_vocab_piece   *pieces;
    ds41_vocab_entry   *vocab_hash;
    ds41_merge_entry   *merge_hash;
    uint32_t            byte_ids[256];
    URegularExpression *pre_re[DS41_PRE_PASSES];
};

static bool fail(char *error, size_t size, const char *fmt, ...)
{
    if (error && size > 0u) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return false;
}

static uint64_t fnv1a_bytes(const uint8_t *data, size_t len)
{
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t mix64(uint64_t x)
{
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

/* ---------------- GPT-2 byte-unicode reverse mapping ---------------- */

static int16_t g_ds41_gpt2_u2b[512];
static bool    g_ds41_gpt2_ready = false;

static void init_gpt2_u2b(void)
{
    if (g_ds41_gpt2_ready) return;
    for (int i = 0; i < 512; ++i) g_ds41_gpt2_u2b[i] = -1;
    bool used[256];
    memset(used, 0, sizeof used);
    for (int b = 33; b <= 126; ++b)  { g_ds41_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 161; b <= 172; ++b) { g_ds41_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 174; b <= 255; ++b) { g_ds41_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (!used[b]) g_ds41_gpt2_u2b[next_cp++] = (int16_t)b;
    }
    g_ds41_gpt2_ready = true;
}

static bool decode_gpt2_utf8_to_bytes(const uint8_t *src,
                                      size_t         src_len,
                                      uint8_t       *dst,
                                      size_t         dst_cap,
                                      size_t        *out_len)
{
    size_t i = 0u, o = 0u;
    while (i < src_len) {
        uint32_t cp = 0u;
        const uint8_t c0 = src[i];
        if (c0 < 0x80u) {
            cp = c0;
            i += 1u;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < src_len) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6u) | (uint32_t)(src[i + 1u] & 0x3Fu);
            i += 2u;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < src_len) {
            cp = ((uint32_t)(c0 & 0x0Fu) << 12u) |
                 ((uint32_t)(src[i + 1u] & 0x3Fu) << 6u) |
                 (uint32_t)(src[i + 2u] & 0x3Fu);
            i += 3u;
        } else {
            return false;
        }
        if (cp >= 512u || g_ds41_gpt2_u2b[cp] < 0) return false;
        if (o >= dst_cap) return false;
        dst[o++] = (uint8_t)g_ds41_gpt2_u2b[cp];
    }
    *out_len = o;
    return true;
}

/* ---------------- Buffered GGUF KV reader ---------------- */

typedef struct {
    int      fd;
    uint64_t file_size;
    uint64_t pos;
    uint8_t *buf;
    size_t   buf_cap;
    size_t   buf_len;
    size_t   buf_off;
} gbuf_reader;

static bool gr_init(gbuf_reader *r, int fd, uint64_t file_size)
{
    memset(r, 0, sizeof *r);
    r->fd = fd;
    r->file_size = file_size;
    r->buf_cap = 262144u;
    r->buf = (uint8_t *)malloc(r->buf_cap);
    return r->buf != NULL;
}

static void gr_free(gbuf_reader *r)
{
    free(r->buf);
    r->buf = NULL;
}

static bool gr_read(gbuf_reader *r, void *out, size_t n)
{
    uint8_t *dst = (uint8_t *)out;
    while (n > 0u) {
        if (r->buf_off == r->buf_len) {
            if (r->pos >= r->file_size) return false;
            const uint64_t rem = r->file_size - r->pos;
            const size_t want = (rem < r->buf_cap) ? (size_t)rem : r->buf_cap;
            ssize_t got = pread(r->fd, r->buf, want, (off_t)r->pos);
            if (got <= 0) return false;
            r->buf_len = (size_t)got;
            r->buf_off = 0u;
            r->pos += (uint64_t)got;
        }
        const size_t avail = r->buf_len - r->buf_off;
        const size_t take = (n < avail) ? n : avail;
        if (dst) {
            memcpy(dst, r->buf + r->buf_off, take);
            dst += take;
        }
        r->buf_off += take;
        n -= take;
    }
    return true;
}

static bool gr_skip(gbuf_reader *r, uint64_t n)
{
    const size_t avail = r->buf_len - r->buf_off;
    if (n <= (uint64_t)avail) {
        r->buf_off += (size_t)n;
        return true;
    }
    n -= (uint64_t)avail;
    r->buf_off = r->buf_len = 0u;
    if (n > r->file_size - r->pos) return false;
    r->pos += n;
    return true;
}

static bool gr_u32(gbuf_reader *r, uint32_t *v) { return gr_read(r, v, 4u); }
static bool gr_u64(gbuf_reader *r, uint64_t *v) { return gr_read(r, v, 8u); }

static bool gr_read_str(gbuf_reader *r, char **out, size_t *out_len, size_t max_len)
{
    uint64_t len = 0u;
    if (!gr_u64(r, &len) || len > max_len) return false;
    char *s = (char *)malloc((size_t)len + 1u);
    if (!s) return false;
    if (len > 0u && !gr_read(r, s, (size_t)len)) {
        free(s);
        return false;
    }
    s[len] = '\0';
    *out = s;
    if (out_len) *out_len = (size_t)len;
    return true;
}

static bool gr_skip_val(gbuf_reader *r, uint32_t vtype)
{
    switch (vtype) {
    case 0u: case 1u: case 7u: return gr_skip(r, 1u);
    case 2u: case 3u:          return gr_skip(r, 2u);
    case 4u: case 5u: case 6u: return gr_skip(r, 4u);
    case 10u: case 11u: case 12u: return gr_skip(r, 8u);
    case 8u: {
        uint64_t len = 0u;
        return gr_u64(r, &len) && gr_skip(r, len);
    }
    case 9u: {
        uint32_t et = 0u;
        uint64_t ln = 0u;
        if (!gr_u32(r, &et) || !gr_u64(r, &ln)) return false;
        if (et == 8u) {
            for (uint64_t i = 0u; i < ln; ++i) {
                uint64_t sl = 0u;
                if (!gr_u64(r, &sl) || !gr_skip(r, sl)) return false;
            }
            return true;
        }
        uint64_t esz = 0u;
        if (et == 0u || et == 1u || et == 7u) esz = 1u;
        else if (et == 2u || et == 3u) esz = 2u;
        else if (et == 4u || et == 5u || et == 6u) esz = 4u;
        else if (et == 10u || et == 11u || et == 12u) esz = 8u;
        else return false;
        return gr_skip(r, esz * ln);
    }
    default:
        return false;
    }
}

/* ---------------- Piece Storage & Hash Tables ---------------- */

static bool append_piece(ds41_tokenizer *tok, const uint8_t *bytes, size_t len, uint32_t *out_off)
{
    if (tok->piece_data_size + len > tok->piece_data_cap) {
        size_t ncap = tok->piece_data_cap ? tok->piece_data_cap * 2u : (2u << 20);
        while (ncap < tok->piece_data_size + len) ncap *= 2u;
        uint8_t *nb = (uint8_t *)realloc(tok->piece_data, ncap);
        if (!nb) return false;
        tok->piece_data = nb;
        tok->piece_data_cap = ncap;
    }
    *out_off = (uint32_t)tok->piece_data_size;
    if (len > 0u) memcpy(tok->piece_data + tok->piece_data_size, bytes, len);
    tok->piece_data_size += len;
    return true;
}

static bool vocab_insert(ds41_tokenizer *tok, uint32_t id)
{
    const ds41_vocab_piece *p = &tok->pieces[id];
    const uint8_t *b = tok->piece_data + p->offset;
    const uint64_t h = fnv1a_bytes(b, p->size);
    const uint32_t mask = DS41_VOCAB_HASH_CAP - 1u;
    uint32_t slot = (uint32_t)h & mask;
    for (uint32_t step = 0u; step < DS41_VOCAB_HASH_CAP; ++step) {
        ds41_vocab_entry *e = &tok->vocab_hash[slot];
        if (!e->used) {
            e->used = true;
            e->hash = h;
            e->token_id = id;
            return true;
        }
        if (e->hash == h) {
            const ds41_vocab_piece *ep = &tok->pieces[e->token_id];
            if (ep->size == p->size && memcmp(tok->piece_data + ep->offset, b, p->size) == 0) {
                /* Keep lowest ID if duplicate byte spelling exists */
                return true;
            }
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

static bool vocab_lookup(const ds41_tokenizer *tok, const uint8_t *bytes, size_t len, uint32_t *out_id)
{
    const uint64_t h = fnv1a_bytes(bytes, len);
    const uint32_t mask = DS41_VOCAB_HASH_CAP - 1u;
    uint32_t slot = (uint32_t)h & mask;
    for (uint32_t step = 0u; step < DS41_VOCAB_HASH_CAP; ++step) {
        const ds41_vocab_entry *e = &tok->vocab_hash[slot];
        if (!e->used) return false;
        if (e->hash == h) {
            const ds41_vocab_piece *p = &tok->pieces[e->token_id];
            if (p->size == len && (len == 0u || memcmp(tok->piece_data + p->offset, bytes, len) == 0)) {
                *out_id = e->token_id;
                return true;
            }
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

static bool merge_insert(ds41_tokenizer *tok, uint32_t left_id, uint32_t right_id, uint32_t rank, uint32_t merged_id)
{
    const uint64_t key = ((uint64_t)left_id << 32) | (uint64_t)right_id;
    const uint32_t mask = DS41_MERGE_HASH_CAP - 1u;
    uint32_t slot = (uint32_t)mix64(key) & mask;
    for (uint32_t step = 0u; step < DS41_MERGE_HASH_CAP; ++step) {
        ds41_merge_entry *e = &tok->merge_hash[slot];
        if (!e->used) {
            e->used = true;
            e->key = key;
            e->rank = rank;
            e->merged_id = merged_id;
            return true;
        }
        if (e->key == key) return true;
        slot = (slot + 1u) & mask;
    }
    return false;
}

static bool merge_lookup(const ds41_tokenizer *tok, uint32_t left_id, uint32_t right_id,
                         uint32_t *out_rank, uint32_t *out_merged)
{
    const uint64_t key = ((uint64_t)left_id << 32) | (uint64_t)right_id;
    const uint32_t mask = DS41_MERGE_HASH_CAP - 1u;
    uint32_t slot = (uint32_t)mix64(key) & mask;
    for (uint32_t step = 0u; step < DS41_MERGE_HASH_CAP; ++step) {
        const ds41_merge_entry *e = &tok->merge_hash[slot];
        if (!e->used) return false;
        if (e->key == key) {
            *out_rank = e->rank;
            *out_merged = e->merged_id;
            return true;
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

static bool compile_pretokenizers(ds41_tokenizer *tok, char *error, size_t error_size)
{
    for (uint32_t p = 0u; p < DS41_PRE_PASSES; ++p) {
        UErrorCode uerr = U_ZERO_ERROR;
        UParseError perr;
        memset(&perr, 0, sizeof perr);
        tok->pre_re[p] = uregex_openC(DS41_PRE_PATTERNS[p],
                                      UREGEX_ERROR_ON_UNKNOWN_ESCAPES,
                                      &perr, &uerr);
        if (U_FAILURE(uerr) || !tok->pre_re[p]) {
            return fail(error, error_size, "compiling joyai-llm ICU regex[%u] failed at %d: %s",
                        p, perr.offset, u_errorName(uerr));
        }
    }
    return true;
}

/* ---------------- Tokenizer Creation / Destruction ---------------- */

typedef struct {
    char  *data;
    size_t len;
} raw_str_item;

static void free_raw_str_array(raw_str_item *arr, size_t n)
{
    if (!arr) return;
    for (size_t i = 0u; i < n; ++i) free(arr[i].data);
    free(arr);
}

bool ds41_tokenizer_create(ds41_tokenizer **out,
                           const char      *gguf_path,
                           char            *error,
                           size_t           error_size)
{
    if (!out || !gguf_path) return fail(error, error_size, "invalid ds41_tokenizer_create args");
    *out = NULL;
    init_gpt2_u2b();

    int fd = open(gguf_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return fail(error, error_size, "failed to open %s: %s", gguf_path, strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        close(fd);
        return fail(error, error_size, "invalid GGUF file %s", gguf_path);
    }

    gbuf_reader r;
    if (!gr_init(&r, fd, (uint64_t)st.st_size)) {
        close(fd);
        return fail(error, error_size, "OOM initializing GGUF reader");
    }

    char magic[4];
    uint32_t ver = 0u;
    uint64_t n_tensors = 0u, n_kv = 0u;
    if (!gr_read(&r, magic, 4u) || memcmp(magic, "GGUF", 4u) != 0 ||
        !gr_u32(&r, &ver) || (ver != 2u && ver != 3u) ||
        !gr_u64(&r, &n_tensors) || !gr_u64(&r, &n_kv)) {
        gr_free(&r);
        close(fd);
        return fail(error, error_size, "invalid GGUF header in %s", gguf_path);
    }

    raw_str_item *raw_tokens = NULL;
    size_t raw_token_count = 0u;
    int32_t *token_types = NULL;
    size_t token_type_count = 0u;
    raw_str_item *raw_merges = NULL;
    size_t raw_merge_count = 0u;

    for (uint64_t k = 0u; k < n_kv; ++k) {
        char *key = NULL;
        uint32_t vtype = 0u;
        if (!gr_read_str(&r, &key, NULL, 4096u) || !gr_u32(&r, &vtype)) {
            free(key);
            goto read_fail;
        }
        if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vtype == 9u) {
            uint32_t et = 0u;
            uint64_t ln = 0u;
            if (!gr_u32(&r, &et) || !gr_u64(&r, &ln) || et != 8u || ln != DS41_TOKEN_VOCAB_SIZE) {
                free(key);
                goto read_fail;
            }
            raw_tokens = (raw_str_item *)calloc((size_t)ln, sizeof(*raw_tokens));
            if (!raw_tokens) { free(key); goto read_fail; }
            raw_token_count = (size_t)ln;
            for (size_t i = 0u; i < raw_token_count; ++i) {
                if (!gr_read_str(&r, &raw_tokens[i].data, &raw_tokens[i].len, 65536u)) {
                    free(key);
                    goto read_fail;
                }
            }
            free(key);
            continue;
        }
        if (strcmp(key, "tokenizer.ggml.token_type") == 0 && vtype == 9u) {
            uint32_t et = 0u;
            uint64_t ln = 0u;
            if (!gr_u32(&r, &et) || !gr_u64(&r, &ln) || et != 5u || ln != DS41_TOKEN_VOCAB_SIZE) {
                free(key);
                goto read_fail;
            }
            token_types = (int32_t *)malloc((size_t)ln * sizeof(int32_t));
            if (!token_types) { free(key); goto read_fail; }
            token_type_count = (size_t)ln;
            if (!gr_read(&r, token_types, (size_t)ln * sizeof(int32_t))) {
                free(key);
                goto read_fail;
            }
            free(key);
            continue;
        }
        if (strcmp(key, "tokenizer.ggml.merges") == 0 && vtype == 9u) {
            uint32_t et = 0u;
            uint64_t ln = 0u;
            if (!gr_u32(&r, &et) || !gr_u64(&r, &ln) || et != 8u || ln > 500000u) {
                free(key);
                goto read_fail;
            }
            raw_merges = (raw_str_item *)calloc((size_t)ln, sizeof(*raw_merges));
            if (!raw_merges) { free(key); goto read_fail; }
            raw_merge_count = (size_t)ln;
            for (size_t i = 0u; i < raw_merge_count; ++i) {
                if (!gr_read_str(&r, &raw_merges[i].data, &raw_merges[i].len, 65536u)) {
                    free(key);
                    goto read_fail;
                }
            }
            free(key);
            continue;
        }
        free(key);
        if (!gr_skip_val(&r, vtype)) goto read_fail;
    }

    gr_free(&r);
    close(fd);
    fd = -1;

    if (!raw_tokens || !raw_merges || raw_token_count != DS41_TOKEN_VOCAB_SIZE) {
        free_raw_str_array(raw_tokens, raw_token_count);
        free_raw_str_array(raw_merges, raw_merge_count);
        free(token_types);
        return fail(error, error_size, "missing tokens/merges in %s", gguf_path);
    }

    ds41_tokenizer *tok = (ds41_tokenizer *)calloc(1u, sizeof(*tok));
    if (!tok) {
        free_raw_str_array(raw_tokens, raw_token_count);
        free_raw_str_array(raw_merges, raw_merge_count);
        free(token_types);
        return fail(error, error_size, "OOM allocating ds41_tokenizer");
    }
    tok->vocab_size = DS41_TOKEN_VOCAB_SIZE;
    tok->pieces = (ds41_vocab_piece *)calloc(tok->vocab_size, sizeof(*tok->pieces));
    tok->vocab_hash = (ds41_vocab_entry *)calloc(DS41_VOCAB_HASH_CAP, sizeof(*tok->vocab_hash));
    tok->merge_hash = (ds41_merge_entry *)calloc(DS41_MERGE_HASH_CAP, sizeof(*tok->merge_hash));
    if (!tok->pieces || !tok->vocab_hash || !tok->merge_hash) {
        free_raw_str_array(raw_tokens, raw_token_count);
        free_raw_str_array(raw_merges, raw_merge_count);
        free(token_types);
        ds41_tokenizer_destroy(tok);
        return fail(error, error_size, "OOM allocating tokenizer tables");
    }

    uint8_t dec_buf[65536];
    for (uint32_t id = 0u; id < tok->vocab_size; ++id) {
        const uint8_t tt = (token_types && id < token_type_count) ? (uint8_t)token_types[id] : 1u;
        const bool is_spec = (tt != 1u);
        uint32_t off = 0u;
        if (is_spec) {
            if (!append_piece(tok, (const uint8_t *)raw_tokens[id].data, raw_tokens[id].len, &off)) {
                free_raw_str_array(raw_tokens, raw_token_count);
                free_raw_str_array(raw_merges, raw_merge_count);
                free(token_types);
                ds41_tokenizer_destroy(tok);
                return fail(error, error_size, "OOM storing special token %u", id);
            }
            tok->pieces[id].offset = off;
            tok->pieces[id].size = (uint32_t)raw_tokens[id].len;
            tok->pieces[id].token_type = tt;
            tok->pieces[id].is_special = true;
        } else {
            size_t dlen = 0u;
            if (!decode_gpt2_utf8_to_bytes((const uint8_t *)raw_tokens[id].data, raw_tokens[id].len,
                                           dec_buf, sizeof(dec_buf), &dlen) ||
                !append_piece(tok, dec_buf, dlen, &off)) {
                free_raw_str_array(raw_tokens, raw_token_count);
                free_raw_str_array(raw_merges, raw_merge_count);
                free(token_types);
                ds41_tokenizer_destroy(tok);
                return fail(error, error_size, "failed decoding GPT-2 token %u", id);
            }
            tok->pieces[id].offset = off;
            tok->pieces[id].size = (uint32_t)dlen;
            tok->pieces[id].token_type = 1u;
            tok->pieces[id].is_special = false;
            if (!vocab_insert(tok, id)) {
                free_raw_str_array(raw_tokens, raw_token_count);
                free_raw_str_array(raw_merges, raw_merge_count);
                free(token_types);
                ds41_tokenizer_destroy(tok);
                return fail(error, error_size, "vocab hash full at %u", id);
            }
        }
    }

    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint8_t bv = (uint8_t)b;
        if (!vocab_lookup(tok, &bv, 1u, &tok->byte_ids[b])) {
            free_raw_str_array(raw_tokens, raw_token_count);
            free_raw_str_array(raw_merges, raw_merge_count);
            free(token_types);
            ds41_tokenizer_destroy(tok);
            return fail(error, error_size, "single byte 0x%02x missing from vocab", b);
        }
    }

    /* Parse all rank-ordered GPT-2 BPE merges ("tokA tokB"). */
    uint8_t dec_a[4096], dec_b[4096], dec_ab[8192];
    for (size_t m = 0u; m < raw_merge_count; ++m) {
        const char *ms = raw_merges[m].data;
        const size_t ml = raw_merges[m].len;
        const char *sp = (const char *)memchr(ms, ' ', ml);
        if (!sp || sp == ms || sp + 1 >= ms + ml) continue;
        const size_t la = (size_t)(sp - ms);
        const size_t lb = ml - la - 1u;
        size_t da = 0u, db = 0u;
        if (!decode_gpt2_utf8_to_bytes((const uint8_t *)ms, la, dec_a, sizeof(dec_a), &da) ||
            !decode_gpt2_utf8_to_bytes((const uint8_t *)(sp + 1), lb, dec_b, sizeof(dec_b), &db) ||
            da + db > sizeof(dec_ab)) {
            continue;
        }
        uint32_t ida = 0u, idb = 0u, idab = 0u;
        memcpy(dec_ab, dec_a, da);
        memcpy(dec_ab + da, dec_b, db);
        if (vocab_lookup(tok, dec_a, da, &ida) &&
            vocab_lookup(tok, dec_b, db, &idb) &&
            vocab_lookup(tok, dec_ab, da + db, &idab)) {
            if (!merge_insert(tok, ida, idb, (uint32_t)m, idab)) {
                free_raw_str_array(raw_tokens, raw_token_count);
                free_raw_str_array(raw_merges, raw_merge_count);
                free(token_types);
                ds41_tokenizer_destroy(tok);
                return fail(error, error_size, "merge hash full at %zu", m);
            }
        }
    }

    free_raw_str_array(raw_tokens, raw_token_count);
    free_raw_str_array(raw_merges, raw_merge_count);
    free(token_types);

    if (!compile_pretokenizers(tok, error, error_size)) {
        ds41_tokenizer_destroy(tok);
        return false;
    }

    *out = tok;
    return true;

read_fail:
    gr_free(&r);
    if (fd >= 0) close(fd);
    free_raw_str_array(raw_tokens, raw_token_count);
    free_raw_str_array(raw_merges, raw_merge_count);
    free(token_types);
    return fail(error, error_size, "failed reading DS4.1 tokenizer metadata from %s", gguf_path);
}

bool ds41_tokenizer_create_test(ds41_tokenizer **out,
                                char            *error,
                                size_t           error_size)
{
    if (!out) return fail(error, error_size, "invalid args");
    *out = NULL;
    init_gpt2_u2b();

    ds41_tokenizer *tok = (ds41_tokenizer *)calloc(1u, sizeof(*tok));
    if (!tok) return fail(error, error_size, "OOM");
    tok->vocab_size = DS41_TOKEN_VOCAB_SIZE;
    tok->pieces = (ds41_vocab_piece *)calloc(tok->vocab_size, sizeof(*tok->pieces));
    tok->vocab_hash = (ds41_vocab_entry *)calloc(DS41_VOCAB_HASH_CAP, sizeof(*tok->vocab_hash));
    tok->merge_hash = (ds41_merge_entry *)calloc(DS41_MERGE_HASH_CAP, sizeof(*tok->merge_hash));
    if (!tok->pieces || !tok->vocab_hash || !tok->merge_hash) {
        ds41_tokenizer_destroy(tok);
        return fail(error, error_size, "OOM");
    }

    /* Populate single-byte tokens at IDs 10..265 and key DS4.1 control tokens. */
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t id = 10u + b;
        const uint8_t bv = (uint8_t)b;
        uint32_t off = 0u;
        if (!append_piece(tok, &bv, 1u, &off)) { ds41_tokenizer_destroy(tok); return fail(error, error_size, "OOM"); }
        tok->pieces[id].offset = off;
        tok->pieces[id].size = 1u;
        tok->pieces[id].token_type = 1u;
        tok->pieces[id].is_special = false;
        (void)vocab_insert(tok, id);
        tok->byte_ids[b] = id;
    }

    /* Add a couple of synthetic BPE merges ("th" -> 300, "the" -> 301) to exercise BPE. */
    {
        const uint8_t s_th[2] = { 't', 'h' };
        const uint8_t s_the[3] = { 't', 'h', 'e' };
        uint32_t off = 0u;
        (void)append_piece(tok, s_th, 2u, &off);
        tok->pieces[300].offset = off; tok->pieces[300].size = 2u; tok->pieces[300].token_type = 1u;
        (void)vocab_insert(tok, 300u);
        (void)append_piece(tok, s_the, 3u, &off);
        tok->pieces[301].offset = off; tok->pieces[301].size = 3u; tok->pieces[301].token_type = 1u;
        (void)vocab_insert(tok, 301u);
        (void)merge_insert(tok, tok->byte_ids[(uint8_t)'t'], tok->byte_ids[(uint8_t)'h'], 0u, 300u);
        (void)merge_insert(tok, 300u, tok->byte_ids[(uint8_t)'e'], 1u, 301u);
    }

    struct { uint32_t id; const char *s; uint8_t tt; } specs[] = {
        { DS41_TOKEN_BOS,             "<｜begin▁of▁sentence｜>", 3u },
        { DS41_TOKEN_EOS,             "<｜end▁of▁sentence｜>",   3u },
        { DS41_TOKEN_PAD,             "<｜▁pad▁｜>",             3u },
        { DS41_TOKEN_SYSTEM,          "<｜System｜>",            3u },
        { DS41_TOKEN_USER,            "<｜User｜>",              3u },
        { DS41_TOKEN_ASSISTANT,       "<｜Assistant｜>",         3u },
        { DS41_TOKEN_EOT,             "<|EOT|>",                 3u },
        { DS41_TOKEN_THINK_START,     "<think>",                 4u },
        { DS41_TOKEN_THINK_END,       "</think>",                4u },
        { DS41_TOKEN_DSML,            "｜DSML｜",                 4u },
        { DS41_TOKEN_LATEST_REMINDER, "<｜latest_reminder｜>",   3u },
    };
    for (size_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i) {
        uint32_t off = 0u;
        const size_t len = strlen(specs[i].s);
        (void)append_piece(tok, (const uint8_t *)specs[i].s, len, &off);
        tok->pieces[specs[i].id].offset = off;
        tok->pieces[specs[i].id].size = (uint32_t)len;
        tok->pieces[specs[i].id].token_type = specs[i].tt;
        tok->pieces[specs[i].id].is_special = true;
    }

    if (!compile_pretokenizers(tok, error, error_size)) {
        ds41_tokenizer_destroy(tok);
        return false;
    }
    *out = tok;
    return true;
}

void ds41_tokenizer_destroy(ds41_tokenizer *tok)
{
    if (!tok) return;
    for (uint32_t p = 0u; p < DS41_PRE_PASSES; ++p) {
        if (tok->pre_re[p]) uregex_close(tok->pre_re[p]);
    }
    free(tok->merge_hash);
    free(tok->vocab_hash);
    free(tok->pieces);
    free(tok->piece_data);
    free(tok);
}

uint32_t ds41_tokenizer_vocab_size(const ds41_tokenizer *tok)
{
    return tok ? tok->vocab_size : 0u;
}

/* ---------------- GPT-2 Rank-Ordered BPE + 3-Pass Pre-Tokenizer ---------------- */

static bool encode_bpe_piece(const ds41_tokenizer *tok,
                             const uint8_t        *piece,
                             size_t                piece_size,
                             ergo_token_buffer    *out,
                             char                 *error,
                             size_t                error_size)
{
    if (piece_size == 0u) return true;
    if (piece_size == 1u) {
        return ergo_token_buffer_push(out, tok->byte_ids[piece[0]])
            ? true : fail(error, error_size, "OOM pushing byte token");
    }

    uint32_t stack_ids[256];
    uint32_t *ids = stack_ids;
    bool heap = false;
    if (piece_size > 256u) {
        ids = (uint32_t *)malloc(piece_size * sizeof(uint32_t));
        if (!ids) return fail(error, error_size, "OOM in BPE buffer");
        heap = true;
    }

    size_t n = piece_size;
    for (size_t i = 0u; i < n; ++i) ids[i] = tok->byte_ids[piece[i]];

    while (n > 1u) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_merged = 0u;
        size_t best_pos = 0u;
        for (size_t i = 0u; i + 1u < n; ++i) {
            uint32_t rk = 0u, mg = 0u;
            if (merge_lookup(tok, ids[i], ids[i + 1u], &rk, &mg)) {
                if (rk < best_rank) {
                    best_rank = rk;
                    best_merged = mg;
                    best_pos = i;
                }
            }
        }
        if (best_rank == UINT32_MAX) break;
        ids[best_pos] = best_merged;
        if (best_pos + 2u < n) {
            memmove(ids + best_pos + 1u, ids + best_pos + 2u, (n - best_pos - 2u) * sizeof(uint32_t));
        }
        n--;
    }

    bool ok = true;
    for (size_t i = 0u; i < n; ++i) {
        if (!ergo_token_buffer_push(out, ids[i])) {
            ok = fail(error, error_size, "OOM pushing BPE token");
            break;
        }
    }
    if (heap) free(ids);
    return ok;
}

typedef struct {
    size_t start;
    size_t len;
    bool   locked;
} pre_span;

typedef struct {
    pre_span *items;
    size_t    count;
    size_t    cap;
} pre_span_vec;

static bool span_push(pre_span_vec *v, size_t start, size_t len, bool locked)
{
    if (len == 0u) return true;
    if (v->count == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 64u;
        pre_span *ni = (pre_span *)realloc(v->items, ncap * sizeof(*ni));
        if (!ni) return false;
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->count].start = start;
    v->items[v->count].len = len;
    v->items[v->count].locked = locked;
    v->count++;
    return true;
}

bool ds41_tokenizer_encode(const ds41_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size)
{
    if (!tok || !out) return fail(error, error_size, "invalid encode args");
    if (!text || text_size == 0u) return true;

    pre_span_vec cur = { NULL, 0u, 0u };
    pre_span_vec nxt = { NULL, 0u, 0u };
    if (!span_push(&cur, 0u, text_size, false)) {
        return fail(error, error_size, "OOM initializing pretokenizer spans");
    }

    bool ok = true;
    for (uint32_t p = 0u; p < DS41_PRE_PASSES && ok; ++p) {
        UErrorCode uerr = U_ZERO_ERROR;
        URegularExpression *re = uregex_clone(tok->pre_re[p], &uerr);
        if (U_FAILURE(uerr) || !re) {
            ok = fail(error, error_size, "uregex_clone[%u] failed: %s", p, u_errorName(uerr));
            break;
        }
        nxt.count = 0u;
        for (size_t si = 0u; si < cur.count && ok; ++si) {
            const pre_span sp = cur.items[si];
            if (sp.locked) {
                if (!span_push(&nxt, sp.start, sp.len, true)) {
                    ok = fail(error, error_size, "OOM copying locked span");
                }
                continue;
            }
            UText subj = UTEXT_INITIALIZER;
            UText *opened = utext_openUTF8(&subj, text + sp.start, (int64_t)sp.len, &uerr);
            if (U_FAILURE(uerr) || !opened) {
                ok = fail(error, error_size, "utext_openUTF8 failed: %s", u_errorName(uerr));
                break;
            }
            uregex_setUText(re, &subj, &uerr);
            if (U_FAILURE(uerr)) {
                utext_close(&subj);
                ok = fail(error, error_size, "uregex_setUText failed: %s", u_errorName(uerr));
                break;
            }
            int64_t consumed = 0;
            while (uregex_findNext(re, &uerr)) {
                const int64_t m0 = uregex_start64(re, 0, &uerr);
                const int64_t m1 = uregex_end64(re, 0, &uerr);
                if (U_FAILURE(uerr) || m0 < consumed || m1 <= m0 || m1 > (int64_t)sp.len) {
                    ok = fail(error, error_size, "ICU regex bounds invalid");
                    break;
                }
                if (m0 > consumed && !span_push(&nxt, sp.start + (size_t)consumed, (size_t)(m0 - consumed), false)) {
                    ok = fail(error, error_size, "OOM pushing gap span");
                    break;
                }
                if (!span_push(&nxt, sp.start + (size_t)m0, (size_t)(m1 - m0), true)) {
                    ok = fail(error, error_size, "OOM pushing matched span");
                    break;
                }
                consumed = m1;
            }
            if (ok && U_FAILURE(uerr)) {
                ok = fail(error, error_size, "ICU regex findNext failed: %s", u_errorName(uerr));
            }
            if (ok && consumed < (int64_t)sp.len) {
                if (!span_push(&nxt, sp.start + (size_t)consumed, sp.len - (size_t)consumed, false)) {
                    ok = fail(error, error_size, "OOM pushing tail span");
                }
            }
            utext_close(&subj);
        }
        uregex_close(re);
        pre_span_vec tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    for (size_t si = 0u; si < cur.count && ok; ++si) {
        ok = encode_bpe_piece(tok, (const uint8_t *)(text + cur.items[si].start),
                              cur.items[si].len, out, error, error_size);
    }

    free(cur.items);
    free(nxt.items);
    return ok;
}

bool ds41_tokenizer_piece(const ds41_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special)
{
    if (!tok || id >= tok->vocab_size || !bytes || !size) return false;
    const ds41_vocab_piece *p = &tok->pieces[id];
    *bytes = tok->piece_data + p->offset;
    *size = p->size;
    if (is_special) *is_special = p->is_special;
    return true;
}

bool ds41_tokenizer_decode(const ds41_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size)
{
    if (!tok || !text) return false;
    size_t total = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (ids[i] >= tok->vocab_size) return false;
        const ds41_vocab_piece *p = &tok->pieces[ids[i]];
        if (skip_special && p->is_special) continue;
        total += p->size;
    }
    char *buf = (char *)malloc(total + 1u);
    if (!buf) return false;
    size_t pos = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const ds41_vocab_piece *p = &tok->pieces[ids[i]];
        if (skip_special && p->is_special) continue;
        if (p->size > 0u) {
            memcpy(buf + pos, tok->piece_data + p->offset, p->size);
            pos += p->size;
        }
    }
    buf[pos] = '\0';
    *text = buf;
    if (text_size) *text_size = pos;
    return true;
}

/* ---------------- Official DeepSeek-V4.1 Chat Renderer ---------------- */

void ds41_chat_options_init(ds41_chat_options *opts)
{
    if (!opts) return;
    memset(opts, 0, sizeof *opts);
    opts->enable_thinking = true;
    opts->thinking_explicit = false;
    opts->drop_thinking = true;
    opts->add_generation_prompt = true;
    opts->reasoning_effort = "high";
}

bool ds41_chat_resolve_thinking(const ds41_chat_options *opts,
                                bool                    *out_thinking,
                                int                     *out_budget,
                                char                    *error,
                                size_t                   error_size)
{
    const char *eff = (opts && opts->reasoning_effort && opts->reasoning_effort[0])
        ? opts->reasoning_effort : "high";
    bool thinking = true;
    if (opts && opts->thinking_explicit) {
        thinking = opts->enable_thinking;
    } else if (strcmp(eff, "none") == 0) {
        thinking = false;
    } else if (opts) {
        thinking = opts->enable_thinking;
    }

    int budget = 75;
    if (strcmp(eff, "none") == 0 || strcmp(eff, "medium") == 0 ||
        strcmp(eff, "high") == 0 || strcmp(eff, "xhigh") == 0) {
        budget = 75;
    } else if (strcmp(eff, "minimal") == 0 || strcmp(eff, "low") == 0) {
        budget = 50;
    } else if (strcmp(eff, "max") == 0) {
        budget = 100;
    } else {
        char *end = NULL;
        long v = strtol(eff, &end, 10);
        if (!end || *end != '\0' || v < 1 || v > 100) {
            return fail(error, error_size, "invalid reasoning_effort '%s'", eff);
        }
        budget = (int)v;
    }
    if (out_thinking) *out_thinking = thinking;
    if (out_budget) *out_budget = budget;
    return true;
}

typedef struct {
    const float **rows;
    size_t        count;
    size_t        cap;
} embd_row_vec;

static bool embd_push_nulls(embd_row_vec *v, size_t n)
{
    if (!v || n == 0u) return true;
    if (v->count + n > v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 256u;
        while (ncap < v->count + n) ncap *= 2u;
        const float **nr = (const float **)realloc(v->rows, ncap * sizeof(*nr));
        if (!nr) return false;
        v->rows = nr;
        v->cap = ncap;
    }
    memset(v->rows + v->count, 0, n * sizeof(*v->rows));
    v->count += n;
    return true;
}

static bool embd_push_ptr(embd_row_vec *v, const float *row)
{
    if (!v) return true;
    if (v->count == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 256u;
        const float **nr = (const float **)realloc(v->rows, ncap * sizeof(*nr));
        if (!nr) return false;
        v->rows = nr;
        v->cap = ncap;
    }
    v->rows[v->count++] = row;
    return true;
}

static bool emit_id(ergo_token_buffer *out, embd_row_vec *embds, uint32_t id,
                    char *error, size_t error_size)
{
    if (!ergo_token_buffer_push(out, id) || !embd_push_nulls(embds, 1u)) {
        return fail(error, error_size, "OOM pushing token ID");
    }
    return true;
}

static bool emit_text(const ds41_tokenizer *tok, ergo_token_buffer *out, embd_row_vec *embds,
                      const char *s, size_t len, char *error, size_t error_size)
{
    if (!s || len == 0u) return true;
    const size_t before = out->count;
    if (!ds41_tokenizer_encode(tok, s, len, out, error, error_size)) return false;
    if (!embd_push_nulls(embds, out->count - before)) {
        return fail(error, error_size, "OOM syncing embd overrides");
    }
    return true;
}

static bool emit_cstr(const ds41_tokenizer *tok, ergo_token_buffer *out, embd_row_vec *embds,
                      const char *s, char *error, size_t error_size)
{
    return s ? emit_text(tok, out, embds, s, strlen(s), error, error_size) : true;
}

/* Emit text while expanding any private image marker `<prefix><idx>>` into vision embeddings. */
static bool emit_text_with_images(const ds41_tokenizer    *tok,
                                  const ds41_chat_options *opts,
                                  ergo_token_buffer       *out,
                                  embd_row_vec            *embds,
                                  const char              *s,
                                  size_t                   len,
                                  char                    *error,
                                  size_t                   error_size)
{
    if (!s || len == 0u) return true;
    const char *pfx = (opts && opts->image_marker_prefix && opts->image_marker_prefix[0] &&
                       opts->image_count > 0u) ? opts->image_marker_prefix : NULL;
    if (!pfx) return emit_text(tok, out, embds, s, len, error, error_size);

    const size_t pfx_len = strlen(pfx);
    size_t pos = 0u;
    while (pos < len) {
        const char *hit = NULL;
        for (size_t i = pos; i + pfx_len <= len; ++i) {
            if (memcmp(s + i, pfx, pfx_len) == 0) { hit = s + i; break; }
        }
        if (!hit) return emit_text(tok, out, embds, s + pos, len - pos, error, error_size);

        const size_t hit_off = (size_t)(hit - s);
        if (hit_off > pos) {
            if (!emit_text(tok, out, embds, s + pos, hit_off - pos, error, error_size)) return false;
        }
        size_t j = hit_off + pfx_len;
        size_t idx = 0u;
        bool has_dig = false;
        while (j < len && s[j] >= '0' && s[j] <= '9') {
            idx = idx * 10u + (size_t)(s[j] - '0');
            has_dig = true;
            j++;
        }
        if (has_dig && j < len && s[j] == '>' && idx < opts->image_count &&
            opts->image_embds_f32 && opts->image_token_counts) {
            const uint32_t n_vis = opts->image_token_counts[idx];
            const float *base = opts->image_embds_f32[idx];
            for (uint32_t v = 0u; v < n_vis; ++v) {
                /* Placeholder token ID 0 (ignored when embd override is non-NULL; Engram skipped). */
                if (!ergo_token_buffer_push(out, DS41_TOKEN_PAD) ||
                    !embd_push_ptr(embds, base + (size_t)v * DS41_HIDDEN_SIZE)) {
                    return fail(error, error_size, "OOM splicing vision tokens");
                }
            }
            pos = j + 1u;
        } else {
            if (!emit_text(tok, out, embds, s + hit_off, pfx_len, error, error_size)) return false;
            pos = hit_off + pfx_len;
        }
    }
    return true;
}

/* Emit text containing literal "｜DSML｜" or "<think>" or "</think>" markers using their
 * exact token IDs (used ONLY for trusted template boilerplate, never untrusted text!). */
static bool emit_dsml_template_text(const ds41_tokenizer *tok, ergo_token_buffer *out,
                                    embd_row_vec *embds, const char *s,
                                    char *error, size_t error_size)
{
    static const char *kDSML = "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c"; /* ｜DSML｜ */
    static const char *kTH0  = "<think>";
    static const char *kTH1  = "</think>";
    const size_t l_dsml = strlen(kDSML);
    const size_t l_th0  = strlen(kTH0);
    const size_t l_th1  = strlen(kTH1);

    const char *p = s;
    const char *seg = s;
    while (*p) {
        if (strncmp(p, kDSML, l_dsml) == 0) {
            if (p > seg && !emit_text(tok, out, embds, seg, (size_t)(p - seg), error, error_size)) return false;
            if (!emit_id(out, embds, DS41_TOKEN_DSML, error, error_size)) return false;
            p += l_dsml; seg = p;
        } else if (strncmp(p, kTH0, l_th0) == 0) {
            if (p > seg && !emit_text(tok, out, embds, seg, (size_t)(p - seg), error, error_size)) return false;
            if (!emit_id(out, embds, DS41_TOKEN_THINK_START, error, error_size)) return false;
            p += l_th0; seg = p;
        } else if (strncmp(p, kTH1, l_th1) == 0) {
            if (p > seg && !emit_text(tok, out, embds, seg, (size_t)(p - seg), error, error_size)) return false;
            if (!emit_id(out, embds, DS41_TOKEN_THINK_END, error, error_size)) return false;
            p += l_th1; seg = p;
        } else {
            p++;
        }
    }
    if (p > seg) return emit_text(tok, out, embds, seg, (size_t)(p - seg), error, error_size);
    return true;
}

static bool render_tools_section(const ds41_tokenizer *tok, ergo_token_buffer *out,
                                 embd_row_vec *embds, const char *tools_json,
                                 char *error, size_t error_size)
{
    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, tools_json, strlen(tools_json), error, error_size)) return false;
    if (doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_ARRAY || doc.tokens[doc.root].size == 0u) {
        k3_json_document_free(&doc);
        return true;
    }

    static const char *kToolsHeader =
        "\n\n## Tools\n\n"
        "You have access to a set of tools to help answer the user's question. "
        "You can invoke tools by writing a \"<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>\" block like the following:\n\n"
        "<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>\n"
        "<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke name=\"$TOOL_NAME\">\n"
        "<\xef\xbd\x9c" "DSML\xef\xbd\x9c parameter name=\"$PARAMETER_NAME\" string=\"true|false\">"
        "$PARAMETER_VALUE</\xef\xbd\x9c" "DSML\xef\xbd\x9c parameter>\n"
        "...\n"
        "</\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke>\n"
        "<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke name=\"$TOOL_NAME2\">\n"
        "...\n"
        "</\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke>\n"
        "</\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>\n\n"
        "String parameters should be specified as is and set `string=\"true\"`. "
        "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n";

    if (!emit_dsml_template_text(tok, out, embds, kToolsHeader, error, error_size)) {
        k3_json_document_free(&doc);
        return false;
    }

    const size_t n_tools = doc.tokens[doc.root].size;
    for (size_t i = 0u; i < n_tools; ++i) {
        const int32_t tool_i = k3_json_array_get(&doc, doc.root, i);
        int32_t fn_i = (tool_i >= 0 && doc.tokens[tool_i].type == K3_JSON_OBJECT)
            ? k3_json_object_get(&doc, tool_i, "function") : -1;
        if (fn_i < 0 || doc.tokens[fn_i].type != K3_JSON_OBJECT) fn_i = tool_i;
        char *ser = NULL;
        size_t ser_len = 0u;
        if (!k3_json_compact_sorted_dup(&doc, fn_i, &ser, &ser_len, error, error_size)) {
            k3_json_document_free(&doc);
            return false;
        }
        if (i > 0u && !emit_cstr(tok, out, embds, "\n", error, error_size)) {
            free(ser);
            k3_json_document_free(&doc);
            return false;
        }
        const bool ok = emit_text(tok, out, embds, ser, ser_len, error, error_size);
        free(ser);
        if (!ok) { k3_json_document_free(&doc); return false; }
    }
    k3_json_document_free(&doc);

    return emit_cstr(tok, out, embds,
                     "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
                     error, error_size);
}

static bool render_assistant_tool_calls(const ds41_tokenizer      *tok,
                                        ergo_token_buffer         *out,
                                        embd_row_vec              *embds,
                                        const ergo_chat_tool_call *tcs,
                                        size_t                     tc_count,
                                        char                      *error,
                                        size_t                     error_size)
{
    if (!emit_cstr(tok, out, embds, "\n\n<", error, error_size) ||
        !emit_id(out, embds, DS41_TOKEN_DSML, error, error_size) ||
        !emit_cstr(tok, out, embds, " calls>\n", error, error_size)) {
        return false;
    }
    for (size_t i = 0u; i < tc_count; ++i) {
        if (i > 0u && !emit_cstr(tok, out, embds, "\n", error, error_size)) return false;
        if (!emit_cstr(tok, out, embds, "<", error, error_size) ||
            !emit_id(out, embds, DS41_TOKEN_DSML, error, error_size) ||
            !emit_cstr(tok, out, embds, " invoke name=\"", error, error_size) ||
            !emit_cstr(tok, out, embds, tcs[i].name ? tcs[i].name : "", error, error_size) ||
            !emit_cstr(tok, out, embds, "\">\n", error, error_size)) {
            return false;
        }
        const char *args_s = (tcs[i].arguments && tcs[i].arguments[0]) ? tcs[i].arguments : "{}";
        k3_json_document doc;
        memset(&doc, 0, sizeof doc);
        bool first_p = true;
        if (k3_json_parse(&doc, args_s, strlen(args_s), NULL, 0u) &&
            doc.root >= 0 && doc.tokens[doc.root].type == K3_JSON_OBJECT) {
            for (int32_t k_tok = doc.tokens[doc.root].first_child; k_tok >= 0; ) {
                const int32_t v_tok = doc.tokens[k_tok].next_sibling;
                if (v_tok < 0) break;
                const int32_t next_k = doc.tokens[v_tok].next_sibling;
                if (!first_p && !emit_cstr(tok, out, embds, "\n", error, error_size)) {
                    k3_json_document_free(&doc);
                    return false;
                }
                first_p = false;
                char *kname = NULL;
                if (!k3_json_string_dup(&doc, k_tok, &kname, error, error_size)) {
                    k3_json_document_free(&doc);
                    return false;
                }
                const bool is_str = (doc.tokens[v_tok].type == K3_JSON_STRING);
                const bool hdr_ok =
                    emit_cstr(tok, out, embds, "<", error, error_size) &&
                    emit_id(out, embds, DS41_TOKEN_DSML, error, error_size) &&
                    emit_cstr(tok, out, embds, " parameter name=\"", error, error_size) &&
                    emit_cstr(tok, out, embds, kname, error, error_size) &&
                    emit_cstr(tok, out, embds, is_str ? "\" string=\"true\">" : "\" string=\"false\">", error, error_size);
                free(kname);
                if (!hdr_ok) { k3_json_document_free(&doc); return false; }

                if (is_str) {
                    char *sval = NULL;
                    if (!k3_json_string_dup(&doc, v_tok, &sval, error, error_size)) {
                        k3_json_document_free(&doc);
                        return false;
                    }
                    const bool ok = emit_cstr(tok, out, embds, sval, error, error_size);
                    free(sval);
                    if (!ok) { k3_json_document_free(&doc); return false; }
                } else {
                    char *ser = NULL;
                    size_t slen = 0u;
                    if (!k3_json_compact_sorted_dup(&doc, v_tok, &ser, &slen, error, error_size)) {
                        k3_json_document_free(&doc);
                        return false;
                    }
                    const bool ok = emit_text(tok, out, embds, ser, slen, error, error_size);
                    free(ser);
                    if (!ok) { k3_json_document_free(&doc); return false; }
                }
                if (!emit_cstr(tok, out, embds, "</", error, error_size) ||
                    !emit_id(out, embds, DS41_TOKEN_DSML, error, error_size) ||
                    !emit_cstr(tok, out, embds, " parameter>", error, error_size)) {
                    k3_json_document_free(&doc);
                    return false;
                }
                k_tok = next_k;
            }
        }
        k3_json_document_free(&doc);
        if (!emit_cstr(tok, out, embds, first_p ? "</" : "\n</", error, error_size) ||
            !emit_id(out, embds, DS41_TOKEN_DSML, error, error_size) ||
            !emit_cstr(tok, out, embds, " invoke>", error, error_size)) {
            return false;
        }
    }
    return emit_cstr(tok, out, embds, "\n</", error, error_size) &&
           emit_id(out, embds, DS41_TOKEN_DSML, error, error_size) &&
           emit_cstr(tok, out, embds, " calls>", error, error_size);
}

bool ds41_chat_render_mm(const ds41_tokenizer    *tok,
                         const ergo_chat_message *messages,
                         size_t                   message_count,
                         const ds41_chat_options *options,
                         ergo_token_buffer       *out,
                         const float           ***out_embd_overrides_opt,
                         char                    *error,
                         size_t                   error_size)
{
    if (!tok || !out || (!messages && message_count > 0u)) {
        return fail(error, error_size, "invalid ds41_chat_render args");
    }
    if (out_embd_overrides_opt) *out_embd_overrides_opt = NULL;

    ds41_chat_options def_opts;
    if (!options) {
        ds41_chat_options_init(&def_opts);
        options = &def_opts;
    }

    bool thinking = true;
    int budget = 75;
    if (!ds41_chat_resolve_thinking(options, &thinking, &budget, error, error_size)) {
        return false;
    }

    const bool has_tools = (options->tools_json != NULL && options->tools_json[0] != '\0');
    const bool effective_drop = options->drop_thinking && !has_tools;

    /* Determine index of last real user (or mid-conversation system) turn for drop_thinking. */
    ssize_t last_user = -1;
    for (size_t i = 0u; i < message_count; ++i) {
        const ergo_chat_role r = messages[i].role;
        if (r == ERGO_ROLE_USER || ((r == ERGO_ROLE_SYSTEM || r == ERGO_ROLE_DEVELOPER) && i > 0u)) {
            last_user = (ssize_t)i;
        }
    }

    embd_row_vec embds = { NULL, 0u, 0u };
    embd_row_vec *ep = out_embd_overrides_opt ? &embds : NULL;

    /* 1. BOS token */
    if (!emit_id(out, ep, DS41_TOKEN_BOS, error, error_size)) goto render_fail;

    /* 2. Leading system block + Reasoning Effort + Tools + Response Format */
    const bool first_is_sys = (message_count > 0u &&
                               (messages[0].role == ERGO_ROLE_SYSTEM || messages[0].role == ERGO_ROLE_DEVELOPER));
    size_t start_idx = 0u;
    if (thinking || first_is_sys || has_tools ||
        (options->response_format_json && options->response_format_json[0])) {
        if (!emit_id(out, ep, DS41_TOKEN_SYSTEM, error, error_size)) goto render_fail;
        if (thinking) {
            char hdr[160];
            snprintf(hdr, sizeof(hdr),
                     "Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                     budget);
            if (!emit_cstr(tok, out, ep, hdr, error, error_size)) goto render_fail;
        }
        if (first_is_sys) {
            if (messages[0].content && messages[0].content[0]) {
                if (!emit_cstr(tok, out, ep, messages[0].content, error, error_size)) goto render_fail;
            }
            start_idx = 1u;
        }
        if (has_tools) {
            if (!render_tools_section(tok, out, ep, options->tools_json, error, error_size)) goto render_fail;
        }
        if (options->response_format_json && options->response_format_json[0]) {
            if (!emit_cstr(tok, out, ep,
                           "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
                           error, error_size) ||
                !emit_cstr(tok, out, ep, options->response_format_json, error, error_size)) {
                goto render_fail;
            }
        }
    }

    /* 3. Render messages (merging consecutive user/tool turns into one <｜User｜> block). */
    size_t i = start_idx;
    while (i < message_count) {
        const ergo_chat_message *m = &messages[i];
        if (m->role == ERGO_ROLE_SYSTEM || m->role == ERGO_ROLE_DEVELOPER) {
            if (!emit_id(out, ep, DS41_TOKEN_SYSTEM, error, error_size) ||
                !emit_cstr(tok, out, ep, m->content ? m->content : "", error, error_size)) {
                goto render_fail;
            }
            const bool is_last = (i + 1u == message_count);
            if ((is_last && options->add_generation_prompt) ||
                (!is_last && messages[i + 1u].role == ERGO_ROLE_ASSISTANT)) {
                const bool open_th = thinking && (!effective_drop || (ssize_t)i >= last_user);
                if (!emit_id(out, ep, DS41_TOKEN_ASSISTANT, error, error_size) ||
                    !emit_id(out, ep, open_th ? DS41_TOKEN_THINK_START : DS41_TOKEN_THINK_END, error, error_size)) {
                    goto render_fail;
                }
            }
            i++;
        } else if (m->role == ERGO_ROLE_USER || m->role == ERGO_ROLE_TOOL || m->role == ERGO_ROLE_FUNCTION) {
            if (!emit_id(out, ep, DS41_TOKEN_USER, error, error_size)) goto render_fail;
            size_t grp_end = i;
            bool first_part = true;
            while (grp_end < message_count &&
                   (messages[grp_end].role == ERGO_ROLE_USER ||
                    messages[grp_end].role == ERGO_ROLE_TOOL ||
                    messages[grp_end].role == ERGO_ROLE_FUNCTION)) {
                const ergo_chat_message *gm = &messages[grp_end];
                if (!first_part && !emit_cstr(tok, out, ep, "\n\n", error, error_size)) goto render_fail;
                first_part = false;
                if (gm->role == ERGO_ROLE_USER) {
                    const char *cs = gm->content ? gm->content : "";
                    if (!emit_text_with_images(tok, options, out, ep, cs, strlen(cs), error, error_size)) {
                        goto render_fail;
                    }
                } else {
                    const char *cs = gm->content ? gm->content : "";
                    if (!emit_cstr(tok, out, ep, "<tool_result>", error, error_size) ||
                        !emit_text_with_images(tok, options, out, ep, cs, strlen(cs), error, error_size) ||
                        !emit_cstr(tok, out, ep, "</tool_result>", error, error_size)) {
                        goto render_fail;
                    }
                }
                grp_end++;
            }
            const bool is_last = (grp_end == message_count);
            if ((is_last && options->add_generation_prompt) ||
                (!is_last && messages[grp_end].role == ERGO_ROLE_ASSISTANT)) {
                const bool open_th = thinking && (!effective_drop || (ssize_t)(grp_end - 1u) >= last_user);
                if (!emit_id(out, ep, DS41_TOKEN_ASSISTANT, error, error_size) ||
                    !emit_id(out, ep, open_th ? DS41_TOKEN_THINK_START : DS41_TOKEN_THINK_END, error, error_size)) {
                    goto render_fail;
                }
            }
            i = grp_end;
        } else if (m->role == ERGO_ROLE_ASSISTANT) {
            if (thinking && (!effective_drop || (ssize_t)i > last_user)) {
                if (m->reasoning && m->reasoning[0]) {
                    if (!emit_cstr(tok, out, ep, m->reasoning, error, error_size)) goto render_fail;
                }
                if (!emit_id(out, ep, DS41_TOKEN_THINK_END, error, error_size)) goto render_fail;
            }
            if (m->content && m->content[0]) {
                if (!emit_cstr(tok, out, ep, m->content, error, error_size)) goto render_fail;
            }
            if (m->tool_calls && m->tool_call_count > 0u) {
                if (!render_assistant_tool_calls(tok, out, ep, m->tool_calls, m->tool_call_count,
                                                 error, error_size)) {
                    goto render_fail;
                }
            }
            if (!emit_id(out, ep, DS41_TOKEN_EOS, error, error_size)) goto render_fail;
            i++;
        } else {
            return fail(error, error_size, "unsupported chat role %d", (int)m->role);
        }
    }

    if (out_embd_overrides_opt) *out_embd_overrides_opt = embds.rows;
    return true;

render_fail:
    free(embds.rows);
    return false;
}

bool ds41_chat_render(const ds41_tokenizer    *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const ds41_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size)
{
    return ds41_chat_render_mm(tok, messages, message_count, options, out, NULL, error, error_size);
}

/* ---------------- DeepSeek-V4.1 Response & DSML Tool-Call Parser ---------------- */

static char *json_escape_dup(const char *s, size_t len)
{
    size_t cap = len * 2u + 8u;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t o = 0u;
    out[o++] = '"';
    for (size_t i = 0u; i < len; ++i) {
        if (o + 8u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(out, cap);
            if (!nb) { free(out); return NULL; }
            out = nb;
        }
        const unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { out[o++] = '\\'; out[o++] = (char)c; }
        else if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (c == '\r') { out[o++] = '\\'; out[o++] = 'r'; }
        else if (c == '\t') { out[o++] = '\\'; out[o++] = 't'; }
        else if (c < 0x20u) { o += (size_t)snprintf(out + o, cap - o, "\\u%04x", (unsigned)c); }
        else { out[o++] = (char)c; }
    }
    out[o++] = '"';
    out[o] = '\0';
    return out;
}

static bool append_str_buf(char **buf, size_t *len, size_t *cap, const char *s, size_t n)
{
    if (*len + n + 1u > *cap) {
        size_t ncap = *cap ? *cap * 2u : 128u;
        while (ncap < *len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(*buf, ncap);
        if (!nb) return false;
        *buf = nb;
        *cap = ncap;
    }
    if (n > 0u) memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = '\0';
    return true;
}

static bool append_tagged_buf(char **buf, uint8_t **ctrl, size_t *len, size_t *cap,
                              const char *s, size_t n, bool is_dsml_ctrl)
{
    if (*len + n + 1u > *cap) {
        size_t ncap = *cap ? *cap * 2u : 128u;
        while (ncap < *len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(*buf, ncap);
        if (!nb) return false;
        *buf = nb;
        uint8_t *nc = (uint8_t *)realloc(*ctrl, ncap);
        if (!nc) return false;
        *ctrl = nc;
        *cap = ncap;
    }
    if (n > 0u) {
        memcpy(*buf + *len, s, n);
        if (is_dsml_ctrl) {
            (*ctrl)[*len] = 1u;
            if (n > 1u) memset(*ctrl + *len + 1u, 2u, n - 1u);
        } else {
            memset(*ctrl + *len, 0, n);
        }
    }
    *len += n;
    (*buf)[*len] = '\0';
    (*ctrl)[*len] = 0u;
    return true;
}

static bool is_ascii_ws(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/* Locate the next `prefix` + REAL DS41_TOKEN_DSML control token + `suffix` in [start, end).
 * Ordinary text spelling "｜DSML｜" has ctrl==0 and NEVER matches. */
static bool find_dsml_tag(const char    *raw,
                          const uint8_t *ctrl,
                          size_t         start,
                          size_t         end,
                          const char    *prefix,
                          const char    *suffix,
                          size_t        *out_tag_s,
                          size_t        *out_tag_e)
{
    const size_t plen = strlen(prefix);
    const size_t slen = strlen(suffix);
    for (size_t p = start; p < end; ++p) {
        if (ctrl[p] != 1u) continue;
        if (p < start + plen) continue;
        bool p_ok = true;
        for (size_t k = 0u; k < plen; ++k) {
            if (ctrl[p - plen + k] != 0u || raw[p - plen + k] != prefix[k]) {
                p_ok = false;
                break;
            }
        }
        if (!p_ok) continue;
        size_t c_end = p + 1u;
        while (c_end < end && ctrl[c_end] == 2u) c_end++;
        if (c_end + slen > end) continue;
        bool s_ok = true;
        for (size_t k = 0u; k < slen; ++k) {
            if (ctrl[c_end + k] != 0u || raw[c_end + k] != suffix[k]) {
                s_ok = false;
                break;
            }
        }
        if (!s_ok) continue;
        *out_tag_s = p - plen;
        *out_tag_e = c_end + slen;
        return true;
    }
    return false;
}

static bool copy_nonctrl_slice(const char    *raw,
                               const uint8_t *ctrl,
                               size_t         beg,
                               size_t         end,
                               bool           trim_trailing_ws,
                               char         **out_s,
                               size_t        *out_len)
{
    size_t n = 0u;
    for (size_t i = beg; i < end; ++i) {
        if (ctrl[i] == 0u) n++;
    }
    char *dst = (char *)malloc(n + 1u);
    if (!dst) return false;
    size_t o = 0u;
    for (size_t i = beg; i < end; ++i) {
        if (ctrl[i] == 0u) dst[o++] = raw[i];
    }
    if (trim_trailing_ws) {
        while (o > 0u && (dst[o - 1u] == '\n' || dst[o - 1u] == '\r' || dst[o - 1u] == ' ')) {
            o--;
        }
    }
    dst[o] = '\0';
    *out_s = dst;
    *out_len = o;
    return true;
}

static void free_call_vec(char **arr, size_t n)
{
    if (!arr) return;
    for (size_t i = 0u; i < n; ++i) free(arr[i]);
    free(arr);
}

static bool tool_name_is_allowed(const char        *name,
                                 size_t             name_len,
                                 const char *const *allowed_names,
                                 size_t             allowed_count)
{
    if (!allowed_names) return true;
    for (size_t i = 0u; i < allowed_count; ++i) {
        if (allowed_names[i] && strlen(allowed_names[i]) == name_len &&
            memcmp(allowed_names[i], name, name_len) == 0) {
            return true;
        }
    }
    return false;
}

/* Strictly parse the interior [blk_s, blk_e) of a CLOSED <｜DSML｜ calls>...</｜DSML｜ calls> block.
 * Sets *out_valid = true only if >= 1 allowed invocation is present and every invocation, parameter,
 * and JSON argument validates cleanly. Undeclared tool names (when allowed_names != NULL) are
 * never emitted. Returns false only on OOM. */
static bool parse_dsml_calls_block_tagged(const char        *raw,
                                          const uint8_t     *ctrl,
                                          size_t             blk_s,
                                          size_t             blk_e,
                                          const char *const *allowed_names,
                                          size_t             allowed_count,
                                          char            ***out_calls,
                                          size_t            *out_count,
                                          bool              *out_valid)
{
    *out_calls = NULL;
    *out_count = 0u;
    *out_valid = false;

    char **calls = NULL;
    size_t n_calls = 0u;
    size_t cur = blk_s;

    while (cur < blk_e) {
        while (cur < blk_e && ctrl[cur] == 0u && is_ascii_ws(raw[cur])) cur++;
        if (cur == blk_e) break;

        size_t inv_s = 0u, inv_e = 0u;
        if (!find_dsml_tag(raw, ctrl, cur, blk_e, "<", " invoke name=\"", &inv_s, &inv_e) || inv_s != cur) {
            free_call_vec(calls, n_calls);
            return true;
        }
        size_t name_e = inv_e;
        while (name_e < blk_e && ctrl[name_e] == 0u && raw[name_e] != '"') name_e++;
        if (name_e == inv_e || name_e >= blk_e || ctrl[name_e] != 0u) {
            free_call_vec(calls, n_calls);
            return true;
        }
        size_t gt = name_e + 1u;
        while (gt < blk_e && ctrl[gt] == 0u && (raw[gt] == ' ' || raw[gt] == '\t')) gt++;
        if (gt >= blk_e || ctrl[gt] != 0u || raw[gt] != '>') {
            free_call_vec(calls, n_calls);
            return true;
        }
        const size_t body_s = gt + 1u;

        size_t body_e = 0u, inv_after = 0u;
        if (!find_dsml_tag(raw, ctrl, body_s, blk_e, "</", " invoke>", &body_e, &inv_after)) {
            free_call_vec(calls, n_calls);
            return true;
        }
        /* Reject nested unclosed <｜DSML｜ invoke inside this invocation body. */
        size_t nested_s = 0u, nested_e = 0u;
        if (find_dsml_tag(raw, ctrl, body_s, body_e, "<", " invoke name=\"", &nested_s, &nested_e)) {
            free_call_vec(calls, n_calls);
            return true;
        }

        char *js = NULL;
        size_t jlen = 0u, jcap = 0u;
        char *qname = json_escape_dup(raw + inv_e, name_e - inv_e);
        if (!qname ||
            !append_str_buf(&js, &jlen, &jcap, "{\"name\":", 8u) ||
            !append_str_buf(&js, &jlen, &jcap, qname, strlen(qname)) ||
            !append_str_buf(&js, &jlen, &jcap, ",\"arguments\":{", 14u)) {
            free(qname);
            free(js);
            free_call_vec(calls, n_calls);
            return false;
        }
        free(qname);

        size_t pc = body_s;
        bool first_p = true;
        bool inv_ok = true;
        while (pc < body_e) {
            while (pc < body_e && ctrl[pc] == 0u && is_ascii_ws(raw[pc])) pc++;
            if (pc == body_e) break;

            size_t par_s = 0u, par_e = 0u;
            if (!find_dsml_tag(raw, ctrl, pc, body_e, "<", " parameter name=\"", &par_s, &par_e) || par_s != pc) {
                inv_ok = false;
                break;
            }
            size_t pn_e = par_e;
            while (pn_e < body_e && ctrl[pn_e] == 0u && raw[pn_e] != '"') pn_e++;
            if (pn_e == par_e || pn_e >= body_e || ctrl[pn_e] != 0u) {
                inv_ok = false;
                break;
            }
            size_t pgt = pn_e + 1u;
            while (pgt < body_e && ctrl[pgt] == 0u && raw[pgt] != '>') pgt++;
            if (pgt >= body_e || ctrl[pgt] != 0u) {
                inv_ok = false;
                break;
            }

            /* Validate optional string="true" / string="false" attribute cleanly. */
            size_t as = pn_e + 1u, ae = pgt;
            while (as < ae && is_ascii_ws(raw[as])) as++;
            while (ae > as && is_ascii_ws(raw[ae - 1u])) ae--;
            bool is_str = true;
            const size_t alen = ae - as;
            if (alen == 0u || (alen == 13u && memcmp(raw + as, "string=\"true\"", 13u) == 0)) {
                is_str = true;
            } else if (alen == 14u && memcmp(raw + as, "string=\"false\"", 14u) == 0) {
                is_str = false;
            } else {
                inv_ok = false;
                break;
            }

            const size_t pv_s = pgt + 1u;
            size_t pv_e = 0u, par_after = 0u;
            if (!find_dsml_tag(raw, ctrl, pv_s, body_e, "</", " parameter>", &pv_e, &par_after)) {
                inv_ok = false;
                break;
            }
            size_t nested_ps = 0u, nested_pe = 0u;
            if (find_dsml_tag(raw, ctrl, pv_s, pv_e, "<", " parameter name=\"", &nested_ps, &nested_pe)) {
                inv_ok = false;
                break;
            }

            if (!first_p && !append_str_buf(&js, &jlen, &jcap, ",", 1u)) {
                free(js); free_call_vec(calls, n_calls); return false;
            }
            first_p = false;
            char *qk = json_escape_dup(raw + par_e, pn_e - par_e);
            if (!qk || !append_str_buf(&js, &jlen, &jcap, qk, strlen(qk)) ||
                !append_str_buf(&js, &jlen, &jcap, ":", 1u)) {
                free(qk); free(js); free_call_vec(calls, n_calls); return false;
            }
            free(qk);

            char *pval = NULL;
            size_t pvlen = 0u;
            if (!copy_nonctrl_slice(raw, ctrl, pv_s, pv_e, false, &pval, &pvlen)) {
                free(js); free_call_vec(calls, n_calls); return false;
            }
            if (is_str) {
                char *qv = json_escape_dup(pval, pvlen);
                free(pval);
                if (!qv || !append_str_buf(&js, &jlen, &jcap, qv, strlen(qv))) {
                    free(qv); free(js); free_call_vec(calls, n_calls); return false;
                }
                free(qv);
            } else {
                size_t vs = 0u, ve = pvlen;
                while (vs < ve && is_ascii_ws(pval[vs])) vs++;
                while (ve > vs && is_ascii_ws(pval[ve - 1u])) ve--;
                k3_json_document vdoc;
                memset(&vdoc, 0, sizeof vdoc);
                const bool v_valid = (ve > vs) && k3_json_parse(&vdoc, pval + vs, ve - vs, NULL, 0u);
                k3_json_document_free(&vdoc);
                if (!v_valid) {
                    free(pval);
                    inv_ok = false;
                    break;
                }
                const bool ok = append_str_buf(&js, &jlen, &jcap, pval + vs, ve - vs);
                free(pval);
                if (!ok) { free(js); free_call_vec(calls, n_calls); return false; }
            }
            pc = par_after;
        }

        if (!inv_ok) {
            free(js);
            free_call_vec(calls, n_calls);
            return true;
        }
        if (!append_str_buf(&js, &jlen, &jcap, "}}", 2u)) {
            free(js);
            free_call_vec(calls, n_calls);
            return false;
        }

        /* Final defense-in-depth JSON validation of assembled call object. */
        k3_json_document jdoc;
        memset(&jdoc, 0, sizeof jdoc);
        const bool j_valid = k3_json_parse(&jdoc, js, jlen, NULL, 0u) &&
                             jdoc.root >= 0 &&
                             jdoc.tokens[jdoc.root].type == K3_JSON_OBJECT &&
                             k3_json_object_get(&jdoc, jdoc.root, "arguments") >= 0;
        k3_json_document_free(&jdoc);
        if (!j_valid) {
            free(js);
            free_call_vec(calls, n_calls);
            return true;
        }

        if (!tool_name_is_allowed(raw + inv_e, name_e - inv_e, allowed_names, allowed_count)) {
            free(js);
            cur = inv_after;
            continue;
        }

        char **narr = (char **)realloc(calls, (n_calls + 1u) * sizeof(char *));
        if (!narr) {
            free(js);
            free_call_vec(calls, n_calls);
            return false;
        }
        calls = narr;
        calls[n_calls++] = js;
        cur = inv_after;
    }

    if (n_calls == 0u) {
        free_call_vec(calls, n_calls);
        return true;
    }
    *out_calls = calls;
    *out_count = n_calls;
    *out_valid = true;
    return true;
}

static size_t utf8_complete_prefix_len(const char *s, size_t n)
{
    if (n == 0u) return 0u;
    size_t i = n;
    size_t back = 0u;
    while (i > 0u && back < 3u && ((unsigned char)s[i - 1u] & 0xC0u) == 0x80u) {
        i--;
        back++;
    }
    if (i == 0u) return n;
    const unsigned char lead = (unsigned char)s[i - 1u];
    size_t need = 1u;
    if ((lead & 0x80u) == 0x00u) need = 1u;
    else if ((lead & 0xE0u) == 0xC0u) need = 2u;
    else if ((lead & 0xF0u) == 0xE0u) need = 3u;
    else if ((lead & 0xF8u) == 0xF0u) need = 4u;
    else return n;
    const size_t have = n - (i - 1u);
    return (have < need) ? (i - 1u) : n;
}

static size_t dsml_boundary_hold_len(const char *s, size_t n)
{
    static const size_t kMaxWsHold = 1024u;
    if (n == 0u) return 0u;
    size_t p = n;
    if (s[p - 1u] == '<') p--;
    size_t ws = 0u;
    while (p > 0u && ws < kMaxWsHold && is_ascii_ws(s[p - 1u])) {
        p--;
        ws++;
    }
    return n - p;
}

static bool find_bytes_first(const char *hay, size_t hlen,
                             const char *needle, size_t nlen,
                             size_t *out_pos)
{
    if (nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) {
            *out_pos = i;
            return true;
        }
    }
    return false;
}

static bool stream_flush_reason(ds41_stream_parser *p, bool force_all)
{
    if (p->pending_reason_len == 0u) return true;
    const size_t n = force_all
        ? p->pending_reason_len
        : utf8_complete_prefix_len(p->pending_reason, p->pending_reason_len);
    if (n == 0u) return true;
    if (!append_str_buf(&p->reasoning, &p->reasoning_size, &p->reasoning_cap,
                        p->pending_reason, n)) {
        return false;
    }
    const size_t rem = p->pending_reason_len - n;
    if (rem > 0u) memmove(p->pending_reason, p->pending_reason + n, rem);
    p->pending_reason_len = rem;
    p->pending_reason[rem] = '\0';
    return true;
}

static bool stream_flush_answer(ds41_stream_parser *p, bool force_all)
{
    if (p->pending_answer_len == 0u) return true;
    size_t n = 0u;
    if (force_all) {
        n = p->pending_answer_len;
    } else {
        size_t hold = (p->max_stop_len > 1u) ? (p->max_stop_len - 1u) : 0u;
        if (p->allow_tools) {
            const size_t dhold = dsml_boundary_hold_len(p->pending_answer, p->pending_answer_len);
            if (dhold > hold) hold = dhold;
        }
        if (p->pending_answer_len <= hold) return true;
        const size_t avail = p->pending_answer_len - hold;
        n = utf8_complete_prefix_len(p->pending_answer, avail);
    }
    if (n == 0u) return true;
    if (!append_str_buf(&p->content, &p->content_size, &p->content_cap,
                        p->pending_answer, n)) {
        return false;
    }
    const size_t rem = p->pending_answer_len - n;
    if (rem > 0u) memmove(p->pending_answer, p->pending_answer + n, rem);
    p->pending_answer_len = rem;
    p->pending_answer[rem] = '\0';
    return true;
}

static bool stream_check_stop_seqs(ds41_stream_parser *p)
{
    if (p->stop_count == 0u || p->pending_answer_len == 0u) return true;
    bool found = false;
    size_t best_pos = 0u;
    for (size_t i = 0u; i < p->stop_count; ++i) {
        const char *ss = p->stop_seqs[i];
        if (!ss || ss[0] == '\0') continue;
        size_t pos = 0u;
        if (find_bytes_first(p->pending_answer, p->pending_answer_len, ss, strlen(ss), &pos)) {
            if (!found || pos < best_pos) {
                found = true;
                best_pos = pos;
            }
        }
    }
    if (!found) return true;
    if (best_pos > 0u) {
        if (!append_str_buf(&p->content, &p->content_size, &p->content_cap,
                            p->pending_answer, best_pos)) {
            return false;
        }
    }
    p->pending_answer_len = 0u;
    if (p->pending_answer) p->pending_answer[0] = '\0';
    p->stopped = true;
    p->finalized = true;
    p->stopped_on_stop_seq = true;
    p->state = DS41_PARSE_DONE;
    p->finish_reason = "stop";
    return true;
}

static bool stream_finalize_dsml(ds41_stream_parser *p)
{
    if (p->dsml_len == 0u) return true;

    size_t open_s = 0u, open_e = 0u;
    if (find_dsml_tag(p->dsml_raw, p->dsml_ctrl, 0u, p->dsml_len, "<", " calls>", &open_s, &open_e)) {
        char *pre = NULL;
        size_t pre_len = 0u;
        if (!copy_nonctrl_slice(p->dsml_raw, p->dsml_ctrl, 0u, open_s, true, &pre, &pre_len)) {
            return false;
        }
        const bool ok_pre = (pre_len == 0u) ||
            append_str_buf(&p->content, &p->content_size, &p->content_cap, pre, pre_len);
        free(pre);
        if (!ok_pre) return false;

        size_t close_s = 0u, close_e = 0u;
        if (find_dsml_tag(p->dsml_raw, p->dsml_ctrl, open_e, p->dsml_len, "</", " calls>", &close_s, &close_e)) {
            char **calls = NULL;
            size_t n_calls = 0u;
            bool valid = false;
            if (!parse_dsml_calls_block_tagged(p->dsml_raw, p->dsml_ctrl, open_e, close_s,
                                               p->allowed_tool_names, p->allowed_tool_count,
                                               &calls, &n_calls, &valid)) {
                return false;
            }
            if (valid && n_calls > 0u) {
                char **narr = (char **)realloc(
                    p->tool_call_jsons, (p->tool_call_count + n_calls) * sizeof(char *));
                if (!narr) {
                    free_call_vec(calls, n_calls);
                    return false;
                }
                p->tool_call_jsons = narr;
                for (size_t i = 0u; i < n_calls; ++i) {
                    p->tool_call_jsons[p->tool_call_count++] = calls[i];
                }
                free(calls);
            } else {
                free_call_vec(calls, n_calls);
            }
        }
    } else {
        /* Truncated inside "<｜DSML｜ calls>" opening tag before '>': keep only trimmed prefix before '<'. */
        size_t lt_pos = 0u;
        for (size_t i = 0u; i < p->dsml_first_ctrl_end; ++i) {
            if (p->dsml_ctrl[i] == 1u) {
                lt_pos = (i > 0u && p->dsml_ctrl[i - 1u] == 0u && p->dsml_raw[i - 1u] == '<')
                    ? (i - 1u) : i;
                break;
            }
        }
        char *pre = NULL;
        size_t pre_len = 0u;
        if (!copy_nonctrl_slice(p->dsml_raw, p->dsml_ctrl, 0u, lt_pos, true, &pre, &pre_len)) {
            return false;
        }
        const bool ok_pre = (pre_len == 0u) ||
            append_str_buf(&p->content, &p->content_size, &p->content_cap, pre, pre_len);
        free(pre);
        if (!ok_pre) return false;
    }

    p->dsml_len = 0u;
    p->dsml_first_ctrl_end = 0u;
    return true;
}

static void stream_fill_delta(ds41_stream_parser *p, ds41_stream_delta *delta)
{
    if (!delta) {
        p->reasoning_emitted = p->reasoning_size;
        p->content_emitted = p->content_size;
        p->tool_calls_emitted = p->tool_call_count;
        return;
    }
    memset(delta, 0, sizeof *delta);
    if (p->reasoning_size > p->reasoning_emitted) {
        delta->reasoning_delta = p->reasoning + p->reasoning_emitted;
        delta->reasoning_delta_len = p->reasoning_size - p->reasoning_emitted;
        p->reasoning_emitted = p->reasoning_size;
    }
    if (p->content_size > p->content_emitted) {
        delta->content_delta = p->content + p->content_emitted;
        delta->content_delta_len = p->content_size - p->content_emitted;
        p->content_emitted = p->content_size;
    }
    if (p->tool_call_count > p->tool_calls_emitted) {
        delta->tool_calls_delta = (const char *const *)(p->tool_call_jsons + p->tool_calls_emitted);
        delta->tool_calls_delta_count = p->tool_call_count - p->tool_calls_emitted;
        p->tool_calls_emitted = p->tool_call_count;
    }
}

bool ds41_stream_parser_init(ds41_stream_parser   *p,
                             const ds41_tokenizer *tok,
                             bool                  thinking_open,
                             bool                  allow_tools,
                             const char *const    *allowed_tool_names,
                             size_t                allowed_tool_count,
                             const char *const    *stop_seqs,
                             size_t                stop_count,
                             char                 *error,
                             size_t                error_size)
{
    if (!p || !tok) return fail(error, error_size, "invalid stream_parser_init args");
    memset(p, 0, sizeof *p);
    p->tok = tok;
    p->allow_tools = allow_tools && (allowed_tool_names == NULL || allowed_tool_count > 0u);
    p->allowed_tool_names = allowed_tool_names;
    p->allowed_tool_count = allowed_tool_count;
    p->stop_seqs = stop_seqs;
    p->stop_count = stop_count;
    p->state = thinking_open ? DS41_PARSE_THINK : DS41_PARSE_ANSWER;
    p->finish_reason = "length";

    for (size_t i = 0u; i < stop_count; ++i) {
        if (stop_seqs && stop_seqs[i]) {
            const size_t sl = strlen(stop_seqs[i]);
            if (sl > p->max_stop_len) p->max_stop_len = sl;
        }
    }
    if (!append_str_buf(&p->reasoning, &p->reasoning_size, &p->reasoning_cap, "", 0u) ||
        !append_str_buf(&p->content, &p->content_size, &p->content_cap, "", 0u)) {
        ds41_stream_parser_free(p);
        return fail(error, error_size, "OOM initializing stream parser");
    }
    return true;
}

void ds41_stream_parser_free(ds41_stream_parser *p)
{
    if (!p) return;
    free(p->reasoning);
    free(p->content);
    free_call_vec(p->tool_call_jsons, p->tool_call_count);
    free(p->pending_reason);
    free(p->pending_answer);
    free(p->dsml_raw);
    free(p->dsml_ctrl);
    memset(p, 0, sizeof *p);
}

bool ds41_stream_parser_push(ds41_stream_parser *p,
                             uint32_t            token_id,
                             ds41_stream_delta  *delta_opt,
                             char               *error,
                             size_t              error_size)
{
    if (!p || !p->tok) return fail(error, error_size, "invalid stream_parser_push args");
    if (p->stopped || p->finalized) {
        stream_fill_delta(p, delta_opt);
        return true;
    }

    if (token_id == DS41_TOKEN_EOS || token_id == DS41_TOKEN_EOT) {
        bool ok = true;
        if (p->state == DS41_PARSE_THINK) ok = stream_flush_reason(p, true);
        else if (p->state == DS41_PARSE_ANSWER) ok = stream_flush_answer(p, true);
        else if (p->state == DS41_PARSE_DSML) ok = stream_finalize_dsml(p);
        if (!ok) return fail(error, error_size, "OOM finalizing on EOS");
        p->stopped = true;
        p->finalized = true;
        p->stopped_on_eos = true;
        p->state = DS41_PARSE_DONE;
        p->finish_reason = (p->tool_call_count > 0u) ? "tool_calls" : "stop";
        stream_fill_delta(p, delta_opt);
        return true;
    }

    if (token_id == DS41_TOKEN_THINK_END && p->state == DS41_PARSE_THINK) {
        if (!stream_flush_reason(p, true)) return fail(error, error_size, "OOM flushing reasoning");
        p->state = DS41_PARSE_ANSWER;
        stream_fill_delta(p, delta_opt);
        return true;
    }

    if (token_id == DS41_TOKEN_THINK_START) {
        if (p->state == DS41_PARSE_ANSWER) {
            if (!stream_flush_answer(p, true)) return fail(error, error_size, "OOM flushing answer");
            p->state = DS41_PARSE_THINK;
        } else if (p->state == DS41_PARSE_DSML) {
            if (!stream_finalize_dsml(p)) return fail(error, error_size, "OOM flushing DSML");
            p->state = DS41_PARSE_THINK;
        }
        stream_fill_delta(p, delta_opt);
        return true;
    }

    const uint8_t *pb = NULL;
    size_t plen = 0u;
    bool is_spec = false;
    if (!ds41_tokenizer_piece(p->tok, token_id, &pb, &plen, &is_spec)) {
        stream_fill_delta(p, delta_opt);
        return true;
    }

    if (p->state == DS41_PARSE_THINK) {
        /* Inside reasoning: ignore all special/control tokens (including DSML!). */
        if (!is_spec && plen > 0u) {
            if (!append_str_buf(&p->pending_reason, &p->pending_reason_len, &p->pending_reason_cap,
                                (const char *)pb, plen) ||
                !stream_flush_reason(p, false)) {
                return fail(error, error_size, "OOM appending reasoning");
            }
        }
        stream_fill_delta(p, delta_opt);
        return true;
    }

    if (p->state == DS41_PARSE_DSML) {
        if (is_spec) {
            if (token_id == DS41_TOKEN_DSML && plen > 0u) {
                if (!append_tagged_buf(&p->dsml_raw, &p->dsml_ctrl, &p->dsml_len, &p->dsml_cap,
                                       (const char *)pb, plen, true)) {
                    return fail(error, error_size, "OOM appending DSML control");
                }
            }
        } else if (plen > 0u) {
            if (!append_tagged_buf(&p->dsml_raw, &p->dsml_ctrl, &p->dsml_len, &p->dsml_cap,
                                   (const char *)pb, plen, false)) {
                return fail(error, error_size, "OOM appending DSML text");
            }
        }

        /* Bail out immediately if tokens right after first DS41_TOKEN_DSML do not match " calls>". */
        static const char kCallsOpen[] = " calls>";
        const size_t kCallsOpenLen = 7u;
        const size_t rem = p->dsml_len - p->dsml_first_ctrl_end;
        const size_t chk = (rem < kCallsOpenLen) ? rem : kCallsOpenLen;
        bool mismatch = false;
        for (size_t k = 0u; k < chk; ++k) {
            const size_t idx = p->dsml_first_ctrl_end + k;
            if (p->dsml_ctrl[idx] != 0u || p->dsml_raw[idx] != kCallsOpen[k]) {
                mismatch = true;
                break;
            }
        }
        if (mismatch) {
            char *nonctrl = NULL;
            size_t nlen = 0u;
            if (!copy_nonctrl_slice(p->dsml_raw, p->dsml_ctrl, 0u, p->dsml_len, false, &nonctrl, &nlen)) {
                return fail(error, error_size, "OOM recovering false-start DSML");
            }
            p->dsml_len = 0u;
            p->dsml_first_ctrl_end = 0u;
            p->state = DS41_PARSE_ANSWER;
            const bool ok_rec = (nlen == 0u) ||
                append_str_buf(&p->pending_answer, &p->pending_answer_len, &p->pending_answer_cap,
                               nonctrl, nlen);
            free(nonctrl);
            if (!ok_rec || !stream_check_stop_seqs(p)) {
                return fail(error, error_size, "OOM flushing recovered DSML");
            }
            if (!p->stopped && !stream_flush_answer(p, false)) {
                return fail(error, error_size, "OOM flushing recovered answer");
            }
        }
        stream_fill_delta(p, delta_opt);
        return true;
    }

    /* State == DS41_PARSE_ANSWER */
    if (is_spec) {
        if (p->allow_tools && token_id == DS41_TOKEN_DSML && plen > 0u &&
            p->pending_answer_len > 0u && p->pending_answer[p->pending_answer_len - 1u] == '<') {
            const size_t hold = dsml_boundary_hold_len(p->pending_answer, p->pending_answer_len);
            const size_t flush_n = p->pending_answer_len - hold;
            if (flush_n > 0u) {
                if (!append_str_buf(&p->content, &p->content_size, &p->content_cap,
                                    p->pending_answer, flush_n)) {
                    return fail(error, error_size, "OOM flushing answer prefix");
                }
            }
            p->dsml_len = 0u;
            if (!append_tagged_buf(&p->dsml_raw, &p->dsml_ctrl, &p->dsml_len, &p->dsml_cap,
                                   p->pending_answer + flush_n, hold, false) ||
                !append_tagged_buf(&p->dsml_raw, &p->dsml_ctrl, &p->dsml_len, &p->dsml_cap,
                                   (const char *)pb, plen, true)) {
                return fail(error, error_size, "OOM staging DSML block");
            }
            p->dsml_first_ctrl_end = p->dsml_len;
            p->pending_answer_len = 0u;
            p->pending_answer[0] = '\0';
            p->state = DS41_PARSE_DSML;
        }
        stream_fill_delta(p, delta_opt);
        return true;
    }

    if (plen > 0u) {
        if (!append_str_buf(&p->pending_answer, &p->pending_answer_len, &p->pending_answer_cap,
                            (const char *)pb, plen) ||
            !stream_check_stop_seqs(p)) {
            return fail(error, error_size, "OOM appending answer");
        }
        if (!p->stopped && !stream_flush_answer(p, false)) {
            return fail(error, error_size, "OOM flushing answer");
        }
    }
    stream_fill_delta(p, delta_opt);
    return true;
}

bool ds41_stream_parser_finish(ds41_stream_parser *p,
                               ds41_stream_delta  *delta_opt,
                               char               *error,
                               size_t              error_size)
{
    if (!p) return fail(error, error_size, "invalid stream_parser_finish args");
    if (p->finalized) {
        stream_fill_delta(p, delta_opt);
        return true;
    }
    bool ok = true;
    if (p->state == DS41_PARSE_THINK) ok = stream_flush_reason(p, true);
    else if (p->state == DS41_PARSE_ANSWER) ok = stream_flush_answer(p, true);
    else if (p->state == DS41_PARSE_DSML) ok = stream_finalize_dsml(p);
    if (!ok) return fail(error, error_size, "OOM finalizing stream parser");
    p->finalized = true;
    p->state = DS41_PARSE_DONE;
    p->finish_reason = (p->tool_call_count > 0u) ? "tool_calls" : "length";
    stream_fill_delta(p, delta_opt);
    return true;
}

bool ds41_response_parse_filtered(const ds41_tokenizer *tok,
                                  const uint32_t       *ids,
                                  size_t                count,
                                  bool                  thinking_open,
                                  bool                  parse_tools,
                                  const char *const    *allowed_tool_names,
                                  size_t                allowed_tool_count,
                                  const char *const    *stop_seqs,
                                  size_t                stop_count,
                                  ergo_parsed_response *out,
                                  char                 *error,
                                  size_t                error_size)
{
    if (!tok || !out) return fail(error, error_size, "invalid response_parse args");
    memset(out, 0, sizeof *out);

    ds41_stream_parser sp;
    if (!ds41_stream_parser_init(&sp, tok, thinking_open, parse_tools,
                                 allowed_tool_names, allowed_tool_count,
                                 stop_seqs, stop_count, error, error_size)) {
        return false;
    }
    for (size_t i = 0u; i < count && !sp.stopped; ++i) {
        if (!ds41_stream_parser_push(&sp, ids[i], NULL, error, error_size)) {
            ds41_stream_parser_free(&sp);
            return false;
        }
    }
    if (!ds41_stream_parser_finish(&sp, NULL, error, error_size)) {
        ds41_stream_parser_free(&sp);
        return false;
    }

    /* Transfer ownership of parsed buffers directly to out. */
    out->reasoning = sp.reasoning;
    out->reasoning_size = sp.reasoning_size;
    sp.reasoning = NULL;
    out->content = sp.content;
    out->content_size = sp.content_size;
    sp.content = NULL;
    out->tool_call_jsons = sp.tool_call_jsons;
    out->tool_call_count = sp.tool_call_count;
    sp.tool_call_jsons = NULL;
    sp.tool_call_count = 0u;
    out->stopped_on_eos = sp.stopped_on_eos;

    ds41_stream_parser_free(&sp);
    return true;
}

bool ds41_response_parse_ex(const ds41_tokenizer *tok,
                            const uint32_t       *ids,
                            size_t                count,
                            bool                  thinking_open,
                            bool                  parse_tools,
                            ergo_parsed_response *out,
                            char                 *error,
                            size_t                error_size)
{
    return ds41_response_parse_filtered(tok, ids, count, thinking_open, parse_tools,
                                        NULL, 0u, NULL, 0u, out, error, error_size);
}

bool ds41_response_parse(const ds41_tokenizer *tok,
                         const uint32_t       *ids,
                         size_t                count,
                         bool                  thinking_open,
                         ergo_parsed_response *out,
                         char                 *error,
                         size_t                error_size)
{
    return ds41_response_parse_ex(tok, ids, count, thinking_open, true, out, error, error_size);
}

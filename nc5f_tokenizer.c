#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "nc5f_tokenizer.h"

#include "nc5f_architecture.h"

#include "k3_json.h"

#include <unicode/uregex.h>
#include <unicode/utext.h>
#include <unicode/utypes.h>

#include <dirent.h>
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
    NC5F_HASH_CAPACITY = 1u << 19, /* 524,288 slots for 261,144 normal tokens (~50% load) */
};

/* Official Mistral Tekken v15 (tekken-num3) pre-tokenizer pattern from tekken.json. */
static const char *NC5F_PRETOKENIZER_PATTERN =
    "[^\\r\\n\\p{L}\\p{N}]?"
    "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?"
    "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|"
    "\\p{N}{1,2}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|"
    "\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|"
    "\\s+";

typedef struct {
    uint32_t offset;
    uint32_t size;
    bool     is_special;
} nc5f_vocab_piece;

typedef struct {
    uint64_t hash;
    uint32_t token_id;
    bool     used;
} nc5f_hash_entry;

struct nc5f_tokenizer {
    uint8_t            *piece_data;
    size_t              piece_data_size;
    size_t              piece_data_cap;
    nc5f_vocab_piece   *pieces;      /* [NC5F_TOKEN_VOCAB_SIZE] */
    nc5f_hash_entry    *hash_table;  /* [NC5F_HASH_CAPACITY] */
    URegularExpression *pretokenizer;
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

/* ---------------- GPT-2 byte-unicode reverse mapping ---------------- */

static int16_t g_gpt2_u2b[512];
static bool    g_gpt2_u2b_ready = false;

static void init_gpt2_u2b(void)
{
    if (g_gpt2_u2b_ready) return;
    for (int i = 0; i < 512; ++i) g_gpt2_u2b[i] = -1;
    bool used[256];
    memset(used, 0, sizeof used);
    for (int b = 33; b <= 126; ++b)  { g_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 161; b <= 172; ++b) { g_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 174; b <= 255; ++b) { g_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (!used[b]) {
            g_gpt2_u2b[next_cp++] = (int16_t)b;
        }
    }
    g_gpt2_u2b_ready = true;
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
        if (cp >= 512u || g_gpt2_u2b[cp] < 0) return false;
        if (o >= dst_cap) return false;
        dst[o++] = (uint8_t)g_gpt2_u2b[cp];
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

/* ---------------- Hash table & piece storage ---------------- */

static bool append_piece(nc5f_tokenizer *tok,
                         const uint8_t  *bytes,
                         size_t          len,
                         uint32_t       *out_off)
{
    if (tok->piece_data_size + len > tok->piece_data_cap) {
        size_t nc = tok->piece_data_cap ? tok->piece_data_cap * 2u : (4u << 20);
        while (nc < tok->piece_data_size + len) nc *= 2u;
        uint8_t *p = (uint8_t *)realloc(tok->piece_data, nc);
        if (!p) return false;
        tok->piece_data = p;
        tok->piece_data_cap = nc;
    }
    *out_off = (uint32_t)tok->piece_data_size;
    if (len > 0u) memcpy(tok->piece_data + tok->piece_data_size, bytes, len);
    tok->piece_data_size += len;
    return true;
}

static bool vocab_insert(nc5f_tokenizer *tok, uint32_t id)
{
    const nc5f_vocab_piece *vp = &tok->pieces[id];
    const uint8_t *bytes = tok->piece_data + vp->offset;
    const uint64_t h = fnv1a_bytes(bytes, vp->size);
    const size_t mask = (size_t)NC5F_HASH_CAPACITY - 1u;
    size_t slot = (size_t)h & mask;
    for (size_t probe = 0u; probe < NC5F_HASH_CAPACITY; ++probe) {
        nc5f_hash_entry *e = &tok->hash_table[slot];
        if (!e->used) {
            e->hash = h;
            e->token_id = id;
            e->used = true;
            return true;
        }
        if (e->hash == h) {
            const nc5f_vocab_piece *ep = &tok->pieces[e->token_id];
            if (ep->size == vp->size &&
                (vp->size == 0u ||
                 memcmp(tok->piece_data + ep->offset, bytes, vp->size) == 0)) {
                if (id < e->token_id) e->token_id = id;
                return true;
            }
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

static bool vocab_lookup(const nc5f_tokenizer *tok,
                         const uint8_t        *bytes,
                         size_t                len,
                         uint32_t             *out_id)
{
    const uint64_t h = fnv1a_bytes(bytes, len);
    const size_t mask = (size_t)NC5F_HASH_CAPACITY - 1u;
    size_t slot = (size_t)h & mask;
    for (size_t probe = 0u; probe < NC5F_HASH_CAPACITY; ++probe) {
        const nc5f_hash_entry *e = &tok->hash_table[slot];
        if (!e->used) return false;
        if (e->hash == h) {
            const nc5f_vocab_piece *ep = &tok->pieces[e->token_id];
            if (ep->size == len &&
                (len == 0u ||
                 memcmp(tok->piece_data + ep->offset, bytes, len) == 0)) {
                *out_id = e->token_id;
                return true;
            }
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

static bool resolve_shard1_gguf(const char *path_or_dir,
                                char       *out_path,
                                size_t      out_cap,
                                char       *error,
                                size_t      error_size)
{
    struct stat st;
    if (stat(path_or_dir, &st) != 0) {
        return fail(error, error_size, "stat(%s) failed: %s", path_or_dir, strerror(errno));
    }
    if (!S_ISDIR(st.st_mode)) {
        if (strlen(path_or_dir) + 1u > out_cap) {
            return fail(error, error_size, "GGUF path too long");
        }
        strcpy(out_path, path_or_dir);
        return true;
    }
    DIR *dir = opendir(path_or_dir);
    if (!dir) {
        return fail(error, error_size, "opendir(%s) failed: %s", path_or_dir, strerror(errno));
    }
    char best_shard1[PATH_MAX];
    char fallback[PATH_MAX];
    best_shard1[0] = '\0';
    fallback[0] = '\0';
    struct dirent *ent = NULL;
    while ((ent = readdir(dir)) != NULL) {
        const char *name = ent->d_name;
        const size_t nlen = strlen(name);
        if (nlen < 6u || strcmp(name + nlen - 5u, ".gguf") != 0) continue;
        if (strncmp(name, "mtp-", 4u) == 0 || strncmp(name, "mmproj-", 7u) == 0) continue;
        if (strstr(name, "-00001-of-") != NULL) {
            if (!best_shard1[0] || strcmp(name, best_shard1) < 0) {
                snprintf(best_shard1, sizeof best_shard1, "%s", name);
            }
        } else if (!fallback[0] || strcmp(name, fallback) < 0) {
            snprintf(fallback, sizeof fallback, "%s", name);
        }
    }
    closedir(dir);
    const char *chosen = best_shard1[0] ? best_shard1 : fallback;
    if (!chosen[0]) {
        return fail(error, error_size, "no trunk .gguf shard found in %s", path_or_dir);
    }
    const int n = snprintf(out_path, out_cap, "%s/%s", path_or_dir, chosen);
    if (n <= 0 || (size_t)n >= out_cap) {
        return fail(error, error_size, "resolved shard path too long");
    }
    return true;
}

bool nc5f_tokenizer_create(nc5f_tokenizer **out,
                           const char      *model_dir_or_gguf,
                           char            *error,
                           size_t           error_size)
{
    if (!out || !model_dir_or_gguf) {
        return fail(error, error_size, "invalid nc5f_tokenizer_create args");
    }
    *out = NULL;
    init_gpt2_u2b();

    char gguf_path[PATH_MAX];
    if (!resolve_shard1_gguf(model_dir_or_gguf, gguf_path, sizeof gguf_path,
                             error, error_size)) {
        return false;
    }

    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) {
        return fail(error, error_size, "open(%s) failed: %s", gguf_path, strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return fail(error, error_size, "fstat(%s) failed", gguf_path);
    }

    nc5f_tokenizer *tok = (nc5f_tokenizer *)calloc(1u, sizeof *tok);
    if (!tok) {
        close(fd);
        return fail(error, error_size, "OOM allocating nc5f_tokenizer");
    }
    tok->pieces = (nc5f_vocab_piece *)calloc(NC5F_TOKEN_VOCAB_SIZE, sizeof *tok->pieces);
    tok->hash_table = (nc5f_hash_entry *)calloc(NC5F_HASH_CAPACITY, sizeof *tok->hash_table);
    if (!tok->pieces || !tok->hash_table) {
        close(fd);
        nc5f_tokenizer_destroy(tok);
        return fail(error, error_size, "OOM allocating tokenizer tables");
    }

    gbuf_reader r;
    if (!gr_init(&r, fd, (uint64_t)st.st_size)) {
        close(fd);
        nc5f_tokenizer_destroy(tok);
        return fail(error, error_size, "OOM allocating GGUF reader buffer");
    }

    char magic[4];
    uint32_t ver = 0u;
    uint64_t n_tensors = 0u, n_kv = 0u;
    if (!gr_read(&r, magic, 4u) || memcmp(magic, "GGUF", 4u) != 0 ||
        !gr_u32(&r, &ver) || (ver != 2u && ver != 3u) ||
        !gr_u64(&r, &n_tensors) || !gr_u64(&r, &n_kv)) {
        gr_free(&r);
        close(fd);
        nc5f_tokenizer_destroy(tok);
        return fail(error, error_size, "invalid GGUF header in %s", gguf_path);
    }

    bool loaded_tokens = false;
    uint8_t tmp_raw[4096];
    uint8_t dec_buf[4096];

    for (uint64_t k = 0u; k < n_kv && !loaded_tokens; ++k) {
        char *key = NULL;
        size_t key_len = 0u;
        uint32_t vtype = 0u;
        if (!gr_read_str(&r, &key, &key_len, 65536u) || !gr_u32(&r, &vtype)) {
            free(key);
            gr_free(&r);
            close(fd);
            nc5f_tokenizer_destroy(tok);
            return fail(error, error_size, "corrupt GGUF KV entry %" PRIu64, k);
        }
        if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vtype == 9u) {
            free(key);
            uint32_t et = 0u;
            uint64_t ln = 0u;
            if (!gr_u32(&r, &et) || et != 8u || !gr_u64(&r, &ln) ||
                ln != NC5F_TOKEN_VOCAB_SIZE) {
                gr_free(&r);
                close(fd);
                nc5f_tokenizer_destroy(tok);
                return fail(error, error_size,
                            "unexpected tokenizer.ggml.tokens shape (et=%u ln=%" PRIu64 ")",
                            et, ln);
            }
            for (uint32_t id = 0u; id < NC5F_TOKEN_VOCAB_SIZE; ++id) {
                uint64_t slen = 0u;
                if (!gr_u64(&r, &slen) || slen >= sizeof(tmp_raw) ||
                    (slen > 0u && !gr_read(&r, tmp_raw, (size_t)slen))) {
                    gr_free(&r);
                    close(fd);
                    nc5f_tokenizer_destroy(tok);
                    return fail(error, error_size, "failed reading token %u", id);
                }
                uint32_t off = 0u;
                if (id < NC5F_TOKEN_SPECIAL_COUNT) {
                    if (!append_piece(tok, tmp_raw, (size_t)slen, &off)) {
                        gr_free(&r);
                        close(fd);
                        nc5f_tokenizer_destroy(tok);
                        return fail(error, error_size, "OOM storing special token %u", id);
                    }
                    tok->pieces[id].offset = off;
                    tok->pieces[id].size = (uint32_t)slen;
                    tok->pieces[id].is_special = true;
                } else {
                    size_t dlen = 0u;
                    if (!decode_gpt2_utf8_to_bytes(tmp_raw, (size_t)slen,
                                                   dec_buf, sizeof(dec_buf), &dlen) ||
                        !append_piece(tok, dec_buf, dlen, &off)) {
                        gr_free(&r);
                        close(fd);
                        nc5f_tokenizer_destroy(tok);
                        return fail(error, error_size, "failed decoding token %u", id);
                    }
                    tok->pieces[id].offset = off;
                    tok->pieces[id].size = (uint32_t)dlen;
                    tok->pieces[id].is_special = false;
                    if (!vocab_insert(tok, id)) {
                        gr_free(&r);
                        close(fd);
                        nc5f_tokenizer_destroy(tok);
                        return fail(error, error_size, "vocab hash table full at %u", id);
                    }
                }
            }
            loaded_tokens = true;
            break;
        }
        free(key);
        if (!gr_skip_val(&r, vtype)) {
            gr_free(&r);
            close(fd);
            nc5f_tokenizer_destroy(tok);
            return fail(error, error_size, "failed skipping GGUF KV entry %" PRIu64, k);
        }
    }

    gr_free(&r);
    close(fd);

    if (!loaded_tokens) {
        nc5f_tokenizer_destroy(tok);
        return fail(error, error_size, "tokenizer.ggml.tokens not found in %s", gguf_path);
    }

    const nc5f_vocab_piece *p_bos = &tok->pieces[NC5F_TOKEN_BOS];
    const nc5f_vocab_piece *p_eos = &tok->pieces[NC5F_TOKEN_EOS];
    if (p_bos->size != 3u || memcmp(tok->piece_data + p_bos->offset, "<s>", 3u) != 0 ||
        p_eos->size != 4u || memcmp(tok->piece_data + p_eos->offset, "</s>", 4u) != 0) {
        nc5f_tokenizer_destroy(tok);
        return fail(error, error_size, "BOS/EOS token mismatch in %s", gguf_path);
    }
    for (uint32_t b = 0u; b < 256u; ++b) {
        uint8_t byte_val = (uint8_t)b;
        uint32_t found = 0u;
        if (!vocab_lookup(tok, &byte_val, 1u, &found)) {
            nc5f_tokenizer_destroy(tok);
            return fail(error, error_size, "single byte 0x%02x missing from vocab", b);
        }
    }

    UErrorCode uerr = U_ZERO_ERROR;
    UParseError perr;
    memset(&perr, 0, sizeof perr);
    tok->pretokenizer = uregex_openC(NC5F_PRETOKENIZER_PATTERN,
                                     UREGEX_ERROR_ON_UNKNOWN_ESCAPES,
                                     &perr, &uerr);
    if (U_FAILURE(uerr) || !tok->pretokenizer) {
        nc5f_tokenizer_destroy(tok);
        return fail(error, error_size,
                    "compiling tekken-num3 ICU regex failed at offset %d: %s",
                    perr.offset, u_errorName(uerr));
    }

    *out = tok;
    return true;
}

void nc5f_tokenizer_destroy(nc5f_tokenizer *tok)
{
    if (!tok) return;
    if (tok->pretokenizer) uregex_close(tok->pretokenizer);
    free(tok->hash_table);
    free(tok->pieces);
    free(tok->piece_data);
    free(tok);
}

uint32_t nc5f_tokenizer_vocab_size(const nc5f_tokenizer *tok)
{
    return tok ? NC5F_TOKEN_VOCAB_SIZE : 0u;
}

/* ---------------- Tiktoken min-rank BPE with ignore_merges ---------------- */

static bool encode_bpe_piece(const nc5f_tokenizer *tok,
                             const uint8_t        *piece,
                             size_t                piece_size,
                             ergo_token_buffer    *out,
                             char                 *error,
                             size_t                error_size)
{
    if (piece_size == 0u) return true;

    /* ignore_merges = true: emit whole pre-tokenized slice immediately if in vocab. */
    uint32_t whole = 0u;
    if (vocab_lookup(tok, piece, piece_size, &whole)) {
        if (!ergo_token_buffer_push(out, whole)) {
            return fail(error, error_size, "OOM pushing token");
        }
        return true;
    }

    if (piece_size == 1u) {
        return fail(error, error_size, "single byte 0x%02x missing from vocab", piece[0]);
    }

    uint32_t stack_bounds[257];
    uint32_t stack_ranks[256];
    uint32_t *bounds = stack_bounds;
    uint32_t *ranks = stack_ranks;
    bool heap = false;
    if (piece_size > 256u) {
        bounds = (uint32_t *)malloc((piece_size + 1u) * sizeof(uint32_t));
        ranks = (uint32_t *)malloc(piece_size * sizeof(uint32_t));
        if (!bounds || !ranks) {
            free(bounds);
            free(ranks);
            return fail(error, error_size, "OOM allocating BPE workspace");
        }
        heap = true;
    }

    size_t bcount = piece_size + 1u;
    for (size_t i = 0u; i < bcount; ++i) bounds[i] = (uint32_t)i;
    for (size_t i = 0u; i + 2u < bcount; ++i) {
        uint32_t r = UINT32_MAX;
        (void)vocab_lookup(tok, piece + bounds[i],
                           (size_t)(bounds[i + 2u] - bounds[i]), &r);
        ranks[i] = r;
    }

    while (bcount > 2u) {
        const size_t npairs = bcount - 2u;
        uint32_t best_rank = UINT32_MAX;
        size_t best_idx = SIZE_MAX;
        for (size_t i = 0u; i < npairs; ++i) {
            if (ranks[i] < best_rank) {
                best_rank = ranks[i];
                best_idx = i;
            }
        }
        if (best_idx == SIZE_MAX) break;

        memmove(&bounds[best_idx + 1u], &bounds[best_idx + 2u],
                (bcount - best_idx - 2u) * sizeof(uint32_t));
        bcount--;
        const size_t new_npairs = bcount - 2u;
        if (best_idx < new_npairs) {
            memmove(&ranks[best_idx], &ranks[best_idx + 1u],
                    (new_npairs - best_idx) * sizeof(uint32_t));
        }
        if (best_idx > 0u && best_idx - 1u < new_npairs) {
            uint32_t r = UINT32_MAX;
            (void)vocab_lookup(tok, piece + bounds[best_idx - 1u],
                               (size_t)(bounds[best_idx + 1u] - bounds[best_idx - 1u]), &r);
            ranks[best_idx - 1u] = r;
        }
        if (best_idx < new_npairs) {
            uint32_t r = UINT32_MAX;
            (void)vocab_lookup(tok, piece + bounds[best_idx],
                               (size_t)(bounds[best_idx + 2u] - bounds[best_idx]), &r);
            ranks[best_idx] = r;
        }
    }

    bool ok = true;
    for (size_t i = 0u; i + 1u < bcount; ++i) {
        uint32_t tid = 0u;
        if (!vocab_lookup(tok, piece + bounds[i],
                          (size_t)(bounds[i + 1u] - bounds[i]), &tid)) {
            ok = fail(error, error_size, "vocab missing BPE sub-piece");
            break;
        }
        if (!ergo_token_buffer_push(out, tid)) {
            ok = fail(error, error_size, "OOM pushing BPE token");
            break;
        }
    }
    if (heap) {
        free(bounds);
        free(ranks);
    }
    return ok;
}

bool nc5f_tokenizer_encode(const nc5f_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size)
{
    if (!tok || !out) return fail(error, error_size, "invalid encode args");
    if (!text || text_size == 0u) return true;

    UErrorCode uerr = U_ZERO_ERROR;
    URegularExpression *re = uregex_clone(tok->pretokenizer, &uerr);
    if (U_FAILURE(uerr) || !re) {
        return fail(error, error_size, "uregex_clone failed: %s", u_errorName(uerr));
    }

    UText subject = UTEXT_INITIALIZER;
    UText *opened = utext_openUTF8(&subject, text, (int64_t)text_size, &uerr);
    if (U_FAILURE(uerr) || !opened) {
        uregex_close(re);
        return fail(error, error_size, "utext_openUTF8 failed: %s", u_errorName(uerr));
    }
    uregex_setUText(re, &subject, &uerr);
    if (U_FAILURE(uerr)) {
        utext_close(&subject);
        uregex_close(re);
        return fail(error, error_size, "uregex_setUText failed: %s", u_errorName(uerr));
    }

    int64_t consumed = 0;
    bool ok = true;
    while (uregex_findNext(re, &uerr)) {
        const int64_t start = uregex_start64(re, 0, &uerr);
        const int64_t end   = uregex_end64(re, 0, &uerr);
        if (U_FAILURE(uerr) || start < consumed || end <= start || end > (int64_t)text_size) {
            ok = fail(error, error_size, "ICU regex bounds invalid");
            break;
        }
        if (start > consumed) {
            if (!encode_bpe_piece(tok, (const uint8_t *)text + consumed,
                                  (size_t)(start - consumed), out, error, error_size)) {
                ok = false;
                break;
            }
        }
        if (!encode_bpe_piece(tok, (const uint8_t *)text + start,
                              (size_t)(end - start), out, error, error_size)) {
            ok = false;
            break;
        }
        consumed = end;
    }
    if (ok && U_FAILURE(uerr)) {
        ok = fail(error, error_size, "ICU regex findNext failed: %s", u_errorName(uerr));
    }
    if (ok && consumed < (int64_t)text_size) {
        ok = encode_bpe_piece(tok, (const uint8_t *)text + consumed,
                              (size_t)((int64_t)text_size - consumed), out, error, error_size);
    }

    utext_close(&subject);
    uregex_close(re);
    return ok;
}

bool nc5f_tokenizer_piece(const nc5f_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special)
{
    if (!tok || id >= NC5F_TOKEN_VOCAB_SIZE) return false;
    const nc5f_vocab_piece *p = &tok->pieces[id];
    if (bytes)      *bytes      = tok->piece_data + p->offset;
    if (size)       *size       = p->size;
    if (is_special) *is_special = p->is_special;
    return true;
}

bool nc5f_tokenizer_decode(const nc5f_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size)
{
    if (!tok || !text) return false;
    size_t cap = count * 6u + 64u;
    char *buf = (char *)malloc(cap);
    if (!buf) return false;
    size_t len = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uint8_t *p = NULL;
        size_t psz = 0u;
        bool sp = false;
        if (!nc5f_tokenizer_piece(tok, ids[i], &p, &psz, &sp)) {
            free(buf);
            return false;
        }
        if (sp && skip_special) continue;
        if (len + psz + 1u > cap) {
            while (len + psz + 1u > cap) cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) {
                free(buf);
                return false;
            }
            buf = nb;
        }
        if (psz > 0u) memcpy(buf + len, p, psz);
        len += psz;
    }
    buf[len] = '\0';
    *text = buf;
    if (text_size) *text_size = len;
    return true;
}

/* ---------------- Dynamic string builder for chat/response ---------------- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sb_t;

static bool sb_append(sb_t *sb, const char *s, size_t n)
{
    if (sb->len + n + 1u > sb->cap) {
        size_t nc = sb->cap ? sb->cap * 2u : 256u;
        while (nc < sb->len + n + 1u) nc *= 2u;
        char *p = (char *)realloc(sb->data, nc);
        if (!p) return false;
        sb->data = p;
        sb->cap = nc;
    }
    if (n > 0u) memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool sb_puts(sb_t *sb, const char *s)
{
    return sb_append(sb, s, strlen(s));
}

static bool sb_append_json_str(sb_t *sb, const char *s, size_t n)
{
    char *esc = NULL;
    size_t elen = 0u;
    char dummy[64];
    if (!k3_json_escape(s ? s : "", s ? n : 0u, &esc, &elen, dummy, sizeof dummy)) {
        return false;
    }
    const bool ok = sb_append(sb, esc, elen);
    free(esc);
    return ok;
}

/* ---------------- NemoChonk Chat Template Renderer ---------------- */

static ergo_chat_role norm_role(ergo_chat_role r)
{
    if (r == ERGO_ROLE_DEVELOPER) return ERGO_ROLE_SYSTEM;
    if (r == ERGO_ROLE_FUNCTION)  return ERGO_ROLE_TOOL;
    return r;
}

/* Render OpenAI tools array matching Mistral Jinja template format:
 * [{"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}, ...]
 */
static bool format_mistral_tools(const char *tools_json,
                                 char      **out_str,
                                 char       *error,
                                 size_t      error_size)
{
    *out_str = NULL;
    k3_json_document doc;
    memset(&doc, 0, sizeof doc);
    if (!k3_json_parse(&doc, tools_json, strlen(tools_json), error, error_size) ||
        doc.root < 0 || doc.tokens[doc.root].type != K3_JSON_ARRAY) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "tools_json must be a JSON array");
    }
    const size_t n = doc.tokens[doc.root].size;
    if (n == 0u) {
        k3_json_document_free(&doc);
        return true;
    }
    sb_t sb = { NULL, 0u, 0u };
    bool ok = sb_puts(&sb, "[");
    for (size_t i = 0u; ok && i < n; ++i) {
        const int32_t item = k3_json_array_get(&doc, doc.root, i);
        if (item < 0 || doc.tokens[item].type != K3_JSON_OBJECT) {
            ok = fail(error, error_size, "tools[%zu] must be object", i);
            break;
        }
        const int32_t fn_tok = k3_json_object_get(&doc, item, "function");
        const int32_t fn = (fn_tok >= 0 && doc.tokens[fn_tok].type == K3_JSON_OBJECT) ? fn_tok : item;

        char *name = NULL;
        const int32_t nt = k3_json_object_get(&doc, fn, "name");
        if (nt < 0 || !k3_json_string_dup(&doc, nt, &name, error, error_size)) {
            ok = fail(error, error_size, "tools[%zu] missing function.name", i);
            break;
        }
        char *desc = NULL;
        const int32_t dt = k3_json_object_get(&doc, fn, "description");
        if (dt >= 0 && doc.tokens[dt].type == K3_JSON_STRING) {
            (void)k3_json_string_dup(&doc, dt, &desc, error, error_size);
        }
        const int32_t pt = k3_json_object_get(&doc, fn, "parameters");

        if (i > 0u) ok = ok && sb_puts(&sb, ", ");
        ok = ok && sb_puts(&sb, "{\"type\": \"function\", \"function\": {\"name\": ") &&
             sb_append_json_str(&sb, name, strlen(name)) &&
             sb_puts(&sb, ", \"description\": ") &&
             sb_append_json_str(&sb, desc ? desc : "", desc ? strlen(desc) : 0u) &&
             sb_puts(&sb, ", \"parameters\": ");
        if (ok) {
            if (pt >= 0 && doc.tokens[pt].type != K3_JSON_NULL) {
                const size_t st = doc.tokens[pt].start;
                const size_t en = doc.tokens[pt].end;
                ok = sb_append(&sb, doc.source + st, en - st);
            } else {
                ok = sb_puts(&sb, "{}");
            }
        }
        ok = ok && sb_puts(&sb, "}}");
        free(name);
        free(desc);
    }
    ok = ok && sb_puts(&sb, "]");
    k3_json_document_free(&doc);
    if (!ok) {
        free(sb.data);
        return false;
    }
    *out_str = sb.data;
    return true;
}

typedef struct {
    const uint16_t **ptrs;
    size_t           count;
    size_t           cap;
} embd_ovr_buf_t;

static bool embd_ovr_pad_null(embd_ovr_buf_t *ob, size_t target_count)
{
    if (!ob) return true;
    if (target_count <= ob->count) return true;
    if (target_count > ob->cap) {
        size_t nc = ob->cap ? ob->cap * 2u : 256u;
        while (nc < target_count) nc *= 2u;
        const uint16_t **np = (const uint16_t **)realloc(ob->ptrs, nc * sizeof(*np));
        if (!np) return false;
        ob->ptrs = np;
        ob->cap = nc;
    }
    memset(ob->ptrs + ob->count, 0, (target_count - ob->count) * sizeof(*ob->ptrs));
    ob->count = target_count;
    return true;
}

static bool embd_ovr_push(embd_ovr_buf_t *ob, const uint16_t *row_ptr)
{
    if (!ob) return true;
    if (ob->count == ob->cap) {
        size_t nc = ob->cap ? ob->cap * 2u : 256u;
        const uint16_t **np = (const uint16_t **)realloc(ob->ptrs, nc * sizeof(*np));
        if (!np) return false;
        ob->ptrs = np;
        ob->cap = nc;
    }
    ob->ptrs[ob->count++] = row_ptr;
    return true;
}

static bool encode_text_slice_with_sep(const nc5f_tokenizer *tok,
                                       const char           *text,
                                       size_t                len,
                                       bool                 *in_text,
                                       ergo_token_buffer    *out,
                                       embd_ovr_buf_t       *ob,
                                       char                 *error,
                                       size_t                error_size)
{
    if (!text || len == 0u) return true;
    bool ok = false;
    if (*in_text) {
        char *buf = (char *)malloc(len + 3u);
        if (!buf) return fail(error, error_size, "OOM concatenating content");
        buf[0] = '\n';
        buf[1] = '\n';
        memcpy(buf + 2u, text, len);
        buf[len + 2u] = '\0';
        ok = nc5f_tokenizer_encode(tok, buf, len + 2u, out, error, error_size);
        free(buf);
    } else {
        ok = nc5f_tokenizer_encode(tok, text, len, out, error, error_size);
    }
    if (ok) {
        *in_text = true;
        ok = embd_ovr_pad_null(ob, out->count);
    }
    return ok;
}

static bool encode_content_with_sep(const nc5f_tokenizer    *tok,
                                    const char              *content,
                                    bool                    *in_text,
                                    const nc5f_chat_options *options,
                                    ergo_token_buffer       *out,
                                    embd_ovr_buf_t          *ob,
                                    char                    *error,
                                    size_t                   error_size)
{
    if (!content || !content[0]) return true;
    if (!embd_ovr_pad_null(ob, out->count)) return fail(error, error_size, "OOM padding overrides");
    if (!options || !options->image_marker_prefix || !options->image_marker_prefix[0] ||
        options->image_count == 0u || !options->image_token_counts) {
        return encode_text_slice_with_sep(tok, content, strlen(content), in_text, out, ob, error, error_size);
    }

    const char *pfx = options->image_marker_prefix;
    const size_t pfx_len = strlen(pfx);
    const char *p = content;
    while (*p) {
        const char *hit = strstr(p, pfx);
        if (!hit) {
            return encode_text_slice_with_sep(tok, p, strlen(p), in_text, out, ob, error, error_size);
        }
        if (hit > p) {
            if (!encode_text_slice_with_sep(tok, p, (size_t)(hit - p), in_text, out, ob, error, error_size)) {
                return false;
            }
        }
        const char *num = hit + pfx_len;
        char *endp = NULL;
        unsigned long idx = strtoul(num, &endp, 10);
        if (endp == num || (*endp != 0x1e && *endp != '@') || idx >= options->image_count) {
            return fail(error, error_size, "malformed internal image marker");
        }
        const uint32_t n_vis = options->image_token_counts[idx];
        const uint16_t *base = options->image_embds ? options->image_embds[idx] : NULL;
        if (options->out_image_start_positions) {
            options->out_image_start_positions[idx] = (uint32_t)out->count;
        }
        for (uint32_t j = 0u; j < n_vis; ++j) {
            if (!ergo_token_buffer_push(out, NC5F_TOKEN_IMG) ||
                !embd_ovr_push(ob, base ? (base + (size_t)j * (size_t)NC5F_HIDDEN_SIZE) : NULL)) {
                return fail(error, error_size, "OOM pushing vision tokens");
            }
        }
        if (!ergo_token_buffer_push(out, NC5F_TOKEN_IMG_END) || !embd_ovr_push(ob, NULL)) {
            return fail(error, error_size, "OOM pushing [IMG_END]");
        }
        *in_text = false;
        p = endp + 1;
    }
    return true;
}

bool nc5f_chat_render_mm(const nc5f_tokenizer     *tok,
                         const ergo_chat_message  *messages,
                         size_t                    message_count,
                         const nc5f_chat_options  *options,
                         ergo_token_buffer        *out,
                         const uint16_t         ***out_embd_overrides_opt,
                         char                     *error,
                         size_t                    error_size)
{
    embd_ovr_buf_t ob_store = { NULL, 0u, 0u };
    embd_ovr_buf_t *ob = out_embd_overrides_opt ? &ob_store : NULL;
    if (out_embd_overrides_opt) *out_embd_overrides_opt = NULL;
    if (!tok || !out) return fail(error, error_size, "invalid nc5f_chat_render args");
    if (message_count == 0u || !messages) {
        return fail(error, error_size, "messages array cannot be empty");
    }

    const char *effort = (options && options->reasoning_effort && options->reasoning_effort[0])
                             ? options->reasoning_effort
                             : "high";
    if (strcmp(effort, "low") != 0 &&
        strcmp(effort, "high") != 0 &&
        strcmp(effort, "max") != 0) {
        return fail(error, error_size, "reasoning_effort must be low, high, or max");
    }

    if (!ergo_token_buffer_push(out, NC5F_TOKEN_BOS)) {
        return fail(error, error_size, "OOM pushing BOS");
    }

    bool first_user = true;
    bool in_text = false;

    const ergo_chat_tool_call **pending_calls = NULL;
    size_t pending_call_count = 0u, pending_call_cap = 0u;
    const ergo_chat_message **pending_results = NULL;
    size_t pending_res_count = 0u, pending_res_cap = 0u;

    bool ok = true;
    for (size_t i = 0u; ok && i < message_count; ++i) {
        const ergo_chat_message *m = &messages[i];
        const ergo_chat_role role = norm_role(m->role);
        const bool first = (i == 0u || norm_role(messages[i - 1u].role) != role);
        const bool last  = (i + 1u == message_count || norm_role(messages[i + 1u].role) != role);

        if (first || role == ERGO_ROLE_SYSTEM) {
            in_text = false;
        }

        if (role == ERGO_ROLE_SYSTEM) {
            ok = ergo_token_buffer_push(out, NC5F_TOKEN_SYS) &&
                 encode_content_with_sep(tok, m->content, &in_text, options, out, ob, error, error_size) &&
                 ergo_token_buffer_push(out, NC5F_TOKEN_SYS_END);
        } else if (role == ERGO_ROLE_USER) {
            if (first_user) {
                first_user = false;
                if (options && options->tools_json && options->tools_json[0]) {
                    char *tstr = NULL;
                    if (!format_mistral_tools(options->tools_json, &tstr, error, error_size)) {
                        ok = false;
                        break;
                    }
                    if (tstr) {
                        ok = ergo_token_buffer_push(out, NC5F_TOKEN_TOOLS) &&
                             nc5f_tokenizer_encode(tok, tstr, strlen(tstr), out, error, error_size) &&
                             ergo_token_buffer_push(out, NC5F_TOKEN_TOOLS_END);
                        free(tstr);
                        if (!ok) break;
                    }
                }
                sb_t ms = { NULL, 0u, 0u };
                if (options && options->json_schema && options->json_schema[0]) {
                    ok = sb_puts(&ms, "{\"json_schema\": ") &&
                         sb_puts(&ms, options->json_schema) &&
                         sb_puts(&ms, ", \"reasoning_effort\": \"") &&
                         sb_puts(&ms, effort) &&
                         sb_puts(&ms, "\"}");
                } else {
                    ok = sb_puts(&ms, "{\"reasoning_effort\": \"") &&
                         sb_puts(&ms, effort) &&
                         sb_puts(&ms, "\"}");
                }
                if (ok) {
                    ok = ergo_token_buffer_push(out, NC5F_TOKEN_SETTINGS) &&
                         nc5f_tokenizer_encode(tok, ms.data, ms.len, out, error, error_size) &&
                         ergo_token_buffer_push(out, NC5F_TOKEN_SETTINGS_END);
                }
                free(ms.data);
                if (!ok) break;
            }
            if (first) {
                ok = ergo_token_buffer_push(out, NC5F_TOKEN_INST);
            }
            if (ok) {
                ok = encode_content_with_sep(tok, m->content, &in_text, options, out, ob, error, error_size);
            }
            if (ok && last) {
                ok = ergo_token_buffer_push(out, NC5F_TOKEN_INST_END);
            }
        } else if (role == ERGO_ROLE_ASSISTANT) {
            if (m->reasoning && m->reasoning[0]) {
                ok = ergo_token_buffer_push(out, NC5F_TOKEN_THINK) &&
                     nc5f_tokenizer_encode(tok, m->reasoning, strlen(m->reasoning),
                                           out, error, error_size) &&
                     ergo_token_buffer_push(out, NC5F_TOKEN_THINK_END);
                in_text = false;
                if (!ok) break;
            }
            ok = encode_content_with_sep(tok, m->content, &in_text, options, out, ob, error, error_size);
            if (!ok) break;

            if (first) pending_call_count = 0u;
            for (size_t j = 0u; j < m->tool_call_count; ++j) {
                if (pending_call_count == pending_call_cap) {
                    size_t nc = pending_call_cap ? pending_call_cap * 2u : 8u;
                    const ergo_chat_tool_call **np = (const ergo_chat_tool_call **)realloc(
                        pending_calls, nc * sizeof(*np));
                    if (!np) { ok = fail(error, error_size, "OOM"); break; }
                    pending_calls = np;
                    pending_call_cap = nc;
                }
                pending_calls[pending_call_count++] = &m->tool_calls[j];
            }
            if (ok && last) {
                for (size_t j = 0u; ok && j < pending_call_count; ++j) {
                    const ergo_chat_tool_call *tc = pending_calls[j];
                    const char *name = tc->name ? tc->name : "";
                    const char *args = (tc->arguments && tc->arguments[0]) ? tc->arguments : "{}";
                    ok = ergo_token_buffer_push(out, NC5F_TOKEN_TOOL_CALLS) &&
                         nc5f_tokenizer_encode(tok, name, strlen(name), out, error, error_size) &&
                         ergo_token_buffer_push(out, NC5F_TOKEN_ARGS) &&
                         nc5f_tokenizer_encode(tok, args, strlen(args), out, error, error_size);
                }
                if (ok) ok = ergo_token_buffer_push(out, NC5F_TOKEN_EOS);
            }
        } else if (role == ERGO_ROLE_TOOL) {
            if (pending_res_count == pending_res_cap) {
                size_t nc = pending_res_cap ? pending_res_cap * 2u : 8u;
                const ergo_chat_message **np = (const ergo_chat_message **)realloc(
                    pending_results, nc * sizeof(*np));
                if (!np) { ok = fail(error, error_size, "OOM"); break; }
                pending_results = np;
                pending_res_cap = nc;
            }
            pending_results[pending_res_count++] = m;

            if (last) {
                bool *emitted = (bool *)calloc(pending_res_count, sizeof(bool));
                if (!emitted) { ok = fail(error, error_size, "OOM"); break; }

                for (size_t c = 0u; ok && c < pending_call_count; ++c) {
                    const char *cid = pending_calls[c]->id;
                    if (!cid || !cid[0]) continue;
                    for (size_t r = 0u; ok && r < pending_res_count; ++r) {
                        if (emitted[r]) continue;
                        const char *rtid = pending_results[r]->tool_call_id;
                        if (rtid && strcmp(rtid, cid) == 0) {
                            emitted[r] = true;
                            bool rtxt = false;
                            ok = ergo_token_buffer_push(out, NC5F_TOKEN_TOOL_RES) &&
                                 encode_content_with_sep(tok, pending_results[r]->content,
                                                         &rtxt, options, out, ob, error, error_size) &&
                                 ergo_token_buffer_push(out, NC5F_TOKEN_TOOL_RES_END);
                        }
                    }
                }
                for (size_t r = 0u; ok && r < pending_res_count; ++r) {
                    if (emitted[r]) continue;
                    bool rtxt = false;
                    ok = ergo_token_buffer_push(out, NC5F_TOKEN_TOOL_RES) &&
                         encode_content_with_sep(tok, pending_results[r]->content,
                                                 &rtxt, options, out, ob, error, error_size) &&
                         ergo_token_buffer_push(out, NC5F_TOKEN_TOOL_RES_END);
                }
                free(emitted);
                pending_res_count = 0u;
                pending_call_count = 0u;
            }
        }
    }

    free(pending_calls);
    free(pending_results);
    if (ok && ob) {
        if (!embd_ovr_pad_null(ob, out->count)) {
            free(ob->ptrs);
            return fail(error, error_size, "OOM finalizing override array");
        }
        *out_embd_overrides_opt = ob->ptrs;
    } else if (ob) {
        free(ob->ptrs);
    }
    return ok;
}

bool nc5f_chat_render(const nc5f_tokenizer    *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const nc5f_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size)
{
    return nc5f_chat_render_mm(tok, messages, message_count, options, out, NULL, error, error_size);
}

/* ---------------- NemoChonk Response Parser ---------------- */

static bool flush_tool_call(ergo_parsed_response *out,
                            const sb_t           *tc_name,
                            const sb_t           *tc_args,
                            char                 *error,
                            size_t                error_size)
{
    if (!tc_name->data || tc_name->len == 0u) return true;

    sb_t obj = { NULL, 0u, 0u };
    bool ok = sb_puts(&obj, "{\"name\":") &&
              sb_append_json_str(&obj, tc_name->data, tc_name->len) &&
              sb_puts(&obj, ",\"arguments\":");
    if (ok) {
        const char *a = (tc_args->data && tc_args->len > 0u) ? tc_args->data : "{}";
        const size_t alen = (tc_args->data && tc_args->len > 0u) ? tc_args->len : 2u;
        k3_json_document doc;
        memset(&doc, 0, sizeof doc);
        char dummy[64];
        if (k3_json_parse(&doc, a, alen, dummy, sizeof dummy) && doc.root >= 0 &&
            (doc.tokens[doc.root].type == K3_JSON_OBJECT ||
             doc.tokens[doc.root].type == K3_JSON_ARRAY)) {
            ok = sb_append(&obj, a, alen);
        } else {
            ok = sb_append_json_str(&obj, a, alen);
        }
        k3_json_document_free(&doc);
    }
    ok = ok && sb_puts(&obj, "}");
    if (!ok) {
        free(obj.data);
        return fail(error, error_size, "OOM building tool_call JSON");
    }

    char **arr = (char **)realloc(out->tool_call_jsons,
                                  (out->tool_call_count + 1u) * sizeof(char *));
    if (!arr) {
        free(obj.data);
        return fail(error, error_size, "OOM growing tool_call_jsons");
    }
    out->tool_call_jsons = arr;
    out->tool_call_jsons[out->tool_call_count++] = obj.data;
    return true;
}

bool nc5f_response_parse(const nc5f_tokenizer *tok,
                         const uint32_t       *ids,
                         size_t                count,
                         ergo_parsed_response *out,
                         char                 *error,
                         size_t                error_size)
{
    if (!tok || !out) return fail(error, error_size, "invalid nc5f_response_parse args");
    memset(out, 0, sizeof *out);

    sb_t reasoning = { NULL, 0u, 0u };
    sb_t content   = { NULL, 0u, 0u };
    sb_t tc_name   = { NULL, 0u, 0u };
    sb_t tc_args   = { NULL, 0u, 0u };

    enum { ST_CONTENT = 0, ST_THINK, ST_TOOL_NAME, ST_TOOL_CALL_ID, ST_TOOL_ARGS } state = ST_CONTENT;
    bool ok = true;

    for (size_t i = 0u; ok && i < count; ++i) {
        const uint32_t id = ids[i];
        if (id == NC5F_TOKEN_EOS) {
            out->stopped_on_eos = true;
            break;
        }
        if (id == NC5F_TOKEN_THINK) {
            if (state == ST_TOOL_NAME || state == ST_TOOL_CALL_ID || state == ST_TOOL_ARGS) {
                ok = flush_tool_call(out, &tc_name, &tc_args, error, error_size);
                tc_name.len = 0u; tc_args.len = 0u;
            }
            state = ST_THINK;
            continue;
        }
        if (id == NC5F_TOKEN_THINK_END) {
            state = ST_CONTENT;
            continue;
        }
        if (id == NC5F_TOKEN_TOOL_CALLS) {
            if (state == ST_TOOL_NAME || state == ST_TOOL_CALL_ID || state == ST_TOOL_ARGS) {
                ok = flush_tool_call(out, &tc_name, &tc_args, error, error_size);
            }
            tc_name.len = 0u;
            tc_args.len = 0u;
            if (tc_name.data) tc_name.data[0] = '\0';
            if (tc_args.data) tc_args.data[0] = '\0';
            state = ST_TOOL_NAME;
            continue;
        }
        if (id == NC5F_TOKEN_CALL_ID && state == ST_TOOL_NAME) {
            state = ST_TOOL_CALL_ID;
            continue;
        }
        if (id == NC5F_TOKEN_ARGS && (state == ST_TOOL_NAME || state == ST_TOOL_CALL_ID)) {
            state = ST_TOOL_ARGS;
            continue;
        }

        const uint8_t *p = NULL;
        size_t psz = 0u;
        bool is_sp = false;
        if (!nc5f_tokenizer_piece(tok, id, &p, &psz, &is_sp)) {
            ok = fail(error, error_size, "invalid token ID %u in response", id);
            break;
        }
        if (is_sp || psz == 0u) continue;

        if (state == ST_THINK) {
            ok = sb_append(&reasoning, (const char *)p, psz);
        } else if (state == ST_TOOL_NAME) {
            ok = sb_append(&tc_name, (const char *)p, psz);
        } else if (state == ST_TOOL_ARGS) {
            ok = sb_append(&tc_args, (const char *)p, psz);
        } else if (state == ST_CONTENT) {
            ok = sb_append(&content, (const char *)p, psz);
        }
    }

    if (ok && (state == ST_TOOL_NAME || state == ST_TOOL_CALL_ID || state == ST_TOOL_ARGS)) {
        ok = flush_tool_call(out, &tc_name, &tc_args, error, error_size);
    }

    free(tc_name.data);
    free(tc_args.data);

    if (!ok) {
        free(reasoning.data);
        free(content.data);
        ergo_parsed_response_free(out);
        return false;
    }

    out->reasoning = reasoning.data;
    out->reasoning_size = reasoning.len;
    out->content = content.data;
    out->content_size = content.len;
    return true;
}

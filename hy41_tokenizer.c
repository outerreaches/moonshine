#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "hy41_tokenizer.h"

#include "hy41_architecture.h"
#include "k3_json.h"

#include <unicode/uregex.h>
#include <unicode/utext.h>
#include <unicode/utypes.h>

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HY41_VOCAB_HASH_CAP = 1u << 18, /* 262,144 slots for 120,000 normal tokens (~46% load) */
    HY41_MERGE_HASH_CAP = 1u << 19, /* 524,288 slots for 119,744 BPE merges (~23% load) */
    HY41_PRE_PASSES     = 3u
};

/* Exact Hy4.1-flash 3-pass Isolated ICU pre-tokenizer regexes from tokenizer.json. */
static const char *kHy41PrePatterns[HY41_PRE_PASSES] = {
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
    bool     is_added;
    bool     is_special;
} hy41_vocab_piece;

typedef struct {
    uint64_t hash;
    uint32_t token_id;
    bool     used;
} hy41_vocab_entry;

typedef struct {
    uint64_t key; /* ((uint64_t)left_id << 32) | right_id */
    uint32_t rank;
    uint32_t merged_id;
    bool     used;
} hy41_merge_entry;

struct hy41_tokenizer {
    uint32_t            vocab_size;
    uint8_t            *piece_data;
    size_t              piece_data_size;
    size_t              piece_data_cap;
    hy41_vocab_piece   *pieces;
    hy41_vocab_entry   *vocab_hash;
    hy41_merge_entry   *merge_hash;
    uint32_t            byte_ids[256];
    URegularExpression *pre_re[HY41_PRE_PASSES];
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

static int16_t g_hy41_gpt2_u2b[512];
static bool    g_hy41_gpt2_ready = false;

static void init_gpt2_u2b(void)
{
    if (g_hy41_gpt2_ready) return;
    for (int i = 0; i < 512; ++i) g_hy41_gpt2_u2b[i] = -1;
    bool used[256];
    memset(used, 0, sizeof used);
    for (int b = 33; b <= 126; ++b)  { g_hy41_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 161; b <= 172; ++b) { g_hy41_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 174; b <= 255; ++b) { g_hy41_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (!used[b]) g_hy41_gpt2_u2b[next_cp++] = (int16_t)b;
    }
    g_hy41_gpt2_ready = true;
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
        if (cp >= 512u || g_hy41_gpt2_u2b[cp] < 0) return false;
        if (o >= dst_cap) return false;
        dst[o++] = (uint8_t)g_hy41_gpt2_u2b[cp];
    }
    *out_len = o;
    return true;
}

/* ---------------- Piece Storage & Hash Tables ---------------- */

static bool append_piece(hy41_tokenizer *tok, const uint8_t *data, size_t len, uint32_t *out_off)
{
    if (tok->piece_data_size + len > tok->piece_data_cap) {
        size_t ncap = tok->piece_data_cap ? tok->piece_data_cap * 2u : (1u << 20);
        while (ncap < tok->piece_data_size + len) ncap *= 2u;
        uint8_t *nb = (uint8_t *)realloc(tok->piece_data, ncap);
        if (!nb) return false;
        tok->piece_data = nb;
        tok->piece_data_cap = ncap;
    }
    *out_off = (uint32_t)tok->piece_data_size;
    if (len > 0u) {
        memcpy(tok->piece_data + tok->piece_data_size, data, len);
        tok->piece_data_size += len;
    }
    return true;
}

static bool vocab_insert(hy41_tokenizer *tok, uint32_t id)
{
    const hy41_vocab_piece *p = &tok->pieces[id];
    const uint8_t *bytes = tok->piece_data + p->offset;
    const uint64_t h = fnv1a_bytes(bytes, p->size);
    const size_t mask = HY41_VOCAB_HASH_CAP - 1u;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0u; step < HY41_VOCAB_HASH_CAP; ++step) {
        hy41_vocab_entry *e = &tok->vocab_hash[idx];
        if (!e->used) {
            e->used = true;
            e->hash = h;
            e->token_id = id;
            return true;
        }
        const hy41_vocab_piece *ep = &tok->pieces[e->token_id];
        if (e->hash == h && ep->size == p->size &&
            (p->size == 0u || memcmp(tok->piece_data + ep->offset, bytes, p->size) == 0)) {
            return true; /* keep first ID */
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool vocab_lookup(const hy41_tokenizer *tok,
                         const uint8_t        *bytes,
                         size_t                len,
                         uint32_t             *out_id)
{
    const uint64_t h = fnv1a_bytes(bytes, len);
    const size_t mask = HY41_VOCAB_HASH_CAP - 1u;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0u; step < HY41_VOCAB_HASH_CAP; ++step) {
        const hy41_vocab_entry *e = &tok->vocab_hash[idx];
        if (!e->used) return false;
        if (e->hash == h) {
            const hy41_vocab_piece *ep = &tok->pieces[e->token_id];
            if (ep->size == len &&
                (len == 0u || memcmp(tok->piece_data + ep->offset, bytes, len) == 0)) {
                *out_id = e->token_id;
                return true;
            }
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool merge_insert(hy41_tokenizer *tok,
                         uint32_t        left_id,
                         uint32_t        right_id,
                         uint32_t        rank,
                         uint32_t        merged_id)
{
    const uint64_t key = ((uint64_t)left_id << 32u) | (uint64_t)right_id;
    const size_t mask = HY41_MERGE_HASH_CAP - 1u;
    size_t idx = (size_t)mix64(key) & mask;
    for (size_t step = 0u; step < HY41_MERGE_HASH_CAP; ++step) {
        hy41_merge_entry *e = &tok->merge_hash[idx];
        if (!e->used) {
            e->used = true;
            e->key = key;
            e->rank = rank;
            e->merged_id = merged_id;
            return true;
        }
        if (e->key == key) return true;
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool merge_lookup(const hy41_tokenizer *tok,
                         uint32_t              left_id,
                         uint32_t              right_id,
                         uint32_t             *out_rank,
                         uint32_t             *out_merged)
{
    const uint64_t key = ((uint64_t)left_id << 32u) | (uint64_t)right_id;
    const size_t mask = HY41_MERGE_HASH_CAP - 1u;
    size_t idx = (size_t)mix64(key) & mask;
    for (size_t step = 0u; step < HY41_MERGE_HASH_CAP; ++step) {
        const hy41_merge_entry *e = &tok->merge_hash[idx];
        if (!e->used) return false;
        if (e->key == key) {
            *out_rank = e->rank;
            *out_merged = e->merged_id;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool compile_pretokenizers(hy41_tokenizer *tok, char *error, size_t error_size)
{
    for (uint32_t p = 0u; p < HY41_PRE_PASSES; ++p) {
        UErrorCode uerr = U_ZERO_ERROR;
        UParseError pe;
        memset(&pe, 0, sizeof pe);
        UText pat = UTEXT_INITIALIZER;
        utext_openUTF8(&pat, kHy41PrePatterns[p], -1, &uerr);
        if (U_FAILURE(uerr)) {
            return fail(error, error_size, "utext_openUTF8(pat[%u]) failed: %s", p, u_errorName(uerr));
        }
        tok->pre_re[p] = uregex_openUText(&pat, 0u, &pe, &uerr);
        utext_close(&pat);
        if (U_FAILURE(uerr) || !tok->pre_re[p]) {
            return fail(error, error_size, "uregex_openUText(pat[%u]) failed: %s", p, u_errorName(uerr));
        }
    }
    return true;
}

/* ---------------- Tokenizer Construction ---------------- */

bool hy41_tokenizer_create_json(hy41_tokenizer **out,
                                const char      *json,
                                size_t           json_size,
                                bool             strict_hy41,
                                char            *error,
                                size_t           error_size)
{
    if (!out || !json || json_size == 0u) return fail(error, error_size, "invalid args");
    *out = NULL;
    init_gpt2_u2b();

    k3_json_document doc;
    if (!k3_json_parse(&doc, json, json_size, error, error_size)) {
        return false;
    }

    const int32_t model_obj = k3_json_object_get(&doc, doc.root, "model");
    const int32_t vocab_obj = model_obj >= 0 ? k3_json_object_get(&doc, model_obj, "vocab") : -1;
    const int32_t merges_arr = model_obj >= 0 ? k3_json_object_get(&doc, model_obj, "merges") : -1;
    const int32_t added_arr = k3_json_object_get(&doc, doc.root, "added_tokens");

    if (vocab_obj < 0 || doc.tokens[vocab_obj].type != K3_JSON_OBJECT ||
        merges_arr < 0 || doc.tokens[merges_arr].type != K3_JSON_ARRAY) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "tokenizer.json missing model.vocab or model.merges");
    }

    /* Determine max token ID across model.vocab and added_tokens. */
    uint32_t max_id = 0u;
    bool has_any = false;
    for (int32_t k = doc.tokens[vocab_obj].first_child; k >= 0; ) {
        const int32_t v = doc.tokens[k].next_sibling;
        uint32_t id = 0u;
        if (v < 0 || !k3_json_u32(&doc, v, &id)) {
            k3_json_document_free(&doc);
            return fail(error, error_size, "invalid vocab id in tokenizer.json");
        }
        if (!has_any || id > max_id) { max_id = id; has_any = true; }
        k = doc.tokens[v].next_sibling;
    }
    if (added_arr >= 0 && doc.tokens[added_arr].type == K3_JSON_ARRAY) {
        for (int32_t it = doc.tokens[added_arr].first_child; it >= 0; it = doc.tokens[it].next_sibling) {
            const int32_t id_tok = k3_json_object_get(&doc, it, "id");
            uint32_t id = 0u;
            if (id_tok >= 0 && k3_json_u32(&doc, id_tok, &id)) {
                if (!has_any || id > max_id) { max_id = id; has_any = true; }
            }
        }
    }
    if (!has_any) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "empty vocab in tokenizer.json");
    }
    const uint32_t vocab_size = max_id + 1u;
    if (strict_hy41 && vocab_size != HY41_TOKEN_VOCAB_SIZE) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "tokenizer vocab_size=%u, expected %u", vocab_size, HY41_TOKEN_VOCAB_SIZE);
    }

    hy41_tokenizer *tok = (hy41_tokenizer *)calloc(1u, sizeof *tok);
    if (!tok) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "OOM allocating hy41_tokenizer");
    }
    tok->vocab_size = vocab_size;
    tok->pieces = (hy41_vocab_piece *)calloc(vocab_size, sizeof *tok->pieces);
    tok->vocab_hash = (hy41_vocab_entry *)calloc(HY41_VOCAB_HASH_CAP, sizeof *tok->vocab_hash);
    tok->merge_hash = (hy41_merge_entry *)calloc(HY41_MERGE_HASH_CAP, sizeof *tok->merge_hash);
    if (!tok->pieces || !tok->vocab_hash || !tok->merge_hash) {
        hy41_tokenizer_destroy(tok);
        k3_json_document_free(&doc);
        return fail(error, error_size, "OOM allocating tokenizer tables");
    }

    /* Populate base BPE vocabulary (GPT-2 byte-level decoded -> raw UTF-8 bytes). */
    uint8_t dec_buf[4096];
    for (int32_t k = doc.tokens[vocab_obj].first_child; k >= 0; ) {
        const int32_t v = doc.tokens[k].next_sibling;
        uint32_t id = 0u;
        if (v < 0 || !k3_json_u32(&doc, v, &id) || id >= vocab_size) {
            hy41_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "invalid vocab entry id");
        }
        const int32_t next_k = doc.tokens[v].next_sibling;
        char *piece_str = NULL;
        if (!k3_json_string_dup(&doc, k, &piece_str, error, error_size)) {
            hy41_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return false;
        }
        size_t dlen = 0u;
        const size_t slen = strlen(piece_str);
        if (!decode_gpt2_utf8_to_bytes((const uint8_t *)piece_str, slen, dec_buf, sizeof dec_buf, &dlen)) {
            free(piece_str);
            hy41_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "failed GPT-2 byte decode for token %u", id);
        }
        free(piece_str);

        uint32_t off = 0u;
        if (!append_piece(tok, dec_buf, dlen, &off)) {
            hy41_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "OOM appending vocab piece %u", id);
        }
        tok->pieces[id].offset = off;
        tok->pieces[id].size = (uint32_t)dlen;
        tok->pieces[id].is_added = false;
        tok->pieces[id].is_special = false;
        if (!vocab_insert(tok, id)) {
            hy41_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "vocab hash full at %u", id);
        }
        k = next_k;
    }

    /* Populate added_tokens verbatim (NOT inserted into BPE vocab_hash). */
    if (added_arr >= 0 && doc.tokens[added_arr].type == K3_JSON_ARRAY) {
        for (int32_t it = doc.tokens[added_arr].first_child; it >= 0; it = doc.tokens[it].next_sibling) {
            const int32_t id_tok = k3_json_object_get(&doc, it, "id");
            const int32_t ct_tok = k3_json_object_get(&doc, it, "content");
            const int32_t sp_tok = k3_json_object_get(&doc, it, "special");
            uint32_t id = 0u;
            bool is_sp = true;
            if (id_tok < 0 || ct_tok < 0 || !k3_json_u32(&doc, id_tok, &id) || id >= vocab_size) continue;
            if (sp_tok >= 0) (void)k3_json_bool(&doc, sp_tok, &is_sp);
            char *ct = NULL;
            if (!k3_json_string_dup(&doc, ct_tok, &ct, error, error_size)) {
                hy41_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return false;
            }
            const size_t clen = strlen(ct);
            uint32_t off = 0u;
            if (!append_piece(tok, (const uint8_t *)ct, clen, &off)) {
                free(ct);
                hy41_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return fail(error, error_size, "OOM appending added token %u", id);
            }
            free(ct);
            tok->pieces[id].offset = off;
            tok->pieces[id].size = (uint32_t)clen;
            tok->pieces[id].is_added = true;
            tok->pieces[id].is_special = is_sp;
        }
    }

    /* Verify all 256 single-byte tokens exist in base BPE vocabulary. */
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint8_t bv = (uint8_t)b;
        if (!vocab_lookup(tok, &bv, 1u, &tok->byte_ids[b])) {
            hy41_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "single byte 0x%02x missing from vocab", b);
        }
    }

    /* Parse rank-ordered BPE merges (supports both ["a", "b"] arrays and "a b" strings). */
    uint8_t dec_a[4096], dec_b[4096], dec_ab[8192];
    uint32_t rank = 0u;
    for (int32_t m = doc.tokens[merges_arr].first_child; m >= 0; m = doc.tokens[m].next_sibling, ++rank) {
        char *sa = NULL;
        char *sb = NULL;
        if (doc.tokens[m].type == K3_JSON_ARRAY) {
            const int32_t t0 = k3_json_array_get(&doc, m, 0u);
            const int32_t t1 = k3_json_array_get(&doc, m, 1u);
            if (t0 < 0 || t1 < 0) continue;
            if (!k3_json_string_dup(&doc, t0, &sa, error, error_size) ||
                !k3_json_string_dup(&doc, t1, &sb, error, error_size)) {
                free(sa);
                free(sb);
                hy41_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return false;
            }
        } else if (doc.tokens[m].type == K3_JSON_STRING) {
            char *pair = NULL;
            if (!k3_json_string_dup(&doc, m, &pair, error, error_size)) {
                hy41_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return false;
            }
            char *sp = strchr(pair, ' ');
            if (!sp || sp == pair || sp[1] == '\0') { free(pair); continue; }
            *sp = '\0';
            sa = strdup(pair);
            sb = strdup(sp + 1);
            free(pair);
            if (!sa || !sb) {
                free(sa); free(sb);
                hy41_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return fail(error, error_size, "OOM duplicating merge pair");
            }
        } else {
            continue;
        }

        size_t da = 0u, db = 0u;
        const bool ok_dec =
            decode_gpt2_utf8_to_bytes((const uint8_t *)sa, strlen(sa), dec_a, sizeof dec_a, &da) &&
            decode_gpt2_utf8_to_bytes((const uint8_t *)sb, strlen(sb), dec_b, sizeof dec_b, &db) &&
            (da + db <= sizeof dec_ab);
        free(sa);
        free(sb);
        if (!ok_dec) continue;

        uint32_t ida = 0u, idb = 0u, idab = 0u;
        memcpy(dec_ab, dec_a, da);
        memcpy(dec_ab + da, dec_b, db);
        if (vocab_lookup(tok, dec_a, da, &ida) &&
            vocab_lookup(tok, dec_b, db, &idb) &&
            vocab_lookup(tok, dec_ab, da + db, &idab)) {
            if (!merge_insert(tok, ida, idb, rank, idab)) {
                hy41_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return fail(error, error_size, "merge hash full at %u", rank);
            }
        }
    }

    k3_json_document_free(&doc);

    if (!compile_pretokenizers(tok, error, error_size)) {
        hy41_tokenizer_destroy(tok);
        return false;
    }

    *out = tok;
    return true;
}

bool hy41_tokenizer_create_file(hy41_tokenizer **out,
                                const char      *tokenizer_json_path,
                                char            *error,
                                size_t           error_size)
{
    if (!out || !tokenizer_json_path) return fail(error, error_size, "invalid args");
    FILE *fp = fopen(tokenizer_json_path, "rb");
    if (!fp) {
        return fail(error, error_size, "fopen(%s): %s", tokenizer_json_path, strerror(errno));
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return fail(error, error_size, "fseek(%s) failed", tokenizer_json_path);
    }
    long sz = ftell(fp);
    if (sz <= 0 || sz > (128L * 1024L * 1024L)) {
        fclose(fp);
        return fail(error, error_size, "invalid tokenizer.json size %ld", sz);
    }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(fp);
        return fail(error, error_size, "OOM reading %s", tokenizer_json_path);
    }
    const size_t nread = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (nread != (size_t)sz) {
        free(buf);
        return fail(error, error_size, "short read on %s", tokenizer_json_path);
    }
    buf[sz] = '\0';
    bool ok = hy41_tokenizer_create_json(out, buf, (size_t)sz, true, error, error_size);
    free(buf);
    return ok;
}

bool hy41_tokenizer_create_test(hy41_tokenizer **out, char *error, size_t error_size)
{
    if (!out) return fail(error, error_size, "invalid args");
    *out = NULL;
    init_gpt2_u2b();

    hy41_tokenizer *tok = (hy41_tokenizer *)calloc(1u, sizeof *tok);
    if (!tok) return fail(error, error_size, "OOM");
    tok->vocab_size = HY41_TOKEN_VOCAB_SIZE;
    tok->pieces = (hy41_vocab_piece *)calloc(tok->vocab_size, sizeof *tok->pieces);
    tok->vocab_hash = (hy41_vocab_entry *)calloc(HY41_VOCAB_HASH_CAP, sizeof *tok->vocab_hash);
    tok->merge_hash = (hy41_merge_entry *)calloc(HY41_MERGE_HASH_CAP, sizeof *tok->merge_hash);
    if (!tok->pieces || !tok->vocab_hash || !tok->merge_hash) {
        hy41_tokenizer_destroy(tok);
        return fail(error, error_size, "OOM");
    }

    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t id = 10u + b;
        const uint8_t bv = (uint8_t)b;
        uint32_t off = 0u;
        if (!append_piece(tok, &bv, 1u, &off)) {
            hy41_tokenizer_destroy(tok);
            return fail(error, error_size, "OOM");
        }
        tok->pieces[id].offset = off;
        tok->pieces[id].size = 1u;
        (void)vocab_insert(tok, id);
        tok->byte_ids[b] = id;
    }

    /* Synthetic BPE merges ("th" -> 300, "the" -> 301). */
    {
        const uint8_t s_th[2] = { 't', 'h' };
        const uint8_t s_the[3] = { 't', 'h', 'e' };
        uint32_t off = 0u;
        (void)append_piece(tok, s_th, 2u, &off);
        tok->pieces[300].offset = off; tok->pieces[300].size = 2u;
        (void)vocab_insert(tok, 300u);
        (void)append_piece(tok, s_the, 3u, &off);
        tok->pieces[301].offset = off; tok->pieces[301].size = 3u;
        (void)vocab_insert(tok, 301u);
        (void)merge_insert(tok, tok->byte_ids[(uint8_t)'t'], tok->byte_ids[(uint8_t)'h'], 0u, 300u);
        (void)merge_insert(tok, 300u, tok->byte_ids[(uint8_t)'e'], 1u, 301u);
    }

    const struct { uint32_t id; const char *s; bool sp; } specs[] = {
        { HY41_TOKEN_START,           "<｜hy_start:opensource｜>",          true },
        { HY41_TOKEN_MIDDLE,          "<｜hy_middle:opensource｜>",         true },
        { HY41_TOKEN_PAD,             "<｜hy_pad:opensource｜>",            true },
        { HY41_TOKEN_EOT,             "<｜hy_EOT｜>",                       true },
        { HY41_TOKEN_DFLY_MASK,       "<｜hy_place▁holder▁no▁120009｜>",   true },
        { HY41_TOKEN_END,             "<｜hy_end:opensource｜>",            true },
        { HY41_TOKEN_THINK_BEGIN,     "<think:opensource>",                 false },
        { HY41_TOKEN_THINK_END,       "</think:opensource>",                false },
        { HY41_TOKEN_TOOLCALL_BEGIN,  "<tool_call:opensource>",             false },
        { HY41_TOKEN_TOOLCALL_END,    "</tool_call:opensource>",            false },
        { HY41_TOKEN_TOOLCALLS_BEGIN, "<tool_calls:opensource>",            false },
        { HY41_TOKEN_TOOLCALLS_END,   "</tool_calls:opensource>",           false },
        { HY41_TOKEN_TOOLRESP_BEGIN,  "<tool_response:opensource>",         true },
        { HY41_TOKEN_TOOLRESP_END,    "</tool_response:opensource>",        true },
        { HY41_TOKEN_REASONING_MODE,  "<｜reasoning_mode:opensource｜>",    true },
        { HY41_TOKEN_ARGKEY_BEGIN,    "<arg_key:opensource>",               false },
        { HY41_TOKEN_ARGKEY_END,      "</arg_key:opensource>",              false },
        { HY41_TOKEN_ARGVAL_BEGIN,    "<arg_value:opensource>",             false },
        { HY41_TOKEN_ARGVAL_END,      "</arg_value:opensource>",            false },
        { HY41_TOKEN_IMG_START,       "<｜hy_image▁start:opensource｜>",    true },
        { HY41_TOKEN_IMG_END,         "<｜hy_image▁end:opensource｜>",      true },
        { HY41_TOKEN_IMG_PAD,         "<｜hy_image▁pad:opensource｜>",      true },
        { HY41_TOKEN_IMG_NEWLINE,     "<｜hy_image▁newline:opensource｜>",  true },
        { HY41_TOKEN_VID_START,       "<｜hy_video▁start:opensource｜>",    true },
        { HY41_TOKEN_VID_END,         "<｜hy_video▁end:opensource｜>",      true },
        { HY41_TOKEN_VID_PAD,         "<｜hy_video▁pad:opensource｜>",      true }
    };
    for (size_t i = 0u; i < sizeof(specs) / sizeof(specs[0]); ++i) {
        uint32_t off = 0u;
        const size_t len = strlen(specs[i].s);
        (void)append_piece(tok, (const uint8_t *)specs[i].s, len, &off);
        tok->pieces[specs[i].id].offset = off;
        tok->pieces[specs[i].id].size = (uint32_t)len;
        tok->pieces[specs[i].id].is_added = true;
        tok->pieces[specs[i].id].is_special = specs[i].sp;
    }

    if (!compile_pretokenizers(tok, error, error_size)) {
        hy41_tokenizer_destroy(tok);
        return false;
    }
    *out = tok;
    return true;
}

void hy41_tokenizer_destroy(hy41_tokenizer *tok)
{
    if (!tok) return;
    for (uint32_t p = 0u; p < HY41_PRE_PASSES; ++p) {
        if (tok->pre_re[p]) uregex_close(tok->pre_re[p]);
    }
    free(tok->merge_hash);
    free(tok->vocab_hash);
    free(tok->pieces);
    free(tok->piece_data);
    free(tok);
}

uint32_t hy41_tokenizer_vocab_size(const hy41_tokenizer *tok)
{
    return tok ? tok->vocab_size : 0u;
}

/* ---------------- BPE Encode & Decode ---------------- */

static bool encode_bpe_piece(const hy41_tokenizer *tok,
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
        ids = (uint32_t *)malloc(piece_size * sizeof *ids);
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
            memmove(ids + best_pos + 1u, ids + best_pos + 2u, (n - best_pos - 2u) * sizeof *ids);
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
} hy41_pre_span;

typedef struct {
    hy41_pre_span *items;
    size_t         count;
    size_t         cap;
} hy41_span_vec;

static bool span_push(hy41_span_vec *v, size_t start, size_t len, bool locked)
{
    if (len == 0u) return true;
    if (v->count == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 64u;
        hy41_pre_span *ni = (hy41_pre_span *)realloc(v->items, ncap * sizeof *ni);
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

bool hy41_tokenizer_encode(const hy41_tokenizer *tok,
                           const char           *text,
                           size_t                text_size,
                           ergo_token_buffer    *out,
                           char                 *error,
                           size_t                error_size)
{
    if (!tok || !out) return fail(error, error_size, "invalid encode args");
    if (!text || text_size == 0u) return true;

    hy41_span_vec cur = { NULL, 0u, 0u };
    hy41_span_vec nxt = { NULL, 0u, 0u };
    if (!span_push(&cur, 0u, text_size, false)) {
        return fail(error, error_size, "OOM initializing pretokenizer spans");
    }

    bool ok = true;
    for (uint32_t p = 0u; p < HY41_PRE_PASSES && ok; ++p) {
        UErrorCode uerr = U_ZERO_ERROR;
        URegularExpression *re = uregex_clone(tok->pre_re[p], &uerr);
        if (U_FAILURE(uerr) || !re) {
            ok = fail(error, error_size, "uregex_clone[%u] failed: %s", p, u_errorName(uerr));
            break;
        }
        nxt.count = 0u;
        for (size_t si = 0u; si < cur.count && ok; ++si) {
            const hy41_pre_span sp = cur.items[si];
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
        hy41_span_vec tmp = cur;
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

bool hy41_tokenizer_piece(const hy41_tokenizer *tok,
                          uint32_t              id,
                          const uint8_t       **bytes,
                          size_t               *size,
                          bool                 *is_special)
{
    if (!tok || id >= tok->vocab_size || !bytes || !size) return false;
    const hy41_vocab_piece *p = &tok->pieces[id];
    *bytes = tok->piece_data + p->offset;
    *size = p->size;
    if (is_special) *is_special = p->is_added;
    return true;
}

bool hy41_tokenizer_decode(const hy41_tokenizer *tok,
                           const uint32_t       *ids,
                           size_t                count,
                           bool                  skip_special,
                           char                **text,
                           size_t               *text_size)
{
    if (!tok || !text) return false;
    size_t total = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (ids[i] >= tok->vocab_size) continue;
        const hy41_vocab_piece *p = &tok->pieces[ids[i]];
        if (skip_special && p->is_special) continue;
        total += p->size;
    }
    char *out = (char *)malloc(total + 1u);
    if (!out) return false;
    size_t pos = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (ids[i] >= tok->vocab_size) continue;
        const hy41_vocab_piece *p = &tok->pieces[ids[i]];
        if (skip_special && p->is_special) continue;
        if (p->size > 0u) {
            memcpy(out + pos, tok->piece_data + p->offset, p->size);
            pos += p->size;
        }
    }
    out[pos] = '\0';
    *text = out;
    if (text_size) *text_size = pos;
    return true;
}

/* ---------------- Growable String Buffer & Python-compatible JSON Formatter ---------------- */

typedef struct {
    char  *data;
    size_t size;
    size_t cap;
} hy41_sbuf;

static void sbuf_free(hy41_sbuf *b)
{
    free(b->data);
    b->data = NULL;
    b->size = 0u;
    b->cap = 0u;
}

static bool sbuf_append(hy41_sbuf *b, const char *s, size_t n)
{
    if (n == 0u) return true;
    if (b->size + n + 1u > b->cap) {
        size_t ncap = b->cap ? b->cap * 2u : 256u;
        while (ncap < b->size + n + 1u) ncap *= 2u;
        char *nd = (char *)realloc(b->data, ncap);
        if (!nd) return false;
        b->data = nd;
        b->cap = ncap;
    }
    memcpy(b->data + b->size, s, n);
    b->size += n;
    b->data[b->size] = '\0';
    return true;
}

static bool sbuf_append_cstr(hy41_sbuf *b, const char *s)
{
    return sbuf_append(b, s, strlen(s));
}

/* Format a k3_json node matching Python's json.dumps(v, ensure_ascii=False):
 * preserves key order, uses ", " and ": " separators, keeps UTF-8 unescaped. */
static bool sbuf_append_py_json(hy41_sbuf              *b,
                                const k3_json_document *doc,
                                int32_t                 tok_idx,
                                bool                    strip_tool_meta,
                                char                   *error,
                                size_t                  error_size)
{
    const k3_json_token *t = &doc->tokens[tok_idx];
    switch (t->type) {
        case K3_JSON_NULL:   return sbuf_append_cstr(b, "null");
        case K3_JSON_TRUE:   return sbuf_append_cstr(b, "true");
        case K3_JSON_FALSE:  return sbuf_append_cstr(b, "false");
        case K3_JSON_NUMBER:
            return sbuf_append(b, doc->source + t->start, t->end - t->start);
        case K3_JSON_STRING: {
            char *raw = NULL;
            if (!k3_json_string_dup(doc, tok_idx, &raw, error, error_size)) return false;
            char *esc = NULL;
            size_t esc_len = 0u;
            bool ok = k3_json_escape(raw, strlen(raw), &esc, &esc_len, error, error_size);
            free(raw);
            if (!ok) return false;
            ok = sbuf_append(b, esc, esc_len);
            free(esc);
            return ok;
        }
        case K3_JSON_ARRAY: {
            if (!sbuf_append(b, "[", 1u)) return false;
            bool first = true;
            for (int32_t c = t->first_child; c >= 0; c = doc->tokens[c].next_sibling) {
                if (!first && !sbuf_append(b, ", ", 2u)) return false;
                first = false;
                if (!sbuf_append_py_json(b, doc, c, false, error, error_size)) return false;
            }
            return sbuf_append(b, "]", 1u);
        }
        case K3_JSON_OBJECT: {
            if (!sbuf_append(b, "{", 1u)) return false;
            bool first = true;
            for (int32_t k = t->first_child; k >= 0; ) {
                const int32_t v = doc->tokens[k].next_sibling;
                if (v < 0) return fail(error, error_size, "malformed JSON object");
                const int32_t next_k = doc->tokens[v].next_sibling;
                if (strip_tool_meta &&
                    (k3_json_string_equal(doc, k, "defer_loading") ||
                     k3_json_string_equal(doc, k, "strict"))) {
                    k = next_k;
                    continue;
                }
                if (!first && !sbuf_append(b, ", ", 2u)) return false;
                first = false;
                if (!sbuf_append_py_json(b, doc, k, false, error, error_size)) return false;
                if (!sbuf_append(b, ": ", 2u)) return false;
                if (!sbuf_append_py_json(b, doc, v, false, error, error_size)) return false;
                k = next_k;
            }
            return sbuf_append(b, "}", 1u);
        }
        default:
            return fail(error, error_size, "unknown JSON token type");
    }
}

/* ---------------- Chat Template Renderer (exact chat_template.jinja) ---------------- */

void hy41_chat_options_init(hy41_chat_options *opts)
{
    if (!opts) return;
    memset(opts, 0, sizeof *opts);
    opts->reasoning_effort = "high";
    opts->add_generation_prompt = true;
}

bool hy41_chat_resolve_mode(const hy41_chat_options *opts,
                            bool                    *out_thinking,
                            bool                    *out_preserved,
                            char                    *error,
                            size_t                   error_size)
{
    const char *eff = (opts && opts->reasoning_effort) ? opts->reasoning_effort : "high";
    bool thinking = true;
    if (strcmp(eff, "high") == 0) {
        thinking = true;
    } else if (strcmp(eff, "no_think") == 0) {
        thinking = false;
    } else {
        return fail(error, error_size, "reasoning_effort error: '%s' (expected 'no_think' or 'high')", eff);
    }
    const bool has_tools = (opts && opts->tools_json && opts->tools_json[0] != '\0');
    bool preserved = (opts && opts->preserved_thinking_set) ? opts->preserved_thinking : has_tools;
    if (out_thinking)  *out_thinking  = thinking;
    if (out_preserved) *out_preserved = preserved;
    return true;
}

typedef struct {
    const float **ptrs;
    size_t        count;
    size_t        cap;
} hy41_embd_vec;

static bool embd_vec_push(hy41_embd_vec *v, const float *row)
{
    if (!v) return true;
    if (v->count == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 128u;
        const float **np = (const float **)realloc(v->ptrs, ncap * sizeof *np);
        if (!np) return false;
        v->ptrs = np;
        v->cap = ncap;
    }
    v->ptrs[v->count++] = row;
    return true;
}

static bool emit_id(ergo_token_buffer *out, hy41_embd_vec *embds, uint32_t id, const float *override_row)
{
    if (!ergo_token_buffer_push(out, id)) return false;
    if (embds && !embd_vec_push(embds, override_row)) return false;
    return true;
}

static bool emit_text(const hy41_tokenizer *tok,
                      ergo_token_buffer    *out,
                      hy41_embd_vec        *embds,
                      const char           *s,
                      size_t                len,
                      char                 *error,
                      size_t                error_size)
{
    if (!s || len == 0u) return true;
    const size_t before = out->count;
    if (!hy41_tokenizer_encode(tok, s, len, out, error, error_size)) return false;
    if (embds) {
        for (size_t i = before; i < out->count; ++i) {
            if (!embd_vec_push(embds, NULL)) return fail(error, error_size, "OOM pushing embd override");
        }
    }
    return true;
}

static bool emit_cstr(const hy41_tokenizer *tok,
                      ergo_token_buffer    *out,
                      hy41_embd_vec        *embds,
                      const char           *s,
                      char                 *error,
                      size_t                error_size)
{
    return emit_text(tok, out, embds, s, s ? strlen(s) : 0u, error, error_size);
}

/* Emit text while optionally expanding private image markers `<prefix><idx>:` into
 * <｜hy_image▁start:opensource｜> + N * <｜hy_image▁pad:opensource｜> + <｜hy_image▁end:opensource｜>. */
static bool emit_content_mm(const hy41_tokenizer    *tok,
                            const hy41_chat_options *opts,
                            ergo_token_buffer       *out,
                            hy41_embd_vec           *embds,
                            const char              *content,
                            size_t                  *img_counter,
                            char                    *error,
                            size_t                   error_size)
{
    if (!content || content[0] == '\0') return true;
    const char *pfx = (opts && opts->image_marker_prefix && opts->image_count > 0u)
                          ? opts->image_marker_prefix : NULL;
    if (!pfx || pfx[0] == '\0') {
        return emit_cstr(tok, out, embds, content, error, error_size);
    }

    const size_t pfx_len = strlen(pfx);
    const char *cur = content;
    const char *end = content + strlen(content);
    while (cur < end) {
        const char *hit = strstr(cur, pfx);
        if (!hit) {
            return emit_text(tok, out, embds, cur, (size_t)(end - cur), error, error_size);
        }
        if (hit > cur && !emit_text(tok, out, embds, cur, (size_t)(hit - cur), error, error_size)) {
            return false;
        }
        const char *num = hit + pfx_len;
        char *after = NULL;
        unsigned long idx = strtoul(num, &after, 10);
        if (after == num || *after != ':' || idx >= opts->image_count) {
            if (!emit_text(tok, out, embds, hit, pfx_len, error, error_size)) return false;
            cur = hit + pfx_len;
            continue;
        }
        if (img_counter) (*img_counter)++;
        if (opts->add_vision_id && img_counter) {
            char pic_hdr[48];
            snprintf(pic_hdr, sizeof pic_hdr, "Picture %zu: ", *img_counter);
            if (!emit_cstr(tok, out, embds, pic_hdr, error, error_size)) return false;
        }
        if (!emit_id(out, embds, HY41_TOKEN_IMG_START, NULL)) return fail(error, error_size, "OOM");
        const uint32_t n_vis = opts->image_token_counts ? opts->image_token_counts[idx] : 1u;
        const float *embd_base = opts->image_embds_f32 ? opts->image_embds_f32[idx] : NULL;
        for (uint32_t j = 0u; j < n_vis; ++j) {
            const float *row = embd_base ? (embd_base + (size_t)j * HY41_HIDDEN_SIZE) : NULL;
            if (!emit_id(out, embds, HY41_TOKEN_IMG_PAD, row)) return fail(error, error_size, "OOM");
        }
        if (!emit_id(out, embds, HY41_TOKEN_IMG_END, NULL)) return fail(error, error_size, "OOM");
        cur = after + 1;
    }
    return true;
}

static bool emit_tools_prompt(const hy41_tokenizer *tok,
                              const char           *tools_json,
                              ergo_token_buffer    *out,
                              hy41_embd_vec        *embds,
                              bool                 *out_emitted,
                              char                 *error,
                              size_t                error_size)
{
    *out_emitted = false;
    if (!tools_json || tools_json[0] == '\0') return true;

    k3_json_document doc;
    if (!k3_json_parse(&doc, tools_json, strlen(tools_json), error, error_size)) {
        return false;
    }
    if (doc.tokens[doc.root].type != K3_JSON_ARRAY) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "tools_json must be a JSON array");
    }
    if (doc.tokens[doc.root].first_child < 0) {
        k3_json_document_free(&doc);
        return true; /* empty tools array => no tools prompt */
    }

    hy41_sbuf sb = { NULL, 0u, 0u };
    bool ok = sbuf_append_cstr(&sb,
        "# Tools\n\nYou may call one or more functions to assist with the user query."
        "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");

    bool first_tool = true;
    for (int32_t it = doc.tokens[doc.root].first_child; it >= 0 && ok; it = doc.tokens[it].next_sibling) {
        int32_t tnode = it;
        if (doc.tokens[it].type == K3_JSON_OBJECT) {
            const int32_t fn = k3_json_object_get(&doc, it, "function");
            if (fn >= 0) tnode = fn;
        }
        if (doc.tokens[tnode].type == K3_JSON_OBJECT) {
            const int32_t dl = k3_json_object_get(&doc, tnode, "defer_loading");
            bool defer = false;
            if (dl >= 0 && k3_json_bool(&doc, dl, &defer) && defer) continue;
        }
        if (!first_tool) ok = sbuf_append(&sb, "\n", 1u);
        first_tool = false;
        if (ok) ok = sbuf_append_py_json(&sb, &doc, tnode, true, error, error_size);
    }
    k3_json_document_free(&doc);
    if (!ok) { sbuf_free(&sb); return false; }

    ok = sbuf_append_cstr(&sb, "\n</tools>\n\nFor function call returns, you should first print ");
    if (ok) ok = emit_text(tok, out, embds, sb.data, sb.size, error, error_size);
    sbuf_free(&sb);
    if (!ok) return false;

    if (!emit_id(out, embds, HY41_TOKEN_TOOLCALLS_BEGIN, NULL) ||
        !emit_cstr(tok, out, embds, "\nFor each function call, you should return object like:\n", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_TOOLCALL_BEGIN, NULL) ||
        !emit_cstr(tok, out, embds, "{function-name}", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_ARGKEY_BEGIN, NULL) ||
        !emit_cstr(tok, out, embds, "{arg-key-1}", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_ARGKEY_END, NULL) ||
        !emit_id(out, embds, HY41_TOKEN_ARGVAL_BEGIN, NULL) ||
        !emit_cstr(tok, out, embds, "{arg-value-1}", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_ARGVAL_END, NULL) ||
        !emit_id(out, embds, HY41_TOKEN_ARGKEY_BEGIN, NULL) ||
        !emit_cstr(tok, out, embds, "{arg-key-2}", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_ARGKEY_END, NULL) ||
        !emit_id(out, embds, HY41_TOKEN_ARGVAL_BEGIN, NULL) ||
        !emit_cstr(tok, out, embds, "{arg-value-2}", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_ARGVAL_END, NULL) ||
        !emit_cstr(tok, out, embds, "...", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_TOOLCALL_END, NULL) ||
        !emit_cstr(tok, out, embds, "\nAt the end of function call returns, you should print ", error, error_size) ||
        !emit_id(out, embds, HY41_TOKEN_TOOLCALLS_END, NULL)) {
        return fail(error, error_size, "OOM emitting tools prompt");
    }

    *out_emitted = true;
    return true;
}

static bool emit_tool_call_entry(const hy41_tokenizer    *tok,
                                 const ergo_chat_tool_call *tc,
                                 ergo_token_buffer       *out,
                                 hy41_embd_vec           *embds,
                                 char                    *error,
                                 size_t                   error_size)
{
    if (!tc || !tc->name) return fail(error, error_size, "tool_call missing name");
    if (!emit_id(out, embds, HY41_TOKEN_TOOLCALL_BEGIN, NULL) ||
        !emit_cstr(tok, out, embds, tc->name, error, error_size)) {
        return false;
    }

    const char *args_json = (tc->arguments && tc->arguments[0]) ? tc->arguments : "{}";
    k3_json_document doc;
    if (!k3_json_parse(&doc, args_json, strlen(args_json), error, error_size)) {
        return false;
    }
    if (doc.tokens[doc.root].type != K3_JSON_OBJECT) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "tool_call arguments must be a JSON object");
    }

    for (int32_t k = doc.tokens[doc.root].first_child; k >= 0; ) {
        const int32_t v = doc.tokens[k].next_sibling;
        if (v < 0) { k3_json_document_free(&doc); return fail(error, error_size, "malformed tool arguments object"); }
        const int32_t next_k = doc.tokens[v].next_sibling;
        char *key_str = NULL;
        if (!k3_json_string_dup(&doc, k, &key_str, error, error_size)) {
            k3_json_document_free(&doc);
            return false;
        }
        bool ok = emit_id(out, embds, HY41_TOKEN_ARGKEY_BEGIN, NULL) &&
                  emit_cstr(tok, out, embds, key_str, error, error_size) &&
                  emit_id(out, embds, HY41_TOKEN_ARGKEY_END, NULL) &&
                  emit_id(out, embds, HY41_TOKEN_ARGVAL_BEGIN, NULL);
        free(key_str);
        if (!ok) { k3_json_document_free(&doc); return false; }

        if (doc.tokens[v].type == K3_JSON_STRING) {
            char *val_str = NULL;
            if (!k3_json_string_dup(&doc, v, &val_str, error, error_size)) {
                k3_json_document_free(&doc);
                return false;
            }
            ok = emit_cstr(tok, out, embds, val_str, error, error_size);
            free(val_str);
        } else {
            hy41_sbuf sb = { NULL, 0u, 0u };
            ok = sbuf_append_py_json(&sb, &doc, v, false, error, error_size) &&
                 emit_text(tok, out, embds, sb.data, sb.size, error, error_size);
            sbuf_free(&sb);
        }
        if (!ok || !emit_id(out, embds, HY41_TOKEN_ARGVAL_END, NULL)) {
            k3_json_document_free(&doc);
            return false;
        }
        k = next_k;
    }
    k3_json_document_free(&doc);
    return emit_id(out, embds, HY41_TOKEN_TOOLCALL_END, NULL);
}

static bool has_nonempty_tools_array(const char *tools_json)
{
    if (!tools_json || tools_json[0] == '\0') return false;
    k3_json_document doc;
    char tmp[64];
    if (!k3_json_parse(&doc, tools_json, strlen(tools_json), tmp, sizeof tmp)) return false;
    const bool ok = (doc.tokens[doc.root].type == K3_JSON_ARRAY &&
                     doc.tokens[doc.root].first_child >= 0);
    k3_json_document_free(&doc);
    return ok;
}

bool hy41_chat_render_mm(const hy41_tokenizer    *tok,
                         const ergo_chat_message *messages,
                         size_t                   message_count,
                         const hy41_chat_options *options,
                         ergo_token_buffer       *out,
                         const float           ***out_embd_overrides_opt,
                         char                    *error,
                         size_t                   error_size)
{
    if (!tok || !out) return fail(error, error_size, "invalid chat_render args");
    if (out_embd_overrides_opt) *out_embd_overrides_opt = NULL;

    hy41_chat_options def;
    hy41_chat_options_init(&def);
    const hy41_chat_options *opts = options ? options : &def;

    bool thinking = true;
    bool preserved = false;
    if (!hy41_chat_resolve_mode(opts, &thinking, &preserved, error, error_size)) return false;
    const char *effort_str = thinking ? "high" : "no_think";
    const bool has_tools = has_nonempty_tools_array(opts->tools_json);
    if (!opts->preserved_thinking_set) preserved = has_tools;

    /* Find last user index over normalized (clustered-tool) messages, and check leading system. */
    typedef struct {
        size_t start;
        size_t count; /* >1 only for merged consecutive tool cluster */
        ergo_chat_role role;
    } norm_turn;

    norm_turn *turns = (norm_turn *)calloc(message_count + 1u, sizeof *turns);
    if (!turns) return fail(error, error_size, "OOM allocating norm_turns");
    size_t n_turns = 0u;
    for (size_t i = 0u; i < message_count; ) {
        if (messages[i].role == ERGO_ROLE_TOOL) {
            size_t j = i + 1u;
            while (j < message_count && messages[j].role == ERGO_ROLE_TOOL) ++j;
            turns[n_turns].start = i;
            turns[n_turns].count = j - i;
            turns[n_turns].role  = ERGO_ROLE_TOOL;
            n_turns++;
            i = j;
        } else {
            turns[n_turns].start = i;
            turns[n_turns].count = 1u;
            turns[n_turns].role  = messages[i].role;
            n_turns++;
            i++;
        }
    }

    int64_t last_user_turn = -1;
    for (size_t ti = 0u; ti < n_turns; ++ti) {
        if (turns[ti].role == ERGO_ROLE_USER) last_user_turn = (int64_t)ti;
    }
    const bool has_leading_sys = (n_turns > 0u &&
                                  (turns[0].role == ERGO_ROLE_SYSTEM ||
                                   turns[0].role == ERGO_ROLE_DEVELOPER));

    hy41_embd_vec embds_storage = { NULL, 0u, 0u };
    hy41_embd_vec *embds = out_embd_overrides_opt ? &embds_storage : NULL;
    size_t img_counter = 0u;
    bool ok = true;

    /* Synthesize leading system block if messages[0] is not system. */
    if (!has_leading_sys) {
        bool tools_emitted = false;
        ok = emit_id(out, embds, HY41_TOKEN_START, NULL) &&
             emit_cstr(tok, out, embds, "system", error, error_size) &&
             emit_id(out, embds, HY41_TOKEN_MIDDLE, NULL);
        if (ok && has_tools) {
            ok = emit_tools_prompt(tok, opts->tools_json, out, embds, &tools_emitted, error, error_size);
        }
        if (ok) {
            ok = emit_id(out, embds, HY41_TOKEN_REASONING_MODE, NULL) &&
                 emit_cstr(tok, out, embds, "reasoning_effort:", error, error_size) &&
                 emit_cstr(tok, out, embds, effort_str, error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_END, NULL);
        }
    }

    const ergo_chat_tool_call *prev_tcs = NULL;
    size_t prev_tc_count = 0u;
    bool last_is_assistant = false;

    for (size_t ti = 0u; ti < n_turns && ok; ++ti) {
        const bool is_first = (ti == 0u);
        const bool is_last  = (ti + 1u == n_turns);
        const ergo_chat_message *m = &messages[turns[ti].start];

        if (turns[ti].role == ERGO_ROLE_SYSTEM || turns[ti].role == ERGO_ROLE_DEVELOPER) {
            ok = emit_id(out, embds, HY41_TOKEN_START, NULL) &&
                 emit_cstr(tok, out, embds, "system", error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_MIDDLE, NULL);
            if (ok && is_first) {
                bool tools_emitted = false;
                if (has_tools) {
                    ok = emit_tools_prompt(tok, opts->tools_json, out, embds, &tools_emitted, error, error_size);
                }
                const bool has_content = (m->content && m->content[0] != '\0');
                if (ok && tools_emitted && has_content) {
                    ok = emit_cstr(tok, out, embds, "\n\n", error, error_size);
                }
                if (ok && has_content) {
                    ok = emit_cstr(tok, out, embds, m->content, error, error_size);
                }
                if (ok) {
                    ok = emit_id(out, embds, HY41_TOKEN_REASONING_MODE, NULL) &&
                         emit_cstr(tok, out, embds, "reasoning_effort:", error, error_size) &&
                         emit_cstr(tok, out, embds, effort_str, error, error_size);
                }
            } else if (ok && m->content && m->content[0] != '\0') {
                ok = emit_cstr(tok, out, embds, m->content, error, error_size);
            }
            if (ok) ok = emit_id(out, embds, HY41_TOKEN_END, NULL);
            prev_tcs = NULL; prev_tc_count = 0u;
        } else if (turns[ti].role == ERGO_ROLE_USER) {
            ok = emit_id(out, embds, HY41_TOKEN_START, NULL) &&
                 emit_cstr(tok, out, embds, "user", error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_MIDDLE, NULL) &&
                 emit_content_mm(tok, opts, out, embds, m->content, &img_counter, error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_END, NULL);
            prev_tcs = NULL; prev_tc_count = 0u;
        } else if (turns[ti].role == ERGO_ROLE_ASSISTANT) {
            const bool has_tcs = (m->tool_calls && m->tool_call_count > 0u);
            const bool has_reason = (m->reasoning && m->reasoning[0] != '\0');
            const bool emit_reason = thinking && (preserved || (int64_t)ti > last_user_turn) && has_reason;

            ok = emit_id(out, embds, HY41_TOKEN_START, NULL) &&
                 emit_cstr(tok, out, embds, "assistant", error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_MIDDLE, NULL);

            if (ok && !(is_last && opts->raw_last_assistant && !has_tcs)) {
                ok = emit_id(out, embds, HY41_TOKEN_THINK_BEGIN, NULL);
                if (ok && emit_reason) {
                    ok = emit_cstr(tok, out, embds, m->reasoning, error, error_size);
                }
                if (ok) ok = emit_id(out, embds, HY41_TOKEN_THINK_END, NULL);
            }
            if (ok && m->content && m->content[0] != '\0') {
                ok = emit_content_mm(tok, opts, out, embds, m->content, &img_counter, error, error_size);
            }
            if (ok && has_tcs) {
                ok = emit_id(out, embds, HY41_TOKEN_TOOLCALLS_BEGIN, NULL);
                for (size_t ci = 0u; ci < m->tool_call_count && ok; ++ci) {
                    ok = emit_tool_call_entry(tok, &m->tool_calls[ci], out, embds, error, error_size);
                }
                if (ok) ok = emit_id(out, embds, HY41_TOKEN_TOOLCALLS_END, NULL);
                prev_tcs = m->tool_calls;
                prev_tc_count = m->tool_call_count;
            } else {
                prev_tcs = NULL;
                prev_tc_count = 0u;
            }
            if (ok && !(is_last && opts->raw_last_assistant)) {
                ok = emit_id(out, embds, HY41_TOKEN_END, NULL);
            }
            if (is_last) last_is_assistant = true;
        } else if (turns[ti].role == ERGO_ROLE_TOOL) {
            const size_t cnt = turns[ti].count;
            const ergo_chat_message *cluster = &messages[turns[ti].start];

            /* Reorder consecutive tool responses to match preceding assistant tool_call IDs
             * when all IDs exist and match 1-to-1; otherwise keep original order. */
            size_t *order = (size_t *)malloc(cnt * sizeof *order);
            if (!order) { ok = fail(error, error_size, "OOM"); break; }
            bool matched = (prev_tcs != NULL && prev_tc_count == cnt);
            if (matched) {
                for (size_t ci = 0u; ci < cnt; ++ci) {
                    if (!prev_tcs[ci].id || prev_tcs[ci].id[0] == '\0') { matched = false; break; }
                    size_t hits = 0u, hit_idx = 0u;
                    for (size_t j = 0u; j < cnt; ++j) {
                        if (cluster[j].tool_call_id && strcmp(cluster[j].tool_call_id, prev_tcs[ci].id) == 0) {
                            hits++;
                            hit_idx = j;
                        }
                    }
                    if (hits != 1u) { matched = false; break; }
                    order[ci] = hit_idx;
                }
            }
            if (!matched) {
                for (size_t j = 0u; j < cnt; ++j) order[j] = j;
            }

            ok = emit_id(out, embds, HY41_TOKEN_START, NULL) &&
                 emit_cstr(tok, out, embds, "tool", error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_MIDDLE, NULL);
            for (size_t j = 0u; j < cnt && ok; ++j) {
                const ergo_chat_message *tm = &cluster[order[j]];
                ok = emit_id(out, embds, HY41_TOKEN_TOOLRESP_BEGIN, NULL) &&
                     emit_content_mm(tok, opts, out, embds, tm->content, &img_counter, error, error_size) &&
                     emit_id(out, embds, HY41_TOKEN_TOOLRESP_END, NULL);
            }
            free(order);
            if (ok) ok = emit_id(out, embds, HY41_TOKEN_END, NULL);
            prev_tcs = NULL; prev_tc_count = 0u;
        } else {
            ok = emit_id(out, embds, HY41_TOKEN_START, NULL) &&
                 emit_cstr(tok, out, embds, "function", error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_MIDDLE, NULL) &&
                 emit_content_mm(tok, opts, out, embds, m->content, &img_counter, error, error_size) &&
                 emit_id(out, embds, HY41_TOKEN_END, NULL);
            prev_tcs = NULL; prev_tc_count = 0u;
        }
    }

    if (ok && opts->add_generation_prompt && !last_is_assistant) {
        ok = emit_id(out, embds, HY41_TOKEN_START, NULL) &&
             emit_cstr(tok, out, embds, "assistant", error, error_size) &&
             emit_id(out, embds, HY41_TOKEN_MIDDLE, NULL) &&
             emit_id(out, embds, HY41_TOKEN_THINK_BEGIN, NULL);
        if (ok && !thinking) {
            ok = emit_id(out, embds, HY41_TOKEN_THINK_END, NULL);
        }
    }

    free(turns);
    if (!ok) {
        free(embds_storage.ptrs);
        return false;
    }
    if (out_embd_overrides_opt) {
        *out_embd_overrides_opt = embds_storage.ptrs;
    }
    return true;
}

bool hy41_chat_render(const hy41_tokenizer    *tok,
                      const ergo_chat_message *messages,
                      size_t                   message_count,
                      const hy41_chat_options *options,
                      ergo_token_buffer       *out,
                      char                    *error,
                      size_t                   error_size)
{
    return hy41_chat_render_mm(tok, messages, message_count, options, out, NULL, error, error_size);
}

/* ---------------- Incremental Token-Aware Stream & Batch Response Parser ---------------- */

static bool append_raw_str(char **buf, size_t *len, size_t *cap, const char *src, size_t n)
{
    if (n == 0u) return true;
    if (*len + n + 1u > *cap) {
        size_t ncap = *cap ? *cap * 2u : 256u;
        while (ncap < *len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(*buf, ncap);
        if (!nb) return false;
        *buf = nb;
        *cap = ncap;
    }
    memcpy(*buf + *len, src, n);
    *len += n;
    (*buf)[*len] = '\0';
    return true;
}

static size_t incomplete_utf8_tail(const char *s, size_t len)
{
    if (len == 0u) return 0u;
    size_t back = 0u;
    while (back < 3u && back < len && (((unsigned char)s[len - 1u - back] & 0xC0u) == 0x80u)) {
        back++;
    }
    if (back == len) return 0u;
    const unsigned char lead = (unsigned char)s[len - 1u - back];
    size_t expected = 1u;
    if ((lead & 0x80u) == 0u)      expected = 1u;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2u;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3u;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4u;
    else return 0u;
    const size_t have = back + 1u;
    return (have < expected) ? have : 0u;
}

static bool flush_pending_channel(char            **pending,
                                  size_t           *pending_len,
                                  char            **accum,
                                  size_t           *accum_len,
                                  size_t           *accum_cap,
                                  const char *const *stop_seqs,
                                  size_t            stop_count,
                                  size_t            max_stop_len,
                                  bool              final_flush,
                                  bool              drop_incomplete_utf8,
                                  bool             *out_hit_stop)
{
    *out_hit_stop = false;
    if (*pending_len == 0u) return true;

    /* Check if any stop sequence occurs inside pending buffer. */
    if (stop_seqs && stop_count > 0u) {
        size_t earliest = *pending_len;
        bool found = false;
        for (size_t i = 0u; i < stop_count; ++i) {
            if (!stop_seqs[i] || stop_seqs[i][0] == '\0') continue;
            const size_t sl = strlen(stop_seqs[i]);
            if (sl > *pending_len) continue;
            for (size_t pos = 0u; pos + sl <= *pending_len; ++pos) {
                if (memcmp(*pending + pos, stop_seqs[i], sl) == 0) {
                    if (!found || pos < earliest) { earliest = pos; found = true; }
                    break;
                }
            }
        }
        if (found) {
            if (earliest > 0u && !append_raw_str(accum, accum_len, accum_cap, *pending, earliest)) return false;
            *pending_len = 0u;
            (*pending)[0] = '\0';
            *out_hit_stop = true;
            return true;
        }
    }

    if (final_flush) {
        const size_t drop = drop_incomplete_utf8 ? incomplete_utf8_tail(*pending, *pending_len) : 0u;
        const size_t emit_len = *pending_len - drop;
        if (emit_len > 0u && !append_raw_str(accum, accum_len, accum_cap, *pending, emit_len)) return false;
        *pending_len = 0u;
        (*pending)[0] = '\0';
        return true;
    }

    size_t hold = 0u;
    if (max_stop_len > 1u) {
        hold = max_stop_len - 1u;
        if (hold > *pending_len) hold = *pending_len;
    }
    const size_t emit_cand = *pending_len - hold;
    const size_t utf_hold = incomplete_utf8_tail(*pending, emit_cand);
    hold += utf_hold;
    if (hold > *pending_len) hold = *pending_len;

    const size_t emit_len = *pending_len - hold;
    if (emit_len > 0u) {
        if (!append_raw_str(accum, accum_len, accum_cap, *pending, emit_len)) return false;
        if (hold > 0u) memmove(*pending, *pending + emit_len, hold);
        *pending_len = hold;
        (*pending)[hold] = '\0';
    }
    return true;
}

static bool name_is_allowed(const hy41_stream_parser *p, const char *name)
{
    if (!p->allowed_tool_names || p->allowed_tool_count == 0u) return true;
    for (size_t i = 0u; i < p->allowed_tool_count; ++i) {
        if (p->allowed_tool_names[i] && strcmp(p->allowed_tool_names[i], name) == 0) return true;
    }
    return false;
}

static bool decode_tok_range(const hy41_tokenizer *tok,
                             const uint32_t       *ids,
                             size_t                n,
                             hy41_sbuf            *out)
{
    for (size_t i = 0u; i < n; ++i) {
        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool sp = false;
        if (!hy41_tokenizer_piece(tok, ids[i], &b, &sz, &sp)) continue;
        if (!sbuf_append(out, (const char *)b, sz)) return false;
    }
    return true;
}

static void trim_ascii_ws(const char **s, size_t *len)
{
    while (*len > 0u && isspace((unsigned char)(*s)[0])) { (*s)++; (*len)--; }
    while (*len > 0u && isspace((unsigned char)(*s)[*len - 1u])) { (*len)--; }
}

/* Parse buffered tokens inside <tool_calls:opensource> ... </tool_calls:opensource>.
 * Emits OpenAI-style JSON objects: {"name":"<fn>","arguments":{...}}. */
static bool commit_tool_calls_block(hy41_stream_parser *p, char *error, size_t error_size)
{
    const uint32_t *ids = p->tool_toks;
    const size_t n = p->tool_tok_count;
    size_t i = 0u;
    size_t added = 0u;

    while (i < n) {
        if (ids[i] != HY41_TOKEN_TOOLCALL_BEGIN) { ++i; continue; }
        ++i;
        /* Collect function name tokens until first ARGKEY_BEGIN or TOOLCALL_END. */
        size_t name_start = i;
        while (i < n && ids[i] != HY41_TOKEN_ARGKEY_BEGIN && ids[i] != HY41_TOKEN_TOOLCALL_END) ++i;
        hy41_sbuf name_sb = { NULL, 0u, 0u };
        if (!decode_tok_range(p->tok, ids + name_start, i - name_start, &name_sb)) {
            sbuf_free(&name_sb);
            return fail(error, error_size, "OOM decoding tool name");
        }
        const char *ns = name_sb.data ? name_sb.data : "";
        size_t nl = name_sb.size;
        trim_ascii_ws(&ns, &nl);
        char *fn_name = (char *)malloc(nl + 1u);
        if (!fn_name) { sbuf_free(&name_sb); return fail(error, error_size, "OOM"); }
        memcpy(fn_name, ns, nl);
        fn_name[nl] = '\0';
        sbuf_free(&name_sb);

        /* Collect key/value pairs inside this tool_call. */
        hy41_sbuf args_sb = { NULL, 0u, 0u };
        bool ok = sbuf_append(&args_sb, "{", 1u);
        bool first_arg = true;
        bool well_formed = (nl > 0u);

        while (i < n && ids[i] != HY41_TOKEN_TOOLCALL_END && ok) {
            if (ids[i] != HY41_TOKEN_ARGKEY_BEGIN) { ++i; continue; }
            ++i;
            size_t ks = i;
            while (i < n && ids[i] != HY41_TOKEN_ARGKEY_END && ids[i] != HY41_TOKEN_TOOLCALL_END) ++i;
            if (i >= n || ids[i] != HY41_TOKEN_ARGKEY_END) { well_formed = false; break; }
            hy41_sbuf key_sb = { NULL, 0u, 0u };
            if (!decode_tok_range(p->tok, ids + ks, i - ks, &key_sb)) {
                sbuf_free(&key_sb); ok = false; break;
            }
            ++i; /* skip ARGKEY_END */
            if (i >= n || ids[i] != HY41_TOKEN_ARGVAL_BEGIN) {
                sbuf_free(&key_sb); well_formed = false; break;
            }
            ++i; /* skip ARGVAL_BEGIN */
            size_t vs = i;
            while (i < n && ids[i] != HY41_TOKEN_ARGVAL_END && ids[i] != HY41_TOKEN_TOOLCALL_END) ++i;
            if (i >= n || ids[i] != HY41_TOKEN_ARGVAL_END) {
                sbuf_free(&key_sb); well_formed = false; break;
            }
            hy41_sbuf val_sb = { NULL, 0u, 0u };
            if (!decode_tok_range(p->tok, ids + vs, i - vs, &val_sb)) {
                sbuf_free(&key_sb); sbuf_free(&val_sb); ok = false; break;
            }
            ++i; /* skip ARGVAL_END */

            if (!first_arg) ok = sbuf_append(&args_sb, ",", 1u);
            first_arg = false;

            char *esc_k = NULL;
            size_t esc_k_len = 0u;
            if (ok) ok = k3_json_escape(key_sb.data ? key_sb.data : "", key_sb.size, &esc_k, &esc_k_len, error, error_size);
            if (ok) ok = sbuf_append(&args_sb, esc_k, esc_k_len) && sbuf_append(&args_sb, ":", 1u);
            free(esc_k);

            /* If raw value parses as valid non-string JSON (number/bool/null/object/array),
             * emit as JSON; otherwise emit as JSON-escaped string (matching chat_template.jinja). */
            const char *vr = val_sb.data ? val_sb.data : "";
            size_t vl = val_sb.size;
            bool emitted_val = false;
            if (ok && vl > 0u) {
                k3_json_document vdoc;
                char vtmp[64];
                if (k3_json_parse(&vdoc, vr, vl, vtmp, sizeof vtmp)) {
                    const k3_json_type vt = vdoc.tokens[vdoc.root].type;
                    if (vt == K3_JSON_NUMBER || vt == K3_JSON_TRUE || vt == K3_JSON_FALSE ||
                        vt == K3_JSON_NULL || vt == K3_JSON_OBJECT || vt == K3_JSON_ARRAY) {
                        const char *ts = vr;
                        size_t tl = vl;
                        trim_ascii_ws(&ts, &tl);
                        ok = sbuf_append(&args_sb, ts, tl);
                        emitted_val = true;
                    }
                    k3_json_document_free(&vdoc);
                }
            }
            if (ok && !emitted_val) {
                char *esc_v = NULL;
                size_t esc_v_len = 0u;
                ok = k3_json_escape(vr, vl, &esc_v, &esc_v_len, error, error_size);
                if (ok) ok = sbuf_append(&args_sb, esc_v, esc_v_len);
                free(esc_v);
            }
            sbuf_free(&key_sb);
            sbuf_free(&val_sb);
        }

        if (i < n && ids[i] == HY41_TOKEN_TOOLCALL_END) {
            ++i;
        } else {
            well_formed = false;
        }

        if (ok) ok = sbuf_append(&args_sb, "}", 1u);

        if (ok && well_formed && name_is_allowed(p, fn_name)) {
            hy41_sbuf entry_sb = { NULL, 0u, 0u };
            char *esc_fn = NULL;
            size_t esc_fn_len = 0u;
            ok = k3_json_escape(fn_name, nl, &esc_fn, &esc_fn_len, error, error_size);
            if (ok) {
                ok = sbuf_append_cstr(&entry_sb, "{\"name\":") &&
                     sbuf_append(&entry_sb, esc_fn, esc_fn_len) &&
                     sbuf_append_cstr(&entry_sb, ",\"arguments\":") &&
                     sbuf_append(&entry_sb, args_sb.data, args_sb.size) &&
                     sbuf_append(&entry_sb, "}", 1u);
            }
            free(esc_fn);
            if (ok) {
                char **nlst = (char **)realloc(p->tool_call_jsons, (p->tool_call_count + 1u) * sizeof *nlst);
                if (!nlst) {
                    sbuf_free(&entry_sb);
                    ok = fail(error, error_size, "OOM growing tool_call_jsons");
                } else {
                    p->tool_call_jsons = nlst;
                    p->tool_call_jsons[p->tool_call_count++] = entry_sb.data;
                    added++;
                }
            } else {
                sbuf_free(&entry_sb);
            }
        }
        free(fn_name);
        sbuf_free(&args_sb);
        if (!ok) return false;
    }

    p->tool_tok_count = 0u;
    (void)added;
    return true;
}

static void fill_delta(hy41_stream_parser *p, hy41_stream_delta *d)
{
    if (!d) return;
    memset(d, 0, sizeof *d);
    if (p->reasoning_size > p->reasoning_emitted) {
        d->reasoning_delta = p->reasoning + p->reasoning_emitted;
        d->reasoning_delta_len = p->reasoning_size - p->reasoning_emitted;
        p->reasoning_emitted = p->reasoning_size;
    }
    if (p->content_size > p->content_emitted) {
        d->content_delta = p->content + p->content_emitted;
        d->content_delta_len = p->content_size - p->content_emitted;
        p->content_emitted = p->content_size;
    }
    if (p->tool_call_count > p->tool_calls_emitted) {
        d->tool_calls_delta = (const char *const *)(p->tool_call_jsons + p->tool_calls_emitted);
        d->tool_calls_delta_count = p->tool_call_count - p->tool_calls_emitted;
        p->tool_calls_emitted = p->tool_call_count;
    }
}

bool hy41_stream_parser_init(hy41_stream_parser   *p,
                             const hy41_tokenizer *tok,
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
    p->tok                = tok;
    p->allow_tools        = allow_tools;
    p->allowed_tool_names = allowed_tool_names;
    p->allowed_tool_count = allowed_tool_count;
    p->stop_seqs          = stop_seqs;
    p->stop_count         = stop_count;
    p->state              = thinking_open ? HY41_PARSE_THINK : HY41_PARSE_ANSWER;
    p->finish_reason      = "length";
    for (size_t i = 0u; i < stop_count; ++i) {
        if (stop_seqs && stop_seqs[i]) {
            size_t sl = strlen(stop_seqs[i]);
            if (sl > p->max_stop_len) p->max_stop_len = sl;
        }
    }
    return true;
}

void hy41_stream_parser_free(hy41_stream_parser *p)
{
    if (!p) return;
    free(p->reasoning);
    free(p->content);
    for (size_t i = 0u; i < p->tool_call_count; ++i) free(p->tool_call_jsons[i]);
    free(p->tool_call_jsons);
    free(p->pending_reason);
    free(p->pending_answer);
    free(p->tool_toks);
    memset(p, 0, sizeof *p);
}

bool hy41_stream_parser_push(hy41_stream_parser *p,
                             uint32_t            token_id,
                             hy41_stream_delta  *delta_opt,
                             char               *error,
                             size_t              error_size)
{
    if (!p || !p->tok) return fail(error, error_size, "invalid stream_parser_push");
    if (delta_opt) memset(delta_opt, 0, sizeof *delta_opt);
    if (p->stopped) return true;

    /* End-of-turn / EOS tokens terminate generation cleanly. */
    if (hy41_token_is_stop(token_id)) {
        p->stopped = true;
        p->stopped_on_eos = true;
        return hy41_stream_parser_finish(p, delta_opt, error, error_size);
    }

    if (p->state == HY41_PARSE_THINK) {
        if (token_id == HY41_TOKEN_THINK_END) {
            bool hit_stop = false;
            if (!flush_pending_channel(&p->pending_reason, &p->pending_reason_len,
                                       &p->reasoning, &p->reasoning_size, &p->reasoning_cap,
                                       p->stop_seqs, p->stop_count, p->max_stop_len, true, false, &hit_stop)) {
                return fail(error, error_size, "OOM flushing reasoning");
            }
            if (hit_stop) {
                p->stopped = true;
                p->stopped_on_stop_seq = true;
                p->finish_reason = "stop";
                p->state = HY41_PARSE_DONE;
            } else {
                p->state = HY41_PARSE_ANSWER;
            }
            fill_delta(p, delta_opt);
            return true;
        }
        if (token_id == HY41_TOKEN_THINK_BEGIN) {
            fill_delta(p, delta_opt);
            return true;
        }
        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool is_added = false;
        if (hy41_tokenizer_piece(p->tok, token_id, &b, &sz, &is_added) && sz > 0u) {
            if (!append_raw_str(&p->pending_reason, &p->pending_reason_len, &p->pending_reason_cap,
                                (const char *)b, sz)) {
                return fail(error, error_size, "OOM appending reasoning token");
            }
            bool hit_stop = false;
            if (!flush_pending_channel(&p->pending_reason, &p->pending_reason_len,
                                       &p->reasoning, &p->reasoning_size, &p->reasoning_cap,
                                       p->stop_seqs, p->stop_count, p->max_stop_len, false, false, &hit_stop)) {
                return fail(error, error_size, "OOM flushing reasoning");
            }
            if (hit_stop) {
                p->stopped = true;
                p->stopped_on_stop_seq = true;
                p->finish_reason = "stop";
                p->state = HY41_PARSE_DONE;
            }
        }
        fill_delta(p, delta_opt);
        return true;
    }

    if (p->state == HY41_PARSE_ANSWER) {
        if (token_id == HY41_TOKEN_THINK_BEGIN) {
            bool hit_stop = false;
            if (!flush_pending_channel(&p->pending_answer, &p->pending_answer_len,
                                       &p->content, &p->content_size, &p->content_cap,
                                       p->stop_seqs, p->stop_count, p->max_stop_len, true, false, &hit_stop)) {
                return fail(error, error_size, "OOM flushing answer");
            }
            p->state = hit_stop ? HY41_PARSE_DONE : HY41_PARSE_THINK;
            if (hit_stop) { p->stopped = true; p->stopped_on_stop_seq = true; p->finish_reason = "stop"; }
            fill_delta(p, delta_opt);
            return true;
        }
        if (token_id == HY41_TOKEN_THINK_END) {
            fill_delta(p, delta_opt);
            return true;
        }
        if (p->allow_tools && token_id == HY41_TOKEN_TOOLCALLS_BEGIN) {
            bool hit_stop = false;
            if (!flush_pending_channel(&p->pending_answer, &p->pending_answer_len,
                                       &p->content, &p->content_size, &p->content_cap,
                                       p->stop_seqs, p->stop_count, p->max_stop_len, true, false, &hit_stop)) {
                return fail(error, error_size, "OOM flushing answer before tools");
            }
            if (hit_stop) {
                p->stopped = true; p->stopped_on_stop_seq = true; p->finish_reason = "stop";
                p->state = HY41_PARSE_DONE;
            } else {
                p->tool_tok_count = 0u;
                p->state = HY41_PARSE_TOOLS;
            }
            fill_delta(p, delta_opt);
            return true;
        }

        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool is_added = false;
        if (hy41_tokenizer_piece(p->tok, token_id, &b, &sz, &is_added) && sz > 0u) {
            if (p->tok->pieces[token_id].is_special) {
                fill_delta(p, delta_opt);
                return true;
            }
            if (!append_raw_str(&p->pending_answer, &p->pending_answer_len, &p->pending_answer_cap,
                                (const char *)b, sz)) {
                return fail(error, error_size, "OOM appending answer token");
            }
            bool hit_stop = false;
            if (!flush_pending_channel(&p->pending_answer, &p->pending_answer_len,
                                       &p->content, &p->content_size, &p->content_cap,
                                       p->stop_seqs, p->stop_count, p->max_stop_len, false, false, &hit_stop)) {
                return fail(error, error_size, "OOM flushing answer");
            }
            if (hit_stop) {
                p->stopped = true;
                p->stopped_on_stop_seq = true;
                p->finish_reason = "stop";
                p->state = HY41_PARSE_DONE;
            }
        }
        fill_delta(p, delta_opt);
        return true;
    }

    if (p->state == HY41_PARSE_TOOLS) {
        if (token_id == HY41_TOKEN_TOOLCALLS_END) {
            if (!commit_tool_calls_block(p, error, error_size)) return false;
            p->state = HY41_PARSE_ANSWER;
            fill_delta(p, delta_opt);
            return true;
        }
        if (p->tool_tok_count == p->tool_tok_cap) {
            size_t ncap = p->tool_tok_cap ? p->tool_tok_cap * 2u : 128u;
            uint32_t *nt = (uint32_t *)realloc(p->tool_toks, ncap * sizeof *nt);
            if (!nt) return fail(error, error_size, "OOM buffering tool tokens");
            p->tool_toks = nt;
            p->tool_tok_cap = ncap;
        }
        p->tool_toks[p->tool_tok_count++] = token_id;
        fill_delta(p, delta_opt);
        return true;
    }

    return true;
}

bool hy41_stream_parser_finish(hy41_stream_parser *p,
                               hy41_stream_delta  *delta_opt,
                               char               *error,
                               size_t              error_size)
{
    if (!p) return fail(error, error_size, "invalid stream_parser_finish");
    if (delta_opt) memset(delta_opt, 0, sizeof *delta_opt);
    if (p->finalized) return true;
    p->finalized = true;

    bool hit_stop = false;
    /* On length termination (neither EOS/stop-seq nor tool_calls), drop any unfinished
     * trailing UTF-8 code point so truncated replies never emit trailing U+FFFD bytes. */
    if (p->pending_reason_len > 0u) {
        const bool drop_utf8 = (!p->stopped_on_eos && !p->stopped_on_stop_seq && p->tool_call_count == 0u);
        if (!flush_pending_channel(&p->pending_reason, &p->pending_reason_len,
                                   &p->reasoning, &p->reasoning_size, &p->reasoning_cap,
                                   p->stop_seqs, p->stop_count, p->max_stop_len, true, drop_utf8, &hit_stop)) {
            return fail(error, error_size, "OOM finalizing reasoning");
        }
        if (hit_stop) p->stopped_on_stop_seq = true;
    }
    if (p->pending_answer_len > 0u) {
        const bool drop_utf8 = (!p->stopped_on_eos && !p->stopped_on_stop_seq && p->tool_call_count == 0u);
        if (!flush_pending_channel(&p->pending_answer, &p->pending_answer_len,
                                   &p->content, &p->content_size, &p->content_cap,
                                   p->stop_seqs, p->stop_count, p->max_stop_len, true, drop_utf8, &hit_stop)) {
            return fail(error, error_size, "OOM finalizing answer");
        }
        if (hit_stop) p->stopped_on_stop_seq = true;
    }

    /* Unclosed <tool_calls:opensource> at truncation/EOS: discard partial tool buffer cleanly. */
    p->tool_tok_count = 0u;
    p->state = HY41_PARSE_DONE;

    if (p->tool_call_count > 0u) {
        p->finish_reason = "tool_calls";
    } else if (p->stopped_on_eos || p->stopped_on_stop_seq) {
        p->finish_reason = "stop";
    } else {
        p->finish_reason = "length";
    }
    fill_delta(p, delta_opt);
    return true;
}

bool hy41_response_parse_filtered(const hy41_tokenizer *tok,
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

    hy41_stream_parser sp;
    if (!hy41_stream_parser_init(&sp, tok, thinking_open, parse_tools,
                                 allowed_tool_names, allowed_tool_count,
                                 stop_seqs, stop_count, error, error_size)) {
        return false;
    }
    for (size_t i = 0u; i < count && !sp.stopped; ++i) {
        if (!hy41_stream_parser_push(&sp, ids[i], NULL, error, error_size)) {
            hy41_stream_parser_free(&sp);
            return false;
        }
    }
    if (!hy41_stream_parser_finish(&sp, NULL, error, error_size)) {
        hy41_stream_parser_free(&sp);
        return false;
    }

    out->content = sp.content ? sp.content : strdup("");
    out->content_size = sp.content_size;
    sp.content = NULL;

    if (sp.reasoning && sp.reasoning_size > 0u) {
        out->reasoning = sp.reasoning;
        out->reasoning_size = sp.reasoning_size;
        sp.reasoning = NULL;
    }

    out->tool_call_jsons = sp.tool_call_jsons;
    out->tool_call_count = sp.tool_call_count;
    sp.tool_call_jsons = NULL;
    sp.tool_call_count = 0u;

    hy41_stream_parser_free(&sp);
    if (!out->content) return fail(error, error_size, "OOM");
    return true;
}

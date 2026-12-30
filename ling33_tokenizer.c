#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ling33_tokenizer.h"

#include "k3_json.h"
#include "ling33_architecture.h"

#include <unicode/unorm2.h>
#include <unicode/uregex.h>
#include <unicode/ustring.h>
#include <unicode/utext.h>
#include <unicode/utypes.h>

#include <ctype.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    LING33_VOCAB_HASH_CAP = 1u << 19, /* 524,288 slots for 156,891 base tokens (~30% load) */
    LING33_MERGE_HASH_CAP = 1u << 19, /* 524,288 slots for 156,635 BPE merges (~30% load) */
    LING33_TOKEN_MAX_ID   = 157178u
};

/* Exact Ling-3.3-flash Split regex from tokenizer.json. */
static const char *kLing33PrePattern =
    "'(?i:[sdmt]|ll|ve|re)|"
    "[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|"
    "\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|"
    "\\s*[\\r\\n]|"
    "\\s+(?!\\S)|"
    "\\s+";

typedef struct {
    uint32_t offset;
    uint32_t size;
    bool     is_added;
    bool     is_special;
} ling33_vocab_piece;

typedef struct {
    uint64_t hash;
    uint32_t token_id;
    bool     used;
} ling33_vocab_entry;

typedef struct {
    uint64_t key; /* ((uint64_t)left_id << 32) | right_id */
    uint32_t rank;
    uint32_t merged_id;
    bool     used;
} ling33_merge_entry;

struct ling33_tokenizer {
    uint32_t            vocab_size;
    uint8_t            *piece_data;
    size_t              piece_data_size;
    size_t              piece_data_cap;
    ling33_vocab_piece *pieces;
    ling33_vocab_entry *vocab_hash;
    ling33_merge_entry *merge_hash;
    uint32_t            byte_ids[256];
    URegularExpression *pre_re;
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

/* ---------------- GPT-2 ByteLevel reverse table ---------------- */

static int16_t g_gpt2_u2b[512];
static bool    g_gpt2_ready = false;

static void init_gpt2_u2b(void)
{
    if (g_gpt2_ready) return;
    for (int i = 0; i < 512; ++i) g_gpt2_u2b[i] = -1;
    bool used[256];
    memset(used, 0, sizeof used);
    for (int b = 33; b <= 126; ++b)  { g_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 161; b <= 172; ++b) { g_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    for (int b = 174; b <= 255; ++b) { g_gpt2_u2b[b] = (int16_t)b; used[b] = true; }
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (!used[b]) g_gpt2_u2b[next_cp++] = (int16_t)b;
    }
    g_gpt2_ready = true;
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
        if (cp >= 512u || g_gpt2_u2b[cp] < 0 || o >= dst_cap) return false;
        dst[o++] = (uint8_t)g_gpt2_u2b[cp];
    }
    *out_len = o;
    return true;
}

static bool append_piece_bytes(ling33_tokenizer *tok,
                               const uint8_t    *bytes,
                               size_t            len,
                               uint32_t         *out_off)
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
    if (len > 0u) memcpy(tok->piece_data + tok->piece_data_size, bytes, len);
    tok->piece_data_size += len;
    return true;
}

static bool vocab_hash_insert(ling33_tokenizer *tok, const uint8_t *bytes, size_t len, uint32_t id)
{
    const uint64_t h = fnv1a_bytes(bytes, len);
    const size_t mask = LING33_VOCAB_HASH_CAP - 1u;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0u; step < LING33_VOCAB_HASH_CAP; ++step) {
        ling33_vocab_entry *e = &tok->vocab_hash[idx];
        if (!e->used) {
            e->hash = h;
            e->token_id = id;
            e->used = true;
            return true;
        }
        if (e->hash == h) {
            const ling33_vocab_piece *p = &tok->pieces[e->token_id];
            if (p->size == len && (len == 0u || memcmp(tok->piece_data + p->offset, bytes, len) == 0)) {
                return true;
            }
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool vocab_hash_lookup(const ling33_tokenizer *tok, const uint8_t *bytes, size_t len, uint32_t *out_id)
{
    const uint64_t h = fnv1a_bytes(bytes, len);
    const size_t mask = LING33_VOCAB_HASH_CAP - 1u;
    size_t idx = (size_t)h & mask;
    for (size_t step = 0u; step < LING33_VOCAB_HASH_CAP; ++step) {
        const ling33_vocab_entry *e = &tok->vocab_hash[idx];
        if (!e->used) return false;
        if (e->hash == h) {
            const ling33_vocab_piece *p = &tok->pieces[e->token_id];
            if (p->size == len && (len == 0u || memcmp(tok->piece_data + p->offset, bytes, len) == 0)) {
                *out_id = e->token_id;
                return true;
            }
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool merge_hash_insert(ling33_tokenizer *tok, uint32_t l, uint32_t r, uint32_t rank, uint32_t merged)
{
    const uint64_t key = ((uint64_t)l << 32u) | r;
    const size_t mask = LING33_MERGE_HASH_CAP - 1u;
    size_t idx = (size_t)mix64(key) & mask;
    for (size_t step = 0u; step < LING33_MERGE_HASH_CAP; ++step) {
        ling33_merge_entry *e = &tok->merge_hash[idx];
        if (!e->used) {
            e->key = key;
            e->rank = rank;
            e->merged_id = merged;
            e->used = true;
            return true;
        }
        if (e->key == key) return true;
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool merge_hash_lookup(const ling33_tokenizer *tok, uint32_t l, uint32_t r, uint32_t *out_rank, uint32_t *out_merged)
{
    const uint64_t key = ((uint64_t)l << 32u) | r;
    const size_t mask = LING33_MERGE_HASH_CAP - 1u;
    size_t idx = (size_t)mix64(key) & mask;
    for (size_t step = 0u; step < LING33_MERGE_HASH_CAP; ++step) {
        const ling33_merge_entry *e = &tok->merge_hash[idx];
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

static bool compile_pretokenizer(ling33_tokenizer *tok, char *error, size_t error_size)
{
    UErrorCode uerr = U_ZERO_ERROR;
    UParseError pe;
    memset(&pe, 0, sizeof pe);
    UText pat = UTEXT_INITIALIZER;
    utext_openUTF8(&pat, kLing33PrePattern, -1, &uerr);
    if (U_FAILURE(uerr)) {
        return fail(error, error_size, "utext_openUTF8 failed: %s", u_errorName(uerr));
    }
    tok->pre_re = uregex_openUText(&pat, 0u, &pe, &uerr);
    utext_close(&pat);
    if (U_FAILURE(uerr) || !tok->pre_re) {
        return fail(error, error_size, "uregex_openUText failed: %s", u_errorName(uerr));
    }
    return true;
}

static bool normalize_nfc_utf8(const char *src,
                               size_t      src_len,
                               char      **out_buf,
                               size_t     *out_len,
                               char       *error,
                               size_t      error_size)
{
    *out_buf = NULL;
    *out_len = 0u;
    /* Fast path: pure ASCII is already NFC. */
    bool ascii = true;
    for (size_t i = 0u; i < src_len; ++i) {
        if ((uint8_t)src[i] >= 0x80u) { ascii = false; break; }
    }
    if (ascii) return true;

    UErrorCode uerr = U_ZERO_ERROR;
    const UNormalizer2 *nfc = unorm2_getNFCInstance(&uerr);
    if (U_FAILURE(uerr) || !nfc) return fail(error, error_size, "unorm2_getNFCInstance failed");

    int32_t u16_len = 0;
    u_strFromUTF8WithSub(NULL, 0, &u16_len, src, (int32_t)src_len, 0xFFFD, NULL, &uerr);
    if (uerr != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(uerr)) {
        return fail(error, error_size, "u_strFromUTF8 preflight failed: %s", u_errorName(uerr));
    }
    uerr = U_ZERO_ERROR;
    UChar *u16 = (UChar *)malloc(((size_t)u16_len + 1u) * sizeof(UChar));
    if (!u16) return fail(error, error_size, "OOM allocating UTF-16 buffer");
    u_strFromUTF8WithSub(u16, u16_len + 1, &u16_len, src, (int32_t)src_len, 0xFFFD, NULL, &uerr);
    if (U_FAILURE(uerr)) {
        free(u16);
        return fail(error, error_size, "u_strFromUTF8 failed: %s", u_errorName(uerr));
    }

    int32_t norm_cap = u16_len + 32;
    UChar *norm = (UChar *)malloc(((size_t)norm_cap + 1u) * sizeof(UChar));
    if (!norm) { free(u16); return fail(error, error_size, "OOM allocating NFC buffer"); }
    int32_t norm_len = unorm2_normalize(nfc, u16, u16_len, norm, norm_cap, &uerr);
    if (uerr == U_BUFFER_OVERFLOW_ERROR) {
        uerr = U_ZERO_ERROR;
        norm_cap = norm_len;
        UChar *n2 = (UChar *)realloc(norm, ((size_t)norm_cap + 1u) * sizeof(UChar));
        if (!n2) { free(u16); free(norm); return fail(error, error_size, "OOM growing NFC buffer"); }
        norm = n2;
        norm_len = unorm2_normalize(nfc, u16, u16_len, norm, norm_cap, &uerr);
    }
    free(u16);
    if (U_FAILURE(uerr)) {
        free(norm);
        return fail(error, error_size, "unorm2_normalize failed: %s", u_errorName(uerr));
    }

    int32_t utf8_len = 0;
    u_strToUTF8WithSub(NULL, 0, &utf8_len, norm, norm_len, 0xFFFD, NULL, &uerr);
    if (uerr != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(uerr)) {
        free(norm);
        return fail(error, error_size, "u_strToUTF8 preflight failed");
    }
    uerr = U_ZERO_ERROR;
    char *utf8 = (char *)malloc((size_t)utf8_len + 1u);
    if (!utf8) { free(norm); return fail(error, error_size, "OOM allocating normalized UTF-8"); }
    u_strToUTF8WithSub(utf8, utf8_len + 1, &utf8_len, norm, norm_len, 0xFFFD, NULL, &uerr);
    free(norm);
    if (U_FAILURE(uerr)) {
        free(utf8);
        return fail(error, error_size, "u_strToUTF8 failed");
    }
    utf8[utf8_len] = '\0';
    *out_buf = utf8;
    *out_len = (size_t)utf8_len;
    return true;
}

/* ---------------- Lifecycle ---------------- */

bool ling33_tokenizer_create_json(ling33_tokenizer **out,
                                  const char        *json,
                                  size_t             json_size,
                                  bool               strict_ling33,
                                  char              *error,
                                  size_t             error_size)
{
    if (!out || !json || json_size == 0u) return fail(error, error_size, "invalid args");
    *out = NULL;
    init_gpt2_u2b();

    k3_json_document doc;
    if (!k3_json_parse(&doc, json, json_size, error, error_size)) return false;

    const int32_t model_obj  = k3_json_object_get(&doc, doc.root, "model");
    const int32_t vocab_obj  = model_obj >= 0 ? k3_json_object_get(&doc, model_obj, "vocab") : -1;
    const int32_t merges_arr = model_obj >= 0 ? k3_json_object_get(&doc, model_obj, "merges") : -1;
    const int32_t added_arr  = k3_json_object_get(&doc, doc.root, "added_tokens");

    if (vocab_obj < 0 || doc.tokens[vocab_obj].type != K3_JSON_OBJECT ||
        merges_arr < 0 || doc.tokens[merges_arr].type != K3_JSON_ARRAY) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "tokenizer.json missing model.vocab or model.merges");
    }

    uint32_t max_id = 0u;
    bool has_any = false;
    for (int32_t k = doc.tokens[vocab_obj].first_child; k >= 0; ) {
        const int32_t v = doc.tokens[k].next_sibling;
        uint32_t id = 0u;
        if (v < 0 || !k3_json_u32(&doc, v, &id)) {
            k3_json_document_free(&doc);
            return fail(error, error_size, "invalid vocab id");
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
        return fail(error, error_size, "empty vocab");
    }
    const uint32_t vocab_size = max_id + 1u;
    if (strict_ling33 && (vocab_size != LING33_TOKEN_MAX_ID + 1u)) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "vocab_size=%u expected %u", vocab_size, LING33_TOKEN_MAX_ID + 1u);
    }

    ling33_tokenizer *tok = (ling33_tokenizer *)calloc(1u, sizeof *tok);
    if (!tok) { k3_json_document_free(&doc); return fail(error, error_size, "OOM"); }
    tok->vocab_size = vocab_size;
    tok->pieces     = (ling33_vocab_piece *)calloc(vocab_size, sizeof *tok->pieces);
    tok->vocab_hash = (ling33_vocab_entry *)calloc(LING33_VOCAB_HASH_CAP, sizeof *tok->vocab_hash);
    tok->merge_hash = (ling33_merge_entry *)calloc(LING33_MERGE_HASH_CAP, sizeof *tok->merge_hash);
    for (int i = 0; i < 256; ++i) tok->byte_ids[i] = UINT32_MAX;
    if (!tok->pieces || !tok->vocab_hash || !tok->merge_hash) {
        ling33_tokenizer_destroy(tok);
        k3_json_document_free(&doc);
        return fail(error, error_size, "OOM allocating tables");
    }

    uint8_t dec_buf[4096];
    for (int32_t k = doc.tokens[vocab_obj].first_child; k >= 0; ) {
        const int32_t v = doc.tokens[k].next_sibling;
        uint32_t id = 0u;
        if (v < 0 || !k3_json_u32(&doc, v, &id) || id >= vocab_size) {
            ling33_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "bad vocab id");
        }
        char *ps = NULL;
        if (!k3_json_string_dup(&doc, k, &ps, error, error_size)) {
            ling33_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return false;
        }
        size_t dlen = 0u;
        bool ok = decode_gpt2_utf8_to_bytes((const uint8_t *)ps, strlen(ps), dec_buf, sizeof dec_buf, &dlen);
        free(ps);
        if (!ok) {
            ling33_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "GPT-2 byte decode failed for token %u", id);
        }
        uint32_t off = 0u;
        if (!append_piece_bytes(tok, dec_buf, dlen, &off) ||
            !vocab_hash_insert(tok, dec_buf, dlen, id)) {
            ling33_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "failed inserting vocab token %u", id);
        }
        tok->pieces[id].offset = off;
        tok->pieces[id].size = (uint32_t)dlen;
        if (dlen == 1u) tok->byte_ids[dec_buf[0]] = id;
        k = doc.tokens[v].next_sibling;
    }

    for (int b = 0; b < 256; ++b) {
        if (tok->byte_ids[b] == UINT32_MAX) {
            ling33_tokenizer_destroy(tok);
            k3_json_document_free(&doc);
            return fail(error, error_size, "missing single-byte vocab entry 0x%02x", b);
        }
    }

    if (added_arr >= 0 && doc.tokens[added_arr].type == K3_JSON_ARRAY) {
        for (int32_t it = doc.tokens[added_arr].first_child; it >= 0; it = doc.tokens[it].next_sibling) {
            const int32_t id_tok = k3_json_object_get(&doc, it, "id");
            const int32_t ct_tok = k3_json_object_get(&doc, it, "content");
            const int32_t sp_tok = k3_json_object_get(&doc, it, "special");
            uint32_t id = 0u;
            if (id_tok < 0 || ct_tok < 0 || !k3_json_u32(&doc, id_tok, &id) || id >= vocab_size) continue;
            char *cs = NULL;
            if (!k3_json_string_dup(&doc, ct_tok, &cs, error, error_size)) {
                ling33_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return false;
            }
            const size_t clen = strlen(cs);
            uint32_t off = 0u;
            bool ok = append_piece_bytes(tok, (const uint8_t *)cs, clen, &off);
            free(cs);
            if (!ok) {
                ling33_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return fail(error, error_size, "OOM storing added token");
            }
            bool is_sp = true;
            if (sp_tok >= 0) (void)k3_json_bool(&doc, sp_tok, &is_sp);
            tok->pieces[id].offset     = off;
            tok->pieces[id].size       = (uint32_t)clen;
            tok->pieces[id].is_added   = true;
            tok->pieces[id].is_special = is_sp;
        }
    }

    /* Populate merges (either "A B" string or ["A", "B"] array). */
    uint8_t left_b[2048], right_b[2048], comb_b[4096];
    uint32_t rank = 0u;
    for (int32_t it = doc.tokens[merges_arr].first_child; it >= 0; it = doc.tokens[it].next_sibling, ++rank) {
        char *a_str = NULL, *b_str = NULL;
        if (doc.tokens[it].type == K3_JSON_STRING) {
            char *pair = NULL;
            if (!k3_json_string_dup(&doc, it, &pair, error, error_size)) {
                ling33_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return false;
            }
            char *sp = strchr(pair, ' ');
            if (!sp) { free(pair); continue; }
            *sp = '\0';
            a_str = strdup(pair);
            b_str = strdup(sp + 1);
            free(pair);
        } else if (doc.tokens[it].type == K3_JSON_ARRAY) {
            int32_t c0 = doc.tokens[it].first_child;
            int32_t c1 = c0 >= 0 ? doc.tokens[c0].next_sibling : -1;
            if (c0 < 0 || c1 < 0) continue;
            if (!k3_json_string_dup(&doc, c0, &a_str, error, error_size) ||
                !k3_json_string_dup(&doc, c1, &b_str, error, error_size)) {
                free(a_str); free(b_str);
                ling33_tokenizer_destroy(tok);
                k3_json_document_free(&doc);
                return false;
            }
        } else {
            continue;
        }
        size_t ll = 0u, rl = 0u;
        bool ok = a_str && b_str &&
                  decode_gpt2_utf8_to_bytes((const uint8_t *)a_str, strlen(a_str), left_b, sizeof left_b, &ll) &&
                  decode_gpt2_utf8_to_bytes((const uint8_t *)b_str, strlen(b_str), right_b, sizeof right_b, &rl);
        free(a_str);
        free(b_str);
        if (!ok || ll + rl > sizeof comb_b) continue;
        memcpy(comb_b, left_b, ll);
        memcpy(comb_b + ll, right_b, rl);
        uint32_t lid = 0u, rid = 0u, mid = 0u;
        if (vocab_hash_lookup(tok, left_b, ll, &lid) &&
            vocab_hash_lookup(tok, right_b, rl, &rid) &&
            vocab_hash_lookup(tok, comb_b, ll + rl, &mid)) {
            (void)merge_hash_insert(tok, lid, rid, rank, mid);
        }
    }

    k3_json_document_free(&doc);
    if (!compile_pretokenizer(tok, error, error_size)) {
        ling33_tokenizer_destroy(tok);
        return false;
    }
    *out = tok;
    return true;
}

bool ling33_tokenizer_create_file(ling33_tokenizer **out,
                                  const char        *path,
                                  char              *error,
                                  size_t             error_size)
{
    if (!path) return fail(error, error_size, "null tokenizer path");
    FILE *f = fopen(path, "rb");
    if (!f) return fail(error, error_size, "cannot open %s", path);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return fail(error, error_size, "fseek failed"); }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return fail(error, error_size, "empty/bad file"); }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return fail(error, error_size, "OOM reading tokenizer.json"); }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return fail(error, error_size, "short read on tokenizer.json");
    }
    fclose(f);
    buf[sz] = '\0';
    bool ok = ling33_tokenizer_create_json(out, buf, (size_t)sz, true, error, error_size);
    free(buf);
    return ok;
}

bool ling33_tokenizer_create_test(ling33_tokenizer **out, char *error, size_t error_size)
{
    if (!out) return fail(error, error_size, "null out");
    *out = NULL;
    init_gpt2_u2b();
    ling33_tokenizer *tok = (ling33_tokenizer *)calloc(1u, sizeof *tok);
    if (!tok) return fail(error, error_size, "OOM");
    tok->vocab_size = LING33_TOKEN_MAX_ID + 1u;
    tok->pieces     = (ling33_vocab_piece *)calloc(tok->vocab_size, sizeof *tok->pieces);
    tok->vocab_hash = (ling33_vocab_entry *)calloc(LING33_VOCAB_HASH_CAP, sizeof *tok->vocab_hash);
    tok->merge_hash = (ling33_merge_entry *)calloc(LING33_MERGE_HASH_CAP, sizeof *tok->merge_hash);
    if (!tok->pieces || !tok->vocab_hash || !tok->merge_hash) {
        ling33_tokenizer_destroy(tok);
        return fail(error, error_size, "OOM");
    }
    for (uint32_t b = 0u; b < 256u; ++b) {
        uint8_t ch = (uint8_t)b;
        uint32_t off = 0u;
        if (!append_piece_bytes(tok, &ch, 1u, &off) || !vocab_hash_insert(tok, &ch, 1u, b)) {
            ling33_tokenizer_destroy(tok);
            return fail(error, error_size, "OOM");
        }
        tok->pieces[b].offset = off;
        tok->pieces[b].size = 1u;
        tok->byte_ids[b] = b;
    }
    static const struct { uint32_t id; const char *s; bool sp; } kAdded[] = {
        { LING33_TOKEN_BOS,            "<|startoftext|>", true  },
        { LING33_TOKEN_PAD,            "<|endoftext|>",   true  },
        { LING33_TOKEN_EOS,            "<|role_end|>",    true  },
        { LING33_TOKEN_TOOLCALL_OPEN,  "<tool_call>",     false },
        { LING33_TOKEN_TOOLCALL_CLOSE, "</tool_call>",    false },
        { LING33_TOKEN_TOOLRESP_OPEN,  "<tool_response>", false },
        { LING33_TOKEN_TOOLRESP_CLOSE, "</tool_response>",false },
        { LING33_TOKEN_THINK_OPEN,     "<think>",         false },
        { LING33_TOKEN_THINK_CLOSE,    "</think>",        false },
        { LING33_TOKEN_ARGKEY_OPEN,    "<arg_key>",       false },
        { LING33_TOKEN_ARGKEY_CLOSE,   "</arg_key>",      false },
        { LING33_TOKEN_ARGVAL_OPEN,    "<arg_value>",     false },
        { LING33_TOKEN_ARGVAL_CLOSE,   "</arg_value>",    false },
        { LING33_TOKEN_ROLE_OPEN,      "<role>",          true  },
        { LING33_TOKEN_ROLE_CLOSE,     "</role>",         true  },
    };
    for (size_t i = 0u; i < sizeof(kAdded) / sizeof(kAdded[0]); ++i) {
        uint32_t off = 0u;
        size_t len = strlen(kAdded[i].s);
        if (!append_piece_bytes(tok, (const uint8_t *)kAdded[i].s, len, &off)) {
            ling33_tokenizer_destroy(tok);
            return fail(error, error_size, "OOM");
        }
        tok->pieces[kAdded[i].id].offset     = off;
        tok->pieces[kAdded[i].id].size       = (uint32_t)len;
        tok->pieces[kAdded[i].id].is_added   = true;
        tok->pieces[kAdded[i].id].is_special = kAdded[i].sp;
    }
    if (!compile_pretokenizer(tok, error, error_size)) {
        ling33_tokenizer_destroy(tok);
        return false;
    }
    *out = tok;
    return true;
}

void ling33_tokenizer_destroy(ling33_tokenizer *tok)
{
    if (!tok) return;
    if (tok->pre_re) uregex_close(tok->pre_re);
    free(tok->piece_data);
    free(tok->pieces);
    free(tok->vocab_hash);
    free(tok->merge_hash);
    free(tok);
}

uint32_t ling33_tokenizer_vocab_size(const ling33_tokenizer *tok)
{
    return tok ? tok->vocab_size : 0u;
}

/* ---------------- Encode / Decode ---------------- */

static bool encode_bpe_piece(const ling33_tokenizer *tok,
                             const uint8_t          *piece,
                             size_t                  piece_size,
                             ergo_token_buffer      *out,
                             char                   *error,
                             size_t                  error_size)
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
        if (!ids) return fail(error, error_size, "OOM in BPE");
        heap = true;
    }
    size_t n = piece_size;
    for (size_t i = 0u; i < n; ++i) ids[i] = tok->byte_ids[piece[i]];

    while (n > 1u) {
        uint32_t best_rank = UINT32_MAX, best_merged = 0u;
        size_t best_pos = 0u;
        for (size_t i = 0u; i + 1u < n; ++i) {
            uint32_t rk = 0u, mg = 0u;
            if (merge_hash_lookup(tok, ids[i], ids[i + 1u], &rk, &mg) && rk < best_rank) {
                best_rank = rk;
                best_merged = mg;
                best_pos = i;
            }
        }
        if (best_rank == UINT32_MAX) break;
        ids[best_pos] = best_merged;
        if (best_pos + 2u < n) memmove(ids + best_pos + 1u, ids + best_pos + 2u, (n - best_pos - 2u) * sizeof *ids);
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

bool ling33_tokenizer_encode(const ling33_tokenizer *tok,
                             const char             *text,
                             size_t                  text_size,
                             ergo_token_buffer      *out,
                             char                   *error,
                             size_t                  error_size)
{
    if (!tok || !out) return fail(error, error_size, "invalid encode args");
    if (!text || text_size == 0u) return true;

    char *norm_buf = NULL;
    size_t norm_len = 0u;
    if (!normalize_nfc_utf8(text, text_size, &norm_buf, &norm_len, error, error_size)) return false;
    const char *src = norm_buf ? norm_buf : text;
    const size_t slen = norm_buf ? norm_len : text_size;

    UErrorCode uerr = U_ZERO_ERROR;
    URegularExpression *re = uregex_clone(tok->pre_re, &uerr);
    if (U_FAILURE(uerr) || !re) {
        free(norm_buf);
        return fail(error, error_size, "uregex_clone failed: %s", u_errorName(uerr));
    }
    UText subj = UTEXT_INITIALIZER;
    if (!utext_openUTF8(&subj, src, (int64_t)slen, &uerr) || U_FAILURE(uerr)) {
        uregex_close(re);
        free(norm_buf);
        return fail(error, error_size, "utext_openUTF8 failed");
    }
    uregex_setUText(re, &subj, &uerr);
    if (U_FAILURE(uerr)) {
        utext_close(&subj);
        uregex_close(re);
        free(norm_buf);
        return fail(error, error_size, "uregex_setUText failed");
    }

    bool ok = true;
    int64_t consumed = 0;
    while (ok && uregex_findNext(re, &uerr)) {
        const int64_t m0 = uregex_start64(re, 0, &uerr);
        const int64_t m1 = uregex_end64(re, 0, &uerr);
        if (U_FAILURE(uerr) || m0 < consumed || m1 <= m0 || m1 > (int64_t)slen) {
            ok = fail(error, error_size, "ICU regex bounds invalid");
            break;
        }
        if (m0 > consumed) {
            ok = encode_bpe_piece(tok, (const uint8_t *)(src + consumed), (size_t)(m0 - consumed), out, error, error_size);
        }
        if (ok) {
            ok = encode_bpe_piece(tok, (const uint8_t *)(src + m0), (size_t)(m1 - m0), out, error, error_size);
        }
        consumed = m1;
    }
    if (ok && U_FAILURE(uerr)) ok = fail(error, error_size, "uregex_findNext failed");
    if (ok && consumed < (int64_t)slen) {
        ok = encode_bpe_piece(tok, (const uint8_t *)(src + consumed), slen - (size_t)consumed, out, error, error_size);
    }

    utext_close(&subj);
    uregex_close(re);
    free(norm_buf);
    return ok;
}

bool ling33_tokenizer_piece(const ling33_tokenizer *tok,
                            uint32_t                id,
                            const uint8_t         **bytes,
                            size_t                 *size,
                            bool                   *is_special)
{
    if (!tok || id >= tok->vocab_size || !bytes || !size) return false;
    *bytes = tok->piece_data + tok->pieces[id].offset;
    *size  = tok->pieces[id].size;
    if (is_special) *is_special = tok->pieces[id].is_special;
    return true;
}

bool ling33_tokenizer_decode(const ling33_tokenizer *tok,
                             const uint32_t         *ids,
                             size_t                  count,
                             bool                    skip_special,
                             char                  **text,
                             size_t                 *text_size)
{
    if (!tok || !text) return false;
    size_t total = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool sp = false;
        if (!ling33_tokenizer_piece(tok, ids[i], &b, &sz, &sp)) return false;
        if (skip_special && sp) continue;
        total += sz;
    }
    char *buf = (char *)malloc(total + 1u);
    if (!buf) return false;
    size_t pos = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool sp = false;
        (void)ling33_tokenizer_piece(tok, ids[i], &b, &sz, &sp);
        if (skip_special && sp) continue;
        if (sz > 0u) memcpy(buf + pos, b, sz);
        pos += sz;
    }
    buf[pos] = '\0';
    *text = buf;
    if (text_size) *text_size = pos;
    return true;
}

/* ---------------- Official Bailing V3 Chat Template Renderer ---------------- */

static bool push_id(ergo_token_buffer *out, uint32_t id, char *err, size_t esz)
{
    return ergo_token_buffer_push(out, id) ? true : fail(err, esz, "OOM pushing token id");
}

static bool push_lit(const ling33_tokenizer *tok, ergo_token_buffer *out, const char *s, char *err, size_t esz)
{
    return ling33_tokenizer_encode(tok, s, strlen(s), out, err, esz);
}

bool ling33_tokenizer_render_chat(const ling33_tokenizer    *tok,
                                  const ling33_chat_message *messages,
                                  size_t                     message_count,
                                  const ling33_chat_options *opts,
                                  ergo_token_buffer         *out,
                                  char                      *error,
                                  size_t                     error_size)
{
    if (!tok || !messages || message_count == 0u || !out) {
        return fail(error, error_size, "invalid render_chat args");
    }
    const bool enable_thinking       = opts ? opts->enable_thinking : true;
    const bool preserve_thinking     = opts ? opts->preserve_thinking : true;
    const bool add_generation_prompt = opts ? opts->add_generation_prompt : true;
    const char *think_instr = enable_thinking ? "detailed thinking on" : "detailed thinking off";

    /* System header: <role>SYSTEM</role>[system_content\n]detailed thinking on|off<|role_end|> */
    if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
        !push_lit(tok, out, "SYSTEM", error, error_size) ||
        !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size)) {
        return false;
    }
    bool has_think_instr = false;
    size_t start_idx = 0u;
    if (messages[0].role && strcmp(messages[0].role, "system") == 0) {
        start_idx = 1u;
        const char *sc = messages[0].content ? messages[0].content : "";
        const size_t sl = messages[0].content ? messages[0].content_size : 0u;
        if (sl > 0u) {
            if (strstr(sc, "detailed thinking on") || strstr(sc, "detailed thinking off")) {
                has_think_instr = true;
            }
            if (!ling33_tokenizer_encode(tok, sc, sl, out, error, error_size)) return false;
            if (!has_think_instr && sc[sl - 1u] != '\n') {
                if (!push_lit(tok, out, "\n", error, error_size)) return false;
            }
        }
    }
    if (!has_think_instr && !push_lit(tok, out, think_instr, error, error_size)) return false;
    if (!push_id(out, LING33_TOKEN_EOS, error, error_size)) return false;

    for (size_t i = start_idx; i < message_count; ++i) {
        const ling33_chat_message *m = &messages[i];
        const char *role = m->role ? m->role : "user";
        const char *c = m->content ? m->content : "";
        const size_t cl = m->content ? m->content_size : 0u;

        if (strcmp(role, "user") == 0) {
            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, "HUMAN", error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
                !ling33_tokenizer_encode(tok, c, cl, out, error, error_size) ||
                !push_id(out, LING33_TOKEN_EOS, error, error_size)) {
                return false;
            }
        } else if (strcmp(role, "assistant") == 0) {
            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, "ASSISTANT", error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
                !push_lit(tok, out, "\n", error, error_size) ||
                !push_id(out, LING33_TOKEN_THINK_OPEN, error, error_size)) {
                return false;
            }
            if (preserve_thinking && m->reasoning_content && m->reasoning_size > 0u) {
                if (!ling33_tokenizer_encode(tok, m->reasoning_content, m->reasoning_size, out, error, error_size)) {
                    return false;
                }
            }
            if (!push_id(out, LING33_TOKEN_THINK_CLOSE, error, error_size) ||
                !ling33_tokenizer_encode(tok, c, cl, out, error, error_size) ||
                !push_id(out, LING33_TOKEN_EOS, error, error_size)) {
                return false;
            }
        } else if (strcmp(role, "tool") == 0) {
            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, "OBSERVATION", error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
                !push_lit(tok, out, "\n", error, error_size) ||
                !push_id(out, LING33_TOKEN_TOOLRESP_OPEN, error, error_size) ||
                !push_lit(tok, out, "\n", error, error_size) ||
                !ling33_tokenizer_encode(tok, c, cl, out, error, error_size) ||
                !push_lit(tok, out, "\n", error, error_size) ||
                !push_id(out, LING33_TOKEN_TOOLRESP_CLOSE, error, error_size) ||
                !push_id(out, LING33_TOKEN_EOS, error, error_size)) {
                return false;
            }
        } else {
            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, role, error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
                !ling33_tokenizer_encode(tok, c, cl, out, error, error_size) ||
                !push_id(out, LING33_TOKEN_EOS, error, error_size)) {
                return false;
            }
        }
    }

    if (add_generation_prompt) {
        if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
            !push_lit(tok, out, "ASSISTANT", error, error_size) ||
            !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
            !push_lit(tok, out, "\n", error, error_size) ||
            !push_id(out, LING33_TOKEN_THINK_OPEN, error, error_size)) {
            return false;
        }
        if (!enable_thinking && !push_id(out, LING33_TOKEN_THINK_CLOSE, error, error_size)) {
            return false;
        }
    }
    return true;
}

/* ---------------- OpenAI Chat Renderer (tools + tool_calls + batched observations) ---------------- */

typedef struct {
    char  *data;
    size_t size;
    size_t cap;
} ling33_sbuf;

static void sbuf_free(ling33_sbuf *b)
{
    free(b->data);
    b->data = NULL;
    b->size = 0u;
    b->cap = 0u;
}

static bool sbuf_append(ling33_sbuf *b, const char *s, size_t n)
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

static bool sbuf_append_cstr(ling33_sbuf *b, const char *s)
{
    return sbuf_append(b, s, strlen(s));
}

static bool sbuf_append_py_json(ling33_sbuf            *b,
                                const k3_json_document *doc,
                                int32_t                 tok_idx,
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
                if (!sbuf_append_py_json(b, doc, c, error, error_size)) return false;
            }
            return sbuf_append(b, "]", 1u);
        }
        case K3_JSON_OBJECT: {
            if (!sbuf_append(b, "{", 1u)) return false;
            bool first = true;
            for (int32_t k = t->first_child; k >= 0; ) {
                const int32_t v = doc->tokens[k].next_sibling;
                if (v < 0) return fail(error, error_size, "malformed JSON object");
                if (!first && !sbuf_append(b, ", ", 2u)) return false;
                first = false;
                if (!sbuf_append_py_json(b, doc, k, error, error_size)) return false;
                if (!sbuf_append(b, ": ", 2u)) return false;
                if (!sbuf_append_py_json(b, doc, v, error, error_size)) return false;
                k = doc->tokens[v].next_sibling;
            }
            return sbuf_append(b, "}", 1u);
        }
        default:
            return fail(error, error_size, "unknown JSON token type");
    }
}

void ling33_openai_chat_options_init(ling33_openai_chat_options *opts)
{
    if (!opts) return;
    memset(opts, 0, sizeof *opts);
    opts->enable_thinking       = true;
    opts->preserve_thinking     = true;
    opts->add_generation_prompt = true;
}

static bool emit_openai_tools_block(const ling33_tokenizer *tok,
                                    const char             *tools_json,
                                    ergo_token_buffer      *out,
                                    bool                   *out_had_tools,
                                    char                   *error,
                                    size_t                  error_size)
{
    *out_had_tools = false;
    if (!tools_json || tools_json[0] == '\0') return true;
    k3_json_document doc;
    if (!k3_json_parse(&doc, tools_json, strlen(tools_json), error, error_size)) return false;
    if (doc.tokens[doc.root].type != K3_JSON_ARRAY) {
        k3_json_document_free(&doc);
        return fail(error, error_size, "tools_json must be a JSON array");
    }
    if (doc.tokens[doc.root].first_child < 0) {
        k3_json_document_free(&doc);
        return true;
    }
    ling33_sbuf sb = { NULL, 0u, 0u };
    bool ok = sbuf_append_cstr(&sb,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for (int32_t it = doc.tokens[doc.root].first_child; it >= 0 && ok; it = doc.tokens[it].next_sibling) {
        ok = sbuf_append(&sb, "\n", 1u) && sbuf_append_py_json(&sb, &doc, it, error, error_size);
    }
    k3_json_document_free(&doc);
    if (ok) {
        ok = sbuf_append_cstr(&sb,
            "\n</tools>\n\nIf none of the functions can be used, point it out. "
            "If the given question lacks the parameters required by the function, also point it out.\n"
            "If you need to use a function, for each function call, output the function name and arguments "
            "within the following XML format:\n");
    }
    if (ok) ok = ling33_tokenizer_encode(tok, sb.data, sb.size, out, error, error_size);
    sbuf_free(&sb);
    if (!ok) return false;
    /* Emit structural XML tag examples using exact token IDs matching chat_template.jinja. */
    if (!push_id(out, LING33_TOKEN_TOOLCALL_OPEN, error, error_size) ||
        !push_lit(tok, out, "{function-name}\n", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGKEY_OPEN, error, error_size) ||
        !push_lit(tok, out, "{arg-key-1}", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGKEY_CLOSE, error, error_size) ||
        !push_lit(tok, out, "\n", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGVAL_OPEN, error, error_size) ||
        !push_lit(tok, out, "{arg-value-1}", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGVAL_CLOSE, error, error_size) ||
        !push_lit(tok, out, "\n", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGKEY_OPEN, error, error_size) ||
        !push_lit(tok, out, "{arg-key-2}", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGKEY_CLOSE, error, error_size) ||
        !push_lit(tok, out, "\n", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGVAL_OPEN, error, error_size) ||
        !push_lit(tok, out, "{arg-value-2}", error, error_size) ||
        !push_id(out, LING33_TOKEN_ARGVAL_CLOSE, error, error_size) ||
        !push_lit(tok, out, "\n...\n", error, error_size) ||
        !push_id(out, LING33_TOKEN_TOOLCALL_CLOSE, error, error_size) ||
        !push_lit(tok, out, "\n", error, error_size)) {
        return false;
    }
    *out_had_tools = true;
    return true;
}

static bool emit_assistant_tool_call(const ling33_tokenizer    *tok,
                                     const ergo_chat_tool_call *tc,
                                     ergo_token_buffer         *out,
                                     char                      *error,
                                     size_t                     error_size)
{
    const char *name = (tc && tc->name) ? tc->name : "";
    if (!push_id(out, LING33_TOKEN_TOOLCALL_OPEN, error, error_size) ||
        !ling33_tokenizer_encode(tok, name, strlen(name), out, error, error_size)) {
        return false;
    }
    if (tc && tc->arguments && tc->arguments[0] != '\0') {
        k3_json_document adoc;
        memset(&adoc, 0, sizeof adoc);
        if (!k3_json_parse(&adoc, tc->arguments, strlen(tc->arguments), error, error_size)) {
            k3_json_document_free(&adoc);
            return fail(error, error_size, "assistant tool arguments must be a valid JSON object");
        }
        if (adoc.root < 0 || adoc.tokens[adoc.root].type != K3_JSON_OBJECT) {
            k3_json_document_free(&adoc);
            return fail(error, error_size, "assistant tool arguments must be a JSON object");
        }
        for (int32_t k = adoc.tokens[adoc.root].first_child; k >= 0; ) {
            const int32_t v = adoc.tokens[k].next_sibling;
            if (v < 0) break;
            char *kstr = NULL;
            if (!k3_json_string_dup(&adoc, k, &kstr, error, error_size)) {
                k3_json_document_free(&adoc);
                return false;
            }
            bool ok = push_lit(tok, out, "\n", error, error_size) &&
                      push_id(out, LING33_TOKEN_ARGKEY_OPEN, error, error_size) &&
                      ling33_tokenizer_encode(tok, kstr, strlen(kstr), out, error, error_size) &&
                      push_id(out, LING33_TOKEN_ARGKEY_CLOSE, error, error_size) &&
                      push_lit(tok, out, "\n", error, error_size) &&
                      push_id(out, LING33_TOKEN_ARGVAL_OPEN, error, error_size);
            free(kstr);
            if (!ok) { k3_json_document_free(&adoc); return false; }

            if (adoc.tokens[v].type == K3_JSON_STRING) {
                char *vstr = NULL;
                if (!k3_json_string_dup(&adoc, v, &vstr, error, error_size)) {
                    k3_json_document_free(&adoc);
                    return false;
                }
                ok = ling33_tokenizer_encode(tok, vstr, strlen(vstr), out, error, error_size);
                free(vstr);
            } else {
                ling33_sbuf vsb = { NULL, 0u, 0u };
                ok = sbuf_append_py_json(&vsb, &adoc, v, error, error_size) &&
                     ling33_tokenizer_encode(tok, vsb.data ? vsb.data : "", vsb.size, out, error, error_size);
                sbuf_free(&vsb);
            }
            if (!ok || !push_id(out, LING33_TOKEN_ARGVAL_CLOSE, error, error_size)) {
                k3_json_document_free(&adoc);
                return false;
            }
            k = adoc.tokens[v].next_sibling;
        }
        k3_json_document_free(&adoc);
    }
    return push_lit(tok, out, "\n", error, error_size) &&
           push_id(out, LING33_TOKEN_TOOLCALL_CLOSE, error, error_size);
}

bool ling33_chat_render_openai(const ling33_tokenizer           *tok,
                               const ergo_chat_message          *messages,
                               size_t                            message_count,
                               const ling33_openai_chat_options *opts,
                               ergo_token_buffer                *out,
                               char                             *error,
                               size_t                            error_size)
{
    if (!tok || !messages || message_count == 0u || !out) {
        return fail(error, error_size, "invalid ling33_chat_render_openai args");
    }
    const bool enable_thinking       = opts ? opts->enable_thinking : true;
    const bool preserve_thinking     = opts ? opts->preserve_thinking : true;
    const bool add_generation_prompt = opts ? opts->add_generation_prompt : true;
    const char *tools_json           = opts ? opts->tools_json : NULL;
    const char *think_instr          = enable_thinking ? "detailed thinking on" : "detailed thinking off";

    /* Find last real user query for preserve_thinking == false fallback */
    size_t last_query_idx = message_count - 1u;
    for (size_t k = message_count; k > 0u; --k) {
        const size_t idx = k - 1u;
        if (messages[idx].role == ERGO_ROLE_USER) {
            /* Bailing V3 treats user-wrapped <tool_response>...</tool_response> as part of the active query. */
            static const char kTrBegin[] = "<tool_response>";
            static const char kTrEnd[]   = "</tool_response>";
            const char *text = messages[idx].content ? messages[idx].content : "";
            const size_t n = strlen(text);
            if (n >= (sizeof(kTrBegin) - 1u) + (sizeof(kTrEnd) - 1u) &&
                memcmp(text, kTrBegin, sizeof(kTrBegin) - 1u) == 0 &&
                memcmp(text + n - (sizeof(kTrEnd) - 1u), kTrEnd, sizeof(kTrEnd) - 1u) == 0) {
                continue;
            }
            last_query_idx = idx;
            break;
        }
    }

    /* System header */
    if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
        !push_lit(tok, out, "SYSTEM", error, error_size) ||
        !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size)) {
        return false;
    }

    bool has_think_instr = false;
    size_t start_idx = 0u;
    const bool has_tools_input = (tools_json && tools_json[0] != '\0' && strcmp(tools_json, "[]") != 0);
    if (messages[0].role == ERGO_ROLE_SYSTEM || messages[0].role == ERGO_ROLE_DEVELOPER) {
        start_idx = 1u;
        const char *sc = messages[0].content ? messages[0].content : "";
        const size_t sl = strlen(sc);
        if (sl > 0u) {
            if (strstr(sc, "detailed thinking on") || strstr(sc, "detailed thinking off")) {
                has_think_instr = true;
            }
            if (!ling33_tokenizer_encode(tok, sc, sl, out, error, error_size)) return false;
            if ((has_tools_input || !has_think_instr) && sc[sl - 1u] != '\n') {
                if (!push_lit(tok, out, "\n", error, error_size)) return false;
            }
        }
    }
    bool emitted_tools = false;
    if (has_tools_input && !emit_openai_tools_block(tok, tools_json, out, &emitted_tools, error, error_size)) {
        return false;
    }
    (void)emitted_tools;
    if (!has_think_instr && !push_lit(tok, out, think_instr, error, error_size)) return false;
    if (!push_id(out, LING33_TOKEN_EOS, error, error_size)) return false;

    for (size_t i = start_idx; i < message_count; ++i) {
        const ergo_chat_message *m = &messages[i];
        const char *c = m->content ? m->content : "";
        const size_t cl = strlen(c);

        if (m->role == ERGO_ROLE_USER) {
            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, "HUMAN", error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
                !ling33_tokenizer_encode(tok, c, cl, out, error, error_size) ||
                !push_id(out, LING33_TOKEN_EOS, error, error_size)) {
                return false;
            }
        } else if (m->role == ERGO_ROLE_SYSTEM || m->role == ERGO_ROLE_DEVELOPER) {
            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, "SYSTEM", error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
                !ling33_tokenizer_encode(tok, c, cl, out, error, error_size) ||
                !push_id(out, LING33_TOKEN_EOS, error, error_size)) {
                return false;
            }
        } else if (m->role == ERGO_ROLE_ASSISTANT) {
            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, "ASSISTANT", error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
                !push_lit(tok, out, "\n", error, error_size) ||
                !push_id(out, LING33_TOKEN_THINK_OPEN, error, error_size)) {
                return false;
            }
            const char *rc = m->reasoning ? m->reasoning : "";
            size_t rl = strlen(rc);
            const char *c_use = c;
            size_t cl_use = cl;
            /* Bailing V3 falls back to inline <think>...</think> reasoning only when
             * explicit reasoning_content is absent; split before applying preserve_thinking. */
            if (rl == 0u) {
                const char *close = strstr(c, "</think>");
                if (close) {
                    rc = c;
                    const char *open = NULL;
                    while ((open = strstr(rc, "<think>")) != NULL && open < close) {
                        rc = open + 7u;
                    }
                    rl = (size_t)(close - rc);
                    while (rl > 0u && rc[rl - 1u] == '\n') --rl;
                    while (rl > 0u && rc[0] == '\n') { ++rc; --rl; }
                    c_use = close + 8u;
                    while ((close = strstr(c_use, "</think>")) != NULL) {
                        c_use = close + 8u;
                    }
                    while (*c_use == '\n') ++c_use;
                    cl_use = strlen(c_use);
                }
            }
            if (m->tool_call_count > 0u) {
                while (cl_use > 0u && c_use[cl_use - 1u] == '\n') --cl_use;
            }
            const bool keep_r = (preserve_thinking || i > last_query_idx) && rl > 0u;
            if (keep_r) {
                while (rl > 0u && rc[0] == '\n') { rc++; rl--; }
                while (rl > 0u && rc[rl - 1u] == '\n') rl--;
                if (rl > 0u && !ling33_tokenizer_encode(tok, rc, rl, out, error, error_size)) return false;
                while (cl_use > 0u && c_use[0] == '\n') { c_use++; cl_use--; }
            }
            if (!push_id(out, LING33_TOKEN_THINK_CLOSE, error, error_size) ||
                (cl_use > 0u && !ling33_tokenizer_encode(tok, c_use, cl_use, out, error, error_size))) {
                return false;
            }
            for (size_t ti = 0u; ti < m->tool_call_count; ++ti) {
                if ((ti == 0u && cl_use > 0u) || ti > 0u) {
                    if (!push_lit(tok, out, "\n", error, error_size)) return false;
                }
                if (!emit_assistant_tool_call(tok, &m->tool_calls[ti], out, error, error_size)) return false;
            }
            if (!push_id(out, LING33_TOKEN_EOS, error, error_size)) return false;
        } else if (m->role == ERGO_ROLE_TOOL || m->role == ERGO_ROLE_FUNCTION) {
            /* Batch consecutive tool responses under one <role>OBSERVATION</role>. */
            const size_t batch_start = i;
            size_t batch_end = i + 1u;
            while (batch_end < message_count &&
                   (messages[batch_end].role == ERGO_ROLE_TOOL || messages[batch_end].role == ERGO_ROLE_FUNCTION)) {
                batch_end++;
            }
            const size_t bcount = batch_end - batch_start;
            size_t *order = (size_t *)malloc(bcount * sizeof *order);
            if (!order) return fail(error, error_size, "OOM ordering tool responses");
            for (size_t j = 0u; j < bcount; ++j) order[j] = batch_start + j;

            /* Align response order with immediately preceding assistant tool_calls by ID if 1:1 matched. */
            if (bcount > 1u && batch_start > 0u &&
                messages[batch_start - 1u].role == ERGO_ROLE_ASSISTANT &&
                messages[batch_start - 1u].tool_call_count == bcount) {
                const ergo_chat_message *prev = &messages[batch_start - 1u];
                size_t *mapped = (size_t *)malloc(bcount * sizeof *mapped);
                bool valid = (mapped != NULL);
                for (size_t j = 0u; j < bcount && valid; ++j) {
                    const char *cid = prev->tool_calls[j].id;
                    if (!cid || !cid[0]) { valid = false; break; }
                    size_t matches = 0u, found_idx = 0u;
                    for (size_t k = 0u; k < bcount; ++k) {
                        const char *rid = messages[batch_start + k].tool_call_id;
                        if (rid && strcmp(cid, rid) == 0) { found_idx = batch_start + k; matches++; }
                    }
                    if (matches != 1u) { valid = false; break; }
                    /* A response cannot satisfy two calls; keep input order on duplicate call IDs. */
                    for (size_t k = 0u; k < j; ++k) {
                        if (mapped[k] == found_idx) { valid = false; break; }
                    }
                    if (!valid) break;
                    mapped[j] = found_idx;
                }
                if (valid) memcpy(order, mapped, bcount * sizeof *order);
                free(mapped);
            }

            if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
                !push_lit(tok, out, "OBSERVATION", error, error_size) ||
                !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size)) {
                free(order);
                return false;
            }
            for (size_t j = 0u; j < bcount; ++j) {
                const char *tc_txt = messages[order[j]].content ? messages[order[j]].content : "";
                if (!push_lit(tok, out, "\n", error, error_size) ||
                    !push_id(out, LING33_TOKEN_TOOLRESP_OPEN, error, error_size) ||
                    !push_lit(tok, out, "\n", error, error_size) ||
                    !ling33_tokenizer_encode(tok, tc_txt, strlen(tc_txt), out, error, error_size) ||
                    !push_lit(tok, out, "\n", error, error_size) ||
                    !push_id(out, LING33_TOKEN_TOOLRESP_CLOSE, error, error_size)) {
                    free(order);
                    return false;
                }
            }
            free(order);
            if (!push_id(out, LING33_TOKEN_EOS, error, error_size)) return false;
            i = batch_end - 1u;
        }
    }

    if (add_generation_prompt) {
        if (!push_id(out, LING33_TOKEN_ROLE_OPEN, error, error_size) ||
            !push_lit(tok, out, "ASSISTANT", error, error_size) ||
            !push_id(out, LING33_TOKEN_ROLE_CLOSE, error, error_size) ||
            !push_lit(tok, out, "\n", error, error_size) ||
            !push_id(out, LING33_TOKEN_THINK_OPEN, error, error_size)) {
            return false;
        }
        if (!enable_thinking && !push_id(out, LING33_TOKEN_THINK_CLOSE, error, error_size)) {
            return false;
        }
    }
    return true;
}

/* ---------------- Incremental Token-Aware Stream Parser ---------------- */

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
    hold += incomplete_utf8_tail(*pending, emit_cand);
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

static bool sp_name_is_allowed(const ling33_stream_parser *p, const char *name)
{
    if (!p->allowed_tool_names || p->allowed_tool_count == 0u) return true;
    for (size_t i = 0u; i < p->allowed_tool_count; ++i) {
        if (p->allowed_tool_names[i] && strcmp(p->allowed_tool_names[i], name) == 0) return true;
    }
    return false;
}

static bool sp_decode_range(const ling33_tokenizer *tok, const uint32_t *ids, size_t n, ling33_sbuf *out)
{
    for (size_t i = 0u; i < n; ++i) {
        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool sp = false;
        if (!ling33_tokenizer_piece(tok, ids[i], &b, &sz, &sp)) continue;
        if (!sbuf_append(out, (const char *)b, sz)) return false;
    }
    return true;
}

static void sp_trim_ws(const char **s, size_t *len)
{
    while (*len > 0u && isspace((unsigned char)(*s)[0])) { (*s)++; (*len)--; }
    while (*len > 0u && isspace((unsigned char)(*s)[*len - 1u])) { (*len)--; }
}

/* Locate parameters.properties object for `name` (supports both OpenAI wrapped
 * {"type":"function","function":{...}} and flat {"name":...,"parameters":...}). */
static int32_t sp_tool_properties(const k3_json_document *doc, const char *name)
{
    if (!doc || doc->root < 0 || doc->tokens[doc->root].type != K3_JSON_ARRAY) return -1;
    for (int32_t i = doc->tokens[doc->root].first_child; i >= 0; i = doc->tokens[i].next_sibling) {
        if (doc->tokens[i].type != K3_JSON_OBJECT) continue;
        const int32_t fn = k3_json_object_get(doc, i, "function");
        const int32_t parent = (fn >= 0 && doc->tokens[fn].type == K3_JSON_OBJECT) ? fn : i;
        const int32_t n = k3_json_object_get(doc, parent, "name");
        if (n < 0 || doc->tokens[n].type != K3_JSON_STRING || !k3_json_string_equal(doc, n, name)) continue;
        const int32_t params = k3_json_object_get(doc, parent, "parameters");
        if (params < 0 || doc->tokens[params].type != K3_JSON_OBJECT) return -1;
        const int32_t props = k3_json_object_get(doc, params, "properties");
        return (props >= 0 && doc->tokens[props].type == K3_JSON_OBJECT) ? props : -1;
    }
    return -1;
}

/* Recognize direct "string" types and simple string/null unions (type array, anyOf, oneOf).
 * Mixed non-string unions retain JSON literal inference; bare `null` stays JSON null when permitted. */
static bool sp_prop_declares_string(const k3_json_document *doc, int32_t prop_tok,
                                    const char *value, size_t len)
{
    if (!doc || prop_tok < 0 || doc->tokens[prop_tok].type != K3_JSON_OBJECT) return false;
    const int32_t type = k3_json_object_get(doc, prop_tok, "type");
    if (type >= 0 && doc->tokens[type].type == K3_JSON_STRING) {
        return k3_json_string_equal(doc, type, "string");
    }

    int32_t list = -1;
    bool from_type_arr = false;
    if (type >= 0 && doc->tokens[type].type == K3_JSON_ARRAY) {
        list = type;
        from_type_arr = true;
    } else if (type < 0) {
        list = k3_json_object_get(doc, prop_tok, "anyOf");
        if (list < 0) list = k3_json_object_get(doc, prop_tok, "oneOf");
    }
    if (list < 0 || doc->tokens[list].type != K3_JSON_ARRAY) return false;

    bool string_ok = false, null_ok = false;
    for (int32_t i = doc->tokens[list].first_child; i >= 0; i = doc->tokens[i].next_sibling) {
        int32_t t = -1;
        if (from_type_arr) {
            t = i;
        } else {
            if (doc->tokens[i].type != K3_JSON_OBJECT) return false;
            t = k3_json_object_get(doc, i, "type");
        }
        if (t < 0 || doc->tokens[t].type != K3_JSON_STRING) return false;
        if (k3_json_string_equal(doc, t, "string")) string_ok = true;
        else if (k3_json_string_equal(doc, t, "null")) null_ok = true;
        else return false;
    }
    sp_trim_ws(&value, &len);
    return string_ok && !(null_ok && len == 4u && memcmp(value, "null", 4u) == 0);
}

static bool sp_commit_one_tool_call(ling33_stream_parser *p, char *error, size_t error_size)
{
    const uint32_t *ids = p->tool_toks;
    const size_t n = p->tool_tok_count;
    size_t i = 0u;

    /* Function name precedes the first <arg_key> (or fills the entire block if 0 args). */
    while (i < n && ids[i] != LING33_TOKEN_ARGKEY_OPEN) ++i;
    ling33_sbuf name_sb = { NULL, 0u, 0u };
    if (!sp_decode_range(p->tok, ids, i, &name_sb)) {
        sbuf_free(&name_sb);
        return fail(error, error_size, "OOM decoding tool name");
    }
    const char *ns = name_sb.data ? name_sb.data : "";
    size_t nl = name_sb.size;
    sp_trim_ws(&ns, &nl);
    char *fn_name = (char *)malloc(nl + 1u);
    if (!fn_name) { sbuf_free(&name_sb); return fail(error, error_size, "OOM"); }
    memcpy(fn_name, ns, nl);
    fn_name[nl] = '\0';
    sbuf_free(&name_sb);

    k3_json_document schema;
    memset(&schema, 0, sizeof schema);
    bool have_schema = false;
    if (p->tools_json && p->tools_json[0] != '\0') {
        if (!k3_json_parse(&schema, p->tools_json, strlen(p->tools_json), error, error_size)) {
            free(fn_name);
            return false;
        }
        have_schema = true;
    }
    const int32_t properties = have_schema ? sp_tool_properties(&schema, fn_name) : -1;

    ling33_sbuf args_sb = { NULL, 0u, 0u };
    bool ok = sbuf_append(&args_sb, "{", 1u);
    bool first_arg = true;
    bool well_formed = (nl > 0u);

    while (i < n && ok) {
        if (ids[i] != LING33_TOKEN_ARGKEY_OPEN) { ++i; continue; }
        ++i;
        size_t ks = i;
        while (i < n && ids[i] != LING33_TOKEN_ARGKEY_CLOSE) ++i;
        if (i >= n) { well_formed = false; break; }
        ling33_sbuf key_sb = { NULL, 0u, 0u };
        if (!sp_decode_range(p->tok, ids + ks, i - ks, &key_sb)) { sbuf_free(&key_sb); ok = false; break; }
        ++i; /* skip ARGKEY_CLOSE */
        /* Skip optional whitespace/newline tokens between </arg_key> and <arg_value>. */
        while (i < n && ids[i] != LING33_TOKEN_ARGVAL_OPEN && ids[i] != LING33_TOKEN_ARGKEY_OPEN) ++i;
        if (i >= n || ids[i] != LING33_TOKEN_ARGVAL_OPEN) { sbuf_free(&key_sb); well_formed = false; break; }
        ++i; /* skip ARGVAL_OPEN */
        size_t vs = i;
        while (i < n && ids[i] != LING33_TOKEN_ARGVAL_CLOSE) ++i;
        if (i >= n) { sbuf_free(&key_sb); well_formed = false; break; }
        ling33_sbuf val_sb = { NULL, 0u, 0u };
        if (!sp_decode_range(p->tok, ids + vs, i - vs, &val_sb)) {
            sbuf_free(&key_sb); sbuf_free(&val_sb); ok = false; break;
        }
        ++i; /* skip ARGVAL_CLOSE */

        if (!first_arg) ok = sbuf_append(&args_sb, ",", 1u);
        first_arg = false;

        char *esc_k = NULL;
        size_t esc_k_len = 0u;
        if (ok) ok = k3_json_escape(key_sb.data ? key_sb.data : "", key_sb.size, &esc_k, &esc_k_len, error, error_size);
        if (ok) ok = sbuf_append(&args_sb, esc_k, esc_k_len) && sbuf_append(&args_sb, ":", 1u);
        free(esc_k);

        const char *vr = val_sb.data ? val_sb.data : "";
        size_t vl = val_sb.size;
        bool emitted_val = false;
        const int32_t prop = (properties >= 0)
            ? k3_json_object_get(&schema, properties, key_sb.data ? key_sb.data : "")
            : -1;
        const bool as_string = sp_prop_declares_string(&schema, prop, vr, vl);
        if (ok && vl > 0u && !as_string) {
            k3_json_document vdoc;
            char vtmp[64];
            if (k3_json_parse(&vdoc, vr, vl, vtmp, sizeof vtmp)) {
                const k3_json_type vt = vdoc.tokens[vdoc.root].type;
                if (vt == K3_JSON_NUMBER || vt == K3_JSON_TRUE || vt == K3_JSON_FALSE ||
                    vt == K3_JSON_NULL || vt == K3_JSON_OBJECT || vt == K3_JSON_ARRAY) {
                    const char *ts = vr;
                    size_t tl = vl;
                    sp_trim_ws(&ts, &tl);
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

    if (ok) ok = sbuf_append(&args_sb, "}", 1u);

    if (ok && well_formed && sp_name_is_allowed(p, fn_name)) {
        ling33_sbuf entry_sb = { NULL, 0u, 0u };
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
            }
        } else {
            sbuf_free(&entry_sb);
        }
    }
    if (have_schema) k3_json_document_free(&schema);
    free(fn_name);
    sbuf_free(&args_sb);
    p->tool_tok_count = 0u;
    return ok;
}

static void sp_fill_delta(ling33_stream_parser *p, ling33_stream_delta *d)
{
    if (!d) return;
    memset(d, 0, sizeof *d);
    if (p->reasoning_size > p->reasoning_emitted) {
        d->reasoning_delta     = p->reasoning + p->reasoning_emitted;
        d->reasoning_delta_len = p->reasoning_size - p->reasoning_emitted;
        p->reasoning_emitted   = p->reasoning_size;
    }
    if (p->content_size > p->content_emitted) {
        d->content_delta     = p->content + p->content_emitted;
        d->content_delta_len = p->content_size - p->content_emitted;
        p->content_emitted   = p->content_size;
    }
    if (p->tool_call_count > p->tool_calls_emitted) {
        d->tool_calls_delta       = (const char *const *)(p->tool_call_jsons + p->tool_calls_emitted);
        d->tool_calls_delta_count = p->tool_call_count - p->tool_calls_emitted;
        p->tool_calls_emitted     = p->tool_call_count;
    }
}

bool ling33_stream_parser_init(ling33_stream_parser   *p,
                               const ling33_tokenizer *tok,
                               bool                    thinking_open,
                               bool                    allow_tools,
                               const char *const      *allowed_tool_names,
                               size_t                  allowed_tool_count,
                               const char *const      *stop_seqs,
                               size_t                  stop_count,
                               char                   *error,
                               size_t                  error_size)
{
    if (!p || !tok) return fail(error, error_size, "invalid stream_parser_init args");
    memset(p, 0, sizeof *p);
    p->tok                = tok;
    p->allow_tools        = allow_tools;
    p->allowed_tool_names = allowed_tool_names;
    p->allowed_tool_count = allowed_tool_count;
    p->stop_seqs          = stop_seqs;
    p->stop_count         = stop_count;
    p->state              = thinking_open ? LING33_PARSE_THINK : LING33_PARSE_ANSWER;
    p->finish_reason      = "length";
    for (size_t i = 0u; i < stop_count; ++i) {
        if (stop_seqs && stop_seqs[i]) {
            const size_t sl = strlen(stop_seqs[i]);
            if (sl > p->max_stop_len) p->max_stop_len = sl;
        }
    }
    return true;
}

void ling33_stream_parser_free(ling33_stream_parser *p)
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

bool ling33_stream_parser_push(ling33_stream_parser *p,
                               uint32_t              token_id,
                               ling33_stream_delta  *delta_opt,
                               char                 *error,
                               size_t                error_size)
{
    if (!p || !p->tok) return fail(error, error_size, "invalid stream_parser_push");
    if (delta_opt) memset(delta_opt, 0, sizeof *delta_opt);
    if (p->stopped) return true;

    if (ling33_token_is_stop(token_id)) {
        p->stopped = true;
        p->stopped_on_eos = true;
        return ling33_stream_parser_finish(p, delta_opt, error, error_size);
    }

    if (p->state == LING33_PARSE_THINK) {
        if (token_id == LING33_TOKEN_THINK_CLOSE) {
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
                p->state = LING33_PARSE_DONE;
            } else {
                p->state = LING33_PARSE_ANSWER;
            }
            sp_fill_delta(p, delta_opt);
            return true;
        }
        if (token_id == LING33_TOKEN_THINK_OPEN) {
            sp_fill_delta(p, delta_opt);
            return true;
        }
        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool is_sp = false;
        if (ling33_tokenizer_piece(p->tok, token_id, &b, &sz, &is_sp) && sz > 0u && !is_sp) {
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
                p->state = LING33_PARSE_DONE;
            }
        }
        sp_fill_delta(p, delta_opt);
        return true;
    }

    if (p->state == LING33_PARSE_ANSWER) {
        if (token_id == LING33_TOKEN_THINK_OPEN) {
            bool hit_stop = false;
            if (!flush_pending_channel(&p->pending_answer, &p->pending_answer_len,
                                       &p->content, &p->content_size, &p->content_cap,
                                       p->stop_seqs, p->stop_count, p->max_stop_len, true, false, &hit_stop)) {
                return fail(error, error_size, "OOM flushing answer");
            }
            p->state = hit_stop ? LING33_PARSE_DONE : LING33_PARSE_THINK;
            if (hit_stop) { p->stopped = true; p->stopped_on_stop_seq = true; p->finish_reason = "stop"; }
            sp_fill_delta(p, delta_opt);
            return true;
        }
        if (token_id == LING33_TOKEN_THINK_CLOSE) {
            sp_fill_delta(p, delta_opt);
            return true;
        }
        if (p->allow_tools && token_id == LING33_TOKEN_TOOLCALL_OPEN) {
            bool hit_stop = false;
            if (!flush_pending_channel(&p->pending_answer, &p->pending_answer_len,
                                       &p->content, &p->content_size, &p->content_cap,
                                       p->stop_seqs, p->stop_count, p->max_stop_len, true, false, &hit_stop)) {
                return fail(error, error_size, "OOM flushing answer before tool_call");
            }
            if (hit_stop) {
                p->stopped = true;
                p->stopped_on_stop_seq = true;
                p->finish_reason = "stop";
                p->state = LING33_PARSE_DONE;
            } else {
                p->tool_tok_count = 0u;
                p->state = LING33_PARSE_TOOL_CALL;
            }
            sp_fill_delta(p, delta_opt);
            return true;
        }
        const uint8_t *b = NULL;
        size_t sz = 0u;
        bool is_sp = false;
        if (ling33_tokenizer_piece(p->tok, token_id, &b, &sz, &is_sp) && sz > 0u && !is_sp) {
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
                p->state = LING33_PARSE_DONE;
            }
        }
        sp_fill_delta(p, delta_opt);
        return true;
    }

    if (p->state == LING33_PARSE_TOOL_CALL) {
        if (token_id == LING33_TOKEN_TOOLCALL_CLOSE) {
            if (!sp_commit_one_tool_call(p, error, error_size)) return false;
            p->state = LING33_PARSE_ANSWER;
            sp_fill_delta(p, delta_opt);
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
        sp_fill_delta(p, delta_opt);
        return true;
    }

    return true;
}

bool ling33_stream_parser_finish(ling33_stream_parser *p,
                                 ling33_stream_delta  *delta_opt,
                                 char                 *error,
                                 size_t                error_size)
{
    if (!p) return fail(error, error_size, "invalid stream_parser_finish");
    if (delta_opt) memset(delta_opt, 0, sizeof *delta_opt);
    if (p->finalized) return true;
    p->finalized = true;

    bool hit_stop = false;
    const bool drop_utf8 = (!p->stopped_on_eos && !p->stopped_on_stop_seq && p->tool_call_count == 0u);
    if (p->pending_reason_len > 0u) {
        if (!flush_pending_channel(&p->pending_reason, &p->pending_reason_len,
                                   &p->reasoning, &p->reasoning_size, &p->reasoning_cap,
                                   p->stop_seqs, p->stop_count, p->max_stop_len, true, drop_utf8, &hit_stop)) {
            return fail(error, error_size, "OOM finalizing reasoning");
        }
        if (hit_stop) p->stopped_on_stop_seq = true;
    }
    if (p->pending_answer_len > 0u) {
        if (!flush_pending_channel(&p->pending_answer, &p->pending_answer_len,
                                   &p->content, &p->content_size, &p->content_cap,
                                   p->stop_seqs, p->stop_count, p->max_stop_len, true, drop_utf8, &hit_stop)) {
            return fail(error, error_size, "OOM finalizing answer");
        }
        if (hit_stop) p->stopped_on_stop_seq = true;
    }

    if (p->stopped_on_stop_seq) {
        p->finish_reason = "stop";
    } else if (p->tool_call_count > 0u) {
        p->finish_reason = "tool_calls";
    } else if (p->stopped_on_eos) {
        p->finish_reason = "stop";
    } else {
        p->finish_reason = "length";
    }
    p->state = LING33_PARSE_DONE;
    sp_fill_delta(p, delta_opt);
    return true;
}
